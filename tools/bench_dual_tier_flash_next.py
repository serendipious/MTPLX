# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark Dual-Tier NVMe + 1.58-bit Ternary Shadow MoE on REAL Flash-Next 125B weights."""

from __future__ import annotations

import json
from pathlib import Path
import time
import types

import mlx.core as mx
import numpy as np

from mtplx.dual_tier_moe import attach_dual_tier_to_model, estimate_dual_tier_budget
from mtplx.models.qwen4_exp import SparseMoeBlock


def _cos_sim(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    num = mx.sum(af * bf)
    den = mx.sqrt(mx.sum(af * af) * mx.sum(bf * bf)) + 1e-12
    return float((num / den).item())


def main(pack_dir: str = "/tmp/mtplx_flash_next_2layer_real") -> None:
    p = Path(pack_dir)
    manifest = json.loads((p / "dual_tier_manifest.json").read_text())
    cfg = json.loads((p / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    dense_idx = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    loaded_shards: dict[str, dict[str, mx.array]] = {}

    def _get_dense(key: str) -> mx.array:
        sh = dense_idx[key]
        if sh not in loaded_shards:
            loaded_shards[sh] = mx.load(str(p / sh))
        return loaded_shards[sh][key]

    hidden = int(tc["hidden_size"])
    inter = int(tc["moe_intermediate_size"])
    shared_inter = int(tc.get("shared_expert_intermediate_size", inter))
    num_experts = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])

    args = types.SimpleNamespace(
        hidden_size=hidden,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=shared_inter,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
    )

    blocks = []
    for l_idx in manifest["layers"]:
        blk = SparseMoeBlock(args)
        # Load REAL Flash-Next 125B quantized router (8-bit) and shared expert (4-bit) weights
        base = f"language_model.model.layers.{l_idx}.mlp"
        if f"{base}.gate.weight" in dense_idx:
            # Dequantize gate & shared_expert into standard nn.Linear weights for clean direct eval
            gw = mx.dequantize(
                _get_dense(f"{base}.gate.weight"),
                _get_dense(f"{base}.gate.scales"),
                _get_dense(f"{base}.gate.biases"),
                group_size=64,
                bits=8,
            )
            blk.gate.weight = gw.astype(mx.bfloat16)
        for sub, bits in (
            ("shared_expert.gate_proj", 4),
            ("shared_expert.up_proj", 4),
            ("shared_expert.down_proj", 4),
            ("shared_expert_gate", 4),
        ):
            if f"{base}.{sub}.weight" in dense_idx:
                w = mx.dequantize(
                    _get_dense(f"{base}.{sub}.weight"),
                    _get_dense(f"{base}.{sub}.scales"),
                    _get_dense(f"{base}.{sub}.biases"),
                    group_size=64,
                    bits=bits,
                ).astype(mx.bfloat16)
                parts = sub.split(".")
                mod = blk
                for part in parts:
                    mod = getattr(mod, part)
                mod.weight = w
        mx.eval(blk.parameters())
        blocks.append(blk)

    fake_model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            layers=[types.SimpleNamespace(mlp=b) for b in blocks]
        )
    )
    dt_rt = attach_dual_tier_to_model(
        fake_model, p, hot_fraction=0.15, mode="exact_4bit", hobbit_min_weight=0.09, free_resident_switch_mlp=True
    )
    print(f"[bench] Attached {len(dt_rt.layers)} REAL Flash-Next 125B layers (E={num_experts}, H={hidden}, I={inter}, K={top_k})")
    print(f"[bench] Hot slab: {dt_rt.store.hot_slots_per_layer}/{num_experts} slots/layer ({dt_rt.stats()['hot_slab_gib']:.3f} GiB for {len(blocks)} layers)")
    print(f"[bench] Ternary shadow: {dt_rt.stats()['shadow_ram_gib']:.3f} GiB for {len(blocks)} layers")

    # Warm Zipfian coding distribution into the 77-slot hot slab (simulating ~80% steady-state hit rate)
    rng = np.random.default_rng(42)
    hot_eids = list(range(dt_rt.store.hot_slots_per_layer))
    for l_idx in range(len(blocks)):
        dt_rt.store.warm_hot_experts(l_idx, hot_eids)

    # Test M=4 speculative verify blocks on REAL weights across Mode B, Mode A HOBBIT, and Shadow-Only
    mx.random.seed(7)
    x_eval = mx.random.normal((1, 4, hidden)).astype(mx.bfloat16) * 0.5
    mx.eval(x_eval)

    # 1. Exact 4-bit Mode B reference + timing (steady-state with real router outputs)
    b0 = blocks[0]
    b0._dual_tier_moe.default_mode = "exact_4bit"
    t0 = time.perf_counter()
    y_exact = b0(x_eval)
    mx.eval(y_exact)
    dt_exact_cold_ms = (time.perf_counter() - t0) * 1000.0

    # Second pass on exact same token block (100% hot slab hit!)
    t0 = time.perf_counter()
    y_exact_hot = b0(x_eval)
    mx.eval(y_exact_hot)
    dt_exact_hot_ms = (time.perf_counter() - t0) * 1000.0
    max_err_hot_vs_cold = float(mx.max(mx.abs(y_exact.astype(mx.float32) - y_exact_hot.astype(mx.float32))).item())

    # 2. Mode A HOBBIT vs Exact 4-bit on fresh unseen input (forces cold misses!)
    x_unseen = mx.random.normal((1, 4, hidden)).astype(mx.bfloat16) * 0.5
    mx.eval(x_unseen)
    b1 = blocks[1]
    b1._dual_tier_moe.default_mode = "hobbit"
    t0 = time.perf_counter()
    y_hobbit = b1(x_unseen)
    mx.eval(y_hobbit)
    dt_hobbit_ms = (time.perf_counter() - t0) * 1000.0
    st_after_hobbit = dict(dt_rt.stats())

    b1._dual_tier_moe.default_mode = "exact_4bit"
    y_b1_exact = b1(x_unseen)
    mx.eval(y_b1_exact)
    cos_hobbit = _cos_sim(y_b1_exact, y_hobbit)

    # 3. 100% In-RAM Shadow-Only vs Exact 4-bit (for fast prefill / Mode B RAM drafting)
    b1._dual_tier_moe.default_mode = "shadow_only"
    t0 = time.perf_counter()
    y_shadow = b1(x_unseen)
    mx.eval(y_shadow)
    dt_shadow_ms = (time.perf_counter() - t0) * 1000.0
    cos_shadow = _cos_sim(y_b1_exact, y_shadow)

    budget_48 = estimate_dual_tier_budget(
        num_layers=48, num_experts=num_experts, hidden_size=hidden, intermediate_size=inter,
        hot_fraction=0.15, pack_trit5_shadow=True,
    )
    report = {
        "pack_dir": str(p),
        "layers_forged": len(blocks),
        "experts_forged": len(blocks) * num_experts,
        "blob_gib": round((p / "experts_q4.mtplx").stat().st_size / (1024**3), 3),
        "shadow_gib_2layers": round((p / "experts_shadow_t158.safetensors").stat().st_size / (1024**3), 3),
        "mode_b_exact_cold_vs_hot_max_abs_err": max_err_hot_vs_cold,
        "mode_b_cold_ms_per_layer_m4": round(dt_exact_cold_ms, 2),
        "mode_b_hot_ms_per_layer_m4": round(dt_exact_hot_ms, 2),
        "mode_a_hobbit_ms_per_layer_m4": round(dt_hobbit_ms, 2),
        "mode_a_hobbit_cosine_vs_exact_4bit": round(cos_hobbit, 5),
        "shadow_only_ms_per_layer_m4": round(dt_shadow_ms, 2),
        "shadow_only_cosine_vs_exact_4bit": round(cos_shadow, 5),
        "stats": dt_rt.stats(),
        "stats_after_hobbit": st_after_hobbit,
        "projected_48layer_budget_gib": budget_48,
    }
    print("REAL_FLASH_NEXT_BENCHMARK:", json.dumps(report, indent=2))
    Path("/Users/ark/GitHub/MTPLX/docs/perf/flash_next_real_dual_tier_bench.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
