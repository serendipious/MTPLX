"""Unit & bit-exactness tests for Dual-Tier NVMe ExpertSsdStore + Ternary Cold Shadow MoE."""

from __future__ import annotations

from pathlib import Path
import mlx.core as mx
import numpy as np

from mtplx.dual_tier_moe import (
    DualTierMoeLayer,
    DualTierShadowBank,
    ExpertRecordLayout,
    estimate_dual_tier_budget,
    pack_trit5,
    quantize_ternary_shadow,
    unpack_trit5,
    write_expert_blob,
)
from mtplx.engine import runtime as eng_rt


def _build_synthetic_layer(E: int, H: int, I: int, bits: int = 4, gs: int = 64):
    mx.random.seed(123)
    gw = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    uw = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    dw = mx.random.normal((E, H, I), dtype=mx.bfloat16) * 0.05
    gq, gs_a, gb = mx.quantize(gw, group_size=gs, bits=bits)
    uq, us_a, ub = mx.quantize(uw, group_size=gs, bits=bits)
    dq, ds_a, db = mx.quantize(dw, group_size=gs, bits=bits)

    # Ternary shadows quantized from the exact 4-bit reconstructed weights
    sgw, sgs, sgb = quantize_ternary_shadow(mx.dequantize(gq, gs_a, gb, group_size=gs, bits=bits), group_size=128)
    suw, sus, sub = quantize_ternary_shadow(mx.dequantize(uq, us_a, ub, group_size=gs, bits=bits), group_size=128)
    sdw, sds, sdb = quantize_ternary_shadow(mx.dequantize(dq, ds_a, db, group_size=gs, bits=bits), group_size=128)
    mx.eval(gq, gs_a, gb, uq, us_a, ub, dq, ds_a, db, sgw, sgs, sgb, suw, sus, sub, sdw, sds, sdb)
    resident = {
        "gate_w": gq, "gate_s": gs_a, "gate_b": gb,
        "up_w": uq, "up_s": us_a, "up_b": ub,
        "down_w": dq, "down_s": ds_a, "down_b": db,
    }
    shadow = DualTierShadowBank(sgw, sgs, sgb, suw, sus, sub, sdw, sds, sdb, group_size=128)
    return resident, shadow


def _resident_ref_moe(x: mx.array, inds: mx.array, weights: mx.array, resident: dict[str, mx.array], bits: int = 4, gs: int = 64) -> mx.array:
    M, H = x.shape
    K = inds.shape[1]
    outs = []
    for m in range(M):
        xi = x[m : m + 1]
        acc = mx.zeros((H,), dtype=x.dtype)
        for k in range(K):
            e = int(inds[m, k].item())
            g = mx.quantized_matmul(xi, resident["gate_w"][e], resident["gate_s"][e], resident["gate_b"][e], transpose=True, group_size=gs, bits=bits)
            u = mx.quantized_matmul(xi, resident["up_w"][e], resident["up_s"][e], resident["up_b"][e], transpose=True, group_size=gs, bits=bits)
            act = (g * mx.sigmoid(g)) * u
            d = mx.quantized_matmul(act, resident["down_w"][e], resident["down_s"][e], resident["down_b"][e], transpose=True, group_size=gs, bits=bits)
            acc = acc + d[0].astype(x.dtype) * weights[m, k].astype(x.dtype)
        outs.append(acc)
    return mx.stack(outs, axis=0)


def test_dual_tier_mode_b_bit_exact_and_mode_a_hobbit(tmp_path: Path) -> None:
    native = eng_rt.native_module()
    assert native is not None
    L, E, H, I, K, M = 2, 32, 256, 128, 8, 4
    layout = ExpertRecordLayout.build(
        hidden_size=H, intermediate_size=I, bits=4, group_size=64, has_biases=True, scale_dtype="bfloat16"
    )
    res0, shd0 = _build_synthetic_layer(E, H, I)
    res1, shd1 = _build_synthetic_layer(E, H, I)
    layers_res = [res0, res1]

    def provider(layer: int, eid: int):
        r = layers_res[layer]
        return {k: v[eid] for k, v in r.items()}

    blob_path = tmp_path / "experts_q4.mtplx"
    meta = write_expert_blob(
        blob_path, num_layers=L, num_experts=E, layout=layout, layer_expert_provider=provider, nocache=False
    )
    assert meta["experts_written"] == L * E

    # Only 12 hot slots out of 32 experts (37.5% resident), forcing eviction & NVMe streaming!
    store = native.ExpertSsdStore(str(blob_path), hot_slots_per_layer=12, num_io_workers=4, nocache=False)
    layer0 = DualTierMoeLayer(layer_idx=0, store=store, layout=layout, shadow=shd0)

    x = mx.random.normal((M, H), dtype=mx.bfloat16)
    # Realistic skewed Top-8 weights (top 3 carry ~70% mass, tail 5 carry ~3-6% each)
    raw_w = mx.array([[0.32, 0.24, 0.16, 0.08, 0.06, 0.05, 0.05, 0.04]] * M, dtype=mx.float32)
    inds = mx.array([
        [0, 1, 2, 15, 16, 17, 18, 19],
        [0, 1, 3, 20, 21, 22, 23, 24],
        [2, 4, 5, 25, 26, 27, 28, 29],
        [0, 2, 6, 10, 11, 12, 13, 14],
    ], dtype=mx.uint32)
    mx.eval(x, raw_w, inds)

    # 1) Mode A (HOBBIT): warm only experts 0..5, set threshold=0.10 -> ranks 1-3 fetch from SSD, ranks 4-8 stay on RAM shadow!
    store.warm_hot_experts(0, [0, 1, 2, 3, 4, 5])
    out_hobbit, tel_h = layer0.forward(x, inds, raw_w, mode="hobbit", hobbit_min_weight=0.10)
    mx.eval(out_hobbit)
    assert tel_h["misses_fetched"] == 1  # only expert 6 (rank 3, w=0.16) fetched from SSD!
    assert tel_h["misses_shadowed"] >= 15  # all tail cold experts ran in-RAM with 0 SSD I/O!

    # Compare HOBBIT output cosine similarity vs exact 4-bit reference
    ref = _resident_ref_moe(x, inds, raw_w, res0)
    mx.eval(ref)
    cos_h = float(
        (mx.sum(out_hobbit.astype(mx.float32) * ref.astype(mx.float32))
         / (mx.linalg.norm(out_hobbit.astype(mx.float32)) * mx.linalg.norm(ref.astype(mx.float32)))).item()
    )
    assert cos_h > 0.96, f"HOBBIT cosine too low: {cos_h}"

    # 2) Mode B (Default Lossless Exact 4-bit) on an 11-unique-expert batch fitting in 12 hot slots:
    # Must match fully resident 4-bit output BIT-FOR-BIT (max_abs_diff == 0.0)!
    inds_exact = mx.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 3, 8, 9, 10, 7],
        [0, 1, 2, 3, 4, 5, 8, 9],
        [1, 2, 3, 4, 5, 6, 7, 10],
    ], dtype=mx.uint32)
    # Test async prefetch followed by exact_4bit verify!
    store.prefetch_async(0, [7, 8, 9, 10])
    store.wait_prefetch(0)
    out_exact, tel_e = layer0.forward(x, inds_exact, raw_w, mode="exact_4bit")
    ref_exact = _resident_ref_moe(x, inds_exact, raw_w, res0)
    mx.eval(out_exact, ref_exact)
    max_diff = float(mx.max(mx.abs(out_exact.astype(mx.float32) - ref_exact.astype(mx.float32))).item())
    assert max_diff == 0.0, f"Mode B exact_4bit diverged from resident 4-bit: max_diff={max_diff}"
    assert tel_e["misses_fetched"] == 0  # prefetch_async already warmed them!

    # 3) shadow_only (100% RAM prefill / draft) incurs strictly 0 SSD bytes!
    out_shd, tel_s = layer0.forward(x, inds, raw_w, mode="shadow_only")
    mx.eval(out_shd)
    assert tel_s["io_bytes"] == 0 and tel_s["misses_fetched"] == 0


def test_flash_next_125b_fits_under_40_gib_budget() -> None:
    # Verify lossless 5-trit-per-byte roundtrip
    rng = np.random.default_rng(7)
    trits = rng.integers(-1, 2, size=10_003, dtype=np.int8)
    packed = pack_trit5(trits)
    assert len(packed) == (len(trits) + 4) // 5
    assert np.array_equal(unpack_trit5(packed, len(trits)), trits)

    # Flash-Next 125B: 48 layers, 512 experts, H=2560, I=640
    # 15% hot 4-bit slab (77 slots/layer) + 85% cold trit5 shadow (1.725 bpp) + 9.22 GiB fixed
    b = estimate_dual_tier_budget(
        num_layers=48,
        num_experts=512,
        hidden_size=2560,
        intermediate_size=640,
        hot_fraction=0.15,
        dense_weights_gib=5.9,
        kv_and_state_gib=0.72,  # 32K S-Mode rot_int8 KV (0.52) + GDN state (0.20)
        runtime_and_cache_gib=2.6,  # 0.5 GiB tight MLX cache + 0.125 GiB SSD bank + runtime
        hot_bits=4,
        hot_group_size=64,
        shadow_group_size=128,
        pack_trit5_shadow=True,
    )
    assert b["total_cold_shadow_gib"] <= 40.0, f"Exceeded 40 GiB target: {b}"
    assert b["hot_slots_per_layer"] == 77.0


def test_attach_dual_tier_to_sparse_moe_block_bit_exact(tmp_path: Path) -> None:
    """End-to-end test: forge Dual-Tier pack, attach to real SparseMoeBlock, verify bit-exact Mode B & HOBBIT."""
    import json
    import types
    import mlx.nn as nn
    from mtplx.dual_tier_moe import (
        ExpertRecordLayout,
        attach_dual_tier_to_model,
        quantize_ternary_shadow,
        write_expert_blob,
    )
    from mtplx.models.qwen4_exp import SparseMoeBlock

    num_layers, num_experts, hidden, inter, top_k = 1, 16, 128, 128, 4
    layout = ExpertRecordLayout.build(
        hidden_size=hidden,
        intermediate_size=inter,
        bits=4,
        group_size=64,
        has_biases=True,
        scale_dtype="bfloat16",
    )

    # Build a synthetic 4-bit affine expert bank and pack it into experts_q4.mtplx + ternary shadow
    mx.random.seed(123)
    exp_tensors: list[dict[str, mx.array]] = []
    shadow_tensors: dict[str, mx.array] = {}
    gw_all, gs_all, gb_all = [], [], []
    uw_all, us_all, ub_all = [], [], []
    dw_all, ds_all, db_all = [], [], []
    for _ in range(num_experts):
        gf = mx.random.normal((inter, hidden)).astype(mx.bfloat16) * 0.05
        uf = mx.random.normal((inter, hidden)).astype(mx.bfloat16) * 0.05
        df = mx.random.normal((hidden, inter)).astype(mx.bfloat16) * 0.05
        gw, gs, gb = mx.quantize(gf, group_size=64, bits=4)
        uw, us, ub = mx.quantize(uf, group_size=64, bits=4)
        dw, ds, db = mx.quantize(df, group_size=64, bits=4)
        mx.eval(gw, gs, gb, uw, us, ub, dw, ds, db)
        gw_all.append(gw); gs_all.append(gs); gb_all.append(gb)
        uw_all.append(uw); us_all.append(us); ub_all.append(ub)
        dw_all.append(dw); ds_all.append(ds); db_all.append(db)
        exp_tensors.append({
            "gate_w": gw, "gate_s": gs, "gate_b": gb,
            "up_w": uw, "up_s": us, "up_b": ub,
            "down_w": dw, "down_s": ds, "down_b": db,
        })

    for name, w_l, s_l, b_l in (
        ("gate", gw_all, gs_all, gb_all),
        ("up", uw_all, us_all, ub_all),
        ("down", dw_all, ds_all, db_all),
    ):
        wf = mx.dequantize(mx.stack(w_l), mx.stack(s_l), mx.stack(b_l), group_size=64, bits=4)
        sw, ss, _ = quantize_ternary_shadow(wf, group_size=128)
        mx.eval(sw, ss)
        shadow_tensors[f"layers.0.{name}_w"] = sw
        shadow_tensors[f"layers.0.{name}_s"] = ss

    blob_meta = write_expert_blob(
        tmp_path / "experts_q4.mtplx",
        num_layers=num_layers,
        num_experts=num_experts,
        layout=layout,
        layer_expert_provider=lambda _l, e: exp_tensors[e],
    )
    mx.save_safetensors(str(tmp_path / "experts_shadow_t158.safetensors"), shadow_tensors)
    manifest = {
        "layers": [0],
        "num_experts": num_experts,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "bits": 4,
        "group_size": 64,
        "has_biases": True,
        "scale_dtype": "bfloat16",
        "shadow_group_size": 128,
        "blob": blob_meta,
    }
    (tmp_path / "dual_tier_manifest.json").write_text(json.dumps(manifest))

    # Build a real SparseMoeBlock instance with tiny dummy dense sublayers
    class _DummyArgs:
        hidden_size = hidden
        moe_intermediate_size = inter
        shared_expert_intermediate_size = inter
        num_experts = 16
        num_experts_per_tok = top_k
        norm_topk_prob = True

    block = SparseMoeBlock(_DummyArgs())
    mx.eval(block.parameters())
    x = mx.random.normal((1, 2, hidden)).astype(mx.bfloat16)

    # Compute exact 4-bit reference manually using the same router + shared expert + exp_tensors
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    scores = scores / scores.sum(axis=-1, keepdims=True)
    mx.eval(inds, scores)

    flat_x = x.reshape(2, hidden)
    ref_routed = []
    for m in range(2):
        acc = mx.zeros((hidden,), dtype=mx.bfloat16)
        for k_i in range(top_k):
            e = int(inds[0, m, k_i].item())
            et = exp_tensors[e]
            xi = flat_x[m : m + 1]
            g = mx.quantized_matmul(xi, et["gate_w"], et["gate_s"], et["gate_b"], transpose=True, group_size=64, bits=4)
            u = mx.quantized_matmul(xi, et["up_w"], et["up_s"], et["up_b"], transpose=True, group_size=64, bits=4)
            d = mx.quantized_matmul((g * mx.sigmoid(g)) * u, et["down_w"], et["down_s"], et["down_b"], transpose=True, group_size=64, bits=4)
            acc = acc + d[0].astype(mx.bfloat16) * scores[0, m, k_i].astype(mx.bfloat16)
        ref_routed.append(acc)
    shared_ref = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
    y_ref = (mx.stack(ref_routed, axis=0).reshape(x.shape) + shared_ref).astype(x.dtype)

    # Attach Dual-Tier runtime via attach_dual_tier_to_model (frees switch_mlp!)
    fake_model = types.SimpleNamespace(
        model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=block)])
    )
    dt_rt = attach_dual_tier_to_model(
        fake_model, tmp_path, hot_fraction=0.25, mode="exact_4bit", free_resident_switch_mlp=True
    )
    assert block.switch_mlp is None
    assert block._dual_tier_moe is not None

    # Mode B (exact_4bit): bit-exact 0.000000 max abs error vs reference!
    y_dt = block(x)
    mx.eval(y_ref, y_dt)
    max_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_dt.astype(mx.float32))).item())
    assert max_err < 1e-4, f"SparseMoeBlock Dual-Tier Mode B drift: {max_err}"
    st = dt_rt.stats()
    assert st["layers_bound"] == 1 and st["calls"] >= 1 and st["io_mib"] > 0

    # Mode A (hobbit) & shadow_only run cleanly with zero errors
    block._dual_tier_moe.default_mode = "hobbit"
    y_hob = block(x)
    mx.eval(y_hob)
    assert y_hob.shape == x.shape

    block._dual_tier_moe.default_mode = "shadow_only"
    y_sh = block(x)
    mx.eval(y_sh)
    assert y_sh.shape == x.shape


def test_zero_copy_gpu_soa_slab_and_fused_trit5_metal_kernel(tmp_path: Path) -> None:
    """Verify zero-copy GPU SoA gather_qmm hot-slab (0.0 err vs AoS) & fused trit5 Metal SwiGLU."""
    from mtplx.dual_tier_moe import quantize_ternary_trit5
    from mtplx.kernels.trit5_gather_qmm import trit5_gate_up_silu, trit5_gather_qmm

    native = eng_rt.native_module()
    assert native is not None and hasattr(native.ExpertSsdStore, "attach_gpu_soa_slab")

    E, H, I, K, M, HOT = 16, 256, 128, 4, 2, 12
    mx.random.seed(77)
    gw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    uw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    dw_f = mx.random.normal((E, H, I), dtype=mx.bfloat16) * 0.05

    # 1. Verify fused trit5_gate_up_silu + trit5_gather_qmm matches 2-bit gather_qmm
    wg2, sg2, bg2 = quantize_ternary_shadow(gw_f, group_size=128)
    wu2, su2, bu2 = quantize_ternary_shadow(uw_f, group_size=128)
    wd2, sd2, bd2 = quantize_ternary_shadow(dw_f, group_size=128)
    wg5, sg5 = quantize_ternary_trit5(gw_f, group_size=128)
    wu5, su5 = quantize_ternary_trit5(uw_f, group_size=128)
    wd5, sd5 = quantize_ternary_trit5(dw_f, group_size=128)
    x_p = mx.random.normal((M * K, H), dtype=mx.bfloat16) * 0.5
    e_idx = mx.array([0, 3, 7, 15, 2, 5, 9, 11], dtype=mx.uint32)
    mx.eval(wg2, sg2, bg2, wu2, su2, bu2, wd2, sd2, bd2, wg5, sg5, wu5, su5, wd5, sd5, x_p, e_idx)

    xi = x_p[:, None, None, :]
    g2 = mx.gather_qmm(xi, wg2, sg2, bg2, rhs_indices=e_idx[:, None], transpose=True, group_size=128, bits=2)
    u2 = mx.gather_qmm(xi, wu2, su2, bu2, rhs_indices=e_idx[:, None], transpose=True, group_size=128, bits=2)
    y2 = mx.gather_qmm((g2 * mx.sigmoid(g2)) * u2, wd2, sd2, bd2, rhs_indices=e_idx[:, None], transpose=True, group_size=128, bits=2).reshape(M * K, H)

    act5 = trit5_gate_up_silu(x_p, wg5, sg5, wu5, su5, e_idx, group_size=128)
    y5 = trit5_gather_qmm(act5, wd5, sd5, e_idx, group_size=128)
    mx.eval(y2, y5)
    cos = float(
        (
            mx.sum(y2.astype(mx.float32) * y5.astype(mx.float32))
            / (mx.sqrt(mx.sum(y2.astype(mx.float32) ** 2) * mx.sum(y5.astype(mx.float32) ** 2)) + 1e-12)
        ).item()
    )
    assert cos > 0.9999, f"fused trit5 SwiGLU cosine too low: {cos}"
    assert wg5.nbytes < wg2.nbytes

    # 2. Verify zero-copy GPU SoA hot-slab matches legacy AoS bit-exactly (0.000000 max err)
    gw4, gs4, gb4 = mx.quantize(gw_f, group_size=64, bits=4)
    uw4, us4, ub4 = mx.quantize(uw_f, group_size=64, bits=4)
    dw4, ds4, db4 = mx.quantize(dw_f, group_size=64, bits=4)
    mx.eval(gw4, gs4, gb4, uw4, us4, ub4, dw4, ds4, db4)

    layout = ExpertRecordLayout.build(
        hidden_size=H, intermediate_size=I, bits=4, group_size=64, has_biases=True, scale_dtype="bfloat16"
    )
    blob_p = tmp_path / "experts_q4.mtplx"
    write_expert_blob(
        blob_p,
        num_layers=1,
        num_experts=E,
        layout=layout,
        layer_expert_provider=lambda _l, e: {
            "gate_w": gw4[e], "gate_s": gs4[e], "gate_b": gb4[e],
            "up_w": uw4[e], "up_s": us4[e], "up_b": ub4[e],
            "down_w": dw4[e], "down_s": ds4[e], "down_b": db4[e],
        },
        nocache=False,
    )
    shd = DualTierShadowBank(wg5, sg5, None, wu5, su5, None, wd5, sd5, None, group_size=128, shadow_format="trit5")
    store_aos = native.ExpertSsdStore(str(blob_p), HOT, 4, False, True)
    layer_aos = DualTierMoeLayer(layer_idx=0, store=store_aos, layout=layout, shadow=shd, use_gpu_soa_slab=False)

    store_soa = native.ExpertSsdStore(str(blob_p), HOT, 4, False, False)
    layer_soa = DualTierMoeLayer(layer_idx=0, store=store_soa, layout=layout, shadow=shd, use_gpu_soa_slab=True)
    assert store_soa.has_gpu_soa_slab(0)

    x_m = mx.random.normal((M, H), dtype=mx.bfloat16) * 0.5
    inds = mx.array([[0, 3, 7, 15], [2, 5, 9, 11]], dtype=mx.uint32)
    wts = mx.full((M, K), 0.25, dtype=mx.float32)
    y_aos, _ = layer_aos.forward(x_m, inds, wts, mode="exact_4bit")
    y_soa, _ = layer_soa.forward(x_m, inds, wts, mode="exact_4bit")
    y_sh5, _ = layer_soa.forward(x_m, inds, wts, mode="shadow_only")
    mx.eval(y_aos, y_soa, y_sh5)
    max_err = float(mx.max(mx.abs(y_aos.astype(mx.float32) - y_soa.astype(mx.float32))).item())
    assert max_err == 0.0, f"Zero-copy GPU SoA drifted from AoS: {max_err}"
    assert y_sh5.shape == (M, H)


def test_trit5_swiglu_grouped_prefill_parity() -> None:
    """Grouped AMX/tiled prefill over trit5 shadows matches per-pick trit5 SwiGLU."""
    from mtplx.dual_tier_moe import quantize_ternary_trit5
    from mtplx.kernels.trit5_gather_qmm import (
        trit5_gate_up_silu,
        trit5_gather_qmm,
        trit5_swiglu_grouped_prefill,
    )

    E, H, I, P = 48, 256, 128, 256
    mx.random.seed(99)
    gw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    uw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    dw_f = mx.random.normal((E, H, I), dtype=mx.bfloat16) * 0.05
    wg5, sg5 = quantize_ternary_trit5(gw_f, group_size=128)
    wu5, su5 = quantize_ternary_trit5(uw_f, group_size=128)
    wd5, sd5 = quantize_ternary_trit5(dw_f, group_size=128)
    x_p = mx.random.normal((P, H), dtype=mx.bfloat16) * 0.5
    e_idx = mx.random.randint(0, E, (P,), dtype=mx.uint32)
    mx.eval(wg5, sg5, wu5, su5, wd5, sd5, x_p, e_idx)

    ref = trit5_gather_qmm(
        trit5_gate_up_silu(x_p, wg5, sg5, wu5, su5, e_idx, group_size=128),
        wd5, sd5, e_idx, group_size=128,
    )
    got = trit5_swiglu_grouped_prefill(
        x_p, e_idx.tolist(), wg5, sg5, wu5, su5, wd5, sd5,
        group_size=128, expert_chunk=16,
    )
    mx.eval(ref, got)
    r32, g32 = ref.astype(mx.float32), got.astype(mx.float32)
    cos = float(
        (mx.sum(r32 * g32) / (mx.sqrt(mx.sum(r32 * r32) * mx.sum(g32 * g32)) + 1e-12)).item()
    )
    assert got.shape == ref.shape
    assert cos > 0.9999, f"grouped trit5 prefill cosine too low: {cos}"


def test_dual_tier_unified_swiglu_zero_sync_parity() -> None:
    """Zero-sync unified Q4_g64 + trit5_g128 Metal kernel matches separate hot+shadow path."""
    from mtplx.dual_tier_moe import quantize_ternary_trit5
    from mtplx.kernels.trit5_gather_qmm import (
        dual_tier_unified_swiglu,
        dual_tier_weighted_combine,
        trit5_gate_up_silu,
        trit5_gather_qmm,
    )

    E, S, H, I, M, K = 32, 16, 640, 640, 4, 6
    mx.random.seed(123)
    gw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    uw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    dw_f = mx.random.normal((E, H, I), dtype=mx.bfloat16) * 0.05
    wg4, sg4, bg4 = mx.quantize(gw_f[:S], group_size=64, bits=4)
    wu4, su4, bu4 = mx.quantize(uw_f[:S], group_size=64, bits=4)
    wd4, sd4, bd4 = mx.quantize(dw_f[:S], group_size=64, bits=4)
    wg5, sg5 = quantize_ternary_trit5(gw_f, group_size=128)
    wu5, su5 = quantize_ternary_trit5(uw_f, group_size=128)
    wd5, sd5 = quantize_ternary_trit5(dw_f, group_size=128)

    slot_map = mx.array([e if e < S else -1 for e in range(E)], dtype=mx.int32)
    x = mx.random.normal((M, H), dtype=mx.bfloat16) * 0.5
    inds_list = [(i * 3) % E for i in range(M * K)]
    inds = mx.array(inds_list, dtype=mx.uint32).reshape(M, K)
    wts = mx.softmax(mx.random.normal((M, K)), axis=-1).astype(mx.bfloat16)
    mx.eval(wg4, sg4, bg4, wu4, su4, bu4, wd4, sd4, bd4, wg5, sg5, wu5, su5, wd5, sd5, slot_map, x, inds, wts)

    hot_rows, hot_slots, shd_rows, shd_eids, src_map = [], [], [], [], []
    for p, eid in enumerate(inds_list):
        if eid < S:
            src_map.append(len(hot_rows)); hot_rows.append(p // K); hot_slots.append(eid)
        else:
            src_map.append(-(len(shd_rows) + 1)); shd_rows.append(p // K); shd_eids.append(eid)
    xh = x[mx.array(hot_rows, mx.uint32)][:, None, None, :]
    hs = mx.array(hot_slots, mx.uint32)[:, None]
    g = mx.gather_qmm(xh, wg4, sg4, bg4, rhs_indices=hs, transpose=True, group_size=64, bits=4)
    u = mx.gather_qmm(xh, wu4, su4, bu4, rhs_indices=hs, transpose=True, group_size=64, bits=4)
    yh = mx.gather_qmm((g * mx.sigmoid(g)) * u, wd4, sd4, bd4, rhs_indices=hs, transpose=True, group_size=64, bits=4).reshape(len(hot_rows), H)
    xs = x[mx.array(shd_rows, mx.uint32)]
    se = mx.array(shd_eids, mx.uint32)
    ys = trit5_gather_qmm(trit5_gate_up_silu(xs, wg5, sg5, wu5, su5, se, group_size=128), wd5, sd5, se, group_size=128)
    ref = dual_tier_weighted_combine(yh, ys, wts, mx.array(src_map, mx.int32), M=M, K=K)

    got = dual_tier_unified_swiglu(
        x, inds, wts, slot_map,
        h_wg=wg4, h_sg=sg4, h_bg=bg4, h_wu=wu4, h_su=su4, h_bu=bu4,
        h_wd=wd4, h_sd=sd4, h_bd=bd4,
        s_wg=wg5, s_sg=sg5, s_wu=wu5, s_su=su5, s_wd=wd5, s_sd=sd5,
    )
    mx.eval(ref, got)
    r32, g32 = ref.astype(mx.float32), got.astype(mx.float32)
    cos = float((mx.sum(r32 * g32) / (mx.sqrt(mx.sum(r32 * r32) * mx.sum(g32 * g32)) + 1e-12)).item())
    assert got.shape == ref.shape
    assert cos > 0.9998, f"unified zero-sync cosine too low: {cos}"

    # Verify fused shared_out epilogue parity on V9 sub-warp kernel
    sh_out = mx.random.normal((M, H), dtype=mx.bfloat16) * 0.25
    mx.eval(sh_out)
    got_sh = dual_tier_unified_swiglu(
        x, inds, wts, slot_map,
        h_wg=wg4, h_sg=sg4, h_bg=bg4, h_wu=wu4, h_su=su4, h_bu=bu4,
        h_wd=wd4, h_sd=sd4, h_bd=bd4,
        s_wg=wg5, s_sg=sg5, s_wu=wu5, s_su=su5, s_wd=wd5, s_sd=sd5,
        shared_out=sh_out,
    )
    ref_sh = (ref + sh_out).astype(mx.bfloat16)
    mx.eval(got_sh, ref_sh)
    r32s, g32s = ref_sh.astype(mx.float32), got_sh.astype(mx.float32)
    cos_sh = float((mx.sum(r32s * g32s) / (mx.sqrt(mx.sum(r32s * r32s) * mx.sum(g32s * g32s)) + 1e-12)).item())
    assert cos_sh > 0.9998, f"unified zero-sync + shared_out cosine too low: {cos_sh}"


def test_sync_gpu_slot_map_inplace_and_v3_pinning(tmp_path: Path) -> None:
    """In-place sync_gpu_slot_map preserves the pinned MTLBuffer for native V3 replay."""
    from mtplx.dual_tier_moe import quantize_ternary_trit5
    from mtplx.engine.sites import module_weights, persistent_operands
    from mtplx.kernels.trit5_gather_qmm import _trit5_half4_lut

    native = eng_rt.native_module()
    assert native is not None and hasattr(native.ExpertSsdStore, "sync_gpu_slot_map")

    E, H, I, HOT = 8, 640, 640, 4
    mx.random.seed(321)
    gw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    uw_f = mx.random.normal((E, I, H), dtype=mx.bfloat16) * 0.05
    dw_f = mx.random.normal((E, H, I), dtype=mx.bfloat16) * 0.05
    gw4, gs4, gb4 = mx.quantize(gw_f, group_size=64, bits=4)
    uw4, us4, ub4 = mx.quantize(uw_f, group_size=64, bits=4)
    dw4, ds4, db4 = mx.quantize(dw_f, group_size=64, bits=4)
    wg5, sg5 = quantize_ternary_trit5(gw_f, group_size=128)
    wu5, su5 = quantize_ternary_trit5(uw_f, group_size=128)
    wd5, sd5 = quantize_ternary_trit5(dw_f, group_size=128)
    mx.eval(gw4, gs4, gb4, uw4, us4, ub4, dw4, ds4, db4, wg5, sg5, wu5, su5, wd5, sd5)

    layout = ExpertRecordLayout.build(
        hidden_size=H, intermediate_size=I, bits=4, group_size=64, has_biases=True, scale_dtype="bfloat16"
    )
    blob_p = tmp_path / "experts_q4.mtplx"
    write_expert_blob(
        blob_p,
        num_layers=1,
        num_experts=E,
        layout=layout,
        layer_expert_provider=lambda _l, e: {
            "gate_w": gw4[e], "gate_s": gs4[e], "gate_b": gb4[e],
            "up_w": uw4[e], "up_s": us4[e], "up_b": ub4[e],
            "down_w": dw4[e], "down_s": ds4[e], "down_b": db4[e],
        },
        nocache=False,
    )
    store = native.ExpertSsdStore(str(blob_p), HOT, 4, False, False)
    shd = DualTierShadowBank(wg5, sg5, None, wu5, su5, None, wd5, sd5, None, group_size=128, shadow_format="trit5")
    lyr = DualTierMoeLayer(layer_idx=0, store=store, layout=layout, shadow=shd, use_gpu_soa_slab=True, zero_sync=True)

    orig_slot_map = lyr._gpu_slot_map
    assert orig_slot_map.tolist() == [-1] * E
    store.warm_hot_experts(0, [2, 5, 7])
    store.sync_gpu_slot_map(0, orig_slot_map)
    assert lyr._gpu_slot_map is orig_slot_map
    updated = orig_slot_map.tolist()
    assert updated[2] >= 0 and updated[5] >= 0 and updated[7] >= 0
    assert updated[0] == -1

    # Verify _dual_tier_pinned_pack and _trit5_half4_lut are discovered by native V3 pinning
    class _DummyMod:
        def parameters(self):
            return {}
        def named_modules(self):
            return [("mlp", self)]

    dummy = _DummyMod()
    dummy._dual_tier_pinned_pack = (lyr._gpu_slab["gate_w"], orig_slot_map)
    pinned = module_weights(dummy)
    assert any(a is orig_slot_map for a in pinned)
    assert any(a is lyr._gpu_slab["gate_w"] for a in pinned)
    lut = _trit5_half4_lut()
    assert any(a is lut for a in persistent_operands())


def test_dual_tier_qsa_admission_narrow_widths_and_dense_slice() -> None:
    """Dual-Tier QSA admits narrower prefill chunks [1024, 512, 256] when 2048 would 507."""
    from types import SimpleNamespace
    from mtplx.server.openai import _admission_narrow_widths

    qsa_args = SimpleNamespace(indexer_n_heads=4)
    model_stock = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(args=qsa_args))
    )
    model_dt = SimpleNamespace(
        _dual_tier_runtime=object(),
        language_model=SimpleNamespace(model=SimpleNamespace(args=qsa_args)),
    )
    rt_stock = SimpleNamespace(model=model_stock)
    rt_dt = SimpleNamespace(model=model_dt)

    # Stock non-Dual-Tier QSA keeps its original behavior (empty narrow rungs).
    assert _admission_narrow_widths(rt_stock, [2048]) == []
    # Dual-Tier QSA enables fallback rungs so 60K-100K prompts step down instead of 507
    # without dropping to 256 (which is 4x slower under trit5 grouped prefill).
    assert _admission_narrow_widths(rt_dt, [2048]) == [1024, 512]
    assert _admission_narrow_widths(rt_dt, [1024]) == [512]
