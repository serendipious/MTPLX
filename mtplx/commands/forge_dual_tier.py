# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Streaming shard-by-shard Dual-Tier MoE pack builder (`mtplx forge dual-tier`).

Converts a 4-bit (or BF16) Qwen4 / Flash-Next safetensors checkpoint ONE layer
at a time (< 3 GiB peak RAM) into:
  1. ``experts_q4.mtplx`` — 16 KiB-aligned single-extent per-expert NVMe blob
     for ``mtplx._engine.ExpertSsdStore``.
  2. ``experts_shadow_t158.safetensors`` — 1.58-bit ternary (2-bit/g128 packed,
     ``biases == -scales``) in-RAM cold shadow weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx

from mtplx.dual_tier_moe import (
    ExpertRecordLayout,
    quantize_ternary_shadow,
    quantize_ternary_trit5,
    write_expert_blob,
)


def _load_tensor_from_index(model_dir: Path, weight_map: dict[str, str], key: str, shard_cache: dict[str, dict[str, mx.array]]) -> mx.array:
    shard = weight_map[key]
    if shard not in shard_cache:
        # Keep only 1 shard resident at a time so conversion stays < 5 GiB peak RAM!
        shard_cache.clear()
        shard_cache[shard] = mx.load(str(model_dir / shard))
    return shard_cache[shard][key]


def convert_layers_to_dual_tier(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    layer_indices: list[int] | None = None,
    bits: int = 4,
    group_size: int = 64,
    shadow_group_size: int = 128,
) -> dict[str, Any]:
    """Stream-convert routed MoE experts from ``model_dir`` into Dual-Tier artifacts."""

    src = Path(model_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    num_layers_total = int(tc["num_hidden_layers"])
    num_experts = int(tc["num_experts"])
    hidden_size = int(tc["hidden_size"])
    inter_size = int(tc["moe_intermediate_size"])
    layers = layer_indices if layer_indices is not None else list(range(num_layers_total))

    index_path = src / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
    prefix = "language_model.model.layers" if any(k.startswith("language_model.model.layers.") for k in weight_map) else "model.layers"

    # Detect affine vs bias-free (lut4_lm) & scale dtype from first layer's gate_proj
    first_l = layers[0]
    probe_key = f"{prefix}.{first_l}.mlp.switch_mlp.gate_proj.scales"
    shard_cache: dict[str, dict[str, mx.array]] = {}
    probe_s = _load_tensor_from_index(src, weight_map, probe_key, shard_cache)
    scale_dtype = "float16" if probe_s.dtype == mx.float16 else "bfloat16"
    has_biases = f"{prefix}.{first_l}.mlp.switch_mlp.gate_proj.biases" in weight_map
    w_key_suffix = "weight" if f"{prefix}.{first_l}.mlp.switch_mlp.gate_proj.weight" in weight_map else "lut4_weight"

    layout = ExpertRecordLayout.build(
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        bits=bits,
        group_size=group_size,
        has_biases=has_biases,
        scale_dtype=scale_dtype,
    )

    shadow_tensors: dict[str, mx.array] = {}
    layer_buf: dict[int, dict[str, mx.array]] = {}

    def _ensure_layer_loaded(local_idx: int) -> dict[str, mx.array]:
        if local_idx in layer_buf:
            return layer_buf[local_idx]
        layer_buf.clear()
        orig_l = layers[local_idx]
        base = f"{prefix}.{orig_l}.mlp.switch_mlp"
        d: dict[str, mx.array] = {}
        for proj, pshort in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            w = _load_tensor_from_index(src, weight_map, f"{base}.{proj}.{w_key_suffix}", shard_cache)
            s = _load_tensor_from_index(src, weight_map, f"{base}.{proj}.scales", shard_cache)
            d[f"{pshort}_w"] = w
            d[f"{pshort}_s"] = s
            if has_biases:
                b = _load_tensor_from_index(src, weight_map, f"{base}.{proj}.biases", shard_cache)
                d[f"{pshort}_b"] = b
                wf = mx.dequantize(w, s, b, group_size=group_size, bits=bits)
            else:
                # Reconstruct lut4_lm or unsigned weights for ternary shadow quantization
                wf = mx.dequantize(w, s, mx.zeros_like(s), group_size=group_size, bits=bits)
            sw, ss, _ = quantize_ternary_shadow(wf, group_size=shadow_group_size)
            mx.eval(sw, ss)
            shadow_tensors[f"layers.{local_idx}.{pshort}_w"] = sw
            shadow_tensors[f"layers.{local_idx}.{pshort}_s"] = ss
        layer_buf[local_idx] = d
        return d

    def _provider(local_l: int, eid: int) -> dict[str, mx.array]:
        d = _ensure_layer_loaded(local_l)
        out = {
            "gate_w": d["gate_w"][eid],
            "gate_s": d["gate_s"][eid],
            "up_w": d["up_w"][eid],
            "up_s": d["up_s"][eid],
            "down_w": d["down_w"][eid],
            "down_s": d["down_s"][eid],
        }
        if has_biases:
            out["gate_b"] = d["gate_b"][eid]
            out["up_b"] = d["up_b"][eid]
            out["down_b"] = d["down_b"][eid]
        return out

    blob_meta = write_expert_blob(
        dst / "experts_q4.mtplx",
        num_layers=len(layers),
        num_experts=num_experts,
        layout=layout,
        layer_expert_provider=_provider,
    )
    shadow_path = dst / "experts_shadow_t158.safetensors"
    mx.save_safetensors(str(shadow_path), shadow_tensors)
    manifest = {
        "source_model_dir": str(src),
        "layers": layers,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "bits": bits,
        "group_size": group_size,
        "has_biases": has_biases,
        "scale_dtype": scale_dtype,
        "shadow_group_size": shadow_group_size,
        "blob": blob_meta,
        "shadow_bytes": shadow_path.stat().st_size,
    }
    (dst / "dual_tier_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def forge_hf_repo_to_dual_tier(
    repo_id: str,
    out_dir: str | Path,
    *,
    max_layers: int | None = None,
    shadow_group_size: int = 128,
    shadow_format: str = "trit5",
    delete_raw_shards: bool = True,
    download_ngram: bool = True,
) -> dict[str, Any]:
    """Stream-download a huge HF MoE repo shard-by-shard into a <=40 GiB Dual-Tier pack.

    Downloads ONE safetensors shard at a time (e.g. 4.6 GB for Flash-Next 125B),
    extracts dense non-expert weights into ``dense-00001.safetensors``.., packs
    routed 4-bit experts directly into 16 KiB-aligned ``experts_q4.mtplx`` plus
    per-layer sharded 1.58-bit ternary shadows (``shadows/layer_XXX.safetensors``
    at ``trit5`` 1.725 bpp -> 24.26 GiB for all 48 layers), and immediately
    deletes each processed HF shard so peak RAM stays < 6 GiB and peak disk
    stays bounded!
    """
    import fcntl
    import os
    import shutil
    import time
    from huggingface_hub import HfApi, hf_hub_download
    from mtplx.dual_tier_moe import ALIGN_BYTES, BLOB_MAGIC, BLOB_VERSION, HEADER_STRUCT

    t0 = time.perf_counter()
    dst = Path(out_dir).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    shadows_dir = dst / "shadows"
    shadows_dir.mkdir(parents=True, exist_ok=True)
    staging = dst / ".hf_staging"
    staging.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    siblings = [s.rfilename for s in api.model_info(repo_id).siblings]

    # 1. Fetch small metadata/tokenizer files directly into dst
    small_files = [
        fn
        for fn in siblings
        if not fn.endswith(".safetensors")
        or fn == "mtp.safetensors"
    ]
    for fn in small_files:
        if fn.startswith("."):
            continue
        target = dst / fn
        if not target.exists():
            hf_hub_download(repo_id, fn, local_dir=str(dst))

    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    num_layers_total = int(tc["num_hidden_layers"])
    num_experts = int(tc["num_experts"])
    hidden_size = int(tc["hidden_size"])
    inter_size = int(tc["moe_intermediate_size"])
    target_layers = list(range(num_layers_total if max_layers is None else min(num_layers_total, int(max_layers))))

    # Preserve original HF index so resuming always sees the full source weight_map
    orig_index_path = dst / "source.model.safetensors.index.json"
    if not orig_index_path.exists():
        shutil.copy2(dst / "model.safetensors.index.json", orig_index_path)
    idx_data = json.loads(orig_index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data["weight_map"]
    prefix = "language_model.model.layers" if any(k.startswith("language_model.model.layers.") for k in weight_map) else "model.layers"
    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    bits = int(qcfg.get("bits", 4))
    group_size = int(qcfg.get("group_size", 64))
    has_biases = f"{prefix}.0.mlp.switch_mlp.gate_proj.biases" in weight_map

    layer_expected_keys: dict[int, set[str]] = {}
    needed_shards_order: list[str] = []
    seen_shards: set[str] = set()
    for l_idx in target_layers:
        base = f"{prefix}.{l_idx}.mlp.switch_mlp"
        keys = set()
        for proj in ("gate_proj", "up_proj", "down_proj"):
            keys.add(f"{base}.{proj}.weight")
            keys.add(f"{base}.{proj}.scales")
            if has_biases:
                keys.add(f"{base}.{proj}.biases")
        layer_expected_keys[l_idx] = keys

    all_expert_keys = set().union(*layer_expected_keys.values())
    if max_layers is not None:
        for k in sorted(all_expert_keys):
            sh = weight_map[k]
            if sh not in seen_shards:
                seen_shards.add(sh)
                needed_shards_order.append(sh)
    else:
        for k, sh in sorted(weight_map.items(), key=lambda kv: kv[1]):
            if sh not in seen_shards:
                seen_shards.add(sh)
                needed_shards_order.append(sh)

    # Load resumable progress if present
    progress_path = dst / "forge_progress.json"
    progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {
            "completed_shards": [],
            "completed_layers": [],
            "dense_weight_map": {},
            "dense_shard_idx": 0,
            "scale_dtype": None,
        }
    )
    completed_shards: set[str] = set(progress["completed_shards"])
    completed_layers: set[int] = set(int(x) for x in progress["completed_layers"])
    dense_weight_map: dict[str, str] = dict(progress["dense_weight_map"])
    dense_shard_idx: int = int(progress["dense_shard_idx"])

    def _save_progress(scale_dtype: str | None) -> None:
        progress_path.write_text(
            json.dumps(
                {
                    "completed_shards": sorted(completed_shards),
                    "completed_layers": sorted(completed_layers),
                    "dense_weight_map": dense_weight_map,
                    "dense_shard_idx": dense_shard_idx,
                    "scale_dtype": scale_dtype,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    layout: ExpertRecordLayout | None = None
    blob_fd: int | None = None
    blob_path = dst / "experts_q4.mtplx"
    pending_layer_tensors: dict[int, dict[str, mx.array]] = {}
    dense_buf: dict[str, mx.array] = {}
    dense_buf_bytes = 0
    total_shadow_bytes = sum(p.stat().st_size for p in shadows_dir.glob("layer_*.safetensors"))

    def _flush_dense() -> None:
        nonlocal dense_shard_idx, dense_buf, dense_buf_bytes
        if not dense_buf:
            return
        dense_shard_idx += 1
        fname = f"dense-{dense_shard_idx:05d}.safetensors"
        mx.save_safetensors(str(dst / fname), dense_buf)
        for k in dense_buf:
            dense_weight_map[k] = fname
        dense_buf.clear()
        dense_buf_bytes = 0
        mx.clear_cache()

    def _open_blob(scale_dtype: str) -> None:
        nonlocal layout, blob_fd
        layout = ExpertRecordLayout.build(
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            bits=bits,
            group_size=group_size,
            has_biases=has_biases,
            scale_dtype=scale_dtype,
        )
        resuming = blob_path.exists() and len(completed_layers) > 0
        flags = os.O_RDWR | os.O_CREAT if resuming else (os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        blob_fd = os.open(str(blob_path), flags, 0o644)
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(blob_fd, fcntl.F_NOCACHE, 1)
        if not resuming:
            header = HEADER_STRUCT.pack(
                BLOB_MAGIC,
                BLOB_VERSION,
                len(target_layers),
                num_experts,
                int(layout.record_bytes),
                int(layout.record_stride),
                int(ALIGN_BYTES),
                0, 0, 0, 0,
            )
            os.pwrite(blob_fd, header + bytes(ALIGN_BYTES - len(header)), 0)

    if progress.get("scale_dtype"):
        _open_blob(str(progress["scale_dtype"]))

    def _commit_layer(l_idx: int) -> None:
        nonlocal total_shadow_bytes
        tmap = pending_layer_tensors.pop(l_idx)
        base = f"{prefix}.{l_idx}.mlp.switch_mlp"
        probe_s = tmap[f"{base}.gate_proj.scales"]
        if layout is None:
            _open_blob("float16" if probe_s.dtype == mx.float16 else "bfloat16")
        assert layout is not None and blob_fd is not None

        d: dict[str, mx.array] = {}
        layer_shadow: dict[str, mx.array] = {}
        for proj, pshort in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            w = tmap[f"{base}.{proj}.weight"]
            s = tmap[f"{base}.{proj}.scales"]
            d[f"{pshort}_w"] = w
            d[f"{pshort}_s"] = s
            if has_biases:
                b = tmap[f"{base}.{proj}.biases"]
                d[f"{pshort}_b"] = b
                wf = mx.dequantize(w, s, b, group_size=group_size, bits=bits)
            else:
                wf = mx.dequantize(w, s, mx.zeros_like(s), group_size=group_size, bits=bits)
            if shadow_format == "trit5":
                sw, ss = quantize_ternary_trit5(wf, group_size=shadow_group_size)
            else:
                sw, ss, _ = quantize_ternary_shadow(wf, group_size=shadow_group_size)
            mx.eval(sw, ss)
            layer_shadow[f"{pshort}_w"] = sw
            layer_shadow[f"{pshort}_s"] = ss

        # Flush this layer's shadow shard immediately (<600 MiB) so forge peak RAM stays < 6 GiB!
        sh_file = shadows_dir / f"layer_{l_idx:03d}.safetensors"
        mx.save_safetensors(str(sh_file), layer_shadow)
        total_shadow_bytes += sh_file.stat().st_size

        pad_rec = bytes(layout.record_stride - layout.record_bytes)
        layer_base_off = ALIGN_BYTES + l_idx * num_experts * layout.record_stride
        chunk = bytearray(num_experts * layout.record_stride)
        for eid in range(num_experts):
            et = {
                "gate_w": d["gate_w"][eid], "gate_s": d["gate_s"][eid],
                "up_w": d["up_w"][eid], "up_s": d["up_s"][eid],
                "down_w": d["down_w"][eid], "down_s": d["down_s"][eid],
            }
            if has_biases:
                et["gate_b"] = d["gate_b"][eid]
                et["up_b"] = d["up_b"][eid]
                et["down_b"] = d["down_b"][eid]
            rec = layout.pack_expert_bytes(et)
            pos = eid * layout.record_stride
            chunk[pos : pos + len(rec)] = rec
            if pad_rec:
                chunk[pos + len(rec) : pos + layout.record_stride] = pad_rec
        os.pwrite(blob_fd, chunk, layer_base_off)
        completed_layers.add(l_idx)
        del d, tmap, chunk, layer_shadow
        mx.clear_cache()

    try:
        for s_i, shard_name in enumerate(needed_shards_order, 1):
            # Only skip a shard on resume if no incomplete layer still needs tensors from it
            shard_keys = [k for k, sh in weight_map.items() if sh == shard_name]
            shard_layers = {
                int(k[len(prefix) + 1 :].split(".", 1)[0])
                for k in shard_keys
                if k in all_expert_keys
            }
            if shard_name in completed_shards and shard_layers.issubset(completed_layers):
                print(
                    f"[forge-dual-tier] [{s_i}/{len(needed_shards_order)}] skipping completed {shard_name}",
                    flush=True,
                )
                continue
            t_sh = time.perf_counter()
            print(f"[forge-dual-tier] [{s_i}/{len(needed_shards_order)}] downloading {shard_name} ...", flush=True)
            local_sh = Path(hf_hub_download(repo_id, shard_name, local_dir=str(staging)))
            tensors = mx.load(str(local_sh))
            for k, arr in tensors.items():
                if ".mlp.switch_mlp." in k:
                    if k not in all_expert_keys:
                        continue
                    after = k[len(prefix) + 1 :]
                    l_idx = int(after.split(".", 1)[0])
                    if l_idx in completed_layers:
                        continue
                    pending_layer_tensors.setdefault(l_idx, {})[k] = arr
                elif k not in dense_weight_map:
                    dense_buf[k] = arr
                    dense_buf_bytes += int(arr.nbytes)
                    if dense_buf_bytes >= 1536 * (1024**2):
                        _flush_dense()
            del tensors
            ready = [l for l, got in pending_layer_tensors.items() if len(got) == len(layer_expected_keys[l])]
            for l_idx in sorted(ready):
                _commit_layer(l_idx)
            # Only flush dense + mark shard completed cleanly once its dense keys are safely on disk
            _flush_dense()
            completed_shards.add(shard_name)
            _save_progress(layout.scale_dtype if layout is not None else None)
            if delete_raw_shards:
                if local_sh.exists():
                    local_sh.unlink()
                shutil.rmtree(staging / ".cache", ignore_errors=True)
            print(
                f"[forge-dual-tier] [{s_i}/{len(needed_shards_order)}] {shard_name} done in "
                f"{time.perf_counter() - t_sh:.1f}s (layers packed={len(completed_layers)}/{len(target_layers)})",
                flush=True,
            )
        _flush_dense()
        if blob_fd is not None:
            os.fsync(blob_fd)
    finally:
        if blob_fd is not None:
            os.close(blob_fd)
        shutil.rmtree(staging, ignore_errors=True)

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"dual_tier_dense_only": True}, "weight_map": dense_weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    if download_ngram and "ngram-table.safetensors" in siblings and not (dst / "ngram-table.safetensors").exists():
        print("[forge-dual-tier] downloading SSD-streamed ngram-table.safetensors (32 GB) ...", flush=True)
        hf_hub_download(repo_id, "ngram-table.safetensors", local_dir=str(dst))

    assert layout is not None
    manifest = {
        "source_repo_id": repo_id,
        "dense_only": True,
        "layers": target_layers,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "bits": bits,
        "group_size": group_size,
        "has_biases": has_biases,
        "scale_dtype": layout.scale_dtype,
        "shadow_format": shadow_format,
        "shadow_sharded": True,
        "shadow_dir": "shadows",
        "shadow_group_size": shadow_group_size,
        "blob_bytes": blob_path.stat().st_size,
        "shadow_bytes": total_shadow_bytes,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (dst / "dual_tier_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[forge-dual-tier] COMPLETE in {manifest['elapsed_s']}s: {dst}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m mtplx.commands.forge_dual_tier")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-repo", help="Hugging Face repo ID to stream-forge shard-by-shard")
    src.add_argument("--model-dir", help="Local safetensors model directory to convert")
    p.add_argument("--output", required=True, help="Output directory for the Dual-Tier pack")
    p.add_argument("--max-layers", type=int, default=None, help="Optional layer cap for quick probes")
    p.add_argument("--shadow-group-size", type=int, default=128)
    p.add_argument("--keep-raw-shards", action="store_true")
    p.add_argument("--skip-ngram", action="store_true")
    args = p.parse_args(argv)
    if args.hf_repo:
        forge_hf_repo_to_dual_tier(
            args.hf_repo,
            args.output,
            max_layers=args.max_layers,
            shadow_group_size=args.shadow_group_size,
            delete_raw_shards=not args.keep_raw_shards,
            download_ngram=not args.skip_ngram,
        )
    else:
        layers = list(range(args.max_layers)) if args.max_layers is not None else None
        convert_layers_to_dual_tier(
            args.model_dir,
            args.output,
            layer_indices=layers,
            shadow_group_size=args.shadow_group_size,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
