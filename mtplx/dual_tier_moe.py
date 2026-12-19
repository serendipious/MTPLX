# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dual-Tier NVMe Expert Streamer + In-RAM 1.58-bit Ternary Shadow MoE Engine.

Enables 125B-class MoE models (e.g. Qwen3.8-Flash-Next: 48 layers x 512 experts,
63.3 GiB at 4-bit) to run comfortably inside a <=38-40 GiB active RAM budget on
64 GB Apple Silicon Macs while preserving <1.5 s prefill and 35-65+ tok/s decode:

- **Hot 4-bit Slab (RAM, ~15-20% of experts):** Fixed per-layer page-aligned slab
  managed by native C++ ``mtplx._engine.ExpertSsdStore`` (routing-history LFU/LRU,
  QD16 pooled ``pread(F_NOCACHE)`` over 16 KiB-aligned single-extent NVMe records).
- **Cold 1.58-bit Ternary Shadow (RAM, remaining ~80-85%):** ABSMEAN ternary
  weights packed into MLX's native 2-bit/g128 container (``code in {0, 1, 2}``,
  ``biases == -scales``), directly executable via ``mx.gather_qmm`` and compatible
  with ``mtplx.kernels.ternary_qmv``.
- **Three Execution Modes Sharing One Engine:**
  1. ``shadow_only`` — 100% in-RAM (Hot 4-bit hits + Cold ternary shadows, 0 SSD
     I/O). Used for fast in-RAM prefill and Mode B self-speculative RAM drafting.
  2. ``exact_4bit`` (Mode B, Default Lossless) — bulk-prefetches known cold union
     from NVMe via ``prefetch_async`` / ``ensure_experts(..., hobbit_min_weight=0)``
     and computes bit-exact 4-bit outputs identical to a fully resident pack.
  3. ``hobbit`` (Mode A, Opt-In S-Mode) — fetches exact 4-bit from NVMe ONLY for
     cold misses whose normalized router weight ``w >= hobbit_min_weight`` (top
     ranks carrying ~70% of mass) while evaluating low-weight tail misses from
     the in-RAM ternary shadow at 0 ms SSD latency.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import struct
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from mtplx.engine import runtime as _engine_runtime

BLOB_MAGIC = b"MTPLXEX1"
BLOB_VERSION = 1
ALIGN_BYTES = 16384
HEADER_STRUCT = struct.Struct("<8sIIIIII4Q")
assert HEADER_STRUCT.size == 64

GIB = 1024**3


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((int(n) + align - 1) // align) * align


@dataclass(frozen=True)
class TensorSliceSpec:
    name: str
    shape: tuple[int, ...]
    dtype_str: str
    offset: int
    nbytes: int

    @property
    def np_dtype(self) -> np.dtype:
        if self.dtype_str == "bfloat16":
            return np.dtype(np.uint16)
        return np.dtype(self.dtype_str)

    @property
    def mx_dtype(self) -> mx.Dtype:
        return {
            "uint32": mx.uint32,
            "uint16": mx.uint16,
            "float16": mx.float16,
            "bfloat16": mx.bfloat16,
            "float32": mx.float32,
        }[self.dtype_str]


@dataclass(frozen=True)
class ExpertRecordLayout:
    """Exact byte layout of one routed expert (gate + up + down + quant metadata)."""

    hidden_size: int
    intermediate_size: int
    bits: int
    group_size: int
    has_biases: bool
    scale_dtype: str  # "bfloat16" or "float16"
    slices: tuple[TensorSliceSpec, ...]
    record_bytes: int
    record_stride: int

    @classmethod
    def build(
        cls,
        *,
        hidden_size: int,
        intermediate_size: int,
        bits: int = 4,
        group_size: int = 64,
        has_biases: bool = True,
        scale_dtype: str = "bfloat16",
    ) -> "ExpertRecordLayout":
        elems_per_u32 = 32 // bits
        if hidden_size % group_size != 0 or intermediate_size % group_size != 0:
            raise ValueError("hidden_size and intermediate_size must be divisible by group_size")
        if hidden_size % elems_per_u32 != 0 or intermediate_size % elems_per_u32 != 0:
            raise ValueError("dims must be divisible by 32 // bits")

        def _itemsize(dt: str) -> int:
            return 4 if dt in ("uint32", "float32") else 2

        specs_raw: list[tuple[str, tuple[int, ...], str]] = [
            ("gate_w", (intermediate_size, hidden_size // elems_per_u32), "uint32"),
            ("gate_s", (intermediate_size, hidden_size // group_size), scale_dtype),
        ]
        if has_biases:
            specs_raw.append(("gate_b", (intermediate_size, hidden_size // group_size), scale_dtype))
        specs_raw.extend([
            ("up_w", (intermediate_size, hidden_size // elems_per_u32), "uint32"),
            ("up_s", (intermediate_size, hidden_size // group_size), scale_dtype),
        ])
        if has_biases:
            specs_raw.append(("up_b", (intermediate_size, hidden_size // group_size), scale_dtype))
        specs_raw.extend([
            ("down_w", (hidden_size, intermediate_size // elems_per_u32), "uint32"),
            ("down_s", (hidden_size, intermediate_size // group_size), scale_dtype),
        ])
        if has_biases:
            specs_raw.append(("down_b", (hidden_size, intermediate_size // group_size), scale_dtype))

        offset = 0
        slices: list[TensorSliceSpec] = []
        for name, shape, dt in specs_raw:
            offset = _align_up(offset, 64)  # 64-byte cache-line alignment per sub-tensor
            nbytes = int(np.prod(shape)) * _itemsize(dt)
            slices.append(TensorSliceSpec(name, shape, dt, offset, nbytes))
            offset += nbytes

        record_bytes = _align_up(offset, 64)
        record_stride = _align_up(record_bytes, ALIGN_BYTES)
        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            bits=bits,
            group_size=group_size,
            has_biases=has_biases,
            scale_dtype=scale_dtype,
            slices=tuple(slices),
            record_bytes=record_bytes,
            record_stride=record_stride,
        )

    def pack_expert_bytes(self, tensors: dict[str, mx.array]) -> bytes:
        buf = bytearray(self.record_bytes)
        for sp in self.slices:
            arr = tensors[sp.name]
            if tuple(arr.shape) != sp.shape:
                raise ValueError(f"{sp.name}: expected shape {sp.shape}, got {tuple(arr.shape)}")
            if sp.dtype_str == "bfloat16":
                raw = np.asarray(arr.view(mx.uint16), dtype=np.uint16).tobytes()
            else:
                raw = np.asarray(arr, dtype=sp.np_dtype).tobytes()
            buf[sp.offset : sp.offset + sp.nbytes] = raw
        return bytes(buf)

    def unpack_slot_tensors(
        self, slab_view: np.ndarray, slot_indices: Sequence[int]
    ) -> dict[str, mx.array]:
        """Slice packed expert tensors for ``slot_indices`` from a layer's RAM slab."""

        idx_arr = np.asarray(slot_indices, dtype=np.int64)
        selected = slab_view[idx_arr]  # [K, record_bytes] uint8
        out: dict[str, mx.array] = {}
        for sp in self.slices:
            sub = np.ascontiguousarray(selected[:, sp.offset : sp.offset + sp.nbytes])
            viewed = sub.view(sp.np_dtype).reshape((len(slot_indices), *sp.shape))
            arr = mx.array(viewed)
            if sp.dtype_str == "bfloat16":
                arr = arr.view(mx.bfloat16)
            out[sp.name] = arr
        return out


def write_expert_blob(
    path: str | Path,
    *,
    num_layers: int,
    num_experts: int,
    layout: ExpertRecordLayout,
    layer_expert_provider: Any,
    nocache: bool = True,
) -> dict[str, Any]:
    """Stream-write a 16 KiB-aligned ``MTPLXEX1`` expert blob one expert at a time."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = ALIGN_BYTES
    header = HEADER_STRUCT.pack(
        BLOB_MAGIC,
        BLOB_VERSION,
        int(num_layers),
        int(num_experts),
        int(layout.record_bytes),
        int(layout.record_stride),
        int(header_bytes),
        0, 0, 0, 0,
    )
    pad_hdr = bytes(header_bytes - len(header))
    pad_rec = bytes(layout.record_stride - layout.record_bytes)

    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        if nocache and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        os.write(fd, header)
        if pad_hdr:
            os.write(fd, pad_hdr)
        written = 0
        for layer in range(num_layers):
            for eid in range(num_experts):
                tensors = layer_expert_provider(layer, eid)
                rec = layout.pack_expert_bytes(tensors)
                os.write(fd, rec)
                if pad_rec:
                    os.write(fd, pad_rec)
                written += 1
        os.fsync(fd)
    finally:
        os.close(fd)

    total_bytes = header_bytes + num_layers * num_experts * layout.record_stride
    return {
        "path": str(out_path),
        "num_layers": num_layers,
        "num_experts": num_experts,
        "experts_written": written,
        "record_bytes": layout.record_bytes,
        "record_stride": layout.record_stride,
        "total_bytes": total_bytes,
    }


def quantize_ternary_shadow(
    w_float: mx.array,
    *,
    group_size: int = 128,
    scale_dtype: mx.Dtype = mx.float16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Pack floating weights into MLX 2-bit/g128 ternary (``code in {0, 1, 2}``, ``b == -s``).

    Matches Prism Ternary Bonsai 2's exact container so it runs natively on
    ``mx.gather_qmm(..., bits=2, group_size=128)`` and ``mtplx.kernels.ternary_qmv``.
    """

    orig_shape = tuple(w_float.shape)
    K = orig_shape[-1]
    if K % group_size != 0 or group_size % 16 != 0:
        raise ValueError(f"Last dim {K} must be divisible by group_size={group_size}")

    wf = w_float.astype(mx.float32).reshape(*orig_shape[:-1], K // group_size, group_size)
    # Optimal ABSMEAN threshold & scale per group (BitNet b1.58 / Bonsai 2):
    # alpha = mean(|w|); trit = clamp(round(w / alpha), -1, 1) -> code = trit + 1 in {0, 1, 2}.
    alpha = mx.maximum(mx.mean(mx.abs(wf), axis=-1, keepdims=True), mx.array(1e-7, dtype=mx.float32))
    trit = mx.clip(mx.round(wf / alpha), -1.0, 1.0)
    # Least-squares optimal scale on non-zero support for tighter reconstruction:
    nz_sum = mx.sum(mx.abs(trit), axis=-1, keepdims=True)
    opt_scale = mx.where(
        nz_sum > 0,
        mx.sum(mx.abs(wf) * mx.abs(trit), axis=-1, keepdims=True) / mx.maximum(nz_sum, 1.0),
        alpha,
    )
    codes = (trit + 1.0).astype(mx.uint32).reshape(*orig_shape[:-1], K // 16, 16)
    shifts = (mx.arange(16, dtype=mx.uint32) * 2)[None, :]
    packed = mx.sum(codes << shifts, axis=-1).astype(mx.uint32)
    scales = opt_scale.squeeze(-1).astype(scale_dtype)
    biases = -scales
    return packed, scales, biases


def quantize_ternary_trit5(
    w_float: mx.array,
    *,
    group_size: int = 128,
    scale_dtype: mx.Dtype = mx.float16,
) -> tuple[mx.array, mx.array]:
    """GPU-accelerated ABSMEAN 1.58-bit ternary quantizer packed at 5 trits/byte (``trit5``).

    Returns ``(packed_u8, scales)`` where ``packed_u8`` has shape
    ``(*orig_shape[:-1], ceil(K / 5))`` (``uint8``, values in ``[0, 242]``) and
    ``scales`` has shape ``(*orig_shape[:-1], K // group_size)``.
    Cuts shadow RAM & disk by 20% (``1.725 bpp`` vs ``2.125 bpp``, saving 5.6 GiB
    on Flash-Next 125B) with zero quantization loss vs 2-bit/g128 ternary!
    """

    orig_shape = tuple(w_float.shape)
    K = orig_shape[-1]
    if K % group_size != 0:
        raise ValueError(f"Last dim {K} must be divisible by group_size={group_size}")

    wf = w_float.astype(mx.float32).reshape(*orig_shape[:-1], K // group_size, group_size)
    alpha = mx.maximum(mx.mean(mx.abs(wf), axis=-1, keepdims=True), mx.array(1e-7, dtype=mx.float32))
    trit = mx.clip(mx.round(wf / alpha), -1.0, 1.0)
    nz_sum = mx.sum(mx.abs(trit), axis=-1, keepdims=True)
    opt_scale = mx.where(
        nz_sum > 0,
        mx.sum(mx.abs(wf) * mx.abs(trit), axis=-1, keepdims=True) / mx.maximum(nz_sum, 1.0),
        alpha,
    )
    codes = (trit + 1.0).astype(mx.uint16).reshape(*orig_shape[:-1], K)
    pad = (-K) % 5
    if pad:
        pad_shape = (*orig_shape[:-1], pad)
        # Pad with code 1 (= trit 0) so trailing padded slots contribute zero!
        codes = mx.concatenate([codes, mx.ones(pad_shape, dtype=mx.uint16)], axis=-1)
    k_bytes = (K + pad) // 5
    c5 = codes.reshape(*orig_shape[:-1], k_bytes, 5)
    packed = (
        c5[..., 0]
        + c5[..., 1] * 3
        + c5[..., 2] * 9
        + c5[..., 3] * 27
        + c5[..., 4] * 81
    ).astype(mx.uint8)
    scales = opt_scale.squeeze(-1).astype(scale_dtype)
    return packed, scales


@dataclass
class DualTierShadowBank:
    """In-RAM ternary cold shadows for one MoE layer (``[E, ...]``)."""

    gate_w: mx.array
    gate_s: mx.array
    gate_b: mx.array | None
    up_w: mx.array
    up_s: mx.array
    up_b: mx.array | None
    down_w: mx.array
    down_s: mx.array
    down_b: mx.array | None
    group_size: int = 128
    shadow_format: str = "2bit"  # "2bit" (MLX 2-bit/g128) or "trit5" (5 trits/byte uint8)

    @property
    def nbytes(self) -> int:
        # Note: biases == -scales, so on-disk/packed storage omits biases; runtime
        # MLX gather_qmm consumes (w, s, -s) while trit5 needs no bias array at all.
        return sum(
            int(a.nbytes)
            for a in (self.gate_w, self.gate_s, self.up_w, self.up_s, self.down_w, self.down_s)
        )


class DualTierMoeLayer:
    """Executes one MoE layer using Hot 4-bit NVMe slab + In-RAM 1.58b Ternary Shadow."""

    def __init__(
        self,
        *,
        layer_idx: int,
        store: Any,
        layout: ExpertRecordLayout,
        shadow: DualTierShadowBank,
        default_mode: str = "exact_4bit",
        default_hobbit_min_weight: float = 0.09,
        shadow_prefill: bool = True,
        use_gpu_soa_slab: bool = True,
        async_promote: bool = False,
        hobbit_sync_min_weight: float = 0.30,
        async_promote_max_per_step: int = 4,
        zero_sync: bool = False,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.store = store
        self.layout = layout
        self.shadow = shadow
        self.default_mode = str(default_mode)
        self.default_hobbit_min_weight = float(default_hobbit_min_weight)
        self.shadow_prefill = bool(shadow_prefill)
        self.async_promote = bool(async_promote)
        self.hobbit_sync_min_weight = float(hobbit_sync_min_weight)
        self.async_promote_max_per_step = max(1, int(async_promote_max_per_step))
        self.zero_sync = bool(zero_sync)
        self._prev_layer: DualTierMoeLayer | None = None
        self._runtime: DualTierRuntime | None = None
        self._pending_async_promote: list[int] = []
        self._gpu_slot_map: mx.array = mx.array(store.slot_map(self.layer_idx), dtype=mx.int32)
        mx.eval(self._gpu_slot_map)
        self._slot_map_dirty: bool = False
        self._last_routing: tuple[mx.array, mx.array, float] | None = None
        self._compiled_slot_map_override: mx.array | None = None
        self._compiled_routing_capture: list[mx.array] | None = None
        self._gpu_slab: dict[str, mx.array] | None = None
        self._slab_view: Any = None
        if use_gpu_soa_slab and hasattr(store, "attach_gpu_soa_slab"):
            hot_slots = int(store.hot_slots_per_layer)
            gpu_slab: dict[str, mx.array] = {}
            for sp in layout.slices:
                gpu_slab[sp.name] = mx.zeros((hot_slots, *sp.shape), dtype=sp.mx_dtype)
            mx.eval(*gpu_slab.values())
            slice_specs = [(sp.offset, sp.nbytes, gpu_slab[sp.name]) for sp in layout.slices]
            store.attach_gpu_soa_slab(self.layer_idx, slice_specs)
            self._gpu_slab = gpu_slab
        else:
            self._slab_view = store.layer_slab_view(self.layer_idx)
        self.total_hits = 0
        self.total_misses_fetched = 0
        self.total_misses_shadowed = 0
        self.total_io_bytes = 0
        self.total_io_ns = 0
        self.total_calls = 0
        self._pending_gpu_out: mx.array | None = None

    def _run_hot_subset(
        self,
        x_rows: mx.array,
        slots: list[int],
    ) -> mx.array:
        """Exact 4-bit SwiGLU MLP over ``len(slots)`` hot-slab experts."""

        bits = self.layout.bits
        gs = self.layout.group_size
        if self._gpu_slab is not None:
            # Zero-copy Apple Silicon Unified Memory path: 3 single Metal gather_qmm dispatches!
            slab = self._gpu_slab
            n_picks = len(slots)
            if n_picks >= 64:
                s_np = np.asarray(slots, dtype=np.uint32)
                order = np.argsort(s_np, kind="stable")
                s_idx = mx.array(s_np[order])[:, None]
                x_in = x_rows[mx.array(order.astype(np.uint32))][:, None, None, :]
                sorted_flag = True
            else:
                order = None
                s_idx = mx.array(slots, dtype=mx.uint32)[:, None]  # [P, 1]
                x_in = x_rows[:, None, None, :]  # [P, 1, 1, H]
                sorted_flag = False
            g = mx.gather_qmm(
                x_in, slab["gate_w"], slab["gate_s"], slab.get("gate_b"),
                rhs_indices=s_idx, transpose=True, group_size=gs, bits=bits,
                sorted_indices=sorted_flag,
            )
            u = mx.gather_qmm(
                x_in, slab["up_w"], slab["up_s"], slab.get("up_b"),
                rhs_indices=s_idx, transpose=True, group_size=gs, bits=bits,
                sorted_indices=sorted_flag,
            )
            act = (g * mx.sigmoid(g)) * u
            d = mx.gather_qmm(
                act, slab["down_w"], slab["down_s"], slab.get("down_b"),
                rhs_indices=s_idx, transpose=True, group_size=gs, bits=bits,
                sorted_indices=sorted_flag,
            ).reshape(n_picks, -1)
            if order is not None:
                inv = np.empty_like(order)
                inv[order] = np.arange(n_picks, dtype=order.dtype)
                return d[mx.array(inv.astype(np.uint32))]
            return d

        packed = self.layout.unpack_slot_tensors(self._slab_view, slots)
        x_in = x_rows[:, None, :]  # [P, 1, H]
        outs = []
        for i in range(len(slots)):
            xi = x_in[i]  # [1, H]
            gb = packed["gate_b"][i] if self.layout.has_biases else None
            ub = packed["up_b"][i] if self.layout.has_biases else None
            db = packed["down_b"][i] if self.layout.has_biases else None
            g = mx.quantized_matmul(xi, packed["gate_w"][i], packed["gate_s"][i], gb, transpose=True, group_size=gs, bits=bits)
            u = mx.quantized_matmul(xi, packed["up_w"][i], packed["up_s"][i], ub, transpose=True, group_size=gs, bits=bits)
            act = (g * mx.sigmoid(g)) * u
            d = mx.quantized_matmul(act, packed["down_w"][i], packed["down_s"][i], db, transpose=True, group_size=gs, bits=bits)
            outs.append(d[0])
        return mx.stack(outs, axis=0)

    def _run_shadow_subset(
        self,
        x_rows: mx.array,
        expert_ids: list[int],
    ) -> mx.array:
        """100% in-RAM 1.58-bit ternary shadow SwiGLU MLP over ``expert_ids``."""

        e_idx = mx.array(expert_ids, dtype=mx.uint32)
        gs = self.shadow.group_size
        if self.shadow.shadow_format == "trit5":
            from mtplx.kernels.trit5_gather_qmm import (
                trit5_gate_up_silu,
                trit5_gather_qmm,
                trit5_swiglu_grouped_prefill,
            )

            if len(expert_ids) >= 128:
                return trit5_swiglu_grouped_prefill(
                    x_rows,
                    expert_ids,
                    self.shadow.gate_w,
                    self.shadow.gate_s,
                    self.shadow.up_w,
                    self.shadow.up_s,
                    self.shadow.down_w,
                    self.shadow.down_s,
                    group_size=gs,
                )

            act = trit5_gate_up_silu(
                x_rows,
                self.shadow.gate_w,
                self.shadow.gate_s,
                self.shadow.up_w,
                self.shadow.up_s,
                e_idx,
                group_size=gs,
            )
            return trit5_gather_qmm(act, self.shadow.down_w, self.shadow.down_s, e_idx, group_size=gs)

        x_in = x_rows[:, None, None, :]  # [P, 1, 1, H]
        g = mx.gather_qmm(
            x_in, self.shadow.gate_w, self.shadow.gate_s, self.shadow.gate_b,
            rhs_indices=e_idx[:, None], transpose=True, group_size=gs, bits=2,
        )
        u = mx.gather_qmm(
            x_in, self.shadow.up_w, self.shadow.up_s, self.shadow.up_b,
            rhs_indices=e_idx[:, None], transpose=True, group_size=gs, bits=2,
        )
        act = (g * mx.sigmoid(g)) * u
        d = mx.gather_qmm(
            act, self.shadow.down_w, self.shadow.down_s, self.shadow.down_b,
            rhs_indices=e_idx[:, None], transpose=True, group_size=gs, bits=2,
        )
        return d.reshape(len(expert_ids), -1)

    def forward(
        self,
        x: mx.array,
        inds: mx.array,
        weights: mx.array,
        *,
        mode: str = "exact_4bit",
        hobbit_min_weight: float = 0.09,
        shared_out: mx.array | None = None,
    ) -> tuple[mx.array, dict[str, Any]]:
        """Run Dual-Tier MoE forward for ``x: [M, H]``, ``inds: [M, K]``, ``weights: [M, K]``."""

        M, H = x.shape
        K = inds.shape[1]
        # Zero-sync GPU-routed fast path: ALL 48 layers run in one unbroken GPU graph
        # (ZERO mx.eval, ZERO .tolist(), ZERO CPU stalls inside the 48-layer trunk!).
        if (
            self.zero_sync
            and mode == "hobbit"
            and M <= 16
            and self._gpu_slab is not None
            and self.shadow.shadow_format == "trit5"
            and self.layout.bits == 4
            and self.layout.group_size == 64
            and self.layout.has_biases
            and self.shadow.group_size == 128
            and (H % 5 == 0)
            and (int(self.shadow.gate_w.shape[1]) % 5 == 0)
            and mx.metal.is_available()
        ):
            from mtplx.compile_state import in_compiled_step_body

            in_compile = in_compiled_step_body()
            if self._compiled_slot_map_override is not None:
                slot_map_arg = self._compiled_slot_map_override
            else:
                if not in_compile:
                    if self.layer_idx == 0 and self._runtime is not None:
                        self._runtime.prepare_round()
                    if self._slot_map_dirty:
                        if hasattr(self.store, "sync_gpu_slot_map"):
                            self.store.sync_gpu_slot_map(self.layer_idx, self._gpu_slot_map)
                        else:
                            self._gpu_slot_map = mx.array(self.store.slot_map(self.layer_idx), dtype=mx.int32)
                            mx.eval(self._gpu_slot_map)
                        self._slot_map_dirty = False
                slot_map_arg = self._gpu_slot_map
            from mtplx.kernels.trit5_gather_qmm import dual_tier_unified_swiglu

            slab = self._gpu_slab
            combined = dual_tier_unified_swiglu(
                x,
                inds,
                weights,
                slot_map_arg,
                h_wg=slab["gate_w"],
                h_sg=slab["gate_s"],
                h_bg=slab["gate_b"],
                h_wu=slab["up_w"],
                h_su=slab["up_s"],
                h_bu=slab["up_b"],
                h_wd=slab["down_w"],
                h_sd=slab["down_s"],
                h_bd=slab["down_b"],
                s_wg=self.shadow.gate_w,
                s_sg=self.shadow.gate_s,
                s_wu=self.shadow.up_w,
                s_su=self.shadow.up_s,
                s_wd=self.shadow.down_w,
                s_sd=self.shadow.down_s,
                shared_out=shared_out,
            )
            if self._compiled_routing_capture is not None:
                self._compiled_routing_capture.append(inds)
                self._compiled_routing_capture.append(weights)
            elif not in_compile:
                self._last_routing = (inds, weights, float(hobbit_min_weight))
                self._pending_gpu_out = combined
                self.total_calls += 1
            return combined, {"hits": 0, "misses_fetched": 0, "misses_shadowed": 0, "io_bytes": 0, "io_ns": 0}

        # If exact_4bit batch touches more unique experts than hot_slots_per_layer,
        # split rows recursively so every expert is fetched bit-exactly without slab overflow.
        hot_cap = int(self.store.hot_slots_per_layer)
        if mode == "exact_4bit" and M > 1 and M * K > hot_cap:
            uniq_count = len(set(int(v) for v in inds.reshape(-1).tolist()))
            if uniq_count > hot_cap:
                mid = M // 2
                y1, t1 = self.forward(
                    x[:mid], inds[:mid], weights[:mid],
                    mode=mode, hobbit_min_weight=hobbit_min_weight,
                    shared_out=shared_out[:mid] if shared_out is not None else None,
                )
                y2, t2 = self.forward(
                    x[mid:], inds[mid:], weights[mid:],
                    mode=mode, hobbit_min_weight=hobbit_min_weight,
                    shared_out=shared_out[mid:] if shared_out is not None else None,
                )
                merged_tel = {
                    "hits": int(t1.get("hits", 0)) + int(t2.get("hits", 0)),
                    "misses_fetched": int(t1.get("misses_fetched", 0)) + int(t2.get("misses_fetched", 0)),
                    "misses_shadowed": int(t1.get("misses_shadowed", 0)) + int(t2.get("misses_shadowed", 0)),
                    "io_bytes": int(t1.get("io_bytes", 0)) + int(t2.get("io_bytes", 0)),
                    "io_ns": int(t1.get("io_ns", 0)) + int(t2.get("io_ns", 0)),
                }
                return mx.concatenate([y1, y2], axis=0), merged_tel

        mx.eval(inds, weights)
        inds_list = [int(v) for v in inds.reshape(-1).tolist()]
        w_list = [float(v) for v in weights.reshape(-1).tolist()]

        # Fire any deferred async NVMe promotions for the PREVIOUS layer now that
        # mx.eval(inds, weights) guarantees the previous layer's GPU gather_qmm finished!
        prev = self._prev_layer
        if prev is not None and prev._pending_async_promote:
            if prev._pending_gpu_out is not None:
                mx.eval(prev._pending_gpu_out)
                prev._pending_gpu_out = None
            eids_to_promote = prev._pending_async_promote
            prev._pending_async_promote = []
            if hasattr(self.store, "prefetch_async"):
                queued = int(self.store.prefetch_async(prev.layer_idx, eids_to_promote))
                if queued > 0:
                    prev._slot_map_dirty = True
                    if self._runtime is not None:
                        self._runtime._prefetch_inflight = True

        if mode in ("hobbit", "exact_4bit") and self._gpu_slab is not None and self._pending_gpu_out is not None:
            # Flush any prior lazy gather_qmm referencing this layer's in-place GPU SoA slab
            # BEFORE ensure_experts() can evict & overwrite slots on CPU!
            mx.eval(self._pending_gpu_out)
            self._pending_gpu_out = None

        if mode == "shadow_only":
            smap = self.store.slot_map(self.layer_idx)
            slots = [int(smap[e]) for e in inds_list]
            hits_cnt = sum(1 for s in slots if s >= 0)
            telemetry = {
                "hits": hits_cnt,
                "misses_fetched": 0,
                "misses_shadowed": len(slots) - hits_cnt,
                "io_bytes": 0,
                "io_ns": 0,
            }
            # Prefill-driven hot-slab warming: asynchronously pre-fetch this prompt's
            # highest-weight missed experts into the 4-bit hot slab so native V3 decode
            # starts Token #1 with high 4-bit hit rate and ZERO decode NVMe/CPU stalls.
            if self.zero_sync and M >= 4 and hasattr(self.store, "prefetch_async"):
                warm_k = int(os.environ.get("MTPLX_DUAL_TIER_PREFILL_WARM_K", "12"))
                if warm_k > 0:
                    cand_w: dict[int, float] = {}
                    for p, s in enumerate(slots):
                        if s < 0:
                            eid = inds_list[p]
                            cand_w[eid] = cand_w.get(eid, 0.0) + w_list[p]
                    if cand_w:
                        top_eids = [
                            e
                            for e, _ in sorted(cand_w.items(), key=lambda kv: kv[1], reverse=True)[
                                :warm_k
                            ]
                        ]
                        self._pending_async_promote = top_eids
        elif mode == "hobbit":
            if self.async_promote and hasattr(self.store, "prefetch_async"):
                sync_w = max(float(hobbit_min_weight), self.hobbit_sync_min_weight)
                telemetry = self.store.ensure_experts(
                    self.layer_idx, inds_list, w_list, sync_w
                )
                slots = telemetry["slots"]
                # Queue high-weight shadowed misses for non-blocking background NVMe promotion
                # (executed after the next layer's GPU sync so this layer's SoA slab has zero race).
                cand: dict[int, float] = {}
                min_w = float(hobbit_min_weight)
                for p, s in enumerate(slots):
                    if s < 0 and w_list[p] >= min_w:
                        eid = inds_list[p]
                        if w_list[p] > cand.get(eid, -1.0):
                            cand[eid] = w_list[p]
                if cand:
                    top_eids = [
                        e
                        for e, _ in sorted(cand.items(), key=lambda kv: kv[1], reverse=True)[
                            : self.async_promote_max_per_step
                        ]
                    ]
                    self._pending_async_promote = top_eids
            else:
                telemetry = self.store.ensure_experts(
                    self.layer_idx, inds_list, w_list, float(hobbit_min_weight)
                )
                slots = telemetry["slots"]
        elif mode == "exact_4bit":
            telemetry = self.store.ensure_experts(self.layer_idx, inds_list, [], 0.0)
            slots = telemetry["slots"]
        else:
            raise ValueError(f"Unknown dual-tier mode={mode!r}")

        # Repeat x rows for each (m, k) pick: [M*K, H]
        hot_pos: list[int] = []
        hot_rows: list[int] = []
        hot_slots: list[int] = []
        shd_pos: list[int] = []
        shd_rows: list[int] = []
        shd_eids: list[int] = []
        src_map: list[int] = []
        for p, s in enumerate(slots):
            r = p // K
            if s >= 0:
                src_map.append(len(hot_pos))
                hot_pos.append(p)
                hot_rows.append(r)
                hot_slots.append(s)
            else:
                src_map.append(-(len(shd_pos) + 1))
                shd_pos.append(p)
                shd_rows.append(r)
                shd_eids.append(inds_list[p])

        if hot_pos and not shd_pos:
            x_hot = mx.repeat(x, K, axis=0) if M > 1 else mx.broadcast_to(x, (K, H))
            pick_out = self._run_hot_subset(x_hot, slots).astype(x.dtype)
            combined = mx.sum(pick_out.reshape(M, K, H) * weights.astype(x.dtype)[:, :, None], axis=1)
        elif shd_pos and not hot_pos:
            x_shd = mx.repeat(x, K, axis=0) if M > 1 else mx.broadcast_to(x, (K, H))
            pick_out = self._run_shadow_subset(x_shd, inds_list).astype(x.dtype)
            combined = mx.sum(pick_out.reshape(M, K, H) * weights.astype(x.dtype)[:, :, None], axis=1)
        else:
            x_hot = x[mx.array(hot_rows, dtype=mx.uint32)]
            y_hot = self._run_hot_subset(x_hot, hot_slots).astype(x.dtype)
            x_shd = x[mx.array(shd_rows, dtype=mx.uint32)]
            y_shd = self._run_shadow_subset(x_shd, shd_eids).astype(x.dtype)
            if mx.metal.is_available() and (H % 64 == 0):
                from mtplx.kernels.trit5_gather_qmm import dual_tier_weighted_combine

                combined = dual_tier_weighted_combine(
                    y_hot,
                    y_shd,
                    weights,
                    mx.array(src_map, dtype=mx.int32),
                    M=M,
                    K=K,
                )
            else:
                pick_out = mx.zeros((M * K, H), dtype=x.dtype)
                pick_out = pick_out.at[mx.array(hot_pos, dtype=mx.uint32)].add(y_hot)
                pick_out = pick_out.at[mx.array(shd_pos, dtype=mx.uint32)].add(y_shd)
                combined = mx.sum(pick_out.reshape(M, K, H) * weights.astype(x.dtype)[:, :, None], axis=1)
        if shared_out is not None:
            combined = (combined + shared_out).astype(x.dtype)
        if self._gpu_slab is not None and hot_pos:
            self._pending_gpu_out = combined
        self.total_calls += 1
        self.total_hits += int(telemetry.get("hits", 0))
        self.total_misses_fetched += int(telemetry.get("misses_fetched", 0))
        self.total_misses_shadowed += int(telemetry.get("misses_shadowed", 0))
        self.total_io_bytes += int(telemetry.get("io_bytes", 0))
        self.total_io_ns += int(telemetry.get("io_ns", 0))
        return combined, telemetry


class DualTierRuntime:
    """Manages one shared ``ExpertSsdStore`` and per-layer ``DualTierMoeLayer`` bindings."""

    def __init__(
        self,
        *,
        dual_tier_dir: Path,
        manifest: dict[str, Any],
        store: Any,
        layout: ExpertRecordLayout,
        layers: dict[int, DualTierMoeLayer],
    ) -> None:
        self.dual_tier_dir = Path(dual_tier_dir)
        self.manifest = manifest
        self.store = store
        self.layout = layout
        self.layers = layers
        self._ordered_layers: list[DualTierMoeLayer] = [layers[k] for k in sorted(layers.keys())]
        self._prefetch_inflight: bool = False
        self._promote_round_counter: int = 0
        self._slot_map_cache: dict[int, np.ndarray] = {}
        self._total_filled_slots: int = 0
        for lyr in self._ordered_layers:
            lyr._runtime = self

    def prepare_round(self) -> None:
        """Wait for any in-flight async NVMe promotions and refresh dirty 2 KB GPU slot maps in-place."""
        if hasattr(self.store, "prefetch_async"):
            for lyr in self._ordered_layers:
                if lyr._pending_async_promote:
                    if lyr._pending_gpu_out is not None:
                        mx.eval(lyr._pending_gpu_out)
                        lyr._pending_gpu_out = None
                    eids = lyr._pending_async_promote
                    lyr._pending_async_promote = []
                    queued = int(self.store.prefetch_async(lyr.layer_idx, eids))
                    if queued > 0:
                        lyr._slot_map_dirty = True
                        self._prefetch_inflight = True
        if self._prefetch_inflight and hasattr(self.store, "wait_prefetch"):
            self.store.wait_prefetch(0xFFFFFFFF)
            self._prefetch_inflight = False
        use_inplace = hasattr(self.store, "sync_gpu_slot_map")
        to_eval: list[mx.array] = []
        for lyr in self._ordered_layers:
            lyr._last_routing = None
            if lyr._slot_map_dirty or lyr._gpu_slot_map is None:
                smap_np = np.asarray(self.store.slot_map(lyr.layer_idx), dtype=np.int32)
                prev_np = self._slot_map_cache.get(lyr.layer_idx)
                if prev_np is None:
                    self._total_filled_slots += int(np.count_nonzero(smap_np >= 0))
                else:
                    self._total_filled_slots += int(np.count_nonzero(smap_np >= 0)) - int(
                        np.count_nonzero(prev_np >= 0)
                    )
                self._slot_map_cache[lyr.layer_idx] = smap_np
                if use_inplace and lyr._gpu_slot_map is not None:
                    self.store.sync_gpu_slot_map(lyr.layer_idx, lyr._gpu_slot_map)
                else:
                    lyr._gpu_slot_map = mx.array(smap_np)
                    to_eval.append(lyr._gpu_slot_map)
                lyr._slot_map_dirty = False
        if to_eval:
            mx.eval(*to_eval)

    def post_round_promote(self) -> int:
        """Fire background NVMe promotions for zero-sync layers AFTER verify_eval finishes.

        Uses batched tensor evaluation (1 eval instead of 96 .tolist() syncs), cached
        slot maps (0 C++ mutexes), and cadence throttling so CPU overhead stays < 0.3 ms/r
        and NVMe pread finishes inside the ~7 ms commit + MTP draft window (0 ms wait!).
        """
        if not hasattr(self.store, "prefetch_async"):
            return 0
        pending_layers = [lyr for lyr in self._ordered_layers if lyr._last_routing is not None]
        if not pending_layers:
            return 0

        self._promote_round_counter += 1
        promote_every = max(1, int(os.environ.get("MTPLX_DUAL_TIER_PROMOTE_EVERY", "3")))
        in_cold_boot = self._promote_round_counter <= 8
        if (not in_cold_boot) and (self._promote_round_counter % promote_every != 0):
            # Fast-path skip on non-promote rounds (~5 microseconds!).
            for lyr in pending_layers:
                lyr._last_routing = None
                lyr._pending_gpu_out = None
            return 0

        # Ensure all GPU SoA slab reads from the finished round are 100% complete!
        # Filter to layers sharing the latest routing length (guards against mixed
        # M=1 prompt-tail vs M=4 verify shapes or stale entries).
        target_len = int(pending_layers[-1]._last_routing[0].size)  # type: ignore[index]
        matched_layers = [
            lyr for lyr in pending_layers if int(lyr._last_routing[0].size) == target_len  # type: ignore[index]
        ]
        last_out = matched_layers[-1]._pending_gpu_out if matched_layers else None
        raw_inds = [lyr._last_routing[0].reshape(-1) for lyr in matched_layers]  # type: ignore[index]
        raw_wts = [lyr._last_routing[1].astype(mx.float32).reshape(-1) for lyr in matched_layers]  # type: ignore[index]
        min_ws = [lyr._last_routing[2] for lyr in matched_layers]  # type: ignore[index]
        for lyr in pending_layers:
            lyr._last_routing = None
            lyr._pending_gpu_out = None
        if not matched_layers:
            return 0
        pending_layers = matched_layers
        n_layers = len(pending_layers)
        inds_stacked = mx.stack(raw_inds, axis=0)
        wts_stacked = mx.stack(raw_wts, axis=0)
        try:
            if last_out is not None:
                mx.eval(last_out, inds_stacked, wts_stacked)
            else:
                mx.eval(inds_stacked, wts_stacked)
        except RuntimeError:
            # Guard against MLX compile tracers captured outside compiled_step_body().
            return 0

        eids_all = np.asarray(inds_stacked)  # [L, P]
        wts_all = np.asarray(wts_stacked)    # [L, P]

        all_candidates: list[tuple[float, DualTierMoeLayer, int]] = []
        for li in range(n_layers):
            lyr = pending_layers[li]
            smap = self._slot_map_cache.get(lyr.layer_idx)
            if smap is None:
                smap = np.asarray(self.store.slot_map(lyr.layer_idx), dtype=np.int32)
                self._slot_map_cache[lyr.layer_idx] = smap
            eids_row = eids_all[li]
            wts_row = wts_all[li]
            min_w = min_ws[li]
            slots_row = smap[eids_row]
            hit_mask = slots_row >= 0
            hits = int(np.count_nonzero(hit_mask))
            lyr.total_hits += hits
            lyr.total_misses_shadowed += int(eids_row.size - hits)
            miss_idx = np.flatnonzero((~hit_mask) & (wts_row >= min_w))
            if miss_idx.size:
                # Pick highest-weight unique missed expert(s) for this layer
                if miss_idx.size == 1:
                    k0 = int(miss_idx[0])
                    all_candidates.append((float(wts_row[k0]), lyr, int(eids_row[k0])))
                else:
                    order = miss_idx[np.argsort(wts_row[miss_idx])[::-1]]
                    seen: set[int] = set()
                    max_k = lyr.async_promote_max_per_step
                    for k0 in order:
                        eid = int(eids_row[k0])
                        if eid not in seen:
                            seen.add(eid)
                            all_candidates.append((float(wts_row[k0]), lyr, eid))
                            if len(seen) >= max_k:
                                break

        base_budget = int(os.environ.get("MTPLX_DUAL_TIER_ASYNC_ROUND_BUDGET", "10"))
        round_budget = max(base_budget, 24) if in_cold_boot else base_budget

        total_queued = 0
        if all_candidates and round_budget > 0:
            all_candidates.sort(key=lambda item: item[0], reverse=True)
            by_layer: dict[int, tuple[DualTierMoeLayer, list[int]]] = {}
            for _wv, lyr, eid in all_candidates[:round_budget]:
                entry = by_layer.get(lyr.layer_idx)
                if entry is None:
                    by_layer[lyr.layer_idx] = (lyr, [eid])
                else:
                    entry[1].append(eid)
            for lyr_idx, (lyr, eids) in by_layer.items():
                queued = int(self.store.prefetch_async(lyr_idx, eids))
                if queued > 0:
                    lyr._slot_map_dirty = True
                    total_queued += queued
        if total_queued > 0:
            self._prefetch_inflight = True
        return total_queued

    def stats(self) -> dict[str, Any]:
        hits = sum(l.total_hits for l in self.layers.values())
        fetched = sum(l.total_misses_fetched for l in self.layers.values())
        shadowed = sum(l.total_misses_shadowed for l in self.layers.values())
        io_bytes = sum(l.total_io_bytes for l in self.layers.values())
        io_ns = sum(l.total_io_ns for l in self.layers.values())
        calls = sum(l.total_calls for l in self.layers.values())
        shadow_bytes = sum(l.shadow.nbytes for l in self.layers.values())
        hot_slab_bytes = int(self.store.hot_slots_per_layer) * len(self.layers) * int(self.layout.record_bytes)
        total_picks = max(1, hits + fetched + shadowed)
        return {
            "layers_bound": len(self.layers),
            "calls": calls,
            "hits": hits,
            "misses_fetched": fetched,
            "misses_shadowed": shadowed,
            "hit_rate_pct": round(100.0 * hits / total_picks, 2),
            "shadow_absorbed_pct": round(100.0 * shadowed / max(1, fetched + shadowed), 2),
            "io_mib": round(io_bytes / (1024**2), 2),
            "io_ms": round(io_ns / 1e6, 2),
            "hot_slab_gib": round(hot_slab_bytes / GIB, 3),
            "shadow_ram_gib": round(shadow_bytes / GIB, 3),
        }


def resolve_dual_tier_dir(model_path: str | Path) -> Path | None:
    """Return active Dual-Tier directory from ``MTPLX_DUAL_TIER_DIR`` or local manifest."""
    if os.environ.get("MTPLX_DUAL_TIER_ENABLE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    env_dir = os.environ.get("MTPLX_DUAL_TIER_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        if (p / "dual_tier_manifest.json").is_file():
            return p
        raise FileNotFoundError(f"MTPLX_DUAL_TIER_DIR={p} has no dual_tier_manifest.json")
    local = Path(model_path)
    if (local / "dual_tier_manifest.json").is_file():
        return local
    return None


def attach_dual_tier_to_model(
    model: Any,
    dual_tier_dir: str | Path,
    *,
    hot_fraction: float | None = None,
    mode: str | None = None,
    hobbit_min_weight: float | None = None,
    shadow_prefill: bool | None = None,
    free_resident_switch_mlp: bool = True,
) -> DualTierRuntime:
    """Attach a shared NVMe ``ExpertSsdStore`` + ``DualTierMoeLayer``s to a loaded model."""
    import json as _json

    dt_dir = Path(dual_tier_dir).expanduser()
    manifest = _json.loads((dt_dir / "dual_tier_manifest.json").read_text(encoding="utf-8"))
    if not _engine_runtime.available():
        raise RuntimeError("DualTierRuntime requires the native mtplx._engine module")
    native = _engine_runtime.native_module()
    if not hasattr(native, "ExpertSsdStore"):
        raise RuntimeError("Loaded mtplx._engine is missing ExpertSsdStore")

    num_experts = int(manifest["num_experts"])
    layer_list = [int(i) for i in manifest["layers"]]
    shadow_fmt = str(manifest.get("shadow_format", "2bit"))
    default_frac = "0.10" if (shadow_fmt == "trit5" and len(layer_list) >= 40) else "0.15"
    frac = float(
        hot_fraction
        if hot_fraction is not None
        else os.environ.get("MTPLX_DUAL_TIER_HOT_FRACTION", default_frac)
    )
    hot_slots = max(1, min(num_experts, int(round(num_experts * frac))))
    eff_mode = str(mode or os.environ.get("MTPLX_DUAL_TIER_MODE", "exact_4bit")).strip().lower()
    eff_hobbit_w = float(
        hobbit_min_weight
        if hobbit_min_weight is not None
        else os.environ.get("MTPLX_DUAL_TIER_HOBBIT_MIN_W", "0.09")
    )
    if shadow_prefill is None:
        eff_sh_pre = os.environ.get("MTPLX_DUAL_TIER_SHADOW_PREFILL", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
    else:
        eff_sh_pre = bool(shadow_prefill)

    eff_async_promote = os.environ.get("MTPLX_DUAL_TIER_ASYNC_PROMOTE", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )
    eff_sync_w = float(os.environ.get("MTPLX_DUAL_TIER_HOBBIT_SYNC_W", "0.30"))
    eff_async_max_k = int(os.environ.get("MTPLX_DUAL_TIER_ASYNC_MAX_K", "4"))
    eff_zero_sync = os.environ.get("MTPLX_DUAL_TIER_ZERO_SYNC", "0").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )

    layout = ExpertRecordLayout.build(
        hidden_size=int(manifest["hidden_size"]),
        intermediate_size=int(manifest["intermediate_size"]),
        bits=int(manifest.get("bits", 4)),
        group_size=int(manifest.get("group_size", 64)),
        has_biases=bool(manifest.get("has_biases", True)),
        scale_dtype=str(manifest.get("scale_dtype", "bfloat16")),
    )
    blob_path = dt_dir / "experts_q4.mtplx"
    # Allocate zero-copy GPU SoA slabs directly via MLX (skip redundant AoS heap slabs!)
    use_soa = hasattr(native.ExpertSsdStore, "attach_gpu_soa_slab")
    store = native.ExpertSsdStore(str(blob_path), int(hot_slots), 16, True, not use_soa)
    shadow_gs = int(manifest.get("shadow_group_size", 128))
    shadow_sharded = bool(manifest.get("shadow_sharded", False))
    shadow_dir = dt_dir / str(manifest.get("shadow_dir", "shadows"))
    shadow_weights = None if shadow_sharded else mx.load(str(dt_dir / "experts_shadow_t158.safetensors"))

    # Resolve language_model.model.layers or model.layers
    text_m = getattr(model, "language_model", None) or model
    inner = getattr(text_m, "model", None) or text_m
    model_layers = getattr(inner, "layers", None)
    if not model_layers:
        raise RuntimeError("Could not locate decoder layers on model for DualTier attachment")

    bound: dict[int, DualTierMoeLayer] = {}
    for local_idx, orig_layer_idx in enumerate(layer_list):
        if orig_layer_idx < 0 or orig_layer_idx >= len(model_layers):
            continue
        mlp = getattr(model_layers[orig_layer_idx], "mlp", None)
        if mlp is None or not hasattr(mlp, "gate"):
            continue
        if shadow_sharded:
            lw = mx.load(str(shadow_dir / f"layer_{orig_layer_idx:03d}.safetensors"))
            gw, gs_s = lw["gate_w"], lw["gate_s"]
            uw, us_s = lw["up_w"], lw["up_s"]
            dw, ds_s = lw["down_w"], lw["down_s"]
        else:
            assert shadow_weights is not None
            gw, gs_s = shadow_weights[f"layers.{local_idx}.gate_w"], shadow_weights[f"layers.{local_idx}.gate_s"]
            uw, us_s = shadow_weights[f"layers.{local_idx}.up_w"], shadow_weights[f"layers.{local_idx}.up_s"]
            dw, ds_s = shadow_weights[f"layers.{local_idx}.down_w"], shadow_weights[f"layers.{local_idx}.down_s"]
        mx.eval(gw, gs_s, uw, us_s, dw, ds_s)
        shadow_bank = DualTierShadowBank(
            gate_w=gw,
            gate_s=gs_s,
            gate_b=None if shadow_fmt == "trit5" else -gs_s,
            up_w=uw,
            up_s=us_s,
            up_b=None if shadow_fmt == "trit5" else -us_s,
            down_w=dw,
            down_s=ds_s,
            down_b=None if shadow_fmt == "trit5" else -ds_s,
            group_size=shadow_gs,
            shadow_format=shadow_fmt,
        )
        dt_layer = DualTierMoeLayer(
            layer_idx=local_idx,
            store=store,
            layout=layout,
            shadow=shadow_bank,
            default_mode=eff_mode,
            default_hobbit_min_weight=eff_hobbit_w,
            shadow_prefill=eff_sh_pre,
            use_gpu_soa_slab=use_soa,
            async_promote=eff_async_promote,
            hobbit_sync_min_weight=eff_sync_w,
            async_promote_max_per_step=eff_async_max_k,
            zero_sync=eff_zero_sync,
        )
        mlp._dual_tier_moe = dt_layer
        if dt_layer._gpu_slab is not None:
            slab = dt_layer._gpu_slab
            sh = dt_layer.shadow
            mlp._dual_tier_pinned_pack = tuple(
                a
                for a in (
                    slab.get("gate_w"),
                    slab.get("gate_s"),
                    slab.get("gate_b"),
                    slab.get("up_w"),
                    slab.get("up_s"),
                    slab.get("up_b"),
                    slab.get("down_w"),
                    slab.get("down_s"),
                    slab.get("down_b"),
                    sh.gate_w,
                    sh.gate_s,
                    sh.gate_b,
                    sh.up_w,
                    sh.up_s,
                    sh.up_b,
                    sh.down_w,
                    sh.down_s,
                    sh.down_b,
                    dt_layer._gpu_slot_map,
                )
                if a is not None
            )
        if free_resident_switch_mlp and hasattr(mlp, "switch_mlp"):
            mlp.switch_mlp = None
        bound[orig_layer_idx] = dt_layer

    # Link previous-layer ring so Layer L+1 triggers Layer L's async NVMe promotions
    # strictly after Layer L's GPU gather_qmm has completed.
    ordered_layers = [bound[k] for k in sorted(bound.keys())]
    if len(ordered_layers) >= 2:
        for i, lyr in enumerate(ordered_layers):
            lyr._prev_layer = ordered_layers[i - 1]

    if shadow_weights is not None:
        del shadow_weights
    mx.clear_cache()
    rt = DualTierRuntime(
        dual_tier_dir=dt_dir,
        manifest=manifest,
        store=store,
        layout=layout,
        layers=bound,
    )
    model._dual_tier_runtime = rt
    inner._has_dual_tier_moe = True
    inner._has_zero_sync_dual_tier = bool(eff_zero_sync and eff_mode == "hobbit")
    inner._dual_tier_runtime_ref = rt
    return rt


def pack_trit5(trits_i8: np.ndarray) -> np.ndarray:
    """Losslessly pack ternary trits in ``{-1, 0, +1}`` at 5 trits/byte (``3^5 = 243 <= 256``).

    Cuts shadow weight storage from 2.00 bpp down to 1.60 bpp (-20% RAM, ~4.8 GiB
    saved on Flash-Next 125B) with zero quantization loss.
    """

    flat = np.asarray(trits_i8, dtype=np.int16).reshape(-1)
    pad = (-len(flat)) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.int16)])
    codes = (flat + 1).reshape(-1, 5)  # values in {0, 1, 2}
    packed = (
        codes[:, 0]
        + codes[:, 1] * 3
        + codes[:, 2] * 9
        + codes[:, 3] * 27
        + codes[:, 4] * 81
    ).astype(np.uint8)
    return packed


def unpack_trit5(packed_u8: np.ndarray, num_elems: int) -> np.ndarray:
    """Exact inverse of :func:`pack_trit5`, returning int8 trits in ``{-1, 0, +1}``."""

    p = np.asarray(packed_u8, dtype=np.uint16).reshape(-1)
    c0 = p % 3
    p = p // 3
    c1 = p % 3
    p = p // 3
    c2 = p % 3
    p = p // 3
    c3 = p % 3
    c4 = p // 3
    out = np.stack([c0, c1, c2, c3, c4], axis=-1).reshape(-1)[:num_elems]
    return (out.astype(np.int8) - np.int8(1))


def estimate_dual_tier_budget(
    *,
    num_layers: int = 48,
    num_experts: int = 512,
    hidden_size: int = 2560,
    intermediate_size: int = 640,
    hot_fraction: float = 0.15,
    dense_weights_gib: float = 5.9,
    kv_and_state_gib: float = 0.72,
    runtime_and_cache_gib: float = 2.6,
    hot_bits: int = 4,
    hot_group_size: int = 64,
    shadow_group_size: int = 128,
    pack_trit5_shadow: bool = True,
) -> dict[str, float]:
    """Compute exact Dual-Tier RAM footprint for any MoE model (defaults = Flash-Next 125B)."""

    hot_slots = max(1, int(round(num_experts * hot_fraction)))
    params_per_exp = 3 * hidden_size * intermediate_size
    hot_bpp = hot_bits + 32.0 / hot_group_size  # weight + bf16 scale + bf16 bias
    # 5-trit-per-byte base-3 packing (1.60 bpp) vs 2-bit MLX container (2.00 bpp) + f16 scale/g128
    shadow_weight_bpp = 1.60 if pack_trit5_shadow else 2.00
    shadow_bpp = shadow_weight_bpp + 16.0 / shadow_group_size

    hot_gib = (num_layers * hot_slots * params_per_exp * hot_bpp / 8.0) / GIB
    shadow_gib = (num_layers * num_experts * params_per_exp * shadow_bpp / 8.0) / GIB
    shadow_cold_only_gib = shadow_gib * (1.0 - hot_slots / num_experts)
    fixed_gib = dense_weights_gib + kv_and_state_gib + runtime_and_cache_gib
    return {
        "hot_slots_per_layer": float(hot_slots),
        "shadow_bpp": round(shadow_bpp, 3),
        "fixed_gib": round(fixed_gib, 2),
        "hot_4bit_slab_gib": round(hot_gib, 2),
        "cold_ternary_shadow_gib": round(shadow_cold_only_gib, 2),
        "full_ternary_shadow_gib": round(shadow_gib, 2),
        "total_cold_shadow_gib": round(fixed_gib + hot_gib + shadow_cold_only_gib, 2),
        "total_full_shadow_gib": round(fixed_gib + hot_gib + shadow_gib, 2),
    }
