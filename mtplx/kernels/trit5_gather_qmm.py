# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native Metal GPU Gather-QMM & Fused Gate+Up+SiLU for 1.58-bit ``trit5`` Ternary Shadows.

Unpacks base-3 packed ternary weights (``code = c0 + 3*c1 + 9*c2 + 27*c3 + 81*c4``
with ``trit = code_digit - 1 in {-1, 0, +1}``) directly in Metal registers using
exact division-free reciprocal multiplication (``(c * 171) >> 9 == c / 3`` for all
``c in [0, 242]``) with coalesced warp-wide byte loads (``b = lid + 32 * iter``).

Cuts Flash-Next 125B cold shadow memory from 29.88 GiB (2-bit/g128) to 24.26 GiB
(-5.62 GiB) so all 48 layers fit cleanly inside <= 40 GiB active RAM on 64 GB Macs.
"""

from __future__ import annotations

from functools import lru_cache
import mlx.core as mx

_TRIT5_METAL_BODY = r"""
    const uint lid = thread_position_in_grid.x;      // 0..31 (simd lane)
    const uint out_row = thread_position_in_grid.y;  // 0..N_out-1
    const uint p = thread_position_in_grid.z;        // 0..P-1

    const uint K = params[0];
    const uint N_out = params[1];
    const uint K_bytes = params[2];
    const uint GS = params[3];
    if (out_row >= N_out) return;

    const uint n_groups = K / GS;
    const uint e = expert_indices[p];
    const device X_T* x_row = x + ulong(p) * K;
    const device uchar* w_row = w_trit5 + (ulong(e) * N_out + out_row) * K_bytes;
    const device S_T* s_row = scales + (ulong(e) * N_out + out_row) * n_groups;

    float acc = 0.0f;
    for (uint b = lid; b < K_bytes; b += 32u) {
        const uint c0 = uint(w_row[b]);
        const uint q0 = (c0 * 171u) >> 9;
        const int t0 = int(c0 - 3u * q0) - 1;
        const uint q1 = (q0 * 171u) >> 9;
        const int t1 = int(q0 - 3u * q1) - 1;
        const uint q2 = (q1 * 171u) >> 9;
        const int t2 = int(q1 - 3u * q2) - 1;
        const uint q3 = (q2 * 171u) >> 9;
        const int t3 = int(q2 - 3u * q3) - 1;
        const int t4 = int(q3) - 1;

        const uint k0 = b * 5u;
        const uint g0 = k0 / GS;
        const uint rem = k0 - g0 * GS;
        if (k0 + 4u < K && rem + 4u < GS) {
            const float sg = float(s_row[g0]);
            const float dot5 =
                float(t0) * float(x_row[k0]) +
                float(t1) * float(x_row[k0 + 1u]) +
                float(t2) * float(x_row[k0 + 2u]) +
                float(t3) * float(x_row[k0 + 3u]) +
                float(t4) * float(x_row[k0 + 4u]);
            acc += dot5 * sg;
        } else {
            const int ts[5] = {t0, t1, t2, t3, t4};
            for (uint j = 0u; j < 5u; ++j) {
                const uint k = k0 + j;
                if (k < K) {
                    acc += float(ts[j]) * float(x_row[k]) * float(s_row[k / GS]);
                }
            }
        }
    }

    const float total = simd_sum(acc);
    if (lid == 0u) {
        out[ulong(p) * N_out + out_row] = X_T(total);
    }
"""

_TRIT5_GATE_UP_SILU_BODY = r"""
    const uint lid = thread_position_in_grid.x;      // 0..31 (simd lane)
    const uint out_row = thread_position_in_grid.y;  // 0..N_out-1
    const uint p = thread_position_in_grid.z;        // 0..P-1

    const uint K = params[0];
    const uint N_out = params[1];
    const uint K_bytes = params[2];
    const uint GS = params[3];
    if (out_row >= N_out) return;

    const uint n_groups = K / GS;
    const uint e = expert_indices[p];
    const ulong row_off = ulong(e) * N_out + out_row;
    const device X_T* x_row = x + ulong(p) * K;
    const device uchar* wg_row = wg_trit5 + row_off * K_bytes;
    const device S_T* sg_row = sg_scales + row_off * n_groups;
    const device uchar* wu_row = wu_trit5 + row_off * K_bytes;
    const device S_T* su_row = su_scales + row_off * n_groups;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = lid; b < K_bytes; b += 32u) {
        const uint k0 = b * 5u;
        const uint g0 = k0 / GS;
        const uint rem = k0 - g0 * GS;

        const uint cg = uint(wg_row[b]);
        const uint qg0 = (cg * 171u) >> 9;  const int tg0 = int(cg - 3u * qg0) - 1;
        const uint qg1 = (qg0 * 171u) >> 9; const int tg1 = int(qg0 - 3u * qg1) - 1;
        const uint qg2 = (qg1 * 171u) >> 9; const int tg2 = int(qg1 - 3u * qg2) - 1;
        const uint qg3 = (qg2 * 171u) >> 9; const int tg3 = int(qg2 - 3u * qg3) - 1;
        const int tg4 = int(qg3) - 1;

        const uint cu = uint(wu_row[b]);
        const uint qu0 = (cu * 171u) >> 9;  const int tu0 = int(cu - 3u * qu0) - 1;
        const uint qu1 = (qu0 * 171u) >> 9; const int tu1 = int(qu0 - 3u * qu1) - 1;
        const uint qu2 = (qu1 * 171u) >> 9; const int tu2 = int(qu1 - 3u * qu2) - 1;
        const uint qu3 = (qu2 * 171u) >> 9; const int tu3 = int(qu2 - 3u * qu3) - 1;
        const int tu4 = int(qu3) - 1;

        if (k0 + 4u < K && rem + 4u < GS) {
            const float x0 = float(x_row[k0]);
            const float x1 = float(x_row[k0 + 1u]);
            const float x2 = float(x_row[k0 + 2u]);
            const float x3 = float(x_row[k0 + 3u]);
            const float x4 = float(x_row[k0 + 4u]);
            acc_g += (float(tg0)*x0 + float(tg1)*x1 + float(tg2)*x2 + float(tg3)*x3 + float(tg4)*x4) * float(sg_row[g0]);
            acc_u += (float(tu0)*x0 + float(tu1)*x1 + float(tu2)*x2 + float(tu3)*x3 + float(tu4)*x4) * float(su_row[g0]);
        } else {
            const int tgs[5] = {tg0, tg1, tg2, tg3, tg4};
            const int tus[5] = {tu0, tu1, tu2, tu3, tu4};
            for (uint j = 0u; j < 5u; ++j) {
                const uint k = k0 + j;
                if (k < K) {
                    const float xv = float(x_row[k]);
                    const uint gi = k / GS;
                    acc_g += float(tgs[j]) * xv * float(sg_row[gi]);
                    acc_u += float(tus[j]) * xv * float(su_row[gi]);
                }
            }
        }
    }

    const float g_val = simd_sum(acc_g);
    const float u_val = simd_sum(acc_u);
    if (lid == 0u) {
        const float silu_g = g_val / (1.0f + metal::exp(-g_val));
        out[ulong(p) * N_out + out_row] = X_T(silu_g * u_val);
    }
"""


_TRIT5_METAL_BODY_GS128 = r"""
    const uint lid = thread_position_in_grid.x;      // 0..31 (simd lane)
    const uint out_row = thread_position_in_grid.y;  // 0..N_out-1
    const uint p = thread_position_in_grid.z;        // 0..P-1

    const uint K = params[0];
    const uint N_out = params[1];
    const uint K_bytes = params[2];
    if (out_row >= N_out) return;

    const uint n_groups = K >> 7;
    const uint e = expert_indices[p];
    const ulong row_off = ulong(e) * N_out + out_row;
    const device X_T* x_row = x + ulong(p) * K;
    const device uchar* w_row = w_trit5 + row_off * K_bytes;
    const device S_T* s_row = scales + row_off * n_groups;

    float acc = 0.0f;
    for (uint b = lid; b < K_bytes; b += 32u) {
        const uint k0 = b * 5u;
        const uint g0 = k0 >> 7;
        const uint rem = k0 & 127u;
        const uint c0 = uint(w_row[b]);
        const uint q0 = (c0 * 171u) >> 9; const int t0 = int(c0 - 3u * q0) - 1;
        const uint q1 = (q0 * 171u) >> 9; const int t1 = int(q0 - 3u * q1) - 1;
        const uint q2 = (q1 * 171u) >> 9; const int t2 = int(q1 - 3u * q2) - 1;
        const uint q3 = (q2 * 171u) >> 9; const int t3 = int(q2 - 3u * q3) - 1;
        const int t4 = int(q3) - 1;

        const float x0 = float(x_row[k0]);
        const float x1 = float(x_row[k0 + 1u]);
        const float x2 = float(x_row[k0 + 2u]);
        const float x3 = float(x_row[k0 + 3u]);
        const float x4 = float(x_row[k0 + 4u]);
        if (rem < 124u) {
            acc += (float(t0) * x0 + float(t1) * x1 + float(t2) * x2 + float(t3) * x3 + float(t4) * x4) * float(s_row[g0]);
        } else {
            const float s0 = float(s_row[g0]);
            const float s1 = float(s_row[g0 + 1u]);
            acc += float(t0) * x0 * s0
                 + float(t1) * x1 * (rem < 127u ? s0 : s1)
                 + float(t2) * x2 * (rem < 126u ? s0 : s1)
                 + float(t3) * x3 * (rem < 125u ? s0 : s1)
                 + float(t4) * x4 * s1;
        }
    }

    const float total = simd_sum(acc);
    if (lid == 0u) {
        out[ulong(p) * N_out + out_row] = X_T(total);
    }
"""

_TRIT5_GATE_UP_SILU_BODY_GS128 = r"""
    const uint lid = thread_position_in_grid.x;      // 0..31 (simd lane)
    const uint out_row = thread_position_in_grid.y;  // 0..N_out-1
    const uint p = thread_position_in_grid.z;        // 0..P-1

    const uint K = params[0];
    const uint N_out = params[1];
    const uint K_bytes = params[2];
    if (out_row >= N_out) return;

    const uint n_groups = K >> 7;
    const uint e = expert_indices[p];
    const ulong row_off = ulong(e) * N_out + out_row;
    const device X_T* x_row = x + ulong(p) * K;
    const device uchar* wg_row = wg_trit5 + row_off * K_bytes;
    const device S_T* sg_row = sg_scales + row_off * n_groups;
    const device uchar* wu_row = wu_trit5 + row_off * K_bytes;
    const device S_T* su_row = su_scales + row_off * n_groups;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = lid; b < K_bytes; b += 32u) {
        const uint k0 = b * 5u;
        const uint g0 = k0 >> 7;
        const uint rem = k0 & 127u;

        const uint cg = uint(wg_row[b]);
        const uint qg0 = (cg * 171u) >> 9;  const int tg0 = int(cg - 3u * qg0) - 1;
        const uint qg1 = (qg0 * 171u) >> 9; const int tg1 = int(qg0 - 3u * qg1) - 1;
        const uint qg2 = (qg1 * 171u) >> 9; const int tg2 = int(qg1 - 3u * qg2) - 1;
        const uint qg3 = (qg2 * 171u) >> 9; const int tg3 = int(qg2 - 3u * qg3) - 1;
        const int tg4 = int(qg3) - 1;

        const uint cu = uint(wu_row[b]);
        const uint qu0 = (cu * 171u) >> 9;  const int tu0 = int(cu - 3u * qu0) - 1;
        const uint qu1 = (qu0 * 171u) >> 9; const int tu1 = int(qu0 - 3u * qu1) - 1;
        const uint qu2 = (qu1 * 171u) >> 9; const int tu2 = int(qu1 - 3u * qu2) - 1;
        const uint qu3 = (qu2 * 171u) >> 9; const int tu3 = int(qu2 - 3u * qu3) - 1;
        const int tu4 = int(qu3) - 1;

        const float x0 = float(x_row[k0]);
        const float x1 = float(x_row[k0 + 1u]);
        const float x2 = float(x_row[k0 + 2u]);
        const float x3 = float(x_row[k0 + 3u]);
        const float x4 = float(x_row[k0 + 4u]);
        if (rem < 124u) {
            acc_g += (float(tg0) * x0 + float(tg1) * x1 + float(tg2) * x2 + float(tg3) * x3 + float(tg4) * x4) * float(sg_row[g0]);
            acc_u += (float(tu0) * x0 + float(tu1) * x1 + float(tu2) * x2 + float(tu3) * x3 + float(tu4) * x4) * float(su_row[g0]);
        } else {
            const float sg0 = float(sg_row[g0]), sg1 = float(sg_row[g0 + 1u]);
            const float su0 = float(su_row[g0]), su1 = float(su_row[g0 + 1u]);
            acc_g += float(tg0) * x0 * sg0
                   + float(tg1) * x1 * (rem < 127u ? sg0 : sg1)
                   + float(tg2) * x2 * (rem < 126u ? sg0 : sg1)
                   + float(tg3) * x3 * (rem < 125u ? sg0 : sg1)
                   + float(tg4) * x4 * sg1;
            acc_u += float(tu0) * x0 * su0
                   + float(tu1) * x1 * (rem < 127u ? su0 : su1)
                   + float(tu2) * x2 * (rem < 126u ? su0 : su1)
                   + float(tu3) * x3 * (rem < 125u ? su0 : su1)
                   + float(tu4) * x4 * su1;
        }
    }

    const float g_val = simd_sum(acc_g);
    const float u_val = simd_sum(acc_u);
    if (lid == 0u) {
        const float silu_g = g_val / (1.0f + metal::exp(-g_val));
        out[ulong(p) * N_out + out_row] = X_T(silu_g * u_val);
    }
"""

_DT_COMBINE_BODY = r"""
    const uint col = thread_position_in_grid.x;  // 0..H-1
    const uint m = thread_position_in_grid.y;    // 0..M-1
    const uint H = params[0];
    const uint K = params[1];
    if (col >= H) return;
    float acc = 0.0f;
    const uint base = m * K;
    for (uint k = 0u; k < K; ++k) {
        const int idx = src_map[base + k];
        const float w = float(weights[base + k]);
        const float v = (idx >= 0)
            ? float(y_hot[ulong(idx) * H + col])
            : float(y_shd[ulong(-idx - 1) * H + col]);
        acc += v * w;
    }
    out[ulong(m) * H + col] = X_T(acc);
"""


@lru_cache(maxsize=8)
def _build_kernel(x_dtype: mx.Dtype, s_dtype: mx.Dtype, gs128_exact: bool = False):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    header = f"typedef {x_name} X_T;\ntypedef {s_name} S_T;\n"
    suffix = "_gs128" if gs128_exact else ""
    return mx.fast.metal_kernel(
        name=f"mtplx_trit5_gather_qmm{suffix}_{x_name}_{s_name}",
        input_names=["x", "w_trit5", "scales", "expert_indices", "params"],
        output_names=["out"],
        header=header,
        source=_TRIT5_METAL_BODY_GS128 if gs128_exact else _TRIT5_METAL_BODY,
    )


@lru_cache(maxsize=8)
def _build_gate_up_kernel(x_dtype: mx.Dtype, s_dtype: mx.Dtype, gs128_exact: bool = False):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    header = f"typedef {x_name} X_T;\ntypedef {s_name} S_T;\n"
    suffix = "_gs128" if gs128_exact else ""
    return mx.fast.metal_kernel(
        name=f"mtplx_trit5_gate_up_silu{suffix}_{x_name}_{s_name}",
        input_names=["x", "wg_trit5", "sg_scales", "wu_trit5", "su_scales", "expert_indices", "params"],
        output_names=["out"],
        header=header,
        source=_TRIT5_GATE_UP_SILU_BODY_GS128 if gs128_exact else _TRIT5_GATE_UP_SILU_BODY,
    )


@lru_cache(maxsize=4)
def _build_combine_kernel(x_dtype: mx.Dtype):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    return mx.fast.metal_kernel(
        name=f"mtplx_dt_weighted_combine_{x_name}",
        input_names=["y_hot", "y_shd", "weights", "src_map", "params"],
        output_names=["out"],
        header=f"typedef {x_name} X_T;\n",
        source=_DT_COMBINE_BODY,
    )


def dual_tier_weighted_combine(
    y_hot: mx.array,
    y_shd: mx.array,
    weights: mx.array,
    src_map: mx.array,
    *,
    M: int,
    K: int,
) -> mx.array:
    """Single-launch Metal kernel combining hot + shadow expert outputs directly into ``[M, H]``."""
    H = int(y_hot.shape[-1])
    w_c = mx.contiguous(weights.astype(y_hot.dtype).reshape(-1))
    s_c = mx.contiguous(src_map.astype(mx.int32).reshape(-1))
    params = mx.array([H, int(K)], dtype=mx.uint32)
    kernel = _build_combine_kernel(y_hot.dtype)
    tg_x = 256 if (H % 256 == 0) else 64
    (out,) = kernel(
        inputs=[mx.contiguous(y_hot), mx.contiguous(y_shd), w_c, s_c, params],
        grid=(H, int(M), 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(int(M), H)],
        output_dtypes=[y_hot.dtype],
    )
    return out


def trit5_gather_qmm(
    x: mx.array,
    w_trit5: mx.array,
    scales: mx.array,
    expert_indices: mx.array,
    *,
    group_size: int = 128,
) -> mx.array:
    """Compute ``y[p] = x[p] @ dequant_trit5(w_trit5[expert_indices[p]], scales[expert_indices[p]]).T``."""
    if x.ndim != 2:
        raise ValueError(f"trit5_gather_qmm expects 2D x [P, K], got {x.shape}")
    P, K = int(x.shape[0]), int(x.shape[1])
    N_out = int(w_trit5.shape[1])
    K_bytes = int(w_trit5.shape[2])
    if P == 0:
        return mx.zeros((0, N_out), dtype=x.dtype)
    if K_bytes < (K + 4) // 5:
        raise ValueError(f"w_trit5 K_bytes={K_bytes} too small for K={K}")

    x_c = mx.contiguous(x)
    e_u32 = mx.contiguous(expert_indices.astype(mx.uint32).reshape(-1))
    gs128_exact = (int(group_size) == 128) and (K % 5 == 0) and (K % 128 == 0) and (K_bytes == K // 5)
    params = mx.array([K, N_out, K_bytes, int(group_size)], dtype=mx.uint32)
    tg_y = 4 if (N_out % 4 == 0) else 1
    kernel = _build_kernel(x_c.dtype, scales.dtype, gs128_exact)
    (out,) = kernel(
        inputs=[x_c, w_trit5, scales, e_u32, params],
        grid=(32, N_out, P),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(P, N_out)],
        output_dtypes=[x_c.dtype],
    )
    return out


def trit5_gate_up_silu(
    x: mx.array,
    wg_trit5: mx.array,
    sg_scales: mx.array,
    wu_trit5: mx.array,
    su_scales: mx.array,
    expert_indices: mx.array,
    *,
    group_size: int = 128,
) -> mx.array:
    """Fused single-launch ``silu(x @ W_gate^T) * (x @ W_up^T)`` over ``trit5`` shadows."""
    if x.ndim != 2:
        raise ValueError(f"trit5_gate_up_silu expects 2D x [P, K], got {x.shape}")
    P, K = int(x.shape[0]), int(x.shape[1])
    N_out = int(wg_trit5.shape[1])
    K_bytes = int(wg_trit5.shape[2])
    if P == 0:
        return mx.zeros((0, N_out), dtype=x.dtype)
    x_c = mx.contiguous(x)
    e_u32 = mx.contiguous(expert_indices.astype(mx.uint32).reshape(-1))
    gs128_exact = (int(group_size) == 128) and (K % 5 == 0) and (K % 128 == 0) and (K_bytes == K // 5)
    params = mx.array([K, N_out, K_bytes, int(group_size)], dtype=mx.uint32)
    tg_y = 4 if (N_out % 4 == 0) else 1
    kernel = _build_gate_up_kernel(x_c.dtype, sg_scales.dtype, gs128_exact)
    (out,) = kernel(
        inputs=[x_c, wg_trit5, sg_scales, wu_trit5, su_scales, e_u32, params],
        grid=(32, N_out, P),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(P, N_out)],
        output_dtypes=[x_c.dtype],
    )
    return out


_TRIT5_UNPACK_BODY = r"""
    const uint b = thread_position_in_grid.x;        // 0..K_bytes-1
    const uint out_row = thread_position_in_grid.y;  // 0..N_out-1
    const uint c_idx = thread_position_in_grid.z;    // 0..C-1

    const uint K = params[0];
    const uint N_out = params[1];
    const uint K_bytes = params[2];
    const uint GS = params[3];
    if (b >= K_bytes || out_row >= N_out) return;

    const uint n_groups = K / GS;
    const uint e = expert_ids[c_idx];
    const ulong src_row = ulong(e) * N_out + out_row;
    const uint code = uint(w_trit5[src_row * K_bytes + b]);
    const uint q0 = (code * 171u) >> 9; const int t0 = int(code - 3u * q0) - 1;
    const uint q1 = (q0 * 171u) >> 9;   const int t1 = int(q0 - 3u * q1) - 1;
    const uint q2 = (q1 * 171u) >> 9;   const int t2 = int(q1 - 3u * q2) - 1;
    const uint q3 = (q2 * 171u) >> 9;   const int t3 = int(q2 - 3u * q3) - 1;
    const int t4 = int(q3) - 1;

    const device S_T* s_row = scales + src_row * n_groups;
    device O_T* dst = out + (ulong(c_idx) * N_out + out_row) * K;
    const uint k0 = b * 5u;
    const int ts[5] = {t0, t1, t2, t3, t4};
    #pragma unroll
    for (uint j = 0u; j < 5u; ++j) {
        const uint k = k0 + j;
        if (k < K) {
            dst[k] = O_T(float(ts[j]) * float(s_row[k / GS]));
        }
    }
"""


@lru_cache(maxsize=8)
def _build_unpack_kernel(out_dtype: mx.Dtype, s_dtype: mx.Dtype):
    o_name = "bfloat16_t" if out_dtype == mx.bfloat16 else ("half" if out_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    header = f"typedef {o_name} O_T;\ntypedef {s_name} S_T;\n"
    return mx.fast.metal_kernel(
        name=f"mtplx_trit5_unpack_{o_name}_{s_name}",
        input_names=["w_trit5", "scales", "expert_ids", "params"],
        output_names=["out"],
        header=header,
        source=_TRIT5_UNPACK_BODY,
    )


def trit5_unpack_experts(
    w_trit5: mx.array,
    scales: mx.array,
    expert_ids: mx.array,
    *,
    K: int,
    group_size: int = 128,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Unpack ``C = len(expert_ids)`` ``trit5`` experts to ``[C, N_out, K]`` on GPU."""
    e_u32 = mx.contiguous(expert_ids.astype(mx.uint32).reshape(-1))
    C = int(e_u32.shape[0])
    N_out = int(w_trit5.shape[1])
    K_bytes = int(w_trit5.shape[2])
    params = mx.array([int(K), N_out, K_bytes, int(group_size)], dtype=mx.uint32)
    kernel = _build_unpack_kernel(out_dtype, scales.dtype)
    tg_x = min(32, K_bytes)
    tg_y = 4 if (N_out % 4 == 0) else 1
    (out,) = kernel(
        inputs=[w_trit5, scales, e_u32, params],
        grid=(K_bytes, N_out, C),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=[(C, N_out, int(K))],
        output_dtypes=[out_dtype],
    )
    return out


def trit5_swiglu_grouped_prefill(
    x_rows: mx.array,
    expert_ids: list[int] | mx.array,
    wg_trit5: mx.array,
    sg_scales: mx.array,
    wu_trit5: mx.array,
    su_scales: mx.array,
    wd_trit5: mx.array,
    sd_scales: mx.array,
    *,
    group_size: int = 128,
    expert_chunk: int = 32,
) -> mx.array:
    """Expert-grouped AMX/tiled GEMM prefill over ``trit5`` shadows (20-40x faster for P>=128).

    Sorts picks by expert_id and unpacks only ``expert_chunk`` experts at a time
    (~150-200 MB bounded transient RAM) so each expert's weights are read ONCE
    per prefill chunk instead of once per token.
    """
    import numpy as np

    P, H = int(x_rows.shape[0]), int(x_rows.shape[1])
    I = int(wg_trit5.shape[1])
    if P == 0:
        return mx.zeros((0, H), dtype=x_rows.dtype)

    e_np = np.asarray(expert_ids, dtype=np.int32).reshape(-1)
    order = np.argsort(e_np, kind="stable")
    e_sorted = e_np[order]
    uniq_e, split_starts, counts = np.unique(e_sorted, return_index=True, return_counts=True)
    x_sorted = x_rows[mx.array(order.astype(np.uint32))]  # [P, H]

    chunk_outs: list[mx.array] = []
    n_uniq = len(uniq_e)
    for c0 in range(0, n_uniq, expert_chunk):
        c1 = min(n_uniq, c0 + expert_chunk)
        p_start = int(split_starts[c0])
        p_end = int(split_starts[c1]) if c1 < n_uniq else P
        sub_uniq = mx.array(uniq_e[c0:c1].astype(np.uint32))
        # Map sorted expert IDs in this chunk to local [0 .. c1-c0-1]
        local_ids = np.repeat(np.arange(c1 - c0, dtype=np.uint32), counts[c0:c1])
        rhs_idx = mx.array(local_ids)

        wg_bf = trit5_unpack_experts(wg_trit5, sg_scales, sub_uniq, K=H, group_size=group_size, out_dtype=x_rows.dtype)
        wu_bf = trit5_unpack_experts(wu_trit5, su_scales, sub_uniq, K=H, group_size=group_size, out_dtype=x_rows.dtype)
        wd_bf = trit5_unpack_experts(wd_trit5, sd_scales, sub_uniq, K=I, group_size=group_size, out_dtype=x_rows.dtype)

        x_sub = x_sorted[p_start:p_end][:, None, :]  # [P_sub, 1, H]
        g = mx.gather_mm(x_sub, wg_bf.swapaxes(-1, -2), rhs_indices=rhs_idx, sorted_indices=True)
        u = mx.gather_mm(x_sub, wu_bf.swapaxes(-1, -2), rhs_indices=rhs_idx, sorted_indices=True)
        act = (g * mx.sigmoid(g)) * u
        d = mx.gather_mm(act, wd_bf.swapaxes(-1, -2), rhs_indices=rhs_idx, sorted_indices=True).reshape(p_end - p_start, H)
        # Materialize each chunk before unpacking the next so transient bfloat16 weights stay <= ~0.4 GiB
        mx.eval(d)
        chunk_outs.append(d)

    y_sorted = mx.concatenate(chunk_outs, axis=0) if len(chunk_outs) > 1 else chunk_outs[0]
    inv = np.empty_like(order)
    inv[order] = np.arange(P, dtype=order.dtype)
    return y_sorted[mx.array(inv.astype(np.uint32))]


_UNIFIED_GU_BODY = r"""
    const uint lid = thread_position_in_grid.x;      // 0..31
    const uint out_row = thread_position_in_grid.y;  // 0..I-1
    const uint p = thread_position_in_grid.z;        // 0..M*K-1

    const uint K_dim = params[0];     // H
    const uint N_out = params[1];     // I
    const uint K_bytes = params[2];   // H / 5
    const uint top_k = params[3];     // K
    if (out_row >= N_out) return;

    const uint m = p / top_k;
    const uint e = inds[p];
    const int slot = slot_map[e];
    const device X_T* x_row = x + ulong(m) * K_dim;
    float acc_g = 0.0f, acc_u = 0.0f;

    if (slot >= 0) {
        const uint k_words = K_dim >> 3;
        const uint n_groups = K_dim >> 6;
        const ulong row_off = ulong(slot) * N_out + out_row;
        const device uint* wg_w = h_wg + row_off * k_words;
        const device X_T*  wg_s = h_sg + row_off * n_groups;
        const device X_T*  wg_b = h_bg + row_off * n_groups;
        const device uint* wu_w = h_wu + row_off * k_words;
        const device X_T*  wu_s = h_su + row_off * n_groups;
        const device X_T*  wu_b = h_bu + row_off * n_groups;

        for (uint w = lid; w < k_words; w += 32u) {
            const uint k0 = w << 3;
            const uint g = w >> 3;
            const uint pg = wg_w[w];
            const uint pu = wu_w[w];
            const float sg = float(wg_s[g]), bg = float(wg_b[g]);
            const float su = float(wu_s[g]), bu = float(wu_b[g]);
            float dg = 0.0f, du = 0.0f, sx = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const float xv = float(x_row[k0 + j]);
                sx += xv;
                dg += float((pg >> (j * 4u)) & 0xFu) * xv;
                du += float((pu >> (j * 4u)) & 0xFu) * xv;
            }
            acc_g += dg * sg + sx * bg;
            acc_u += du * su + sx * bu;
        }
    } else {
        const uint n_groups = K_dim >> 7;
        const ulong row_off = ulong(e) * N_out + out_row;
        const device uchar* wg_row = s_wg + row_off * K_bytes;
        const device S_T* sg_row = s_sg + row_off * n_groups;
        const device uchar* wu_row = s_wu + row_off * K_bytes;
        const device S_T* su_row = s_su + row_off * n_groups;

        for (uint b = lid; b < K_bytes; b += 32u) {
            const uint k0 = b * 5u;
            const uint g0 = k0 >> 7;
            const uint rem = k0 & 127u;
            const uint cg = uint(wg_row[b]);
            const uint qg0 = (cg * 171u) >> 9;  const int tg0 = int(cg - 3u * qg0) - 1;
            const uint qg1 = (qg0 * 171u) >> 9; const int tg1 = int(qg0 - 3u * qg1) - 1;
            const uint qg2 = (qg1 * 171u) >> 9; const int tg2 = int(qg1 - 3u * qg2) - 1;
            const uint qg3 = (qg2 * 171u) >> 9; const int tg3 = int(qg2 - 3u * qg3) - 1;
            const int tg4 = int(qg3) - 1;
            const uint cu = uint(wu_row[b]);
            const uint qu0 = (cu * 171u) >> 9;  const int tu0 = int(cu - 3u * qu0) - 1;
            const uint qu1 = (qu0 * 171u) >> 9; const int tu1 = int(qu0 - 3u * qu1) - 1;
            const uint qu2 = (qu1 * 171u) >> 9; const int tu2 = int(qu1 - 3u * qu2) - 1;
            const uint qu3 = (qu2 * 171u) >> 9; const int tu3 = int(qu2 - 3u * qu3) - 1;
            const int tu4 = int(qu3) - 1;
            const float x0 = float(x_row[k0]), x1 = float(x_row[k0 + 1u]), x2 = float(x_row[k0 + 2u]), x3 = float(x_row[k0 + 3u]), x4 = float(x_row[k0 + 4u]);
            if (rem < 124u) {
                acc_g += (float(tg0) * x0 + float(tg1) * x1 + float(tg2) * x2 + float(tg3) * x3 + float(tg4) * x4) * float(sg_row[g0]);
                acc_u += (float(tu0) * x0 + float(tu1) * x1 + float(tu2) * x2 + float(tu3) * x3 + float(tu4) * x4) * float(su_row[g0]);
            } else {
                const float sg0 = float(sg_row[g0]), sg1 = float(sg_row[g0 + 1u]);
                const float su0 = float(su_row[g0]), su1 = float(su_row[g0 + 1u]);
                acc_g += float(tg0) * x0 * sg0 + float(tg1) * x1 * (rem < 127u ? sg0 : sg1) + float(tg2) * x2 * (rem < 126u ? sg0 : sg1) + float(tg3) * x3 * (rem < 125u ? sg0 : sg1) + float(tg4) * x4 * sg1;
                acc_u += float(tu0) * x0 * su0 + float(tu1) * x1 * (rem < 127u ? su0 : su1) + float(tu2) * x2 * (rem < 126u ? su0 : su1) + float(tu3) * x3 * (rem < 125u ? su0 : su1) + float(tu4) * x4 * su1;
            }
        }
    }
    const float g_val = simd_sum(acc_g), u_val = simd_sum(acc_u);
    if (lid == 0u) {
        out[ulong(p) * N_out + out_row] = X_T((g_val / (1.0f + metal::exp(-g_val))) * u_val);
    }
"""

_UNIFIED_DN_BODY = r"""
    const uint lid = thread_position_in_grid.x;      // 0..31
    const uint out_row = thread_position_in_grid.y;  // 0..H-1
    const uint m = thread_position_in_grid.z;        // 0..M-1

    const uint K_dim = params[0];     // I
    const uint N_out = params[1];     // H
    const uint K_bytes = params[2];   // I / 5
    const uint top_k = params[3];     // K
    if (out_row >= N_out) return;

    const uint k_words = K_dim >> 3;
    const uint n_groups4 = K_dim >> 6;
    const uint n_groups5 = K_dim >> 7;
    const uint base_p = m * top_k;
    float total_acc = 0.0f;

    for (uint ki = 0u; ki < top_k; ++ki) {
        const uint p = base_p + ki;
        const uint e = inds[p];
        const int slot = slot_map[e];
        const float rw = float(weights[p]);
        const device X_T* x_row = act + ulong(p) * K_dim;
        float acc = 0.0f;

        if (slot >= 0) {
            const ulong row_off = ulong(slot) * N_out + out_row;
            const device uint* wd_w = h_wd + row_off * k_words;
            const device X_T*  wd_s = h_sd + row_off * n_groups4;
            const device X_T*  wd_b = h_bd + row_off * n_groups4;
            for (uint w = lid; w < k_words; w += 32u) {
                const uint k0 = w << 3;
                const uint g = w >> 3;
                const uint pd = wd_w[w];
                const float sd = float(wd_s[g]), bd = float(wd_b[g]);
                float dd = 0.0f, sx = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float xv = float(x_row[k0 + j]);
                    sx += xv;
                    dd += float((pd >> (j * 4u)) & 0xFu) * xv;
                }
                acc += dd * sd + sx * bd;
            }
        } else {
            const ulong row_off = ulong(e) * N_out + out_row;
            const device uchar* w_row = s_wd + row_off * K_bytes;
            const device S_T* s_row = s_sd + row_off * n_groups5;
            for (uint b = lid; b < K_bytes; b += 32u) {
                const uint k0 = b * 5u;
                const uint g0 = k0 >> 7;
                const uint rem = k0 & 127u;
                const uint c0 = uint(w_row[b]);
                const uint q0 = (c0 * 171u) >> 9; const int t0 = int(c0 - 3u * q0) - 1;
                const uint q1 = (q0 * 171u) >> 9; const int t1 = int(q0 - 3u * q1) - 1;
                const uint q2 = (q1 * 171u) >> 9; const int t2 = int(q1 - 3u * q2) - 1;
                const uint q3 = (q2 * 171u) >> 9; const int t3 = int(q2 - 3u * q3) - 1;
                const int t4 = int(q3) - 1;
                const float x0 = float(x_row[k0]), x1 = float(x_row[k0 + 1u]), x2 = float(x_row[k0 + 2u]), x3 = float(x_row[k0 + 3u]), x4 = float(x_row[k0 + 4u]);
                if (rem < 124u) {
                    acc += (float(t0) * x0 + float(t1) * x1 + float(t2) * x2 + float(t3) * x3 + float(t4) * x4) * float(s_row[g0]);
                } else {
                    const float s0 = float(s_row[g0]), s1 = float(s_row[g0 + 1u]);
                    acc += float(t0) * x0 * s0 + float(t1) * x1 * (rem < 127u ? s0 : s1) + float(t2) * x2 * (rem < 126u ? s0 : s1) + float(t3) * x3 * (rem < 125u ? s0 : s1) + float(t4) * x4 * s1;
                }
            }
        }
        total_acc += acc * rw;
    }
    const float final_val = simd_sum(total_acc);
    if (lid == 0u) {
        const ulong dst = ulong(m) * N_out + out_row;
        const float add_v = HAS_SHARED ? float(shared_out[dst]) : 0.0f;
        out[dst] = X_T(final_val + add_v);
    }
"""


_UNIFIED_GU_V9_BODY = r"""
    const uint lid = thread_position_in_grid.x;
    const uint sub_lane = lid & 7u;
    const uint sub_row = lid >> 3;
    const uint out_row = thread_position_in_grid.y * 4u + sub_row;
    const uint p = thread_position_in_grid.z;
    const uint K_dim = params[0], N_out = params[1], K_bytes = params[2], top_k = params[3];
    if (out_row >= N_out) return;

    const uint m = p / top_k;
    const uint e = inds[p];
    const int slot = slot_map[e];
    const device X_T* x_row = x + ulong(m) * K_dim;
    float ag = 0.0f, au = 0.0f;

    if (slot >= 0) {
        const uint k_words = K_dim >> 3;
        const uint k_u4 = k_words >> 2;
        const uint n_groups = K_dim >> 6;
        const ulong row_off = ulong(slot) * N_out + out_row;
        const device uint4* wg_w = (const device uint4*)(h_wg + row_off * k_words);
        const device uint4* wu_w = (const device uint4*)(h_wu + row_off * k_words);
        const device X_T* wg_s = h_sg + row_off * n_groups;
        const device X_T* wg_b = h_bg + row_off * n_groups;
        const device X_T* wu_s = h_su + row_off * n_groups;
        const device X_T* wu_b = h_bu + row_off * n_groups;
        for (uint q = sub_lane; q < k_u4; q += 8u) {
            const uint k0 = q << 5;
            const uint g = q >> 1;
            const uint4 pg = wg_w[q], pu = wu_w[q];
            float dg = 0.0f, du = 0.0f, sx = 0.0f;
            const uint wg_arr[4] = {pg.x, pg.y, pg.z, pg.w};
            const uint wu_arr[4] = {pu.x, pu.y, pu.z, pu.w};
            #pragma unroll
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint G0 = wg_arr[wi], U0 = wu_arr[wi];
                const uint base = k0 + (wi << 3);
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const float xv = float(x_row[base + j]);
                    sx += xv;
                    const uint sh = j * 4u;
                    dg += float((G0 >> sh) & 15u) * xv;
                    du += float((U0 >> sh) & 15u) * xv;
                }
            }
            ag += dg * float(wg_s[g]) + sx * float(wg_b[g]);
            au += du * float(wu_s[g]) + sx * float(wu_b[g]);
        }
    } else {
        const uint n_groups = K_dim >> 7;
        const uint n_b4 = K_bytes >> 2;
        const ulong row_off = ulong(e) * N_out + out_row;
        const device uchar4* wg_b4 = (const device uchar4*)(s_wg + row_off * K_bytes);
        const device uchar4* wu_b4 = (const device uchar4*)(s_wu + row_off * K_bytes);
        const device S_T* sg_r = s_sg + row_off * n_groups;
        const device S_T* su_r = s_su + row_off * n_groups;
        const device half4* lut_h4 = (const device half4*)lut;
        for (uint q = sub_lane; q < n_b4; q += 8u) {
            const uchar4 bg = wg_b4[q], bu = wu_b4[q];
            const uchar cg_a[4] = {bg.x, bg.y, bg.z, bg.w};
            const uchar cu_a[4] = {bu.x, bu.y, bu.z, bu.w};
            const uint b_base = q << 2;
            for (uint bi = 0u; bi < 4u; ++bi) {
                const uint k0 = (b_base + bi) * 5u;
                const uint g0 = k0 >> 7;
                const uint rem = k0 & 127u;
                const half4 xv = half4(half(x_row[k0]), half(x_row[k0+1u]), half(x_row[k0+2u]), half(x_row[k0+3u]));
                const half x4 = half(x_row[k0+4u]);
                const uint cg = uint(cg_a[bi]), cu = uint(cu_a[bi]);
                const half4 ga = lut_h4[cg*2u]; const half gb = lut_h4[cg*2u+1u].x;
                const half4 ua = lut_h4[cu*2u]; const half ub = lut_h4[cu*2u+1u].x;
                if (rem < 124u) {
                    ag += float(metal::dot(ga, xv) + gb * x4) * float(sg_r[g0]);
                    au += float(metal::dot(ua, xv) + ub * x4) * float(su_r[g0]);
                } else {
                    const float sg0=float(sg_r[g0]), sg1=float(sg_r[g0+1u]), su0=float(su_r[g0]), su1=float(su_r[g0+1u]);
                    ag += float(ga.x*xv.x)*sg0 + float(ga.y*xv.y)*(rem<127u?sg0:sg1) + float(ga.z*xv.z)*(rem<126u?sg0:sg1) + float(ga.w*xv.w)*(rem<125u?sg0:sg1) + float(gb*x4)*sg1;
                    au += float(ua.x*xv.x)*su0 + float(ua.y*xv.y)*(rem<127u?su0:su1) + float(ua.z*xv.z)*(rem<126u?su0:su1) + float(ua.w*xv.w)*(rem<125u?su0:su1) + float(ub*x4)*su1;
                }
            }
        }
    }
    ag += simd_shuffle_xor(ag, 4u); au += simd_shuffle_xor(au, 4u);
    ag += simd_shuffle_xor(ag, 2u); au += simd_shuffle_xor(au, 2u);
    ag += simd_shuffle_xor(ag, 1u); au += simd_shuffle_xor(au, 1u);
    if (sub_lane == 0u) {
        out[ulong(p) * N_out + out_row] = X_T((ag / (1.0f + metal::exp(-ag))) * au);
    }
"""

_UNIFIED_DN_V9_BODY = r"""
    const uint lid = thread_position_in_grid.x;
    const uint sub_lane = lid & 3u;
    const uint sub_row = lid >> 2;
    const uint out_row = thread_position_in_grid.y * 8u + sub_row;
    const uint m = thread_position_in_grid.z;
    const uint K_dim = params[0], N_out = params[1], K_bytes = params[2], top_k = params[3];
    if (out_row >= N_out) return;

    const uint k_words = K_dim >> 3;
    const uint k_u4 = k_words >> 2;
    const uint n_groups4 = K_dim >> 6;
    const uint n_groups5 = K_dim >> 7;
    const uint n_b4 = K_bytes >> 2;
    const uint base_p = m * top_k;
    const device half4* lut_h4 = (const device half4*)lut;
    float total_acc = 0.0f;

    for (uint ki = 0u; ki < top_k; ++ki) {
        const uint p = base_p + ki;
        const uint e = inds[p];
        const int slot = slot_map[e];
        const float rw = float(weights[p]);
        const device X_T* x_row = act + ulong(p) * K_dim;
        float acc = 0.0f;

        if (slot >= 0) {
            const ulong row_off = ulong(slot) * N_out + out_row;
            const device uint4* wd_w = (const device uint4*)(h_wd + row_off * k_words);
            const device X_T* wd_s = h_sd + row_off * n_groups4;
            const device X_T* wd_b = h_bd + row_off * n_groups4;
            for (uint q = sub_lane; q < k_u4; q += 4u) {
                const uint k0 = q << 5;
                const uint g = q >> 1;
                const uint4 pd = wd_w[q];
                float dd = 0.0f, sx = 0.0f;
                const uint wd_arr[4] = {pd.x, pd.y, pd.z, pd.w};
                #pragma unroll
                for (uint wi = 0u; wi < 4u; ++wi) {
                    const uint W0 = wd_arr[wi];
                    const uint base = k0 + (wi << 3);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        const float xv = float(x_row[base + j]);
                        sx += xv;
                        dd += float((W0 >> (j * 4u)) & 15u) * xv;
                    }
                }
                acc += dd * float(wd_s[g]) + sx * float(wd_b[g]);
            }
        } else {
            const ulong row_off = ulong(e) * N_out + out_row;
            const device uchar4* w_b4 = (const device uchar4*)(s_wd + row_off * K_bytes);
            const device S_T* s_r = s_sd + row_off * n_groups5;
            for (uint q = sub_lane; q < n_b4; q += 4u) {
                const uchar4 bw = w_b4[q];
                const uchar c_a[4] = {bw.x, bw.y, bw.z, bw.w};
                const uint b_base = q << 2;
                for (uint bi = 0u; bi < 4u; ++bi) {
                    const uint k0 = (b_base + bi) * 5u;
                    const uint g0 = k0 >> 7;
                    const uint rem = k0 & 127u;
                    const half4 xv = half4(half(x_row[k0]), half(x_row[k0+1u]), half(x_row[k0+2u]), half(x_row[k0+3u]));
                    const half x4 = half(x_row[k0+4u]);
                    const uint cv = uint(c_a[bi]);
                    const half4 la = lut_h4[cv*2u]; const half lb = lut_h4[cv*2u+1u].x;
                    if (rem < 124u) {
                        acc += float(metal::dot(la, xv) + lb * x4) * float(s_r[g0]);
                    } else {
                        const float s0=float(s_r[g0]), s1=float(s_r[g0+1u]);
                        acc += float(la.x*xv.x)*s0 + float(la.y*xv.y)*(rem<127u?s0:s1) + float(la.z*xv.z)*(rem<126u?s0:s1) + float(la.w*xv.w)*(rem<125u?s0:s1) + float(lb*x4)*s1;
                    }
                }
            }
        }
        total_acc += acc * rw;
    }
    total_acc += simd_shuffle_xor(total_acc, 2u);
    total_acc += simd_shuffle_xor(total_acc, 1u);
    if (sub_lane == 0u) {
        const ulong dst = ulong(m) * N_out + out_row;
        const float add_v = HAS_SHARED ? float(shared_out[dst]) : 0.0f;
        out[dst] = X_T(total_acc + add_v);
    }
"""


@lru_cache(maxsize=1)
def _trit5_half4_lut() -> mx.array:
    """256x8 float16 lookup table mapping each base-3 byte to 5 exact trits {-1, 0, +1}."""
    import numpy as np

    lut_np = np.zeros((256, 8), dtype=np.float16)
    for c in range(256):
        v = c if c < 243 else 121
        for j in range(5):
            lut_np[c, j] = (v % 3) - 1
            v //= 3
    arr = mx.array(lut_np)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=8)
def _build_unified_gu_v9_kernel(x_dtype: mx.Dtype, s_dtype: mx.Dtype):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    header = f"typedef {x_name} X_T;\ntypedef {s_name} S_T;\n"
    return mx.fast.metal_kernel(
        name=f"mtplx_dt_unified_gu_v9_{x_name}_{s_name}",
        input_names=[
            "x", "inds", "slot_map",
            "h_wg", "h_sg", "h_bg", "h_wu", "h_su", "h_bu",
            "s_wg", "s_sg", "s_wu", "s_su", "lut", "params",
        ],
        output_names=["out"],
        header=header,
        source=_UNIFIED_GU_V9_BODY,
    )


@lru_cache(maxsize=16)
def _build_unified_dn_v9_kernel(x_dtype: mx.Dtype, s_dtype: mx.Dtype, has_shared: bool = False):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    sh_flag = 1 if has_shared else 0
    header = f"typedef {x_name} X_T;\ntypedef {s_name} S_T;\nconstant constexpr bool HAS_SHARED = {sh_flag};\n"
    return mx.fast.metal_kernel(
        name=f"mtplx_dt_unified_dn_v9_{sh_flag}_{x_name}_{s_name}",
        input_names=[
            "act", "inds", "slot_map", "weights", "shared_out",
            "h_wd", "h_sd", "h_bd", "s_wd", "s_sd", "lut", "params",
        ],
        output_names=["out"],
        header=header,
        source=_UNIFIED_DN_V9_BODY,
    )


@lru_cache(maxsize=8)
def _build_unified_gu_kernel(x_dtype: mx.Dtype, s_dtype: mx.Dtype):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    header = f"typedef {x_name} X_T;\ntypedef {s_name} S_T;\n"
    return mx.fast.metal_kernel(
        name=f"mtplx_dt_unified_gu_{x_name}_{s_name}",
        input_names=[
            "x", "inds", "slot_map",
            "h_wg", "h_sg", "h_bg", "h_wu", "h_su", "h_bu",
            "s_wg", "s_sg", "s_wu", "s_su", "params",
        ],
        output_names=["out"],
        header=header,
        source=_UNIFIED_GU_BODY,
    )


@lru_cache(maxsize=16)
def _build_unified_dn_kernel(x_dtype: mx.Dtype, s_dtype: mx.Dtype, has_shared: bool = False):
    x_name = "bfloat16_t" if x_dtype == mx.bfloat16 else ("half" if x_dtype == mx.float16 else "float")
    s_name = "bfloat16_t" if s_dtype == mx.bfloat16 else ("half" if s_dtype == mx.float16 else "float")
    sh_flag = 1 if has_shared else 0
    header = f"typedef {x_name} X_T;\ntypedef {s_name} S_T;\nconstant constexpr bool HAS_SHARED = {sh_flag};\n"
    return mx.fast.metal_kernel(
        name=f"mtplx_dt_unified_dn_red_{sh_flag}_{x_name}_{s_name}",
        input_names=[
            "act", "inds", "slot_map", "weights", "shared_out",
            "h_wd", "h_sd", "h_bd", "s_wd", "s_sd", "params",
        ],
        output_names=["out"],
        header=header,
        source=_UNIFIED_DN_BODY,
    )


@lru_cache(maxsize=32)
def _cached_params_u32(a: int, b: int, c: int, d: int) -> mx.array:
    arr = mx.array([a, b, c, d], dtype=mx.uint32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=4)
def _dummy_shared_scalar(dtype: mx.Dtype) -> mx.array:
    arr = mx.zeros((1,), dtype=dtype)
    mx.eval(arr)
    return arr


def dual_tier_unified_swiglu(
    x: mx.array,
    inds: mx.array,
    weights: mx.array,
    slot_map: mx.array,
    *,
    h_wg: mx.array,
    h_sg: mx.array,
    h_bg: mx.array,
    h_wu: mx.array,
    h_su: mx.array,
    h_bu: mx.array,
    h_wd: mx.array,
    h_sd: mx.array,
    h_bd: mx.array,
    s_wg: mx.array,
    s_sg: mx.array,
    s_wu: mx.array,
    s_su: mx.array,
    s_wd: mx.array,
    s_sd: mx.array,
    shared_out: mx.array | None = None,
) -> mx.array:
    """Zero-sync GPU-routed Dual-Tier SwiGLU: 4-bit g=64 + trit5 g=128 + K-reduce + optional shared add in 2 launches."""
    M, H = int(x.shape[0]), int(x.shape[1])
    K = int(inds.shape[1])
    I = int(s_wg.shape[1])
    P = M * K
    x_c = mx.contiguous(x)
    inds_u32 = mx.contiguous(inds.astype(mx.uint32).reshape(-1))
    wts_c = mx.contiguous(weights.astype(x_c.dtype).reshape(-1))
    p_gu = _cached_params_u32(H, I, H // 5, K)
    p_dn = _cached_params_u32(I, H, I // 5, K)
    has_sh = shared_out is not None
    sh_buf = mx.contiguous(shared_out.astype(x_c.dtype).reshape(M, H)) if has_sh else _dummy_shared_scalar(x_c.dtype)
    if (H % 160 == 0) and (I % 160 == 0):
        lut = _trit5_half4_lut()
        k_gu = _build_unified_gu_v9_kernel(x_c.dtype, s_sg.dtype)
        k_dn = _build_unified_dn_v9_kernel(x_c.dtype, s_sd.dtype, has_sh)
        gy_gu = (I + 3) // 4
        gy_dn = (H + 7) // 8
        tg_y_gu = 4 if (gy_gu % 4 == 0) else (2 if (gy_gu % 2 == 0) else 1)
        tg_y_dn = 4 if (gy_dn % 4 == 0) else (2 if (gy_dn % 2 == 0) else 1)
        (act,) = k_gu(
            inputs=[
                x_c, inds_u32, slot_map,
                h_wg, h_sg, h_bg, h_wu, h_su, h_bu,
                s_wg, s_sg, s_wu, s_su, lut, p_gu,
            ],
            grid=(32, gy_gu, P),
            threadgroup=(32, tg_y_gu, 1),
            output_shapes=[(P, I)],
            output_dtypes=[x_c.dtype],
        )
        (out,) = k_dn(
            inputs=[
                act, inds_u32, slot_map, wts_c, sh_buf,
                h_wd, h_sd, h_bd, s_wd, s_sd, lut, p_dn,
            ],
            grid=(32, gy_dn, M),
            threadgroup=(32, tg_y_dn, 1),
            output_shapes=[(M, H)],
            output_dtypes=[x_c.dtype],
        )
        return out

    k_gu = _build_unified_gu_kernel(x_c.dtype, s_sg.dtype)
    k_dn = _build_unified_dn_kernel(x_c.dtype, s_sd.dtype, has_sh)
    tg_y_gu = 2 if (I % 2 == 0) else 1
    tg_y_dn = 8 if (H % 8 == 0) else (4 if (H % 4 == 0) else 1)
    (act,) = k_gu(
        inputs=[
            x_c, inds_u32, slot_map,
            h_wg, h_sg, h_bg, h_wu, h_su, h_bu,
            s_wg, s_sg, s_wu, s_su, p_gu,
        ],
        grid=(32, I, P),
        threadgroup=(32, tg_y_gu, 1),
        output_shapes=[(P, I)],
        output_dtypes=[x_c.dtype],
    )
    (out,) = k_dn(
        inputs=[
            act, inds_u32, slot_map, wts_c, sh_buf,
            h_wd, h_sd, h_bd, s_wd, s_sd, p_dn,
        ],
        grid=(32, H, M),
        threadgroup=(32, tg_y_dn, 1),
        output_shapes=[(M, H)],
        output_dtypes=[x_c.dtype],
    )
    return out
