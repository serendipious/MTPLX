# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local MLX Online/Personalized Distillation for MTPLX DFlash2 Block Drafters.

Trains ONLY the lightweight (~754 MB, 5-layer BF16) ``BlockDrafter`` to better
match the frozen target model's (e.g., Qwen4 35B-A3B) exact next-token
distributions on your local codebase — keeping target verification **100%
lossless** (Class A bit-exact at T=0, Class B exact rejection sampling at T>0).

Pipeline:
  1. Collect exact target taps (``spec.tap_layers``) + teacher top-K logits on
     coding files from ``--workspace`` (strictly holding out validation files
     and benchmark files like ``mtplx/runtime.py``).
  2. Optimize ``BlockDrafter`` (freezing the 248K selector codebooks) using
     position-weighted sparse top-K KL-divergence + teacher-argmax cross-entropy
     with MLX AdamW and cosine LR decay.
  3. Select the checkpoint with highest held-out validation acceptance and save
     atomically via ``save_block_drafter()`` so ``MTPLX_BLOCK_DRAFTER=<out>``
     loads it directly.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from mtplx.block_draft.model import (
    BlockDrafter,
    TargetHead,
    load_block_drafter,
    save_block_drafter,
)
from mtplx.block_draft.serve_loop import _forward_prefill_chunk, reduce_widened_tap
from mtplx.repo_suffix_automaton import iter_workspace_source_files

DEFAULT_MODEL = "/Users/ark/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
DEFAULT_OUT_DIR = Path.home() / ".mtplx/drafters/qwen4-35b-distilled"

# Files excluded from training so benchmark prompts stay 100% unseen.
HELD_OUT_BASENAMES = frozenset({"runtime.py"})


@dataclass
class DistillSample:
    token_ids: list[int]          # [T]
    taps: mx.array                # [T, n_taps * H] bfloat16
    teacher_ids: mx.array         # [T, K] int32 (teacher top-K next-token IDs for pos t predicting t+1)
    teacher_probs: mx.array       # [T, K] float16 (normalized teacher top-K probs)


def _resolve_text_model(rt: Any) -> Any:
    m = getattr(rt, "text_model", None) or rt.model
    return getattr(m, "language_model", None) or m


def _extract_taps_and_teacher(
    rt: Any,
    spec: Any,
    token_ids: list[int],
    *,
    top_k: int = 16,
) -> DistillSample:
    """Run one target forward pass capturing exact drafter taps + top-K teacher targets."""
    text_model = _resolve_text_model(rt)
    inner = getattr(text_model, "model", text_model)
    hidden_size = int(spec.hidden_size)
    is_widened = bool(getattr(inner, "hyper_connections", 1) > 1 or getattr(getattr(inner, "args", None), "hyper_connections", 1) > 1)
    tap_layers = tuple(int(i) for i in spec.tap_layers)
    cache = rt.make_cache() if hasattr(rt, "make_cache") else text_model.make_cache()

    chunk_ids = mx.array([token_ids], dtype=mx.int32)
    taps_dict: dict[Any, Any] = {**dict.fromkeys(tap_layers), "_reduced": True}
    logits = _forward_prefill_chunk(
        text_model,
        chunk_ids,
        cache,
        input_embeddings=None,
        emit_logits=True,
        logits_keep=len(token_ids),
        taps=taps_dict,
    )
    assert logits is not None
    # logits: [1, T, V] -> extract top-K teacher distribution per position
    logits_2d = logits[0].astype(mx.float32)  # [T, V]
    k = min(int(top_k), int(logits_2d.shape[-1]))
    top_idx = mx.argpartition(-logits_2d, kth=k - 1, axis=-1)[:, :k]
    top_val = mx.take_along_axis(logits_2d, top_idx, axis=-1)
    order = mx.argsort(-top_val, axis=-1)
    top_idx = mx.take_along_axis(top_idx, order, axis=-1).astype(mx.int32)
    top_val = mx.take_along_axis(top_val, order, axis=-1)
    top_probs = mx.softmax(top_val, axis=-1).astype(mx.float16)

    tap_parts: list[mx.array] = []
    for layer_idx in tap_layers:
        raw = taps_dict[layer_idx]
        if is_widened and raw.ndim == 4:
            raw = reduce_widened_tap(inner, layer_idx, raw, hidden_size=hidden_size, mode="next_attn_hc")
        tap_parts.append(raw[0].astype(mx.bfloat16))
    concat_taps = mx.concatenate(tap_parts, axis=-1)  # [T, n_taps * H]
    mx.eval(concat_taps, top_idx, top_probs)
    del cache, logits, logits_2d, taps_dict
    return DistillSample(
        token_ids=list(token_ids),
        taps=concat_taps,
        teacher_ids=top_idx,
        teacher_probs=top_probs,
    )


def _drafter_block_hidden(
    drafter: BlockDrafter,
    target_head: TargetHead,
    ctx_taps: mx.array,
    anchor_id: int,
) -> mx.array:
    """Differentiable forward pass matching ``BlockDrafter.propose()`` at exact ``spec.block_size``."""
    spec = drafter.spec
    block_size = int(spec.block_size)
    drafter_dt = drafter.hidden_norm.weight.dtype
    ctx_len = int(ctx_taps.shape[0])
    taps_3d = ctx_taps.reshape(1, ctx_len, -1)
    if taps_3d.dtype != drafter_dt:
        taps_3d = taps_3d.astype(drafter_dt)
    context = drafter.hidden_norm(drafter.fc(taps_3d))

    block_ids = mx.array([[int(anchor_id)] + [int(spec.mask_token_id)] * (block_size - 1)], dtype=mx.int32)
    h = mx.stop_gradient(target_head.embed(block_ids))
    if h.dtype != drafter_dt:
        h = h.astype(drafter_dt)

    x = drafter.layers[0].input_layernorm(h)
    residual = h
    row_pos = mx.arange(ctx_len, ctx_len + block_size)[:, None]
    ctx_pos = mx.arange(0, ctx_len)[None, :]
    block_idx = mx.arange(block_size)

    for index, layer in enumerate(drafter.layers):
        ck, cv = layer.self_attn.key_value(context, 0)
        att_spec = spec.layers[index]
        sees_block = (
            block_idx[None, :] <= block_idx[:, None]
            if att_spec.causal
            else mx.ones((block_size, block_size), dtype=mx.bool_)
        )
        if att_spec.window is not None:
            sees_ctx = (row_pos - ctx_pos) < att_spec.window
        else:
            sees_ctx = mx.ones((block_size, ctx_len), dtype=mx.bool_)
        mask = mx.concatenate([sees_ctx, sees_block], axis=1)
        out = layer(x, residual, (ck, cv), ctx_len, mask)
        next_norm = drafter.layers[index + 1].input_layernorm if index + 1 < len(drafter.layers) else drafter.norm
        x = next_norm(out)
        residual = out
    return x[0, 1:]  # [spec.block_size - 1, H]


def _sparse_kl_ce_loss(
    drafter: BlockDrafter,
    target_head: TargetHead,
    sample: DistillSample,
    pos: int,
    *,
    width: int = 4,
    alpha_kl: float = 0.7,
    pairwise_weight: float = 0.5,
) -> mx.array:
    """Position-weighted unary KL+CE + pairwise-selector transition loss at exact ``spec.block_size``."""
    ctx_start = max(0, pos - 256)
    ctx_taps = sample.taps[ctx_start:pos]
    anchor_id = sample.token_ids[pos]
    all_rows = _drafter_block_hidden(drafter, target_head, ctx_taps, anchor_id)  # [block_size - 1, H]

    d = min(int(width) - 1, int(all_rows.shape[0]), len(sample.token_ids) - pos - 1)
    rows = all_rows[:d]
    # Project draft rows through frozen target lm_head -> [D, V]
    logits = target_head.logits(rows.astype(mx.bfloat16)).astype(mx.float32)  # [D, V]
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    t_ids = sample.teacher_ids[pos : pos + d]                         # [D, K]
    t_probs = sample.teacher_probs[pos : pos + d].astype(mx.float32)  # [D, K]
    t_top1 = t_ids[:, 0]                                              # [D]

    d_logp_k = mx.take_along_axis(log_probs, t_ids, axis=-1)          # [D, K]
    kl_per_pos = -mx.sum(t_probs * d_logp_k, axis=-1)                 # [D]
    ce_per_pos = -mx.take_along_axis(log_probs, t_top1[:, None], axis=-1)[:, 0]  # [D]

    weights = mx.array([0.85**i for i in range(d)], dtype=mx.float32)
    weights = weights / mx.sum(weights)
    loss = mx.sum(weights * (alpha_kl * kl_per_pos + (1.0 - alpha_kl) * ce_per_pos))

    # Pairwise selector transition loss: rescore teacher top-K given exact predecessor token
    selector = getattr(drafter, "selector", None)
    if selector is not None and pairwise_weight > 0.0:
        prev_tokens = mx.concatenate(
            [mx.array([int(anchor_id)], dtype=mx.int32), t_top1[:-1]], axis=0
        )  # [D]
        unary_k = mx.take_along_axis(logits, t_ids, axis=-1)  # [D, K]
        projected = selector.row_projection(rows)  # [D, R]
        s_codes = mx.stop_gradient(selector.sender_codes[prev_tokens].astype(projected.dtype))  # [D, R]
        c_codes = mx.stop_gradient(selector.candidate_codes[t_ids].astype(projected.dtype))     # [D, K, R]
        pair_bonus = mx.sum((s_codes * projected)[:, None, :] * c_codes, axis=-1).astype(mx.float32)  # [D, K]
        rescored = unary_k + pair_bonus
        rescored_lp = rescored - mx.logsumexp(rescored, axis=-1, keepdims=True)
        pair_kl = -mx.sum(t_probs * rescored_lp, axis=-1)
        loss = loss + float(pairwise_weight) * mx.sum(weights * pair_kl)
    return loss


def evaluate_acceptance(
    drafter: BlockDrafter,
    target_head: TargetHead,
    val_samples: list[DistillSample],
    *,
    width: int = 4,
    positions_per_sample: int = 16,
) -> dict[str, float]:
    """Measure exact greedy teacher-agreement acceptance (including pairwise selector) on held-out chunks."""
    d = width - 1
    selector = getattr(drafter, "selector", None)
    top_k_sel = int(getattr(drafter.spec, "candidates", 16) or 16)
    total_blocks = 0
    total_accepted = 0
    slot_hits = [0] * d
    for sample in val_samples:
        max_pos = len(sample.token_ids) - int(drafter.spec.block_size) - 1
        if max_pos <= 64:
            continue
        stride = max(1, (max_pos - 64) // max(1, positions_per_sample))
        for pos in range(64, max_pos, stride):
            ctx_start = max(0, pos - 256)
            anchor_id = int(sample.token_ids[pos])
            all_rows = _drafter_block_hidden(
                drafter, target_head, sample.taps[ctx_start:pos], anchor_id
            )
            rows = all_rows[:d]
            logits = target_head.logits(rows.astype(mx.bfloat16)).astype(mx.float32)
            if selector is not None:
                cand_ids = mx.argpartition(-logits, kth=top_k_sel - 1, axis=-1)[:, :top_k_sel]
                unary = mx.take_along_axis(logits, cand_ids, axis=-1)
                projected = selector.row_projection(rows)
                mx.eval(cand_ids, unary, projected)
                # Sequential greedy selection through pairwise transitions (exact live M=4 decode path)
                p_list: list[int] = []
                prev_tok = anchor_id
                for j in range(d):
                    s_code = selector.sender_codes[prev_tok].astype(projected.dtype)
                    c_codes = selector.candidate_codes[cand_ids[j]].astype(projected.dtype)
                    scores = unary[j] + mx.sum((s_code * projected[j])[None, :] * c_codes, axis=-1).astype(mx.float32)
                    best_k = int(mx.argmax(scores).item())
                    tok = int(cand_ids[j, best_k].item())
                    p_list.append(tok)
                    prev_tok = tok
            else:
                preds = mx.argmax(logits, axis=-1)
                mx.eval(preds)
                p_list = preds.tolist()
            t_top1 = sample.teacher_ids[pos : pos + d, 0]
            mx.eval(t_top1)
            t_list = t_top1.tolist()
            total_blocks += 1
            streak = 0
            still_matching = True
            for i in range(d):
                if p_list[i] == t_list[i]:
                    slot_hits[i] += 1
                    if still_matching:
                        streak += 1
                else:
                    still_matching = False
            total_accepted += streak
    denom = max(1, total_blocks)
    return {
        "blocks": total_blocks,
        "mean_accepted_len": round(total_accepted / denom, 4),
        "accept_rate_pct": round(100.0 * total_accepted / (denom * d), 2),
        "slot0_acc_pct": round(100.0 * slot_hits[0] / denom, 2),
        "slot_acc_pct": [round(100.0 * h / denom, 2) for h in slot_hits],
    }


def _collect_coding_chunks(
    workspace: Path,
    tokenizer: Any,
    *,
    num_chunks: int,
    chunk_tokens: int,
    seed: int = 42,
) -> list[list[int]]:
    rng = random.Random(seed)
    files = [
        p
        for p in iter_workspace_source_files(workspace)
        if p.name not in HELD_OUT_BASENAMES and p.suffix.lower() in {".py", ".h", ".mm", ".cpp", ".metal", ".md"}
    ]
    rng.shuffle(files)
    chunks: list[list[int]] = []
    for path in files:
        if len(chunks) >= num_chunks:
            break
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(text) < 1200:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < chunk_tokens + 16:
            continue
        start = rng.randint(0, max(0, len(ids) - chunk_tokens - 1))
        chunks.append([int(t) for t in ids[start : start + chunk_tokens]])
    return chunks


def _clip_grad_norm(grads: Any, max_norm: float = 1.0) -> Any:
    flat = [g for _, g in tree_flatten(grads) if isinstance(g, mx.array)]
    if not flat:
        return grads
    total_sq = mx.sum(mx.stack([mx.sum(g.astype(mx.float32) * g.astype(mx.float32)) for g in flat]))
    norm = mx.sqrt(total_sq + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / norm)
    return tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype) if isinstance(g, mx.array) else g, grads)


def run_distillation(
    *,
    model_path: str = DEFAULT_MODEL,
    workspace: Path = Path("/Users/ark/GitHub/MTPLX"),
    output_dir: Path = DEFAULT_OUT_DIR,
    num_chunks: int = 18,
    chunk_tokens: int = 384,
    steps: int = 240,
    grad_accum: int = 8,
    lr: float = 6e-6,
    width: int = 4,
    trainable_layers: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    os.environ.setdefault("MTPLX_PLE_GPU", "0")
    import mtplx.runtime as rt_mod

    t_all = time.perf_counter()
    print(f"[distill] Loading target model from {model_path} ...", flush=True)
    rt = rt_mod.load(model_path)
    drafter_src = Path(model_path) / "block_drafter"
    # Load in float32 master weights so low-LR AdamW updates never underflow BF16 ULP (~4e-4)
    drafter = load_block_drafter(drafter_src, quant_bits=0, target_dtype=None)
    drafter.apply(lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x)
    mx.eval(drafter.parameters())
    text_model = _resolve_text_model(rt)
    target_head = TargetHead(text_model)

    print(f"[distill] Sampling {num_chunks} coding chunks ({chunk_tokens} tok each) from {workspace} ...", flush=True)
    token_chunks = _collect_coding_chunks(
        workspace, rt.tokenizer, num_chunks=num_chunks, chunk_tokens=chunk_tokens, seed=seed
    )
    if len(token_chunks) < 4:
        raise RuntimeError(f"Not enough source chunks found in {workspace}: got {len(token_chunks)}")

    t0 = time.perf_counter()
    samples: list[DistillSample] = []
    for idx, toks in enumerate(token_chunks):
        samples.append(_extract_taps_and_teacher(rt, drafter.spec, toks, top_k=16))
        if (idx + 1) % 6 == 0 or idx + 1 == len(token_chunks):
            print(f"  extracted {idx + 1}/{len(token_chunks)} teacher tap+logit chunks ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Free heavy 40-layer trunk from RAM — keep only embed_tokens + lm_head via target_head!
    inner = getattr(text_model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        inner.layers = []
    mx.clear_cache()

    val_n = max(3, len(samples) // 5)
    val_samples = samples[:val_n]
    train_samples = samples[val_n:]

    base_val = evaluate_acceptance(drafter, target_head, val_samples, width=width)
    print(f"[distill] Held-out baseline (stock drafter, M={width}): {base_val}", flush=True)

    # Freeze huge 248K selector codebooks + lower trunk layers so we adapt cleanly without representation shock
    drafter.freeze()
    drafter.fc.unfreeze()
    drafter.hidden_norm.unfreeze()
    drafter.norm.unfreeze()
    n_train_layers = max(1, min(len(drafter.layers), int(trainable_layers)))
    for layer in drafter.layers[-n_train_layers:]:
        layer.unfreeze()
    if hasattr(drafter, "selector"):
        drafter.selector.row_projection.unfreeze()

    warmup_steps = max(10, steps // 10)
    warmup = optim.linear_schedule(lr * 0.05, lr, warmup_steps)
    cosine = optim.cosine_decay(lr, max(1, steps - warmup_steps), end=lr * 0.05)
    schedule = optim.join_schedules([warmup, cosine], [warmup_steps])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.0)

    def _loss_fn(model: BlockDrafter, sample: DistillSample, pos: int) -> mx.array:
        return _sparse_kl_ce_loss(model, target_head, sample, pos, width=width)

    loss_and_grad = nn.value_and_grad(drafter, _loss_fn)
    rng = random.Random(seed)
    best_val = dict(base_val)
    best_weights = {k: mx.array(v) for k, v in tree_flatten(drafter.parameters())}
    mx.eval(best_weights)

    t_train = time.perf_counter()
    running_loss = 0.0
    eval_every = max(30, steps // 4)
    accum = max(1, int(grad_accum))
    for step in range(1, steps + 1):
        acc_grads = None
        step_loss = 0.0
        for _ in range(accum):
            s = rng.choice(train_samples)
            pos = rng.randint(48, len(s.token_ids) - width - 2)
            loss, grads = loss_and_grad(drafter, s, pos)
            step_loss += float(loss.item()) / accum
            acc_grads = grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
        acc_grads = tree_map(lambda g: g / float(accum) if isinstance(g, mx.array) else g, acc_grads)
        acc_grads = _clip_grad_norm(acc_grads, max_norm=1.0)
        optimizer.update(drafter, acc_grads)
        mx.eval(drafter.parameters(), optimizer.state)
        running_loss += step_loss

        if step % eval_every == 0 or step == steps:
            avg_l = running_loss / eval_every
            running_loss = 0.0
            cur_val = evaluate_acceptance(drafter, target_head, val_samples, width=width)
            print(
                f"  step {step:3d}/{steps} | loss={avg_l:.4f} | val_acc={cur_val['accept_rate_pct']:5.2f}% "
                f"(mean_len={cur_val['mean_accepted_len']:.3f}, slots={cur_val['slot_acc_pct']}) | "
                f"{time.perf_counter() - t_train:.1f}s",
                flush=True,
            )
            if cur_val["mean_accepted_len"] > best_val["mean_accepted_len"]:
                best_val = dict(cur_val)
                best_weights = {k: mx.array(v) for k, v in tree_flatten(drafter.parameters())}
                mx.eval(best_weights)

    # Restore best held-out checkpoint and cast back to native bfloat16 before saving!
    drafter.load_weights(list(best_weights.items()), strict=True)
    drafter.apply(lambda x: x.astype(mx.bfloat16) if mx.issubdtype(x.dtype, mx.floating) else x)
    mx.eval(drafter.parameters())
    out_path = save_block_drafter(drafter, output_dir)
    summary = {
        "model_path": model_path,
        "workspace": str(workspace),
        "output_dir": str(out_path),
        "train_chunks": len(train_samples),
        "val_chunks": len(val_samples),
        "steps": steps,
        "lr": lr,
        "width": width,
        "baseline_val": base_val,
        "best_val": best_val,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    (out_path / "distill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[distill] Saved best checkpoint to {out_path} in {summary['elapsed_s']}s", flush=True)
    print(f"[distill] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.auto_opt.distill_drafter")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workspace", default="/Users/ark/GitHub/MTPLX")
    p.add_argument("--output", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--chunks", type=int, default=80)
    p.add_argument("--chunk-tokens", type=int, default=384)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--grad-accum", type=int, default=12)
    p.add_argument("--lr", type=float, default=6e-6)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--trainable-layers", type=int, default=2)
    args = p.parse_args(argv)
    run_distillation(
        model_path=args.model,
        workspace=Path(args.workspace),
        output_dir=Path(args.output),
        num_chunks=args.chunks,
        chunk_tokens=args.chunk_tokens,
        steps=args.steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        width=args.width,
        trainable_layers=args.trainable_layers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
