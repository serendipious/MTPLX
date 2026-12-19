# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next 125B Dual-Tier Recursive Self-Improvement (RSI) benchmark & ledger.

Runs a reproducible, strictly gated 3-prompt benchmark on the forged 48-layer
Flash-Next 125B Dual-Tier pack (<= 40 GiB RAM) and appends structured trial
records to ``docs/perf/flash_next_rsi_ledger.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACK = Path("~/.mtplx/models/Flash-Next-125B-DualTier").expanduser()
DEFAULT_LEDGER = REPO_ROOT / "docs/perf/flash_next_rsi_ledger.jsonl"

WARMUP_PROMPT = (
    "<|im_start|>user\nExplain Python dataclasses in 3 sentences.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

BENCH_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "code_lru",
        "<|im_start|>user\nWrite a clean Python 3.12 implementation of a thread-safe "
        "LRU cache with O(1) get and put using a doubly linked list and dict. Be concise.<|im_end|>\n"
        "<|im_start|>assistant\n",
    ),
    (
        "reason_sys",
        "<|im_start|>user\nExplain why Mixture-of-Experts models are memory-bandwidth bound "
        "during single-token decode on Apple Silicon and how speculative decoding helps. "
        "Keep it crisp and structured.<|im_end|>\n"
        "<|im_start|>assistant\n",
    ),
    (
        "edit_code",
        "<|im_start|>user\nRefactor this Python function to support TTL expiration and return "
        "cache hit/miss metrics:\n```python\nclass SimpleCache:\n"
        "    def __init__(self, cap: int = 128):\n"
        "        self.cap = cap\n"
        "        self.data = {}\n"
        "    def get(self, key):\n"
        "        return self.data.get(key)\n"
        "    def set(self, key, val):\n"
        "        if len(self.data) >= self.cap:\n"
        "            self.data.pop(next(iter(self.data)))\n"
        "        self.data[key] = val\n```\n<|im_end|>\n<|im_start|>assistant\n",
    ),
)


def _coherence_ok(text: str, n_tokens: int) -> tuple[bool, str]:
    if n_tokens < 32:
        return False, f"too_short({n_tokens})"
    if not text.strip():
        return False, "empty"
    # Detect degenerate 4-gram repetition loop
    words = text.split()
    if len(words) >= 24:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        uniq_ratio = len(set(grams)) / max(1, len(grams))
        if uniq_ratio < 0.35:
            return False, f"repetition_loop(uniq_4gram={uniq_ratio:.2f})"
    return True, "ok"


def _reset_dual_tier_stats(rt: Any) -> None:
    dt = getattr(rt.model, "_dual_tier_runtime", None)
    if dt is None:
        return
    for layer in dt.layers.values():
        layer.total_hits = 0
        layer.total_misses_fetched = 0
        layer.total_misses_shadowed = 0
        layer.total_io_bytes = 0
        layer.total_io_ns = 0
        layer.total_calls = 0


def run_trial(
    *,
    name: str,
    model_path: Path = DEFAULT_PACK,
    max_tokens: int = 128,
    depth: int = 3,
    ram_limit_gib: float = 40.0,
    ledger_path: Path | None = DEFAULT_LEDGER,
    notes: str = "",
    mtp_history_policy: str = "cycle",
) -> dict[str, Any]:
    from mtplx.generation import SamplerConfig, generate_mtpk
    from mtplx.runtime import load

    t_load = time.perf_counter()
    rt = load(str(model_path))
    load_s = time.perf_counter() - t_load
    sampler = SamplerConfig(temperature=0.0)

    # Warm up hot slab + Metal pipelines once
    warm_ids = rt.tokenizer.encode(WARMUP_PROMPT)
    _ = generate_mtpk(
        rt,
        warm_ids,
        max_tokens=48,
        sampler=sampler,
        speculative_depth=depth,
        mtp_history_policy=mtp_history_policy,
    )

    per_prompt: dict[str, Any] = {}
    total_tok = 0
    total_decode_s = 0.0
    total_wall_s = 0.0
    peak_ram_gib = 0.0
    active_ram_gib = 0.0
    all_ok = True
    fail_reasons: list[str] = []

    dt = getattr(rt.model, "_dual_tier_runtime", None)

    for pname, ptext in BENCH_PROMPTS:
        _reset_dual_tier_stats(rt)
        mx.reset_peak_memory()
        pids = rt.tokenizer.encode(ptext)
        t0 = time.perf_counter()
        res = generate_mtpk(
            rt,
            pids,
            max_tokens=max_tokens,
            sampler=sampler,
            speculative_depth=depth,
            mtp_history_policy=mtp_history_policy,
        )
        wall = time.perf_counter() - t0
        s = res.stats
        toks = len(res.tokens)
        dec_s = float(getattr(s, "decode_elapsed_s", wall) or wall)
        dec_tps = float(getattr(s, "decode_tok_s", toks / max(1e-6, dec_s)))
        e2e_tps = toks / max(1e-6, wall)
        act_g = mx.get_active_memory() / (1024**3)
        pk_g = mx.get_peak_memory() / (1024**3)
        peak_ram_gib = max(peak_ram_gib, pk_g)
        active_ram_gib = max(active_ram_gib, act_g)
        dt_st = dt.stats() if dt is not None else {}
        ok, why = _coherence_ok(res.text, toks)
        if not ok:
            all_ok = False
            fail_reasons.append(f"{pname}:{why}")

        total_tok += toks
        total_decode_s += dec_s
        total_wall_s += wall
        sha = hashlib.sha256(res.text.encode("utf-8")).hexdigest()[:12]
        per_prompt[pname] = {
            "tokens": toks,
            "wall_s": round(wall, 3),
            "decode_s": round(dec_s, 3),
            "decode_tps": round(dec_tps, 2),
            "e2e_tps": round(e2e_tps, 2),
            "rounds": int(getattr(s, "total_rounds", 0)),
            "fwd_calls": int(getattr(s, "forward_ar_hidden_calls", 0)),
            "verify_fwd_s": round(float(getattr(s, "verify_forward_time_s", 0.0)), 3),
            "verify_eval_s": round(float(getattr(s, "verify_eval_time_s", 0.0)), 3),
            "verify_native_pct": round(float(getattr(s, "verify_native_pct", 0.0)), 1),
            "repair_s": round(float(getattr(s, "repair_time_s", 0.0)), 3),
            "cap_commit_s": round(float(getattr(s, "capture_commit_time_s", 0.0)), 3),
            "draft_s": round(float(getattr(s, "draft_time_s", 0.0)), 3),
            "accepted": int(getattr(s, "accepted_drafts", 0)),
            "drafted": int(getattr(s, "drafted_tokens", 0)),
            "draft_native_pct": round(float(getattr(s, "draft_native_pct", 0.0)), 1),
            "filled_slots": int(getattr(dt, "_total_filled_slots", 0)) if dt is not None else 0,
            "hit_pct": dt_st.get("hit_rate_pct", 0.0),
            "shd_abs_pct": dt_st.get("shadow_absorbed_pct", 0.0),
            "io_mib": dt_st.get("io_mib", 0.0),
            "io_ms": dt_st.get("io_ms", 0.0),
            "active_gib": round(act_g, 2),
            "peak_gib": round(pk_g, 2),
            "sha": sha,
            "coherence": why,
            "preview": res.text[:140],
        }

    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
    if peak_ram_gib > ram_limit_gib:
        all_ok = False
        fail_reasons.append(f"ram_over_budget({peak_ram_gib:.2f}>{ram_limit_gib:.1f})")

    agg_decode_tps = total_tok / max(1e-6, total_decode_s)
    agg_e2e_tps = total_tok / max(1e-6, total_wall_s)
    env_snap = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith("MTPLX_")
    }
    record: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": name,
        "notes": notes,
        "depth": depth,
        "max_tokens": max_tokens,
        "load_s": round(load_s, 2),
        "agg_decode_tps": round(agg_decode_tps, 2),
        "agg_e2e_tps": round(agg_e2e_tps, 2),
        "active_ram_gib": round(active_ram_gib, 2),
        "peak_ram_gib": round(peak_ram_gib, 2),
        "max_rss_gib": round(rss_gib, 2),
        "passed_gates": all_ok,
        "fail_reasons": fail_reasons,
        "env": env_snap,
        "prompts": per_prompt,
    }
    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Flash-Next 125B Dual-Tier RSI harness")
    ap.add_argument("--name", required=True, help="Trial identifier")
    ap.add_argument("--model", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--ram-limit", type=float, default=40.0)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--notes", default="")
    ap.add_argument("--mtp-history-policy", default="cycle", choices=("cycle", "committed"))
    args = ap.parse_args(argv)

    rec = run_trial(
        name=args.name,
        model_path=args.model,
        max_tokens=args.max_tokens,
        depth=args.depth,
        ram_limit_gib=args.ram_limit,
        ledger_path=None if args.no_ledger else args.ledger,
        notes=args.notes,
        mtp_history_policy=args.mtp_history_policy,
    )
    print(
        f"[RSI] {rec['name']}: decode={rec['agg_decode_tps']:.2f} tok/s | "
        f"e2e={rec['agg_e2e_tps']:.2f} tok/s | peak_ram={rec['peak_ram_gib']:.2f} GiB "
        f"(active={rec['active_ram_gib']:.2f}, rss={rec['max_rss_gib']:.2f}) | "
        f"gates={'PASS' if rec['passed_gates'] else 'FAIL:' + ','.join(rec['fail_reasons'])}"
    )
    for pname, pm in rec["prompts"].items():
        print(
            f"  {pname:10s}: dec={pm['decode_tps']:5.2f} e2e={pm['e2e_tps']:5.2f} "
            f"vfwd={pm['verify_fwd_s']:.2f}s vev={pm['verify_eval_s']:.2f}s "
            f"vn={pm['verify_native_pct']:.0f}% dn={pm['draft_native_pct']:.0f}% "
            f"cc={pm['cap_commit_s']:.2f}s drf={pm['draft_s']:.2f}s "
            f"acc={pm['accepted']}/{pm['drafted']} slots={pm['filled_slots']} "
            f"sha={pm['sha']}"
        )
    return 0 if rec["passed_gates"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
