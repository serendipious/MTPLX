# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recursive Self-Improvement Loop orchestrator for MTPLX Auto-Opt."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from .evaluator import (
    DEFAULT_EPHEMERAL_PORT,
    DEFAULT_MODEL,
    GateConfig,
    REPO_ROOT,
    detect_chip,
    evaluate_isolated_candidate,
    evaluate_live_server,
    judge_candidate,
)
from .ir_profiler import discover_launch_cuts, format_bottleneck_report, profile_ir_file
from .ledger import DEFAULT_LEDGER_PATH, ExperimentLedger, TrialRecord
from .mutator import (
    IsolatedWorktree,
    apply_proposal_in_worktree,
    propose_mutation_via_llm,
)

# High-value Class A off-by-default launch cuts & runtime knobs to sweep in Phase A.
DEFAULT_KNOB_CANDIDATES: tuple[tuple[str, str, dict[str, str]], ...] = (
    ("cut_residual_norm", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+residual_norm"}),
    ("cut_recurrent_rows", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+recurrent_rows"}),
    ("cut_verify_qk_rotary", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+verify_qk_rotary"}),
    ("cut_verify_attn_proj", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+verify_attention_projections"}),
    ("cut_verify_wide_attn", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+verify_wide_attention"}),
    ("cut_verify_head_offsets", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+verify_head_offsets"}),
    ("cut_verify_tok_embed", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+verify_token_embedding"}),
    ("cut_topk_select", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+topk_select"}),
    ("cut_draft_input_norms", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+draft_input_norms"}),
    ("cut_gdn_deferred_verify", "launch_cut", {"MTPLX_QWEN4_LAUNCH_CUTS": "a,+gdn_deferred_verify"}),
    ("knob_spin_lead_1000", "knob", {"MTPLX_SPIN_LEAD_US": "1000"}),
    ("knob_spin_lead_200", "knob", {"MTPLX_SPIN_LEAD_US": "200"}),
    ("knob_split_128", "knob", {"MTPLX_NATIVE_ENGINE_SPLIT": "128"}),
    ("knob_split_0", "knob", {"MTPLX_NATIVE_ENGINE_SPLIT": "0"}),
    ("knob_barriers_recorded", "knob", {"MTPLX_NATIVE_ENGINE_BARRIERS": "recorded"}),
    ("knob_barriers_named", "knob", {"MTPLX_NATIVE_ENGINE_BARRIERS": "named"}),
)

# Curated code slices for Phase B recursive LLM mutation proposals.
MUTATION_TARGETS: tuple[tuple[str, int, int], ...] = (
    ("mtplx/block_draft/serve_loop.py", 7746, 7890),
    ("mtplx/block_draft/serve_loop.py", 8565, 8640),
    ("mtplx/kernels/launch_cuts.py", 75, 140),
    ("mtplx/repo_suffix_automaton.py", 210, 315),
)


def _trial_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time())}"


def run_baseline(
    *,
    ledger: ExperimentLedger,
    model_path: str = DEFAULT_MODEL,
    attach_url: str | None = None,
    port: int = DEFAULT_EPHEMERAL_PORT,
    dump_ir: bool = True,
    allow_coexist: bool = False,
    max_tokens: int = 256,
    gates: GateConfig | None = None,
) -> tuple[TrialRecord, list[dict[str, Any]]]:
    gates = gates or GateConfig()
    chip = detect_chip()
    ir_profiles: list[dict[str, Any]] = []
    if attach_url:
        metrics = evaluate_live_server(attach_url, run_tests=True, max_tokens=max_tokens)
    else:
        # Always measure baseline throughput WITHOUT IR disk-dump overhead so
        # Phase A/B comparisons against baseline are 100% unconfounded.
        metrics, _ = evaluate_isolated_candidate(
            model_path=model_path,
            port=port,
            dump_ir=False,
            allow_coexist=allow_coexist,
            run_tests=True,
            max_tokens=max_tokens,
        )
        if dump_ir:
            _, ir_dir = evaluate_isolated_candidate(
                model_path=model_path,
                port=port,
                dump_ir=True,
                allow_coexist=allow_coexist,
                run_tests=False,
                max_tokens=32,
            )
            if ir_dir:
                for p in sorted(Path(ir_dir).glob("*.ir.json")):
                    ir_profiles.append(profile_ir_file(p))
                metrics["ir_programs_profiled"] = len(ir_profiles)
                ir_out = ledger.path.with_name("auto_opt_ir_profile.json")
                ir_out.write_text(json.dumps(ir_profiles, indent=2) + "\n", encoding="utf-8")
                import shutil

                shutil.rmtree(Path(ir_dir).parent, ignore_errors=True)

    accepted, score, reason = judge_candidate(
        metrics, baseline=None, best=None, gates=gates, is_baseline=True
    )
    rec = TrialRecord(
        trial_id=_trial_id("base"),
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        model_id=str(metrics.get("served_model") or Path(model_path).name),
        chip=chip,
        kind="baseline",
        name="baseline",
        config={"attach_url": attach_url} if attach_url else {"model_path": model_path},
        metrics=metrics,
        score=score,
        accepted=accepted,
        verdict_reason=reason,
    )
    ledger.record_trial(rec)
    return rec, ir_profiles


def run_knob_sweep(
    *,
    ledger: ExperimentLedger,
    model_path: str = DEFAULT_MODEL,
    port: int = DEFAULT_EPHEMERAL_PORT,
    max_trials: int = 8,
    patience: int = 0,
    max_wall_minutes: float = 0.0,
    allow_coexist: bool = False,
    max_tokens: int = 256,
    gates: GateConfig | None = None,
) -> list[TrialRecord]:
    """Phase A: Greedy coordinate sweep over off-by-default Class A launch cuts & runtime knobs."""
    gates = gates or GateConfig()
    chip = detect_chip()
    results: list[TrialRecord] = []
    best_env: dict[str, str] = {}
    tested = 0
    stale_streak = 0
    started = time.monotonic()

    for name, kind, delta_env in DEFAULT_KNOB_CANDIDATES:
        if tested >= max_trials:
            break
        if patience > 0 and stale_streak >= patience:
            print(f"[auto_opt] Early stop: {stale_streak} consecutive non-improving trials (patience={patience})", flush=True)
            break
        if max_wall_minutes > 0.0 and (time.monotonic() - started) >= max_wall_minutes * 60.0:
            print(f"[auto_opt] Wall-clock budget reached ({max_wall_minutes:.1f} min)", flush=True)
            break
        cand_env = dict(best_env)
        # Merge MTPLX_QWEN4_LAUNCH_CUTS additively when stacking wins!
        if "MTPLX_QWEN4_LAUNCH_CUTS" in delta_env and "MTPLX_QWEN4_LAUNCH_CUTS" in cand_env:
            prev_cuts = cand_env["MTPLX_QWEN4_LAUNCH_CUTS"]
            new_tok = delta_env["MTPLX_QWEN4_LAUNCH_CUTS"].replace("a,", "")
            cand_env["MTPLX_QWEN4_LAUNCH_CUTS"] = f"{prev_cuts},{new_tok}"
        else:
            cand_env.update(delta_env)

        if ledger.already_tested_config(kind, cand_env):
            continue
        tested += 1
        print(f"[auto_opt] Phase A trial {tested}/{max_trials}: {name} env={cand_env}", flush=True)
        try:
            metrics, _ = evaluate_isolated_candidate(
                model_path=model_path,
                extra_env=cand_env,
                port=port,
                dump_ir=False,
                allow_coexist=allow_coexist,
                run_tests=False,
                max_tokens=max_tokens,
            )
            accepted, score, reason = judge_candidate(
                metrics, baseline=ledger.baseline, best=ledger.best, gates=gates
            )
        except Exception as exc:
            metrics = {"error": str(exc)}
            accepted, score, reason = False, 0.0, f"candidate_crash: {exc}"
        rec = TrialRecord(
            trial_id=_trial_id(kind),
            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            model_id=str(metrics.get("served_model") or Path(model_path).name),
            chip=chip,
            kind=kind,
            name=name,
            config=cand_env,
            metrics=metrics,
            score=score,
            accepted=accepted,
            verdict_reason=reason,
        )
        ledger.record_trial(rec)
        results.append(rec)
        print(f"  -> {'ACCEPTED' if accepted else 'REJECTED'} | score={score:.2f} | {reason}", flush=True)
        if accepted:
            best_env = cand_env
            stale_streak = 0
        else:
            stale_streak += 1
    return results


def run_recursive_mutation_cycles(
    *,
    ledger: ExperimentLedger,
    proposer_url: str,
    proposer_model: str | None = None,
    api_key: str = "",
    model_path: str = DEFAULT_MODEL,
    ir_profiles: list[dict[str, Any]] | None = None,
    cycles: int = 3,
    port: int = DEFAULT_EPHEMERAL_PORT,
    dry_run_bench: bool = False,
    allow_coexist: bool = False,
    max_tokens: int = 256,
    gates: GateConfig | None = None,
) -> list[TrialRecord]:
    """Phase B: True recursive LLM-proposed code/kernel mutation loop in isolated git worktrees."""
    gates = gates or GateConfig()
    chip = detect_chip()
    cuts_catalog = discover_launch_cuts(REPO_ROOT)
    bottleneck_report = format_bottleneck_report(ir_profiles or [], cuts_catalog)
    results: list[TrialRecord] = []

    for i in range(cycles):
        target_file, start_line, end_line = MUTATION_TARGETS[i % len(MUTATION_TARGETS)]
        all_lines = (REPO_ROOT / target_file).read_text(encoding="utf-8").splitlines()
        excerpt = "\n".join(all_lines[start_line - 1 : end_line])

        print(
            f"[auto_opt] Phase B recursive cycle {i + 1}/{cycles}: asking {proposer_url} "
            f"to optimize {target_file}:{start_line}-{end_line}",
            flush=True,
        )
        try:
            proposal = propose_mutation_via_llm(
                proposer_base_url=proposer_url,
                proposer_model=proposer_model,
                api_key=api_key,
                bottleneck_report=bottleneck_report,
                ledger_context=ledger.prompt_context(),
                target_file=target_file,
                code_excerpt=excerpt,
            )
        except Exception as exc:
            print(f"  -> proposer_error: {exc}", flush=True)
            continue

        print(f"  -> proposed '{proposal.name}' on {proposal.file}: {proposal.hypothesis}", flush=True)
        with IsolatedWorktree(REPO_ROOT) as wt:
            applied = apply_proposal_in_worktree(wt, proposal)
            if not applied:
                rec = TrialRecord(
                    trial_id=_trial_id("mut"),
                    timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    model_id=Path(model_path).name,
                    chip=chip,
                    kind="code_mutation",
                    name=proposal.name,
                    config={"file": proposal.file, "hypothesis": proposal.hypothesis},
                    metrics={"applied": False},
                    score=0.0,
                    accepted=False,
                    verdict_reason="patch_target_not_found_in_file",
                )
                ledger.record_trial(rec)
                results.append(rec)
                print("  -> REJECTED (patch target did not match verbatim)", flush=True)
                continue

            if dry_run_bench:
                # Safe verification when a live 30 GB server occupies RAM: validate apply + pytest only!
                from .evaluator import run_fast_pytest

                ok, summary = run_fast_pytest(wt)
                rec = TrialRecord(
                    trial_id=_trial_id("mut_dry"),
                    timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    model_id=Path(model_path).name,
                    chip=chip,
                    kind="code_mutation",
                    name=proposal.name,
                    config={"file": proposal.file, "hypothesis": proposal.hypothesis, "dry_run": True},
                    metrics={"applied": True, "pytest_ok": ok, "pytest_summary": summary},
                    score=float((ledger.best or {}).get("score") or 0.0),
                    accepted=False,
                    verdict_reason=f"dry_run_validated (pytest={'PASS' if ok else 'FAIL'}: {summary}); awaiting standalone GPU bench",
                    patch_summary=f"{proposal.file}: {proposal.hypothesis}",
                )
                ledger.record_trial(rec)
                results.append(rec)
                print(f"  -> DRY-RUN pytest={'PASS' if ok else 'FAIL'} ({summary})", flush=True)
                continue

            metrics, _ = evaluate_isolated_candidate(
                model_path=model_path,
                repo_root=wt,
                port=port,
                dump_ir=False,
                allow_coexist=allow_coexist,
                run_tests=True,
                max_tokens=max_tokens,
            )
            accepted, score, reason = judge_candidate(
                metrics, baseline=ledger.baseline, best=ledger.best, gates=gates
            )
            if accepted:
                # Promote verified Pareto-winning patch into main workspace!
                dst = REPO_ROOT / proposal.file
                dst.write_text((wt / proposal.file).read_text(encoding="utf-8"), encoding="utf-8")

            rec = TrialRecord(
                trial_id=_trial_id("mut"),
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                model_id=str(metrics.get("served_model") or Path(model_path).name),
                chip=chip,
                kind="code_mutation",
                name=proposal.name,
                config={"file": proposal.file, "hypothesis": proposal.hypothesis},
                metrics=metrics,
                score=score,
                accepted=accepted,
                verdict_reason=reason,
                patch_summary=f"{proposal.file}: {proposal.hypothesis}",
            )
            ledger.record_trial(rec)
            results.append(rec)
            print(f"  -> {'PROMOTED' if accepted else 'REVERTED'} | score={score:.2f} | {reason}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m tools.auto_opt",
        description="MTPLX Recursive Self-Improvement & Automated Optimization Loop",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local MTPLX model pack path")
    parser.add_argument(
        "--mode",
        choices=("baseline", "knobs", "mutate", "all", "report"),
        default="baseline",
        help="Execution stage: baseline, knobs (Phase A), mutate (Phase B), all, or report",
    )
    parser.add_argument(
        "--attach-url",
        default=None,
        help="Attach to an already-running mtplx serve URL (e.g. http://127.0.0.1:8000) with 0 extra RAM",
    )
    parser.add_argument(
        "--proposer-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible LLM endpoint for Phase B recursive code proposals",
    )
    parser.add_argument("--proposer-model", default=None, help="Explicit model ID for proposer endpoint")
    parser.add_argument("--proposer-api-key", default="", help="Optional API key for external proposer")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH), help="Path to JSON experiment ledger")
    parser.add_argument("--port", type=int, default=DEFAULT_EPHEMERAL_PORT, help="Ephemeral server port")
    parser.add_argument("--max-trials", type=int, default=8, help="Max Phase A knob/launch-cut trials")
    parser.add_argument("--cycles", type=int, default=2, help="Number of Phase B recursive mutation cycles")
    parser.add_argument("--patience", type=int, default=0, help="Early-stop after N consecutive non-improving trials (0=disabled)")
    parser.add_argument("--max-wall-minutes", type=float, default=0.0, help="Hard wall-clock budget in minutes (0=disabled)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Decode tokens per probe")
    parser.add_argument("--max-ram-gib", type=float, default=40.0, help="Hard peak RAM ceiling (GiB)")
    parser.add_argument("--allow-coexist", action="store_true", help="Bypass live-server RAM safety guard")
    parser.add_argument(
        "--dry-run-bench",
        action="store_true",
        help="In Phase B, validate LLM patch apply + pytest in worktree without spawning a second GPU server",
    )
    args = parser.parse_args(argv)

    ledger = ExperimentLedger.load(args.ledger)
    gates = GateConfig(max_ram_gib=args.max_ram_gib)

    if args.mode == "report":
        cuts = discover_launch_cuts(REPO_ROOT)
        print(format_bottleneck_report([], cuts))
        print("\n" + ledger.prompt_context())
        return 0

    ir_profiles: list[dict[str, Any]] = []
    if args.mode in ("baseline", "all"):
        rec, ir_profiles = run_baseline(
            ledger=ledger,
            model_path=args.model,
            attach_url=args.attach_url,
            port=args.port,
            dump_ir=(args.attach_url is None),
            allow_coexist=args.allow_coexist,
            max_tokens=args.max_tokens,
            gates=gates,
        )
        print(f"[auto_opt] Baseline score={rec.score:.2f} | metrics={json.dumps(rec.metrics)}", flush=True)

    if args.mode in ("knobs", "all"):
        run_knob_sweep(
            ledger=ledger,
            model_path=args.model,
            port=args.port,
            max_trials=args.max_trials,
            patience=args.patience,
            max_wall_minutes=args.max_wall_minutes,
            allow_coexist=args.allow_coexist,
            max_tokens=args.max_tokens,
            gates=gates,
        )

    if args.mode in ("mutate", "all"):
        run_recursive_mutation_cycles(
            ledger=ledger,
            proposer_url=args.proposer_url,
            proposer_model=args.proposer_model,
            api_key=args.proposer_api_key,
            model_path=args.model,
            ir_profiles=ir_profiles,
            cycles=args.cycles,
            port=args.port,
            dry_run_bench=args.dry_run_bench,
            allow_coexist=args.allow_coexist,
            max_tokens=args.max_tokens,
            gates=gates,
        )
    return 0
