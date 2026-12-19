# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the MTPLX Recursive Self-Improvement Loop (`tools.auto_opt`)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from tools.auto_opt.evaluator import GateConfig, compute_composite_score, judge_candidate
from tools.auto_opt.ir_profiler import classify_kernel, discover_launch_cuts, profile_ir_file
from tools.auto_opt.ledger import ExperimentLedger, TrialRecord
from tools.auto_opt.mutator import _extract_json_block, is_allowed_mutation_path


def test_ledger_seeds_falsifications_and_tracks_best(tmp_path: Path):
    led_path = tmp_path / "ledger.json"
    led = ExperimentLedger.load(led_path)
    assert len(led.falsifications) >= 7
    assert any("vqmm_crossrow" in f["hypothesis"] for f in led.falsifications)

    base = TrialRecord(
        trial_id="b0",
        timestamp_utc="2026-12-18T00:00:00Z",
        model_id="qwen4",
        chip="Apple M4 Max",
        kind="baseline",
        name="baseline",
        config={},
        metrics={"gen_t0_tps": 165.0, "gen_t1_tps": 165.0, "edit_2_tps": 325.0, "edit_t1_tps": 260.0},
        score=211.25,
        accepted=True,
        verdict_reason="baseline_recorded",
    )
    led.record_trial(base)
    assert led.baseline is not None and led.best["trial_id"] == "b0"

    bad = TrialRecord(
        trial_id="k1",
        timestamp_utc="2026-12-18T00:01:00Z",
        model_id="qwen4",
        chip="Apple M4 Max",
        kind="knob",
        name="bad_knob",
        config={"FOO": "1"},
        metrics={"gen_t0_tps": 140.0},
        score=190.0,
        accepted=False,
        verdict_reason="gate5_regression",
    )
    led.record_trial(bad)
    assert led.already_tested_config("knob", {"FOO": "1"})
    assert any(f["id"] == "trial_k1" for f in led.falsifications)
    assert "Proven Falsifications" in led.prompt_context()


def test_five_gate_pareto_judge():
    gates = GateConfig(max_ram_gib=40.0, max_single_metric_regression_pct=2.5, min_score_improvement_pct=1.0)
    base_m = {
        "gen_t0_tps": 165.0,
        "gen_t1_tps": 165.0,
        "edit_2_tps": 325.0,
        "edit_t1_tps": 260.0,
        "gen_t0_sha": "aaaa",
        "edit_2_sha": "bbbb",
        "peak_ram_gib": 31.0,
    }
    base_row = {"metrics": base_m, "score": compute_composite_score(base_m)}

    # Gate 1: pytest fail
    ok, _, reason = judge_candidate({**base_m, "pytest_ok": False}, baseline=base_row, best=base_row, gates=gates)
    assert not ok and "gate1_pytest" in reason

    # Gate 2: SHA mismatch
    ok, _, reason = judge_candidate({**base_m, "gen_t0_sha": "cccc"}, baseline=base_row, best=base_row, gates=gates)
    assert not ok and "gate2_sha_mismatch" in reason

    # Gate 3: signature_unstable refusal
    ok, _, reason = judge_candidate({**base_m, "signature_unstable_refusals": 1}, baseline=base_row, best=base_row, gates=gates)
    assert not ok and "gate3_signature_unstable" in reason

    # Gate 4: RAM ceiling exceeded
    ok, _, reason = judge_candidate({**base_m, "peak_ram_gib": 42.5}, baseline=base_row, best=base_row, gates=gates)
    assert not ok and "gate4_ram_exceeded" in reason

    # Gate 5: huge edit gain that regresses novel gen >2.5% -> REJECTED!
    ok, _, reason = judge_candidate(
        {**base_m, "gen_t0_tps": 158.0, "edit_2_tps": 420.0},
        baseline=base_row,
        best=base_row,
        gates=gates,
    )
    assert not ok and "gate5_regression" in reason

    # True Pareto win -> ACCEPTED!
    ok, sc, reason = judge_candidate(
        {**base_m, "gen_t0_tps": 175.0, "gen_t1_tps": 172.0, "edit_2_tps": 330.0},
        baseline=base_row,
        best=base_row,
        gates=gates,
    )
    assert ok and sc > base_row["score"] and "pareto_win" in reason


def test_ir_profiler_and_launch_cut_discovery(tmp_path: Path):
    ir = {
        "name": "block_draft.verify",
        "inputs": [{"buffer": 0}],
        "outputs": [{"buffer": 1}],
        "steps": [
            {"kernel_name": "compute_dynamic_offset_int32"},
            {"kernel_name": "gg1_dynamic_copybfloat16bfloat16"},
            {"kernel_name": "compute_dynamic_offset_int32"},
            {"kernel_name": "gg1_dynamic_copybfloat16bfloat16"},
            {"kernel_name": "mtplx_moe_grouped_rlog"},
            {"kernel_name": "mtplx_qsa_pooled_row"},
        ],
    }
    p = tmp_path / "sample.ir.json"
    p.write_text(json.dumps(ir), encoding="utf-8")
    prof = profile_ir_file(p)
    assert prof["total_launches"] == 6
    assert prof["glue_launches"] == 4
    assert prof["top_adjacent_pairs"][0]["pair"] == [
        "compute_dynamic_offset_int32",
        "gg1_dynamic_copybfloat16bfloat16",
    ]
    assert classify_kernel("v_copybfloat16bfloat16") == "copy_and_layout_glue"

    cuts = discover_launch_cuts()
    assert cuts["total_registered"] >= 50
    assert len(cuts["off_by_default_class_a"]) >= 10


def test_mutator_allowlist_and_json_parsing():
    assert is_allowed_mutation_path("mtplx/kernels/launch_cuts.py")
    assert is_allowed_mutation_path("native/engine/batch_mtp_copy.h")
    assert not is_allowed_mutation_path("tests/test_auto_opt.py")
    assert not is_allowed_mutation_path("../etc/passwd")
    assert not is_allowed_mutation_path(".env")

    raw = 'Here is my patch:\n```json\n{"name": "p1", "file": "mtplx/kernels/launch_cuts.py", "target": "a", "replacement": "b", "hypothesis": "h", "expected_gain": "+2%"}\n```'
    parsed = _extract_json_block(raw)
    assert parsed["name"] == "p1" and parsed["replacement"] == "b"


def test_loop_patience_early_stops_after_non_improving_trials(tmp_path: Path, monkeypatch):
    """Phase A stops early once `patience` consecutive trials fail to improve."""
    from tools.auto_opt import loop as loop_mod

    led = ExperimentLedger.load(tmp_path / "ledger.json")
    led.record_trial(
        TrialRecord(
            trial_id="b0",
            timestamp_utc="2026-12-18T00:00:00Z",
            model_id="qwen4",
            chip="Apple M4 Max",
            kind="baseline",
            name="baseline",
            config={},
            metrics={"gen_t0_tps": 150.0, "gen_t1_tps": 150.0, "edit_2_tps": 325.0, "edit_t1_tps": 240.0},
            score=198.5,
            accepted=True,
            verdict_reason="baseline_recorded",
        )
    )
    calls = 0

    def _fake_eval(**_kw):
        nonlocal calls
        calls += 1
        return (
            {"gen_t0_tps": 149.0, "gen_t1_tps": 149.0, "edit_2_tps": 324.0, "edit_t1_tps": 239.0},
            None,
        )

    monkeypatch.setattr(loop_mod, "evaluate_isolated_candidate", _fake_eval)
    res = loop_mod.run_knob_sweep(ledger=led, max_trials=10, patience=3)
    assert calls == 3
    assert len(res) == 3
    assert all(not r.accepted for r in res)
