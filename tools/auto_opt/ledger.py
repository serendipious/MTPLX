# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent experiment ledger & falsification memory for MTPLX Auto-Opt."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any

DEFAULT_LEDGER_PATH = Path("/Users/ark/GitHub/MTPLX/docs/perf/auto_opt_ledger.json")

# Known M4 Max / Apple9 falsifications seeded from empirical experiments so the
# recursive loop never wastes cycles re-testing proven dead ends.
SEED_FALSIFICATIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "seed_persistent_moe_m27",
        "chip": "Apple M4 Max",
        "hypothesis": "Enable macOS 27 persistent MoE kernel (moe_persistent_m27.py)",
        "reason": "Hardware rejected on applegpu_g16s (Apple9): SIMDGroupParallelForwardProgress requires Apple11/M6.",
        "category": "kernel",
    },
    {
        "id": "seed_cauchy_schwarz_lm_head",
        "chip": "Apple M4 Max",
        "hypothesis": "Exact Cauchy-Schwarz branch-and-bound pruning on 248K x 2048 lm_head",
        "reason": "Curse of dimensionality at H=2048: 99.95% rows survive at 2-bit (1.02 ms screen vs 1.22 ms exact 8-bit).",
        "category": "algorithm",
    },
    {
        "id": "seed_ple_gpu_on_64gb",
        "chip": "Apple M4 Max",
        "hypothesis": "Pin 11.92 GiB n-gram table in GPU RAM (MTPLX_PLE_GPU=1) on 64 GB Mac",
        "reason": "Burns +11.92 GiB RAM for only +1.8 tok/s on novel gen and regresses code edits (324 -> 210 tok/s) by bypassing _PromptCopy.",
        "category": "knob",
    },
    {
        "id": "seed_m16_copy_non_nax",
        "chip": "Apple M4 Max",
        "hypothesis": "Raise default copy escalation width to M=16 on non-NAX M1-M4",
        "reason": "MoE expert-union explosion (~69 vs ~55 unique experts/layer) makes M=16 slower than M=12 (286.3 vs 325-334 tok/s).",
        "category": "knob",
    },
    {
        "id": "seed_span6_repo_corpus",
        "chip": "Apple M4 Max",
        "hypothesis": "Enable 6-token short-span matching across 4M-token RepoSuffixIndex",
        "reason": "Generic 6-token Python idioms match unrelated repo files and drop novel gen (165.5 -> 133.9 tok/s); keep span=10 on repo.",
        "category": "algorithm",
    },
    {
        "id": "seed_vqmm_crossrow_mlx0322",
        "chip": "Apple M4 Max",
        "hypothesis": "Wire unused vqmm_crossrow.py 2-row affine4_g64 kernel on M4 Max + MLX 0.32.2",
        "reason": "Stock MLX 0.32.2 quantized_matmul beats vqmm_crossrow on 27/30 real Qwen4 35B (K,N,M) shapes (0.62x-0.98x).",
        "category": "kernel",
    },
    {
        "id": "seed_adaptive_width_m4_default",
        "chip": "Apple M4 Max",
        "hypothesis": "Enable MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH=1 by default on non-NAX M4 Max",
        "reason": "Even after fixing signature_unstable to 0 refusals, adaptive (4,6,8) trails static M=4 (117-125 vs 165.5 tok/s) due to deferred-GDN flushes and M=6/8 expert-union bandwidth.",
        "category": "knob",
    },
)


@dataclass
class TrialRecord:
    trial_id: str
    timestamp_utc: str
    model_id: str
    chip: str
    kind: str  # "baseline", "knob", "launch_cut", "code_mutation", "drafter_distill"
    name: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    score: float
    accepted: bool
    verdict_reason: str
    patch_summary: str = ""


@dataclass
class ExperimentLedger:
    path: Path = DEFAULT_LEDGER_PATH
    baseline: dict[str, Any] | None = None
    best: dict[str, Any] | None = None
    trials: list[dict[str, Any]] = field(default_factory=list)
    falsifications: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_LEDGER_PATH) -> "ExperimentLedger":
        p = Path(path)
        if not p.is_file():
            led = cls(path=p, falsifications=[dict(item) for item in SEED_FALSIFICATIONS])
            led.save()
            return led
        data = json.loads(p.read_text(encoding="utf-8"))
        existing_ids = {f.get("id") for f in data.get("falsifications", ())}
        fals = list(data.get("falsifications") or [])
        for seed in SEED_FALSIFICATIONS:
            if seed["id"] not in existing_ids:
                fals.append(dict(seed))
        return cls(
            path=p,
            baseline=data.get("baseline"),
            best=data.get("best"),
            trials=list(data.get("trials") or []),
            falsifications=fals,
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "baseline": self.baseline,
            "best": self.best,
            "trials": self.trials,
            "falsifications": self.falsifications,
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def record_trial(self, trial: TrialRecord) -> None:
        row = asdict(trial)
        self.trials.append(row)
        if trial.kind == "baseline":
            self.baseline = row
            if self.best is None or trial.score >= float(self.best.get("score", 0.0)):
                self.best = row
        elif trial.accepted:
            if self.best is None or trial.score > float(self.best.get("score", 0.0)):
                self.best = row
        else:
            self.add_falsification(
                fid=f"trial_{trial.trial_id}",
                chip=trial.chip,
                hypothesis=f"{trial.kind}: {trial.name} ({json.dumps(trial.config, sort_keys=True)})",
                reason=trial.verdict_reason,
                category=trial.kind,
            )
        self.save()

    def add_falsification(
        self, *, fid: str, chip: str, hypothesis: str, reason: str, category: str
    ) -> None:
        if any(f.get("id") == fid for f in self.falsifications):
            return
        self.falsifications.append(
            {
                "id": fid,
                "chip": chip,
                "hypothesis": hypothesis,
                "reason": reason,
                "category": category,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )

    def already_tested_config(self, kind: str, config: dict[str, Any]) -> bool:
        target = json.dumps(config, sort_keys=True)
        for row in self.trials:
            if row.get("kind") == kind and json.dumps(row.get("config") or {}, sort_keys=True) == target:
                return True
        return False

    def prompt_context(self, *, max_falsifications: int = 16, max_recent_trials: int = 8) -> str:
        """Compact summary fed to the recursive LLM proposer so it builds on wins and avoids dead ends."""
        lines: list[str] = ["## Experiment Ledger Summary"]
        if self.baseline:
            lines.append(
                f"- Baseline ({self.baseline.get('model_id')} on {self.baseline.get('chip')}): "
                f"score={self.baseline.get('score'):.2f} metrics={json.dumps(self.baseline.get('metrics', {}))}"
            )
        if self.best:
            lines.append(
                f"- Current Best ({self.best.get('name')}): "
                f"score={self.best.get('score'):.2f} metrics={json.dumps(self.best.get('metrics', {}))}"
            )
        if self.trials:
            lines.append("\n### Recent Trials")
            for row in self.trials[-max_recent_trials:]:
                status = "ACCEPTED" if row.get("accepted") else "REJECTED"
                lines.append(
                    f"- [{status}] {row.get('kind')}/{row.get('name')}: "
                    f"score={row.get('score'):.2f} ({row.get('verdict_reason')})"
                )
        lines.append("\n### Proven Falsifications (DO NOT RE-PROPOSE)")
        for f in self.falsifications[-max_falsifications:]:
            lines.append(f"- [{f.get('category')}] {f.get('hypothesis')} -> {f.get('reason')}")
        return "\n".join(lines)
