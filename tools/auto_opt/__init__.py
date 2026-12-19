# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX Recursive Self-Improvement & Automated Optimization Loop (`tools.auto_opt`).

Provides an objective, multi-gate optimization harness for MTPLX across Apple Silicon
chips and models (Qwen4 35B-A3B, Inkling 2 Mini, Qwen 3.8 27B, Flash-Next 125B):

1. ``ir_profiler`` — Inspects recorded Metal ``ProgramIR`` traces and MTPLX's
   registered ``launch_cuts`` catalog to pinpoint top dispatch/copy bottlenecks.
2. ``ledger`` — Persistent JSON experiment log + falsification memory so future
   cycles never waste GPU time re-testing known dead ends.
3. ``evaluator`` — Five-gate Pareto evaluator (pytest, bit-exact SHA-256 parity,
   native replay coverage, RAM ceiling, composite multi-workload tok/s) with an
   automatic macOS RAM-safety guard against double-loading giant models.
4. ``mutator`` — Worktree-isolated code/kernel patch proposer & applier that can
   call ANY OpenAI-compatible endpoint (including your own local ``mtplx serve``
   running Qwen4 35B for true recursive self-improvement).
5. ``loop`` — Orchestrates Phase A (launch-cut & engine-knob coordinate search)
   and Phase B (LLM-guided recursive code/kernel mutation cycles).
"""

from __future__ import annotations

__all__ = ["evaluator", "ir_profiler", "ledger", "loop", "mutator"]
