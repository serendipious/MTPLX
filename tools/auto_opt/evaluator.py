# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Five-gate Pareto evaluator with macOS RAM-safety guard for MTPLX Auto-Opt."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

REPO_ROOT = Path("/Users/ark/GitHub/MTPLX")
DEFAULT_MODEL = "/Users/ark/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
DEFAULT_EPHEMERAL_PORT = 18799

FAST_PYTEST_SUITE: tuple[str, ...] = (
    "tests/test_phase1_m4_optimizations.py",
    "tests/test_repo_suffix_automaton.py",
    "tests/test_dual_tier_moe.py",
    "tests/test_w1c_native_sites_and_adaptive.py",
    "tests/test_w1d_binding_and_cli_parity.py",
    "tests/test_memory_swap_budget_fixes.py",
    "tests/test_block_draft_quant_and_tree.py",
    "tests/test_block_draft_prompt_copy.py",
)

BENCH_GEN_PROMPT = (
    "Write a self-contained Python 3.12 module implementing a lock-free-style "
    "segmented LRU cache with weight-based eviction, per-key TTL expiration, "
    "hit/miss histogram telemetry, and a compact binary persistence format "
    "(header magic, CRC32 checksum, length-prefixed entries). Include type hints "
    "and clean docstrings, no prose outside code."
)


def build_edit_prompt(repo_root: Path = REPO_ROOT) -> str:
    sample = (repo_root / "mtplx/runtime.py").read_text(encoding="utf-8")[:5500]
    return (
        "Below is an excerpt from `mtplx/runtime.py`. Rewrite the ENTIRE excerpt verbatim "
        "except add a `budget_bytes: int | None = None` parameter to `pin_metadata_enabled` "
        "that auto-disables metadata pinning whenever `budget_bytes` is set and <= 48 GiB, "
        "and add a clear inline comment explaining why. Output only the updated Python code.\n\n"
        f"```python\n{sample}\n```"
    )


def detect_chip() -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def detect_running_mtplx_servers() -> list[dict[str, Any]]:
    """Return active ``mtplx.server.openai`` processes so we never double-load 60+ GB."""
    try:
        out = subprocess.check_output(["ps", "-axo", "pid,rss,command"], text=True)
    except Exception:
        return []
    servers: list[dict[str, Any]] = []
    my_pid = os.getpid()
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, rss_kb_s, cmd = parts
        if "mtplx.server.openai" not in cmd and "mtplx serve" not in cmd:
            continue
        try:
            pid = int(pid_s)
            if pid == my_pid:
                continue
            rss_gib = int(rss_kb_s) / (1024.0 * 1024.0)
        except ValueError:
            continue
        servers.append({"pid": pid, "rss_gib": round(rss_gib, 2), "cmd": cmd})
    return servers


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 180.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_completion(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 42,
    model_name: str = "mtplx",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "stream": False,
        "reasoning_effort": "none",
    }
    if temperature > 0.0:
        payload["top_p"] = 0.95
        payload["top_k"] = 20
    t0 = time.perf_counter()
    res = http_json(base_url, "POST", "/v1/chat/completions", payload, timeout=300.0)
    wall_s = time.perf_counter() - t0
    choice = (res.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    usage = res.get("usage") or {}
    timings = res.get("timings") or res.get("mtplx") or {}
    return {
        "wall_s": round(wall_s, 3),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "decode_tps": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 1),
        "draft_accepted": int(timings.get("draft_n_accepted") or 0),
        "draft_total": int(timings.get("draft_n") or 0),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    }


def run_fast_pytest(repo_root: Path = REPO_ROOT, python_exe: str | None = None) -> tuple[bool, str]:
    py = python_exe or str(repo_root / ".venv/bin/python")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    existing = [t for t in FAST_PYTEST_SUITE if (repo_root / t).is_file()]
    if not existing:
        return True, "no_tests_found"
    proc = subprocess.run(
        [py, "-m", "pytest", *existing, "-q"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 0:
        summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "passed"
        return True, summary
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-10:]
    return False, "pytest_failed: " + " | ".join(tail)


def compute_composite_score(metrics: dict[str, Any]) -> float:
    """Weighted throughput score prioritizing novel generation alongside coding edits."""
    gen0 = float(metrics.get("gen_t0_tps") or 0.0)
    gen1 = float(metrics.get("gen_t1_tps") or 0.0)
    ed2 = float(metrics.get("edit_2_tps") or 0.0)
    ed1 = float(metrics.get("edit_t1_tps") or 0.0)
    return round(0.40 * gen0 + 0.25 * gen1 + 0.20 * ed2 + 0.15 * ed1, 3)


@dataclass
class GateConfig:
    max_ram_gib: float = 40.0
    min_native_pct: float = 80.0
    max_single_metric_regression_pct: float = 2.5
    min_score_improvement_pct: float = 0.75
    require_exact_sha: bool = True


@dataclass
class EvalResult:
    metrics: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    accepted: bool = False
    verdict_reason: str = ""
    ir_dump_dir: str | None = None


def judge_candidate(
    metrics: dict[str, Any],
    *,
    baseline: dict[str, Any] | None,
    best: dict[str, Any] | None,
    gates: GateConfig,
    is_baseline: bool = False,
) -> tuple[bool, float, str]:
    score = compute_composite_score(metrics)
    if metrics.get("pytest_ok") is False:
        return False, score, f"gate1_pytest_failed: {metrics.get('pytest_summary')}"
    if int(metrics.get("signature_unstable_refusals") or 0) > 0:
        return False, score, f"gate3_signature_unstable={metrics['signature_unstable_refusals']}"
    if int(metrics.get("state_shared_refusals") or 0) > 0:
        return False, score, f"gate3_state_shared={metrics['state_shared_refusals']}"
    peak_ram = float(metrics.get("peak_ram_gib") or 0.0)
    if peak_ram > gates.max_ram_gib:
        return False, score, f"gate4_ram_exceeded: {peak_ram:.2f} GiB > {gates.max_ram_gib:.1f} GiB"
    if is_baseline or baseline is None:
        return True, score, "baseline_recorded"

    base_m = baseline.get("metrics") or {}
    if gates.require_exact_sha:
        for key in ("gen_t0_sha", "edit_2_sha"):
            b_sha = base_m.get(key)
            c_sha = metrics.get(key)
            if b_sha and c_sha and b_sha != c_sha:
                return False, score, f"gate2_sha_mismatch on {key}: {c_sha} != {b_sha}"

    ref = best or baseline
    ref_m = ref.get("metrics") or {}
    ref_score = float(ref.get("score") or 0.0)
    # Anti-regression floor on individual metrics
    for key in ("gen_t0_tps", "gen_t1_tps", "edit_2_tps"):
        r_val = float(ref_m.get(key) or 0.0)
        c_val = float(metrics.get(key) or 0.0)
        if r_val > 0.0:
            drop_pct = 100.0 * (r_val - c_val) / r_val
            if drop_pct > gates.max_single_metric_regression_pct:
                return (
                    False,
                    score,
                    f"gate5_regression on {key}: {c_val:.1f} vs {r_val:.1f} (-{drop_pct:.1f}%)",
                )

    gain_pct = 100.0 * (score - ref_score) / max(1e-6, ref_score)
    if gain_pct < gates.min_score_improvement_pct:
        return False, score, f"gate5_below_threshold: {score:.2f} vs {ref_score:.2f} ({gain_pct:+.2f}%)"
    return True, score, f"pareto_win: {score:.2f} vs {ref_score:.2f} ({gain_pct:+.2f}%)"


def evaluate_live_server(
    base_url: str,
    *,
    repo_root: Path = REPO_ROOT,
    run_tests: bool = False,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Run deterministic multi-workload probes against an already-running ``mtplx serve``."""
    metrics: dict[str, Any] = {"attach_url": base_url}
    if run_tests:
        ok, summary = run_fast_pytest(repo_root)
        metrics["pytest_ok"] = ok
        metrics["pytest_summary"] = summary
        if not ok:
            return metrics

    edit_prompt = build_edit_prompt(repo_root)
    # Pick the advertised model id from /v1/models if available
    model_name = "mtplx"
    try:
        models_res = http_json(base_url, "GET", "/v1/models", timeout=10.0)
        data = models_res.get("data") or []
        if data and data[0].get("id"):
            model_name = str(data[0]["id"])
    except Exception:
        pass
    metrics["served_model"] = model_name

    # Warmup tiny call
    run_completion(base_url, "Say ok.", max_tokens=8, temperature=0.0, model_name=model_name)

    g0 = run_completion(base_url, BENCH_GEN_PROMPT, max_tokens=max_tokens, temperature=0.0, model_name=model_name)
    g1 = run_completion(base_url, BENCH_GEN_PROMPT, max_tokens=max_tokens, temperature=1.0, model_name=model_name)
    e1 = run_completion(base_url, edit_prompt, max_tokens=max_tokens, temperature=0.0, model_name=model_name)
    e2 = run_completion(base_url, edit_prompt, max_tokens=max_tokens, temperature=0.0, model_name=model_name)
    et1 = run_completion(base_url, edit_prompt, max_tokens=max_tokens, temperature=1.0, model_name=model_name)

    metrics.update(
        {
            "gen_t0_tps": g0["decode_tps"],
            "gen_t0_sha": g0["sha256"],
            "gen_t0_acc": f"{g0['draft_accepted']}/{g0['draft_total']}",
            "gen_t1_tps": g1["decode_tps"],
            "gen_t1_acc": f"{g1['draft_accepted']}/{g1['draft_total']}",
            "edit_1_tps": e1["decode_tps"],
            "edit_2_tps": e2["decode_tps"],
            "edit_2_sha": e2["sha256"],
            "edit_2_wall_s": e2["wall_s"],
            "edit_t1_tps": et1["decode_tps"],
        }
    )

    try:
        health = http_json(base_url, "GET", "/health", timeout=10.0)
        eng = health.get("native_engine") or health.get("engine") or {}
        metrics["native_round_pct"] = eng.get("native_round_pct") or health.get("native_round_pct")
        decl = eng.get("decline_counters") or health.get("decline_counters") or {}
        metrics["decline_counters"] = decl
        metrics["signature_unstable_refusals"] = int(decl.get("signature_unstable") or 0)
        metrics["state_shared_refusals"] = int(decl.get("state_shared") or 0)
        mem = health.get("memory") or health.get("mlx_memory") or {}
        peak_b = mem.get("peak_bytes") or mem.get("mlx_peak_bytes") or 0
        if peak_b:
            metrics["peak_ram_gib"] = round(float(peak_b) / (1024**3), 2)
    except Exception:
        pass
    return metrics


def evaluate_isolated_candidate(
    *,
    model_path: str = DEFAULT_MODEL,
    repo_root: Path = REPO_ROOT,
    extra_env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    port: int = DEFAULT_EPHEMERAL_PORT,
    dump_ir: bool = False,
    allow_coexist: bool = False,
    run_tests: bool = True,
    max_tokens: int = 256,
) -> tuple[dict[str, Any], str | None]:
    """Spawn an isolated ``mtplx serve`` with RAM safety guard and run all 5 gates."""
    if not allow_coexist:
        running = detect_running_mtplx_servers()
        if running:
            pids = ", ".join(f"PID {s['pid']} ({s['rss_gib']} GiB RSS)" for s in running)
            raise RuntimeError(
                f"RAM-safety guard blocked spawning a second model server while live server(s) "
                f"are running: {pids}. Stop the live server first, pass --attach-url, or pass --allow-coexist."
            )

    metrics: dict[str, Any] = {}
    if run_tests:
        ok, summary = run_fast_pytest(repo_root)
        metrics["pytest_ok"] = ok
        metrics["pytest_summary"] = summary
        if not ok:
            return metrics, None

    tmp_dir = Path(tempfile.mkdtemp(prefix="mtplx_autoopt_"))
    ssd_dir = tmp_dir / "session_bank"
    ir_dir = (tmp_dir / "ir_dump") if dump_ir else None
    log_path = tmp_dir / "serve.log"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root)
    env["MTPLX_SSD_SESSION_CACHE_DIR"] = str(ssd_dir)
    if ir_dir is not None:
        ir_dir.mkdir(parents=True, exist_ok=True)
        env["MTPLX_NATIVE_ENGINE_DUMP"] = str(ir_dir)
    if extra_env:
        env.update(extra_env)

    py = str(REPO_ROOT / ".venv/bin/python")
    cmd = [
        py,
        "-m",
        "mtplx",
        "serve",
        "--model",
        model_path,
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--workspace-root",
        str(repo_root),
        *(extra_args or []),
    ]
    base_url = f"http://127.0.0.1:{port}"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, cwd=str(repo_root))
    try:
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"candidate server exited early (rc={proc.returncode})")
            try:
                h = http_json(base_url, "GET", "/health", timeout=5.0)
                if isinstance(h, dict) and ("warmup" in h or h.get("load_time_s") is not None):
                    w = h.get("warmup")
                    if not isinstance(w, dict) or w.get("state") in (None, "done", "skipped"):
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("candidate server did not become ready within 180s")
        time.sleep(2.0)
        live_m = evaluate_live_server(base_url, repo_root=repo_root, run_tests=False, max_tokens=max_tokens)
        metrics.update(live_m)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()

    # Scan server log for refusal counters even if /health omitted them
    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    if "REFUSED (signature_unstable)" in log_text:
        metrics["signature_unstable_refusals"] = max(
            int(metrics.get("signature_unstable_refusals") or 0),
            log_text.count("REFUSED (signature_unstable)"),
        )
    if "state_shared" in log_text and "REFUSED" in log_text:
        metrics["state_shared_refusals"] = max(
            int(metrics.get("state_shared_refusals") or 0),
            log_text.count("REFUSED (state_shared)"),
        )
    if not dump_ir:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return metrics, None
    return metrics, str(ir_dir)
