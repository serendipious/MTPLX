# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recursive LLM patch proposer & git-worktree isolator for MTPLX Auto-Opt.

Connects to ANY OpenAI-compatible endpoint — including your own local
``mtplx serve`` running Qwen4 35B (``http://127.0.0.1:8000/v1``) — feeds it the
IR bottleneck profile + falsification ledger + focused source slice, parses a
strict search/replace patch proposal, applies it inside an isolated git
worktree, rebuilds ``native/`` if C++ changed, and cleanly tears down rejected
worktrees.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import urllib.request

REPO_ROOT = Path("/Users/ark/GitHub/MTPLX")

# Allowlist of mutable engine/kernel/serving paths the automated proposer may edit.
ALLOWED_PATH_PREFIXES: tuple[str, ...] = (
    "mtplx/block_draft/",
    "mtplx/kernels/",
    "mtplx/engine/",
    "mtplx/runtime.py",
    "mtplx/server/openai.py",
    "mtplx/repo_suffix_automaton.py",
    "mtplx/dual_tier_moe.py",
    "native/engine/",
)


@dataclass
class MutationProposal:
    name: str
    hypothesis: str
    file: str
    target: str
    replacement: str
    expected_gain: str
    raw_response: str = ""


def is_allowed_mutation_path(rel_path: str) -> bool:
    norm = rel_path.lstrip("./").replace("\\", "/")
    if ".." in norm or norm.startswith("/"):
        return False
    return any(norm == p or norm.startswith(p) for p in ALLOWED_PATH_PREFIXES)


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract the first JSON object from raw LLM output (handling fenced blocks)."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for blob in fenced:
        try:
            obj = json.loads(blob)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("LLM proposer response did not contain a valid JSON object")


def propose_mutation_via_llm(
    *,
    proposer_base_url: str,
    proposer_model: str | None = None,
    api_key: str = "",
    bottleneck_report: str,
    ledger_context: str,
    target_file: str,
    code_excerpt: str,
    timeout: float = 180.0,
) -> MutationProposal:
    """Ask an OpenAI-compatible LLM (e.g. local Qwen4 35B) for one surgical optimization patch."""
    base = proposer_base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = base + "/v1"

    model = proposer_model
    if not model:
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=10.0) as r:
                d = json.loads(r.read().decode("utf-8"))
                model = str((d.get("data") or [{}])[0].get("id") or "mtplx")
        except Exception:
            model = "mtplx"

    system_msg = (
        "You are an expert Apple Silicon Metal/MLX LLM inference systems engineer optimizing MTPLX. "
        "Propose ONE small, surgical, 100% lossless (Class A bit-exact or Class B exact rejection sampling) "
        "optimization patch for the provided file slice. Never propose any idea listed under Proven Falsifications. "
        "Respond ONLY with a single JSON object inside ```json ... ``` with keys: "
        "name, hypothesis, file, target, replacement, expected_gain. "
        "`target` MUST match an exact contiguous substring of the provided code excerpt."
    )
    user_msg = (
        f"{bottleneck_report}\n\n"
        f"{ledger_context}\n\n"
        f"## Target File: `{target_file}`\n"
        f"```python\n{code_excerpt}\n```\n\n"
        "Return ONE surgical JSON patch now."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.2,
        "max_tokens": 1200,
        "stream": False,
        "reasoning_effort": "none",
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "")
    obj = _extract_json_block(raw)
    rel_file = str(obj.get("file") or target_file).strip()
    if not is_allowed_mutation_path(rel_file):
        raise ValueError(f"Disallowed mutation path proposed: {rel_file}")
    target = str(obj.get("target") or "")
    replacement = str(obj.get("replacement") or "")
    if not target or target == replacement:
        raise ValueError("Proposal had empty or no-op target/replacement")
    return MutationProposal(
        name=str(obj.get("name") or "unnamed_mutation")[:64],
        hypothesis=str(obj.get("hypothesis") or ""),
        file=rel_file,
        target=target,
        replacement=replacement,
        expected_gain=str(obj.get("expected_gain") or ""),
        raw_response=raw,
    )


class IsolatedWorktree:
    """Context manager creating a clean temporary git worktree + syncing uncommitted edits."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self.path: Path | None = None

    def __enter__(self) -> Path:
        wt = Path(tempfile.mkdtemp(prefix="mtplx_wt_"))
        shutil.rmtree(wt, ignore_errors=True)
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(wt), "HEAD"],
            cwd=str(self.repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        # Overlay current working-tree edits so mutations build on top of local improvements.
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(self.repo_root), text=True
        )
        for line in status.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip()
            src = self.repo_root / rel
            dst = wt / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        # Share the compiled .venv and native/build extension directories
        for rel_link in (".venv", "native/build"):
            src_dir = self.repo_root / rel_link
            dst_dir = wt / rel_link
            if src_dir.exists() and not dst_dir.exists():
                dst_dir.parent.mkdir(parents=True, exist_ok=True)
                dst_dir.symlink_to(src_dir)
        self.path = wt
        return wt

    def __exit__(self, *_exc: Any) -> None:
        if self.path is None:
            return
        try:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(self.path)],
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
            )
        finally:
            shutil.rmtree(self.path, ignore_errors=True)
            self.path = None


def apply_proposal_in_worktree(wt_root: Path, proposal: MutationProposal) -> bool:
    """Apply ``proposal`` inside ``wt_root`` and rebuild native extension if C++ changed."""
    fpath = wt_root / proposal.file
    if not fpath.is_file():
        return False
    text = fpath.read_text(encoding="utf-8")
    if proposal.target not in text:
        return False
    updated = text.replace(proposal.target, proposal.replacement, 1)
    fpath.write_text(updated, encoding="utf-8")

    if proposal.file.startswith("native/"):
        py = str(REPO_ROOT / ".venv/bin/python")
        proc = subprocess.run(
            ["bash", "native/build.sh", py],
            cwd=str(wt_root),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"native/build.sh failed: {proc.stderr[-500:]}")
    return True
