"""Unit tests for C++ RepoSuffixIndex and background WorkspaceSuffixManager."""

from __future__ import annotations

from pathlib import Path
import time

import pytest

from mtplx.block_draft.serve_loop import _PromptCopy
from mtplx.engine import runtime as eng_rt
from mtplx.repo_suffix_automaton import (
    WorkspaceSuffixManager,
    get_workspace_index,
    iter_workspace_source_files,
    resolve_workspace_root,
    set_default_workspace_root,
    workspace_scope,
)


class _DummyTokenizer:
    """Deterministic byte-level tokenizer for hermetic unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [100 + b for b in text.encode("utf-8")]


def test_native_repo_suffix_index_spans_and_boundaries() -> None:
    native = eng_rt.native_module()
    assert native is not None
    idx = native.RepoSuffixIndex(100_000, 14)

    file_a = list(range(1000, 1050))
    file_b = list(range(2000, 2040))
    assert idx.add_file_tokens(file_a) == 50
    assert idx.add_file_tokens(file_b) == 40

    # 10-token match -> escalates cleanly to width 12.
    q10 = list(range(1010, 1020))
    hit12 = idx.block(q10, 12, 200_000, 20)
    assert hit12 is not None
    drafts, block_ids, cand_ids, q_probs = hit12
    assert drafts == list(range(1020, 1031))
    assert tuple(block_ids.shape) == (1, 12)
    assert tuple(cand_ids.shape) == (11, 20)
    assert tuple(q_probs.shape) == (11, 20)

    # 6-token short-span match works when 10-token misses.
    q6 = [9999, 9998, 9997, 9996] + list(range(2005, 2011))
    hit4 = idx.block(q6, 4, 200_000, 20, True)
    assert hit4 is not None
    assert hit4[0] == [2011, 2012, 2013]

    # File boundary sentinel (-1) prevents cross-file bleed.
    cross = list(range(1042, 1050))  # only 8 tokens at end of file_a
    assert idx.block(cross, 4, 200_000, 20, True) is None

    st = idx.stats()
    assert st["files_indexed"] == 2
    assert st["hits_span10"] >= 1
    assert st["hits_span6"] >= 1


def test_workspace_manager_ignores_secrets_and_gitignore(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("ignored_dir/\n*.log\n", encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "def compute_router_top_k(hidden_states, gate_weight):\n    return hidden_states @ gate_weight.T\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("API_KEY=super_secret_token_value_123456\n", encoding="utf-8")
    (tmp_path / "debug.log").write_text("ignored log line with many tokens\n", encoding="utf-8")
    ign = tmp_path / "ignored_dir"
    ign.mkdir()
    (ign / "skip.py").write_text("def should_never_be_indexed(): pass\n", encoding="utf-8")

    files = iter_workspace_source_files(tmp_path)
    names = [p.name for p in files]
    assert names == ["app.py"]

    tok = _DummyTokenizer()
    mgr = WorkspaceSuffixManager(tmp_path, tok, sync_build=True)
    assert mgr.stats()["files_indexed"] == 1

    # Query prefix from app.py WITHOUT putting app.py in prompt!
    query = tok.encode("def compute_router_")
    hit = mgr.block(query, 8, 200_000, 20)
    assert hit is not None
    expected_next = tok.encode("top_k(h")
    assert hit[0] == expected_next

    # Verify _PromptCopy falls back to repo_index when prompt misses.
    native = eng_rt.native_module()
    pc = _PromptCopy(native.BatchMtpPromptIndex, 200_000, 20, False, True, True, True, mgr)
    prompt_unrelated = tuple(tok.encode("Write a router helper function."))
    b = pc.propose(prompt_unrelated, list(query), 4, 64)
    assert b is not None
    assert pc.repo_hits == 1
    assert pc.stats()["context_copy_verify_rows"]["repo_matches"] == 1

    # Verify live session-output feeding lets Turn 2 copy Turn 1's generated code at width=16!
    gen_code = tok.encode("def newly_generated_turn1_helper(alpha, beta):\n    return alpha * beta + 42\n")
    assert mgr.ingest_generated_tokens(gen_code) == len(gen_code)
    assert mgr.stats()["session_chunks_ingested"] == 1
    q_turn2 = tok.encode("def newly_generated_")
    hit16 = mgr.block(q_turn2, 16, 200_000, 20)
    assert hit16 is not None and len(hit16[0]) == 15


def test_workspace_scope_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d1 = tmp_path / "repo1"
    d2 = tmp_path / "repo2"
    d1.mkdir()
    d2.mkdir()
    monkeypatch.delenv("MTPLX_WORKSPACE_ROOT", raising=False)
    set_default_workspace_root(d1)
    try:
        assert resolve_workspace_root() == str(d1.resolve())
        with workspace_scope(d2) as scoped:
            assert scoped == str(d2.resolve())
            assert resolve_workspace_root() == str(d2.resolve())
        assert resolve_workspace_root() == str(d1.resolve())
    finally:
        set_default_workspace_root(None)
