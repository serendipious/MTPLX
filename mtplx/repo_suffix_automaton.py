# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Background .gitignore-aware Workspace/Repo Suffix Index for exact speculative drafting.

Indexes local repository source files on a low-priority background CPU thread into
the native C++ ``mtplx._engine.RepoSuffixIndex`` (dual 10-token + 6-token rolling
hash tables, <5 us/probe, zero GPU cost). Proposals are verified by the full target
model via exact rejection sampling (Class A greedy / Class B sampled), so the output
distribution is 100% unchanged while coding edits/imports/refactors accelerate even
when the referenced code was never pasted into the prompt.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import fnmatch
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator

from mtplx.engine import runtime as _engine_runtime

logger = logging.getLogger(__name__)

ENV_WORKSPACE_ROOT = "MTPLX_WORKSPACE_ROOT"
ENV_WORKSPACE_MAX_TOKENS = "MTPLX_WORKSPACE_SUFFIX_MAX_TOKENS"
DEFAULT_MAX_TOKENS = 4_000_000
MAX_FILE_BYTES = 256 * 1024

_ALLOWED_SUFFIXES = frozenset({
    ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".rs", ".go", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp",
    ".m", ".mm", ".metal", ".swift", ".java", ".kt", ".kts", ".rb",
    ".sh", ".zsh", ".bash", ".md", ".toml", ".yaml", ".yml", ".json",
    ".sql", ".css", ".scss", ".html", ".xml", ".cmake",
})

_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build", "target",
    ".next", ".nuxt", "build-stage", ".tox", ".eggs",
})

_SECRET_PATTERNS = (
    ".env", ".env.*", "*secret*", "*credential*", "*.pem", "*.key",
    "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
)

_request_workspace_root: ContextVar[str | None] = ContextVar(
    "mtplx_request_workspace_root", default=None
)

_registry_lock = threading.Lock()
_default_workspace_root: str | None = None
_managers: dict[tuple[str, int], "WorkspaceSuffixManager"] = {}


def set_default_workspace_root(root: str | Path | None) -> str | None:
    """Configure the process-wide opt-in workspace root (e.g. from ``--workspace-root``)."""

    global _default_workspace_root
    if root is None or not str(root).strip():
        _default_workspace_root = None
        return None
    resolved = str(Path(root).expanduser().resolve())
    if not Path(resolved).is_dir():
        logger.warning("[mtplx] workspace root does not exist: %s", resolved)
        return None
    _default_workspace_root = resolved
    return resolved


def resolve_workspace_root(explicit: str | Path | None = None) -> str | None:
    """Resolve active workspace root: explicit > request ContextVar > CLI default > env."""

    for candidate in (
        explicit,
        _request_workspace_root.get(),
        _default_workspace_root,
        os.environ.get(ENV_WORKSPACE_ROOT),
    ):
        if candidate is None:
            continue
        text = str(candidate).strip()
        if not text:
            continue
        p = Path(text).expanduser()
        if p.is_dir():
            return str(p.resolve())
    return None


@contextmanager
def workspace_scope(root: str | Path | None) -> Iterator[str | None]:
    """Bind a per-request workspace root (e.g. from ``X-MTPLX-Workspace`` header)."""

    resolved = resolve_workspace_root(root) if root else None
    token = _request_workspace_root.set(resolved)
    try:
        yield resolved
    finally:
        _request_workspace_root.reset(token)


def _load_gitignore_patterns(root: Path) -> list[str]:
    gi = root / ".gitignore"
    patterns: list[str] = []
    if not gi.is_file():
        return patterns
    try:
        for raw in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            patterns.append(line.rstrip("/"))
    except OSError:
        pass
    return patterns


def _is_secret_name(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in _SECRET_PATTERNS)


def _matches_gitignore(rel_posix: str, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
            return True
    return False


def iter_workspace_source_files(root: Path) -> list[Path]:
    """Collect .gitignore-filtered, non-secret source files sorted newest-mtime first."""

    patterns = _load_gitignore_patterns(root)
    files: list[tuple[float, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        kept_dirs = []
        for d in dirnames:
            if d in _SKIP_DIRS or d.startswith("."):
                continue
            rel_d = (rel_dir / d).as_posix() if str(rel_dir) != "." else d
            if _matches_gitignore(rel_d, d, patterns):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in filenames:
            if _is_secret_name(fname):
                continue
            p = Path(dirpath) / fname
            if p.suffix.lower() not in _ALLOWED_SUFFIXES and fname != "CMakeLists.txt":
                continue
            rel_f = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
            if _matches_gitignore(rel_f, fname, patterns):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if 0 < st.st_size <= MAX_FILE_BYTES:
                files.append((st.st_mtime, p))
    # Index most-recently-edited files first so hot repo files populate immediately.
    files.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in files]


class WorkspaceSuffixManager:
    """Manages one native ``RepoSuffixIndex`` populated asynchronously in the background."""

    def __init__(
        self,
        root: Path,
        tokenizer: Any,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        sync_build: bool = False,
    ) -> None:
        native = _engine_runtime.native_module() if _engine_runtime.enabled() else None
        cls = getattr(native, "RepoSuffixIndex", None)
        if cls is None:
            raise RuntimeError("RepoSuffixIndex not available in loaded mtplx._engine")
        self.root = root
        self.tokenizer = tokenizer
        self.max_tokens = int(max_tokens)
        self.index = cls(self.max_tokens)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._build_elapsed_s: float = 0.0
        self._file_mtimes: dict[str, float] = {}
        self._last_refresh_s: float = 0.0
        self._session_chunks_ingested: int = 0
        self._thread: threading.Thread | None = None
        if sync_build:
            self._build_once()
        else:
            self._thread = threading.Thread(
                target=self._build_once,
                name=f"mtplx-repo-suffix-{root.name}",
                daemon=True,
            )
            self._thread.start()

    def _encode_text(self, text: str) -> list[int]:
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        if isinstance(enc, list):
            return [int(t) for t in enc]
        return [int(t) for t in list(enc)]

    def _build_once(self) -> None:
        t0 = time.perf_counter()
        total = 0
        try:
            for idx, path in enumerate(iter_workspace_source_files(self.root)):
                if self._stop.is_set() or total >= self.max_tokens:
                    break
                if idx > 0 and (idx & 3) == 0:
                    # Yield GIL periodically so background indexing never contends
                    # with live GPU decode submission on the request thread.
                    time.sleep(0.001)
                try:
                    raw = path.read_bytes()
                    if b"\x00" in raw[:4096]:
                        continue
                    text = raw.decode("utf-8", errors="ignore")
                    if not text:
                        continue
                    toks = self._encode_text(text)
                    added = int(self.index.add_file_tokens(toks))
                    total += added
                    try:
                        self._file_mtimes[str(path)] = path.stat().st_mtime
                    except OSError:
                        pass
                except Exception:
                    continue
        finally:
            self._build_elapsed_s = time.perf_counter() - t0
            self._last_refresh_s = time.monotonic()
            self._ready.set()
            logger.info(
                "[mtplx] workspace suffix index ready: root=%s stats=%s elapsed=%.2fs",
                self.root,
                self.index.stats(),
                self._build_elapsed_s,
            )

    def wait_ready(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout=timeout)

    def block(
        self,
        tokens: list[int],
        width: int,
        limit: int,
        support: int,
        allow_short_span: bool = True,
    ) -> Any:
        return self.index.block(tokens, width, limit, support, allow_short_span)

    def ingest_generated_tokens(self, tokens: list[int] | tuple[int, ...]) -> int:
        """Feed completed assistant output / tool results back into the live suffix index.

        Costs <0.1 ms on CPU and lets multi-turn coding sessions copy code the model
        just wrote in Turn 1 at M=12/16 speed in Turn 2 (100% exact verification).
        """

        if len(tokens) < 16:
            return 0
        clean = [int(t) for t in tokens if int(t) >= 0]
        added = int(self.index.add_file_tokens(clean))
        if added > 0:
            self._session_chunks_ingested += 1
        return added

    def refresh_changed_files(self, *, min_interval_s: float = 5.0) -> int:
        """Incrementally re-index files modified on disk since the last scan."""

        if not self._ready.is_set():
            return 0
        now = time.monotonic()
        if (now - self._last_refresh_s) < min_interval_s:
            return 0
        self._last_refresh_s = now
        reindexed = 0
        for path in iter_workspace_source_files(self.root):
            key = str(path)
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if self._file_mtimes.get(key) == mtime:
                continue
            try:
                raw = path.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                toks = self._encode_text(raw.decode("utf-8", errors="ignore"))
                if int(self.index.add_file_tokens(toks)) > 0:
                    reindexed += 1
                self._file_mtimes[key] = mtime
            except Exception:
                continue
        return reindexed

    def stats(self) -> dict[str, Any]:
        out = dict(self.index.stats())
        out["root"] = str(self.root)
        out["ready"] = self._ready.is_set()
        out["build_elapsed_s"] = round(self._build_elapsed_s, 3)
        out["session_chunks_ingested"] = self._session_chunks_ingested
        return out


def get_workspace_index(
    tokenizer: Any,
    *,
    explicit_root: str | Path | None = None,
    sync_build: bool = False,
) -> WorkspaceSuffixManager | None:
    """Return (or lazily start) the background workspace suffix index if configured."""

    if tokenizer is None:
        return None
    root_str = resolve_workspace_root(explicit_root)
    if root_str is None:
        return None
    native = _engine_runtime.native_module() if _engine_runtime.enabled() else None
    if getattr(native, "RepoSuffixIndex", None) is None:
        return None
    key = (root_str, id(tokenizer))
    with _registry_lock:
        mgr = _managers.get(key)
        if mgr is None:
            raw_max = (os.environ.get(ENV_WORKSPACE_MAX_TOKENS) or "").strip()
            max_toks = int(raw_max) if raw_max.isdigit() else DEFAULT_MAX_TOKENS
            mgr = WorkspaceSuffixManager(
                Path(root_str),
                tokenizer,
                max_tokens=max_toks,
                sync_build=sync_build,
            )
            _managers[key] = mgr
        return mgr
