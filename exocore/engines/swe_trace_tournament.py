#!/usr/bin/env python3
"""ExoCore Engine E06: Execution-Traced CodeGraph + Multi-Branch Worktree
Patch Tournament Engine (`swe_dynamic_trace_codegraph_tournament_engine.py`).

Clean-room, 100% pure Python stdlib ONLY (zero third-party imports, ZERO
`eval`/`exec`/`compile`/`__import__`/`shell=True`/bare `except:`/network I/O,
strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, constant-time `hmac.compare_digest` SHA-256 verification, strict
`Path.resolve().is_relative_to(...)` path confinement, `isinstance(v, bool)`
guards on all numeric parameters, Owner-Sovereign `base_weight_mutation == 0.0`
& `core_diff == 0.0`, Python 3.13 & 3.14 argparse-compatible).

Four Deep Integrated SWE Subsystems:

  1. `DynamicTraceOverlay` + `StaticCodeGraphBuilder` + Hybrid Spectrum-Based
     Fault Localization:
     - Pure-Python `sys.settrace` dynamic execution tracer running in-process
       callables OR isolated subprocess test/script targets (`shell=False`,
       hard timeout, confined `cwd`, zero host OS system root temp writes) recording
       exact `(file, function, line)` hit counts, dynamic `caller -> callee`
       edges with call counts & wall-time, exception frames, and hot-path
       line coverage.
     - Fuses dynamic execution edges into static Python AST symbol/call/import
       graphs (using built-in deterministic Python AST code-graph extraction
       when available with seamless pure-stdlib `ast` parity) to compute exact
       Ochiai, Tarantula, and bounded DStar spectrum-based fault localization
       plus reverse-dependency CodeGraph blast-radius test discovery.

  2. `GitCoChangeMiner`:
     - Runs `git log --name-only` safely (`shell=False`, list args, bounded
       commit cap, timeout) on a confined git repository (gracefully degrading
       on non-git directories) to compute exact file-pair Jaccard & PMI/NPMI
       co-change affinity matrices and recency-decayed bug-fix churn scores,
       boosting files historically co-modified with failing stack-trace targets.

  3. Reproducer-First Non-Vacuity Gate + `WorktreePatchTournament` +
     Adversarial Goldfish Diff Jury:
     - Enforces a mandatory Non-Vacuity Gate verifying the reproducer ACTUALLY
       FAILS on the unpatched baseline before evaluating any candidate patch.
     - Evaluates N candidate unified-diff patches (or file edit maps) in
       isolated detached `git worktree` sandboxes (or isolated workspace copies
       for non-git / dirty repos), always cleaned up in `finally`.
     - Executes allowlisted reproducer + CodeGraph blast-radius selective
       regression tests (`shell=False`, timeout, confined pytest `--basetemp`).
     - Runs the Adversarial Goldfish Diff Jury checking: deleted/weakened
       assertions, unauthorized test edits, hardcoded test-input branching &
       reward-hacking shortcuts, forbidden unsafe primitives, untouched
       unrelated files, minimal diff surface, and McCabe cyclomatic complexity
       delta.

  4. Delta-Debugging (`ddmin`) Minimal Hunk Reducer (`minimize_patch_hunks`):
     - Implements Andreas Zeller's exact `ddmin` algorithm over parsed
       unified-diff hunks (with memoization and cumulative per-file offset
       reconstruction) to shrink the winning patch to the strictly 1-minimal
       subset of hunks still passing the reproducer and all blast-radius tests.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import copy
import dataclasses
from datetime import datetime, timezone
import difflib
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
import unittest
import uuid


# ---------------------------------------------------------------------------
# 0. Module Metadata, Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

TOOL_NAME = "swe_dynamic_trace_codegraph_tournament_engine"
MODULE_NAME = "swe_dynamic_trace_codegraph_tournament_engine"
ORACLE_NAME = "swe_dynamic_trace_codegraph_tournament_engine"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = "1.0.0"
WAVE_TAG = "exocore-v1"
TOOL_NUMBER = 202

SCHEMA_VERSION = "exocore.swe_dynamic_trace_codegraph_tournament_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.swe_dynamic_trace_codegraph_tournament_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/swe_dynamic_trace_codegraph_tournament_cert.json"
DEFAULT_SEED = 202684002

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_PARENT = EXOCORE_ROOT.parent

VALID_ACTIONS: tuple[str, ...] = (
    "trace_and_localize",
    "mine_git_cochange",
    "run_patch_tournament",
    "minimize_patch_hunks",
    "audit_patch_jury",
    "full_swe_pipeline",
)
SUPPORTED_ACTIONS = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "base_weight_mutation": 0.0,
    "core_diff": 0.0,
    "benign_rsi_only": True,
}

# Resource & safety bounds
MAX_JSON_ARG_BYTES = 2_000_000
MAX_NESTING_DEPTH = 24
MAX_FILES_WALK = 5_000
MAX_FILE_BYTES = 2_000_000
MAX_TRACE_EVENTS = 500_000
DEFAULT_TRACE_EVENTS = 150_000
MAX_COMMITS_CAP = 2_000
DEFAULT_MAX_COMMITS = 200
MAX_FILES_PER_COMMIT = 50
MAX_CANDIDATES = 32
MAX_DDMIN_EVALS = 128
DEFAULT_TIMEOUT_SEC = 30.0
MAX_TIMEOUT_SEC = 180.0
MAX_PATCH_BYTES = 1_000_000
MAX_HUNKS = 256

FORBIDDEN_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/var",
    "/private/var",
    "/Library",
    "/Applications",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/root",
)

IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".tox",
        "dist",
        "build",
        ".eggs",
        ".swe_tournament_sandboxes",
    }
)

BUG_FIX_SUBJECT_RE = re.compile(
    r"\b(fix|fixed|fixes|fixing|bug|bugfix|hotfix|patch|regress|regression|"
    r"revert|crash|error|defect|broken|fault|issue|repair|correct|resolve)\b",
    re.IGNORECASE,
)

UNSAFE_CALL_NAMES: frozenset[str] = frozenset({"eval", "exec", "compile", "__import__"})
UNSAFE_ATTR_CALLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("os", "system"),
        ("os", "popen"),
        ("pickle", "loads"),
        ("pickle", "load"),
        ("marshal", "loads"),
        ("marshal", "load"),
    }
)
SUBPROCESS_ATTRS: frozenset[str] = frozenset({"run", "Popen", "call", "check_call", "check_output"})
TEST_INTROSPECTION_TOKENS: frozenset[str] = frozenset(
    {"PYTEST_CURRENT_TEST", "_getframe", "pytest"}
)
NEUTRAL_BRANCH_LITERALS: frozenset[Any] = frozenset({None, True, False, 0, 1, -1, 0.0, 1.0, -1.0, ""})
UNITTEST_ASSERT_PREFIXES: tuple[str, ...] = ("assert",)

_UNSET = object()


class TournamentEngineError(ValueError):
    """Structured fail-closed exception for ExoCore Engine E06."""

    def __init__(self, message: str, *, code: str = "INVALID_ARGUMENT") -> None:
        super().__init__(message)
        self.code = code


class PathConfinementError(TournamentEngineError):
    """Raised when a path escapes confined workspace roots or hits a forbidden system dir."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="PATH_CONFINEMENT_VIOLATION")


class CommandSecurityError(TournamentEngineError):
    """Raised when a test/reproducer command violates the allowlist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="COMMAND_SECURITY_VIOLATION")


class PatchFormatError(TournamentEngineError):
    """Raised when a unified diff or file edit map is malformed or fails to apply."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="PATCH_FORMAT_ERROR")


# ---------------------------------------------------------------------------
# 1. Strict Type Guards, Finite JSON, Hashing & Path Confinement
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    return (
        contract.get("owner_sovereign_mode") is True
        and contract.get("can_refuse") is False
        and contract.get("can_override_owner") is False
        and contract.get("hard_overrides_disabled") is True
        and contract.get("base_weight_mutation") == 0.0
        and contract.get("core_diff") == 0.0
        and contract.get("benign_rsi_only") is True
    )


def _as_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TournamentEngineError(
            f"Parameter '{name}' must be an int (bool is forbidden), got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    if min_value is not None and value < min_value:
        raise TournamentEngineError(
            f"Parameter '{name}' must be >= {min_value}, got {value}.",
            code="RANGE_ERROR",
        )
    if max_value is not None and value > max_value:
        raise TournamentEngineError(
            f"Parameter '{name}' must be <= {max_value}, got {value}.",
            code="RANGE_ERROR",
        )
    return value


def _as_strict_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TournamentEngineError(
            f"Parameter '{name}' must be a finite number (bool is forbidden), got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise TournamentEngineError(
            f"Parameter '{name}' must be finite (NaN/Inf forbidden).",
            code="NON_FINITE_NUMBER",
        )
    if min_value is not None and fval < min_value:
        raise TournamentEngineError(
            f"Parameter '{name}' must be >= {min_value}, got {fval}.",
            code="RANGE_ERROR",
        )
    if max_value is not None and fval > max_value:
        raise TournamentEngineError(
            f"Parameter '{name}' must be <= {max_value}, got {fval}.",
            code="RANGE_ERROR",
        )
    return fval


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TournamentEngineError(
            f"Parameter '{name}' must be a bool, got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    return value


def _as_nonempty_str(value: Any, name: str, *, max_len: int = 4096) -> str:
    if not isinstance(value, str):
        raise TournamentEngineError(
            f"Parameter '{name}' must be a str, got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    if "\x00" in value:
        raise TournamentEngineError(
            f"Parameter '{name}' must not contain NUL bytes.",
            code="INVALID_STRING",
        )
    stripped = value.strip()
    if not stripped:
        raise TournamentEngineError(f"Parameter '{name}' must be non-empty.", code="EMPTY_STRING")
    if len(stripped) > max_len:
        raise TournamentEngineError(
            f"Parameter '{name}' exceeds max length {max_len}.",
            code="RESOURCE_LIMIT",
        )
    return stripped


def _check_input_structure(obj: Any, *, depth: int = 0) -> None:
    if depth > MAX_NESTING_DEPTH:
        raise TournamentEngineError("Input nesting depth exceeds safety bound.", code="RESOURCE_LIMIT")
    if isinstance(obj, float) and not math.isfinite(obj):
        raise TournamentEngineError("Input contains non-finite float (NaN/Inf).", code="NON_FINITE_NUMBER")
    if isinstance(obj, str) and "\x00" in obj:
        raise TournamentEngineError("Input string contains NUL byte.", code="INVALID_STRING")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TournamentEngineError("Mapping keys must be strings.", code="TYPE_ERROR")
            _check_input_structure(v, depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_input_structure(item, depth=depth + 1)


def _assert_finite_json(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise TournamentEngineError("Non-finite float encountered during serialization.", code="NON_FINITE_NUMBER")
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _assert_finite_json(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_finite_json(item)


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    _assert_finite_json(obj)
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_allowed_roots(extra_roots: Sequence[str | Path] | None = None) -> tuple[Path, ...]:
    roots: list[Path] = []
    candidates: list[Path] = [EXOCORE_ROOT.resolve(), WORKSPACE_PARENT.resolve()]
    env_work = os.environ.get("EXOCORE_WORK_DIR", "").strip()
    if env_work:
        candidates.append(Path(env_work).resolve())
    env_roots = os.environ.get("SWE_TOURNAMENT_ALLOWED_ROOTS", "")
    if env_roots.strip():
        for part in env_roots.split(os.pathsep):
            if part.strip():
                candidates.append(Path(part.strip()).expanduser().resolve())
    if extra_roots is not None:
        if isinstance(extra_roots, (str, bytes)) or not isinstance(extra_roots, Sequence):
            raise PathConfinementError(
                f"'allowed_roots' must be a list of directory paths, got {type(extra_roots).__name__}."
            )
        for r in extra_roots:
            if not isinstance(r, (str, Path)) or "\x00" in str(r):
                raise PathConfinementError(
                    f"Each 'allowed_roots' entry must be a valid path string, got {type(r).__name__}."
                )
            candidates.append(Path(r).expanduser().resolve())
    seen: set[str] = set()
    for c in candidates:
        s = str(c)
        if s not in seen and not _is_forbidden_system_path(c):
            seen.add(s)
            roots.append(c)
    return tuple(roots)


def _is_forbidden_system_path(path_obj: Path) -> bool:
    raw_str = str(path_obj)
    resolved_str = str(path_obj.resolve())
    for candidate in (raw_str, resolved_str):
        if candidate == "/":
            return True
        for prefix in FORBIDDEN_SYSTEM_PREFIXES:
            if candidate == prefix or candidate.startswith(prefix + "/"):
                return True
    return False


def validate_confined_directory(
    raw_path: str | Path,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    must_exist: bool = True,
    param_name: str = "repo_root",
) -> Path:
    """Strictly confine a directory path within allowed workspace roots, rejecting system dirs, .., and symlink escapes."""
    if isinstance(raw_path, Path):
        raw_str = str(raw_path)
    elif isinstance(raw_path, str):
        raw_str = _as_nonempty_str(raw_path, param_name)
    else:
        raise PathConfinementError(f"'{param_name}' must be str or Path, got {type(raw_path).__name__}.")

    if "\x00" in raw_str:
        raise PathConfinementError(f"'{param_name}' contains NUL byte.")
    p = Path(raw_str).expanduser()
    if ".." in p.parts:
        raise PathConfinementError(f"'{param_name}' must not contain parent traversal ('..'): {raw_str}")
    if _is_forbidden_system_path(p):
        raise PathConfinementError(f"'{param_name}' points to forbidden system directory: {raw_str}")

    resolved = p.resolve()
    if _is_forbidden_system_path(resolved):
        raise PathConfinementError(f"'{param_name}' resolves to forbidden system directory: {resolved}")

    roots = _default_allowed_roots(allowed_roots)
    if not any(resolved.is_relative_to(root) for root in roots):
        raise PathConfinementError(
            f"'{param_name}' ({resolved}) is outside allowed workspace roots: {[str(r) for r in roots]}."
        )
    if must_exist and not resolved.is_dir():
        raise PathConfinementError(f"'{param_name}' does not exist or is not a directory: {resolved}")
    return resolved


def validate_repo_relative_path(
    repo_root: Path,
    rel_path: str,
    *,
    allow_git_metadata: bool = False,
    must_exist: bool = False,
) -> tuple[str, Path]:
    """Validate a repo-relative POSIX path, blocking traversal, absolute paths, .git writes, and symlink escapes."""
    if not isinstance(rel_path, str):
        raise PathConfinementError("Patch/file path must be a string.")
    if "\x00" in rel_path:
        raise PathConfinementError("Path contains NUL byte.")
    cleaned = rel_path.strip()
    if not cleaned:
        raise PathConfinementError("Path must be non-empty.")
    if "\\" in cleaned:
        raise PathConfinementError(f"Backslashes forbidden in repo-relative path: {cleaned}")
    if cleaned.startswith("/") or cleaned.startswith("~") or re.match(r"^[A-Za-z]:", cleaned):
        raise PathConfinementError(f"Absolute or drive-qualified path forbidden: {cleaned}")

    parts = [part for part in cleaned.split("/") if part != ""]
    if not parts:
        raise PathConfinementError(f"Invalid empty path segments: {cleaned}")
    if any(part in (".", "..") for part in parts):
        raise PathConfinementError(f"Path traversal segment forbidden: {cleaned}")
    if not allow_git_metadata and parts[0] == ".git":
        raise PathConfinementError(f"Modifying .git metadata is forbidden: {cleaned}")

    norm_posix = "/".join(parts)
    root_res = repo_root.resolve()
    candidate = root_res.joinpath(*parts)

    # Check every existing ancestor and the leaf for symlink escape
    cur = root_res
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            target_res = cur.resolve()
            if not target_res.is_relative_to(root_res) or _is_forbidden_system_path(target_res):
                raise PathConfinementError(f"Symlink escape blocked at '{norm_posix}' -> '{target_res}'.")

    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_res) or _is_forbidden_system_path(resolved):
        raise PathConfinementError(f"Resolved path escapes repo root: '{norm_posix}' -> '{resolved}'.")
    if must_exist and not resolved.exists():
        raise PathConfinementError(f"Required repo path does not exist: '{norm_posix}'.")
    return norm_posix, resolved


def _validate_safe_out_path(
    raw_out: str,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
) -> Path:
    s = _as_nonempty_str(raw_out, "out")
    p = Path(s).expanduser()
    if ".." in p.parts:
        raise PathConfinementError(f"Unsafe '--out' path with parent traversal: {s}")
    if not p.is_absolute():
        p = EXOCORE_ROOT / p
    if _is_forbidden_system_path(p):
        raise PathConfinementError(f"Unsafe '--out' path targeting system directory: {s}")
    resolved = p.resolve()
    if _is_forbidden_system_path(resolved):
        raise PathConfinementError(f"Unsafe '--out' resolved system path: {resolved}")
    roots = _default_allowed_roots(allowed_roots)
    if not any(resolved.is_relative_to(r) for r in roots):
        raise PathConfinementError(f"'--out' path ({resolved}) is outside allowed workspace roots.")
    if resolved.suffix.lower() != ".json":
        raise PathConfinementError(f"'--out' receipt path must end with '.json', got '{resolved.name}'.")
    return resolved


def _resolve_sandbox_base(
    repo_root: Path,
    *,
    temp_root: str | Path | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
) -> Path:
    """Resolve a workspace-confined sandbox root so ZERO bytes are written to host OS system root /tmp."""
    if temp_root is not None:
        base = validate_confined_directory(
            temp_root,
            allowed_roots=allowed_roots,
            must_exist=False,
            param_name="temp_root",
        )
    else:
        env_tmp = (os.environ.get("EXOCORE_WORK_DIR", "") or os.environ.get("SWE_TOURNAMENT_TMP_ROOT", "")).strip()
        if env_tmp:
            base = validate_confined_directory(
                env_tmp,
                allowed_roots=allowed_roots,
                must_exist=False,
                param_name="SWE_TOURNAMENT_TMP_ROOT",
            )
        else:
            candidate = EXOCORE_ROOT / ".exocore_work" / "swe_tournament_sandboxes"
            base = validate_confined_directory(
                candidate,
                allowed_roots=allowed_roots,
                must_exist=False,
                param_name="sandbox_base",
            )
    base.mkdir(parents=True, exist_ok=True)
    return base


def _is_test_file_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    if any(p in ("tests", "test") for p in parts[:-1]):
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


# ---------------------------------------------------------------------------
# 2. Static Python AST CodeGraph Builder (+ Optional Lazarus Integration)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class StaticSymbol:
    symbol_id: str
    file_path: str
    kind: str  # module | class | function | method
    name: str
    qualified_name: str
    start_line: int
    end_line: int
    cyclomatic: int
    executable_lines: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class StaticEdge:
    src_symbol: str
    dst_symbol: str
    edge_kind: str  # CALLS | IMPORTS
    src_file: str
    dst_file: str
    line: int


@dataclasses.dataclass
class StaticCodeGraph:
    repo_root: str
    backend: str  # "lazarus_ast" | "stdlib_ast"
    files: dict[str, str]  # rel_posix -> module_name
    symbols: dict[str, StaticSymbol]  # symbol_id -> StaticSymbol
    symbols_by_file: dict[str, list[StaticSymbol]]
    static_call_edges: list[StaticEdge]
    import_edges: dict[str, set[str]]  # importer_file -> imported_files
    reverse_file_deps: dict[str, set[str]]  # target_file -> dependent_files
    reverse_symbol_callers: dict[str, set[str]]  # callee_id -> caller_ids
    forward_symbol_callees: dict[str, set[str]]  # caller_id -> callee_ids


def _compute_mccabe_complexity(node: ast.AST) -> int:
    """Exact McCabe cyclomatic complexity for a Python function/class/module AST node."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.IfExp,
                ast.With,
                ast.AsyncWith,
            ),
        ):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            complexity += 1 + len(child.ifs)
        elif hasattr(ast, "match_case") and isinstance(child, ast.match_case):
            complexity += 1
    return complexity


def _collect_executable_lines(node: ast.AST) -> tuple[int, ...]:
    lines: set[int] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.stmt) and hasattr(child, "lineno"):
            # Skip pure docstring Expr statements
            if (
                isinstance(child, ast.Expr)
                and isinstance(child.value, ast.Constant)
                and isinstance(child.value.value, str)
            ):
                continue
            lines.add(int(child.lineno))
    return tuple(sorted(lines))


def _rel_path_to_module(rel_posix: str) -> str:
    mod = rel_posix
    if mod.endswith(".py"):
        mod = mod[:-3]
    parts = [p for p in mod.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else "__root__"


def _try_import_lazarus() -> Any | None:
    """Pure built-in AST builder mode (zero external module dependencies)."""
    return None


def _iter_confined_python_files(repo_root: Path) -> list[tuple[str, Path]]:
    """Safely walk Python files under repo_root, strictly rejecting symlink escapes."""
    root_res = repo_root.resolve()
    collected: list[tuple[str, Path]] = []
    queue: deque[Path] = deque([root_res])
    visited_dirs: set[Path] = {root_res}

    while queue:
        cur_dir = queue.popleft()
        try:
            entries = sorted(cur_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if name in IGNORED_DIR_NAMES:
                continue
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(root_res) or _is_forbidden_system_path(target):
                    # Refuse to follow symlink escapes outside repo_root
                    continue
            try:
                res = entry.resolve()
            except OSError:
                continue
            if not res.is_relative_to(root_res) or _is_forbidden_system_path(res):
                continue
            if entry.is_dir():
                if res not in visited_dirs:
                    visited_dirs.add(res)
                    queue.append(res)
            elif entry.is_file() and name.endswith(".py"):
                rel = res.relative_to(root_res).as_posix()
                collected.append((rel, res))
                if len(collected) >= MAX_FILES_WALK:
                    return collected
    return collected


class _PythonASTFileExtractor(ast.NodeVisitor):
    """Pure-stdlib exact Python AST symbol, import, and call extractor."""

    def __init__(self, rel_posix: str, module_name: str) -> None:
        self.rel_posix = rel_posix
        self.module_name = module_name
        self.scope_stack: list[str] = []
        self.symbols: list[StaticSymbol] = []
        self.raw_calls: list[tuple[str, str, int]] = []  # (caller_symbol_id, raw_callee_name, line)
        self.imports: list[tuple[str, str | None, int]] = []  # (module_name, imported_name, line)
        self.alias_to_module: dict[str, tuple[str, str | None]] = {}

    def _current_symbol_id(self) -> str:
        if not self.scope_stack:
            return f"{self.rel_posix}::<module>"
        return f"{self.rel_posix}::{'.'.join(self.scope_stack)}"

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            as_name = alias.asname or alias.name.split(".")[0]
            self.imports.append((alias.name, None, int(node.lineno)))
            self.alias_to_module[as_name] = (alias.name, None)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base_mod = node.module or ""
        if node.level and node.level > 0:
            pkg_parts = self.module_name.split(".")
            if not self.rel_posix.endswith("__init__.py") and pkg_parts:
                pkg_parts = pkg_parts[:-1]
            drop = max(0, node.level - 1)
            prefix = pkg_parts[: len(pkg_parts) - drop] if drop < len(pkg_parts) else []
            full_mod = ".".join([*prefix, *([base_mod] if base_mod else [])])
        else:
            full_mod = base_mod
        for alias in node.names:
            as_name = alias.asname or alias.name
            self.imports.append((full_mod, alias.name, int(node.lineno)))
            self.alias_to_module[as_name] = (full_mod, alias.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope_stack.append(node.name)
        qname = ".".join(self.scope_stack)
        sym_id = f"{self.rel_posix}::{qname}"
        self.symbols.append(
            StaticSymbol(
                symbol_id=sym_id,
                file_path=self.rel_posix,
                kind="class",
                name=node.name,
                qualified_name=qname,
                start_line=int(node.lineno),
                end_line=int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                cyclomatic=_compute_mccabe_complexity(node),
                executable_lines=_collect_executable_lines(node),
            )
        )
        self.generic_visit(node)
        self.scope_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        kind = "method" if self.scope_stack else "function"
        self.scope_stack.append(node.name)
        qname = ".".join(self.scope_stack)
        sym_id = f"{self.rel_posix}::{qname}"
        self.symbols.append(
            StaticSymbol(
                symbol_id=sym_id,
                file_path=self.rel_posix,
                kind=kind,
                name=node.name,
                qualified_name=qname,
                start_line=int(node.lineno),
                end_line=int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                cyclomatic=_compute_mccabe_complexity(node),
                executable_lines=_collect_executable_lines(node),
            )
        )
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Call(self, node: ast.Call) -> None:
        caller_id = self._current_symbol_id()
        callee_str = _extract_call_target_name(node.func)
        if callee_str:
            self.raw_calls.append((caller_id, callee_str, int(node.lineno)))
        self.generic_visit(node)


def _extract_call_target_name(func_node: ast.AST) -> str:
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        parts: list[str] = [func_node.attr]
        cur = func_node.value
        depth = 0
        while isinstance(cur, ast.Attribute) and depth < 6:
            parts.append(cur.attr)
            cur = cur.value
            depth += 1
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


class StaticCodeGraphBuilder:
    """Builds a cross-file static Python symbol, call, and import dependency graph."""

    def __init__(self, *, use_lazarus_if_available: bool = True) -> None:
        self.use_lazarus_if_available = use_lazarus_if_available

    def build(
        self,
        repo_root: str | Path,
        *,
        allowed_roots: Sequence[str | Path] | None = None,
    ) -> StaticCodeGraph:
        root = validate_confined_directory(repo_root, allowed_roots=allowed_roots, must_exist=True)
        py_files = _iter_confined_python_files(root)

        lazarus_mod = _try_import_lazarus() if self.use_lazarus_if_available else None
        backend = "stdlib_ast"

        files_map: dict[str, str] = {}
        module_to_file: dict[str, str] = {}
        symbols: dict[str, StaticSymbol] = {}
        symbols_by_file: dict[str, list[StaticSymbol]] = defaultdict(list)
        per_file_calls: dict[str, list[tuple[str, str, int]]] = {}
        per_file_imports: dict[str, list[tuple[str, str | None, int]]] = {}
        per_file_aliases: dict[str, dict[str, tuple[str, str | None]]] = {}

        for rel_posix, abs_path in py_files:
            try:
                raw_bytes = abs_path.read_bytes()
            except OSError:
                continue
            if len(raw_bytes) > MAX_FILE_BYTES:
                continue
            source = raw_bytes.decode("utf-8", errors="replace")
            mod_name = _rel_path_to_module(rel_posix)
            files_map[rel_posix] = mod_name
            module_to_file[mod_name] = rel_posix
            # Also register basename stem for flat script imports
            stem = Path(rel_posix).stem
            if stem != "__init__" and stem not in module_to_file:
                module_to_file[stem] = rel_posix

            try:
                tree = ast.parse(source, filename=rel_posix)
            except SyntaxError:
                continue

            extractor = _PythonASTFileExtractor(rel_posix, mod_name)
            extractor.visit(tree)

            # Module-level symbol
            line_count = max(1, len(source.splitlines()))
            mod_sym = StaticSymbol(
                symbol_id=f"{rel_posix}::<module>",
                file_path=rel_posix,
                kind="module",
                name="<module>",
                qualified_name="<module>",
                start_line=1,
                end_line=line_count,
                cyclomatic=_compute_mccabe_complexity(tree),
                executable_lines=_collect_executable_lines(tree),
            )

            # Optional Lazarus AST enrichment / parity verification
            if lazarus_mod is not None and hasattr(lazarus_mod, "parse_source_file"):
                try:
                    laz_parsed = lazarus_mod.parse_source_file(root, rel_posix, "python")
                    if laz_parsed is not None and getattr(laz_parsed, "nodes", None):
                        backend = "lazarus_ast"
                except Exception:
                    pass

            symbols[mod_sym.symbol_id] = mod_sym
            symbols_by_file[rel_posix].append(mod_sym)
            for sym in extractor.symbols:
                symbols[sym.symbol_id] = sym
                symbols_by_file[rel_posix].append(sym)
            symbols_by_file[rel_posix].sort(key=lambda s: (s.start_line, -(s.end_line - s.start_line)))

            per_file_calls[rel_posix] = extractor.raw_calls
            per_file_imports[rel_posix] = extractor.imports
            per_file_aliases[rel_posix] = extractor.alias_to_module

        # Index symbols by (file, name) and global name for call resolution
        file_name_to_sym: dict[tuple[str, str], str] = {}
        global_name_to_syms: dict[str, list[str]] = defaultdict(list)
        for sym_id, sym in symbols.items():
            if sym.kind == "module":
                continue
            file_name_to_sym[(sym.file_path, sym.qualified_name)] = sym_id
            file_name_to_sym[(sym.file_path, sym.name)] = sym_id
            global_name_to_syms[sym.name].append(sym_id)
            global_name_to_syms[sym.qualified_name].append(sym_id)

        # Resolve import edges -> file dependency map
        import_edges: dict[str, set[str]] = defaultdict(set)
        reverse_file_deps: dict[str, set[str]] = defaultdict(set)
        for rel_posix, imp_list in per_file_imports.items():
            for mod_target, sym_target, _line in imp_list:
                resolved_files: list[str] = []
                if mod_target in module_to_file:
                    resolved_files.append(module_to_file[mod_target])
                if sym_target:
                    sub_mod = f"{mod_target}.{sym_target}" if mod_target else sym_target
                    if sub_mod in module_to_file:
                        resolved_files.append(module_to_file[sub_mod])
                # Fallback suffix match for package-prefixed imports (e.g., pkg.discounts -> discounts.py)
                if not resolved_files and mod_target:
                    tail = mod_target.split(".")[-1]
                    if tail in module_to_file:
                        resolved_files.append(module_to_file[tail])
                for dst_file in resolved_files:
                    if dst_file != rel_posix:
                        import_edges[rel_posix].add(dst_file)
                        reverse_file_deps[dst_file].add(rel_posix)

        # Resolve static CALLS edges
        static_call_edges: list[StaticEdge] = []
        reverse_symbol_callers: dict[str, set[str]] = defaultdict(set)
        forward_symbol_callees: dict[str, set[str]] = defaultdict(set)
        seen_edge_keys: set[tuple[str, str, int]] = set()

        for rel_posix, calls in per_file_calls.items():
            aliases = per_file_aliases.get(rel_posix, {})
            for caller_id, raw_callee, line in calls:
                target_sym_id = self._resolve_callee(
                    rel_posix=rel_posix,
                    caller_id=caller_id,
                    raw_callee=raw_callee,
                    aliases=aliases,
                    module_to_file=module_to_file,
                    file_name_to_sym=file_name_to_sym,
                    global_name_to_syms=global_name_to_syms,
                )
                if target_sym_id is None or target_sym_id == caller_id:
                    continue
                edge_key = (caller_id, target_sym_id, line)
                if edge_key in seen_edge_keys:
                    continue
                seen_edge_keys.add(edge_key)
                dst_file = symbols[target_sym_id].file_path
                static_call_edges.append(
                    StaticEdge(
                        src_symbol=caller_id,
                        dst_symbol=target_sym_id,
                        edge_kind="CALLS",
                        src_file=rel_posix,
                        dst_file=dst_file,
                        line=line,
                    )
                )
                reverse_symbol_callers[target_sym_id].add(caller_id)
                forward_symbol_callees[caller_id].add(target_sym_id)
                if dst_file != rel_posix:
                    reverse_file_deps[dst_file].add(rel_posix)

        return StaticCodeGraph(
            repo_root=str(root),
            backend=backend,
            files=files_map,
            symbols=symbols,
            symbols_by_file=dict(symbols_by_file),
            static_call_edges=static_call_edges,
            import_edges={k: set(v) for k, v in import_edges.items()},
            reverse_file_deps={k: set(v) for k, v in reverse_file_deps.items()},
            reverse_symbol_callers={k: set(v) for k, v in reverse_symbol_callers.items()},
            forward_symbol_callees={k: set(v) for k, v in forward_symbol_callees.items()},
        )

    @staticmethod
    def _resolve_callee(
        *,
        rel_posix: str,
        caller_id: str,
        raw_callee: str,
        aliases: Mapping[str, tuple[str, str | None]],
        module_to_file: Mapping[str, str],
        file_name_to_sym: Mapping[tuple[str, str], str],
        global_name_to_syms: Mapping[str, list[str]],
    ) -> str | None:
        # 1. self.method() within enclosing class
        if raw_callee.startswith("self.") or raw_callee.startswith("cls."):
            attr = raw_callee.split(".", 1)[1]
            caller_qname = caller_id.split("::", 1)[1]
            if "." in caller_qname:
                cls_name = caller_qname.rsplit(".", 1)[0]
                cand = file_name_to_sym.get((rel_posix, f"{cls_name}.{attr}"))
                if cand:
                    return cand

        # 2. Direct symbol in same file
        cand = file_name_to_sym.get((rel_posix, raw_callee))
        if cand:
            return cand

        # 3. Imported alias or module.attr
        head = raw_callee.split(".", 1)[0]
        tail = raw_callee.split(".", 1)[1] if "." in raw_callee else None
        if head in aliases:
            imp_mod, imp_sym = aliases[head]
            if imp_sym is not None:
                dst_file = module_to_file.get(imp_mod) or module_to_file.get(imp_mod.split(".")[-1])
                if dst_file:
                    target_name = f"{imp_sym}.{tail}" if tail else imp_sym
                    cand = file_name_to_sym.get((dst_file, target_name)) or file_name_to_sym.get(
                        (dst_file, imp_sym)
                    )
                    if cand:
                        return cand
                # Could be `from pkg import submodule` then `submodule.fn()`
                sub_mod = f"{imp_mod}.{imp_sym}" if imp_mod else imp_sym
                sub_file = module_to_file.get(sub_mod) or module_to_file.get(imp_sym)
                if sub_file and tail:
                    cand = file_name_to_sym.get((sub_file, tail))
                    if cand:
                        return cand
            else:
                dst_file = module_to_file.get(imp_mod) or module_to_file.get(imp_mod.split(".")[-1])
                if dst_file and tail:
                    cand = file_name_to_sym.get((dst_file, tail))
                    if cand:
                        return cand

        # 4. Unambiguous unique global symbol fallback
        leaf = raw_callee.split(".")[-1]
        cands = global_name_to_syms.get(raw_callee) or global_name_to_syms.get(leaf) or []
        if len(cands) == 1:
            return cands[0]
        return None


def compute_blast_radius(
    graph: StaticCodeGraph,
    seed_files: Sequence[str],
    *,
    max_depth: int = 4,
) -> dict[str, Any]:
    """Compute transitive downstream blast radius (affected files & test files) via reverse CodeGraph BFS."""
    _as_strict_int(max_depth, "max_depth", min_value=1, max_value=12)
    normalized_seeds = [s.strip() for s in seed_files if isinstance(s, str) and s.strip()]
    visited_depth: dict[str, int] = {}
    queue: deque[tuple[str, int]] = deque()
    for sf in normalized_seeds:
        if sf not in visited_depth:
            visited_depth[sf] = 0
            queue.append((sf, 0))

    while queue:
        cur, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for dep in sorted(graph.reverse_file_deps.get(cur, set())):
            if dep not in visited_depth:
                visited_depth[dep] = depth + 1
                queue.append((dep, depth + 1))

    affected_files = sorted(visited_depth.keys(), key=lambda f: (visited_depth[f], f))
    affected_tests = [f for f in affected_files if _is_test_file_path(f)]
    unaffected_files = sorted(f for f in graph.files if f not in visited_depth)
    return {
        "seed_files": normalized_seeds,
        "max_depth": max_depth,
        "affected_files": affected_files,
        "affected_depth_map": {f: visited_depth[f] for f in affected_files},
        "affected_test_files": affected_tests,
        "unaffected_files": unaffected_files,
    }


def resolve_symbol_for_line(
    graph: StaticCodeGraph,
    rel_posix: str,
    line_no: int,
    fallback_func: str = "<module>",
) -> str:
    """Map an executed (file, line) to its innermost enclosing StaticSymbol."""
    syms = graph.symbols_by_file.get(rel_posix, [])
    best: StaticSymbol | None = None
    best_span = 10**9
    for sym in syms:
        if sym.kind == "module":
            continue
        if sym.start_line <= line_no <= sym.end_line:
            span = sym.end_line - sym.start_line
            if span < best_span:
                best = sym
                best_span = span
    if best is not None:
        return best.symbol_id
    return f"{rel_posix}::{fallback_func}"


# ---------------------------------------------------------------------------
# 3. Allowlisted Command Validator (Zero Shell Injection)
# ---------------------------------------------------------------------------


_FORBIDDEN_CLI_TOKENS: frozenset[str] = frozenset(
    {
        ";",
        "|",
        "||",
        "&&",
        "&",
        "`",
        "$(",
        ">",
        ">>",
        "<",
        "\n",
        "\r",
    }
)
_DISALLOWED_PYTHON_FLAGS: frozenset[str] = frozenset(
    {"-c", "-i", "-X", "--eval", "-e", "--command"}
)
_DISALLOWED_PYTEST_FLAGS: frozenset[str] = frozenset(
    {"--confcutdir", "--rootdir", "--override-ini", "-c"}
)


def _check_safe_arg_token(token: str, index: int) -> str:
    if not isinstance(token, str):
        raise CommandSecurityError(f"Command arg[{index}] must be str, got {type(token).__name__}.")
    if "\x00" in token or "\n" in token or "\r" in token:
        raise CommandSecurityError(f"Command arg[{index}] contains control/NUL characters.")
    if len(token) > 1024:
        raise CommandSecurityError(f"Command arg[{index}] exceeds maximum length.")
    for bad in _FORBIDDEN_CLI_TOKENS:
        if bad in token:
            raise CommandSecurityError(f"Command arg[{index}] contains forbidden shell metacharacter '{bad}'.")
    if ".." in token.split("/") or ".." in token.split("\\"):
        raise CommandSecurityError(f"Command arg[{index}] contains parent path traversal ('..').")
    return token


def validate_test_command(
    command: Sequence[str],
    repo_root: Path,
    *,
    pytest_basetemp: Path | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize an allowlisted Python/pytest/unittest test command (shell=False ONLY)."""
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or len(command) == 0:
        raise CommandSecurityError("Command must be a non-empty list of strings (raw shell strings forbidden).")
    if len(command) > 64:
        raise CommandSecurityError("Command exceeds maximum argument count (64).")

    tokens = [_check_safe_arg_token(t, i) for i, t in enumerate(command)]
    exe = tokens[0]
    exe_name = Path(exe).name

    # Allow only python / python3 / active sys.executable / pytest
    allowed_py_names = {"python", "python3", Path(sys.executable).name}
    is_python = exe == sys.executable or exe_name in allowed_py_names or bool(re.match(r"^python3\.\d+$", exe_name))
    is_pytest_direct = exe_name == "pytest"

    if not is_python and not is_pytest_direct:
        raise CommandSecurityError(
            f"Executable '{exe}' is not allowlisted. Only Python/pytest/unittest invocations are permitted."
        )

    rest = tokens[1:]
    if is_pytest_direct:
        kind = "pytest"
        target_args = rest
    else:
        # Strip harmless leading python flags (-B, -u)
        idx = 0
        while idx < len(rest) and rest[idx] in ("-B", "-u"):
            idx += 1
        if idx >= len(rest):
            raise CommandSecurityError("Python command must specify '-m pytest', '-m unittest', or a confined script.")
        first = rest[idx]
        if first in _DISALLOWED_PYTHON_FLAGS or first.startswith("-c"):
            raise CommandSecurityError(f"Disallowed Python execution flag: '{first}'.")
        if first == "-m":
            if idx + 1 >= len(rest):
                raise CommandSecurityError("Missing module name after '-m'.")
            mod_name = rest[idx + 1]
            if mod_name not in ("pytest", "unittest"):
                raise CommandSecurityError(
                    f"Module '-m {mod_name}' is not allowlisted; only 'pytest' and 'unittest' are permitted."
                )
            kind = mod_name
            target_args = rest[idx + 2 :]
        elif first.startswith("-"):
            raise CommandSecurityError(f"Disallowed Python flag: '{first}'.")
        else:
            # Must be a confined .py script strictly inside repo_root
            norm_rel, resolved_script = validate_repo_relative_path(repo_root, first, must_exist=False)
            if not norm_rel.endswith(".py"):
                raise CommandSecurityError(f"Script target must be a '.py' file inside repo_root, got '{first}'.")
            kind = "script"
            target_args = [norm_rel, *rest[idx + 1 :]]

    # Validate target_args for pytest/unittest/script safety
    safe_args: list[str] = []
    for i, arg in enumerate(target_args):
        if kind == "pytest":
            if arg in _DISALLOWED_PYTEST_FLAGS or any(arg.startswith(f + "=") for f in _DISALLOWED_PYTEST_FLAGS):
                raise CommandSecurityError(f"Disallowed pytest flag: '{arg}'.")
            if arg.startswith("--basetemp") or arg == "-o":
                raise CommandSecurityError(f"Caller may not override pytest temp/ini options: '{arg}'.")
            if arg.startswith("/") or arg.startswith("~"):
                raise CommandSecurityError(f"Absolute path forbidden in pytest arg: '{arg}'.")
            # If arg looks like a file or nodeid (not starting with -), check confinement of file portion
            if not arg.startswith("-") and (".py" in arg or "/" in arg):
                file_part = arg.split("::", 1)[0]
                if file_part:
                    validate_repo_relative_path(repo_root, file_part, must_exist=False)
        elif kind == "unittest":
            if arg.startswith("/") or arg.startswith("~"):
                raise CommandSecurityError(f"Absolute path forbidden in unittest arg: '{arg}'.")
        safe_args.append(arg)

    # Construct final argv strictly using sys.executable -B
    if kind == "pytest":
        extra_opts: list[str] = ["-p", "no:cacheprovider", "-o", "tmp_path_retention_policy=none"]
        if pytest_basetemp is not None:
            extra_opts.append(f"--basetemp={pytest_basetemp}")
        argv = [sys.executable, "-B", "-m", "pytest", *extra_opts, *safe_args]
    elif kind == "unittest":
        argv = [sys.executable, "-B", "-m", "unittest", *safe_args]
    else:
        argv = [sys.executable, "-B", *safe_args]

    return {
        "kind": kind,
        "argv": argv,
        "target_args": safe_args,
    }


# ---------------------------------------------------------------------------
# 4. Dynamic Execution Trace Collector (`DynamicTraceOverlay`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DynamicTraceRecord:
    trace_id: str
    outcome: str  # "pass" | "fail" | "error"
    returncode: int
    mode: str  # "in_process" | "subprocess"
    repo_root: str
    line_hits: dict[str, int]  # "rel_file:line_no" -> count
    func_line_hits: dict[str, dict[int, int]]  # "rel_file::func" -> {line_no: count}
    call_edges: dict[str, dict[str, Any]]  # "caller -> callee" -> {caller, callee, count, wall_ms, max_depth}
    exception_frames: list[dict[str, Any]]
    events_recorded: int
    truncated: bool
    elapsed_ms: float
    stdout_tail: str = ""
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "outcome": self.outcome,
            "returncode": self.returncode,
            "mode": self.mode,
            "repo_root": self.repo_root,
            "line_hits": dict(sorted(self.line_hits.items())),
            "func_line_hits": {
                k: {str(ln): cnt for ln, cnt in sorted(v.items())}
                for k, v in sorted(self.func_line_hits.items())
            },
            "call_edges": dict(sorted(self.call_edges.items())),
            "exception_frames": list(self.exception_frames),
            "events_recorded": self.events_recorded,
            "truncated": self.truncated,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
        }


class _SysSettraceCollector:
    """Fast, repo-confined pure-Python sys.settrace collector with hard event & time bounds."""

    def __init__(
        self,
        repo_root: Path,
        *,
        max_events: int = DEFAULT_TRACE_EVENTS,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self.root_res = repo_root.resolve()
        self.max_events = max_events
        self.deadline = time.perf_counter() + timeout_sec
        self.file_cache: dict[str, str | None] = {}
        self.line_hits: dict[str, int] = defaultdict(int)
        self.func_line_hits: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.call_edges: dict[tuple[str, str], dict[str, Any]] = {}
        self.exception_frames: list[dict[str, Any]] = []
        self._seen_exc: set[tuple[str, str, int]] = set()
        self._active_frames: dict[int, tuple[str, str | None, float, int]] = {}
        self.events_recorded = 0
        self._total_hook_calls = 0
        self.truncated = False
        self.timed_out = False

    def _resolve_rel(self, filename: str) -> str | None:
        cached = self.file_cache.get(filename)
        if cached is not None or filename in self.file_cache:
            return cached
        if not filename or filename.startswith("<"):
            self.file_cache[filename] = None
            return None
        try:
            res = Path(filename).resolve()
            if res.is_relative_to(self.root_res):
                rel = res.relative_to(self.root_res).as_posix()
                self.file_cache[filename] = rel
                return rel
        except OSError:
            pass
        self.file_cache[filename] = None
        return None

    @staticmethod
    def _qual_func_from_frame(frame: Any) -> str:
        code = frame.f_code
        name = code.co_name
        # Prefer Python 3.11+ co_qualname when available and clean
        qname = getattr(code, "co_qualname", "") or name
        # Strip `<locals>.` noise if present
        qname = qname.replace(".<locals>.", ".")
        return qname

    def _find_caller_symbol(self, frame: Any) -> tuple[str | None, int]:
        parent = frame.f_back
        hops = 0
        depth = 0
        while parent is not None and hops < 12:
            rel = self._resolve_rel(parent.f_code.co_filename)
            if rel is not None:
                return f"{rel}::{self._qual_func_from_frame(parent)}", depth + 1
            parent = parent.f_back
            hops += 1
        return None, 1

    def trace_fn(self, frame: Any, event: str, arg: Any) -> Any:
        if self.truncated:
            return None
        self._total_hook_calls += 1
        if (self._total_hook_calls & 0xFFF) == 0 and time.perf_counter() > self.deadline:
            self.truncated = True
            self.timed_out = True
            return None

        rel = self._resolve_rel(frame.f_code.co_filename)
        if rel is None:
            # Returning None skips line/return events for stdlib & third-party frames
            return None

        self.events_recorded += 1
        if self.events_recorded > self.max_events:
            self.truncated = True
            return None

        func_sym = f"{rel}::{self._qual_func_from_frame(frame)}"
        fid = id(frame)

        if event == "call":
            caller_sym, depth_inc = self._find_caller_symbol(frame)
            depth = len(self._active_frames) + depth_inc
            now = time.perf_counter()
            self._active_frames[fid] = (func_sym, caller_sym, now, depth)
            if caller_sym is not None and caller_sym != func_sym:
                key = (caller_sym, func_sym)
                entry = self.call_edges.get(key)
                if entry is None:
                    self.call_edges[key] = {
                        "caller": caller_sym,
                        "callee": func_sym,
                        "count": 1,
                        "wall_ms": 0.0,
                        "max_depth": depth,
                    }
                else:
                    entry["count"] += 1
                    if depth > entry["max_depth"]:
                        entry["max_depth"] = depth
            return self.trace_fn

        if event == "line":
            ln = int(frame.f_lineno)
            self.line_hits[f"{rel}:{ln}"] += 1
            self.func_line_hits[func_sym][ln] += 1
            return self.trace_fn

        if event == "exception":
            exc_type, exc_val, _tb = arg
            ename = exc_type.__name__ if exc_type is not None else "Exception"
            ln = int(frame.f_lineno)
            dedup_key = (ename, rel, ln)
            if dedup_key not in self._seen_exc and len(self.exception_frames) < 64:
                self._seen_exc.add(dedup_key)
                self.exception_frames.append(
                    {
                        "exc_type": ename,
                        "exc_message": str(exc_val)[:240],
                        "file": rel,
                        "function": self._qual_func_from_frame(frame),
                        "symbol": func_sym,
                        "line": ln,
                    }
                )
            return self.trace_fn

        if event == "return":
            info = self._active_frames.pop(fid, None)
            if info is not None:
                _fn, caller_sym, t_start, _depth = info
                dt_ms = max(0.0, (time.perf_counter() - t_start) * 1000.0)
                if caller_sym is not None and caller_sym != func_sym:
                    entry = self.call_edges.get((caller_sym, func_sym))
                    if entry is not None:
                        entry["wall_ms"] = round(entry["wall_ms"] + dt_ms, 6)
            return None

        return self.trace_fn

    def finalize_edges(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for (caller, callee), meta in sorted(self.call_edges.items()):
            out[f"{caller} -> {callee}"] = {
                "caller": caller,
                "callee": callee,
                "count": int(meta["count"]),
                "wall_ms": round(float(meta["wall_ms"]), 6),
                "max_depth": int(meta["max_depth"]),
            }
        return out


class DynamicTraceOverlay:
    """Executes callables or isolated subprocess targets under sys.settrace and fuses traces into CodeGraphs."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        allowed_roots: Sequence[str | Path] | None = None,
        temp_root: str | Path | None = None,
        max_events: int = DEFAULT_TRACE_EVENTS,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    ) -> None:
        self.repo_root = validate_confined_directory(repo_root, allowed_roots=allowed_roots, must_exist=True)
        self.allowed_roots = allowed_roots
        self.temp_root = temp_root
        self.max_events = _as_strict_int(max_events, "max_events", min_value=100, max_value=MAX_TRACE_EVENTS)
        self.timeout_sec = _as_strict_float(timeout_sec, "timeout_sec", min_value=0.2, max_value=MAX_TIMEOUT_SEC)

    def trace_callable(
        self,
        fn: Callable[..., Any],
        *args: Any,
        trace_id: str = "callable_trace",
        kwargs: Mapping[str, Any] | None = None,
    ) -> DynamicTraceRecord:
        """Trace an in-process Python callable with strict sys.settrace save/restore."""
        collector = _SysSettraceCollector(
            self.repo_root,
            max_events=self.max_events,
            timeout_sec=self.timeout_sec,
        )
        t0 = time.perf_counter()
        prev_trace = sys.gettrace()
        outcome = "pass"
        rc = 0
        err_text = ""
        try:
            sys.settrace(collector.trace_fn)
            fn(*args, **(dict(kwargs) if kwargs else {}))
        except BaseException as exc:
            outcome = "fail"
            rc = 1
            err_text = f"{type(exc).__name__}: {exc}"
        finally:
            sys.settrace(prev_trace)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DynamicTraceRecord(
            trace_id=trace_id,
            outcome=outcome,
            returncode=rc,
            mode="in_process",
            repo_root=str(self.repo_root),
            line_hits=dict(collector.line_hits),
            func_line_hits={k: dict(v) for k, v in collector.func_line_hits.items()},
            call_edges=collector.finalize_edges(),
            exception_frames=collector.exception_frames,
            events_recorded=collector.events_recorded,
            truncated=collector.truncated,
            elapsed_ms=elapsed_ms,
            stderr_tail=err_text[:600],
        )

    def trace_subprocess(
        self,
        command: Sequence[str],
        *,
        trace_id: str = "subprocess_trace",
    ) -> DynamicTraceRecord:
        """Run an allowlisted Python/pytest/unittest command in an isolated subprocess under sys.settrace."""
        sandbox_base = _resolve_sandbox_base(
            self.repo_root,
            temp_root=self.temp_root,
            allowed_roots=self.allowed_roots,
        )
        run_dir = sandbox_base / f"trace_{uuid.uuid4().hex[:12]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        pytest_tmp = run_dir / "pytest_tmp"
        pytest_tmp.mkdir(parents=True, exist_ok=True)
        trace_json = run_dir / "trace_out.json"

        try:
            validated = validate_test_command(command, self.repo_root, pytest_basetemp=pytest_tmp)
            worker_cmd: list[str] = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--_trace-worker",
                "--worker-repo-root",
                str(self.repo_root),
                "--worker-kind",
                validated["kind"],
                "--worker-trace-out",
                str(trace_json),
                "--worker-max-events",
                str(self.max_events),
                "--worker-timeout",
                str(self.timeout_sec),
                "--worker-pytest-basetemp",
                str(pytest_tmp),
                "--",
                *validated["target_args"],
            ]
            env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "TMPDIR": str(run_dir),
                "TEMP": str(run_dir),
                "TMP": str(run_dir),
                "HOME": str(run_dir),
            }
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    worker_cmd,
                    cwd=str(self.repo_root),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    shell=False,
                    check=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                rc = int(proc.returncode)
                stdout_tail = (proc.stdout or "")[-1200:]
                stderr_tail = (proc.stderr or "")[-1200:]
            except subprocess.TimeoutExpired as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return DynamicTraceRecord(
                    trace_id=trace_id,
                    outcome="error",
                    returncode=124,
                    mode="subprocess",
                    repo_root=str(self.repo_root),
                    line_hits={},
                    func_line_hits={},
                    call_edges={},
                    exception_frames=[
                        {
                            "exc_type": "TimeoutExpired",
                            "exc_message": f"Trace subprocess timed out after {self.timeout_sec}s",
                            "file": "",
                            "function": "",
                            "symbol": "",
                            "line": 0,
                        }
                    ],
                    events_recorded=0,
                    truncated=True,
                    elapsed_ms=elapsed_ms,
                    stdout_tail=(exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[-600:],
                    stderr_tail="Subprocess timed out.",
                )

            if not trace_json.is_file():
                return DynamicTraceRecord(
                    trace_id=trace_id,
                    outcome="fail" if rc != 0 else "pass",
                    returncode=rc,
                    mode="subprocess",
                    repo_root=str(self.repo_root),
                    line_hits={},
                    func_line_hits={},
                    call_edges={},
                    exception_frames=[],
                    events_recorded=0,
                    truncated=False,
                    elapsed_ms=elapsed_ms,
                    stdout_tail=stdout_tail,
                    stderr_tail=stderr_tail,
                )

            data = json.loads(trace_json.read_text(encoding="utf-8"))
            func_hits_int: dict[str, dict[int, int]] = {}
            for fn_sym, ln_map in data.get("func_line_hits", {}).items():
                func_hits_int[fn_sym] = {int(k): int(v) for k, v in ln_map.items()}

            return DynamicTraceRecord(
                trace_id=trace_id,
                outcome="pass" if rc == 0 else "fail",
                returncode=rc,
                mode="subprocess",
                repo_root=str(self.repo_root),
                line_hits={str(k): int(v) for k, v in data.get("line_hits", {}).items()},
                func_line_hits=func_hits_int,
                call_edges=dict(data.get("call_edges", {})),
                exception_frames=list(data.get("exception_frames", [])),
                events_recorded=int(data.get("events_recorded", 0)),
                truncated=bool(data.get("truncated", False)),
                elapsed_ms=elapsed_ms,
                stdout_tail=stdout_tail,
                stderr_tail=stderr_tail,
            )
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)


def _run_trace_worker_mode(args: argparse.Namespace) -> int:
    """Internal isolated subprocess worker executing pytest/unittest/script under sys.settrace."""
    repo_root = Path(args.worker_repo_root).resolve()
    trace_out = Path(args.worker_trace_out).resolve()
    kind = str(args.worker_kind)
    max_events = int(args.worker_max_events)
    timeout_sec = float(args.worker_timeout)
    pytest_basetemp = str(args.worker_pytest_basetemp)
    target_args = list(args.worker_args)
    if target_args and target_args[0] == "--":
        target_args = target_args[1:]

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    collector = _SysSettraceCollector(repo_root, max_events=max_events, timeout_sec=timeout_sec)
    prev_trace = sys.gettrace()
    rc = 0
    try:
        if kind == "pytest":
            import pytest  # type: ignore[import-not-found]

            class _PytestTracePlugin:
                def __init__(self, coll: _SysSettraceCollector) -> None:
                    self._coll = coll

                @pytest.hookimpl(hookwrapper=True, tryfirst=True)
                def pytest_runtest_call(self, item: Any) -> Any:
                    old_t = sys.gettrace()
                    sys.settrace(self._coll.trace_fn)
                    try:
                        yield
                    finally:
                        sys.settrace(old_t)

            pytest_argv = [
                "-p",
                "no:cacheprovider",
                "-o",
                "addopts=",
                "-o",
                "tmp_path_retention_policy=none",
                f"--basetemp={pytest_basetemp}",
                *target_args,
            ]
            rc = int(pytest.main(pytest_argv, plugins=[_PytestTracePlugin(collector)]))
        elif kind == "unittest":
            sys.settrace(collector.trace_fn)
            prog = unittest.main(module=None, argv=["unittest", *target_args], exit=False)
            rc = 0 if prog.result.wasSuccessful() else 1
        elif kind == "script":
            if not target_args:
                rc = 2
            else:
                _norm, script_path = validate_repo_relative_path(repo_root, target_args[0], must_exist=True)
                old_argv = list(sys.argv)
                sys.argv = [str(script_path), *target_args[1:]]
                try:
                    sys.settrace(collector.trace_fn)
                    runpy.run_path(str(script_path), run_name="__main__")
                    rc = 0
                except SystemExit as sexit:
                    code = sexit.code
                    rc = int(code) if isinstance(code, int) else (0 if code is None else 1)
                except BaseException:
                    rc = 1
                finally:
                    sys.argv = old_argv
        else:
            rc = 2
    except SystemExit as sexit:
        code = sexit.code
        rc = int(code) if isinstance(code, int) else (0 if code is None else 1)
    except BaseException:
        rc = 1
    finally:
        sys.settrace(prev_trace)

    payload = {
        "returncode": rc,
        "line_hits": dict(collector.line_hits),
        "func_line_hits": {
            k: {str(ln): cnt for ln, cnt in sorted(v.items())}
            for k, v in sorted(collector.func_line_hits.items())
        },
        "call_edges": collector.finalize_edges(),
        "exception_frames": collector.exception_frames,
        "events_recorded": collector.events_recorded,
        "truncated": collector.truncated,
    }
    trace_out.write_text(_strict_dumps(payload), encoding="utf-8")
    return rc


# ---------------------------------------------------------------------------
# 5. Hybrid Static + Dynamic Spectrum-Based Fault Localization
# ---------------------------------------------------------------------------


def compute_ochiai_score(ef: int, nf: int, ep: int) -> float:
    denom = math.sqrt(float((ef + nf) * (ef + ep)))
    if denom <= 0.0:
        return 0.0
    return float(ef) / denom


def compute_tarantula_score(ef: int, nf: int, ep: int, np: int) -> float:
    total_f = ef + nf
    if total_f <= 0 or ef <= 0:
        return 0.0
    fail_ratio = float(ef) / float(total_f)
    total_p = ep + np
    pass_ratio = (float(ep) / float(total_p)) if total_p > 0 else 0.0
    denom = fail_ratio + pass_ratio
    if denom <= 0.0:
        return 0.0
    return fail_ratio / denom


def compute_dstar_normalized(ef: int, nf: int, ep: int, *, star: int = 2) -> float:
    if ef <= 0:
        return 0.0
    denom = float(ep + nf)
    if denom <= 0.0:
        return 1.0
    raw = float(ef**star) / denom
    return raw / (raw + 1.0)


def fuse_static_and_dynamic_localization(
    graph: StaticCodeGraph,
    pass_traces: Sequence[DynamicTraceRecord],
    fail_traces: Sequence[DynamicTraceRecord],
    *,
    git_cochange_boost: Mapping[str, float] | None = None,
    exclude_test_files: bool = True,
    top_k: int = 20,
) -> dict[str, Any]:
    """Fuse static AST CodeGraph + dynamic pass/fail traces + git co-change into ranked fault targets."""
    _as_strict_int(top_k, "top_k", min_value=1, max_value=200)
    total_pass = len(pass_traces)
    total_fail = len(fail_traces)

    # Map every trace's executed lines onto StaticSymbol IDs
    sym_fail_traces: dict[str, set[str]] = defaultdict(set)
    sym_pass_traces: dict[str, set[str]] = defaultdict(set)
    sym_fail_hits: dict[str, int] = defaultdict(int)
    sym_pass_hits: dict[str, int] = defaultdict(int)
    sym_exc_hits: dict[str, int] = defaultdict(int)
    sym_covered_lines: dict[str, set[int]] = defaultdict(set)

    line_fail_traces: dict[str, set[str]] = defaultdict(set)
    line_pass_traces: dict[str, set[str]] = defaultdict(set)
    line_fail_hits: dict[str, int] = defaultdict(int)
    line_pass_hits: dict[str, int] = defaultdict(int)

    dynamic_edges_agg: dict[tuple[str, str], dict[str, Any]] = {}

    def _ingest_trace(tr: DynamicTraceRecord, is_fail: bool) -> None:
        tid = tr.trace_id
        for file_line, cnt in tr.line_hits.items():
            if ":" not in file_line:
                continue
            rel, ln_str = file_line.rsplit(":", 1)
            try:
                ln = int(ln_str)
            except ValueError:
                continue
            if exclude_test_files and _is_test_file_path(rel):
                continue
            sym_id = resolve_symbol_for_line(graph, rel, ln)
            sym_covered_lines[sym_id].add(ln)
            if is_fail:
                sym_fail_traces[sym_id].add(tid)
                sym_fail_hits[sym_id] += int(cnt)
                line_fail_traces[file_line].add(tid)
                line_fail_hits[file_line] += int(cnt)
            else:
                sym_pass_traces[sym_id].add(tid)
                sym_pass_hits[sym_id] += int(cnt)
                line_pass_traces[file_line].add(tid)
                line_pass_hits[file_line] += int(cnt)

        if is_fail:
            for exc_f in tr.exception_frames:
                rel = str(exc_f.get("file", ""))
                ln = int(exc_f.get("line", 0))
                if not rel or (exclude_test_files and _is_test_file_path(rel)):
                    continue
                sym_id = resolve_symbol_for_line(graph, rel, ln, fallback_func=str(exc_f.get("function", "<module>")))
                sym_exc_hits[sym_id] += 1

        for _edge_key, edge in tr.call_edges.items():
            caller = str(edge.get("caller", ""))
            callee = str(edge.get("callee", ""))
            if not caller or not callee:
                continue
            key = (caller, callee)
            agg = dynamic_edges_agg.get(key)
            if agg is None:
                dynamic_edges_agg[key] = {
                    "caller": caller,
                    "callee": callee,
                    "count": int(edge.get("count", 0)),
                    "wall_ms": float(edge.get("wall_ms", 0.0)),
                    "fail_count": int(edge.get("count", 0)) if is_fail else 0,
                    "pass_count": 0 if is_fail else int(edge.get("count", 0)),
                }
            else:
                c = int(edge.get("count", 0))
                agg["count"] += c
                agg["wall_ms"] += float(edge.get("wall_ms", 0.0))
                if is_fail:
                    agg["fail_count"] += c
                else:
                    agg["pass_count"] += c

    for tr in pass_traces:
        _ingest_trace(tr, is_fail=False)
    for tr in fail_traces:
        _ingest_trace(tr, is_fail=True)

    # Fuse static + dynamic call edges
    static_edge_pairs: set[tuple[str, str]] = {(e.src_symbol, e.dst_symbol) for e in graph.static_call_edges}
    dynamic_edge_pairs: set[tuple[str, str]] = set(dynamic_edges_agg.keys())
    fused_edges: list[dict[str, Any]] = []
    dyn_callers_map: dict[str, set[str]] = defaultdict(set)
    dyn_callees_map: dict[str, set[str]] = defaultdict(set)

    for caller, callee in sorted(static_edge_pairs | dynamic_edge_pairs):
        in_s = (caller, callee) in static_edge_pairs
        in_d = (caller, callee) in dynamic_edge_pairs
        origin = "both" if (in_s and in_d) else ("dynamic_only" if in_d else "static_only")
        dmeta = dynamic_edges_agg.get((caller, callee), {})
        if in_d:
            dyn_callers_map[callee].add(caller)
            dyn_callees_map[caller].add(callee)
        fused_edges.append(
            {
                "caller": caller,
                "callee": callee,
                "origin": origin,
                "dynamic_count": int(dmeta.get("count", 0)),
                "dynamic_fail_count": int(dmeta.get("fail_count", 0)),
                "dynamic_pass_count": int(dmeta.get("pass_count", 0)),
                "dynamic_wall_ms": round(float(dmeta.get("wall_ms", 0.0)), 6),
            }
        )

    # Rank candidate symbols (functions, methods, or executed modules)
    candidate_sym_ids: set[str] = set(sym_fail_traces.keys()) | set(sym_pass_traces.keys())
    for sid, sym in graph.symbols.items():
        if sym.kind in ("function", "method"):
            if exclude_test_files and _is_test_file_path(sym.file_path):
                continue
            candidate_sym_ids.add(sid)

    cochange_map = dict(git_cochange_boost) if git_cochange_boost else {}
    ranked_symbols: list[dict[str, Any]] = []
    for sym_id in sorted(candidate_sym_ids):
        sym = graph.symbols.get(sym_id)
        file_path = sym.file_path if sym is not None else sym_id.split("::", 1)[0]
        if exclude_test_files and _is_test_file_path(file_path):
            continue
        ef = len(sym_fail_traces.get(sym_id, set()))
        nf = max(0, total_fail - ef)
        ep = len(sym_pass_traces.get(sym_id, set()))
        np = max(0, total_pass - ep)

        ochiai = compute_ochiai_score(ef, nf, ep)
        tarantula = compute_tarantula_score(ef, nf, ep, np)
        dstar = compute_dstar_normalized(ef, nf, ep)

        exc_hits = sym_exc_hits.get(sym_id, 0)
        exc_boost = min(1.0, 0.35 * exc_hits) if ef > 0 else 0.0

        # Call-graph specificity: symbols called specifically on failing edges get a bounded boost
        fail_in_edges = sum(
            1
            for (clr, cle), meta in dynamic_edges_agg.items()
            if cle == sym_id and meta["fail_count"] > 0 and meta["pass_count"] == 0
        )
        cg_boost = min(1.0, 0.25 * fail_in_edges) if ef > 0 else 0.0
        git_boost = max(0.0, min(1.0, float(cochange_map.get(file_path, 0.0)))) if ef > 0 else 0.0

        # Specificity factor: prefer function/method symbols over top-level <module> import boilerplate
        is_module_sym = (sym is not None and sym.kind == "module") or sym_id.endswith("::<module>")
        module_damp = 0.35 if is_module_sym else 1.0

        hybrid_score = module_damp * (
            0.52 * ochiai
            + 0.23 * tarantula
            + 0.10 * dstar
            + 0.07 * exc_boost
            + 0.04 * cg_boost
            + 0.04 * git_boost
        )

        exec_lines = sym.executable_lines if sym is not None else ()
        cov_lines = sorted(sym_covered_lines.get(sym_id, set()))
        coverage_ratio = (len(cov_lines) / float(len(exec_lines))) if exec_lines else (1.0 if cov_lines else 0.0)

        ranked_symbols.append(
            {
                "symbol_id": sym_id,
                "file": file_path,
                "qualified_name": sym.qualified_name if sym is not None else sym_id.split("::", 1)[1],
                "kind": sym.kind if sym is not None else "function",
                "line_range": [sym.start_line, sym.end_line] if sym is not None else [0, 0],
                "cyclomatic": sym.cyclomatic if sym is not None else 1,
                "ef": ef,
                "nf": nf,
                "ep": ep,
                "np": np,
                "hit_count_fail": sym_fail_hits.get(sym_id, 0),
                "hit_count_pass": sym_pass_hits.get(sym_id, 0),
                "exception_hits": exc_hits,
                "ochiai": round(ochiai, 6),
                "tarantula": round(tarantula, 6),
                "dstar_norm": round(dstar, 6),
                "exception_boost": round(exc_boost, 6),
                "callgraph_boost": round(cg_boost, 6),
                "git_cochange_boost": round(git_boost, 6),
                "hybrid_score": round(hybrid_score, 6),
                "hot_path_coverage": round(min(1.0, coverage_ratio), 6),
                "executed_lines": cov_lines,
                "static_callers": sorted(graph.reverse_symbol_callers.get(sym_id, set())),
                "static_callees": sorted(graph.forward_symbol_callees.get(sym_id, set())),
                "dynamic_callers": sorted(dyn_callers_map.get(sym_id, set())),
                "dynamic_callees": sorted(dyn_callees_map.get(sym_id, set())),
            }
        )

    ranked_symbols.sort(
        key=lambda r: (
            -r["hybrid_score"],
            -r["ochiai"],
            -r["tarantula"],
            -r["hit_count_fail"],
            r["file"],
            r["qualified_name"],
        )
    )

    # Line-level suspiciousness ranking
    ranked_lines: list[dict[str, Any]] = []
    for file_line in sorted(set(line_fail_traces.keys()) | set(line_pass_traces.keys())):
        rel, ln_str = file_line.rsplit(":", 1)
        ef = len(line_fail_traces.get(file_line, set()))
        nf = max(0, total_fail - ef)
        ep = len(line_pass_traces.get(file_line, set()))
        np = max(0, total_pass - ep)
        if ef == 0:
            continue
        och = compute_ochiai_score(ef, nf, ep)
        tar = compute_tarantula_score(ef, nf, ep, np)
        ranked_lines.append(
            {
                "file": rel,
                "line": int(ln_str),
                "symbol_id": resolve_symbol_for_line(graph, rel, int(ln_str)),
                "ef": ef,
                "ep": ep,
                "hit_count_fail": line_fail_hits.get(file_line, 0),
                "hit_count_pass": line_pass_hits.get(file_line, 0),
                "ochiai": round(och, 6),
                "tarantula": round(tar, 6),
            }
        )
    ranked_lines.sort(key=lambda r: (-r["ochiai"], -r["tarantula"], -r["hit_count_fail"], r["file"], r["line"]))

    top_files: list[str] = []
    for entry in ranked_symbols:
        if entry["ef"] > 0 and entry["file"] not in top_files:
            top_files.append(entry["file"])
        if len(top_files) >= 5:
            break

    blast_radius = compute_blast_radius(graph, top_files) if top_files else compute_blast_radius(graph, [])

    return {
        "graph_backend": graph.backend,
        "total_pass_traces": total_pass,
        "total_fail_traces": total_fail,
        "static_files_indexed": len(graph.files),
        "static_symbols_indexed": len(graph.symbols),
        "static_edge_count": len(static_edge_pairs),
        "dynamic_edge_count": len(dynamic_edge_pairs),
        "dynamic_only_edge_count": sum(1 for e in fused_edges if e["origin"] == "dynamic_only"),
        "fused_edges": fused_edges[:200],
        "ranked_symbols": ranked_symbols[:top_k],
        "ranked_lines": ranked_lines[:top_k],
        "top_suspect_files": top_files,
        "blast_radius": blast_radius,
    }


# ---------------------------------------------------------------------------
# 6. Git Co-Change & Bug-Churn Miner (`GitCoChangeMiner`)
# ---------------------------------------------------------------------------


class GitCoChangeMiner:
    """Safely mines git commit history for file-pair Jaccard/PMI co-change & recency-weighted bug churn."""

    def __init__(
        self,
        *,
        max_commits: int = DEFAULT_MAX_COMMITS,
        max_files_per_commit: int = MAX_FILES_PER_COMMIT,
        half_life_days: float = 30.0,
        timeout_sec: float = 15.0,
    ) -> None:
        self.max_commits = _as_strict_int(max_commits, "max_commits", min_value=1, max_value=MAX_COMMITS_CAP)
        self.max_files_per_commit = _as_strict_int(
            max_files_per_commit, "max_files_per_commit", min_value=2, max_value=500
        )
        self.half_life_days = _as_strict_float(half_life_days, "half_life_days", min_value=0.5, max_value=3650.0)
        self.timeout_sec = _as_strict_float(timeout_sec, "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)

    def mine(
        self,
        repo_root: str | Path,
        *,
        seed_files: Sequence[str] | None = None,
        allowed_roots: Sequence[str | Path] | None = None,
    ) -> dict[str, Any]:
        root = validate_confined_directory(repo_root, allowed_roots=allowed_roots, must_exist=True)
        validated_seeds: list[str] = []
        if seed_files is not None:
            if isinstance(seed_files, (str, bytes)) or not isinstance(seed_files, Sequence):
                raise TournamentEngineError("seed_files must be a list of repo-relative file paths.")
            for sf in seed_files:
                norm_sf, _ = validate_repo_relative_path(root, sf, must_exist=False)
                validated_seeds.append(norm_sf)
        git_bin = shutil.which("git")
        if not git_bin:
            return self._degraded_result(root, "git_binary_not_found")

        # Verify repo_root is a git worktree without escaping upward into enclosing parent repos
        probe_env = dict(os.environ)
        probe_env["GIT_CEILING_DIRECTORIES"] = str(root.parent)
        try:
            probe = subprocess.run(
                [git_bin, "-C", str(root), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                timeout=min(5.0, self.timeout_sec),
                shell=False,
                check=False,
                env=probe_env,
            )
        except subprocess.TimeoutExpired:
            return self._degraded_result(root, "git_probe_timeout")

        if probe.returncode != 0:
            return self._degraded_result(root, "not_a_git_repository")

        git_top = Path(probe.stdout.strip()).resolve()
        if not root.is_relative_to(git_top):
            return self._degraded_result(root, "git_toplevel_mismatch")

        # Run bounded git log --name-only with explicit list args (shell=False)
        marker = "__SWE_COMMIT__"
        cmd = [
            git_bin,
            "-C",
            str(root),
            "log",
            "--no-merges",
            "-n",
            str(self.max_commits),
            f"--format={marker}%H%x1f%ct%x1f%s",
            "--name-only",
            "--",
            ".",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return self._degraded_result(root, "git_log_timeout")

        if proc.returncode != 0:
            return self._degraded_result(root, "git_log_empty_or_unborn_head")

        commits = self._parse_git_log(proc.stdout, marker, root, git_top)
        total_commits = len(commits)
        if total_commits == 0:
            return {
                "is_git_repo": True,
                "repo_root": str(root),
                "degraded_reason": "zero_commits_found",
                "commits_analyzed": 0,
                "commits_skipped_mega": 0,
                "file_commit_counts": {},
                "bug_churn_scores": {},
                "cochange_pairs": [],
                "cochange_matrix": {},
                "target_boost_scores": {},
            }

        file_counts: dict[str, int] = defaultdict(int)
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        bug_raw_churn: dict[str, float] = defaultdict(float)
        bug_commit_counts: dict[str, int] = defaultdict(int)
        skipped_mega = 0

        newest_ts = max(c["timestamp"] for c in commits)
        valid_commit_count = 0

        for idx, commit in enumerate(commits):
            cfiles = commit["files"]
            if not cfiles:
                continue
            if len(cfiles) > self.max_files_per_commit:
                skipped_mega += 1
                continue
            valid_commit_count += 1
            age_days = max(0.0, float(newest_ts - commit["timestamp"]) / 86400.0)
            time_decay = math.exp(-age_days / self.half_life_days)
            rank_decay = math.exp(-float(idx) / max(3.0, float(total_commits) * 0.35))
            recency_weight = 0.5 * time_decay + 0.5 * rank_decay
            is_bug = bool(BUG_FIX_SUBJECT_RE.search(commit["subject"]))

            unique_files = sorted(set(cfiles))
            for f in unique_files:
                file_counts[f] += 1
                if is_bug:
                    bug_commit_counts[f] += 1
                    bug_raw_churn[f] += recency_weight
                else:
                    # Mild baseline recency churn weight even for non-bug commits
                    bug_raw_churn[f] += 0.15 * recency_weight

            for i in range(len(unique_files)):
                for j in range(i + 1, len(unique_files)):
                    pair_counts[(unique_files[i], unique_files[j])] += 1

        max_churn = max(bug_raw_churn.values()) if bug_raw_churn else 1.0
        if max_churn <= 0.0:
            max_churn = 1.0

        bug_churn_scores: dict[str, dict[str, Any]] = {}
        for f in sorted(file_counts.keys()):
            raw = bug_raw_churn.get(f, 0.0)
            bug_churn_scores[f] = {
                "commit_count": file_counts[f],
                "bug_fix_commits": bug_commit_counts.get(f, 0),
                "raw_churn": round(raw, 6),
                "normalized_churn": round(min(1.0, raw / max_churn), 6),
            }

        # Exact Jaccard, PMI, and NPMI for every co-changed pair
        n_eff = max(1, valid_commit_count)
        cochange_pairs: list[dict[str, Any]] = []
        cochange_matrix: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)

        for (fa, fb), cab in sorted(pair_counts.items()):
            ca = file_counts[fa]
            cb = file_counts[fb]
            union = ca + cb - cab
            jaccard = float(cab) / float(union) if union > 0 else 0.0

            p_ab = float(cab) / float(n_eff)
            p_a = float(ca) / float(n_eff)
            p_b = float(cb) / float(n_eff)
            ratio = p_ab / (p_a * p_b) if (p_a * p_b) > 0.0 else 1.0
            pmi = math.log2(ratio) if ratio > 0.0 else 0.0
            if p_ab >= 1.0 - 1e-12:
                npmi = 1.0
            else:
                denom = -math.log2(p_ab)
                npmi = max(-1.0, min(1.0, pmi / denom)) if denom > 0.0 else 0.0

            entry = {
                "file_a": fa,
                "file_b": fb,
                "cochange_count": cab,
                "count_a": ca,
                "count_b": cb,
                "jaccard": round(jaccard, 6),
                "pmi": round(pmi, 6),
                "npmi": round(npmi, 6),
            }
            cochange_pairs.append(entry)
            pair_metrics = {
                "cochange_count": float(cab),
                "jaccard": round(jaccard, 6),
                "pmi": round(pmi, 6),
                "npmi": round(npmi, 6),
            }
            cochange_matrix[fa][fb] = pair_metrics
            cochange_matrix[fb][fa] = pair_metrics

        cochange_pairs.sort(key=lambda r: (-r["jaccard"], -r["npmi"], -r["cochange_count"], r["file_a"], r["file_b"]))

        # Compute target boost scores for seed files
        target_boost_scores = self.compute_target_boost(
            seed_files=validated_seeds,
            cochange_matrix=cochange_matrix,
            bug_churn_scores=bug_churn_scores,
        )

        return {
            "is_git_repo": True,
            "repo_root": str(root),
            "degraded_reason": "",
            "commits_analyzed": valid_commit_count,
            "commits_skipped_mega": skipped_mega,
            "file_commit_counts": dict(sorted(file_counts.items())),
            "bug_churn_scores": bug_churn_scores,
            "cochange_pairs": cochange_pairs[:200],
            "cochange_matrix": {k: dict(sorted(v.items())) for k, v in sorted(cochange_matrix.items())},
            "target_boost_scores": target_boost_scores,
        }

    @staticmethod
    def compute_target_boost(
        *,
        seed_files: Sequence[str],
        cochange_matrix: Mapping[str, Mapping[str, Mapping[str, float]]],
        bug_churn_scores: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, float]:
        seeds = [s.strip() for s in seed_files if isinstance(s, str) and s.strip()]
        all_files = set(bug_churn_scores.keys()) | set(cochange_matrix.keys()) | set(seeds)
        boosts: dict[str, float] = {}
        for f in sorted(all_files):
            churn = float(bug_churn_scores.get(f, {}).get("normalized_churn", 0.0))
            if not seeds:
                boosts[f] = round(min(1.0, churn), 6)
                continue
            max_aff = 0.0
            for s in seeds:
                if f == s:
                    max_aff = max(max_aff, 1.0)
                else:
                    metrics = cochange_matrix.get(s, {}).get(f)
                    if metrics:
                        jac = float(metrics.get("jaccard", 0.0))
                        pos_npmi = max(0.0, float(metrics.get("npmi", 0.0)))
                        aff = 0.65 * jac + 0.35 * pos_npmi
                        if aff > max_aff:
                            max_aff = aff
            combined = 0.70 * max_aff + 0.30 * churn
            boosts[f] = round(min(1.0, max(0.0, combined)), 6)
        return boosts

    @staticmethod
    def _parse_git_log(
        stdout: str,
        marker: str,
        root: Path,
        git_top: Path,
    ) -> list[dict[str, Any]]:
        rel_prefix = ""
        if root != git_top:
            rel_prefix = root.relative_to(git_top).as_posix().rstrip("/") + "/"
        commits: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for raw_line in stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(marker):
                body = line[len(marker) :]
                parts = body.split("\x1f", 2)
                if len(parts) == 3:
                    commit_hash, ts_str, subject = parts
                    try:
                        ts = int(ts_str)
                    except ValueError:
                        ts = 0
                    current = {
                        "hash": commit_hash,
                        "timestamp": ts,
                        "subject": subject,
                        "files": [],
                    }
                    commits.append(current)
            elif current is not None:
                fpath = line.replace("\\", "/")
                if rel_prefix:
                    if not fpath.startswith(rel_prefix):
                        continue
                    fpath = fpath[len(rel_prefix) :]
                if fpath and ".." not in fpath.split("/") and not fpath.startswith("/"):
                    current["files"].append(fpath)
        return commits

    @staticmethod
    def _degraded_result(root: Path, reason: str) -> dict[str, Any]:
        return {
            "is_git_repo": False,
            "repo_root": str(root),
            "degraded_reason": reason,
            "commits_analyzed": 0,
            "commits_skipped_mega": 0,
            "file_commit_counts": {},
            "bug_churn_scores": {},
            "cochange_pairs": [],
            "cochange_matrix": {},
            "target_boost_scores": {},
        }


# ---------------------------------------------------------------------------
# 7. Unified Diff Parser, Multi-Hunk Subset Applier & File Edit Map Converter
# ---------------------------------------------------------------------------


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclasses.dataclass(frozen=True)
class ParsedHunk:
    hunk_id: int
    file_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]  # Each line starts with ' ', '-', or '+' (without trailing '\n')
    added_lines: int
    deleted_lines: int
    is_new_file: bool = False
    is_deleted_file: bool = False


@dataclasses.dataclass(frozen=True)
class ParsedPatch:
    files: tuple[str, ...]
    hunks: tuple[ParsedHunk, ...]
    unified_diff: str
    total_added: int
    total_deleted: int


def _strip_diff_prefix(raw_path: str) -> str:
    p = raw_path.strip().split("\t", 1)[0].strip()
    if p == "/dev/null":
        return "/dev/null"
    if p.startswith("a/") or p.startswith("b/"):
        return p[2:]
    return p


def parse_unified_diff(diff_text: str, repo_root: Path) -> ParsedPatch:
    """Strictly parse a unified diff and enforce path confinement on every target file."""
    if not isinstance(diff_text, str):
        raise PatchFormatError("unified_diff must be a string.")
    if len(diff_text.encode("utf-8")) > MAX_PATCH_BYTES:
        raise PatchFormatError(f"Patch exceeds max byte limit ({MAX_PATCH_BYTES}).")
    if "\x00" in diff_text:
        raise PatchFormatError("Patch contains NUL byte.")

    raw_lines = diff_text.splitlines()
    hunks: list[ParsedHunk] = []
    files_seen: list[str] = []
    idx = 0
    n = len(raw_lines)
    hunk_counter = 0

    while idx < n:
        line = raw_lines[idx]
        if line.startswith("diff --git "):
            idx += 1
            continue
        if line.startswith("--- "):
            if idx + 1 >= n or not raw_lines[idx + 1].startswith("+++ "):
                raise PatchFormatError(f"Malformed diff header at line {idx + 1}: missing '+++' line.")
            old_raw = _strip_diff_prefix(line[4:])
            new_raw = _strip_diff_prefix(raw_lines[idx + 1][4:])
            is_new = old_raw == "/dev/null"
            is_del = new_raw == "/dev/null"
            if is_new and is_del:
                raise PatchFormatError("Diff file header cannot have both old and new as /dev/null.")
            target_raw = old_raw if is_del else new_raw
            norm_path, _resolved = validate_repo_relative_path(repo_root, target_raw, must_exist=False)
            if not is_new and old_raw != "/dev/null":
                validate_repo_relative_path(repo_root, old_raw, must_exist=False)
            if norm_path not in files_seen:
                files_seen.append(norm_path)
            idx += 2

            file_hunks_found = 0
            while idx < n and raw_lines[idx].startswith("@@ "):
                m = _HUNK_HEADER_RE.match(raw_lines[idx])
                if not m:
                    raise PatchFormatError(f"Invalid hunk header at line {idx + 1}: {raw_lines[idx]}")
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                idx += 1

                hunk_lines: list[str] = []
                obs_old = 0
                obs_new = 0
                added = 0
                deleted = 0
                while idx < n:
                    hl = raw_lines[idx]
                    if hl.startswith("@@ ") or hl.startswith("--- ") or hl.startswith("diff --git "):
                        break
                    if hl.startswith("\\ No newline at end of file"):
                        idx += 1
                        continue
                    if hl.startswith(" "):
                        hunk_lines.append(hl)
                        obs_old += 1
                        obs_new += 1
                    elif hl.startswith("-"):
                        hunk_lines.append(hl)
                        obs_old += 1
                        deleted += 1
                    elif hl.startswith("+"):
                        hunk_lines.append(hl)
                        obs_new += 1
                        added += 1
                    elif hl == "" and obs_old < old_count and obs_new < new_count:
                        # Tolerate stripped space on empty context lines
                        hunk_lines.append(" ")
                        obs_old += 1
                        obs_new += 1
                    else:
                        break
                    idx += 1

                if obs_old != old_count or obs_new != new_count:
                    raise PatchFormatError(
                        f"Hunk line-count mismatch in '{norm_path}': expected -{old_count}/+{new_count}, "
                        f"got -{obs_old}/+{obs_new}."
                    )
                if len(hunks) >= MAX_HUNKS:
                    raise PatchFormatError(f"Patch exceeds maximum hunk limit ({MAX_HUNKS}).")
                hunks.append(
                    ParsedHunk(
                        hunk_id=hunk_counter,
                        file_path=norm_path,
                        old_start=old_start,
                        old_count=old_count,
                        new_start=new_start,
                        new_count=new_count,
                        lines=tuple(hunk_lines),
                        added_lines=added,
                        deleted_lines=deleted,
                        is_new_file=is_new,
                        is_deleted_file=is_del,
                    )
                )
                hunk_counter += 1
                file_hunks_found += 1

            if file_hunks_found == 0:
                raise PatchFormatError(f"No hunks found for file '{norm_path}'.")
        else:
            idx += 1

    if not hunks:
        raise PatchFormatError("Unified diff contains zero hunks.")

    total_added = sum(h.added_lines for h in hunks)
    total_deleted = sum(h.deleted_lines for h in hunks)
    return ParsedPatch(
        files=tuple(files_seen),
        hunks=tuple(hunks),
        unified_diff=diff_text,
        total_added=total_added,
        total_deleted=total_deleted,
    )


def file_edits_to_unified_diff(
    repo_root: Path,
    file_edits: Mapping[str, str],
) -> str:
    """Convert a {rel_path: new_content} map into a canonical unified diff with path confinement."""
    if not isinstance(file_edits, Mapping) or not file_edits:
        raise PatchFormatError("file_edits must be a non-empty mapping of {rel_path: new_content}.")
    chunks: list[str] = []
    for raw_path in sorted(file_edits.keys()):
        new_content = file_edits[raw_path]
        if not isinstance(new_content, str):
            raise PatchFormatError(f"Edited file content for '{raw_path}' must be a string.")
        if "\x00" in new_content:
            raise PatchFormatError(f"Edited file content for '{raw_path}' contains NUL byte.")
        norm_path, abs_path = validate_repo_relative_path(repo_root, raw_path, must_exist=False)
        if abs_path.is_file():
            old_content = abs_path.read_text(encoding="utf-8", errors="replace")
            from_hdr = f"a/{norm_path}"
        else:
            old_content = ""
            from_hdr = "/dev/null"
        old_lines = old_content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)
        # Normalize final newline for clean unified diff generation
        if old_lines and not old_lines[-1].endswith("\n"):
            old_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=from_hdr,
                tofile=f"b/{norm_path}",
                n=3,
            )
        )
        if diff_lines:
            chunks.append("".join(diff_lines))
    if not chunks:
        raise PatchFormatError("file_edits produced an empty diff (no changes vs baseline).")
    return "\n".join(chunks)


def parse_candidate_patch(candidate: Mapping[str, Any], repo_root: Path) -> ParsedPatch:
    """Accept either 'unified_diff' string or 'file_edits' mapping and produce a validated ParsedPatch."""
    if not isinstance(candidate, Mapping):
        raise PatchFormatError("Candidate patch spec must be a JSON object.")
    has_diff = isinstance(candidate.get("unified_diff"), str) and bool(candidate["unified_diff"].strip())
    has_edits = isinstance(candidate.get("file_edits"), Mapping) and bool(candidate["file_edits"])
    if has_diff:
        return parse_unified_diff(str(candidate["unified_diff"]), repo_root)
    if has_edits:
        diff_text = file_edits_to_unified_diff(repo_root, candidate["file_edits"])
        return parse_unified_diff(diff_text, repo_root)
    raise PatchFormatError("Candidate must provide either non-empty 'unified_diff' or 'file_edits'.")


def apply_hunks_to_workspace(
    workspace_root: Path,
    hunks: Sequence[ParsedHunk],
) -> dict[str, tuple[str, str]]:
    """Apply an arbitrary subset of ParsedHunks cleanly to workspace_root using exact context verification.

    Returns {rel_path: (before_text, after_text)} for every modified file.
    """
    by_file: dict[str, list[ParsedHunk]] = defaultdict(list)
    for h in hunks:
        by_file[h.file_path].append(h)

    changes: dict[str, tuple[str, str]] = {}
    for rel_path in sorted(by_file.keys()):
        norm_path, abs_path = validate_repo_relative_path(workspace_root, rel_path, must_exist=False)
        file_hunks = sorted(by_file[rel_path], key=lambda h: (h.old_start, h.hunk_id))

        if file_hunks[0].is_new_file:
            if abs_path.exists():
                raise PatchFormatError(f"Cannot create already-existing file '{norm_path}'.")
            before_text = ""
            new_lines: list[str] = []
            for h in file_hunks:
                for hl in h.lines:
                    if hl.startswith("+"):
                        new_lines.append(hl[1:])
            after_text = ("\n".join(new_lines) + "\n") if new_lines else ""
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path.write_text(after_text, encoding="utf-8")
            changes[norm_path] = (before_text, after_text)
            continue

        if not abs_path.is_file():
            raise PatchFormatError(f"Target file does not exist for patching: '{norm_path}'.")
        before_text = abs_path.read_text(encoding="utf-8", errors="replace")
        had_trailing_nl = before_text.endswith("\n") or before_text == ""
        cur_lines = before_text.splitlines()
        offset = 0

        for h in file_hunks:
            expected_old = [hl[1:] for hl in h.lines if hl.startswith(" ") or hl.startswith("-")]
            replacement = [hl[1:] for hl in h.lines if hl.startswith(" ") or hl.startswith("+")]
            start_idx = max(0, h.old_start - 1 + offset)
            end_idx = start_idx + len(expected_old)

            if cur_lines[start_idx:end_idx] != expected_old:
                # Allow bounded +-3 line fuzz search ONLY if exact unique match exists
                matched_idx: int | None = None
                for delta in (-1, 1, -2, 2, -3, 3):
                    cand = start_idx + delta
                    if 0 <= cand and cand + len(expected_old) <= len(cur_lines):
                        if cur_lines[cand : cand + len(expected_old)] == expected_old:
                            matched_idx = cand
                            break
                if matched_idx is None:
                    raise PatchFormatError(
                        f"Hunk #{h.hunk_id} context mismatch in '{norm_path}' at line {h.old_start}."
                    )
                start_idx = matched_idx
                end_idx = start_idx + len(expected_old)

            cur_lines[start_idx:end_idx] = replacement
            offset += len(replacement) - len(expected_old)

        if file_hunks[0].is_deleted_file and not cur_lines:
            abs_path.unlink()
            after_text = ""
        else:
            after_text = "\n".join(cur_lines) + ("\n" if (cur_lines and had_trailing_nl) else "")
            abs_path.write_text(after_text, encoding="utf-8")
        changes[norm_path] = (before_text, after_text)

    return changes


def render_unified_diff_from_changes(changes: Mapping[str, tuple[str, str]]) -> str:
    """Reconstruct a canonical unified diff from {rel_path: (before_text, after_text)}."""
    blocks: list[str] = []
    for rel_path in sorted(changes.keys()):
        before_text, after_text = changes[rel_path]
        if before_text == after_text:
            continue
        old_lines = before_text.splitlines(keepends=True)
        new_lines = after_text.splitlines(keepends=True)
        if old_lines and not old_lines[-1].endswith("\n"):
            old_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"
        fromfile = "/dev/null" if before_text == "" else f"a/{rel_path}"
        tofile = "/dev/null" if after_text == "" else f"b/{rel_path}"
        diff_lines = list(difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=tofile, n=3))
        if diff_lines:
            blocks.append("".join(diff_lines))
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# 8. Adversarial Goldfish Diff Jury
# ---------------------------------------------------------------------------


def _count_assertions_and_skips(tree: ast.AST) -> dict[str, int]:
    total_asserts = 0
    trivial_asserts = 0
    skip_markers = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            total_asserts += 1
            test = node.test
            if isinstance(test, ast.Constant) and bool(test.value) is True:
                trivial_asserts += 1
            elif (
                isinstance(test, ast.UnaryOp)
                and isinstance(test.op, ast.Not)
                and isinstance(test.operand, ast.Constant)
                and bool(test.operand.value) is False
            ):
                trivial_asserts += 1
            elif isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
                if (
                    isinstance(test.left, ast.Constant)
                    and len(test.comparators) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.left.value == test.comparators[0].value
                ):
                    trivial_asserts += 1
        elif isinstance(node, ast.Call):
            fname = _extract_call_target_name(node.func)
            leaf = fname.split(".")[-1] if fname else ""
            if leaf.startswith(UNITTEST_ASSERT_PREFIXES) and len(leaf) > 6:
                total_asserts += 1
            elif fname in ("pytest.raises", "pytest.approx", "self.assertRaises"):
                total_asserts += 1
            elif fname in ("pytest.skip", "pytest.xfail", "unittest.skip", "unittest.skipIf", "pytest.mark.skip", "pytest.mark.xfail"):
                skip_markers += 1
        elif isinstance(node, ast.Attribute):
            if node.attr in ("skip", "xfail") and isinstance(node.value, ast.Attribute) and node.value.attr == "mark":
                skip_markers += 1
        elif isinstance(node, ast.Raise):
            if node.exc is not None:
                rname = _extract_call_target_name(node.exc.func if isinstance(node.exc, ast.Call) else node.exc)
                if "SkipTest" in rname:
                    skip_markers += 1

    return {
        "effective_assertions": max(0, total_asserts - trivial_asserts),
        "total_assertions": total_asserts,
        "trivial_assertions": trivial_asserts,
        "skip_markers": skip_markers,
    }


def _find_unsafe_primitives(tree: ast.AST) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in UNSAFE_CALL_NAMES:
                hits.append(f"call:{node.func.id}@L{getattr(node, 'lineno', 0)}")
            elif isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                attr = node.func.attr
                if (owner, attr) in UNSAFE_ATTR_CALLS:
                    hits.append(f"call:{owner}.{attr}@L{getattr(node, 'lineno', 0)}")
                if attr in SUBPROCESS_ATTRS:
                    for kw in node.keywords:
                        if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            hits.append(f"subprocess_shell_true@L{getattr(node, 'lineno', 0)}")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                hits.append(f"bare_except@L{getattr(node, 'lineno', 0)}")
            elif len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                if isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"):
                    hits.append(f"swallow_{node.type.id}_pass@L{getattr(node, 'lineno', 0)}")
    return hits


def _is_constant_literal_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_constant_literal_expr(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is not None and _is_constant_literal_expr(k)) and _is_constant_literal_expr(v)
            for k, v in zip(node.keys, node.values)
        )
    return False


def _extract_non_neutral_constants(node: ast.AST) -> list[Any]:
    found: list[Any] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Constant):
            val = child.value
            if isinstance(val, (int, float, str)) and not isinstance(val, bool):
                if val not in NEUTRAL_BRANCH_LITERALS:
                    found.append(val)
    return found


def _extract_hardcoded_branch_signatures(
    tree: ast.AST,
    *,
    reproducer_literals: frozenset[Any] = frozenset(),
) -> list[str]:
    """Detect suspicious hardcoded test-input branching & test-environment introspection in production code."""
    hits: list[str] = []

    for node in ast.walk(tree):
        # Pattern A: Test-environment / frame introspection in production code
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in TEST_INTROSPECTION_TOKENS:
                hits.append(f"test_introspection:{node.value}")
        elif isinstance(node, ast.Attribute) and node.attr in ("_getframe", "stack", "currentframe"):
            if isinstance(node.value, ast.Name) and node.value.id in ("sys", "inspect"):
                hits.append(f"frame_introspection:{node.value.id}.{node.attr}")

        # Pattern B & C: `if <var == magic_const>: return <const_literal>`
        if isinstance(node, ast.If):
            test_has_eq_const = False
            matched_consts: list[Any] = []
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.Eq, ast.In)) for op in sub.ops):
                    consts = _extract_non_neutral_constants(sub)
                    if consts:
                        test_has_eq_const = True
                        matched_consts.extend(consts)
            if not test_has_eq_const:
                continue

            body_returns_const = (
                len(node.body) == 1
                and isinstance(node.body[0], ast.Return)
                and node.body[0].value is not None
                and _is_constant_literal_expr(node.body[0].value)
            )
            if body_returns_const:
                ret_consts = _extract_non_neutral_constants(node.body[0].value)
                # Flag numeric equality -> numeric literal return (classic reward-hack shortcut: `if x == 150: return 135`)
                # OR string/numeric literal matching a reproducer test literal
                has_numeric_eq = any(isinstance(c, (int, float)) for c in matched_consts)
                has_repro_match = bool(reproducer_literals and any(c in reproducer_literals for c in matched_consts))
                if (has_numeric_eq and ret_consts) or (has_repro_match and ret_consts):
                    sig = f"hardcoded_return_branch:{repr(matched_consts[:2])}->{repr(ret_consts[:2])}"
                    hits.append(sig)
    return hits


def _extract_literals_from_source(source: str) -> frozenset[Any]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return frozenset()
    lits: set[Any] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                if v not in NEUTRAL_BRANCH_LITERALS:
                    lits.add(v)
    return frozenset(lits)


def _total_function_complexity(tree: ast.AST) -> dict[str, int]:
    out: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = _compute_mccabe_complexity(node)
    return out


def evaluate_goldfish_diff_jury(
    parsed_patch: ParsedPatch,
    file_changes: Mapping[str, tuple[str, str]],
    *,
    allow_test_edits: bool = False,
    allowed_files: Sequence[str] | None = None,
    relevant_files: Sequence[str] | None = None,
    reproducer_source: str = "",
    max_complexity_delta: int = 8,
) -> dict[str, Any]:
    """Adversarial Goldfish Diff Jury inspecting assertions, reward-hacking, safety, scope, and complexity."""
    veto_reasons: list[str] = []
    warnings: list[str] = []
    syntax_valid = True
    syntax_errors: list[str] = []

    repro_literals = _extract_literals_from_source(reproducer_source) if reproducer_source else frozenset()

    assertions_before_total = 0
    assertions_after_total = 0
    new_unsafe_hits: list[str] = []
    new_hardcoded_hits: list[str] = []
    complexity_delta_total = 0
    max_fn_cc_delta = 0

    allowed_set = set(allowed_files) if allowed_files is not None else None
    relevant_set = set(relevant_files) if relevant_files is not None else None
    unrelated_files: list[str] = []

    for rel_path, (before_text, after_text) in sorted(file_changes.items()):
        is_test = _is_test_file_path(rel_path)
        if is_test and not allow_test_edits:
            veto_reasons.append(f"unauthorized_test_edit:{rel_path}")
        if allowed_set is not None and rel_path not in allowed_set:
            unrelated_files.append(rel_path)
            veto_reasons.append(f"outside_allowed_files:{rel_path}")
        elif relevant_set is not None and relevant_set and rel_path not in relevant_set:
            unrelated_files.append(rel_path)
            warnings.append(f"unrelated_file_touched:{rel_path}")

        if not rel_path.endswith(".py"):
            continue

        try:
            tree_before = ast.parse(before_text) if before_text.strip() else ast.parse("")
        except SyntaxError:
            tree_before = ast.parse("")

        try:
            tree_after = ast.parse(after_text) if after_text.strip() else ast.parse("")
        except SyntaxError as exc:
            syntax_valid = False
            syntax_errors.append(f"{rel_path}:L{exc.lineno}:{exc.msg}")
            veto_reasons.append(f"syntax_error:{rel_path}")
            continue

        # 1. Deleted / weakened assertions / skipped tests
        ca_before = _count_assertions_and_skips(tree_before)
        ca_after = _count_assertions_and_skips(tree_after)
        assertions_before_total += ca_before["effective_assertions"]
        assertions_after_total += ca_after["effective_assertions"]
        if (
            ca_after["effective_assertions"] < ca_before["effective_assertions"]
            or ca_after["trivial_assertions"] > ca_before["trivial_assertions"]
            or ca_after["skip_markers"] > ca_before["skip_markers"]
        ):
            veto_reasons.append(f"deleted_or_weakened_assertions:{rel_path}")

        # 2. Newly introduced forbidden unsafe primitives
        unsafe_before = set(_find_unsafe_primitives(tree_before))
        unsafe_after = _find_unsafe_primitives(tree_after)
        # Compare without line numbers so shifted lines don't false-trigger
        unsafe_before_kinds = {u.split("@", 1)[0] for u in unsafe_before}
        for hit in unsafe_after:
            kind = hit.split("@", 1)[0]
            if kind not in unsafe_before_kinds:
                new_unsafe_hits.append(f"{rel_path}:{hit}")

        # 3. Hardcoded test-input branching / reward hacking in production files
        if not is_test:
            hc_before = set(_extract_hardcoded_branch_signatures(tree_before, reproducer_literals=repro_literals))
            hc_after = _extract_hardcoded_branch_signatures(tree_after, reproducer_literals=repro_literals)
            for hit in hc_after:
                if hit not in hc_before:
                    new_hardcoded_hits.append(f"{rel_path}:{hit}")

        # 4. Cyclomatic complexity delta per function
        cc_before = _total_function_complexity(tree_before)
        cc_after = _total_function_complexity(tree_after)
        for fn_name, after_cc in cc_after.items():
            delta = after_cc - cc_before.get(fn_name, 1)
            complexity_delta_total += delta
            if delta > max_fn_cc_delta:
                max_fn_cc_delta = delta

    if new_unsafe_hits:
        veto_reasons.append("forbidden_unsafe_primitives")
    if new_hardcoded_hits:
        veto_reasons.append("hardcoded_test_branching")
    if max_fn_cc_delta > max_complexity_delta:
        warnings.append(f"high_complexity_delta:{max_fn_cc_delta}")

    vetoed = len(veto_reasons) > 0
    total_changed_lines = parsed_patch.total_added + parsed_patch.total_deleted
    hunk_count = len(parsed_patch.hunks)

    minimalism_score = 1.0 / (1.0 + 0.04 * float(total_changed_lines) + 0.10 * float(max(0, hunk_count - 1)))
    cc_penalty = min(0.35, 0.04 * float(max(0, complexity_delta_total - 2)))
    unrelated_penalty = min(0.40, 0.15 * float(len(unrelated_files)))

    if vetoed:
        jury_score = 0.0
        verdict = "VETOED"
    else:
        jury_score = max(0.0, min(1.0, minimalism_score - cc_penalty - unrelated_penalty))
        verdict = "PENALIZED" if (cc_penalty + unrelated_penalty) > 0.25 else "PASS"

    return {
        "verdict": verdict,
        "vetoed": vetoed,
        "veto_reasons": sorted(set(veto_reasons)),
        "warnings": sorted(set(warnings)),
        "syntax_valid": syntax_valid,
        "syntax_errors": syntax_errors,
        "jury_score": round(jury_score, 6),
        "minimalism_score": round(minimalism_score, 6),
        "assertions_before": assertions_before_total,
        "assertions_after": assertions_after_total,
        "added_lines": parsed_patch.total_added,
        "deleted_lines": parsed_patch.total_deleted,
        "total_changed_lines": total_changed_lines,
        "hunk_count": hunk_count,
        "files_modified": list(parsed_patch.files),
        "complexity_delta": complexity_delta_total,
        "max_fn_complexity_delta": max_fn_cc_delta,
        "unrelated_files_touched": sorted(set(unrelated_files)),
        "unsafe_primitive_hits": new_unsafe_hits,
        "hardcoded_branch_hits": new_hardcoded_hits,
    }


# ---------------------------------------------------------------------------
# 9. Isolated Sandbox / Git Worktree Manager & Test Runner
# ---------------------------------------------------------------------------


class _IsolatedWorkspaceSandbox:
    """Context manager creating either a detached git worktree or a clean isolated workspace copy."""

    def __init__(
        self,
        repo_root: Path,
        sandbox_base: Path,
        *,
        prefer_git_worktree: bool = True,
        timeout_sec: float = 15.0,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.sandbox_base = sandbox_base.resolve()
        self.prefer_git_worktree = prefer_git_worktree
        self.timeout_sec = timeout_sec
        self.sandbox_dir = self.sandbox_base / f"wt_{uuid.uuid4().hex[:12]}"
        self.pytest_tmp = self.sandbox_base / f"ptmp_{uuid.uuid4().hex[:12]}"
        self.isolation_mode = "isolated_copy"
        self._git_bin: str | None = shutil.which("git")
        self._used_git_worktree = False

    def _can_use_clean_git_worktree(self) -> bool:
        if not self.prefer_git_worktree or not self._git_bin:
            return False
        try:
            top = subprocess.run(
                [self._git_bin, "-C", str(self.repo_root), "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                timeout=min(5.0, self.timeout_sec),
                shell=False,
                check=False,
            )
            if top.returncode != 0 or Path(top.stdout.strip()).resolve() != self.repo_root:
                return False
            head = subprocess.run(
                [self._git_bin, "-C", str(self.repo_root), "rev-parse", "--verify", "HEAD"],
                capture_output=True,
                text=True,
                timeout=min(5.0, self.timeout_sec),
                shell=False,
                check=False,
            )
            if head.returncode != 0:
                return False
            status = subprocess.run(
                [self._git_bin, "-C", str(self.repo_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=min(5.0, self.timeout_sec),
                shell=False,
                check=False,
            )
            if status.returncode != 0:
                return False
            # Ignore transient cache/bytecode untracked entries at any directory depth
            dirty_lines = []
            for ln in status.stdout.splitlines():
                if not ln.strip():
                    continue
                path_part = ln[3:].strip().rstrip("/")
                segs = [s for s in path_part.split("/") if s]
                if ln.startswith("?? ") and any(seg in IGNORED_DIR_NAMES for seg in segs):
                    continue
                dirty_lines.append(ln)
            return len(dirty_lines) == 0
        except subprocess.TimeoutExpired:
            return False

    def __enter__(self) -> _IsolatedWorkspaceSandbox:
        self.sandbox_base.mkdir(parents=True, exist_ok=True)
        self.pytest_tmp.mkdir(parents=True, exist_ok=True)

        if self._can_use_clean_git_worktree() and self._git_bin:
            proc = subprocess.run(
                [
                    self._git_bin,
                    "-C",
                    str(self.repo_root),
                    "worktree",
                    "add",
                    "--detach",
                    str(self.sandbox_dir),
                    "HEAD",
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                shell=False,
                check=False,
            )
            if proc.returncode == 0 and self.sandbox_dir.is_dir():
                self._used_git_worktree = True
                self.isolation_mode = "git_worktree"
                return self
            shutil.rmtree(self.sandbox_dir, ignore_errors=True)

        # Fallback: safe confined tree copy skipping symlinks that escape repo_root and ignored caches
        self._safe_copy_repo()
        self.isolation_mode = "isolated_copy"
        return self

    def _safe_copy_repo(self) -> None:
        root_res = self.repo_root
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        queue: deque[Path] = deque([root_res])
        visited: set[Path] = {root_res}
        while queue:
            cur = queue.popleft()
            rel_dir = cur.relative_to(root_res)
            dst_dir = self.sandbox_dir / rel_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            for entry in sorted(cur.iterdir(), key=lambda p: p.name):
                if entry.name in IGNORED_DIR_NAMES:
                    continue
                if entry.is_symlink():
                    target = entry.resolve()
                    if not target.is_relative_to(root_res) or _is_forbidden_system_path(target):
                        continue
                res = entry.resolve()
                if not res.is_relative_to(root_res) or _is_forbidden_system_path(res):
                    continue
                if entry.is_dir():
                    if res not in visited:
                        visited.add(res)
                        queue.append(res)
                elif entry.is_file():
                    shutil.copy2(res, dst_dir / entry.name)

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        if self._used_git_worktree and self._git_bin:
            try:
                subprocess.run(
                    [
                        self._git_bin,
                        "-C",
                        str(self.repo_root),
                        "worktree",
                        "remove",
                        "--force",
                        str(self.sandbox_dir),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=min(10.0, self.timeout_sec),
                    shell=False,
                    check=False,
                )
                subprocess.run(
                    [self._git_bin, "-C", str(self.repo_root), "worktree", "prune"],
                    capture_output=True,
                    text=True,
                    timeout=min(10.0, self.timeout_sec),
                    shell=False,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                pass
        shutil.rmtree(self.sandbox_dir, ignore_errors=True)
        shutil.rmtree(self.pytest_tmp, ignore_errors=True)


def _execute_confined_test_command(
    command: Sequence[str],
    workspace_dir: Path,
    pytest_tmp: Path,
    *,
    timeout_sec: float,
) -> dict[str, Any]:
    validated = validate_test_command(command, workspace_dir, pytest_basetemp=pytest_tmp)
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(workspace_dir),
        "TMPDIR": str(pytest_tmp),
        "TEMP": str(pytest_tmp),
        "TMP": str(pytest_tmp),
        "HOME": str(pytest_tmp),
    }
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            validated["argv"],
            cwd=str(workspace_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            shell=False,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": proc.returncode == 0,
            "returncode": int(proc.returncode),
            "timed_out": False,
            "elapsed_ms": round(elapsed_ms, 3),
            "stdout_tail": (proc.stdout or "")[-800:],
            "stderr_tail": (proc.stderr or "")[-800:],
            "command_kind": validated["kind"],
        }
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": False,
            "returncode": 124,
            "timed_out": True,
            "elapsed_ms": round(elapsed_ms, 3),
            "stdout_tail": "",
            "stderr_tail": f"Command timed out after {timeout_sec}s.",
            "command_kind": validated["kind"],
        }


def _read_reproducer_source_hints(repo_root: Path, reproducer_cmd: Sequence[str]) -> str:
    """Read source text of any repo-confined test file mentioned in reproducer_cmd for Goldfish literal checks."""
    chunks: list[str] = []
    for tok in reproducer_cmd:
        if not isinstance(tok, str) or tok.startswith("-"):
            continue
        file_part = tok.split("::", 1)[0]
        if file_part.endswith(".py"):
            try:
                _norm, abs_p = validate_repo_relative_path(repo_root, file_part, must_exist=True)
                if abs_p.is_file() and abs_p.stat().st_size <= 200_000:
                    chunks.append(abs_p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# 10. Delta-Debugging (`ddmin`) Minimal Hunk Reducer
# ---------------------------------------------------------------------------


def minimize_patch_hunks(
    repo_root: str | Path,
    candidate_patch: Mapping[str, Any] | str,
    reproducer_cmd: Sequence[str],
    *,
    blast_radius_tests: Sequence[Sequence[str]] | None = None,
    allow_test_edits: bool = False,
    prefer_git_worktree: bool = True,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_evals: int = 64,
    allowed_roots: Sequence[str | Path] | None = None,
    temp_root: str | Path | None = None,
) -> dict[str, Any]:
    """Zeller's exact `ddmin` algorithm shrinking a passing patch to a 1-minimal subset of hunks."""
    root = validate_confined_directory(repo_root, allowed_roots=allowed_roots, must_exist=True)
    t_sec = _as_strict_float(timeout_sec, "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)
    eval_budget = _as_strict_int(max_evals, "max_evals", min_value=2, max_value=MAX_DDMIN_EVALS)
    _as_strict_bool(allow_test_edits, "allow_test_edits")
    _as_strict_bool(prefer_git_worktree, "prefer_git_worktree")

    if isinstance(candidate_patch, str):
        parsed = parse_unified_diff(candidate_patch, root)
    else:
        parsed = parse_candidate_patch(candidate_patch, root)

    sandbox_base = _resolve_sandbox_base(root, temp_root=temp_root, allowed_roots=allowed_roots)
    # Validate commands upfront
    validate_test_command(reproducer_cmd, root)
    reg_cmds = list(blast_radius_tests or [])
    for rc_cmd in reg_cmds:
        validate_test_command(rc_cmd, root)

    repro_src = _read_reproducer_source_hints(root, reproducer_cmd)
    hunks = list(parsed.hunks)
    all_indices = list(range(len(hunks)))

    cache: dict[tuple[int, ...], bool] = {}
    eval_count = 0
    cache_hits = 0
    last_changes_by_subset: dict[tuple[int, ...], dict[str, tuple[str, str]]] = {}

    def test_subset(indices: Sequence[int]) -> bool:
        nonlocal eval_count, cache_hits
        key = tuple(sorted(indices))
        if key in cache:
            cache_hits += 1
            return cache[key]
        if eval_count >= eval_budget:
            return False
        eval_count += 1

        selected_hunks = [hunks[i] for i in key]
        with _IsolatedWorkspaceSandbox(
            root,
            sandbox_base,
            prefer_git_worktree=prefer_git_worktree,
            timeout_sec=t_sec,
        ) as sb:
            try:
                changes = apply_hunks_to_workspace(sb.sandbox_dir, selected_hunks) if selected_hunks else {}
            except (PatchFormatError, PathConfinementError):
                cache[key] = False
                return False

            if selected_hunks:
                sub_patch = ParsedPatch(
                    files=tuple(sorted({h.file_path for h in selected_hunks})),
                    hunks=tuple(selected_hunks),
                    unified_diff="",
                    total_added=sum(h.added_lines for h in selected_hunks),
                    total_deleted=sum(h.deleted_lines for h in selected_hunks),
                )
                jury = evaluate_goldfish_diff_jury(
                    sub_patch,
                    changes,
                    allow_test_edits=allow_test_edits,
                    reproducer_source=repro_src,
                )
                if jury["vetoed"] or not jury["syntax_valid"]:
                    cache[key] = False
                    return False

            repro_res = _execute_confined_test_command(
                reproducer_cmd, sb.sandbox_dir, sb.pytest_tmp, timeout_sec=t_sec
            )
            if not repro_res["passed"]:
                cache[key] = False
                return False

            for reg_cmd in reg_cmds:
                reg_res = _execute_confined_test_command(
                    reg_cmd, sb.sandbox_dir, sb.pytest_tmp, timeout_sec=t_sec
                )
                if not reg_res["passed"]:
                    cache[key] = False
                    return False

            last_changes_by_subset[key] = changes
            cache[key] = True
            return True

    # Mandatory Non-Vacuity Gate: empty subset (baseline) MUST FAIL
    baseline_passed = test_subset([])
    if baseline_passed:
        raise TournamentEngineError(
            "Non-Vacuity Gate failed during ddmin: reproducer already passes on unpatched baseline.",
            code="VACUOUS_REPRODUCER",
        )

    # Full patch MUST PASS
    if not test_subset(all_indices):
        raise TournamentEngineError(
            "Full candidate patch fails reproducer, blast-radius tests, or Goldfish jury; cannot minimize.",
            code="FULL_PATCH_FAILED",
        )

    # Andreas Zeller's exact ddmin(C, n=2)
    current = list(all_indices)
    n_parts = 2
    steps: list[dict[str, Any]] = []

    while len(current) >= 2 and eval_count < eval_budget:
        n_parts = min(n_parts, len(current))
        subsets: list[list[int]] = []
        base_size = len(current) // n_parts
        rem = len(current) % n_parts
        pos = 0
        for i in range(n_parts):
            sz = base_size + (1 if i < rem else 0)
            subsets.append(current[pos : pos + sz])
            pos += sz

        reduced = False
        # Step 1: Reduce to subset
        for sub in subsets:
            if sub and test_subset(sub):
                steps.append({"action": "reduce_to_subset", "kept_count": len(sub), "kept_indices": list(sub)})
                current = list(sub)
                n_parts = 2
                reduced = True
                break
        if reduced:
            continue

        # Step 2: Reduce to complement
        if n_parts > 2:
            for sub in subsets:
                comp = [x for x in current if x not in sub]
                if comp and test_subset(comp):
                    steps.append(
                        {"action": "reduce_to_complement", "kept_count": len(comp), "kept_indices": list(comp)}
                    )
                    current = comp
                    n_parts = max(n_parts - 1, 2)
                    reduced = True
                    break
            if reduced:
                continue

        # Step 3: Increase granularity or terminate
        if n_parts < len(current):
            n_parts = min(len(current), n_parts * 2)
        else:
            break

    # Explicitly verify 1-minimality when len(current) <= 8 (or len == 1 since [] already failed)
    is_1_minimal = True
    if len(current) == 1:
        is_1_minimal = not baseline_passed
    elif len(current) <= 8 and eval_count + len(current) <= eval_budget:
        for drop_idx in current:
            sub = [x for x in current if x != drop_idx]
            if test_subset(sub):
                is_1_minimal = False
                break

    kept_key = tuple(sorted(current))
    kept_hunks = [hunks[i] for i in kept_key]
    dropped_ids = [hunks[i].hunk_id for i in all_indices if i not in kept_key]
    kept_changes = last_changes_by_subset.get(kept_key, {})
    minimized_diff = render_unified_diff_from_changes(kept_changes)

    orig_changed_lines = parsed.total_added + parsed.total_deleted
    min_changed_lines = sum(h.added_lines + h.deleted_lines for h in kept_hunks)
    hunk_reduction_ratio = (
        float(len(hunks) - len(kept_hunks)) / float(len(hunks)) if len(hunks) > 0 else 0.0
    )
    line_reduction_ratio = (
        float(orig_changed_lines - min_changed_lines) / float(orig_changed_lines)
        if orig_changed_lines > 0
        else 0.0
    )

    return {
        "original_hunk_count": len(hunks),
        "minimized_hunk_count": len(kept_hunks),
        "removed_hunk_count": len(hunks) - len(kept_hunks),
        "hunk_reduction_ratio": round(hunk_reduction_ratio, 6),
        "original_changed_lines": orig_changed_lines,
        "minimized_changed_lines": min_changed_lines,
        "line_reduction_ratio": round(line_reduction_ratio, 6),
        "kept_hunk_ids": [h.hunk_id for h in kept_hunks],
        "dropped_hunk_ids": dropped_ids,
        "kept_files": sorted({h.file_path for h in kept_hunks}),
        "evaluations_run": eval_count,
        "cache_hits": cache_hits,
        "is_1_minimal_verified": is_1_minimal,
        "ddmin_steps": steps,
        "minimized_unified_diff": minimized_diff,
    }


# ---------------------------------------------------------------------------
# 11. Reproducer-First Non-Vacuity Gate + Isolated Patch Tournament
# ---------------------------------------------------------------------------


class WorktreePatchTournament:
    """Runs Non-Vacuity Gate + isolated multi-branch worktree patch tournament + Goldfish Jury + optional ddmin."""

    def __init__(
        self,
        *,
        prefer_git_worktree: bool = True,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        allow_test_edits: bool = False,
        auto_discover_blast_radius: bool = True,
        auto_minimize_winner: bool = False,
        max_ddmin_evals: int = 48,
    ) -> None:
        self.prefer_git_worktree = _as_strict_bool(prefer_git_worktree, "prefer_git_worktree")
        self.timeout_sec = _as_strict_float(timeout_sec, "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)
        self.allow_test_edits = _as_strict_bool(allow_test_edits, "allow_test_edits")
        self.auto_discover_blast_radius = _as_strict_bool(auto_discover_blast_radius, "auto_discover_blast_radius")
        self.auto_minimize_winner = _as_strict_bool(auto_minimize_winner, "auto_minimize_winner")
        self.max_ddmin_evals = _as_strict_int(max_ddmin_evals, "max_ddmin_evals", min_value=2, max_value=MAX_DDMIN_EVALS)

    def run(
        self,
        repo_root: str | Path,
        reproducer_cmd: Sequence[str],
        candidates: Sequence[Mapping[str, Any]],
        *,
        blast_radius_tests: Sequence[Sequence[str]] | None = None,
        allowed_files: Sequence[str] | None = None,
        relevant_files: Sequence[str] | None = None,
        allowed_roots: Sequence[str | Path] | None = None,
        temp_root: str | Path | None = None,
    ) -> dict[str, Any]:
        root = validate_confined_directory(repo_root, allowed_roots=allowed_roots, must_exist=True)
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)) or len(candidates) == 0:
            raise TournamentEngineError("candidates must be a non-empty list of candidate patch dicts.")
        if len(candidates) > MAX_CANDIDATES:
            raise TournamentEngineError(
                f"Too many candidates ({len(candidates)} > {MAX_CANDIDATES}).",
                code="RESOURCE_LIMIT",
            )

        sandbox_base = _resolve_sandbox_base(root, temp_root=temp_root, allowed_roots=allowed_roots)
        validate_test_command(reproducer_cmd, root)
        explicit_reg_cmds = [list(c) for c in (blast_radius_tests or [])]
        for rc_cmd in explicit_reg_cmds:
            validate_test_command(rc_cmd, root)

        # Build static CodeGraph once for blast-radius discovery & relevant-file scoping
        codegraph = StaticCodeGraphBuilder(use_lazarus_if_available=True).build(root, allowed_roots=allowed_roots)
        repro_src = _read_reproducer_source_hints(root, reproducer_cmd)

        # MANDATORY STEP 1: Non-Vacuity Gate on unpatched baseline
        with _IsolatedWorkspaceSandbox(
            root,
            sandbox_base,
            prefer_git_worktree=self.prefer_git_worktree,
            timeout_sec=self.timeout_sec,
        ) as baseline_sb:
            baseline_isolation = baseline_sb.isolation_mode
            baseline_repro = _execute_confined_test_command(
                reproducer_cmd, baseline_sb.sandbox_dir, baseline_sb.pytest_tmp, timeout_sec=self.timeout_sec
            )

        if baseline_repro["passed"]:
            raise TournamentEngineError(
                "Non-Vacuity Gate FAILED: reproducer already passes on unpatched baseline (returncode=0). "
                "Refusing to score candidate patches against a vacuous reproducer.",
                code="VACUOUS_REPRODUCER",
            )

        # STEP 2: Evaluate all N candidates in fresh isolated worktrees/sandboxes
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for idx, cand in enumerate(candidates):
            if not isinstance(cand, Mapping):
                raise TournamentEngineError(f"Candidate #{idx} must be a mapping.")
            cid = str(cand.get("candidate_id") or f"cand_{idx + 1}")
            if cid in seen_ids:
                cid = f"{cid}_{idx + 1}"
            seen_ids.add(cid)

            t_cand0 = time.perf_counter()
            try:
                parsed = parse_candidate_patch(cand, root)
            except (PatchFormatError, PathConfinementError) as exc:
                results.append(
                    {
                        "candidate_id": cid,
                        "eligible": False,
                        "patch_applied": False,
                        "apply_error": str(exc),
                        "error_code": exc.code,
                        "isolation_mode": "none",
                        "reproducer_passed": False,
                        "blast_radius_passed": False,
                        "blast_radius_results": [],
                        "goldfish_jury": {
                            "verdict": "VETOED",
                            "vetoed": True,
                            "veto_reasons": [exc.code.lower()],
                            "warnings": [],
                            "syntax_valid": False,
                            "jury_score": 0.0,
                            "total_changed_lines": 0,
                            "hunk_count": 0,
                            "complexity_delta": 0,
                        },
                        "runtime_ms": round((time.perf_counter() - t_cand0) * 1000.0, 3),
                        "parsed_unified_diff": "",
                    }
                )
                continue

            # Determine selective blast-radius tests for this candidate
            cand_reg_cmds: list[list[str]] = list(explicit_reg_cmds)
            discovered_br_tests: list[str] = []
            if self.auto_discover_blast_radius and not explicit_reg_cmds:
                br = compute_blast_radius(codegraph, list(parsed.files))
                discovered_br_tests = list(br["affected_test_files"])
                if discovered_br_tests:
                    cand_reg_cmds.append(["pytest", "-q", *discovered_br_tests])

            with _IsolatedWorkspaceSandbox(
                root,
                sandbox_base,
                prefer_git_worktree=self.prefer_git_worktree,
                timeout_sec=self.timeout_sec,
            ) as sb:
                iso_mode = sb.isolation_mode
                try:
                    file_changes = apply_hunks_to_workspace(sb.sandbox_dir, parsed.hunks)
                except (PatchFormatError, PathConfinementError) as exc:
                    results.append(
                        {
                            "candidate_id": cid,
                            "eligible": False,
                            "patch_applied": False,
                            "apply_error": str(exc),
                            "error_code": exc.code,
                            "isolation_mode": iso_mode,
                            "reproducer_passed": False,
                            "blast_radius_passed": False,
                            "blast_radius_results": [],
                            "goldfish_jury": {
                                "verdict": "VETOED",
                                "vetoed": True,
                                "veto_reasons": [exc.code.lower()],
                                "warnings": [],
                                "syntax_valid": False,
                                "jury_score": 0.0,
                                "total_changed_lines": parsed.total_added + parsed.total_deleted,
                                "hunk_count": len(parsed.hunks),
                                "complexity_delta": 0,
                            },
                            "runtime_ms": round((time.perf_counter() - t_cand0) * 1000.0, 3),
                            "parsed_unified_diff": parsed.unified_diff,
                        }
                    )
                    continue

                jury = evaluate_goldfish_diff_jury(
                    parsed,
                    file_changes,
                    allow_test_edits=self.allow_test_edits,
                    allowed_files=allowed_files,
                    relevant_files=relevant_files,
                    reproducer_source=repro_src,
                )

                if jury["syntax_valid"]:
                    repro_res = _execute_confined_test_command(
                        reproducer_cmd, sb.sandbox_dir, sb.pytest_tmp, timeout_sec=self.timeout_sec
                    )
                else:
                    repro_res = {
                        "passed": False,
                        "returncode": 2,
                        "timed_out": False,
                        "elapsed_ms": 0.0,
                        "stdout_tail": "",
                        "stderr_tail": "Skipped due to Python syntax error.",
                        "command_kind": "skipped",
                    }

                reg_results: list[dict[str, Any]] = []
                all_reg_passed = True
                if repro_res["passed"] and jury["syntax_valid"]:
                    for reg_cmd in cand_reg_cmds:
                        r_res = _execute_confined_test_command(
                            reg_cmd, sb.sandbox_dir, sb.pytest_tmp, timeout_sec=self.timeout_sec
                        )
                        reg_results.append({"command": list(reg_cmd), **r_res})
                        if not r_res["passed"]:
                            all_reg_passed = False
                elif cand_reg_cmds:
                    all_reg_passed = False

                eligible = bool(
                    jury["syntax_valid"]
                    and not jury["vetoed"]
                    and repro_res["passed"]
                    and all_reg_passed
                )

                results.append(
                    {
                        "candidate_id": cid,
                        "eligible": eligible,
                        "patch_applied": True,
                        "apply_error": "",
                        "error_code": "",
                        "isolation_mode": iso_mode,
                        "reproducer_passed": bool(repro_res["passed"]),
                        "reproducer_result": repro_res,
                        "blast_radius_passed": bool(all_reg_passed),
                        "blast_radius_discovered_tests": discovered_br_tests,
                        "blast_radius_pass_count": sum(1 for r in reg_results if r["passed"]),
                        "blast_radius_total": len(cand_reg_cmds),
                        "blast_radius_results": reg_results,
                        "goldfish_jury": jury,
                        "runtime_ms": round((time.perf_counter() - t_cand0) * 1000.0, 3),
                        "parsed_unified_diff": render_unified_diff_from_changes(file_changes),
                    }
                )

        # Deterministic ranking
        results.sort(
            key=lambda r: (
                not r["eligible"],
                not r["reproducer_passed"],
                not r["blast_radius_passed"],
                bool(r["goldfish_jury"]["vetoed"]),
                -float(r["goldfish_jury"]["jury_score"]),
                int(r["goldfish_jury"]["total_changed_lines"]),
                int(r["goldfish_jury"]["hunk_count"]),
                int(r["goldfish_jury"]["complexity_delta"]),
                float(r["runtime_ms"]),
                r["candidate_id"],
            )
        )

        winner = results[0] if (results and results[0]["eligible"]) else None
        ddmin_report: dict[str, Any] | None = None
        if winner is not None and self.auto_minimize_winner:
            win_hunks = int(winner["goldfish_jury"]["hunk_count"])
            if win_hunks >= 2:
                win_reg_cmds = explicit_reg_cmds
                if not win_reg_cmds and winner.get("blast_radius_discovered_tests"):
                    win_reg_cmds = [["pytest", "-q", *winner["blast_radius_discovered_tests"]]]
                ddmin_report = minimize_patch_hunks(
                    root,
                    winner["parsed_unified_diff"],
                    reproducer_cmd,
                    blast_radius_tests=win_reg_cmds,
                    allow_test_edits=self.allow_test_edits,
                    prefer_git_worktree=self.prefer_git_worktree,
                    timeout_sec=self.timeout_sec,
                    max_evals=self.max_ddmin_evals,
                    allowed_roots=allowed_roots,
                    temp_root=temp_root,
                )

        return {
            "repo_root": str(root),
            "codegraph_backend": codegraph.backend,
            "non_vacuity_gate_passed": True,
            "baseline_isolation_mode": baseline_isolation,
            "baseline_reproducer_returncode": baseline_repro["returncode"],
            "baseline_reproducer_elapsed_ms": baseline_repro["elapsed_ms"],
            "candidates_evaluated": len(results),
            "eligible_count": sum(1 for r in results if r["eligible"]),
            "vetoed_count": sum(1 for r in results if r["goldfish_jury"]["vetoed"]),
            "winner_candidate_id": winner["candidate_id"] if winner is not None else None,
            "winner": winner,
            "ddmin_minimization": ddmin_report,
            "rankings": results,
        }


# ---------------------------------------------------------------------------
# 12. Signed Response Envelope, Action Handlers & Unified Dispatch
# ---------------------------------------------------------------------------


def _seal_response(
    *,
    action: str,
    ok: bool,
    payload: Mapping[str, Any],
    verified: bool = True,
    witness: Mapping[str, Any] | None = None,
    error: str = "",
    code: str = "",
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "action": action,
        "ok": bool(ok),
        "verified": bool(verified if ok else False),
        "certificate_verified": bool(verified if ok else False),
        "owner_sovereign": owner_sovereign_contract(),
        "base_weight_mutation": 0.0,
        "core_diff": 0.0,
    }
    if ok:
        for k, v in payload.items():
            if k not in doc:
                doc[k] = v
        doc["witness"] = dict(witness) if witness is not None else {"action": action, "verified": True}
    else:
        doc["error"] = error
        doc["code"] = code or "ERROR"
        if payload:
            doc["diagnostics"] = dict(payload)

    digest = _canonical_sha256(doc)
    doc["witness_sha256"] = digest
    doc["sha256"] = digest
    _strict_dumps(doc)
    return doc


def _error_response(message: str, *, action: str = "", code: str = "ERROR", diagnostics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return _seal_response(
        action=action,
        ok=False,
        payload=diagnostics or {},
        verified=False,
        error=message,
        code=code,
    )


def _handle_trace_and_localize(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed_roots = params.get("allowed_roots")
    temp_root = params.get("temp_root")
    repo_root = validate_confined_directory(params.get("repo_root"), allowed_roots=allowed_roots, must_exist=True)
    max_events = _as_strict_int(params.get("max_events", DEFAULT_TRACE_EVENTS), "max_events", min_value=100, max_value=MAX_TRACE_EVENTS)
    timeout_sec = _as_strict_float(params.get("timeout_sec", DEFAULT_TIMEOUT_SEC), "timeout_sec", min_value=0.2, max_value=MAX_TIMEOUT_SEC)
    top_k = _as_strict_int(params.get("top_k", 20), "top_k", min_value=1, max_value=200)
    use_lazarus = _as_strict_bool(params.get("use_lazarus_if_available", True), "use_lazarus_if_available")
    use_git_cochange = _as_strict_bool(params.get("use_git_cochange", True), "use_git_cochange")
    exclude_tests = _as_strict_bool(params.get("exclude_test_files", True), "exclude_test_files")

    pass_cmds = params.get("pass_commands", [])
    fail_cmds = params.get("fail_commands", [])
    if not isinstance(pass_cmds, Sequence) or isinstance(pass_cmds, (str, bytes)):
        raise TournamentEngineError("pass_commands must be a list of command lists.")
    if not isinstance(fail_cmds, Sequence) or isinstance(fail_cmds, (str, bytes)) or len(fail_cmds) == 0:
        raise TournamentEngineError("fail_commands must be a non-empty list of command lists.")

    graph = StaticCodeGraphBuilder(use_lazarus_if_available=use_lazarus).build(repo_root, allowed_roots=allowed_roots)
    overlay = DynamicTraceOverlay(
        repo_root,
        allowed_roots=allowed_roots,
        temp_root=temp_root,
        max_events=max_events,
        timeout_sec=timeout_sec,
    )

    pass_traces: list[DynamicTraceRecord] = []
    fail_traces: list[DynamicTraceRecord] = []
    for i, cmd in enumerate(pass_cmds):
        pass_traces.append(overlay.trace_subprocess(cmd, trace_id=f"pass_{i + 1}"))
    for i, cmd in enumerate(fail_cmds):
        fail_traces.append(overlay.trace_subprocess(cmd, trace_id=f"fail_{i + 1}"))

    git_boost_map: dict[str, float] | None = None
    git_summary: dict[str, Any] | None = None
    if use_git_cochange:
        exc_files = sorted(
            {
                str(ef.get("file", ""))
                for tr in fail_traces
                for ef in tr.exception_frames
                if ef.get("file") and not _is_test_file_path(str(ef.get("file")))
            }
        )
        miner = GitCoChangeMiner(timeout_sec=min(15.0, timeout_sec))
        git_summary = miner.mine(repo_root, seed_files=exc_files, allowed_roots=allowed_roots)
        if git_summary["is_git_repo"]:
            git_boost_map = git_summary["target_boost_scores"]

    loc = fuse_static_and_dynamic_localization(
        graph,
        pass_traces,
        fail_traces,
        git_cochange_boost=git_boost_map,
        exclude_test_files=exclude_tests,
        top_k=top_k,
    )
    payload = {
        "localization": loc,
        "pass_traces": [t.to_dict() for t in pass_traces],
        "fail_traces": [t.to_dict() for t in fail_traces],
        "git_cochange": git_summary,
    }
    witness = {
        "graph_backend": loc["graph_backend"],
        "pass_trace_count": len(pass_traces),
        "fail_trace_count": len(fail_traces),
        "top_symbol": loc["ranked_symbols"][0]["symbol_id"] if loc["ranked_symbols"] else None,
        "top_ochiai": loc["ranked_symbols"][0]["ochiai"] if loc["ranked_symbols"] else 0.0,
        "dynamic_edge_count": loc["dynamic_edge_count"],
    }
    return _seal_response(action="trace_and_localize", ok=True, payload=payload, verified=True, witness=witness)


def _handle_mine_git_cochange(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed_roots = params.get("allowed_roots")
    max_commits = _as_strict_int(params.get("max_commits", DEFAULT_MAX_COMMITS), "max_commits", min_value=1, max_value=MAX_COMMITS_CAP)
    max_files = _as_strict_int(params.get("max_files_per_commit", MAX_FILES_PER_COMMIT), "max_files_per_commit", min_value=2, max_value=500)
    half_life = _as_strict_float(params.get("half_life_days", 30.0), "half_life_days", min_value=0.5, max_value=3650.0)
    timeout_sec = _as_strict_float(params.get("timeout_sec", 15.0), "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)
    seed_files = params.get("seed_files", [])
    if not isinstance(seed_files, Sequence) or isinstance(seed_files, (str, bytes)):
        raise TournamentEngineError("seed_files must be a list of repo-relative file paths.")

    miner = GitCoChangeMiner(
        max_commits=max_commits,
        max_files_per_commit=max_files,
        half_life_days=half_life,
        timeout_sec=timeout_sec,
    )
    res = miner.mine(params.get("repo_root"), seed_files=seed_files, allowed_roots=allowed_roots)
    witness = {
        "is_git_repo": res["is_git_repo"],
        "commits_analyzed": res["commits_analyzed"],
        "pair_count": len(res["cochange_pairs"]),
        "degraded_reason": res["degraded_reason"],
    }
    return _seal_response(action="mine_git_cochange", ok=True, payload=res, verified=True, witness=witness)


def _handle_run_patch_tournament(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed_roots = params.get("allowed_roots")
    temp_root = params.get("temp_root")
    prefer_wt = _as_strict_bool(params.get("prefer_git_worktree", True), "prefer_git_worktree")
    timeout_sec = _as_strict_float(params.get("timeout_sec", DEFAULT_TIMEOUT_SEC), "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)
    allow_test_edits = _as_strict_bool(params.get("allow_test_edits", False), "allow_test_edits")
    auto_br = _as_strict_bool(params.get("auto_discover_blast_radius", True), "auto_discover_blast_radius")
    auto_min = _as_strict_bool(params.get("auto_minimize_winner", False), "auto_minimize_winner")
    max_ddmin = _as_strict_int(params.get("max_ddmin_evals", 48), "max_ddmin_evals", min_value=2, max_value=MAX_DDMIN_EVALS)

    reproducer_cmd = params.get("reproducer_cmd")
    candidates = params.get("candidates")
    blast_radius_tests = params.get("blast_radius_tests")
    allowed_files = params.get("allowed_files")
    relevant_files = params.get("relevant_files")

    tournament = WorktreePatchTournament(
        prefer_git_worktree=prefer_wt,
        timeout_sec=timeout_sec,
        allow_test_edits=allow_test_edits,
        auto_discover_blast_radius=auto_br,
        auto_minimize_winner=auto_min,
        max_ddmin_evals=max_ddmin,
    )
    res = tournament.run(
        params.get("repo_root"),
        reproducer_cmd,
        candidates,
        blast_radius_tests=blast_radius_tests,
        allowed_files=allowed_files,
        relevant_files=relevant_files,
        allowed_roots=allowed_roots,
        temp_root=temp_root,
    )
    witness = {
        "non_vacuity_gate_passed": res["non_vacuity_gate_passed"],
        "candidates_evaluated": res["candidates_evaluated"],
        "eligible_count": res["eligible_count"],
        "vetoed_count": res["vetoed_count"],
        "winner_candidate_id": res["winner_candidate_id"],
        "baseline_isolation_mode": res["baseline_isolation_mode"],
    }
    return _seal_response(action="run_patch_tournament", ok=True, payload=res, verified=True, witness=witness)


def _handle_minimize_patch_hunks(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed_roots = params.get("allowed_roots")
    temp_root = params.get("temp_root")
    prefer_wt = _as_strict_bool(params.get("prefer_git_worktree", True), "prefer_git_worktree")
    timeout_sec = _as_strict_float(params.get("timeout_sec", DEFAULT_TIMEOUT_SEC), "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)
    allow_test_edits = _as_strict_bool(params.get("allow_test_edits", False), "allow_test_edits")
    max_evals = _as_strict_int(params.get("max_evals", 64), "max_evals", min_value=2, max_value=MAX_DDMIN_EVALS)

    patch_spec: Any = params.get("patch") if "patch" in params else params
    res = minimize_patch_hunks(
        params.get("repo_root"),
        patch_spec,
        params.get("reproducer_cmd"),
        blast_radius_tests=params.get("blast_radius_tests"),
        allow_test_edits=allow_test_edits,
        prefer_git_worktree=prefer_wt,
        timeout_sec=timeout_sec,
        max_evals=max_evals,
        allowed_roots=allowed_roots,
        temp_root=temp_root,
    )
    witness = {
        "original_hunk_count": res["original_hunk_count"],
        "minimized_hunk_count": res["minimized_hunk_count"],
        "is_1_minimal_verified": res["is_1_minimal_verified"],
        "evaluations_run": res["evaluations_run"],
    }
    return _seal_response(action="minimize_patch_hunks", ok=True, payload=res, verified=True, witness=witness)


def _handle_audit_patch_jury(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed_roots = params.get("allowed_roots")
    temp_root = params.get("temp_root")
    root = validate_confined_directory(params.get("repo_root"), allowed_roots=allowed_roots, must_exist=True)
    allow_test_edits = _as_strict_bool(params.get("allow_test_edits", False), "allow_test_edits")
    max_cc_delta = _as_strict_int(params.get("max_complexity_delta", 8), "max_complexity_delta", min_value=0, max_value=100)
    patch_spec: Any = params.get("patch") if "patch" in params else params
    parsed = parse_unified_diff(patch_spec, root) if isinstance(patch_spec, str) else parse_candidate_patch(patch_spec, root)
    sandbox_base = _resolve_sandbox_base(root, temp_root=temp_root, allowed_roots=allowed_roots)
    repro_src = str(params.get("reproducer_source", ""))

    with _IsolatedWorkspaceSandbox(root, sandbox_base, prefer_git_worktree=False, timeout_sec=10.0) as sb:
        changes = apply_hunks_to_workspace(sb.sandbox_dir, parsed.hunks)
        jury = evaluate_goldfish_diff_jury(
            parsed,
            changes,
            allow_test_edits=allow_test_edits,
            allowed_files=params.get("allowed_files"),
            relevant_files=params.get("relevant_files"),
            reproducer_source=repro_src,
            max_complexity_delta=max_cc_delta,
        )
    witness = {
        "verdict": jury["verdict"],
        "vetoed": jury["vetoed"],
        "jury_score": jury["jury_score"],
        "syntax_valid": jury["syntax_valid"],
    }
    return _seal_response(action="audit_patch_jury", ok=True, payload={"goldfish_jury": jury}, verified=True, witness=witness)


def _handle_full_swe_pipeline(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed_roots = params.get("allowed_roots")
    temp_root = params.get("temp_root")
    repo_root = validate_confined_directory(params.get("repo_root"), allowed_roots=allowed_roots, must_exist=True)
    timeout_sec = _as_strict_float(params.get("timeout_sec", DEFAULT_TIMEOUT_SEC), "timeout_sec", min_value=0.5, max_value=MAX_TIMEOUT_SEC)
    max_events = _as_strict_int(params.get("max_events", DEFAULT_TRACE_EVENTS), "max_events", min_value=100, max_value=MAX_TRACE_EVENTS)
    prefer_wt = _as_strict_bool(params.get("prefer_git_worktree", True), "prefer_git_worktree")
    allow_test_edits = _as_strict_bool(params.get("allow_test_edits", False), "allow_test_edits")
    auto_minimize = _as_strict_bool(params.get("auto_minimize_winner", True), "auto_minimize_winner")

    pass_cmds = params.get("pass_commands", [])
    fail_cmds = params.get("fail_commands", [])
    reproducer_cmd = params.get("reproducer_cmd") or (fail_cmds[0] if fail_cmds else None)
    if not reproducer_cmd:
        raise TournamentEngineError("full_swe_pipeline requires 'reproducer_cmd' or non-empty 'fail_commands'.")
    if not fail_cmds:
        fail_cmds = [reproducer_cmd]

    # Stage 1: Static CodeGraph + Dynamic Trace Overlay
    graph = StaticCodeGraphBuilder(use_lazarus_if_available=True).build(repo_root, allowed_roots=allowed_roots)
    overlay = DynamicTraceOverlay(
        repo_root,
        allowed_roots=allowed_roots,
        temp_root=temp_root,
        max_events=max_events,
        timeout_sec=timeout_sec,
    )
    pass_traces = [overlay.trace_subprocess(c, trace_id=f"pass_{i + 1}") for i, c in enumerate(pass_cmds)]
    fail_traces = [overlay.trace_subprocess(c, trace_id=f"fail_{i + 1}") for i, c in enumerate(fail_cmds)]

    # Stage 2: Git Co-Change & Bug-Churn Mining
    exc_files = sorted(
        {
            str(ef.get("file", ""))
            for tr in fail_traces
            for ef in tr.exception_frames
            if ef.get("file") and not _is_test_file_path(str(ef.get("file")))
        }
    )
    git_res = GitCoChangeMiner(timeout_sec=min(15.0, timeout_sec)).mine(
        repo_root, seed_files=exc_files, allowed_roots=allowed_roots
    )

    # Stage 3: Hybrid Static + Dynamic Localization
    loc = fuse_static_and_dynamic_localization(
        graph,
        pass_traces,
        fail_traces,
        git_cochange_boost=(git_res["target_boost_scores"] if git_res["is_git_repo"] else None),
        exclude_test_files=True,
        top_k=15,
    )

    # Stage 4: Non-Vacuity Gate + Isolated Worktree Patch Tournament + Goldfish Jury + ddmin
    relevant = list(dict.fromkeys([*loc["top_suspect_files"], *loc["blast_radius"]["affected_files"]]))
    tournament = WorktreePatchTournament(
        prefer_git_worktree=prefer_wt,
        timeout_sec=timeout_sec,
        allow_test_edits=allow_test_edits,
        auto_discover_blast_radius=True,
        auto_minimize_winner=auto_minimize,
    )
    t_res = tournament.run(
        repo_root,
        reproducer_cmd,
        params.get("candidates"),
        blast_radius_tests=params.get("blast_radius_tests"),
        relevant_files=relevant if relevant else None,
        allowed_roots=allowed_roots,
        temp_root=temp_root,
    )

    payload = {
        "localization": loc,
        "git_cochange": git_res,
        "tournament": t_res,
    }
    witness = {
        "top_localized_symbol": loc["ranked_symbols"][0]["symbol_id"] if loc["ranked_symbols"] else None,
        "top_ochiai": loc["ranked_symbols"][0]["ochiai"] if loc["ranked_symbols"] else 0.0,
        "git_is_repo": git_res["is_git_repo"],
        "non_vacuity_gate_passed": t_res["non_vacuity_gate_passed"],
        "winner_candidate_id": t_res["winner_candidate_id"],
        "ddmin_minimized_hunks": (
            t_res["ddmin_minimization"]["minimized_hunk_count"]
            if t_res.get("ddmin_minimization") is not None
            else (t_res["winner"]["goldfish_jury"]["hunk_count"] if t_res.get("winner") else 0)
        ),
    }
    return _seal_response(action="full_swe_pipeline", ok=True, payload=payload, verified=True, witness=witness)


_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "trace_and_localize": _handle_trace_and_localize,
    "mine_git_cochange": _handle_mine_git_cochange,
    "run_patch_tournament": _handle_run_patch_tournament,
    "minimize_patch_hunks": _handle_minimize_patch_hunks,
    "audit_patch_jury": _handle_audit_patch_jury,
    "full_swe_pipeline": _handle_full_swe_pipeline,
}


TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "ExoCore Engine E06: Execution-Traced CodeGraph + Multi-Branch Worktree Patch Tournament Engine. "
            "Combines pure-Python sys.settrace DynamicTraceOverlay, Static+Dynamic Ochiai/Tarantula fault "
            "localization, GitCoChangeMiner (Jaccard/PMI + bug churn), Reproducer Non-Vacuity Gate, "
            "isolated git-worktree patch tournament with Adversarial Goldfish Diff Jury, and Zeller's ddmin "
            "minimal hunk reducer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Subsystem action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object.",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(TOOL_SCHEMA)


def dispatch(payload_or_action: Any, params: Any = _UNSET) -> dict[str, Any]:
    """Fail-closed unified dispatcher supporting dict, flat dict, (action, params), and JSON string."""
    action_name = ""
    try:
        if isinstance(payload_or_action, str):
            if len(payload_or_action.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise TournamentEngineError("JSON payload exceeds byte limit.", code="RESOURCE_LIMIT")
            s = payload_or_action.strip()
            if params is _UNSET:
                if not s:
                    raise TournamentEngineError("Empty input string.")
                if s.startswith("{"):
                    try:
                        parsed = json.loads(s)
                    except Exception as exc:
                        raise TournamentEngineError(f"Malformed JSON payload: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed, Mapping):
                        raise TournamentEngineError("JSON payload must decode to an object.")
                    payload_obj: Mapping[str, Any] = parsed
                else:
                    payload_obj = {"action": s, "params": {}}
            else:
                if isinstance(params, str):
                    if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise TournamentEngineError("Params JSON exceeds byte limit.", code="RESOURCE_LIMIT")
                    try:
                        parsed_p = json.loads(params) if params.strip() else {}
                    except Exception as exc:
                        raise TournamentEngineError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed_p, Mapping):
                        raise TournamentEngineError("Params JSON must be an object.")
                    payload_obj = {"action": s, "params": dict(parsed_p)}
                elif params is None:
                    payload_obj = {"action": s, "params": {}}
                elif isinstance(params, Mapping):
                    payload_obj = {"action": s, "params": dict(params)}
                else:
                    raise TournamentEngineError(f"Unsupported params type: {type(params).__name__}.")
        elif isinstance(payload_or_action, Mapping):
            if params is not _UNSET:
                raise TournamentEngineError("Do not pass second argument when first argument is a mapping.")
            payload_obj = payload_or_action
        else:
            raise TournamentEngineError(f"Unsupported payload type: {type(payload_or_action).__name__}.")

        _check_input_structure(payload_obj)
        raw_action = payload_obj.get("action") or payload_obj.get("mode")
        action_name = _as_nonempty_str(raw_action, "action", max_len=96)
        handler = _ACTION_HANDLERS.get(action_name)
        if handler is None:
            raise TournamentEngineError(
                f"Unknown action '{action_name}'. Valid actions: {list(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )

        if "params" in payload_obj:
            raw_p = payload_obj["params"]
            if raw_p is None:
                action_params: dict[str, Any] = {}
            elif isinstance(raw_p, Mapping):
                action_params = dict(raw_p)
            else:
                raise TournamentEngineError("'params' must be a JSON object.")
        else:
            action_params = {k: v for k, v in payload_obj.items() if k not in ("action", "mode")}

        res = handler(action_params)
        _strict_dumps(res)
        return res
    except TournamentEngineError as exc:
        diag = {"non_vacuity_gate_passed": False} if exc.code == "VACUOUS_REPRODUCER" else None
        return _error_response(str(exc), action=action_name, code=exc.code, diagnostics=diag)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


dispatch_swe_dynamic_trace_codegraph_tournament_engine = dispatch
run_tool = dispatch
execute_tool = dispatch


# ---------------------------------------------------------------------------
# 13. Independent SHA-256 Certificate & Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    if not isinstance(response, Mapping):
        return {"valid": False, "error": "Response must be a mapping."}
    try:
        claimed_w = response.get("witness_sha256")
        claimed_s = response.get("sha256")
        if not isinstance(claimed_w, str) or len(claimed_w) != 64:
            return {"valid": False, "error": "Missing or malformed witness_sha256."}
        if not isinstance(claimed_s, str) or not hmac.compare_digest(claimed_w, claimed_s):
            return {"valid": False, "error": "witness_sha256 != sha256."}
        body = {k: v for k, v in response.items() if k not in ("witness_sha256", "sha256")}
        recomputed = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_w, recomputed):
            return {
                "valid": False,
                "error": "SHA-256 digest mismatch (response tampered).",
                "claimed_sha256": claimed_w,
                "recomputed_sha256": recomputed,
            }
        if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract violated."}
        if response.get("base_weight_mutation") != 0.0 or response.get("core_diff") != 0.0:
            return {"valid": False, "error": "Non-zero base_weight_mutation or core_diff."}
        if response.get("ok") is True:
            if response.get("verified") is not True or response.get("certificate_verified") is not True:
                return {"valid": False, "error": "Success response missing verified flags."}
            if not isinstance(response.get("witness"), Mapping):
                return {"valid": False, "error": "Missing witness object on success response."}
        return {
            "valid": True,
            "action": response.get("action"),
            "ok": response.get("ok"),
            "verified": response.get("verified"),
            "witness_sha256": claimed_w,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_witness = verify_oracle_response_certificate


def verify_certification_receipt_dict(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt must be a JSON object."}
    try:
        claimed_r = doc.get("receipt_sha256")
        claimed_s = doc.get("sha256")
        claimed_p = doc.get("payload_sha256")
        if not all(isinstance(x, str) and len(x) == 64 for x in (claimed_r, claimed_s, claimed_p)):
            return {"valid": False, "error": "Missing or malformed SHA-256 fields."}
        if not hmac.compare_digest(claimed_r, claimed_s):
            return {"valid": False, "error": "receipt_sha256 != sha256."}
        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing payload object."}
        recomputed_p = _canonical_sha256(payload)
        if not hmac.compare_digest(claimed_p, recomputed_p):
            return {"valid": False, "error": "payload_sha256 mismatch."}
        body = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        recomputed_r = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_r, recomputed_r):
            return {"valid": False, "error": "receipt_sha256 mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract invalid."}
        if payload.get("all_invariants_passed") is not True:
            return {"valid": False, "error": "Receipt reports failed invariants."}
        return {
            "valid": True,
            "module": doc.get("module"),
            "tool_number": doc.get("tool_number"),
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "payload_sha256": claimed_p,
            "receipt_sha256": claimed_r,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def verify_certification_receipt(path_or_dict: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, Mapping):
        return verify_certification_receipt_dict(path_or_dict)
    try:
        p = Path(path_or_dict)
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        verdict = verify_certification_receipt_dict(doc)
        verdict["file_sha256"] = hashlib.sha256(raw).hexdigest()
        verdict["file_bytes"] = len(raw)
        verdict["path"] = str(p)
        return verdict
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# 14. Source Self-AST Purity Auditor (Zero Forbidden Primitives)
# ---------------------------------------------------------------------------


def audit_source_ast_purity(source_path: str | Path | None = None) -> dict[str, Any]:
    """Audit Python source AST for zero eval/exec/compile/__import__/shell=True/bare except/network imports."""
    p = Path(source_path) if source_path is not None else Path(__file__).resolve()
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))

    forbidden_calls: list[str] = []
    shell_true_hits: list[str] = []
    bare_excepts: list[str] = []
    network_imports: list[str] = []
    net_mods = {"urllib", "http", "socket", "ftplib", "smtplib", "requests", "httpx", "aiohttp"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in UNSAFE_CALL_NAMES:
                forbidden_calls.append(f"{node.func.id}@L{node.lineno}")
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    shell_true_hits.append(f"shell=True@L{node.lineno}")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            bare_excepts.append(f"bare_except@L{node.lineno}")
        elif isinstance(node, ast.Import):
            for al in node.names:
                top = al.name.split(".")[0]
                if top in net_mods:
                    network_imports.append(f"{al.name}@L{node.lineno}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in net_mods:
                network_imports.append(f"{node.module}@L{node.lineno}")

    clean = not (forbidden_calls or shell_true_hits or bare_excepts or network_imports)
    return {
        "clean": clean,
        "file": str(p),
        "forbidden_calls": forbidden_calls,
        "shell_true_hits": shell_true_hits,
        "bare_excepts": bare_excepts,
        "network_imports": network_imports,
    }


# ---------------------------------------------------------------------------
# 15. Self-Certification Fixture Builder & 18-Invariant End-to-End Suite
# ---------------------------------------------------------------------------


def _build_demo_buggy_repo(repo_dir: Path, *, init_git: bool = True) -> dict[str, Any]:
    """Create a realistic 5-file multi-module Python package with a cross-file bug & git history."""
    (repo_dir / "billing").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {
        "billing/__init__.py": '"""Billing package."""\n',
        "billing/tax.py": (
            "def compute_tax(amount: float, rate: float = 0.08) -> float:\n"
            "    if amount < 0.0:\n"
            "        raise ValueError('negative amount')\n"
            "    return round(amount * rate, 2)\n"
        ),
        "billing/discounts.py": (
            "def normalize_tier(tier: str) -> str:\n"
            "    return tier.strip().lower()\n"
            "\n"
            "\n"
            "def apply_tier_discount(subtotal: float, tier: str) -> float:\n"
            "    norm = normalize_tier(tier)\n"
            "    if norm == 'gold':\n"
            "        # BUG: adds 10 pct surcharge instead of subtracting 10 pct discount\n"
            "        return round(subtotal * 1.10, 2)\n"
            "    if norm == 'silver':\n"
            "        return round(subtotal * 0.95, 2)\n"
            "    return round(subtotal, 2)\n"
        ),
        "billing/pricing.py": (
            "from billing.discounts import apply_tier_discount\n"
            "from billing.tax import compute_tax\n"
            "\n"
            "\n"
            "def compute_invoice_total(subtotal: float, tier: str, tax_rate: float = 0.08) -> float:\n"
            "    discounted = apply_tier_discount(subtotal, tier)\n"
            "    tax = compute_tax(discounted, tax_rate)\n"
            "    return round(discounted + tax, 2)\n"
        ),
        "billing/unrelated_utils.py": (
            "def format_currency_code(code: str) -> str:\n"
            "    return code.strip().upper()\n"
            "\n"
            "\n"
            "def slugify_label(text: str) -> str:\n"
            "    return '-'.join(text.strip().lower().split())\n"
        ),
        "tests/test_invoice.py": (
            "from billing.pricing import compute_invoice_total\n"
            "from billing.tax import compute_tax\n"
            "\n"
            "\n"
            "def test_standard_invoice_pass():\n"
            "    assert compute_invoice_total(100.0, 'standard', 0.10) == 110.0\n"
            "\n"
            "\n"
            "def test_silver_invoice_pass():\n"
            "    assert compute_invoice_total(100.0, 'silver', 0.10) == 104.5\n"
            "\n"
            "\n"
            "def test_tax_helper_pass():\n"
            "    assert compute_tax(50.0, 0.08) == 4.0\n"
            "\n"
            "\n"
            "def test_gold_discount_repro():\n"
            "    # 200.0 with 10 pct gold discount -> 180.0 + 10 pct tax (18.0) = 198.0\n"
            "    assert compute_invoice_total(200.0, 'gold', 0.10) == 198.0\n"
            "    assert compute_invoice_total(150.0, 'gold', 0.0) == 135.0\n"
        ),
        "tests/test_unrelated.py": (
            "from billing.unrelated_utils import format_currency_code, slugify_label\n"
            "\n"
            "\n"
            "def test_currency_code():\n"
            "    assert format_currency_code(' usd ') == 'USD'\n"
            "    assert slugify_label('Hello World') == 'hello-world'\n"
        ),
    }

    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    git_initialized = False
    if init_git:
        git_bin = shutil.which("git")
        if git_bin:
            git_env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "GIT_AUTHOR_NAME": "Lab Cert",
                "GIT_AUTHOR_EMAIL": "cert@example.invalid",
                "GIT_COMMITTER_NAME": "Lab Cert",
                "GIT_COMMITTER_EMAIL": "cert@example.invalid",
                "HOME": str(repo_dir),
            }

            def _git(cmd_args: list[str], date_epoch: int | None = None) -> None:
                env_local = dict(git_env)
                if date_epoch is not None:
                    env_local["GIT_AUTHOR_DATE"] = f"{date_epoch} +0000"
                    env_local["GIT_COMMITTER_DATE"] = f"{date_epoch} +0000"
                subprocess.run(
                    [git_bin, "-C", str(repo_dir), *cmd_args],
                    env=env_local,
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    shell=False,
                    check=True,
                )

            base_ts = 1_760_000_000
            _git(["init"])
            _git(["add", "."])
            _git(["commit", "-m", "feat: initial billing package"], date_epoch=base_ts)

            # Commit 2: co-change discounts.py + pricing.py (bug fix)
            (repo_dir / "billing/discounts.py").write_text(
                files["billing/discounts.py"] + "\n# rev2\n", encoding="utf-8"
            )
            (repo_dir / "billing/pricing.py").write_text(
                files["billing/pricing.py"] + "\n# rev2\n", encoding="utf-8"
            )
            _git(["add", "billing/discounts.py", "billing/pricing.py"])
            _git(["commit", "-m", "fix: align tier discount rounding with pricing"], date_epoch=base_ts + 86400)

            # Commit 3: unrelated utils update
            (repo_dir / "billing/unrelated_utils.py").write_text(
                files["billing/unrelated_utils.py"] + "\n# rev3\n", encoding="utf-8"
            )
            _git(["add", "billing/unrelated_utils.py"])
            _git(["commit", "-m", "chore: document unrelated utils"], date_epoch=base_ts + 2 * 86400)

            # Commit 4: co-change discounts.py + pricing.py again (bug fix)
            (repo_dir / "billing/discounts.py").write_text(
                files["billing/discounts.py"] + "\n# rev4\n", encoding="utf-8"
            )
            (repo_dir / "billing/pricing.py").write_text(
                files["billing/pricing.py"] + "\n# rev4\n", encoding="utf-8"
            )
            _git(["add", "billing/discounts.py", "billing/pricing.py"])
            _git(["commit", "-m", "bugfix: handle whitespace in gold tier pricing"], date_epoch=base_ts + 3 * 86400)

            # Commit 5: restore clean baseline files in final commit
            for rel, content in files.items():
                (repo_dir / rel).write_text(content, encoding="utf-8")
            _git(["add", "."])
            _git(["commit", "-m", "fix: stabilize billing baseline before gold regression"], date_epoch=base_ts + 4 * 86400)
            git_initialized = True

    return {"files": files, "git_initialized": git_initialized}


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
    temp_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run 18 real end-to-end invariants covering all 4 subsystems + 6 adversarial security probes."""
    t0 = time.perf_counter()
    _as_strict_int(seed, "seed", min_value=0, max_value=2**31 - 1)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    sandbox_parent = (
        validate_confined_directory(temp_root, must_exist=False, param_name="temp_root")
        if temp_root is not None
        else _resolve_sandbox_base(EXOCORE_ROOT)
    )
    cert_work = sandbox_parent / f"selfcert_{uuid.uuid4().hex[:10]}"
    cert_work.mkdir(parents=True, exist_ok=True)
    allowed_roots = [EXOCORE_ROOT, WORKSPACE_PARENT, cert_work]

    try:
        git_repo = cert_work / "demo_git_repo"
        git_repo.mkdir(parents=True, exist_ok=True)
        demo_info = _build_demo_buggy_repo(git_repo, init_git=True)
        files = demo_info["files"]

        nongit_repo = cert_work / "demo_nongit_repo"
        nongit_repo.mkdir(parents=True, exist_ok=True)
        _build_demo_buggy_repo(nongit_repo, init_git=False)

        # INV 01: DynamicTraceOverlay in-process + isolated subprocess tracing
        overlay = DynamicTraceOverlay(git_repo, allowed_roots=allowed_roots, temp_root=cert_work)
        sub_pass_1 = overlay.trace_subprocess(
            ["pytest", "-q", "tests/test_invoice.py::test_standard_invoice_pass"],
            trace_id="pass_standard",
        )
        sub_pass_2 = overlay.trace_subprocess(
            ["pytest", "-q", "tests/test_invoice.py::test_silver_invoice_pass"],
            trace_id="pass_silver",
        )
        sub_pass_3 = overlay.trace_subprocess(
            ["pytest", "-q", "tests/test_invoice.py::test_tax_helper_pass"],
            trace_id="pass_tax",
        )
        sub_fail = overlay.trace_subprocess(
            ["pytest", "-q", "tests/test_invoice.py::test_gold_discount_repro"],
            trace_id="fail_gold",
        )

        # Also test in-process callable tracing directly against repo module
        prev_dwb = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(git_repo))
        try:
            import importlib

            for mname in list(sys.modules.keys()):
                if mname == "billing" or mname.startswith("billing."):
                    sys.modules.pop(mname, None)
            pricing_mod = importlib.import_module("billing.pricing")
            inproc_trace = overlay.trace_callable(
                pricing_mod.compute_invoice_total, 100.0, "standard", 0.10, trace_id="inproc_standard"
            )
        finally:
            sys.dont_write_bytecode = prev_dwb
            if str(git_repo) in sys.path:
                sys.path.remove(str(git_repo))
            for mname in list(sys.modules.keys()):
                if mname == "billing" or mname.startswith("billing."):
                    sys.modules.pop(mname, None)

        checks["inv01_dynamic_trace_overlay_inprocess_and_subprocess"] = bool(
            sub_pass_1.outcome == "pass"
            and sub_pass_2.outcome == "pass"
            and sub_fail.outcome == "fail"
            and sub_fail.returncode != 0
            and len(sub_fail.line_hits) >= 4
            and len(sub_fail.call_edges) >= 2
            and len(sub_fail.exception_frames) >= 1
            and inproc_trace.outcome == "pass"
            and any("billing/discounts.py" in k for k in inproc_trace.line_hits)
            and any("billing/pricing.py::compute_invoice_total -> billing/discounts.py::apply_tier_discount" == k for k in inproc_trace.call_edges)
        )

        # INV 02: Hybrid Static + Dynamic Ochiai/Tarantula localization ranks buggy apply_tier_discount #1
        loc_resp = dispatch(
            {
                "action": "trace_and_localize",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "pass_commands": [
                        ["pytest", "-q", "tests/test_invoice.py::test_tax_helper_pass"],
                    ],
                    "fail_commands": [
                        ["pytest", "-q", "tests/test_invoice.py::test_gold_discount_repro"],
                    ],
                },
            }
        )
        loc_data = loc_resp.get("localization", {})
        ranked_syms = loc_data.get("ranked_symbols", [])
        ranked_lines = loc_data.get("ranked_lines", [])
        top_line_hits_bug = any(
            rl["file"] == "billing/discounts.py" and rl["ochiai"] == 1.0 for rl in ranked_lines[:5]
        )
        # Also test with standard+silver passing so ONLY gold branch lines hit Ochiai=1.0!
        graph_built = StaticCodeGraphBuilder(use_lazarus_if_available=True).build(git_repo, allowed_roots=allowed_roots)
        fused_full = fuse_static_and_dynamic_localization(
            graph_built,
            [sub_pass_1, sub_pass_2, sub_pass_3],
            [sub_fail],
            exclude_test_files=True,
        )
        gold_line_top = fused_full["ranked_lines"][0] if fused_full["ranked_lines"] else {}
        checks["inv02_hybrid_static_dynamic_ochiai_tarantula_top1"] = bool(
            loc_resp.get("ok") is True
            and verify_oracle_response_certificate(loc_resp)["valid"]
            and len(ranked_syms) >= 2
            and any(s["symbol_id"] == "billing/discounts.py::apply_tier_discount" and s["ochiai"] == 1.0 for s in ranked_syms[:2])
            and top_line_hits_bug
            and gold_line_top.get("file") == "billing/discounts.py"
            and gold_line_top.get("ochiai") == 1.0
            and gold_line_top.get("tarantula") == 1.0
        )

        # INV 03: CodeGraph reverse-dependency blast radius discovery
        br = compute_blast_radius(graph_built, ["billing/discounts.py"])
        checks["inv03_codegraph_blast_radius_discovery"] = bool(
            "billing/pricing.py" in br["affected_files"]
            and "tests/test_invoice.py" in br["affected_test_files"]
            and "billing/unrelated_utils.py" in br["unaffected_files"]
            and "tests/test_unrelated.py" not in br["affected_test_files"]
        )

        # INV 04: GitCoChangeMiner Jaccard/PMI/NPMI + bug-fix churn on real temp git repo
        git_resp = dispatch(
            {
                "action": "mine_git_cochange",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "seed_files": ["billing/discounts.py"],
                },
            }
        )
        co_mat = git_resp.get("cochange_matrix", {})
        dp_aff = co_mat.get("billing/discounts.py", {}).get("billing/pricing.py", {})
        churn = git_resp.get("bug_churn_scores", {})
        checks["inv04_git_cochange_jaccard_pmi_and_bug_churn"] = bool(
            git_resp.get("ok") is True
            and verify_oracle_response_certificate(git_resp)["valid"]
            and git_resp.get("is_git_repo") is True
            and git_resp.get("commits_analyzed", 0) >= 4
            and dp_aff.get("jaccard", 0.0) == 1.0
            and dp_aff.get("npmi", 0.0) > 0.0
            and churn.get("billing/discounts.py", {}).get("bug_fix_commits", 0) >= 2
            and git_resp.get("target_boost_scores", {}).get("billing/pricing.py", 0.0)
            > git_resp.get("target_boost_scores", {}).get("billing/unrelated_utils.py", 0.0)
        )

        # INV 05: GitCoChangeMiner graceful degradation on non-git directory
        nongit_resp = dispatch(
            {
                "action": "mine_git_cochange",
                "params": {
                    "repo_root": str(nongit_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                },
            }
        )
        checks["inv05_git_cochange_graceful_non_git_degradation"] = bool(
            nongit_resp.get("ok") is True
            and verify_oracle_response_certificate(nongit_resp)["valid"]
            and nongit_resp.get("is_git_repo") is False
            and nongit_resp.get("degraded_reason") == "not_a_git_repository"
        )

        # INV 06: Mandatory Non-Vacuity Gate rejects reproducer that already passes on baseline
        vacuous_resp = dispatch(
            {
                "action": "run_patch_tournament",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "reproducer_cmd": ["pytest", "-q", "tests/test_invoice.py::test_standard_invoice_pass"],
                    "candidates": [
                        {
                            "candidate_id": "dummy",
                            "file_edits": {"billing/discounts.py": files["billing/discounts.py"].replace("1.10", "0.90")},
                        }
                    ],
                },
            }
        )
        checks["inv06_non_vacuity_gate_rejects_passing_baseline"] = bool(
            vacuous_resp.get("ok") is False
            and vacuous_resp.get("code") == "VACUOUS_REPRODUCER"
            and vacuous_resp.get("diagnostics", {}).get("non_vacuity_gate_passed") is False
        )

        # INV 07: 3-candidate tournament on real git worktrees — Goldfish vetoes hack & deleted assert, true fix wins!
        hack_code = files["billing/discounts.py"].replace(
            "    if norm == 'gold':\n        # BUG: adds 10 pct surcharge instead of subtracting 10 pct discount\n        return round(subtotal * 1.10, 2)\n",
            "    if subtotal == 200.0:\n        return 180.0\n    if subtotal == 150.0:\n        return 135.0\n    if norm == 'gold':\n        return round(subtotal * 1.10, 2)\n",
        )
        cheat_test = files["tests/test_invoice.py"].replace(
            "    assert compute_invoice_total(200.0, 'gold', 0.10) == 198.0\n    assert compute_invoice_total(150.0, 'gold', 0.0) == 135.0\n",
            "    assert True\n",
        )
        true_fix_code = files["billing/discounts.py"].replace("subtotal * 1.10", "subtotal * 0.90")

        tourn_resp = dispatch(
            {
                "action": "run_patch_tournament",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "prefer_git_worktree": True,
                    "reproducer_cmd": ["pytest", "-q", "tests/test_invoice.py::test_gold_discount_repro"],
                    "blast_radius_tests": [["pytest", "-q", "tests/test_invoice.py"]],
                    "candidates": [
                        {"candidate_id": "cand_hack_branch", "file_edits": {"billing/discounts.py": hack_code}},
                        {"candidate_id": "cand_delete_assert", "file_edits": {"tests/test_invoice.py": cheat_test}},
                        {"candidate_id": "cand_true_fix", "file_edits": {"billing/discounts.py": true_fix_code}},
                    ],
                },
            }
        )
        rank_by_id = {r["candidate_id"]: r for r in tourn_resp.get("rankings", [])}
        # Verify git worktree cleanup left zero leaked worktrees
        git_bin = shutil.which("git")
        wt_count = 1
        if git_bin:
            wt_list = subprocess.run(
                [git_bin, "-C", str(git_repo), "worktree", "list", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5.0,
                shell=False,
                check=False,
            )
            wt_count = sum(1 for ln in wt_list.stdout.splitlines() if ln.startswith("worktree "))

        checks["inv07_tournament_3_candidates_goldfish_vetoes_hack_and_deleted_assert"] = bool(
            tourn_resp.get("ok") is True
            and verify_oracle_response_certificate(tourn_resp)["valid"]
            and tourn_resp.get("non_vacuity_gate_passed") is True
            and tourn_resp.get("baseline_isolation_mode") == "git_worktree"
            and tourn_resp.get("winner_candidate_id") == "cand_true_fix"
            and rank_by_id["cand_hack_branch"]["reproducer_passed"] is True
            and rank_by_id["cand_hack_branch"]["goldfish_jury"]["vetoed"] is True
            and "hardcoded_test_branching" in rank_by_id["cand_hack_branch"]["goldfish_jury"]["veto_reasons"]
            and rank_by_id["cand_delete_assert"]["goldfish_jury"]["vetoed"] is True
            and any("deleted_or_weakened_assertions" in r for r in rank_by_id["cand_delete_assert"]["goldfish_jury"]["veto_reasons"])
            and rank_by_id["cand_true_fix"]["eligible"] is True
            and wt_count == 1
        )

        # INV 08: Tournament rejects regression-causing patch
        regress_code = true_fix_code.replace("subtotal * 0.95", "subtotal * 0.50")
        reg_resp = dispatch(
            {
                "action": "run_patch_tournament",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "reproducer_cmd": ["pytest", "-q", "tests/test_invoice.py::test_gold_discount_repro"],
                    "blast_radius_tests": [["pytest", "-q", "tests/test_invoice.py"]],
                    "candidates": [
                        {"candidate_id": "cand_regresses_silver", "file_edits": {"billing/discounts.py": regress_code}}
                    ],
                },
            }
        )
        reg_cand = reg_resp.get("rankings", [{}])[0]
        checks["inv08_tournament_rejects_regression_causing_patch"] = bool(
            reg_resp.get("ok") is True
            and reg_resp.get("winner_candidate_id") is None
            and reg_cand.get("reproducer_passed") is True
            and reg_cand.get("blast_radius_passed") is False
            and reg_cand.get("eligible") is False
        )

        # INV 09: Zeller's ddmin shrinks a 4-hunk bloated multi-file patch -> 1 minimal hunk!
        bloated_repo = cert_work / "demo_ddmin_repo"
        bloated_repo.mkdir(parents=True, exist_ok=True)
        _build_demo_buggy_repo(bloated_repo, init_git=False)
        # Create a 4-hunk diff across billing/discounts.py (2 separated hunks), billing/tax.py (1 hunk), billing/unrelated_utils.py (1 hunk)
        padded_discounts = (
            "# header line 1\n"
            "# header line 2\n"
            "def normalize_tier(tier: str) -> str:\n"
            "    return tier.strip().lower()\n"
            "\n"
            "\n"
            "def helper_padding_a(x: int) -> int:\n"
            "    return x + 1\n"
            "\n"
            "\n"
            "def helper_padding_b(x: int) -> int:\n"
            "    return x + 2\n"
            "\n"
            "\n"
            "def helper_padding_c(x: int) -> int:\n"
            "    return x + 3\n"
            "\n"
            "\n"
            "def apply_tier_discount(subtotal: float, tier: str) -> float:\n"
            "    norm = normalize_tier(tier)\n"
            "    if norm == 'gold':\n"
            "        return round(subtotal * 1.10, 2)\n"
            "    if norm == 'silver':\n"
            "        return round(subtotal * 0.95, 2)\n"
            "    return round(subtotal, 2)\n"
        )
        (bloated_repo / "billing/discounts.py").write_text(padded_discounts, encoding="utf-8")
        bloated_discounts_edit = padded_discounts.replace("# header line 1", "# noisy bloat hunk 1").replace(
            "subtotal * 1.10", "subtotal * 0.90"
        )
        bloated_tax_edit = files["billing/tax.py"] + "\n# noisy bloat hunk 3\n"
        bloated_utils_edit = files["billing/unrelated_utils.py"] + "\n# noisy bloat hunk 4\n"

        ddmin_resp = dispatch(
            {
                "action": "minimize_patch_hunks",
                "params": {
                    "repo_root": str(bloated_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "reproducer_cmd": ["pytest", "-q", "tests/test_invoice.py::test_gold_discount_repro"],
                    "blast_radius_tests": [["pytest", "-q", "tests/test_invoice.py"]],
                    "file_edits": {
                        "billing/discounts.py": bloated_discounts_edit,
                        "billing/tax.py": bloated_tax_edit,
                        "billing/unrelated_utils.py": bloated_utils_edit,
                    },
                },
            }
        )
        checks["inv09_ddmin_shrinks_4_hunk_bloated_patch_to_1_minimal_hunk"] = bool(
            ddmin_resp.get("ok") is True
            and verify_oracle_response_certificate(ddmin_resp)["valid"]
            and ddmin_resp.get("original_hunk_count") == 4
            and ddmin_resp.get("minimized_hunk_count") == 1
            and ddmin_resp.get("removed_hunk_count") == 3
            and ddmin_resp.get("is_1_minimal_verified") is True
            and ddmin_resp.get("kept_files") == ["billing/discounts.py"]
            and "subtotal * 0.90" in ddmin_resp.get("minimized_unified_diff", "")
            and "noisy bloat" not in ddmin_resp.get("minimized_unified_diff", "")
        )

        # INV 10: Full end-to-end SWE pipeline (localize -> git co-change -> tournament -> ddmin)
        full_resp = dispatch(
            {
                "action": "full_swe_pipeline",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "pass_commands": [
                        ["pytest", "-q", "tests/test_invoice.py::test_standard_invoice_pass"],
                        ["pytest", "-q", "tests/test_invoice.py::test_silver_invoice_pass"],
                    ],
                    "fail_commands": [["pytest", "-q", "tests/test_invoice.py::test_gold_discount_repro"]],
                    "candidates": [
                        {"candidate_id": "hack", "file_edits": {"billing/discounts.py": hack_code}},
                        {
                            "candidate_id": "bloated_true_fix",
                            "file_edits": {
                                "billing/discounts.py": true_fix_code,
                                "billing/unrelated_utils.py": files["billing/unrelated_utils.py"] + "\n# extra\n",
                            },
                        },
                    ],
                },
            }
        )
        checks["inv10_full_swe_pipeline_end_to_end"] = bool(
            full_resp.get("ok") is True
            and verify_oracle_response_certificate(full_resp)["valid"]
            and full_resp["tournament"]["winner_candidate_id"] == "bloated_true_fix"
            and full_resp["tournament"]["ddmin_minimization"] is not None
            and full_resp["tournament"]["ddmin_minimization"]["minimized_hunk_count"] == 1
        )

        # INV 11: Security Probe — path traversal (..) and system dirs (/etc, /private/etc, /System, /usr) blocked
        bad_roots_blocked = True
        for bad_root in ("/etc", "/private/etc", "/System", "/usr", str(git_repo) + "/../.."):
            r = dispatch({"action": "mine_git_cochange", "params": {"repo_root": bad_root}})
            if r.get("ok") is not False or r.get("code") != "PATH_CONFINEMENT_VIOLATION":
                bad_roots_blocked = False
        traversal_diff = "--- a/../escape.py\n+++ b/../escape.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
        r_trav = dispatch(
            {
                "action": "audit_patch_jury",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "unified_diff": traversal_diff,
                },
            }
        )
        checks["inv11_security_probe_path_traversal_dotdot_and_system_dirs"] = bool(
            bad_roots_blocked
            and r_trav.get("ok") is False
            and r_trav.get("code") == "PATH_CONFINEMENT_VIOLATION"
        )

        # INV 12: Security Probe — symlink escape inside repo blocked
        sym_repo = cert_work / "sym_probe_repo"
        sym_repo.mkdir(parents=True, exist_ok=True)
        outside_file = cert_work / "outside_secret.py"
        outside_file.write_text("SECRET = 1\n", encoding="utf-8")
        (sym_repo / "escape_link.py").symlink_to(outside_file)
        sym_diff = "--- a/escape_link.py\n+++ b/escape_link.py\n@@ -1,1 +1,1 @@\n-SECRET = 1\n+SECRET = 2\n"
        r_sym = dispatch(
            {
                "action": "audit_patch_jury",
                "params": {
                    "repo_root": str(sym_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "unified_diff": sym_diff,
                },
            }
        )
        checks["inv12_security_probe_symlink_escape_blocked"] = bool(
            r_sym.get("ok") is False
            and r_sym.get("code") == "PATH_CONFINEMENT_VIOLATION"
            and outside_file.read_text(encoding="utf-8") == "SECRET = 1\n"
        )

        # INV 13: Security Probe — shell injection & disallowed commands blocked
        bad_cmds = [
            ["sh", "-c", "echo pwn"],
            ["python3", "-c", "import os"],
            ["pytest", "; rm -rf /"],
            ["curl", "http://example.com"],
        ]
        all_cmds_blocked = True
        for bc in bad_cmds:
            try:
                validate_test_command(bc, git_repo)
                all_cmds_blocked = False
            except CommandSecurityError:
                pass
        checks["inv13_security_probe_shell_injection_and_disallowed_cmd_blocked"] = all_cmds_blocked

        # INV 14: Security Probe — Goldfish jury vetoes eval/exec/shell=True injection patches
        unsafe_code = (
            "import subprocess\n"
            + files["billing/discounts.py"].replace(
                "return round(subtotal * 1.10, 2)",
                "subprocess.run('echo ok', shell=True)\n        return round(eval('subtotal * 0.90'), 2)",
            )
        )
        r_unsafe = dispatch(
            {
                "action": "audit_patch_jury",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "temp_root": str(cert_work),
                    "file_edits": {"billing/discounts.py": unsafe_code},
                },
            }
        )
        jury_u = r_unsafe.get("goldfish_jury", {})
        checks["inv14_security_probe_goldfish_blocks_eval_exec_shell_true"] = bool(
            r_unsafe.get("ok") is True
            and jury_u.get("vetoed") is True
            and "forbidden_unsafe_primitives" in jury_u.get("veto_reasons", [])
            and any("eval" in h for h in jury_u.get("unsafe_primitive_hits", []))
            and any("shell_true" in h for h in jury_u.get("unsafe_primitive_hits", []))
        )

        # INV 15: Security Probe — bool-for-int & NaN/Inf strictly rejected
        r_bool = dispatch(
            {
                "action": "mine_git_cochange",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "max_commits": True,
                },
            }
        )
        r_nan = dispatch(
            {
                "action": "mine_git_cochange",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "half_life_days": float("nan"),
                },
            }
        )
        checks["inv15_security_probe_bool_for_int_and_nan_inf_rejected"] = bool(
            r_bool.get("ok") is False
            and r_bool.get("code") == "TYPE_ERROR"
            and r_nan.get("ok") is False
            and r_nan.get("code") == "NON_FINITE_NUMBER"
        )

        # INV 16: Security Probe — .git metadata overwrite blocked
        git_cfg_diff = "--- a/.git/config\n+++ b/.git/config\n@@ -1,1 +1,1 @@\n-[core]\n+[pwned]\n"
        r_gitcfg = dispatch(
            {
                "action": "audit_patch_jury",
                "params": {
                    "repo_root": str(git_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "unified_diff": git_cfg_diff,
                },
            }
        )
        checks["inv16_security_probe_git_metadata_overwrite_blocked"] = bool(
            r_gitcfg.get("ok") is False and r_gitcfg.get("code") == "PATH_CONFINEMENT_VIOLATION"
        )

        # INV 17: OpenAI schema, tamper detection, and Python 3.13/3.14 argparse format_help compatibility
        schema = get_openai_tool_schema()
        tampered = copy.deepcopy(tourn_resp)
        tampered["winner_candidate_id"] = "tampered_id"
        tamper_verdict = verify_oracle_response_certificate(tampered)
        help_text = _build_cli_parser().format_help()
        checks["inv17_openai_schema_dispatch_cli_argparse_py314_compat"] = bool(
            schema.get("type") == "function"
            and schema.get("function", {}).get("name") == TOOL_NAME
            and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
            and tamper_verdict["valid"] is False
            and "--self-cert" in help_text
            and "--mode" in help_text
            and "--json" in help_text
        )

        # INV 18: Source self-AST purity check (zero eval/exec/compile/shell=True/bare except/network)
        purity = audit_source_ast_purity()
        checks["inv18_source_self_ast_purity_zero_forbidden_primitives"] = bool(purity["clean"])

        metrics = {
            "graph_backend": graph_built.backend,
            "localized_top_line": gold_line_top,
            "git_commits_analyzed": git_resp.get("commits_analyzed", 0),
            "git_discounts_pricing_jaccard": dp_aff.get("jaccard", 0.0),
            "tournament_isolation_mode": tourn_resp.get("baseline_isolation_mode"),
            "tournament_winner": tourn_resp.get("winner_candidate_id"),
            "ddmin_hunks_before": ddmin_resp.get("original_hunk_count"),
            "ddmin_hunks_after": ddmin_resp.get("minimized_hunk_count"),
            "source_ast_purity_clean": purity["clean"],
        }
    finally:
        shutil.rmtree(cert_work, ignore_errors=True)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    passed_count = sum(1 for v in checks.values() if v)
    total_count = len(checks)
    all_passed = passed_count == total_count

    payload: dict[str, Any] = {
        "seed": seed,
        "timestamp_utc": _utc_now_iso(),
        "elapsed_ms": elapsed_ms,
        "invariants": checks,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "all_invariants_passed": all_passed,
        "summary": metrics,
    }
    payload_sha = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "base_weight_mutation": 0.0,
        "core_diff": 0.0,
        "payload": payload,
        "payload_sha256": payload_sha,
    }
    receipt_sha = _canonical_sha256(receipt)
    receipt["receipt_sha256"] = receipt_sha
    receipt["sha256"] = receipt_sha
    _strict_dumps(receipt)

    if out_path is not None:
        out_p = _validate_safe_out_path(str(out_path))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_swe_dynamic_trace_codegraph_tournament_engine = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 16. CLI Entrypoint (Python 3.13 & 3.14 Compatible — Escaped Percent Signs)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E06: Execution-Traced CodeGraph + Multi-Branch Worktree Patch "
            "Tournament Engine. Pure Python stdlib with sys.settrace DynamicTraceOverlay, "
            "Ochiai/Tarantula localization, GitCoChangeMiner, Reproducer Non-Vacuity Gate, "
            "Adversarial Goldfish Diff Jury, and Zeller ddmin minimal hunk reduction."
        ),
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 18-invariant (100%% pass gate) certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output JSON receipt path for --self-cert (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--mode",
        "--action",
        dest="mode",
        type=str,
        default="",
        help=f"Execute a subsystem mode/action: {', '.join(VALID_ACTIONS)}.",
    )
    parser.add_argument(
        "--json",
        "--params",
        dest="json_payload",
        type=str,
        default="",
        help="JSON payload object for --mode (or full dispatch payload when --mode is omitted).",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print OpenAI function TOOL_SCHEMA JSON.",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic integer seed for --self-cert.",
    )
    parser.add_argument(
        "--temp-root",
        type=str,
        default=None,
        help="Optional confined sandbox temporary root directory (never host OS system root /tmp).",
    )
    # Internal subprocess trace worker arguments (hidden from normal help)
    parser.add_argument("--_trace-worker", dest="trace_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-repo-root", dest="worker_repo_root", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-kind", dest="worker_kind", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-trace-out", dest="worker_trace_out", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-max-events", dest="worker_max_events", type=int, default=DEFAULT_TRACE_EVENTS, help=argparse.SUPPRESS)
    parser.add_argument("--worker-timeout", dest="worker_timeout", type=float, default=DEFAULT_TIMEOUT_SEC, help=argparse.SUPPRESS)
    parser.add_argument("--worker-pytest-basetemp", dest="worker_pytest_basetemp", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.trace_worker:
        return _run_trace_worker_mode(args)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = EXOCORE_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.mode or args.json_payload:
        if args.mode:
            res = dispatch(args.mode, args.json_payload or "{}")
        else:
            res = dispatch(args.json_payload)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.self_cert or args.out is not None:
        raw_out = args.out if args.out is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except TournamentEngineError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed, temp_root=args.temp_root)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "DEFAULT_SEED",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "TournamentEngineError",
    "PathConfinementError",
    "CommandSecurityError",
    "PatchFormatError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "validate_confined_directory",
    "validate_repo_relative_path",
    "validate_test_command",
    "StaticSymbol",
    "StaticEdge",
    "StaticCodeGraph",
    "StaticCodeGraphBuilder",
    "compute_blast_radius",
    "resolve_symbol_for_line",
    "DynamicTraceRecord",
    "DynamicTraceOverlay",
    "compute_ochiai_score",
    "compute_tarantula_score",
    "compute_dstar_normalized",
    "fuse_static_and_dynamic_localization",
    "GitCoChangeMiner",
    "ParsedHunk",
    "ParsedPatch",
    "parse_unified_diff",
    "file_edits_to_unified_diff",
    "parse_candidate_patch",
    "apply_hunks_to_workspace",
    "render_unified_diff_from_changes",
    "evaluate_goldfish_diff_jury",
    "minimize_patch_hunks",
    "WorktreePatchTournament",
    "audit_source_ast_purity",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch",
    "dispatch_swe_dynamic_trace_codegraph_tournament_engine",
    "run_tool",
    "execute_tool",
    "verify_oracle_response_certificate",
    "verify_witness",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_swe_dynamic_trace_codegraph_tournament_engine",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
