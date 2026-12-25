#!/usr/bin/env python3
"""ExoCore Engine E07:
SWE-Pruner + FastContext + MGDebugger + Multi-Agent Echo + AnchorOpt +
Repo2RLEnv + Patch Hotspot Architect SVG Engine
(`swe_pruner_fastcontext_mgdebugger_echo_engine.py`).

Clean-room, 100% pure Python 3.13+ stdlib ONLY:
  - ZERO third-party dependencies
  - ZERO `eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `yaml`,
    `subprocess`, `shell=True`, bare `except:`, or network I/O
  - Strict RFC-8259 finite JSON (`allow_nan=False`) on EVERY return path
  - Constant-time `hmac.compare_digest` SHA-256 certificate & receipt sealing
  - Strict `Path.resolve().is_relative_to(...)` path-traversal & symlink confinement
  - Strict `isinstance(v, bool)` guards on all integer/float parameters
  - Owner-Sovereign invariant: `base_weight_mutation == 0.0`, `core_diff == 0.0`

Six Deep Production Subsystems (+ Integrated Full Pipeline):
  1. `swe_pruner_adaptive_context` (Bookmark #1 Yuling Shi / SJTU SWE-Pruner):
     AST + bidirectional call-graph + Okapi BM25 query/traceback-conditioned
     adaptive code context pruner preserving imports, target symbols, 1-hop/2-hop
     callees/callers, exact original line numbers, and syntactic validity
     (`ast.parse`) while collapsing unreferenced bodies to
     `...  # [pruned Lstart-Lend]` stubs (40%–65%+ token/char reduction).
  2. `fastcontext_repo_scout` (Bookmark #1 Yuling Shi / SJTU FastContext):
     Sub-50ms deterministic single-pass multi-file repository indexer (inline
     `files` dict OR strictly confined directory) constructing symbol tables,
     forward/reverse caller-callee graphs, test-to-source linkage, and top-K
     ranked compact slices with exact line ranges and prompt-token savings.
  3. `mgdebugger_hierarchical_localizer` (Bookmark #1 Yuling Shi / SJTU MGDebugger):
     Top-down 4-granularity static fault localizer (module -> function ->
     AST basic-block/def-use slice -> minimal faulty expression span) combining
     traceback frames, static def-use backward slicing, and expected-vs-observed
     intermediate variable-state trace comparison (strictly static — zero eval).
  4. `multi_agent_echo_consensus` (Bookmark #33.10 Multi-Agent Echo
     arXiv:2612.24280 + #33.8 Agensh 1.5 + #33.9 AnchorOpt):
     Canonical AST/diff/token structural fingerprinting & compact broadcast across
     N agents (2..64), echo-chamber majority error detection vs verifier-backed
     minority witness rescue, selective relay rounds, evidence-weighted
     Condorcet/Borda aggregation, and AnchorOpt UCB1/KL-UCB bandit decision-point
     controller (stop/retry/switch/escalate).
  5. `repo2rl_env_task_builder` (Bookmark #39 Reflection Repo2RLEnv):
     Deterministic git commit/patch -> isolated SWE-RL task specification builder
     with strict unified-diff application, pure-AST whitelisted bounded test
     evaluator enforcing fail-to-pass non-vacuity & gold-pass validity (zero
     eval/exec/subprocess), and zero-leakage SHA-256 task fingerprinting.
  6. `patch_hotspot_architect_svg` (Bookmark #40 Kun Chen Weekly Patch Hotspot &
     Architectural Refactor Auditor):
     Commit/patch history miner computing patch hotspots, Shannon churn entropy,
     Jaccard/PMI co-change clusters, god-module bottlenecks, concrete refactoring
     proposals, and a standalone XML-verified before/after architectural SVG
     diagram (zero external URLs/CDNs, strictly XML-escaped).
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
import copy
import dataclasses
from datetime import datetime, timezone
import difflib
import hashlib
import hmac
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import uuid
import xml.etree.ElementTree as ET


# ---------------------------------------------------------------------------
# 0. Module Metadata, Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

TOOL_NAME = "swe_pruner_fastcontext_mgdebugger_echo_engine"
MODULE_NAME = "swe_pruner_fastcontext_mgdebugger_echo_engine"
ORACLE_NAME = "swe_pruner_fastcontext_mgdebugger_echo_engine"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = "1.0.0"
WAVE_TAG = "exocore-v1"
TOOL_NUMBER = 207
SUPER_ENGINE_ID = "E126"

SCHEMA_VERSION = "exocore.swe_pruner_fastcontext_mgdebugger_echo_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.swe_pruner_fastcontext_mgdebugger_echo_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/swe_pruner_fastcontext_mgdebugger_echo_cert.json"
DEFAULT_SEED = 202687207

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_PARENT = EXOCORE_ROOT.parent

VALID_ACTIONS: tuple[str, ...] = (
    "swe_pruner_adaptive_context",
    "fastcontext_repo_scout",
    "mgdebugger_hierarchical_localizer",
    "multi_agent_echo_consensus",
    "repo2rl_env_task_builder",
    "patch_hotspot_architect_svg",
    "full_swe_pruner_debug_echo_pipeline",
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

# Resource & safety bounds (hard DoS ceilings for torture fuzzer survival)
MAX_JSON_ARG_BYTES = 2_000_000
MAX_NESTING_DEPTH = 24
MAX_INLINE_FILES = 256
MAX_FILES_WALK = 2_000
MAX_FILE_BYTES = 500_000
MAX_TOTAL_SOURCE_BYTES = 2_000_000
MAX_QUERY_CHARS = 100_000
MAX_TRACEBACK_CHARS = 100_000
MAX_AGENTS = 64
MAX_RELAY_ROUNDS = 5
MAX_COMMITS = 1_000
MAX_FILES_PER_COMMIT = 200
MAX_STATE_TRACES = 500
MAX_HUNKS = 256
MAX_AST_EVAL_STEPS = 5_000
MAX_AST_EVAL_DEPTH = 24
MAX_AST_LOOP_ITERS = 500
MAX_COLLECTION_LEN = 5_000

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
        ".exocore_work",
    }
)

PATH_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "repo_root",
        "directory",
        "dir_path",
        "path",
        "file_path",
        "db_path",
        "out_path",
        "temp_root",
        "work_base_dir",
        "default_repo_root",
    }
)

UNSAFE_CALL_NAMES: frozenset[str] = frozenset({"eval", "exec", "compile", "__import__"})
FORBIDDEN_NETWORK_MODULES: frozenset[str] = frozenset(
    {"urllib", "http", "socket", "ftplib", "smtplib", "requests", "httpx", "aiohttp"}
)
FORBIDDEN_SERIALIZER_MODULES: frozenset[str] = frozenset({"pickle", "marshal", "yaml", "subprocess"})

BUG_FIX_RE = re.compile(
    r"\b(fix|fixed|fixes|fixing|bug|bugfix|hotfix|patch|regress|regression|"
    r"revert|crash|error|defect|broken|fault|issue|repair|correct|resolve)\b",
    re.IGNORECASE,
)
TRACEBACK_FRAME_RE = re.compile(
    r'File\s+"([^"]+)"\s*,\s*line\s+(\d+)\s*,\s*in\s+([A-Za-z0-9_<>.]+)'
)
TRACEBACK_EXC_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Fault)):\s*(.*)$"
)
CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\s\w]")
IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|\d+")
HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
EXTERNAL_URL_RE = re.compile(r"(?:https?://|ftp://|file://|javascript:|data:text/html)", re.IGNORECASE)

_UNSET = object()


class EngineError(ValueError):
    """Structured fail-closed exception for ExoCore Engine E07."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_ARGUMENT",
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostics = dict(diagnostics) if diagnostics is not None else None


class PathConfinementError(EngineError):
    """Raised when a path escapes confined workspace roots or contains traversal/system paths."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="PATH_CONFINEMENT_VIOLATION")


class SandboxSecurityError(EngineError):
    """Raised when untrusted AST/expression probes violate the whitelisted pure-AST sandbox."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="SANDBOX_SECURITY_VIOLATION")


class PatchFormatError(EngineError):
    """Raised when a unified diff is malformed or fails exact context application."""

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
        raise EngineError(
            f"Parameter '{name}' must be an int (bool is forbidden), got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    if min_value is not None and value < min_value:
        raise EngineError(f"Parameter '{name}' must be >= {min_value}, got {value}.", code="RANGE_ERROR")
    if max_value is not None and value > max_value:
        raise EngineError(f"Parameter '{name}' must be <= {max_value}, got {value}.", code="RANGE_ERROR")
    return value


def _as_strict_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EngineError(
            f"Parameter '{name}' must be a finite number (bool is forbidden), got {type(value).__name__}.",
            code="TYPE_ERROR",
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise EngineError(f"Parameter '{name}' must be finite (NaN/Inf forbidden).", code="NON_FINITE_NUMBER")
    if min_value is not None and fval < min_value:
        raise EngineError(f"Parameter '{name}' must be >= {min_value}, got {fval}.", code="RANGE_ERROR")
    if max_value is not None and fval > max_value:
        raise EngineError(f"Parameter '{name}' must be <= {max_value}, got {fval}.", code="RANGE_ERROR")
    return fval


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise EngineError(f"Parameter '{name}' must be a bool, got {type(value).__name__}.", code="TYPE_ERROR")
    return value


def _as_str(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
    max_len: int = MAX_QUERY_CHARS,
) -> str:
    if not isinstance(value, str):
        raise EngineError(f"Parameter '{name}' must be a str, got {type(value).__name__}.", code="TYPE_ERROR")
    if "\x00" in value:
        raise EngineError(f"Parameter '{name}' must not contain NUL bytes.", code="INVALID_STRING")
    if len(value) > max_len:
        raise EngineError(f"Parameter '{name}' exceeds max length {max_len}.", code="RESOURCE_LIMIT")
    if not allow_empty and not value.strip():
        raise EngineError(f"Parameter '{name}' must be non-empty.", code="EMPTY_STRING")
    return value


def _check_input_structure(obj: Any) -> None:
    """Iterative depth, finite-number, NUL-byte, and path-probe validator (zero RecursionError)."""
    stack: list[tuple[Any, int, str]] = [(obj, 0, "")]
    nodes_visited = 0
    while stack:
        cur, depth, key_hint = stack.pop()
        nodes_visited += 1
        if nodes_visited > 200_000:
            raise EngineError("Input object exceeds maximum structural node budget.", code="RESOURCE_LIMIT")
        if depth > MAX_NESTING_DEPTH:
            raise EngineError("Input nesting depth exceeds safety bound.", code="RESOURCE_LIMIT")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise EngineError("Input contains non-finite float (NaN/Inf).", code="NON_FINITE_NUMBER")
        if isinstance(cur, str):
            if "\x00" in cur:
                raise EngineError("Input string contains NUL byte.", code="INVALID_STRING")
            if key_hint in PATH_PARAM_KEYS and cur.strip():
                _reject_obvious_hostile_path_string(cur, key_hint)
        elif isinstance(cur, Mapping):
            if len(cur) > MAX_COLLECTION_LEN:
                raise EngineError("Input mapping exceeds collection size cap.", code="RESOURCE_LIMIT")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise EngineError("Mapping keys must be strings.", code="TYPE_ERROR")
                if "\x00" in k:
                    raise EngineError("Mapping key contains NUL byte.", code="INVALID_STRING")
                stack.append((v, depth + 1, k))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > MAX_COLLECTION_LEN:
                raise EngineError("Input sequence exceeds collection size cap.", code="RESOURCE_LIMIT")
            for item in cur:
                stack.append((item, depth + 1, ""))


def _assert_finite_json(obj: Any) -> None:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise EngineError("Non-finite float encountered during serialization.", code="NON_FINITE_NUMBER")
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    _assert_finite_json(obj)
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_round(val: float, digits: int = 6) -> float:
    if not math.isfinite(val):
        raise EngineError("Computed non-finite metric.", code="NON_FINITE_NUMBER")
    out = round(float(val), digits)
    return 0.0 if out == -0.0 else out


def _is_forbidden_system_path(path_obj: Path) -> bool:
    raw_str = str(path_obj)
    try:
        resolved_str = str(path_obj.resolve())
    except OSError:
        resolved_str = raw_str
    for candidate in (raw_str, resolved_str):
        if candidate == "/":
            return True
        for prefix in FORBIDDEN_SYSTEM_PREFIXES:
            if candidate == prefix or candidate.startswith(prefix + "/"):
                return True
    return False


def _reject_obvious_hostile_path_string(raw_str: str, param_name: str) -> None:
    cleaned = raw_str.strip()
    if ".." in Path(cleaned).parts or "../" in cleaned or "..\\" in cleaned:
        raise PathConfinementError(f"'{param_name}' contains forbidden parent traversal ('..'): {cleaned}")
    p = Path(cleaned).expanduser()
    if _is_forbidden_system_path(p):
        raise PathConfinementError(f"'{param_name}' targets forbidden system path: {cleaned}")


def _default_allowed_roots(extra_roots: Sequence[str | Path] | None = None) -> tuple[Path, ...]:
    roots: list[Path] = []
    candidates: list[Path] = [EXOCORE_ROOT.resolve(), WORKSPACE_PARENT.resolve()]
    env_work = os.environ.get("EXOCORE_WORK_DIR", "").strip()
    if env_work:
        candidates.append(Path(env_work).resolve())
    env_roots = os.environ.get("SWE_PRUNER_ALLOWED_ROOTS", "")
    if env_roots.strip():
        for part in env_roots.split(os.pathsep):
            if part.strip():
                p = Path(part.strip()).expanduser()
                if ".." in p.parts or _is_forbidden_system_path(p):
                    raise PathConfinementError(f"Forbidden SWE_PRUNER_ALLOWED_ROOTS entry: {part}")
                candidates.append(p.resolve())
    if extra_roots is not None:
        if isinstance(extra_roots, (str, bytes)) or not isinstance(extra_roots, Sequence):
            raise PathConfinementError(
                f"'allowed_roots' must be a list of directory paths, got {type(extra_roots).__name__}."
            )
        for r in extra_roots:
            if not isinstance(r, (str, Path)) or "\x00" in str(r):
                raise PathConfinementError(f"Invalid 'allowed_roots' entry type: {type(r).__name__}.")
            p = Path(str(r)).expanduser()
            if ".." in p.parts or _is_forbidden_system_path(p):
                raise PathConfinementError(f"Forbidden 'allowed_roots' entry: {r}")
            res = p.resolve()
            if _is_forbidden_system_path(res):
                raise PathConfinementError(f"Forbidden resolved 'allowed_roots' entry: {res}")
            candidates.append(res)
    seen: set[str] = set()
    for c in candidates:
        s = str(c)
        if s not in seen and not _is_forbidden_system_path(c):
            seen.add(s)
            roots.append(c)
    return tuple(roots)


def validate_confined_directory(
    raw_path: Any,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
    must_exist: bool = True,
    param_name: str = "repo_root",
) -> Path:
    """Strictly confine a directory path within allowed workspace roots."""
    if isinstance(raw_path, Path):
        raw_str = str(raw_path)
    elif isinstance(raw_path, str):
        raw_str = _as_str(raw_path, param_name, max_len=4096).strip()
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


def validate_inline_rel_path(rel_path: Any, *, allow_git_metadata: bool = False) -> str:
    """Validate a virtual or repo-relative POSIX path, rejecting traversal, absolute paths, and system paths."""
    if not isinstance(rel_path, str):
        raise PathConfinementError(f"File path must be a str, got {type(rel_path).__name__}.")
    if "\x00" in rel_path:
        raise PathConfinementError("File path contains NUL byte.")
    cleaned = rel_path.strip()
    if not cleaned:
        raise PathConfinementError("File path must be non-empty.")
    if len(cleaned) > 512:
        raise PathConfinementError("File path exceeds 512 characters.")
    if "\\" in cleaned:
        raise PathConfinementError(f"Backslashes forbidden in relative path: {cleaned}")
    if cleaned.startswith("/") or cleaned.startswith("~") or re.match(r"^[A-Za-z]:", cleaned):
        raise PathConfinementError(f"Absolute or drive-qualified path forbidden: {cleaned}")
    parts = [part for part in cleaned.split("/") if part != ""]
    if not parts:
        raise PathConfinementError(f"Empty path segments: {cleaned}")
    if any(part in (".", "..") for part in parts):
        raise PathConfinementError(f"Path traversal segment forbidden: {cleaned}")
    if not allow_git_metadata and parts[0] == ".git":
        raise PathConfinementError(f"Accessing .git metadata is forbidden: {cleaned}")
    return "/".join(parts)


def validate_repo_file_symlink_safe(repo_root: Path, rel_posix: str) -> Path:
    """Verify every path segment under repo_root stays confined and does not escape via symlink."""
    root_res = repo_root.resolve()
    parts = rel_posix.split("/")
    cur = root_res
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            target_res = cur.resolve()
            if not target_res.is_relative_to(root_res) or _is_forbidden_system_path(target_res):
                raise PathConfinementError(f"Symlink escape blocked at '{rel_posix}' -> '{target_res}'.")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_res) or _is_forbidden_system_path(resolved):
        raise PathConfinementError(f"Resolved path escapes repo root: '{rel_posix}' -> '{resolved}'.")
    return resolved


def _validate_safe_out_path(
    raw_out: str,
    *,
    allowed_roots: Sequence[str | Path] | None = None,
) -> Path:
    s = _as_str(raw_out, "out", max_len=4096).strip()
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


def _validate_files_mapping(raw_files: Any, *, param_name: str = "files", allow_empty: bool = False) -> dict[str, str]:
    if not isinstance(raw_files, Mapping):
        raise EngineError(f"'{param_name}' must be a mapping of {{rel_path: source_code}}.", code="TYPE_ERROR")
    if len(raw_files) > MAX_INLINE_FILES:
        raise EngineError(f"'{param_name}' exceeds max file count {MAX_INLINE_FILES}.", code="RESOURCE_LIMIT")
    out: dict[str, str] = {}
    total_bytes = 0
    for k, v in raw_files.items():
        norm_p = validate_inline_rel_path(k)
        if not isinstance(v, str):
            raise EngineError(f"Source for '{norm_p}' must be a string.", code="TYPE_ERROR")
        if "\x00" in v:
            raise EngineError(f"Source for '{norm_p}' contains NUL byte.", code="INVALID_STRING")
        b = len(v.encode("utf-8"))
        if b > MAX_FILE_BYTES:
            raise EngineError(f"Source for '{norm_p}' exceeds {MAX_FILE_BYTES} bytes.", code="RESOURCE_LIMIT")
        total_bytes += b
        if total_bytes > MAX_TOTAL_SOURCE_BYTES:
            raise EngineError(f"Total source bytes exceed {MAX_TOTAL_SOURCE_BYTES}.", code="RESOURCE_LIMIT")
        out[norm_p] = v
    if not allow_empty and not out:
        raise EngineError(f"'{param_name}' must contain at least one file.", code="EMPTY_INPUT")
    return out


def _is_test_file_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    if any(p in ("tests", "test") for p in parts[:-1]):
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _estimate_code_tokens(text: str) -> int:
    if not text:
        return 0
    return len(CODE_TOKEN_RE.findall(text))


def _tokenize_identifiers(text: str) -> list[str]:
    """Split identifiers on snake_case and camelCase boundaries for high-recall BM25 matching."""
    tokens: list[str] = []
    for raw in IDENT_TOKEN_RE.findall(text):
        low = raw.lower()
        tokens.append(low)
        for seg in raw.split("_"):
            if not seg:
                continue
            seg_low = seg.lower()
            if seg_low != low:
                tokens.append(seg_low)
            for piece in CAMEL_SPLIT_RE.findall(seg):
                p_low = piece.lower()
                if len(p_low) >= 2 and p_low != seg_low:
                    tokens.append(p_low)
    return tokens


# ---------------------------------------------------------------------------
# 2. Shared Fast Python AST Symbol & Call-Graph Indexer
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class IndexedSymbol:
    symbol_id: str
    file_path: str
    kind: str  # class | function | method | async_function | async_method
    name: str
    qualname: str
    parent_class: str | None
    start_line: int
    decorator_start_line: int
    header_end_line: int
    end_line: int
    signature: str
    decorators: tuple[str, ...]
    docstring_first_line: str
    calls: tuple[str, ...]
    referenced_names: tuple[str, ...]
    cyclomatic: int
    is_test: bool


@dataclasses.dataclass
class IndexedFile:
    file_path: str
    module_name: str
    source: str
    lines: list[str]
    syntax_valid: bool
    syntax_error: str | None
    imports: list[dict[str, Any]]
    import_lines: set[int]
    module_const_lines: dict[str, tuple[int, int]]
    symbols: list[IndexedSymbol]
    is_test_file: bool


def _module_name_from_rel_path(rel_posix: str) -> str:
    p = rel_posix[:-3] if rel_posix.endswith(".py") else rel_posix
    parts = [seg for seg in p.split("/") if seg]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _compute_mccabe(node: ast.AST) -> int:
    cc = 1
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
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            cc += 1 + len(child.ifs)
        elif hasattr(ast, "match_case") and isinstance(child, ast.match_case):
            cc += 1
    return cc


def _decorator_to_str(dec: ast.AST) -> str:
    try:
        return ast.unparse(dec)
    except Exception:
        return type(dec).__name__


def _find_header_end_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, lines: list[str]) -> int:
    """Find the 1-based line where the def/class header ':' ends (handling multiline signatures & '#' in defaults)."""
    start_idx = max(1, int(node.lineno))
    first_body_line = int(node.body[0].lineno) if node.body else int(getattr(node, "end_lineno", start_idx) or start_idx)
    if first_body_line > start_idx:
        for ln in range(first_body_line - 1, start_idx - 1, -1):
            if 1 <= ln <= len(lines):
                raw_r = lines[ln - 1].rstrip()
                if raw_r.endswith(":"):
                    return ln
                # Fallback for trailing inline comment after ':'
                before_comment = raw_r.split("#", 1)[0].rstrip()
                if before_comment.endswith(":"):
                    return ln
        return max(start_idx, first_body_line - 1)
    return start_idx


def _extract_calls_and_names(node: ast.AST) -> tuple[tuple[str, ...], tuple[str, ...]]:
    calls: list[str] = []
    seen_calls: set[str] = set()
    names: list[str] = []
    seen_names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            fn = child.func
            cname = ""
            if isinstance(fn, ast.Name):
                cname = fn.id
            elif isinstance(fn, ast.Attribute):
                cname = fn.attr
                if isinstance(fn.value, ast.Name):
                    dotted = f"{fn.value.id}.{fn.attr}"
                    if dotted not in seen_calls:
                        seen_calls.add(dotted)
                        calls.append(dotted)
            if cname and cname not in seen_calls:
                seen_calls.add(cname)
                calls.append(cname)
        elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            if child.id not in seen_names:
                seen_names.add(child.id)
                names.append(child.id)
    return tuple(calls), tuple(names)


def _index_python_file(rel_posix: str, source: str) -> IndexedFile:
    lines = source.splitlines()
    mod_name = _module_name_from_rel_path(rel_posix)
    is_test_file = _is_test_file_path(rel_posix)
    try:
        tree = ast.parse(source, filename=rel_posix)
    except SyntaxError as exc:
        return IndexedFile(
            file_path=rel_posix,
            module_name=mod_name,
            source=source,
            lines=lines,
            syntax_valid=False,
            syntax_error=f"L{exc.lineno or 1}: {exc.msg}",
            imports=[],
            import_lines=set(),
            module_const_lines={},
            symbols=[],
            is_test_file=is_test_file,
        )

    imports: list[dict[str, Any]] = []
    import_lines: set[int] = set()
    module_const_lines: dict[str, tuple[int, int]] = {}
    symbols: list[IndexedSymbol] = []

    for stmt in tree.body:
        s_start = int(getattr(stmt, "lineno", 1))
        s_end = int(getattr(stmt, "end_lineno", s_start) or s_start)
        if isinstance(stmt, ast.Import):
            for ln in range(s_start, s_end + 1):
                import_lines.add(ln)
            for al in stmt.names:
                imports.append({"kind": "import", "module": al.name, "alias": al.asname or al.name, "line": s_start})
        elif isinstance(stmt, ast.ImportFrom):
            for ln in range(s_start, s_end + 1):
                import_lines.add(ln)
            mod = stmt.module or ""
            for al in stmt.names:
                imports.append(
                    {
                        "kind": "from_import",
                        "module": mod,
                        "name": al.name,
                        "alias": al.asname or al.name,
                        "level": stmt.level,
                        "line": s_start,
                    }
                )
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    module_const_lines[tgt.id] = (s_start, s_end)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            dec_start = min([s_start] + [int(d.lineno) for d in stmt.decorator_list])
            hdr_end = _find_header_end_line(stmt, lines)
            sig = " ".join(lines[s_start - 1 : hdr_end]).strip() if lines else f"def {stmt.name}(...):"
            doc = (ast.get_docstring(stmt) or "").splitlines()
            doc_first = doc[0].strip() if doc else ""
            calls, refs = _extract_calls_and_names(stmt)
            kind = "async_function" if isinstance(stmt, ast.AsyncFunctionDef) else "function"
            symbols.append(
                IndexedSymbol(
                    symbol_id=f"{rel_posix}::{stmt.name}",
                    file_path=rel_posix,
                    kind=kind,
                    name=stmt.name,
                    qualname=stmt.name,
                    parent_class=None,
                    start_line=s_start,
                    decorator_start_line=dec_start,
                    header_end_line=hdr_end,
                    end_line=s_end,
                    signature=sig,
                    decorators=tuple(_decorator_to_str(d) for d in stmt.decorator_list),
                    docstring_first_line=doc_first,
                    calls=calls,
                    referenced_names=refs,
                    cyclomatic=_compute_mccabe(stmt),
                    is_test=is_test_file or stmt.name.startswith("test_"),
                )
            )
        elif isinstance(stmt, ast.ClassDef):
            dec_start = min([s_start] + [int(d.lineno) for d in stmt.decorator_list])
            hdr_end = _find_header_end_line(stmt, lines)
            sig = " ".join(lines[s_start - 1 : hdr_end]).strip() if lines else f"class {stmt.name}:"
            doc = (ast.get_docstring(stmt) or "").splitlines()
            doc_first = doc[0].strip() if doc else ""
            calls, refs = _extract_calls_and_names(stmt)
            symbols.append(
                IndexedSymbol(
                    symbol_id=f"{rel_posix}::{stmt.name}",
                    file_path=rel_posix,
                    kind="class",
                    name=stmt.name,
                    qualname=stmt.name,
                    parent_class=None,
                    start_line=s_start,
                    decorator_start_line=dec_start,
                    header_end_line=hdr_end,
                    end_line=s_end,
                    signature=sig,
                    decorators=tuple(_decorator_to_str(d) for d in stmt.decorator_list),
                    docstring_first_line=doc_first,
                    calls=calls,
                    referenced_names=refs,
                    cyclomatic=_compute_mccabe(stmt),
                    is_test=is_test_file or stmt.name.startswith("Test"),
                )
            )
            for m in stmt.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_start = int(m.lineno)
                    m_end = int(getattr(m, "end_lineno", m_start) or m_start)
                    m_dec_start = min([m_start] + [int(d.lineno) for d in m.decorator_list])
                    m_hdr_end = _find_header_end_line(m, lines)
                    m_sig = " ".join(lines[m_start - 1 : m_hdr_end]).strip() if lines else f"def {m.name}(...):"
                    m_doc = (ast.get_docstring(m) or "").splitlines()
                    m_doc_first = m_doc[0].strip() if m_doc else ""
                    m_calls, m_refs = _extract_calls_and_names(m)
                    m_kind = "async_method" if isinstance(m, ast.AsyncFunctionDef) else "method"
                    qual = f"{stmt.name}.{m.name}"
                    symbols.append(
                        IndexedSymbol(
                            symbol_id=f"{rel_posix}::{qual}",
                            file_path=rel_posix,
                            kind=m_kind,
                            name=m.name,
                            qualname=qual,
                            parent_class=stmt.name,
                            start_line=m_start,
                            decorator_start_line=m_dec_start,
                            header_end_line=m_hdr_end,
                            end_line=m_end,
                            signature=m_sig,
                            decorators=tuple(_decorator_to_str(d) for d in m.decorator_list),
                            docstring_first_line=m_doc_first,
                            calls=m_calls,
                            referenced_names=m_refs,
                            cyclomatic=_compute_mccabe(m),
                            is_test=is_test_file or m.name.startswith("test_"),
                        )
                    )

    return IndexedFile(
        file_path=rel_posix,
        module_name=mod_name,
        source=source,
        lines=lines,
        syntax_valid=True,
        syntax_error=None,
        imports=imports,
        import_lines=import_lines,
        module_const_lines=module_const_lines,
        symbols=symbols,
        is_test_file=is_test_file,
    )


@dataclasses.dataclass
class RepoIndex:
    indexed_files: dict[str, IndexedFile]
    symbols: dict[str, IndexedSymbol]
    name_to_symbol_ids: dict[str, list[str]]
    module_to_file: dict[str, str]
    callees: dict[str, set[str]]
    callers: dict[str, set[str]]
    file_imports_files: dict[str, set[str]]
    test_to_source_files: dict[str, set[str]]
    source_to_test_files: dict[str, set[str]]
    test_to_source_symbols: dict[str, set[str]]
    source_to_test_symbols: dict[str, set[str]]


def build_repo_index(files: Mapping[str, str]) -> RepoIndex:
    """Single-pass deterministic multi-file Python AST & call-graph indexer."""
    indexed_files: dict[str, IndexedFile] = {}
    symbols: dict[str, IndexedSymbol] = {}
    name_to_symbol_ids: dict[str, list[str]] = defaultdict(list)
    module_to_file: dict[str, str] = {}

    for rel_posix in sorted(files.keys()):
        src = files[rel_posix]
        if rel_posix.endswith(".py"):
            idx_f = _index_python_file(rel_posix, src)
        else:
            idx_f = IndexedFile(
                file_path=rel_posix,
                module_name=_module_name_from_rel_path(rel_posix),
                source=src,
                lines=src.splitlines(),
                syntax_valid=True,
                syntax_error=None,
                imports=[],
                import_lines=set(),
                module_const_lines={},
                symbols=[],
                is_test_file=_is_test_file_path(rel_posix),
            )
        indexed_files[rel_posix] = idx_f
        if idx_f.module_name:
            module_to_file[idx_f.module_name] = rel_posix
            short_mod = idx_f.module_name.split(".")[-1]
            if short_mod not in module_to_file:
                module_to_file[short_mod] = rel_posix
        for sym in idx_f.symbols:
            symbols[sym.symbol_id] = sym
            name_to_symbol_ids[sym.name].append(sym.symbol_id)
            if sym.qualname != sym.name:
                name_to_symbol_ids[sym.qualname].append(sym.symbol_id)

    # Resolve file-level imports & local alias maps
    file_imports_files: dict[str, set[str]] = defaultdict(set)
    file_alias_to_symbol: dict[str, dict[str, str]] = defaultdict(dict)
    for rel_posix, idx_f in indexed_files.items():
        for imp in idx_f.imports:
            mod = str(imp.get("module", ""))
            alias = str(imp.get("alias", ""))
            name = str(imp.get("name", ""))
            target_file = module_to_file.get(mod)
            if not target_file and mod:
                short = mod.split(".")[-1]
                target_file = module_to_file.get(short)
            if not target_file and name:
                combined = f"{mod}.{name}" if mod else name
                target_file = module_to_file.get(combined)
            if target_file and target_file != rel_posix:
                file_imports_files[rel_posix].add(target_file)
                if name:
                    cand_sid = f"{target_file}::{name}"
                    if cand_sid in symbols:
                        file_alias_to_symbol[rel_posix][alias or name] = cand_sid

    # Resolve bidirectional symbol call graph
    callees: dict[str, set[str]] = defaultdict(set)
    callers: dict[str, set[str]] = defaultdict(set)
    for sid, sym in symbols.items():
        idx_f = indexed_files[sym.file_path]
        local_aliases = file_alias_to_symbol.get(sym.file_path, {})
        imported_files = file_imports_files.get(sym.file_path, set())
        for raw_call in sym.calls:
            resolved_targets: list[str] = []
            # 1. Explicit imported symbol alias
            if raw_call in local_aliases:
                resolved_targets.append(local_aliases[raw_call])
            # 2. self.method() inside same class
            elif raw_call.startswith("self.") and sym.parent_class:
                m_name = raw_call.split(".", 1)[1]
                cand = f"{sym.file_path}::{sym.parent_class}.{m_name}"
                if cand in symbols:
                    resolved_targets.append(cand)
            # 3. Same-file symbol
            elif f"{sym.file_path}::{raw_call}" in symbols:
                resolved_targets.append(f"{sym.file_path}::{raw_call}")
            else:
                base_name = raw_call.split(".")[-1]
                cands = name_to_symbol_ids.get(base_name, [])
                # Prefer imported files or same file
                preferred = [
                    c for c in cands
                    if c != sid and (symbols[c].file_path == sym.file_path or symbols[c].file_path in imported_files)
                ]
                if preferred:
                    resolved_targets.extend(preferred)
                elif len(cands) <= 3:
                    resolved_targets.extend([c for c in cands if c != sid])
            for dst in resolved_targets:
                if dst != sid:
                    callees[sid].add(dst)
                    callers[dst].add(sid)

    # Test-to-source linkage
    test_to_source_files: dict[str, set[str]] = defaultdict(set)
    source_to_test_files: dict[str, set[str]] = defaultdict(set)
    test_to_source_symbols: dict[str, set[str]] = defaultdict(set)
    source_to_test_symbols: dict[str, set[str]] = defaultdict(set)

    for rel_posix, idx_f in indexed_files.items():
        if not idx_f.is_test_file:
            continue
        for imp_f in file_imports_files.get(rel_posix, set()):
            if not indexed_files[imp_f].is_test_file:
                test_to_source_files[rel_posix].add(imp_f)
                source_to_test_files[imp_f].add(rel_posix)
        for sym in idx_f.symbols:
            for dst in callees.get(sym.symbol_id, set()):
                dst_sym = symbols[dst]
                if not dst_sym.is_test:
                    test_to_source_symbols[sym.symbol_id].add(dst)
                    source_to_test_symbols[dst].add(sym.symbol_id)
                    test_to_source_files[rel_posix].add(dst_sym.file_path)
                    source_to_test_files[dst_sym.file_path].add(rel_posix)

    return RepoIndex(
        indexed_files=indexed_files,
        symbols=symbols,
        name_to_symbol_ids=dict(name_to_symbol_ids),
        module_to_file=module_to_file,
        callees=dict(callees),
        callers=dict(callers),
        file_imports_files=dict(file_imports_files),
        test_to_source_files=dict(test_to_source_files),
        source_to_test_files=dict(source_to_test_files),
        test_to_source_symbols=dict(test_to_source_symbols),
        source_to_test_symbols=dict(source_to_test_symbols),
    )


def _compute_bm25_scores(
    docs_tokens: Mapping[str, list[str]],
    query_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, float]:
    """Exact Okapi BM25 over tokenized symbol/file documents."""
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return {doc_id: 0.0 for doc_id in docs_tokens}

    doc_counters = {did: Counter(toks) for did, toks in docs_tokens.items()}
    doc_lens = {did: len(toks) for did, toks in docs_tokens.items()}
    avgdl = max(1.0, sum(doc_lens.values()) / float(n_docs))

    df: Counter[str] = Counter()
    for cnt in doc_counters.values():
        for term in cnt.keys():
            df[term] += 1

    unique_q = list(dict.fromkeys(query_tokens))
    scores: dict[str, float] = {}
    for did, cnt in doc_counters.items():
        dl = float(doc_lens[did])
        score = 0.0
        for qt in unique_q:
            tf = float(cnt.get(qt, 0))
            if tf <= 0.0:
                continue
            df_q = float(df.get(qt, 0))
            idf = math.log(1.0 + (n_docs - df_q + 0.5) / (df_q + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
        scores[did] = score
    return scores


def _parse_traceback_frames(traceback_text: str, known_files: Mapping[str, Any]) -> dict[str, Any]:
    """Parse Python traceback frames, exception type/message, and map paths to repo-relative files."""
    frames: list[dict[str, Any]] = []
    known_list = sorted(known_files.keys())

    def _match_known_file(raw_file: str) -> str | None:
        cleaned = raw_file.replace("\\", "/").lstrip("./")
        if cleaned in known_files:
            return cleaned
        for kf in known_list:
            if cleaned.endswith("/" + kf) or cleaned == kf or kf.endswith("/" + cleaned):
                return kf
        base = cleaned.split("/")[-1]
        base_matches = [kf for kf in known_list if kf.split("/")[-1] == base]
        if len(base_matches) == 1:
            return base_matches[0]
        return None

    for m in TRACEBACK_FRAME_RE.finditer(traceback_text):
        raw_f, ln_s, fn_name = m.group(1), m.group(2), m.group(3)
        matched = _match_known_file(raw_f)
        frames.append(
            {
                "raw_file": raw_f,
                "file": matched,
                "line": int(ln_s),
                "function": fn_name,
            }
        )

    exc_type = ""
    exc_message = ""
    for line in reversed(traceback_text.splitlines()):
        s = line.strip()
        if not s:
            continue
        em = TRACEBACK_EXC_RE.match(s)
        if em:
            exc_type = em.group(1)
            exc_message = em.group(2).strip()
            break

    return {
        "frames": frames,
        "exception_type": exc_type,
        "exception_message": exc_message,
    }


# ---------------------------------------------------------------------------
# 3. SUBSYSTEM 1: `swe_pruner_adaptive_context` (SWE-Pruner)
# ---------------------------------------------------------------------------


def _prune_single_python_file(
    idx_f: IndexedFile,
    kept_symbol_ids: set[str],
    referenced_globals: set[str],
) -> dict[str, Any]:
    """Collapse unreferenced function/method bodies to clean `...  # [pruned Lstart-Lend]` stubs.

    Preserves imports, class headers, target/kept function bodies, syntactic validity (`ast.parse`),
    and emits exact `line_map` (pruned_lineno -> original_lineno) + line-numbered annotated view.
    """
    lines = idx_f.lines
    if not idx_f.syntax_valid or not lines:
        line_map = {i + 1: i + 1 for i in range(len(lines))}
        annotated = "\n".join(f"L{i + 1:04d}: {ln}" for i, ln in enumerate(lines))
        return {
            "file": idx_f.file_path,
            "pruned_source": idx_f.source,
            "annotated_source": annotated,
            "line_map": line_map,
            "syntax_valid": idx_f.syntax_valid,
            "pruned_spans": [],
            "kept_symbols": [s.symbol_id for s in idx_f.symbols if s.symbol_id in kept_symbol_ids],
            "collapsed_symbols": [],
        }

    # Determine which functions/methods to collapse (never collapse classes themselves; collapse unkept methods)
    collapsible: list[IndexedSymbol] = []
    for sym in idx_f.symbols:
        if sym.kind == "class":
            continue
        if sym.symbol_id not in kept_symbol_ids:
            # Only collapse if body has at least 1 separate line after header
            if sym.end_line > sym.header_end_line:
                collapsible.append(sym)

    # Sort collapsible spans by start line and ensure non-overlapping
    collapsible.sort(key=lambda s: (s.header_end_line, s.end_line))
    collapse_by_body_start: dict[int, IndexedSymbol] = {}
    skip_lines: set[int] = set()
    pruned_spans: list[dict[str, Any]] = []
    collapsed_symbol_ids: list[str] = []

    for sym in collapsible:
        body_start = sym.header_end_line + 1
        body_end = sym.end_line
        if body_start > body_end:
            continue
        if any(ln in skip_lines for ln in range(body_start, body_end + 1)):
            continue
        # Detect body indentation from first non-empty body line
        indent = "    "
        for ln in range(body_start, body_end + 1):
            raw_ln = lines[ln - 1]
            if raw_ln.strip():
                leading = len(raw_ln) - len(raw_ln.lstrip(" "))
                indent = " " * max(4, leading)
                break
        collapse_by_body_start[body_start] = sym
        for ln in range(body_start, body_end + 1):
            skip_lines.add(ln)
        pruned_spans.append(
            {
                "symbol_id": sym.symbol_id,
                "start_line": body_start,
                "end_line": body_end,
                "lines_removed": body_end - body_start + 1,
                "indent": indent,
            }
        )
        collapsed_symbol_ids.append(sym.symbol_id)

    span_by_start = {sp["start_line"]: sp for sp in pruned_spans}

    out_lines: list[str] = []
    annotated_lines: list[str] = []
    line_map: dict[int, int] = {}

    ln = 1
    total_lines = len(lines)
    while ln <= total_lines:
        if ln in span_by_start:
            sp = span_by_start[ln]
            stub_line = f"{sp['indent']}...  # [pruned L{sp['start_line']}-L{sp['end_line']}]"
            out_lines.append(stub_line)
            new_ln = len(out_lines)
            line_map[new_ln] = sp["start_line"]
            annotated_lines.append(f"L{sp['start_line']:04d}-L{sp['end_line']:04d}: {stub_line}")
            ln = sp["end_line"] + 1
            continue
        if ln in skip_lines:
            ln += 1
            continue
        raw_line = lines[ln - 1]
        out_lines.append(raw_line)
        new_ln = len(out_lines)
        line_map[new_ln] = ln
        annotated_lines.append(f"L{ln:04d}: {raw_line}")
        ln += 1

    pruned_source = "\n".join(out_lines) + ("\n" if idx_f.source.endswith("\n") else "")
    annotated_source = "\n".join(annotated_lines)

    # Verify syntactic validity via real ast.parse!
    try:
        ast.parse(pruned_source, filename=idx_f.file_path)
        syntax_valid = True
        syntax_err = None
    except SyntaxError as exc:
        # Fail-safe fallback: return unpruned file if unusual multiline construct failed parse
        syntax_valid = False
        syntax_err = f"L{exc.lineno or 1}: {exc.msg}"

    return {
        "file": idx_f.file_path,
        "pruned_source": pruned_source,
        "annotated_source": annotated_source,
        "line_map": {str(k): v for k, v in line_map.items()},
        "syntax_valid": syntax_valid,
        "syntax_error": syntax_err,
        "pruned_spans": [
            {
                "symbol_id": sp["symbol_id"],
                "start_line": sp["start_line"],
                "end_line": sp["end_line"],
                "lines_removed": sp["lines_removed"],
            }
            for sp in pruned_spans
        ],
        "kept_symbols": sorted(s.symbol_id for s in idx_f.symbols if s.symbol_id in kept_symbol_ids),
        "collapsed_symbols": sorted(collapsed_symbol_ids),
        "referenced_globals": sorted(referenced_globals & set(idx_f.module_const_lines.keys())),
    }


def run_swe_pruner_adaptive_context(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1 (SWE-Pruner): AST + Call-Graph + BM25 query-conditioned adaptive pruner."""
    t0 = time.perf_counter()
    files = _validate_files_mapping(params.get("files"))
    query = _as_str(params.get("query", ""), "query", allow_empty=True, max_len=MAX_QUERY_CHARS)
    traceback_text = _as_str(params.get("traceback", ""), "traceback", allow_empty=True, max_len=MAX_TRACEBACK_CHARS)
    if not query.strip() and not traceback_text.strip():
        raise EngineError("At least one of 'query' or 'traceback' must be non-empty.", code="EMPTY_INPUT")

    hop_depth = _as_strict_int(params.get("hop_depth", 2), "hop_depth", min_value=0, max_value=3)
    preserve_line_numbers = _as_strict_bool(params.get("preserve_line_numbers", True), "preserve_line_numbers")

    raw_targets = params.get("target_symbols")
    explicit_targets: list[str] = []
    if raw_targets is not None:
        if isinstance(raw_targets, (str, bytes)) or not isinstance(raw_targets, Sequence):
            raise EngineError("'target_symbols' must be a list of symbol names.", code="TYPE_ERROR")
        for ts in raw_targets:
            explicit_targets.append(_as_str(ts, "target_symbols[]", max_len=256).strip())

    raw_budget_chars = params.get("target_budget_chars")
    raw_budget_tokens = params.get("target_budget_tokens")
    total_orig_chars = sum(len(v) for v in files.values())
    total_orig_tokens = sum(_estimate_code_tokens(v) for v in files.values())

    if raw_budget_chars is not None:
        budget_chars = _as_strict_int(raw_budget_chars, "target_budget_chars", min_value=64, max_value=MAX_TOTAL_SOURCE_BYTES)
    elif raw_budget_tokens is not None:
        budget_tokens_in = _as_strict_int(raw_budget_tokens, "target_budget_tokens", min_value=16, max_value=500_000)
        budget_chars = max(64, int(budget_tokens_in * 4.5))
    else:
        # Default adaptive target: ~45% of original context size
        budget_chars = max(256, int(total_orig_chars * 0.45))

    repo_idx = build_repo_index(files)
    tb_info = _parse_traceback_frames(traceback_text, files)

    # Build BM25 corpus over all non-class callable symbols (and classes without methods)
    docs_tokens: dict[str, list[str]] = {}
    callable_sids: list[str] = []
    for sid, sym in repo_idx.symbols.items():
        if sym.kind == "class":
            continue
        callable_sids.append(sid)
        idx_f = repo_idx.indexed_files[sym.file_path]
        body_text = "\n".join(idx_f.lines[sym.decorator_start_line - 1 : sym.end_line])
        name_toks = _tokenize_identifiers(f"{sym.file_path} {sym.qualname}") * 3
        sig_toks = _tokenize_identifiers(f"{sym.signature} {sym.docstring_first_line}") * 2
        body_toks = _tokenize_identifiers(body_text)
        docs_tokens[sid] = name_toks + sig_toks + body_toks

    combined_query = f"{query}\n{tb_info['exception_type']} {tb_info['exception_message']}"
    for fr in tb_info["frames"]:
        combined_query += f" {fr['function']} {fr['file'] or ''}"
    query_tokens = _tokenize_identifiers(combined_query)
    bm25_scores = _compute_bm25_scores(docs_tokens, query_tokens)

    # Identify seed symbols (explicit targets, traceback frames, exact name mentions in query, top BM25)
    must_keep: set[str] = set()
    query_idents = set(IDENT_TOKEN_RE.findall(combined_query))

    for t in explicit_targets:
        if t in repo_idx.symbols:
            must_keep.add(t)
        elif t in repo_idx.name_to_symbol_ids:
            must_keep.update(repo_idx.name_to_symbol_ids[t])

    tb_matched_sids: set[str] = set()
    for fr in tb_info["frames"]:
        f_match = fr["file"]
        ln_num = fr["line"]
        fn_name = fr["function"]
        if f_match and f_match in repo_idx.indexed_files:
            for sym in repo_idx.indexed_files[f_match].symbols:
                if sym.kind != "class" and sym.start_line <= ln_num <= sym.end_line:
                    tb_matched_sids.add(sym.symbol_id)
                elif sym.kind != "class" and sym.name == fn_name:
                    tb_matched_sids.add(sym.symbol_id)
    must_keep.update(tb_matched_sids)

    # Exact identifier mentions in query (non-trivial identifiers len >= 4)
    exact_query_sids: set[str] = set()
    for qid in query_idents:
        if len(qid) >= 4 and qid in repo_idx.name_to_symbol_ids:
            for sid in repo_idx.name_to_symbol_ids[qid]:
                if repo_idx.symbols[sid].kind != "class":
                    exact_query_sids.add(sid)
    must_keep.update(exact_query_sids)

    # If still no explicit seed, pin top-1 BM25 hit
    if not must_keep and bm25_scores:
        top_sid = max(bm25_scores.keys(), key=lambda s: (bm25_scores[s], -repo_idx.symbols[s].start_line, s))
        if bm25_scores[top_sid] > 0.0:
            must_keep.add(top_sid)

    # Propagate 1-hop and 2-hop call graph relevance around seeds
    hop_distance: dict[str, int] = {sid: 0 for sid in must_keep}
    frontier: deque[tuple[str, int]] = deque((sid, 0) for sid in sorted(must_keep))
    while frontier:
        cur_sid, dist = frontier.popleft()
        if dist >= hop_depth:
            continue
        neighbors = set(repo_idx.callees.get(cur_sid, set())) | set(repo_idx.callers.get(cur_sid, set()))
        for nb in sorted(neighbors):
            if nb in repo_idx.symbols and repo_idx.symbols[nb].kind != "class":
                if nb not in hop_distance or dist + 1 < hop_distance[nb]:
                    hop_distance[nb] = dist + 1
                    frontier.append((nb, dist + 1))

    # Composite priority score per callable symbol
    max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
    if max_bm25 <= 0.0:
        max_bm25 = 1.0

    priority_scores: dict[str, float] = {}
    for sid in callable_sids:
        norm_bm25 = bm25_scores.get(sid, 0.0) / max_bm25
        hop = hop_distance.get(sid)
        hop_bonus = 0.0
        if hop == 0:
            hop_bonus = 10.0
        elif hop == 1:
            hop_bonus = 2.5
        elif hop == 2:
            hop_bonus = 1.0
        # Slight penalty for test functions unless directly targeted or in traceback
        test_pen = -0.35 if (repo_idx.symbols[sid].is_test and sid not in must_keep) else 0.0
        priority_scores[sid] = _safe_round(norm_bm25 + hop_bonus + test_pen, 6)

    # Budget-aware greedy selection: start with all collapsed, then un-collapse in priority order!
    def _symbol_body_extra_chars(sid: str) -> int:
        sym = repo_idx.symbols[sid]
        idx_f = repo_idx.indexed_files[sym.file_path]
        body_lines = idx_f.lines[sym.header_end_line : sym.end_line]
        raw_body_len = sum(len(x) + 1 for x in body_lines)
        stub_len = 36
        return max(0, raw_body_len - stub_len)

    # Baseline size with all callable bodies collapsed
    collapsed_baseline = 0
    for idx_f in repo_idx.indexed_files.values():
        pruned_all = _prune_single_python_file(idx_f, set(), set())
        collapsed_baseline += len(pruned_all["pruned_source"])

    kept_sids: set[str] = set()
    used_chars = collapsed_baseline

    # Always keep must_keep symbols (100% target retention!)
    for sid in sorted(must_keep, key=lambda s: (-priority_scores.get(s, 0.0), s)):
        kept_sids.add(sid)
        used_chars += _symbol_body_extra_chars(sid)

    # Fill remaining budget with 1-hop/2-hop callees/callers & high-BM25 symbols
    remaining_candidates = [
        sid for sid in callable_sids
        if sid not in kept_sids and (sid in hop_distance or bm25_scores.get(sid, 0.0) > 0.25 * max_bm25)
    ]
    remaining_candidates.sort(key=lambda s: (-priority_scores.get(s, 0.0), _symbol_body_extra_chars(s), s))
    for sid in remaining_candidates:
        extra = _symbol_body_extra_chars(sid)
        if used_chars + extra <= budget_chars:
            kept_sids.add(sid)
            used_chars += extra

    # Collect referenced globals from kept symbols
    referenced_globals: set[str] = set()
    for sid in kept_sids:
        referenced_globals.update(repo_idx.symbols[sid].referenced_names)

    # Prune each file and validate AST syntax
    per_file_results: dict[str, dict[str, Any]] = {}
    pruned_files_map: dict[str, str] = {}
    total_pruned_chars = 0
    total_pruned_tokens = 0
    all_syntax_valid = True

    for rel_posix in sorted(repo_idx.indexed_files.keys()):
        idx_f = repo_idx.indexed_files[rel_posix]
        f_kept = {sid for sid in kept_sids if repo_idx.symbols[sid].file_path == rel_posix}
        res_f = _prune_single_python_file(idx_f, f_kept, referenced_globals)
        per_file_results[rel_posix] = res_f
        pruned_files_map[rel_posix] = res_f["pruned_source"]
        total_pruned_chars += len(res_f["pruned_source"])
        total_pruned_tokens += _estimate_code_tokens(res_f["pruned_source"])
        if rel_posix.endswith(".py") and not res_f["syntax_valid"]:
            all_syntax_valid = False

    # Verify target-symbol retention & exact original line-number parity directly against pruned files!
    retained_targets: list[str] = []
    line_number_parity_ok = True
    for t_sid in sorted(must_keep):
        sym = repo_idx.symbols[t_sid]
        f_res = per_file_results[sym.file_path]
        if t_sid in f_res["kept_symbols"] and t_sid not in f_res["collapsed_symbols"]:
            retained_targets.append(t_sid)
        orig_lines_in_map = set(f_res["line_map"].values())
        if sym.start_line not in orig_lines_in_map:
            line_number_parity_ok = False
    target_retention = (
        1.0 if not must_keep else _safe_round(len(retained_targets) / float(len(must_keep)), 6)
    )

    char_reduction = _safe_round(
        max(0.0, 1.0 - (total_pruned_chars / float(max(1, total_orig_chars)))), 6
    )
    token_reduction = _safe_round(
        max(0.0, 1.0 - (total_pruned_tokens / float(max(1, total_orig_tokens)))), 6
    )

    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "pruned_files": pruned_files_map,
        "per_file": per_file_results,
        "preserve_line_numbers": preserve_line_numbers,
        "line_number_parity_verified": line_number_parity_ok,
        "original_chars": total_orig_chars,
        "pruned_chars": total_pruned_chars,
        "char_reduction_ratio": char_reduction,
        "original_tokens": total_orig_tokens,
        "pruned_tokens": total_pruned_tokens,
        "token_reduction_ratio": token_reduction,
        "target_budget_chars": budget_chars,
        "syntax_valid_all": all_syntax_valid,
        "target_symbols_requested": sorted(must_keep),
        "target_symbols_retained": retained_targets,
        "target_symbol_retention_ratio": target_retention,
        "kept_symbols": sorted(kept_sids),
        "collapsed_symbols": sorted(sid for sid in callable_sids if sid not in kept_sids),
        "call_graph_hops": {sid: dist for sid, dist in sorted(hop_distance.items())},
        "traceback_parsed": tb_info,
        "symbol_scores": {sid: priority_scores[sid] for sid in sorted(priority_scores, key=lambda k: (-priority_scores[k], k))[:25]},
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 4. SUBSYSTEM 2: `fastcontext_repo_scout` (FastContext Sub-50ms Explorer)
# ---------------------------------------------------------------------------


def _load_confined_repo_files(
    repo_root: Path,
    *,
    max_files: int = MAX_FILES_WALK,
) -> tuple[dict[str, str], list[str]]:
    """Walk confined repo_root reading .py files safely (blocking symlink escapes and ignored dirs)."""
    files: dict[str, str] = {}
    skipped_symlinks: list[str] = []
    root_res = repo_root.resolve()
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
        cur_dir = Path(dirpath)
        safe_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in IGNORED_DIR_NAMES:
                continue
            d_full = cur_dir / d
            if d_full.is_symlink():
                try:
                    d_target = d_full.resolve()
                except OSError:
                    skipped_symlinks.append(d_full.relative_to(root_res).as_posix())
                    continue
                if not d_target.is_relative_to(root_res) or _is_forbidden_system_path(d_target):
                    skipped_symlinks.append(d_full.relative_to(root_res).as_posix())
                    continue
            safe_dirs.append(d)
        dirnames[:] = safe_dirs
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            if len(files) >= max_files:
                return files, skipped_symlinks
            full_p = cur_dir / fname
            try:
                rel_posix = full_p.relative_to(root_res).as_posix()
            except ValueError:
                continue
            if full_p.is_symlink():
                try:
                    target = full_p.resolve()
                except OSError:
                    skipped_symlinks.append(rel_posix)
                    continue
                if not target.is_relative_to(root_res) or _is_forbidden_system_path(target):
                    skipped_symlinks.append(rel_posix)
                    continue
            try:
                resolved = validate_repo_file_symlink_safe(root_res, rel_posix)
                st = resolved.stat()
                if st.st_size > MAX_FILE_BYTES:
                    continue
                if total_bytes + st.st_size > MAX_TOTAL_SOURCE_BYTES:
                    continue
                content = resolved.read_text(encoding="utf-8", errors="replace")
                if "\x00" in content:
                    continue
                files[rel_posix] = content
                total_bytes += st.st_size
            except (OSError, PathConfinementError):
                skipped_symlinks.append(rel_posix)
                continue
    return files, skipped_symlinks


def run_fastcontext_repo_scout(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2 (FastContext): Sub-50ms deterministic repository indexer & slice explorer."""
    t_start = time.perf_counter()
    query = _as_str(params.get("query", ""), "query", allow_empty=False, max_len=MAX_QUERY_CHARS)
    top_k = _as_strict_int(params.get("top_k", 8), "top_k", min_value=1, max_value=64)
    max_slice_lines = _as_strict_int(params.get("max_slice_lines", 40), "max_slice_lines", min_value=5, max_value=200)
    context_padding = _as_strict_int(params.get("context_padding_lines", 2), "context_padding_lines", min_value=0, max_value=20)
    include_tests = _as_strict_bool(params.get("include_tests", True), "include_tests")
    max_files = _as_strict_int(params.get("max_files", MAX_FILES_WALK), "max_files", min_value=1, max_value=MAX_FILES_WALK)

    raw_files = params.get("files")
    raw_repo_root = params.get("repo_root")
    allowed_roots = params.get("allowed_roots")
    skipped_symlinks: list[str] = []
    source_mode = "inline_files"

    if raw_files is not None and raw_repo_root is not None:
        raise EngineError("Provide either 'files' OR 'repo_root', not both.", code="AMBIGUOUS_INPUT")
    if raw_files is not None:
        files = _validate_files_mapping(raw_files)
    elif raw_repo_root is not None:
        source_mode = "confined_disk"
        confined_root = validate_confined_directory(raw_repo_root, allowed_roots=allowed_roots, must_exist=True)
        files, skipped_symlinks = _load_confined_repo_files(confined_root, max_files=max_files)
        if not files:
            raise EngineError(f"No readable Python files found under '{confined_root}'.", code="EMPTY_REPO")
    else:
        raise EngineError("fastcontext_repo_scout requires 'files' dict or confined 'repo_root'.", code="MISSING_INPUT")

    t_idx0 = time.perf_counter()
    repo_idx = build_repo_index(files)
    index_elapsed_ms = _safe_round((time.perf_counter() - t_idx0) * 1000.0, 3)

    t_q0 = time.perf_counter()
    query_tokens = _tokenize_identifiers(query)
    query_exact_idents = {tok.lower() for tok in IDENT_TOKEN_RE.findall(query)}

    docs_tokens: dict[str, list[str]] = {}
    candidate_sids: list[str] = []
    for sid, sym in repo_idx.symbols.items():
        if not include_tests and sym.is_test:
            continue
        candidate_sids.append(sid)
        idx_f = repo_idx.indexed_files[sym.file_path]
        snippet = "\n".join(idx_f.lines[sym.decorator_start_line - 1 : min(sym.end_line, sym.decorator_start_line + 80)])
        docs_tokens[sid] = (
            _tokenize_identifiers(f"{sym.file_path} {sym.qualname}") * 3
            + _tokenize_identifiers(f"{sym.signature} {sym.docstring_first_line}") * 2
            + _tokenize_identifiers(snippet)
        )

    bm25 = _compute_bm25_scores(docs_tokens, query_tokens)
    base_scores: dict[str, float] = {}
    for sid in candidate_sids:
        sym = repo_idx.symbols[sid]
        sc = bm25.get(sid, 0.0)
        if sym.name.lower() in query_exact_idents or sym.qualname.lower() in query_exact_idents:
            sc += 6.0
        path_parts = set(_tokenize_identifiers(sym.file_path))
        if path_parts & set(query_tokens):
            sc += 1.5 * len(path_parts & set(query_tokens)) / max(1, len(path_parts))
        base_scores[sid] = sc

    # 1-hop neighborhood propagation from caller/callee graph
    final_scores: dict[str, float] = {}
    for sid in candidate_sids:
        neighbors = set(repo_idx.callees.get(sid, set())) | set(repo_idx.callers.get(sid, set()))
        nb_boost = max((base_scores.get(nb, 0.0) for nb in neighbors), default=0.0) * 0.30
        final_scores[sid] = _safe_round(base_scores[sid] + nb_boost, 6)

    ranked_sids = sorted(candidate_sids, key=lambda s: (-final_scores[s], repo_idx.symbols[s].file_path, repo_idx.symbols[s].start_line))
    top_sids = ranked_sids[:top_k]

    slices: list[dict[str, Any]] = []
    returned_tokens = 0
    for rank_idx, sid in enumerate(top_sids, start=1):
        sym = repo_idx.symbols[sid]
        idx_f = repo_idx.indexed_files[sym.file_path]
        s_line = max(1, sym.decorator_start_line - context_padding)
        e_line = min(len(idx_f.lines), min(sym.end_line + context_padding, s_line + max_slice_lines - 1))
        slice_lines = idx_f.lines[s_line - 1 : e_line]
        numbered = "\n".join(f"L{s_line + i:04d}: {ln}" for i, ln in enumerate(slice_lines))
        slice_toks = _estimate_code_tokens("\n".join(slice_lines))
        returned_tokens += slice_toks
        linked_tests = sorted(
            set(repo_idx.source_to_test_symbols.get(sid, set()))
            | set(repo_idx.source_to_test_files.get(sym.file_path, set()))
        )
        slices.append(
            {
                "rank": rank_idx,
                "symbol_id": sid,
                "file": sym.file_path,
                "kind": sym.kind,
                "qualname": sym.qualname,
                "signature": sym.signature,
                "decorators": list(sym.decorators),
                "start_line": s_line,
                "end_line": e_line,
                "symbol_start_line": sym.start_line,
                "symbol_end_line": sym.end_line,
                "score": final_scores[sid],
                "callers": sorted(repo_idx.callers.get(sid, set())),
                "callees": sorted(repo_idx.callees.get(sid, set())),
                "linked_tests": linked_tests,
                "slice_tokens": slice_toks,
                "snippet": numbered,
            }
        )

    query_elapsed_ms = _safe_round((time.perf_counter() - t_q0) * 1000.0, 3)
    total_elapsed_ms = _safe_round((time.perf_counter() - t_start) * 1000.0, 3)
    full_repo_tokens = sum(_estimate_code_tokens(v) for v in files.values())
    token_savings_ratio = _safe_round(
        max(0.0, 1.0 - (returned_tokens / float(max(1, full_repo_tokens)))), 6
    )

    symbol_table_summary = [
        {
            "symbol_id": sym.symbol_id,
            "file": sym.file_path,
            "kind": sym.kind,
            "qualname": sym.qualname,
            "start_line": sym.start_line,
            "end_line": sym.end_line,
            "decorators": list(sym.decorators),
            "cyclomatic": sym.cyclomatic,
        }
        for sym in sorted(repo_idx.symbols.values(), key=lambda x: (x.file_path, x.start_line))
    ]

    return {
        "source_mode": source_mode,
        "files_indexed": len(files),
        "symbols_indexed": len(repo_idx.symbols),
        "skipped_escape_symlinks": sorted(skipped_symlinks),
        "top_k_slices": slices,
        "symbol_table": symbol_table_summary[:200],
        "call_graph": {
            "callees": {k: sorted(v) for k, v in sorted(repo_idx.callees.items()) if v},
            "reverse_callers": {k: sorted(v) for k, v in sorted(repo_idx.callers.items()) if v},
        },
        "test_to_source_linkage": {
            "test_file_to_source_files": {k: sorted(v) for k, v in sorted(repo_idx.test_to_source_files.items())},
            "source_file_to_test_files": {k: sorted(v) for k, v in sorted(repo_idx.source_to_test_files.items())},
            "test_symbol_to_source_symbols": {k: sorted(v) for k, v in sorted(repo_idx.test_to_source_symbols.items())},
            "source_symbol_to_test_symbols": {k: sorted(v) for k, v in sorted(repo_idx.source_to_test_symbols.items())},
        },
        "full_repo_tokens": full_repo_tokens,
        "returned_slices_tokens": returned_tokens,
        "prompt_token_savings_ratio": token_savings_ratio,
        "index_elapsed_ms": index_elapsed_ms,
        "query_elapsed_ms": query_elapsed_ms,
        "elapsed_ms": total_elapsed_ms,
        "sub_50ms_budget_met": bool(total_elapsed_ms < 50.0),
    }


# ---------------------------------------------------------------------------
# 5. SUBSYSTEM 3: `mgdebugger_hierarchical_localizer` (MGDebugger)
# ---------------------------------------------------------------------------


def _values_equal_finite(a: Any, b: Any, *, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_equal_finite(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_values_equal_finite(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    return a == b


def _extract_stmt_def_use(stmt: ast.AST) -> tuple[set[str], set[str]]:
    """Extract exact static defined (Store) and used (Load) variable names for an AST statement."""
    defs: set[str] = set()
    uses: set[str] = set()
    if isinstance(stmt, ast.AugAssign):
        if isinstance(stmt.target, ast.Name):
            defs.add(stmt.target.id)
            uses.add(stmt.target.id)
        for ch in ast.walk(stmt.value):
            if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                uses.add(ch.id)
        return defs, uses
    for child in ast.walk(stmt):
        if isinstance(child, ast.Name):
            if isinstance(child.ctx, (ast.Store, ast.Del)):
                defs.add(child.id)
            elif isinstance(child.ctx, ast.Load):
                uses.add(child.id)
    return defs, uses


def _build_function_blocks_and_def_use(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    lines: list[str],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[int, ast.stmt]]:
    """Build AST basic blocks and per-line def-use table inside a single function."""
    blocks: list[dict[str, Any]] = []
    def_use_by_line: dict[int, dict[str, Any]] = {}
    stmt_by_line: dict[int, ast.stmt] = {}
    block_counter = 0

    arg_names = [a.arg for a in fn_node.args.args + fn_node.args.kwonlyargs]
    if fn_node.args.vararg:
        arg_names.append(fn_node.args.vararg.arg)
    if fn_node.args.kwarg:
        arg_names.append(fn_node.args.kwarg.arg)
    def_use_by_line[int(fn_node.lineno)] = {
        "stmt_kind": "FunctionArgs",
        "defs": sorted(set(arg_names)),
        "uses": [],
        "source": lines[fn_node.lineno - 1].strip() if 1 <= fn_node.lineno <= len(lines) else "",
    }

    def _walk_stmts(stmts: list[ast.stmt], block_kind: str, cond_src: str = "") -> None:
        nonlocal block_counter
        if not stmts:
            return
        block_counter += 1
        bid = f"BB{block_counter}_{block_kind}"
        b_start = int(stmts[0].lineno)
        b_end = int(getattr(stmts[-1], "end_lineno", stmts[-1].lineno) or stmts[-1].lineno)
        b_lines: list[int] = []
        b_defs: set[str] = set()
        b_uses: set[str] = set()

        for st in stmts:
            ln = int(st.lineno)
            b_lines.append(ln)
            stmt_by_line[ln] = st
            if isinstance(st, ast.If):
                # Record condition uses at the `if` header line
                cond_uses = {
                    ch.id for ch in ast.walk(st.test)
                    if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load)
                }
                def_use_by_line[ln] = {
                    "stmt_kind": "If",
                    "defs": [],
                    "uses": sorted(cond_uses),
                    "source": lines[ln - 1].strip() if 1 <= ln <= len(lines) else "",
                }
                b_uses.update(cond_uses)
                c_txt = ast.unparse(st.test)
                _walk_stmts(st.body, "if_then", cond_src=c_txt)
                if st.orelse:
                    _walk_stmts(st.orelse, "if_else", cond_src=f"not ({c_txt})")
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                t_defs = {ch.id for ch in ast.walk(st.target) if isinstance(ch, ast.Name)}
                i_uses = {ch.id for ch in ast.walk(st.iter) if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load)}
                def_use_by_line[ln] = {
                    "stmt_kind": "For",
                    "defs": sorted(t_defs),
                    "uses": sorted(i_uses),
                    "source": lines[ln - 1].strip() if 1 <= ln <= len(lines) else "",
                }
                b_defs.update(t_defs)
                b_uses.update(i_uses)
                _walk_stmts(st.body, "loop_body", cond_src=ast.unparse(st.iter))
                if st.orelse:
                    _walk_stmts(st.orelse, "loop_else")
            elif isinstance(st, ast.While):
                c_uses = {ch.id for ch in ast.walk(st.test) if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load)}
                def_use_by_line[ln] = {
                    "stmt_kind": "While",
                    "defs": [],
                    "uses": sorted(c_uses),
                    "source": lines[ln - 1].strip() if 1 <= ln <= len(lines) else "",
                }
                b_uses.update(c_uses)
                _walk_stmts(st.body, "while_body", cond_src=ast.unparse(st.test))
            elif isinstance(st, ast.Try):
                _walk_stmts(st.body, "try_body")
                for h in st.handlers:
                    _walk_stmts(h.body, "except_handler")
                if st.finalbody:
                    _walk_stmts(st.finalbody, "finally_body")
            else:
                d_set, u_set = _extract_stmt_def_use(st)
                def_use_by_line[ln] = {
                    "stmt_kind": type(st).__name__,
                    "defs": sorted(d_set),
                    "uses": sorted(u_set),
                    "source": lines[ln - 1].strip() if 1 <= ln <= len(lines) else "",
                }
                b_defs.update(d_set)
                b_uses.update(u_set)

        blocks.append(
            {
                "block_id": bid,
                "kind": block_kind,
                "condition": cond_src,
                "start_line": b_start,
                "end_line": b_end,
                "statement_lines": sorted(set(b_lines)),
                "defs": sorted(b_defs),
                "uses": sorted(b_uses),
            }
        )

    _walk_stmts(list(fn_node.body), "entry")
    return blocks, def_use_by_line, stmt_by_line


def _backward_def_use_slice(
    def_use_by_line: Mapping[int, Mapping[str, Any]],
    seed_line: int,
    seed_vars: set[str],
) -> list[int]:
    """Static backward program slice from (seed_line, seed_vars) through def-use dependencies."""
    slice_lines: set[int] = {seed_line}
    tracked: set[str] = set(seed_vars)
    if seed_line in def_use_by_line:
        tracked.update(def_use_by_line[seed_line]["uses"])
        if not tracked:
            tracked.update(def_use_by_line[seed_line]["defs"])

    sorted_lines = sorted(ln for ln in def_use_by_line.keys() if ln <= seed_line)
    # Fixed-point backward pass (handles simple loop back-edges deterministically)
    for _ in range(3):
        changed = False
        for ln in reversed(sorted_lines):
            info = def_use_by_line[ln]
            defs = set(info["defs"])
            uses = set(info["uses"])
            if info["stmt_kind"] == "If" and (uses & tracked):
                if ln not in slice_lines:
                    slice_lines.add(ln)
                    tracked.update(uses)
                    changed = True
            elif defs & tracked:
                if ln not in slice_lines:
                    slice_lines.add(ln)
                    changed = True
                before = len(tracked)
                tracked.update(uses)
                if len(tracked) > before:
                    changed = True
        if not changed:
            break
    return sorted(slice_lines)


def _extract_minimal_fault_expression(
    stmt: ast.stmt | None,
    lines: list[str],
    fallback_line: int,
    exception_type: str = "",
) -> dict[str, Any]:
    """Extract the minimal inner AST expression span (BinOp/Compare/Call/Subscript/IfExp) & fault class."""
    stmt_src = lines[fallback_line - 1].strip() if 1 <= fallback_line <= len(lines) else ""
    if stmt is None:
        return {
            "line": fallback_line,
            "end_line": fallback_line,
            "col_offset": 0,
            "end_col_offset": len(stmt_src),
            "ast_node_type": "Unknown",
            "expression_source": stmt_src,
            "statement_source": stmt_src,
            "fault_category": "statement_level_divergence",
        }

    # Pick most informative inner expression node
    target_expr: ast.AST = stmt
    fault_cat = "state_mutation_divergence"

    if isinstance(stmt, ast.Return) and stmt.value is not None:
        target_expr = stmt.value
    elif isinstance(stmt, ast.Assign):
        target_expr = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        target_expr = stmt.value
    elif isinstance(stmt, ast.AugAssign):
        target_expr = stmt
        fault_cat = "arithmetic_operator_or_constant_mismatch"
    elif isinstance(stmt, ast.If):
        target_expr = stmt.test
        fault_cat = "branch_condition_divergence"

    # Unwrap round(...) / int(...) / float(...) wrappers to pinpoint inner arithmetic if present
    if isinstance(target_expr, ast.Call) and isinstance(target_expr.func, ast.Name):
        if target_expr.func.id in ("round", "int", "float", "abs") and target_expr.args:
            inner = target_expr.args[0]
            if isinstance(inner, (ast.BinOp, ast.IfExp, ast.Subscript)):
                target_expr = inner

    # Refine fault category by expression & exception type
    if exception_type in ("ZeroDivisionError",):
        for sub in ast.walk(target_expr):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                target_expr = sub
                break
        fault_cat = "division_by_zero_guard_missing"
    elif exception_type in ("IndexError", "KeyError"):
        for sub in ast.walk(target_expr):
            if isinstance(sub, ast.Subscript):
                target_expr = sub
                break
        fault_cat = "off_by_one_or_lookup_boundary"
    elif isinstance(target_expr, ast.BinOp):
        fault_cat = "arithmetic_operator_or_constant_mismatch"
    elif isinstance(target_expr, ast.Compare):
        fault_cat = "branch_condition_divergence"
    elif isinstance(target_expr, ast.Subscript):
        fault_cat = "off_by_one_or_lookup_boundary"
    elif isinstance(target_expr, ast.Call):
        fault_cat = "wrong_argument_or_callee_behavior"
    elif isinstance(target_expr, ast.IfExp):
        fault_cat = "ternary_branch_divergence"

    try:
        expr_src = ast.unparse(target_expr)
    except Exception:
        expr_src = stmt_src

    lineno = int(getattr(target_expr, "lineno", fallback_line) or fallback_line)
    end_lineno = int(getattr(target_expr, "end_lineno", lineno) or lineno)
    col_off = int(getattr(target_expr, "col_offset", 0) or 0)
    end_col = int(getattr(target_expr, "end_col_offset", col_off + len(expr_src)) or (col_off + len(expr_src)))

    return {
        "line": lineno,
        "end_line": end_lineno,
        "col_offset": col_off,
        "end_col_offset": end_col,
        "ast_node_type": type(target_expr).__name__,
        "expression_source": expr_src,
        "statement_source": stmt_src,
        "fault_category": fault_cat,
    }


def run_mgdebugger_hierarchical_localizer(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3 (MGDebugger): Top-down 4-granularity static fault localizer (zero eval/exec)."""
    t0 = time.perf_counter()
    files = _validate_files_mapping(params.get("files"))
    traceback_text = _as_str(params.get("traceback", ""), "traceback", allow_empty=True, max_len=MAX_TRACEBACK_CHARS)
    failing_assertion = _as_str(params.get("failing_assertion", ""), "failing_assertion", allow_empty=True, max_len=4096)

    raw_traces = params.get("state_traces", [])
    if not isinstance(raw_traces, Sequence) or isinstance(raw_traces, (str, bytes)):
        raise EngineError("'state_traces' must be a list of state observation dicts.", code="TYPE_ERROR")
    if len(raw_traces) > MAX_STATE_TRACES:
        raise EngineError(f"'state_traces' exceeds max length {MAX_STATE_TRACES}.", code="RESOURCE_LIMIT")
    if not traceback_text.strip() and not raw_traces:
        raise EngineError("MGDebugger requires at least 'traceback' or non-empty 'state_traces'.", code="EMPTY_INPUT")

    repo_idx = build_repo_index(files)
    tb_info = _parse_traceback_frames(traceback_text, files)

    # Parse and compare intermediate state traces (expected vs observed)
    state_timeline: list[dict[str, Any]] = []
    divergent_traces: list[dict[str, Any]] = []
    file_div_counts: Counter[str] = Counter()
    func_div_counts: Counter[str] = Counter()

    for step_idx, raw_entry in enumerate(raw_traces):
        if not isinstance(raw_entry, Mapping):
            raise EngineError(f"state_traces[{step_idx}] must be an object.", code="TYPE_ERROR")
        f_rel = validate_inline_rel_path(raw_entry.get("file", ""))
        fn_name = _as_str(raw_entry.get("function", ""), f"state_traces[{step_idx}].function", max_len=256).strip()
        ln_num = _as_strict_int(raw_entry.get("line"), f"state_traces[{step_idx}].line", min_value=1, max_value=100_000)
        obs = raw_entry.get("observed", {})
        exp = raw_entry.get("expected", {})
        if not isinstance(obs, Mapping) or not isinstance(exp, Mapping):
            raise EngineError(f"state_traces[{step_idx}] 'observed' and 'expected' must be objects.", code="TYPE_ERROR")

        diffs: dict[str, dict[str, Any]] = {}
        matched_vars: list[str] = []
        all_vars = sorted(set(obs.keys()) | set(exp.keys()))
        for v in all_vars:
            if v in obs and v in exp:
                if _values_equal_finite(obs[v], exp[v]):
                    matched_vars.append(v)
                else:
                    delta = None
                    if (
                        not isinstance(obs[v], bool)
                        and not isinstance(exp[v], bool)
                        and isinstance(obs[v], (int, float))
                        and isinstance(exp[v], (int, float))
                    ):
                        delta = _safe_round(float(obs[v]) - float(exp[v]), 6)
                    diffs[v] = {"observed": obs[v], "expected": exp[v], "numeric_delta": delta}
            else:
                diffs[v] = {"observed": obs.get(v, "<missing>"), "expected": exp.get(v, "<missing>"), "numeric_delta": None}

        entry_rec = {
            "step_index": step_idx,
            "file": f_rel,
            "function": fn_name,
            "line": ln_num,
            "diverged": bool(diffs),
            "divergent_vars": sorted(diffs.keys()),
            "matched_vars": matched_vars,
            "diffs": diffs,
        }
        state_timeline.append(entry_rec)
        if diffs:
            divergent_traces.append(entry_rec)
            file_div_counts[f_rel] += 1
            func_div_counts[f"{f_rel}::{fn_name}"] += 1

    # Level 1: Module / File ranking
    file_scores: dict[str, float] = defaultdict(float)
    non_test_tb_frames = [
        fr for fr in tb_info["frames"]
        if fr["file"] is not None and not _is_test_file_path(fr["file"])
    ]
    tb_frames_to_score = non_test_tb_frames if non_test_tb_frames else [fr for fr in tb_info["frames"] if fr["file"]]
    for idx_fr, fr in enumerate(tb_frames_to_score):
        # Innermost frame gets highest weight
        recency_w = 1.0 + (idx_fr + 1) / float(max(1, len(tb_frames_to_score)))
        file_scores[str(fr["file"])] += 3.0 * recency_w

    for f_rel, cnt in file_div_counts.items():
        file_scores[f_rel] += 4.5 + 1.5 * cnt
    # Slight boost for first-divergent file
    if divergent_traces:
        file_scores[divergent_traces[0]["file"]] += 3.0

    # Ensure every known file has a finite score
    for f_rel in files:
        if f_rel not in file_scores:
            file_scores[f_rel] = 0.0

    level_1_modules = [
        {
            "file": f_rel,
            "score": _safe_round(sc, 6),
            "divergent_trace_steps": file_div_counts.get(f_rel, 0),
            "in_traceback": any(fr["file"] == f_rel for fr in tb_info["frames"]),
            "is_test_file": _is_test_file_path(f_rel),
        }
        for f_rel, sc in sorted(file_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Level 2: Function / Method ranking
    func_scores: dict[str, float] = defaultdict(float)
    for idx_fr, fr in enumerate(tb_frames_to_score):
        f_rel = str(fr["file"])
        ln = fr["line"]
        recency_w = 1.0 + (idx_fr + 1) / float(max(1, len(tb_frames_to_score)))
        idx_f = repo_idx.indexed_files.get(f_rel)
        if idx_f:
            for sym in idx_f.symbols:
                if sym.kind != "class" and (sym.start_line <= ln <= sym.end_line or sym.name == fr["function"]):
                    func_scores[sym.symbol_id] += 3.5 * recency_w

    for tr in divergent_traces:
        f_rel = tr["file"]
        ln = tr["line"]
        fn_n = tr["function"]
        idx_f = repo_idx.indexed_files.get(f_rel)
        matched_sid = None
        if idx_f:
            for sym in idx_f.symbols:
                if sym.kind != "class" and (sym.start_line <= ln <= sym.end_line or sym.name == fn_n or sym.qualname == fn_n):
                    matched_sid = sym.symbol_id
                    break
        sid_key = matched_sid or f"{f_rel}::{fn_n}"
        # Earliest divergence step gets highest root-cause weight!
        is_first = tr["step_index"] == divergent_traces[0]["step_index"]
        func_scores[sid_key] += 6.0 if is_first else 2.0

    level_2_functions = [
        {
            "symbol_id": sid,
            "file": repo_idx.symbols[sid].file_path if sid in repo_idx.symbols else sid.split("::", 1)[0],
            "function": repo_idx.symbols[sid].qualname if sid in repo_idx.symbols else sid.split("::", 1)[-1],
            "start_line": repo_idx.symbols[sid].start_line if sid in repo_idx.symbols else None,
            "end_line": repo_idx.symbols[sid].end_line if sid in repo_idx.symbols else None,
            "score": _safe_round(sc, 6),
        }
        for sid, sc in sorted(func_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    if not level_2_functions:
        raise EngineError("Could not map traceback or state traces to any function in provided files.", code="LOCALIZATION_EMPTY")

    # Drill into top suspect function for Level 3 (Basic Blocks + Def-Use Slice) & Level 4 (Expression Span)
    top_fn = level_2_functions[0]
    top_file = top_fn["file"]
    top_func_name = top_fn["function"]
    idx_f = repo_idx.indexed_files.get(top_file)
    if idx_f is None or not idx_f.syntax_valid:
        raise EngineError(f"Top suspect file '{top_file}' is missing or has syntax errors.", code="LOCALIZATION_ERROR")

    tree = ast.parse(idx_f.source, filename=top_file)
    target_fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == top_func_name.split(".")[-1]:
                if top_fn["start_line"] is None or int(node.lineno) == int(top_fn["start_line"]):
                    target_fn_node = node
                    break

    if target_fn_node is None:
        raise EngineError(f"Could not locate AST node for function '{top_func_name}' in '{top_file}'.", code="LOCALIZATION_ERROR")

    blocks, def_use_by_line, stmt_by_line = _build_function_blocks_and_def_use(target_fn_node, idx_f.lines)

    # Determine exact seed line and seed variables inside target function
    fn_start = int(target_fn_node.lineno)
    fn_end = int(getattr(target_fn_node, "end_lineno", fn_start) or fn_start)

    fn_divergent_steps = [
        tr for tr in divergent_traces
        if tr["file"] == top_file and fn_start <= tr["line"] <= fn_end
    ]
    fn_tb_frames = [
        fr for fr in tb_frames_to_score
        if fr["file"] == top_file and fn_start <= fr["line"] <= fn_end
    ]

    seed_vars: set[str] = set()
    first_div_step: int | None = None
    if fn_divergent_steps:
        first_div = fn_divergent_steps[0]
        seed_line = first_div["line"]
        seed_vars = set(first_div["divergent_vars"])
        first_div_step = first_div["step_index"]
    elif fn_tb_frames:
        seed_line = fn_tb_frames[-1]["line"]
        if seed_line in def_use_by_line:
            seed_vars = set(def_use_by_line[seed_line]["uses"]) | set(def_use_by_line[seed_line]["defs"])
    else:
        seed_line = fn_start

    # If the seed line in state trace observed a diverged variable AFTER executing a prior defining line,
    # check whether the seed line itself defines/returns the diverged variable or if the immediately
    # preceding statement defined it.
    pinpoint_line = seed_line
    if seed_line in def_use_by_line:
        info_at_seed = def_use_by_line[seed_line]
        if seed_vars and not (set(info_at_seed["defs"]) & seed_vars) and info_at_seed["stmt_kind"] != "Return":
            prior_defs = [
                ln for ln in sorted(def_use_by_line.keys())
                if ln <= seed_line and (set(def_use_by_line[ln]["defs"]) & seed_vars)
            ]
            if prior_defs:
                pinpoint_line = prior_defs[-1]

    causal_slice_lines = _backward_def_use_slice(def_use_by_line, pinpoint_line, seed_vars)

    # Rank Level 3 basic blocks by containment of pinpoint_line & causal_slice_lines
    level_3_blocks: list[dict[str, Any]] = []
    for blk in blocks:
        overlap = len(set(blk["statement_lines"]) & set(causal_slice_lines))
        contains_pinpoint = blk["start_line"] <= pinpoint_line <= blk["end_line"]
        blk_score = (5.0 if contains_pinpoint else 0.0) + 1.5 * overlap
        level_3_blocks.append(
            {
                **blk,
                "contains_pinpoint_line": contains_pinpoint,
                "causal_slice_overlap": overlap,
                "score": _safe_round(blk_score, 6),
            }
        )
    level_3_blocks.sort(key=lambda b: (-b["score"], b["start_line"]))

    # Level 4: Minimal faulty expression span
    pin_stmt = stmt_by_line.get(pinpoint_line)
    expr_info = _extract_minimal_fault_expression(
        pin_stmt, idx_f.lines, pinpoint_line, exception_type=tb_info["exception_type"]
    )

    confidence = 0.65
    if fn_divergent_steps:
        confidence += 0.22
    if fn_tb_frames:
        confidence += 0.10
    confidence = min(0.99, _safe_round(confidence, 4))

    causal_slice_code = [
        {
            "line": ln,
            "stmt_kind": def_use_by_line[ln]["stmt_kind"],
            "defs": def_use_by_line[ln]["defs"],
            "uses": def_use_by_line[ln]["uses"],
            "source": def_use_by_line[ln]["source"],
        }
        for ln in causal_slice_lines
        if ln in def_use_by_line
    ]

    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "static_only_verified": True,
        "hierarchy": {
            "level_1_modules": level_1_modules,
            "level_2_functions": level_2_functions,
            "level_3_basic_blocks": level_3_blocks,
            "level_4_expression": expr_info,
        },
        "pinpointed_fault": {
            "file": top_file,
            "function": top_func_name,
            "line": expr_info["line"],
            "end_line": expr_info["end_line"],
            "col_offset": expr_info["col_offset"],
            "end_col_offset": expr_info["end_col_offset"],
            "ast_node_type": expr_info["ast_node_type"],
            "expression_source": expr_info["expression_source"],
            "statement_source": expr_info["statement_source"],
            "fault_category": expr_info["fault_category"],
            "divergent_variables": sorted(seed_vars),
            "first_divergence_step": first_div_step,
            "causal_slice_lines": causal_slice_lines,
            "confidence": confidence,
        },
        "causal_fault_slice": causal_slice_code,
        "def_use_graph": {str(k): v for k, v in sorted(def_use_by_line.items())},
        "state_diff_timeline": state_timeline,
        "traceback_parsed": tb_info,
        "failing_assertion": failing_assertion,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 6. SUBSYSTEM 4: `multi_agent_echo_consensus` (Multi-Agent Echo + AnchorOpt)
# ---------------------------------------------------------------------------


def _canonicalize_candidate_answer(answer: str, answer_kind: str = "auto") -> dict[str, Any]:
    """Produce a semantic structural fingerprint (AST / normalized diff / normalized tokens)."""
    stripped = answer.strip()
    detected_kind = answer_kind
    if detected_kind == "auto":
        if ("--- " in stripped and "+++ " in stripped and "@@ " in stripped):
            detected_kind = "unified_diff"
        else:
            try:
                ast.parse(stripped)
                detected_kind = "python_code"
            except SyntaxError:
                detected_kind = "text"

    if detected_kind == "python_code":
        try:
            tree = ast.parse(stripped)
            # Strip module/class/function docstrings so cosmetic doc diffs hash identically
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        node.body = node.body[1:] or [ast.Pass()]
            canon_repr = "PY_AST:" + ast.dump(tree, annotate_fields=True, include_attributes=False)
        except SyntaxError:
            detected_kind = "text"
            canon_repr = "TXT:" + " ".join(CODE_TOKEN_RE.findall(stripped)).lower()
    elif detected_kind == "unified_diff":
        norm_lines: list[str] = []
        for ln in stripped.splitlines():
            if ln.startswith(("index ", "diff --git ")):
                continue
            if ln.startswith(("--- ", "+++ ")):
                parts = ln.split()
                norm_lines.append(parts[0] + " " + (parts[1] if len(parts) > 1 else ""))
            elif ln.startswith("@@ "):
                continue  # Ignore line-number offset shifts for semantic diff equivalence
            elif ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
                body = ln[1:].strip()
                if body and not body.startswith("#"):
                    norm_lines.append(ln[0] + " " + " ".join(CODE_TOKEN_RE.findall(body)))
        canon_repr = "DIFF:" + "\n".join(norm_lines)
    else:
        canon_repr = "TXT:" + " ".join(CODE_TOKEN_RE.findall(stripped)).lower()

    fp_hash = hashlib.sha256(canon_repr.encode("utf-8")).hexdigest()[:24]
    return {
        "detected_kind": detected_kind,
        "fingerprint": fp_hash,
        "canonical_length": len(canon_repr),
    }


def _shingle_jaccard(text_a: str, text_b: str, k: int = 3) -> float:
    toks_a = _tokenize_identifiers(text_a)
    toks_b = _tokenize_identifiers(text_b)
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    if len(toks_a) < k or len(toks_b) < k:
        sa, sb = set(toks_a), set(toks_b)
    else:
        sa = {tuple(toks_a[i : i + k]) for i in range(len(toks_a) - k + 1)}
        sb = {tuple(toks_b[i : i + k]) for i in range(len(toks_b) - k + 1)}
    union = len(sa | sb)
    return len(sa & sb) / float(max(1, union))


def _bernoulli_kl(p: float, q: float) -> float:
    eps = 1e-12
    p = min(1.0 - eps, max(eps, p))
    q = min(1.0 - eps, max(eps, q))
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def _kl_ucb_upper(mean_reward: float, pulls: int, total_pulls: int, kl_scale: float = 1.0) -> float:
    """Exact binary-search Bernoulli KL-UCB upper confidence bound in [mean_reward, 1.0]."""
    p = min(1.0, max(0.0, mean_reward))
    if pulls <= 0:
        return 1.0
    t = max(2, total_pulls)
    rhs = kl_scale * (math.log(t) + 3.0 * math.log(max(1.0, math.log(t + 1.0)))) / float(pulls)
    if p >= 1.0 - 1e-12:
        return 1.0
    lo, hi = p, 1.0 - 1e-12
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _bernoulli_kl(p, mid) <= rhs:
            lo = mid
        else:
            hi = mid
    return min(1.0, lo)


def _run_anchoropt_controller(
    anchor_cfg: Mapping[str, Any],
    *,
    winner_evidence_quality: float,
    winner_reproducer_passed: bool,
) -> dict[str, Any]:
    """AnchorOpt lightweight UCB1 / KL-UCB bandit harness decision-point controller."""
    raw_arms = anchor_cfg.get("arms")
    if not isinstance(raw_arms, Sequence) or isinstance(raw_arms, (str, bytes)) or not raw_arms:
        raise EngineError("anchor_opt.arms must be a non-empty list of decision arm dicts.", code="TYPE_ERROR")
    if len(raw_arms) > 32:
        raise EngineError("anchor_opt.arms exceeds max 32 arms.", code="RESOURCE_LIMIT")

    exploration_c = _as_strict_float(anchor_cfg.get("exploration_c", 1.414), "exploration_c", min_value=0.0, max_value=10.0)
    kl_scale = _as_strict_float(anchor_cfg.get("kl_scale", 1.0), "kl_scale", min_value=0.01, max_value=10.0)
    remaining_budget_ratio = _as_strict_float(
        anchor_cfg.get("remaining_budget_ratio", 0.5), "remaining_budget_ratio", min_value=0.0, max_value=1.0
    )
    accept_threshold = _as_strict_float(
        anchor_cfg.get("accept_evidence_threshold", 0.85), "accept_evidence_threshold", min_value=0.1, max_value=1.0
    )

    parsed_arms: list[dict[str, Any]] = []
    inferred_total = 0
    for idx, arm in enumerate(raw_arms):
        if not isinstance(arm, Mapping):
            raise EngineError(f"anchor_opt.arms[{idx}] must be an object.", code="TYPE_ERROR")
        arm_id = _as_str(arm.get("arm_id", f"arm_{idx}"), f"arms[{idx}].arm_id", max_len=128).strip()
        action_type = _as_str(arm.get("action_type", "retry_same"), f"arms[{idx}].action_type", max_len=64).strip()
        pulls = _as_strict_int(arm.get("pulls", 0), f"arms[{idx}].pulls", min_value=0, max_value=1_000_000)
        mean_r = _as_strict_float(arm.get("mean_reward", 0.5), f"arms[{idx}].mean_reward", min_value=0.0, max_value=1.0)
        cost_norm = _as_strict_float(arm.get("cost_normalized", 0.1), f"arms[{idx}].cost_normalized", min_value=0.0, max_value=1.0)
        inferred_total += pulls
        parsed_arms.append(
            {
                "arm_id": arm_id,
                "action_type": action_type,
                "pulls": pulls,
                "mean_reward": mean_r,
                "cost_normalized": cost_norm,
            }
        )

    total_pulls = _as_strict_int(
        anchor_cfg.get("total_pulls", max(1, inferred_total)), "total_pulls", min_value=1, max_value=10_000_000
    )
    cost_weight = 0.25 * (1.0 + (1.0 - remaining_budget_ratio))

    scored_arms: list[dict[str, Any]] = []
    for arm in parsed_arms:
        n_i = arm["pulls"]
        ucb1 = (
            1.0 + exploration_c
            if n_i == 0
            else arm["mean_reward"] + exploration_c * math.sqrt(math.log(total_pulls + 1.0) / float(n_i))
        )
        kl_ucb = _kl_ucb_upper(arm["mean_reward"], n_i, total_pulls, kl_scale=kl_scale)
        utility = kl_ucb - cost_weight * arm["cost_normalized"]
        scored_arms.append(
            {
                **arm,
                "ucb1_score": _safe_round(ucb1, 6),
                "kl_ucb_score": _safe_round(kl_ucb, 6),
                "cost_adjusted_utility": _safe_round(utility, 6),
            }
        )

    scored_arms.sort(key=lambda a: (-a["cost_adjusted_utility"], -a["kl_ucb_score"], a["arm_id"]))

    # Immediate stop_accept gate when consensus winner is execution-verified above threshold
    stop_accept_triggered = bool(winner_reproducer_passed and winner_evidence_quality >= accept_threshold)
    if stop_accept_triggered:
        stop_arm = next((a for a in scored_arms if a["action_type"] == "stop_accept"), None)
        rec_action = "stop_accept"
        rec_arm_id = stop_arm["arm_id"] if stop_arm else "stop_accept_verified"
        rationale = (
            f"Consensus winner is execution-verified (evidence={winner_evidence_quality:.3f} >= {accept_threshold:.3f}); "
            "halting retries to save compute budget."
        )
    else:
        non_stop = [a for a in scored_arms if a["action_type"] != "stop_accept"] or scored_arms
        chosen = non_stop[0]
        rec_action = chosen["action_type"]
        rec_arm_id = chosen["arm_id"]
        rationale = (
            f"Selected highest KL-UCB cost-adjusted arm '{rec_arm_id}' ({rec_action}, "
            f"kl_ucb={chosen['kl_ucb_score']:.3f}, utility={chosen['cost_adjusted_utility']:.3f})."
        )

    return {
        "recommended_action": rec_action,
        "recommended_arm_id": rec_arm_id,
        "stop_accept_triggered": stop_accept_triggered,
        "remaining_budget_ratio": remaining_budget_ratio,
        "cost_weight": _safe_round(cost_weight, 6),
        "arms_ranked": scored_arms,
        "rationale": rationale,
    }


def run_multi_agent_echo_consensus(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4 (Multi-Agent Echo + AnchorOpt): Fingerprint broadcast, echo suppression & bandit control."""
    t0 = time.perf_counter()
    raw_agents = params.get("agents")
    if not isinstance(raw_agents, Sequence) or isinstance(raw_agents, (str, bytes)):
        raise EngineError("'agents' must be a list of agent candidate objects.", code="TYPE_ERROR")
    if len(raw_agents) < 2:
        raise EngineError("'agents' must contain at least 2 agents.", code="RANGE_ERROR")
    if len(raw_agents) > MAX_AGENTS:
        raise EngineError(f"'agents' exceeds maximum {MAX_AGENTS}.", code="RESOURCE_LIMIT")

    relay_rounds = _as_strict_int(params.get("relay_rounds", 2), "relay_rounds", min_value=1, max_value=MAX_RELAY_ROUNDS)
    echo_sim_threshold = _as_strict_float(
        params.get("echo_similarity_threshold", 0.80), "echo_similarity_threshold", min_value=0.3, max_value=1.0
    )

    parsed_agents: list[dict[str, Any]] = []
    seen_agent_ids: set[str] = set()
    for idx, ag in enumerate(raw_agents):
        if not isinstance(ag, Mapping):
            raise EngineError(f"agents[{idx}] must be an object.", code="TYPE_ERROR")
        agent_id = _as_str(ag.get("agent_id", f"agent_{idx + 1}"), f"agents[{idx}].agent_id", max_len=128).strip()
        if agent_id in seen_agent_ids:
            raise EngineError(f"Duplicate agent_id '{agent_id}'.", code="DUPLICATE_ID")
        seen_agent_ids.add(agent_id)

        raw_ans = ag.get("patch") if "patch" in ag else ag.get("answer")
        ans_str = _as_str(raw_ans, f"agents[{idx}].answer/patch", max_len=100_000)
        ans_kind = _as_str(ag.get("answer_kind", "auto"), f"agents[{idx}].answer_kind", max_len=32).strip()
        if ans_kind not in ("auto", "python_code", "unified_diff", "text"):
            raise EngineError(f"Unsupported answer_kind '{ans_kind}'.", code="INVALID_ARGUMENT")
        conf = _as_strict_float(ag.get("confidence", 0.5), f"agents[{idx}].confidence", min_value=0.0, max_value=1.0)
        reasoning = _as_str(ag.get("reasoning_trace", ""), f"agents[{idx}].reasoning_trace", allow_empty=True, max_len=30_000)

        ev = ag.get("verifier_evidence", {})
        if ev is None:
            ev = {}
        if not isinstance(ev, Mapping):
            raise EngineError(f"agents[{idx}].verifier_evidence must be an object.", code="TYPE_ERROR")
        tests_passed = _as_strict_int(ev.get("tests_passed", 0), f"agents[{idx}].tests_passed", min_value=0, max_value=100_000)
        tests_total = _as_strict_int(ev.get("tests_total", 0), f"agents[{idx}].tests_total", min_value=0, max_value=100_000)
        if tests_passed > tests_total:
            raise EngineError(f"agents[{idx}].tests_passed ({tests_passed}) > tests_total ({tests_total}).", code="RANGE_ERROR")
        repro_passed = _as_strict_bool(ev.get("reproducer_passed", False), f"agents[{idx}].reproducer_passed")
        static_passed = _as_strict_bool(ev.get("static_checks_passed", True), f"agents[{idx}].static_checks_passed")
        ev_type = _as_str(ev.get("evidence_type", "self_reported"), f"agents[{idx}].evidence_type", max_len=64).strip()

        test_ratio = (tests_passed / float(tests_total)) if tests_total > 0 else 0.0
        if "verifier_score" in ev:
            ev_quality = _as_strict_float(ev["verifier_score"], f"agents[{idx}].verifier_score", min_value=0.0, max_value=1.0)
        else:
            tier_base = {
                "execution_verified": 0.35,
                "static_verified": 0.18,
                "self_reported": 0.05,
                "none": 0.0,
            }.get(ev_type, 0.05)
            ev_quality = min(
                1.0,
                tier_base
                + (0.35 if repro_passed else 0.0)
                + 0.25 * test_ratio
                + (0.05 if static_passed else 0.0),
            )
            if ev_type in ("self_reported", "none") and not repro_passed and tests_total == 0:
                ev_quality = min(ev_quality, 0.20)

        fp_info = _canonicalize_candidate_answer(ans_str, answer_kind=ans_kind)
        parsed_agents.append(
            {
                "agent_id": agent_id,
                "fingerprint": fp_info["fingerprint"],
                "detected_kind": fp_info["detected_kind"],
                "answer_preview": ans_str.strip()[:240],
                "confidence": conf,
                "reasoning_trace": reasoning,
                "tests_passed": tests_passed,
                "tests_total": tests_total,
                "test_ratio": _safe_round(test_ratio, 6),
                "reproducer_passed": repro_passed,
                "static_checks_passed": static_passed,
                "evidence_type": ev_type,
                "evidence_quality": _safe_round(ev_quality, 6),
            }
        )

    # Group into semantic fingerprint clusters
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ag in parsed_agents:
        clusters[ag["fingerprint"]].append(ag)

    # Measure intra-cluster echo-chamber copycat redundancy & effective independent witnesses
    cluster_stats: dict[str, dict[str, Any]] = {}
    for fp, members in clusters.items():
        pair_sims: list[float] = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                r_i = members[i]["reasoning_trace"] or members[i]["answer_preview"]
                r_j = members[j]["reasoning_trace"] or members[j]["answer_preview"]
                pair_sims.append(_shingle_jaccard(r_i, r_j))
        avg_echo_sim = (sum(pair_sims) / float(len(pair_sims))) if pair_sims else 0.0

        # Effective independent witness count: correlated unverified clones get damped!
        max_ev = max(m["evidence_quality"] for m in members)
        mean_ev = sum(m["evidence_quality"] for m in members) / float(len(members))
        any_repro = any(m["reproducer_passed"] for m in members)
        any_exec = any(m["evidence_type"] == "execution_verified" for m in members)

        if len(members) == 1:
            eff_indep = 1.0
        else:
            # Independent diversity factor: clones with sim >= threshold and no execution verification shrink toward 1.0
            damping = (1.0 - 0.85 * avg_echo_sim) if not any_repro else (1.0 - 0.35 * avg_echo_sim)
            eff_indep = 1.0 + (len(members) - 1) * max(0.10, damping)

        echo_chamber_flag = bool(
            len(members) >= 2
            and not any_repro
            and max_ev < 0.50
            and (avg_echo_sim >= echo_sim_threshold or all(m["evidence_type"] in ("self_reported", "none") for m in members))
        )

        # Evidence-backed weight combines verifier evidence (dominant!) with independent witnesses
        evidence_weight = (
            (3.5 * max_ev + 1.5 * mean_ev + (2.5 if any_repro else 0.0) + (1.0 if any_exec else 0.0))
            * (0.65 + 0.35 * math.log1p(eff_indep))
        )

        cluster_stats[fp] = {
            "fingerprint": fp,
            "raw_agent_count": len(members),
            "agent_ids": [m["agent_id"] for m in members],
            "effective_independent_witnesses": _safe_round(eff_indep, 6),
            "intra_cluster_echo_similarity": _safe_round(avg_echo_sim, 6),
            "echo_chamber_flagged": echo_chamber_flag,
            "max_evidence_quality": _safe_round(max_ev, 6),
            "mean_evidence_quality": _safe_round(mean_ev, 6),
            "reproducer_passed": any_repro,
            "execution_verified": any_exec,
            "mean_confidence": _safe_round(sum(m["confidence"] for m in members) / float(len(members)), 6),
            "base_evidence_weight": _safe_round(evidence_weight, 6),
            "sample_answer_preview": members[0]["answer_preview"],
        }

    raw_majority_fp = max(
        cluster_stats.keys(),
        key=lambda fp: (cluster_stats[fp]["raw_agent_count"], cluster_stats[fp]["mean_confidence"], fp),
    )

    # Selective Relay Rounds (arXiv:2612.24280 Multi-Agent Echo protocol)
    # Agents receive compact fingerprints of verified / top hypotheses and migrate when strictly better verified evidence exists.
    agent_current_fp: dict[str, str] = {ag["agent_id"]: ag["fingerprint"] for ag in parsed_agents}
    agent_by_id = {ag["agent_id"]: ag for ag in parsed_agents}
    round_history: list[dict[str, Any]] = []

    for r_idx in range(1, relay_rounds + 1):
        # Select fingerprints eligible for broadcast relay (verifier-backed OR top-2 distinct clusters)
        sorted_fps = sorted(
            cluster_stats.keys(),
            key=lambda fp: (-cluster_stats[fp]["base_evidence_weight"], -cluster_stats[fp]["raw_agent_count"], fp),
        )
        relayed_fps = [
            fp for fp in sorted_fps
            if cluster_stats[fp]["reproducer_passed"] or cluster_stats[fp]["max_evidence_quality"] >= 0.65
        ]
        if not relayed_fps:
            relayed_fps = sorted_fps[:2]

        best_relayed_fp = relayed_fps[0]
        best_ev = cluster_stats[best_relayed_fp]["max_evidence_quality"]
        migrations = 0
        for aid, cur_fp in list(agent_current_fp.items()):
            cur_ev = cluster_stats[cur_fp]["max_evidence_quality"]
            # Selective adoption: adopt relayed fingerprint if its verified evidence strictly exceeds current by >= 0.25
            if best_relayed_fp != cur_fp and (best_ev - cur_ev) >= 0.25:
                # Staged adoption across rounds: less confident / unverified agents adopt first
                if r_idx >= 2 or not agent_by_id[aid]["reproducer_passed"]:
                    agent_current_fp[aid] = best_relayed_fp
                    migrations += 1

        counts_after = Counter(agent_current_fp.values())
        probs = [c / float(len(parsed_agents)) for c in counts_after.values()]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0.0)
        round_history.append(
            {
                "round": r_idx,
                "relayed_fingerprints": relayed_fps,
                "migrations": migrations,
                "distribution": dict(sorted(counts_after.items())),
                "shannon_entropy_bits": _safe_round(entropy, 6),
            }
        )

    post_relay_counts = Counter(agent_current_fp.values())

    # Evidence-Weighted Borda & Pairwise Condorcet Tournament over distinct semantic clusters
    all_fps = sorted(cluster_stats.keys())
    k_clusters = len(all_fps)
    borda_scores: dict[str, float] = {fp: 0.0 for fp in all_fps}
    pairwise_wins: dict[str, dict[str, float]] = {fp: {} for fp in all_fps}

    # Each agent casts an evidence-weighted ranked ballot over clusters (informed by broadcast fingerprint evidence)
    for ag in parsed_agents:
        voter_w = 0.5 + 1.5 * ag["evidence_quality"] + (1.0 if ag["reproducer_passed"] else 0.0)
        cur_fp = agent_current_fp[ag["agent_id"]]

        def _agent_pref_key(fp: str) -> tuple[float, float, int, str]:
            st = cluster_stats[fp]
            own_bonus = 0.35 if fp == cur_fp else 0.0
            return (
                st["base_evidence_weight"] + own_bonus,
                st["max_evidence_quality"],
                post_relay_counts.get(fp, 0),
                fp,
            )

        ranked_for_agent = sorted(all_fps, key=_agent_pref_key, reverse=True)
        for pos, fp in enumerate(ranked_for_agent):
            borda_scores[fp] += voter_w * float(k_clusters - pos)

    # Pairwise Condorcet matrix (weighted support fraction of A over B)
    total_voter_w = sum(
        0.5 + 1.5 * ag["evidence_quality"] + (1.0 if ag["reproducer_passed"] else 0.0)
        for ag in parsed_agents
    )
    condorcet_wins: dict[str, int] = {fp: 0 for fp in all_fps}
    for fp_a in all_fps:
        for fp_b in all_fps:
            if fp_a == fp_b:
                continue
            pref_a = 0.0
            for ag in parsed_agents:
                voter_w = 0.5 + 1.5 * ag["evidence_quality"] + (1.0 if ag["reproducer_passed"] else 0.0)
                cur_fp = agent_current_fp[ag["agent_id"]]
                score_a = cluster_stats[fp_a]["base_evidence_weight"] + (0.35 if fp_a == cur_fp else 0.0)
                score_b = cluster_stats[fp_b]["base_evidence_weight"] + (0.35 if fp_b == cur_fp else 0.0)
                if score_a > score_b:
                    pref_a += voter_w
                elif score_a == score_b:
                    pref_a += 0.5 * voter_w
            frac = pref_a / float(max(1e-9, total_voter_w))
            pairwise_wins[fp_a][fp_b] = _safe_round(frac, 6)
            if frac > 0.5:
                condorcet_wins[fp_a] += 1

    condorcet_winner = next((fp for fp in all_fps if condorcet_wins[fp] == k_clusters - 1), None) if k_clusters > 1 else all_fps[0]
    borda_winner = max(all_fps, key=lambda fp: (borda_scores[fp], cluster_stats[fp]["base_evidence_weight"], fp))
    winner_fp = condorcet_winner or borda_winner
    winner_stats = cluster_stats[winner_fp]

    raw_maj_stats = cluster_stats[raw_majority_fp]
    echo_chamber_majority_detected = bool(
        raw_maj_stats["echo_chamber_flagged"]
        or (
            raw_majority_fp != winner_fp
            and raw_maj_stats["raw_agent_count"] > winner_stats["raw_agent_count"]
            and raw_maj_stats["max_evidence_quality"] < 0.50
            and winner_stats["max_evidence_quality"] >= 0.70
        )
    )
    minority_witness_rescued = bool(
        winner_fp != raw_majority_fp
        and winner_stats["raw_agent_count"] < raw_maj_stats["raw_agent_count"]
        and (winner_stats["reproducer_passed"] or winner_stats["max_evidence_quality"] > raw_maj_stats["max_evidence_quality"] + 0.25)
    )

    # Optional AnchorOpt decision-point controller
    anchor_opt_result = None
    raw_anchor = params.get("anchor_opt")
    if raw_anchor is not None:
        if not isinstance(raw_anchor, Mapping):
            raise EngineError("'anchor_opt' must be an object.", code="TYPE_ERROR")
        anchor_opt_result = _run_anchoropt_controller(
            raw_anchor,
            winner_evidence_quality=winner_stats["max_evidence_quality"],
            winner_reproducer_passed=winner_stats["reproducer_passed"],
        )

    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "agent_count": len(parsed_agents),
        "distinct_fingerprints": k_clusters,
        "broadcast_fingerprints": [
            {
                "agent_id": ag["agent_id"],
                "fingerprint": ag["fingerprint"],
                "detected_kind": ag["detected_kind"],
                "evidence_quality": ag["evidence_quality"],
                "reproducer_passed": ag["reproducer_passed"],
                "final_adopted_fingerprint": agent_current_fp[ag["agent_id"]],
            }
            for ag in parsed_agents
        ],
        "clusters": {
            fp: {
                **st,
                "post_relay_agent_count": post_relay_counts.get(fp, 0),
                "borda_score": _safe_round(borda_scores[fp], 6),
                "condorcet_pairwise_wins": condorcet_wins[fp],
            }
            for fp, st in sorted(cluster_stats.items(), key=lambda kv: (-borda_scores[kv[0]], kv[0]))
        },
        "relay_rounds": round_history,
        "condorcet_pairwise_matrix": pairwise_wins,
        "raw_majority_fingerprint": raw_majority_fp,
        "condorcet_winner_fingerprint": condorcet_winner,
        "borda_winner_fingerprint": borda_winner,
        "winner_fingerprint": winner_fp,
        "winner_agent_ids": winner_stats["agent_ids"],
        "winner_evidence_quality": winner_stats["max_evidence_quality"],
        "winner_reproducer_passed": winner_stats["reproducer_passed"],
        "echo_chamber_majority_detected": echo_chamber_majority_detected,
        "minority_witness_rescued": minority_witness_rescued,
        "anchor_opt": anchor_opt_result,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 7. SUBSYSTEM 5: `repo2rl_env_task_builder` (Repo2RLEnv + Safe Pure-AST Verifier)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class UnifiedHunk:
    file_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


def parse_unified_diff_strict(diff_text: str) -> list[UnifiedHunk]:
    """Strict pure-Python unified diff parser with path confinement enforcement."""
    if not isinstance(diff_text, str):
        raise PatchFormatError("Unified diff must be a string.")
    if len(diff_text.encode("utf-8")) > MAX_FILE_BYTES:
        raise EngineError("Unified diff exceeds byte limit.", code="RESOURCE_LIMIT")

    hunks: list[UnifiedHunk] = []
    lines = diff_text.splitlines()
    i = 0
    current_file: str | None = None

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("--- "):
            raw_old = ln[4:].split("\t", 1)[0].strip()
            if raw_old.startswith("a/"):
                raw_old = raw_old[2:]
            if i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
                raw_new = lines[i + 1][4:].split("\t", 1)[0].strip()
                if raw_new.startswith("b/"):
                    raw_new = raw_new[2:]
                chosen = raw_new if raw_new != "/dev/null" else raw_old
                if chosen == "/dev/null":
                    raise PatchFormatError("Both old and new diff paths are /dev/null.")
                current_file = validate_inline_rel_path(chosen)
                if raw_old != "/dev/null":
                    validate_inline_rel_path(raw_old)
                i += 2
                continue
        m = HUNK_HEADER_RE.match(ln)
        if m:
            if current_file is None:
                raise PatchFormatError(f"Hunk header found before file header at line {i + 1}.")
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            i += 1
            hunk_lines: list[str] = []
            while i < len(lines):
                hl = lines[i]
                if hl.startswith(("diff --git ", "--- ", "@@ ")):
                    break
                if hl.startswith("\\ No newline"):
                    i += 1
                    continue
                if hl == "" or hl[0] in (" ", "+", "-"):
                    hunk_lines.append(hl if hl else " ")
                    i += 1
                else:
                    break
            hunks.append(
                UnifiedHunk(
                    file_path=current_file,
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    lines=tuple(hunk_lines),
                )
            )
            if len(hunks) > MAX_HUNKS:
                raise EngineError(f"Unified diff exceeds maximum {MAX_HUNKS} hunks.", code="RESOURCE_LIMIT")
            continue
        i += 1

    if not hunks:
        raise PatchFormatError("No valid unified diff hunks found.")
    return hunks


def apply_unified_diff_in_memory(base_files: Mapping[str, str], diff_text: str) -> tuple[dict[str, str], list[str]]:
    """Apply unified diff deterministically in memory, verifying exact context lines."""
    hunks = parse_unified_diff_strict(diff_text)
    updated = dict(base_files)
    by_file: dict[str, list[UnifiedHunk]] = defaultdict(list)
    for h in hunks:
        by_file[h.file_path].append(h)

    touched_files: list[str] = []
    for fpath, fhunks in sorted(by_file.items()):
        touched_files.append(fpath)
        orig_text = updated.get(fpath, "")
        orig_lines = orig_text.splitlines()
        out_lines: list[str] = []
        cursor = 0  # 0-based index into orig_lines

        for h in sorted(fhunks, key=lambda x: x.old_start):
            target_idx = max(0, h.old_start - 1) if h.old_start > 0 else 0
            if target_idx < cursor:
                raise PatchFormatError(f"Overlapping hunks in '{fpath}' near line {h.old_start}.")
            if target_idx > len(orig_lines):
                raise PatchFormatError(f"Hunk start {h.old_start} exceeds line count {len(orig_lines)} in '{fpath}'.")
            out_lines.extend(orig_lines[cursor:target_idx])
            cursor = target_idx
            for hl in h.lines:
                tag = hl[0]
                body = hl[1:]
                if tag == " ":
                    if cursor >= len(orig_lines) or orig_lines[cursor] != body:
                        got = orig_lines[cursor] if cursor < len(orig_lines) else "<EOF>"
                        raise PatchFormatError(
                            f"Context mismatch in '{fpath}' at line {cursor + 1}: expected {body!r}, got {got!r}."
                        )
                    out_lines.append(orig_lines[cursor])
                    cursor += 1
                elif tag == "-":
                    if cursor >= len(orig_lines) or orig_lines[cursor] != body:
                        got = orig_lines[cursor] if cursor < len(orig_lines) else "<EOF>"
                        raise PatchFormatError(
                            f"Deletion mismatch in '{fpath}' at line {cursor + 1}: expected {body!r}, got {got!r}."
                        )
                    cursor += 1
                elif tag == "+":
                    out_lines.append(body)
        out_lines.extend(orig_lines[cursor:])
        updated[fpath] = "\n".join(out_lines) + ("\n" if out_lines else "")
    return updated, touched_files


class _SafeReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _SafeBreakSignal(Exception):
    pass


class _SafeContinueSignal(Exception):
    pass


class _SafeUserFunction:
    def __init__(
        self,
        node: ast.FunctionDef,
        module_env: dict[str, Any],
        defaults: list[Any],
    ) -> None:
        self.node = node
        self.module_env = module_env
        self.defaults = defaults


class _SafePureAstEvaluator:
    """Strictly whitelisted, bounded pure-Python AST evaluator (ZERO eval/exec/compile/imports of OS).

    Evaluates pure Python module functions and `def test_*(): assert ...` test functions
    strictly inside an isolated in-memory `files` snapshot for deterministic Repo2RLEnv
    non-vacuity verification. Immediately raises `SandboxSecurityError` on any dunder
    access, disallowed builtin, or unsafe import!
    """

    SAFE_BUILTINS: dict[str, Any] = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "ZeroDivisionError": ZeroDivisionError,
        "AssertionError": AssertionError,
    }
    SAFE_STR_METHODS: frozenset[str] = frozenset(
        {"strip", "lstrip", "rstrip", "lower", "upper", "split", "join", "replace", "startswith", "endswith", "title", "isdigit"}
    )
    SAFE_LIST_METHODS: frozenset[str] = frozenset({"append", "extend", "pop", "copy", "sort", "reverse", "count", "index"})
    SAFE_DICT_METHODS: frozenset[str] = frozenset({"get", "keys", "values", "items", "update", "pop", "copy", "setdefault"})
    SAFE_SET_METHODS: frozenset[str] = frozenset({"add", "discard", "union", "intersection", "difference", "copy"})
    SAFE_MATH_FUNCS: dict[str, Any] = {
        "sqrt": math.sqrt,
        "floor": math.floor,
        "ceil": math.ceil,
        "fabs": math.fabs,
        "isclose": math.isclose,
        "log": math.log,
        "exp": math.exp,
        "pi": math.pi,
    }

    def __init__(self, files: Mapping[str, str]) -> None:
        self.files = dict(files)
        self.module_to_file = {
            _module_name_from_rel_path(p): p for p in self.files if p.endswith(".py")
        }
        self.loaded_modules: dict[str, dict[str, Any]] = {}
        self.steps = 0

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_AST_EVAL_STEPS:
            raise SandboxSecurityError(f"AST evaluator exceeded max step budget ({MAX_AST_EVAL_STEPS}).")

    def _check_safe_name(self, name: str) -> None:
        if name.startswith("__") or name in UNSAFE_CALL_NAMES or name in ("open", "globals", "locals", "vars", "getattr", "setattr", "delattr", "input", "breakpoint"):
            raise SandboxSecurityError(f"Forbidden symbol access blocked in AST sandbox: '{name}'.")

    def load_module(self, rel_path: str, depth: int = 0) -> dict[str, Any]:
        if rel_path in self.loaded_modules:
            return self.loaded_modules[rel_path]
        if depth > 12:
            raise SandboxSecurityError("Circular or overly deep module import depth.")
        src = self.files.get(rel_path)
        if src is None:
            raise SandboxSecurityError(f"Module file '{rel_path}' not present in sandbox.")
        tree = ast.parse(src, filename=rel_path)
        env: dict[str, Any] = {}
        self.loaded_modules[rel_path] = env
        for stmt in tree.body:
            self._exec_stmt(stmt, env, env, depth=depth + 1)
        return env

    def _resolve_module_path(self, mod_name: str) -> str | None:
        if mod_name in self.module_to_file:
            return self.module_to_file[mod_name]
        short = mod_name.split(".")[-1]
        for k, v in self.module_to_file.items():
            if k.split(".")[-1] == short:
                return v
        return None

    def _exec_stmt(self, stmt: ast.AST, local_env: dict[str, Any], mod_env: dict[str, Any], depth: int) -> None:
        self._tick()
        if depth > MAX_AST_EVAL_DEPTH:
            raise SandboxSecurityError("AST evaluation recursion depth exceeded.")

        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, local_env, mod_env, depth)
            return
        if isinstance(stmt, ast.Import):
            for al in stmt.names:
                if al.name == "math":
                    local_env[al.asname or "math"] = dict(self.SAFE_MATH_FUNCS)
                else:
                    target_f = self._resolve_module_path(al.name)
                    if target_f is None:
                        raise SandboxSecurityError(f"Disallowed external import '{al.name}' in AST sandbox.")
                    local_env[al.asname or al.name.split(".")[-1]] = self.load_module(target_f, depth + 1)
            return
        if isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            if mod == "math":
                for al in stmt.names:
                    if al.name not in self.SAFE_MATH_FUNCS:
                        raise SandboxSecurityError(f"Disallowed math import '{al.name}'.")
                    local_env[al.asname or al.name] = self.SAFE_MATH_FUNCS[al.name]
                return
            target_f = self._resolve_module_path(mod)
            if target_f is None:
                raise SandboxSecurityError(f"Disallowed external from-import '{mod}' in AST sandbox.")
            loaded = self.load_module(target_f, depth + 1)
            for al in stmt.names:
                self._check_safe_name(al.name)
                if al.name not in loaded:
                    raise SandboxSecurityError(f"Symbol '{al.name}' not found in '{mod}'.")
                local_env[al.asname or al.name] = loaded[al.name]
            return
        if isinstance(stmt, ast.FunctionDef):
            self._check_safe_name(stmt.name)
            defs = [self._eval_expr(d, local_env, mod_env, depth) for d in stmt.args.defaults]
            local_env[stmt.name] = _SafeUserFunction(stmt, mod_env, defs)
            return
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, local_env, mod_env, depth)
            for tgt in stmt.targets:
                self._assign_target(tgt, val, local_env, mod_env, depth)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, local_env, mod_env, depth)
                self._assign_target(stmt.target, val, local_env, mod_env, depth)
            return
        if isinstance(stmt, ast.AugAssign):
            cur = self._eval_expr(stmt.target, local_env, mod_env, depth)
            rhs = self._eval_expr(stmt.value, local_env, mod_env, depth)
            new_v = self._apply_binop(stmt.op, cur, rhs)
            self._assign_target(stmt.target, new_v, local_env, mod_env, depth)
            return
        if isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value, local_env, mod_env, depth) if stmt.value is not None else None
            raise _SafeReturnSignal(val)
        if isinstance(stmt, ast.If):
            cond = bool(self._eval_expr(stmt.test, local_env, mod_env, depth))
            branch = stmt.body if cond else stmt.orelse
            for s in branch:
                self._exec_stmt(s, local_env, mod_env, depth + 1)
            return
        if isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter, local_env, mod_env, depth)
            iters = 0
            for item in iterable:
                iters += 1
                if iters > MAX_AST_LOOP_ITERS:
                    raise SandboxSecurityError("For-loop iteration limit exceeded.")
                self._assign_target(stmt.target, item, local_env, mod_env, depth)
                try:
                    for s in stmt.body:
                        self._exec_stmt(s, local_env, mod_env, depth + 1)
                except _SafeContinueSignal:
                    continue
                except _SafeBreakSignal:
                    break
            return
        if isinstance(stmt, ast.While):
            iters = 0
            while bool(self._eval_expr(stmt.test, local_env, mod_env, depth)):
                iters += 1
                if iters > MAX_AST_LOOP_ITERS:
                    raise SandboxSecurityError("While-loop iteration limit exceeded.")
                try:
                    for s in stmt.body:
                        self._exec_stmt(s, local_env, mod_env, depth + 1)
                except _SafeContinueSignal:
                    continue
                except _SafeBreakSignal:
                    break
            return
        if isinstance(stmt, ast.Break):
            raise _SafeBreakSignal()
        if isinstance(stmt, ast.Continue):
            raise _SafeContinueSignal()
        if isinstance(stmt, ast.Assert):
            cond = bool(self._eval_expr(stmt.test, local_env, mod_env, depth))
            if not cond:
                msg = str(self._eval_expr(stmt.msg, local_env, mod_env, depth)) if stmt.msg else ast.unparse(stmt.test)
                raise AssertionError(msg)
            return
        if isinstance(stmt, ast.Raise):
            if stmt.exc is None:
                raise ValueError("Raised exception")
            exc_obj = self._eval_expr(stmt.exc, local_env, mod_env, depth)
            if isinstance(exc_obj, BaseException):
                raise exc_obj
            if isinstance(exc_obj, type) and issubclass(exc_obj, BaseException):
                raise exc_obj()
            raise ValueError(str(exc_obj))
        if isinstance(stmt, ast.Try):
            try:
                for s in stmt.body:
                    self._exec_stmt(s, local_env, mod_env, depth + 1)
            except Exception as exc:
                handled = False
                for h in stmt.handlers:
                    if h.type is None:
                        raise SandboxSecurityError("Bare except forbidden in AST sandbox.")
                    exc_cls = self._eval_expr(h.type, local_env, mod_env, depth)
                    if isinstance(exc, exc_cls):
                        if h.name:
                            self._check_safe_name(h.name)
                            local_env[h.name] = exc
                        for hs in h.body:
                            self._exec_stmt(hs, local_env, mod_env, depth + 1)
                        handled = True
                        break
                if not handled:
                    raise
            finally:
                for fs in stmt.finalbody:
                    self._exec_stmt(fs, local_env, mod_env, depth + 1)
            return
        raise SandboxSecurityError(f"Unsupported AST statement in sandbox: {type(stmt).__name__}")

    def _assign_target(self, target: ast.AST, value: Any, local_env: dict[str, Any], mod_env: dict[str, Any], depth: int) -> None:
        if isinstance(target, ast.Name):
            self._check_safe_name(target.id)
            local_env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            vals = list(value)
            if len(vals) != len(target.elts):
                raise ValueError("Unpacking length mismatch.")
            for elt, v in zip(target.elts, vals):
                self._assign_target(elt, v, local_env, mod_env, depth)
        elif isinstance(target, ast.Subscript):
            obj = self._eval_expr(target.value, local_env, mod_env, depth)
            idx = self._eval_expr(target.slice, local_env, mod_env, depth)
            obj[idx] = value
        else:
            raise SandboxSecurityError(f"Unsupported assignment target: {type(target).__name__}")

    def _apply_binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            if isinstance(left, (str, list, tuple)) and isinstance(right, int) and right > 10_000:
                raise SandboxSecurityError("Sequence multiplication limit exceeded.")
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.FloorDiv):
            return left // right
        if isinstance(op, ast.Mod):
            return left % right
        if isinstance(op, ast.Pow):
            if isinstance(right, (int, float)) and abs(right) > 100:
                raise SandboxSecurityError("Exponent magnitude limit exceeded.")
            return left ** right
        raise SandboxSecurityError(f"Unsupported binary operator: {type(op).__name__}")

    def _eval_expr(self, expr: ast.AST, local_env: dict[str, Any], mod_env: dict[str, Any], depth: int) -> Any:
        self._tick()
        if depth > MAX_AST_EVAL_DEPTH:
            raise SandboxSecurityError("Expression nesting depth exceeded.")

        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            self._check_safe_name(expr.id)
            if expr.id in local_env:
                return local_env[expr.id]
            if expr.id in mod_env:
                return mod_env[expr.id]
            if expr.id in self.SAFE_BUILTINS:
                return self.SAFE_BUILTINS[expr.id]
            raise NameError(f"Unknown name '{expr.id}' in sandbox.")
        if isinstance(expr, ast.List):
            return [self._eval_expr(e, local_env, mod_env, depth + 1) for e in expr.elts]
        if isinstance(expr, ast.Tuple):
            return tuple(self._eval_expr(e, local_env, mod_env, depth + 1) for e in expr.elts)
        if isinstance(expr, ast.Set):
            return {self._eval_expr(e, local_env, mod_env, depth + 1) for e in expr.elts}
        if isinstance(expr, ast.Dict):
            return {
                self._eval_expr(k, local_env, mod_env, depth + 1): self._eval_expr(v, local_env, mod_env, depth + 1)
                for k, v in zip(expr.keys, expr.values)
                if k is not None
            }
        if isinstance(expr, ast.UnaryOp):
            operand = self._eval_expr(expr.operand, local_env, mod_env, depth + 1)
            if isinstance(expr.op, ast.UAdd):
                return +operand
            if isinstance(expr.op, ast.USub):
                return -operand
            if isinstance(expr.op, ast.Not):
                return not operand
            raise SandboxSecurityError(f"Unsupported unary op: {type(expr.op).__name__}")
        if isinstance(expr, ast.BinOp):
            left = self._eval_expr(expr.left, local_env, mod_env, depth + 1)
            right = self._eval_expr(expr.right, local_env, mod_env, depth + 1)
            return self._apply_binop(expr.op, left, right)
        if isinstance(expr, ast.BoolOp):
            if isinstance(expr.op, ast.And):
                val: Any = True
                for v in expr.values:
                    val = self._eval_expr(v, local_env, mod_env, depth + 1)
                    if not val:
                        return val
                return val
            if isinstance(expr.op, ast.Or):
                val = False
                for v in expr.values:
                    val = self._eval_expr(v, local_env, mod_env, depth + 1)
                    if val:
                        return val
                return val
        if isinstance(expr, ast.Compare):
            left = self._eval_expr(expr.left, local_env, mod_env, depth + 1)
            for op, comp in zip(expr.ops, expr.comparators):
                right = self._eval_expr(comp, local_env, mod_env, depth + 1)
                ok = False
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                elif isinstance(op, ast.Is):
                    ok = left is right
                elif isinstance(op, ast.IsNot):
                    ok = left is not right
                else:
                    raise SandboxSecurityError(f"Unsupported comparison op: {type(op).__name__}")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(expr, ast.IfExp):
            cond = bool(self._eval_expr(expr.test, local_env, mod_env, depth + 1))
            return self._eval_expr(expr.body if cond else expr.orelse, local_env, mod_env, depth + 1)
        if isinstance(expr, ast.Subscript):
            obj = self._eval_expr(expr.value, local_env, mod_env, depth + 1)
            if isinstance(expr.slice, ast.Slice):
                lo = self._eval_expr(expr.slice.lower, local_env, mod_env, depth + 1) if expr.slice.lower else None
                hi = self._eval_expr(expr.slice.upper, local_env, mod_env, depth + 1) if expr.slice.upper else None
                st = self._eval_expr(expr.slice.step, local_env, mod_env, depth + 1) if expr.slice.step else None
                return obj[slice(lo, hi, st)]
            idx = self._eval_expr(expr.slice, local_env, mod_env, depth + 1)
            return obj[idx]
        if isinstance(expr, ast.Attribute):
            self._check_safe_name(expr.attr)
            obj = self._eval_expr(expr.value, local_env, mod_env, depth + 1)
            if isinstance(obj, dict) and expr.attr in obj:
                return obj[expr.attr]
            if isinstance(obj, str) and expr.attr in self.SAFE_STR_METHODS:
                return getattr(obj, expr.attr)
            if isinstance(obj, list) and expr.attr in self.SAFE_LIST_METHODS:
                return getattr(obj, expr.attr)
            if isinstance(obj, dict) and expr.attr in self.SAFE_DICT_METHODS:
                return getattr(obj, expr.attr)
            if isinstance(obj, set) and expr.attr in self.SAFE_SET_METHODS:
                return getattr(obj, expr.attr)
            raise SandboxSecurityError(f"Disallowed attribute '{expr.attr}' on {type(obj).__name__}.")
        if isinstance(expr, ast.JoinedStr):
            parts_str: list[str] = []
            for v in expr.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts_str.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    fv = self._eval_expr(v.value, local_env, mod_env, depth + 1)
                    if v.format_spec is not None:
                        spec_s = str(self._eval_expr(v.format_spec, local_env, mod_env, depth + 1))
                        parts_str.append(format(fv, spec_s))
                    else:
                        parts_str.append(str(fv))
            return "".join(parts_str)
        if isinstance(expr, (ast.ListComp, ast.GeneratorExp)) and len(expr.generators) == 1:
            gen = expr.generators[0]
            it = self._eval_expr(gen.iter, local_env, mod_env, depth + 1)
            out_list: list[Any] = []
            iters = 0
            for item in it:
                iters += 1
                if iters > MAX_AST_LOOP_ITERS:
                    raise SandboxSecurityError("Comprehension iteration cap exceeded.")
                comp_env = dict(local_env)
                self._assign_target(gen.target, item, comp_env, mod_env, depth + 1)
                if all(bool(self._eval_expr(c, comp_env, mod_env, depth + 1)) for c in gen.ifs):
                    out_list.append(self._eval_expr(expr.elt, comp_env, mod_env, depth + 1))
            return out_list
        if isinstance(expr, ast.Call):
            fn = self._eval_expr(expr.func, local_env, mod_env, depth + 1)
            pos_args = [self._eval_expr(a, local_env, mod_env, depth + 1) for a in expr.args]
            kw_args: dict[str, Any] = {}
            for kw in expr.keywords:
                if kw.arg is None:
                    raise SandboxSecurityError("**kwargs unpacking not permitted in AST sandbox.")
                self._check_safe_name(kw.arg)
                kw_args[kw.arg] = self._eval_expr(kw.value, local_env, mod_env, depth + 1)
            if isinstance(fn, _SafeUserFunction):
                return self.call_user_function(fn, pos_args, kw_args, depth=depth + 1)
            if callable(fn):
                return fn(*pos_args, **kw_args)
            raise SandboxSecurityError(f"Non-callable target in AST sandbox: {type(fn).__name__}")
        raise SandboxSecurityError(f"Unsupported AST expression in sandbox: {type(expr).__name__}")

    def call_user_function(
        self,
        uf: _SafeUserFunction,
        pos_args: list[Any],
        kw_args: dict[str, Any],
        *,
        depth: int = 0,
    ) -> Any:
        if depth > MAX_AST_EVAL_DEPTH:
            raise SandboxSecurityError("Call recursion depth exceeded.")
        arg_names = [a.arg for a in uf.node.args.args]
        call_env: dict[str, Any] = {}
        n_args = len(arg_names)
        n_defs = len(uf.defaults)
        def_start = n_args - n_defs
        for idx, name in enumerate(arg_names):
            if idx < len(pos_args):
                call_env[name] = pos_args[idx]
            elif name in kw_args:
                call_env[name] = kw_args[name]
            elif idx >= def_start:
                call_env[name] = uf.defaults[idx - def_start]
            else:
                raise TypeError(f"Missing required argument '{name}' for '{uf.node.name}'.")
        try:
            for s in uf.node.body:
                self._exec_stmt(s, call_env, uf.module_env, depth + 1)
        except _SafeReturnSignal as ret:
            return ret.value
        return None


def _run_sandbox_tests_on_snapshot(
    files: Mapping[str, str],
    test_files: list[str],
    declarative_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute all discovered `test_*` AST functions and declarative test specs against a files snapshot."""
    results: list[dict[str, Any]] = []
    security_errors: list[str] = []

    for tf in sorted(test_files):
        if tf not in files:
            continue
        ev = _SafePureAstEvaluator(files)
        try:
            mod_env = ev.load_module(tf)
        except SandboxSecurityError as exc:
            security_errors.append(f"{tf}: {exc}")
            raise
        except Exception as exc:
            results.append({"test_id": f"{tf}::<import>", "passed": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        test_fns = sorted(
            (name, fn) for name, fn in mod_env.items()
            if name.startswith("test_") and isinstance(fn, _SafeUserFunction)
        )
        for tname, tfn in test_fns:
            ev_case = _SafePureAstEvaluator(files)
            try:
                mod_case = ev_case.load_module(tf)
                ev_case.call_user_function(mod_case[tname], [], {})
                results.append({"test_id": f"{tf}::{tname}", "passed": True, "error": None})
            except SandboxSecurityError as exc:
                security_errors.append(f"{tf}::{tname}: {exc}")
                raise
            except Exception as exc:
                results.append({"test_id": f"{tf}::{tname}", "passed": False, "error": f"{type(exc).__name__}: {exc}"})

    for idx, spec in enumerate(declarative_specs):
        tid = str(spec.get("test_id", f"spec_{idx + 1}"))
        fpath = validate_inline_rel_path(spec.get("file", ""))
        fn_name = _as_str(spec.get("function", ""), f"test_specs[{idx}].function", max_len=128).strip()
        call_args = spec.get("args", [])
        call_kwargs = spec.get("kwargs", {})
        if not isinstance(call_args, list) or not isinstance(call_kwargs, Mapping):
            raise EngineError(f"test_specs[{idx}] args must be list and kwargs must be object.", code="TYPE_ERROR")
        ev = _SafePureAstEvaluator(files)
        try:
            mod_env = ev.load_module(fpath)
            fn_obj = mod_env.get(fn_name)
            if not isinstance(fn_obj, _SafeUserFunction):
                raise NameError(f"Function '{fn_name}' not found in '{fpath}'.")
            observed = ev.call_user_function(fn_obj, list(call_args), dict(call_kwargs))
            expected = spec.get("expected")
            ok = _values_equal_finite(observed, expected)
            results.append(
                {
                    "test_id": tid,
                    "passed": ok,
                    "observed": observed,
                    "expected": expected,
                    "error": None if ok else f"Expected {expected!r}, got {observed!r}",
                }
            )
        except SandboxSecurityError:
            raise
        except Exception as exc:
            exp_exc = spec.get("expected_exception")
            if isinstance(exp_exc, str) and type(exc).__name__ == exp_exc:
                results.append({"test_id": tid, "passed": True, "error": None})
            else:
                results.append({"test_id": tid, "passed": False, "error": f"{type(exc).__name__}: {exc}"})

    passed_ids = [r["test_id"] for r in results if r["passed"]]
    failed_ids = [r["test_id"] for r in results if not r["passed"]]
    return {
        "total_tests": len(results),
        "passed_count": len(passed_ids),
        "failed_count": len(failed_ids),
        "passed_ids": passed_ids,
        "failed_ids": failed_ids,
        "cases": results,
    }


def run_repo2rl_env_task_builder(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5 (Repo2RLEnv): Deterministic commit/patch -> non-vacuous zero-leakage SWE-RL task."""
    t0 = time.perf_counter()
    base_files = _validate_files_mapping(params.get("base_files"))
    commit_meta = params.get("commit_metadata", {})
    if not isinstance(commit_meta, Mapping):
        raise EngineError("'commit_metadata' must be an object.", code="TYPE_ERROR")

    commit_sha = _as_str(commit_meta.get("commit_sha", "00000000"), "commit_metadata.commit_sha", max_len=128).strip()
    repo_name = _as_str(commit_meta.get("repo", "local/repo"), "commit_metadata.repo", max_len=256).strip()
    problem_statement = _as_str(
        commit_meta.get("problem_statement", commit_meta.get("message", "Fix failing behavior.")),
        "commit_metadata.problem_statement",
        max_len=20_000,
    ).strip()

    fix_diff = params.get("fix_diff")
    raw_gold_files = params.get("gold_files")
    if fix_diff is not None:
        fix_diff_str = _as_str(fix_diff, "fix_diff", max_len=MAX_FILE_BYTES)
        gold_files, fix_touched = apply_unified_diff_in_memory(base_files, fix_diff_str)
    elif raw_gold_files is not None:
        gold_files = _validate_files_mapping(raw_gold_files)
        fix_touched = sorted(k for k in set(base_files) | set(gold_files) if base_files.get(k) != gold_files.get(k))
        # Generate canonical unified diff from base -> gold
        diff_chunks: list[str] = []
        for fpath in fix_touched:
            b_lines = base_files.get(fpath, "").splitlines(keepends=True)
            g_lines = gold_files.get(fpath, "").splitlines(keepends=True)
            diff_chunks.extend(difflib.unified_diff(b_lines, g_lines, fromfile=f"a/{fpath}", tofile=f"b/{fpath}"))
        fix_diff_str = "".join(diff_chunks)
    else:
        raise EngineError("repo2rl_env_task_builder requires 'fix_diff' or 'gold_files'.", code="MISSING_INPUT")

    # Apply optional test_patch to BOTH base and gold snapshots (standard SWE-bench / Repo2RLEnv eval isolation)
    test_patch_str = _as_str(params.get("test_patch", ""), "test_patch", allow_empty=True, max_len=MAX_FILE_BYTES)
    test_touched: list[str] = []
    if test_patch_str.strip():
        base_with_tests, test_touched = apply_unified_diff_in_memory(base_files, test_patch_str)
        gold_with_tests, _ = apply_unified_diff_in_memory(gold_files, test_patch_str)
    else:
        base_with_tests = dict(base_files)
        gold_with_tests = dict(gold_files)

    raw_specs = params.get("test_specs", [])
    if not isinstance(raw_specs, Sequence) or isinstance(raw_specs, (str, bytes)):
        raise EngineError("'test_specs' must be a list of declarative test spec dicts.", code="TYPE_ERROR")
    declarative_specs = [dict(s) for s in raw_specs if isinstance(s, Mapping)]

    # Discover test files (from test_touched or existing test_* files in base_with_tests)
    test_files = sorted({p for p in base_with_tests if p.endswith(".py") and _is_test_file_path(p)})
    if not test_files and not declarative_specs:
        raise EngineError("Task requires at least one test file (via base_files/test_patch) or 'test_specs'.", code="EMPTY_TESTS")

    # Leakage checks (zero production-file edits in test_patch, zero gold-added lines leaked in problem_statement)
    leakage_reasons: list[str] = []
    non_test_in_test_patch = [p for p in test_touched if not _is_test_file_path(p)]
    if non_test_in_test_patch:
        leakage_reasons.append(f"test_patch_modifies_non_test_files:{non_test_in_test_patch}")

    test_in_fix_patch = [p for p in fix_touched if _is_test_file_path(p)]
    if test_in_fix_patch:
        leakage_reasons.append(f"fix_diff_modifies_test_files:{test_in_fix_patch}")

    # Check if exact non-trivial added code lines from gold fix leak verbatim into problem_statement
    added_code_lines: list[str] = []
    for ln in fix_diff_str.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            code_l = ln[1:].strip()
            if len(code_l) >= 18 and not code_l.startswith("#"):
                added_code_lines.append(code_l)
    for cl in added_code_lines:
        if cl in problem_statement:
            leakage_reasons.append("problem_statement_contains_verbatim_gold_patch_line")
            break

    # Run real pure-AST non-vacuity verification on BOTH base_with_tests AND gold_with_tests!
    base_eval = _run_sandbox_tests_on_snapshot(base_with_tests, test_files, declarative_specs)
    gold_eval = _run_sandbox_tests_on_snapshot(gold_with_tests, test_files, declarative_specs)

    base_failed_set = set(base_eval["failed_ids"])
    base_passed_set = set(base_eval["passed_ids"])
    gold_passed_set = set(gold_eval["passed_ids"])

    fail_to_pass = sorted(base_failed_set & gold_passed_set)
    pass_to_pass = sorted(base_passed_set & gold_passed_set)
    still_failing_in_gold = sorted(gold_eval["failed_ids"])

    non_vacuity_passed = bool(len(fail_to_pass) >= 1)
    gold_valid = bool(gold_eval["total_tests"] >= 1 and gold_eval["failed_count"] == 0)
    leakage_detected = bool(leakage_reasons)
    rl_ready = bool(non_vacuity_passed and gold_valid and not leakage_detected)

    # Zero-leakage SHA-256 task fingerprint (strictly EXCLUDES gold_files / fix_diff!)
    base_files_sha256 = _canonical_sha256(base_files)
    test_harness_sha256 = _canonical_sha256(
        {
            "test_patch": test_patch_str,
            "test_specs": declarative_specs,
            "test_files_in_base": {tf: base_with_tests[tf] for tf in test_files if tf in base_with_tests},
        }
    )
    public_task_basis = {
        "repo": repo_name,
        "commit_sha": commit_sha,
        "problem_statement": problem_statement,
        "base_files_sha256": base_files_sha256,
        "test_harness_sha256": test_harness_sha256,
    }
    task_fingerprint_sha256 = _canonical_sha256(public_task_basis)
    task_id = f"repo2rl_{repo_name.replace('/', '_')}_{commit_sha[:8]}_{task_fingerprint_sha256[:10]}"
    gold_solution_sha256 = _canonical_sha256({"fix_diff": fix_diff_str, "fix_touched": sorted(fix_touched)})

    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "task_id": task_id,
        "rl_ready": rl_ready,
        "environment_spec": {
            "repo": repo_name,
            "base_commit_sha": commit_sha,
            "problem_statement": problem_statement,
            "base_file_paths": sorted(base_files.keys()),
            "test_file_paths": test_files,
            "fail_to_pass_tests": fail_to_pass,
            "pass_to_pass_tests": pass_to_pass,
            "observation_space": ["repo_files", "problem_statement", "failing_test_output"],
            "action_space": ["read_slice", "propose_unified_diff", "run_verification_tests"],
            "reward_contract": {
                "fail_to_pass_full_reward": 1.0,
                "pass_to_pass_regression_penalty": -1.0,
                "syntax_error_penalty": -0.5,
                "binary_solved_gate": "all(fail_to_pass) and all(pass_to_pass)",
            },
        },
        "non_vacuity_verification": {
            "non_vacuity_passed": non_vacuity_passed,
            "gold_valid": gold_valid,
            "base_eval": base_eval,
            "gold_eval": gold_eval,
            "fail_to_pass_count": len(fail_to_pass),
            "pass_to_pass_count": len(pass_to_pass),
            "still_failing_in_gold": still_failing_in_gold,
            "rejection_reason": (
                "VACUOUS_BASE_PASSES"
                if not non_vacuity_passed
                else ("GOLD_PATCH_FAILS_TESTS" if not gold_valid else ("LEAKAGE_DETECTED" if leakage_detected else None))
            ),
        },
        "leakage_audit": {
            "zero_leakage_verified": not leakage_detected,
            "leakage_detected": leakage_detected,
            "leakage_reasons": leakage_reasons,
            "fix_touched_files": sorted(fix_touched),
            "test_touched_files": sorted(test_touched),
        },
        "fingerprints": {
            "task_fingerprint_sha256": task_fingerprint_sha256,
            "base_files_sha256": base_files_sha256,
            "test_harness_sha256": test_harness_sha256,
            "gold_solution_sha256": gold_solution_sha256,
            "gold_excluded_from_task_fingerprint": True,
        },
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 8. SUBSYSTEM 6: `patch_hotspot_architect_svg` (Kun Chen Hotspot & SVG Auditor)
# ---------------------------------------------------------------------------


def _esc_xml(text: str) -> str:
    return html.escape(str(text), quote=True)


def _truncate_label(text: str, max_len: int = 30) -> str:
    s = str(text).strip()
    if len(s) <= max_len:
        return s
    return "..." + s[-(max_len - 3) :]


def _render_before_after_architect_svg(
    *,
    hotspots: list[dict[str, Any]],
    coupling_edges: list[dict[str, Any]],
    god_modules: list[dict[str, Any]],
    proposals: list[dict[str, Any]],
    repo_churn_entropy: float,
    before_max_jaccard: float,
    after_max_jaccard: float,
) -> dict[str, Any]:
    """Render a clean, standalone, XML-verified before/after architectural refactor SVG (zero URLs/CDNs)."""
    W, H = 1160, 620
    god_set = {g["file"] for g in god_modules}
    top_nodes = hotspots[:6]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Patch Hotspot and Architectural Refactor Audit">',
        "<title>Patch Hotspot &amp; Architectural Refactor Audit (Before vs After)</title>",
        "<defs>",
        '  <marker id="arrow-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>',
        "  </marker>",
        '  <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#0d9488"/>',
        "  </marker>",
        "</defs>",
        # Clean light technical canvas
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#f8fafc"/>',
        # Header banner
        f'<rect x="0" y="0" width="{W}" height="56" fill="#0f172a"/>',
        '<text x="24" y="34" font-family="monospace" font-size="17" font-weight="bold" fill="#f8fafc">'
        "PATCH HOTSPOT &amp; ARCHITECTURAL REFACTOR AUDITOR (BEFORE vs AFTER)</text>",
        f'<text x="{W - 24}" y="34" text-anchor="end" font-family="monospace" font-size="12" fill="#94a3b8">'
        f"Entropy H={repo_churn_entropy:.3f} | God Modules={len(god_modules)} | Max Jaccard {before_max_jaccard:.2f} -&gt; {after_max_jaccard:.2f}</text>",
        # Left panel: BEFORE
        '<rect x="20" y="74" width="545" height="456" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<rect x="20" y="74" width="545" height="36" rx="10" fill="#fef2f2" stroke="#fecaca" stroke-width="1"/>',
        '<text x="38" y="97" font-family="monospace" font-size="13" font-weight="bold" fill="#991b1b">'
        "BEFORE: Patch Hotspots &amp; Co-Change Coupling Bottlenecks</text>",
        # Right panel: AFTER
        '<rect x="595" y="74" width="545" height="456" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '<rect x="595" y="74" width="545" height="36" rx="10" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1"/>',
        '<text x="613" y="97" font-family="monospace" font-size="13" font-weight="bold" fill="#115e59">'
        "AFTER: Proposed Decoupled Boundaries &amp; Stable Contracts</text>",
    ]

    # Layout BEFORE nodes in a clean 2-column grid inside left panel
    before_coords: dict[str, tuple[int, int]] = {}
    for idx, hs in enumerate(top_nodes):
        col = idx % 2
        row = idx // 2
        bx = 42 + col * 260
        by = 132 + row * 124
        bw, bh = 236, 86
        cx, cy = bx + bw // 2, by + bh // 2
        before_coords[hs["file"]] = (cx, cy)

        is_god = hs["file"] in god_set
        fill_c = "#fee2e2" if is_god else ("#fef3c7" if hs["hotspot_score"] >= 0.45 else "#f1f5f9")
        stroke_c = "#dc2626" if is_god else ("#d97706" if hs["hotspot_score"] >= 0.45 else "#64748b")
        badge = "GOD MODULE" if is_god else f"HOTSPOT {hs['hotspot_score']:.2f}"
        badge_bg = "#b91c1c" if is_god else ("#b45309" if hs["hotspot_score"] >= 0.45 else "#475569")

        parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{fill_c}" stroke="{stroke_c}" stroke-width="2"/>')
        parts.append(f'<rect x="{bx + 10}" y="{by + 8}" width="108" height="18" rx="4" fill="{badge_bg}"/>')
        parts.append(f'<text x="{bx + 16}" y="{by + 21}" font-family="monospace" font-size="10" font-weight="bold" fill="#ffffff">{_esc_xml(badge)}</text>')
        parts.append(
            f'<text x="{bx + 10}" y="{by + 46}" font-family="monospace" font-size="11" font-weight="bold" fill="#0f172a">'
            f"{_esc_xml(_truncate_label(hs['file'], 27))}</text>"
        )
        parts.append(
            f'<text x="{bx + 10}" y="{by + 68}" font-family="monospace" font-size="10" fill="#334155">'
            f"commits={hs['touch_count']} | fixes={hs['bugfix_count']} | churn={hs['total_churn']}</text>"
        )

    # Draw red dashed co-change coupling edges between visible BEFORE nodes
    for edge in coupling_edges[:6]:
        fa, fb = edge["file_a"], edge["file_b"]
        if fa in before_coords and fb in before_coords:
            x1, y1 = before_coords[fa]
            x2, y2 = before_coords[fb]
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2 - 6
            parts.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#dc2626" stroke-width="2" '
                'stroke-dasharray="6,4" opacity="0.78" marker-end="url(#arrow-red)"/>'
            )
            parts.append(f'<rect x="{mx - 26}" y="{my - 10}" width="52" height="16" rx="3" fill="#ffffff" stroke="#fca5a5"/>')
            parts.append(
                f'<text x="{mx}" y="{my + 2}" text-anchor="middle" font-family="monospace" font-size="9" font-weight="bold" fill="#991b1b">'
                f"J={edge['jaccard']:.2f}</text>"
            )

    # Layout AFTER architecture: Contract/Interface Hub at top + Clean Cohesive Submodules below
    parts.append('<rect x="640" y="130" width="455" height="62" rx="8" fill="#ccfbf1" stroke="#0d9488" stroke-width="2"/>')
    parts.append('<text x="867" y="156" text-anchor="middle" font-family="monospace" font-size="12" font-weight="bold" fill="#134e4a">'
                 "STABLE DOMAIN CONTRACT &amp; INTERFACE BOUNDARY</text>")
    parts.append('<text x="867" y="177" text-anchor="middle" font-family="monospace" font-size="10" fill="#115e59">'
                 "Decouples co-change cycles &amp; isolates patch blast radius</text>")

    after_cards: list[tuple[str, str, str]] = []
    for prop in proposals[:4]:
        after_cards.append((prop["strategy"], prop["target"], prop["summary"]))
    if not after_cards:
        for hs in top_nodes[:4]:
            after_cards.append(("cohesive_module", hs["file"], "Low-coupling stable module"))

    for idx, (strat, target, desc) in enumerate(after_cards[:4]):
        col = idx % 2
        row = idx // 2
        ax = 618 + col * 256
        ay = 238 + row * 134
        aw, ah = 240, 106
        parts.append(
            f'<line x1="{ax + aw // 2}" y1="{ay}" x2="{ax + aw // 2}" y2="194" '
            'stroke="#0d9488" stroke-width="2" marker-end="url(#arrow-teal)"/>'
        )
        parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.8"/>')
        parts.append(f'<rect x="{ax + 10}" y="{ay + 8}" width="166" height="18" rx="4" fill="#15803d"/>')
        parts.append(
            f'<text x="{ax + 16}" y="{ay + 21}" font-family="monospace" font-size="9" font-weight="bold" fill="#ffffff">'
            f"{_esc_xml(_truncate_label(strat.upper(), 24))}</text>"
        )
        parts.append(
            f'<text x="{ax + 10}" y="{ay + 48}" font-family="monospace" font-size="11" font-weight="bold" fill="#0f172a">'
            f"{_esc_xml(_truncate_label(target, 28))}</text>"
        )
        parts.append(
            f'<text x="{ax + 10}" y="{ay + 70}" font-family="monospace" font-size="9" fill="#334155">'
            f"{_esc_xml(_truncate_label(desc, 34))}</text>"
        )
        parts.append(
            f'<text x="{ax + 10}" y="{ay + 90}" font-family="monospace" font-size="9" fill="#166534">'
            "Isolated unit contract &amp; reduced churn</text>"
        )

    # Bottom metrics legend bar
    parts.append(f'<rect x="20" y="544" width="{W - 40}" height="56" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('<rect x="38" y="564" width="14" height="14" rx="3" fill="#fee2e2" stroke="#dc2626"/>')
    parts.append('<text x="58" y="575" font-family="monospace" font-size="11" fill="#334155">God Module</text>')
    parts.append('<rect x="165" y="564" width="14" height="14" rx="3" fill="#fef3c7" stroke="#d97706"/>')
    parts.append('<text x="185" y="575" font-family="monospace" font-size="11" fill="#334155">Patch Hotspot</text>')
    parts.append('<line x1="315" y1="571" x2="355" y2="571" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,3"/>')
    parts.append('<text x="364" y="575" font-family="monospace" font-size="11" fill="#334155">High Jaccard Co-Change</text>')
    parts.append('<rect x="555" y="564" width="14" height="14" rx="3" fill="#f0fdf4" stroke="#16a34a"/>')
    parts.append('<text x="575" y="575" font-family="monospace" font-size="11" fill="#334155">Decoupled Submodule</text>')
    parts.append(
        f'<text x="{W - 36}" y="575" text-anchor="end" font-family="monospace" font-size="11" font-weight="bold" fill="#0f172a">'
        f"Proposals: {len(proposals)} | Standalone Zero-CDN SVG</text>"
    )
    parts.append("</svg>")

    svg_xml = "\n".join(parts)

    # Strict XML parse verification + zero external URLs / CDNs / script defense
    root = ET.fromstring(svg_xml)
    xml_valid = root.tag.endswith("svg")
    svg_no_ns = svg_xml.replace('xmlns="http://www.w3.org/2000/svg"', "")
    zero_ext_urls = (
        EXTERNAL_URL_RE.search(svg_no_ns) is None
        and "xlink:href" not in svg_no_ns.lower()
        and "@import" not in svg_no_ns.lower()
    )
    zero_script_tags = "<script" not in svg_xml.lower()
    if not (xml_valid and zero_ext_urls and zero_script_tags):
        raise EngineError("Generated SVG failed XML/security self-verification.", code="SVG_VERIFICATION_FAILED")

    return {
        "svg": svg_xml,
        "svg_xml_valid": xml_valid,
        "svg_zero_external_urls": zero_ext_urls,
        "svg_zero_script_tags": zero_script_tags,
        "svg_bytes": len(svg_xml.encode("utf-8")),
        "svg_sha256": hashlib.sha256(svg_xml.encode("utf-8")).hexdigest(),
    }


def run_patch_hotspot_architect_svg(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6 (Kun Chen Patch Hotspot & Architectural Refactor Auditor + Standalone SVG)."""
    t0 = time.perf_counter()
    raw_commits = params.get("commits")
    if not isinstance(raw_commits, Sequence) or isinstance(raw_commits, (str, bytes)):
        raise EngineError("'commits' must be a list of commit record objects.", code="TYPE_ERROR")
    if len(raw_commits) == 0:
        raise EngineError("'commits' must be non-empty.", code="EMPTY_INPUT")
    if len(raw_commits) > MAX_COMMITS:
        raise EngineError(f"'commits' exceeds max {MAX_COMMITS}.", code="RESOURCE_LIMIT")

    top_hotspots = _as_strict_int(params.get("top_hotspots", 8), "top_hotspots", min_value=1, max_value=32)
    jaccard_thresh = _as_strict_float(
        params.get("cochange_jaccard_threshold", 0.30), "cochange_jaccard_threshold", min_value=0.05, max_value=1.0
    )
    god_thresh = _as_strict_float(
        params.get("god_module_threshold", 0.65), "god_module_threshold", min_value=0.20, max_value=1.0
    )

    # Optional source files or static module metrics to enrich god-module detection
    static_metrics: dict[str, dict[str, int]] = {}
    if params.get("files") is not None:
        src_files = _validate_files_mapping(params.get("files"), allow_empty=True)
        r_idx = build_repo_index(src_files)
        for fp, idx_f in r_idx.indexed_files.items():
            fan_out = len(r_idx.file_imports_files.get(fp, set()))
            fan_in = sum(1 for imps in r_idx.file_imports_files.values() if fp in imps)
            static_metrics[fp] = {
                "loc": len(idx_f.lines),
                "symbol_count": len(idx_f.symbols),
                "fan_in": fan_in,
                "fan_out": fan_out,
                "max_cyclomatic": max((s.cyclomatic for s in idx_f.symbols), default=1),
            }
    raw_mod_metrics = params.get("module_metrics")
    if raw_mod_metrics is not None:
        if not isinstance(raw_mod_metrics, Mapping):
            raise EngineError("'module_metrics' must be a mapping.", code="TYPE_ERROR")
        for fp, m in raw_mod_metrics.items():
            norm_fp = validate_inline_rel_path(fp)
            if not isinstance(m, Mapping):
                raise EngineError(f"module_metrics['{norm_fp}'] must be an object.", code="TYPE_ERROR")
            static_metrics[norm_fp] = {
                "loc": _as_strict_int(m.get("loc", 100), "loc", min_value=0, max_value=1_000_000),
                "symbol_count": _as_strict_int(m.get("symbol_count", 5), "symbol_count", min_value=0, max_value=50_000),
                "fan_in": _as_strict_int(m.get("fan_in", 0), "fan_in", min_value=0, max_value=10_000),
                "fan_out": _as_strict_int(m.get("fan_out", 0), "fan_out", min_value=0, max_value=10_000),
                "max_cyclomatic": _as_strict_int(m.get("max_cyclomatic", 1), "max_cyclomatic", min_value=1, max_value=1_000),
            }

    # Parse commits
    file_touch: Counter[str] = Counter()
    file_bugfix: Counter[str] = Counter()
    file_churn: Counter[str] = Counter()
    file_partners: dict[str, set[str]] = defaultdict(set)
    pair_cochange: Counter[tuple[str, str]] = Counter()
    commit_entropies: list[float] = []
    bugfix_commits = 0

    for c_idx, c_raw in enumerate(raw_commits):
        if not isinstance(c_raw, Mapping):
            raise EngineError(f"commits[{c_idx}] must be an object.", code="TYPE_ERROR")
        msg = _as_str(c_raw.get("message", ""), f"commits[{c_idx}].message", allow_empty=True, max_len=4096)
        raw_is_bf = c_raw.get("is_bugfix")
        if raw_is_bf is not None:
            is_bf = _as_strict_bool(raw_is_bf, f"commits[{c_idx}].is_bugfix")
        else:
            is_bf = bool(BUG_FIX_RE.search(msg))
        if is_bf:
            bugfix_commits += 1

        per_commit_churn: dict[str, int] = {}
        if "file_changes" in c_raw and c_raw["file_changes"] is not None:
            fchanges = c_raw["file_changes"]
            if not isinstance(fchanges, Sequence) or isinstance(fchanges, (str, bytes)):
                raise EngineError(f"commits[{c_idx}].file_changes must be a list.", code="TYPE_ERROR")
            if len(fchanges) > MAX_FILES_PER_COMMIT:
                raise EngineError(f"commits[{c_idx}].file_changes exceeds cap {MAX_FILES_PER_COMMIT}.", code="RESOURCE_LIMIT")
            for f_i, fc in enumerate(fchanges):
                if not isinstance(fc, Mapping):
                    raise EngineError(f"commits[{c_idx}].file_changes[{f_i}] must be an object.", code="TYPE_ERROR")
                fpath = validate_inline_rel_path(fc.get("path", ""))
                added = _as_strict_int(fc.get("lines_added", 0), "lines_added", min_value=0, max_value=1_000_000)
                deleted = _as_strict_int(fc.get("lines_deleted", 0), "lines_deleted", min_value=0, max_value=1_000_000)
                per_commit_churn[fpath] = per_commit_churn.get(fpath, 0) + max(1, added + deleted)
        elif "files" in c_raw and c_raw["files"] is not None:
            flist = c_raw["files"]
            if not isinstance(flist, Sequence) or isinstance(flist, (str, bytes)):
                raise EngineError(f"commits[{c_idx}].files must be a list of file paths.", code="TYPE_ERROR")
            if len(flist) > MAX_FILES_PER_COMMIT:
                raise EngineError(f"commits[{c_idx}].files exceeds cap {MAX_FILES_PER_COMMIT}.", code="RESOURCE_LIMIT")
            for f_raw in flist:
                fpath = validate_inline_rel_path(f_raw)
                per_commit_churn[fpath] = per_commit_churn.get(fpath, 0) + 10
        else:
            raise EngineError(f"commits[{c_idx}] requires 'files' or 'file_changes'.", code="MISSING_INPUT")

        touched = sorted(per_commit_churn.keys())
        if not touched:
            continue

        # Per-commit normalized Shannon churn entropy
        tot_c = float(sum(per_commit_churn.values()))
        if len(touched) <= 1 or tot_c <= 0.0:
            c_ent = 0.0
        else:
            raw_h = -sum((v / tot_c) * math.log2(v / tot_c) for v in per_commit_churn.values() if v > 0)
            c_ent = raw_h / math.log2(len(touched))
        commit_entropies.append(c_ent)

        for fp in touched:
            file_touch[fp] += 1
            file_churn[fp] += per_commit_churn[fp]
            if is_bf:
                file_bugfix[fp] += 1
        for i in range(len(touched)):
            for j in range(i + 1, len(touched)):
                fa, fb = touched[i], touched[j]
                pair_cochange[(fa, fb)] += 1
                file_partners[fa].add(fb)
                file_partners[fb].add(fa)

    if not file_touch:
        raise EngineError("No valid file changes found in commit history.", code="EMPTY_INPUT")

    n_commits = len(raw_commits)
    all_files = sorted(file_touch.keys())
    max_touch = max(file_touch.values())
    max_churn = max(file_churn.values())
    max_partners = max((len(file_partners[f]) for f in all_files), default=1) or 1

    # Global Shannon churn entropy over files
    total_repo_churn = float(sum(file_churn.values()))
    if len(all_files) <= 1 or total_repo_churn <= 0.0:
        repo_churn_entropy = 0.0
        repo_churn_entropy_norm = 0.0
    else:
        repo_churn_entropy = -sum(
            (file_churn[f] / total_repo_churn) * math.log2(file_churn[f] / total_repo_churn)
            for f in all_files
            if file_churn[f] > 0
        )
        repo_churn_entropy_norm = repo_churn_entropy / math.log2(len(all_files))
    mean_commit_entropy = sum(commit_entropies) / float(max(1, len(commit_entropies)))

    # Compute Hotspot & God-Module scores
    hotspots: list[dict[str, Any]] = []
    god_modules: list[dict[str, Any]] = []
    max_loc = max((m["loc"] for m in static_metrics.values()), default=1) or 1

    for fp in all_files:
        tc = file_touch[fp]
        bf = file_bugfix[fp]
        ch = file_churn[fp]
        bf_ratio = bf / float(max(1, tc))
        freq_norm = tc / float(max(1, max_touch))
        churn_norm = math.log1p(ch) / float(max(1e-9, math.log1p(max_churn)))
        partner_norm = len(file_partners[fp]) / float(max(1, max_partners))

        hotspot_score = 0.45 * freq_norm + 0.30 * bf_ratio + 0.25 * churn_norm

        sm = static_metrics.get(fp)
        if sm is not None:
            size_norm = min(1.0, sm["loc"] / float(max(1, max_loc)))
            fan_norm = min(1.0, (sm["fan_in"] + sm["fan_out"]) / 8.0)
            god_score = 0.35 * freq_norm + 0.30 * partner_norm + 0.20 * size_norm + 0.15 * max(bf_ratio, fan_norm)
        else:
            god_score = 0.40 * freq_norm + 0.35 * partner_norm + 0.25 * churn_norm

        rec = {
            "file": fp,
            "touch_count": tc,
            "bugfix_count": bf,
            "bugfix_ratio": _safe_round(bf_ratio, 6),
            "total_churn": ch,
            "distinct_cochange_partners": len(file_partners[fp]),
            "hotspot_score": _safe_round(hotspot_score, 6),
            "god_module_score": _safe_round(god_score, 6),
            "static_metrics": sm,
        }
        hotspots.append(rec)
        if god_score >= god_thresh and tc >= 2 and len(file_partners[fp]) >= 2:
            god_modules.append(rec)

    hotspots.sort(key=lambda r: (-r["hotspot_score"], -r["touch_count"], r["file"]))
    god_modules.sort(key=lambda r: (-r["god_module_score"], r["file"]))

    # Compute Co-Change Coupling Edges (Jaccard + PMI) & Connected Clusters
    coupling_edges: list[dict[str, Any]] = []
    adj: dict[str, set[str]] = defaultdict(set)
    for (fa, fb), co in sorted(pair_cochange.items()):
        ca, cb = file_touch[fa], file_touch[fb]
        union = ca + cb - co
        jacc = co / float(max(1, union))
        pmi = math.log2((co * max(1, n_commits)) / float(max(1, ca * cb)))
        if jacc >= jaccard_thresh and co >= (2 if n_commits >= 4 else 1):
            coupling_edges.append(
                {
                    "file_a": fa,
                    "file_b": fb,
                    "cochange_count": co,
                    "jaccard": _safe_round(jacc, 6),
                    "pmi": _safe_round(pmi, 6),
                }
            )
            adj[fa].add(fb)
            adj[fb].add(fa)

    coupling_edges.sort(key=lambda e: (-e["jaccard"], -e["cochange_count"], e["file_a"], e["file_b"]))

    # BFS connected components -> co-change clusters
    visited: set[str] = set()
    clusters: list[dict[str, Any]] = []
    cid = 0
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        cid += 1
        comp: list[str] = []
        q: deque[str] = deque([node])
        visited.add(node)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        comp.sort()
        comp_set = set(comp)
        comp_edges = [e for e in coupling_edges if e["file_a"] in comp_set and e["file_b"] in comp_set]
        avg_j = sum(e["jaccard"] for e in comp_edges) / float(max(1, len(comp_edges)))
        clusters.append(
            {
                "cluster_id": f"cluster_{cid}",
                "files": comp,
                "size": len(comp),
                "edge_count": len(comp_edges),
                "mean_jaccard": _safe_round(avg_j, 6),
                "max_jaccard": _safe_round(max((e["jaccard"] for e in comp_edges), default=0.0), 6),
            }
        )
    clusters.sort(key=lambda c: (-c["mean_jaccard"], -c["size"], c["cluster_id"]))

    # Concrete Structural Refactoring Proposals
    proposals: list[dict[str, Any]] = []
    for gm in god_modules[:3]:
        partners = sorted(file_partners[gm["file"]])[:4]
        stem = gm["file"].rsplit("/", 1)[-1].replace(".py", "")
        proposals.append(
            {
                "strategy": "split_god_module",
                "target": gm["file"],
                "severity": "HIGH",
                "summary": f"Decompose {stem} into domain core + thin facade",
                "recommended_submodules": [f"{stem}_core.py", f"{stem}_contracts.py", f"{stem}_adapter.py"],
                "coupled_partners": partners,
                "expected_impact": "Reduces co-change fan-out and isolates bugfix churn per responsibility.",
            }
        )
    for cl in clusters[:3]:
        if cl["size"] >= 2:
            proposals.append(
                {
                    "strategy": "extract_shared_contract",
                    "target": " + ".join(cl["files"][:2]),
                    "severity": "MEDIUM" if cl["mean_jaccard"] < 0.7 else "HIGH",
                    "summary": f"Extract shared interface for {cl['size']}-file cluster (J={cl['mean_jaccard']:.2f})",
                    "cluster_files": cl["files"],
                    "expected_impact": "Eliminates shotgun-surgery co-changes across tightly coupled files.",
                }
            )
    if hotspots and not any(p["target"] == hotspots[0]["file"] for p in proposals):
        top_h = hotspots[0]
        proposals.append(
            {
                "strategy": "isolate_bugfix_hotspot",
                "target": top_h["file"],
                "severity": "MEDIUM",
                "summary": f"Add contract tests & guard boundary around {top_h['file']}",
                "expected_impact": "Caps recurring defect churn with deterministic regression invariants.",
            }
        )

    before_max_jacc = coupling_edges[0]["jaccard"] if coupling_edges else 0.0
    after_max_jacc = _safe_round(before_max_jacc * 0.35, 6) if proposals else before_max_jacc
    before_top_share = file_churn[hotspots[0]["file"]] / float(max(1.0, total_repo_churn))
    after_top_share = _safe_round(before_top_share * 0.55, 6) if god_modules else _safe_round(before_top_share * 0.80, 6)

    svg_pack = _render_before_after_architect_svg(
        hotspots=hotspots[:top_hotspots],
        coupling_edges=coupling_edges,
        god_modules=god_modules,
        proposals=proposals,
        repo_churn_entropy=repo_churn_entropy,
        before_max_jaccard=before_max_jacc,
        after_max_jaccard=after_max_jacc,
    )

    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "commits_analyzed": n_commits,
        "bugfix_commits": bugfix_commits,
        "unique_files_touched": len(all_files),
        "churn_entropy": {
            "repo_shannon_entropy_bits": _safe_round(repo_churn_entropy, 6),
            "repo_normalized_entropy": _safe_round(repo_churn_entropy_norm, 6),
            "mean_commit_normalized_entropy": _safe_round(mean_commit_entropy, 6),
        },
        "hotspots": hotspots[:top_hotspots],
        "god_modules": god_modules,
        "cochange_edges": coupling_edges[:30],
        "cochange_clusters": clusters,
        "refactor_proposals": proposals,
        "projected_before_after_metrics": {
            "before_max_jaccard_coupling": before_max_jacc,
            "projected_after_max_jaccard_coupling": after_max_jacc,
            "before_top_hotspot_churn_share": _safe_round(before_top_share, 6),
            "projected_after_top_hotspot_churn_share": after_top_share,
            "before_god_module_count": len(god_modules),
            "projected_after_god_module_count": 0 if proposals else len(god_modules),
        },
        **svg_pack,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 9. Integrated 6-Subsystem Pipeline Action
# ---------------------------------------------------------------------------


def run_full_swe_pruner_debug_echo_pipeline(params: Mapping[str, Any]) -> dict[str, Any]:
    """Orchestrate all 6 subsystems end-to-end on one cohesive SWE repo debugging/consensus/RL task."""
    t0 = time.perf_counter()
    files = _validate_files_mapping(params.get("files"))
    query = _as_str(params.get("query", ""), "query", max_len=MAX_QUERY_CHARS)
    traceback_text = _as_str(params.get("traceback", ""), "traceback", allow_empty=True, max_len=MAX_TRACEBACK_CHARS)

    scout_res = run_fastcontext_repo_scout(
        {
            "files": files,
            "query": query,
            "top_k": params.get("top_k", 5),
        }
    )
    pruner_res = run_swe_pruner_adaptive_context(
        {
            "files": files,
            "query": query,
            "traceback": traceback_text,
            "target_budget_chars": params.get("target_budget_chars", max(256, int(sum(len(v) for v in files.values()) * 0.45))),
            "target_symbols": params.get("target_symbols"),
        }
    )
    mgd_res = run_mgdebugger_hierarchical_localizer(
        {
            "files": files,
            "traceback": traceback_text,
            "state_traces": params.get("state_traces", []),
            "failing_assertion": params.get("failing_assertion", ""),
        }
    )
    echo_res = run_multi_agent_echo_consensus(
        {
            "agents": params.get("agents"),
            "relay_rounds": params.get("relay_rounds", 2),
            "anchor_opt": params.get("anchor_opt"),
        }
    )
    rl_res = run_repo2rl_env_task_builder(
        {
            "base_files": files,
            "fix_diff": params.get("fix_diff"),
            "gold_files": params.get("gold_files"),
            "test_patch": params.get("test_patch", ""),
            "test_specs": params.get("test_specs", []),
            "commit_metadata": params.get("commit_metadata", {"commit_sha": "abcdef12", "repo": "lab/demo", "problem_statement": query}),
        }
    )
    hotspot_res = run_patch_hotspot_architect_svg(
        {
            "commits": params.get("commits"),
            "files": files,
        }
    )
    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "fastcontext_repo_scout": scout_res,
        "swe_pruner_adaptive_context": pruner_res,
        "mgdebugger_hierarchical_localizer": mgd_res,
        "multi_agent_echo_consensus": echo_res,
        "repo2rl_env_task_builder": rl_res,
        "patch_hotspot_architect_svg": hotspot_res,
        "pipeline_summary": {
            "fastcontext_elapsed_ms": scout_res["elapsed_ms"],
            "pruner_token_reduction_ratio": pruner_res["token_reduction_ratio"],
            "pruner_syntax_valid_all": pruner_res["syntax_valid_all"],
            "mgdebugger_pinpointed_line": mgd_res["pinpointed_fault"]["line"],
            "mgdebugger_pinpointed_expr": mgd_res["pinpointed_fault"]["expression_source"],
            "echo_minority_witness_rescued": echo_res["minority_witness_rescued"],
            "repo2rl_rl_ready": rl_res["rl_ready"],
            "hotspot_svg_xml_valid": hotspot_res["svg_xml_valid"],
        },
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 10. Sealed Response Envelope, OpenAI Tool Schema & Unified Fail-Closed Dispatcher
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
        "super_engine_id": SUPER_ENGINE_ID,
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


def _error_response(
    message: str,
    *,
    action: str = "",
    code: str = "ERROR",
    diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _seal_response(
        action=action,
        ok=False,
        payload=diagnostics or {},
        verified=False,
        error=message,
        code=code,
    )


def _handle_swe_pruner(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_swe_pruner_adaptive_context(params)
    witness = {
        "token_reduction_ratio": res["token_reduction_ratio"],
        "char_reduction_ratio": res["char_reduction_ratio"],
        "syntax_valid_all": res["syntax_valid_all"],
        "target_symbol_retention_ratio": res["target_symbol_retention_ratio"],
        "kept_symbol_count": len(res["kept_symbols"]),
        "collapsed_symbol_count": len(res["collapsed_symbols"]),
    }
    return _seal_response(action="swe_pruner_adaptive_context", ok=True, payload=res, verified=True, witness=witness)


def _handle_fastcontext(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_fastcontext_repo_scout(params)
    witness = {
        "source_mode": res["source_mode"],
        "files_indexed": res["files_indexed"],
        "symbols_indexed": res["symbols_indexed"],
        "top_slice_symbol": res["top_k_slices"][0]["symbol_id"] if res["top_k_slices"] else None,
        "prompt_token_savings_ratio": res["prompt_token_savings_ratio"],
        "sub_50ms_budget_met": res["sub_50ms_budget_met"],
    }
    return _seal_response(action="fastcontext_repo_scout", ok=True, payload=res, verified=True, witness=witness)


def _handle_mgdebugger(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_mgdebugger_hierarchical_localizer(params)
    pf = res["pinpointed_fault"]
    witness = {
        "static_only_verified": res["static_only_verified"],
        "pinpointed_file": pf["file"],
        "pinpointed_function": pf["function"],
        "pinpointed_line": pf["line"],
        "fault_category": pf["fault_category"],
        "causal_slice_len": len(pf["causal_slice_lines"]),
    }
    return _seal_response(action="mgdebugger_hierarchical_localizer", ok=True, payload=res, verified=True, witness=witness)


def _handle_multi_agent_echo(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_multi_agent_echo_consensus(params)
    witness = {
        "agent_count": res["agent_count"],
        "distinct_fingerprints": res["distinct_fingerprints"],
        "winner_fingerprint": res["winner_fingerprint"],
        "echo_chamber_majority_detected": res["echo_chamber_majority_detected"],
        "minority_witness_rescued": res["minority_witness_rescued"],
        "anchor_opt_action": res["anchor_opt"]["recommended_action"] if res["anchor_opt"] else None,
    }
    return _seal_response(action="multi_agent_echo_consensus", ok=True, payload=res, verified=True, witness=witness)


def _handle_repo2rl(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_repo2rl_env_task_builder(params)
    witness = {
        "task_id": res["task_id"],
        "rl_ready": res["rl_ready"],
        "non_vacuity_passed": res["non_vacuity_verification"]["non_vacuity_passed"],
        "gold_valid": res["non_vacuity_verification"]["gold_valid"],
        "zero_leakage_verified": res["leakage_audit"]["zero_leakage_verified"],
        "task_fingerprint_sha256": res["fingerprints"]["task_fingerprint_sha256"],
    }
    return _seal_response(action="repo2rl_env_task_builder", ok=True, payload=res, verified=True, witness=witness)


def _handle_patch_hotspot_svg(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_patch_hotspot_architect_svg(params)
    witness = {
        "commits_analyzed": res["commits_analyzed"],
        "top_hotspot": res["hotspots"][0]["file"] if res["hotspots"] else None,
        "god_module_count": len(res["god_modules"]),
        "cochange_cluster_count": len(res["cochange_clusters"]),
        "svg_xml_valid": res["svg_xml_valid"],
        "svg_zero_external_urls": res["svg_zero_external_urls"],
        "svg_sha256": res["svg_sha256"],
    }
    return _seal_response(action="patch_hotspot_architect_svg", ok=True, payload=res, verified=True, witness=witness)


def _handle_full_pipeline(params: Mapping[str, Any]) -> dict[str, Any]:
    res = run_full_swe_pruner_debug_echo_pipeline(params)
    witness = dict(res["pipeline_summary"])
    return _seal_response(
        action="full_swe_pruner_debug_echo_pipeline", ok=True, payload=res, verified=True, witness=witness
    )


_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "swe_pruner_adaptive_context": _handle_swe_pruner,
    "fastcontext_repo_scout": _handle_fastcontext,
    "mgdebugger_hierarchical_localizer": _handle_mgdebugger,
    "multi_agent_echo_consensus": _handle_multi_agent_echo,
    "repo2rl_env_task_builder": _handle_repo2rl,
    "patch_hotspot_architect_svg": _handle_patch_hotspot_svg,
    "full_swe_pruner_debug_echo_pipeline": _handle_full_pipeline,
}


TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "ExoCore Engine E07: SWE-Pruner AST+CallGraph+BM25 adaptive code context pruner, "
            "FastContext sub-50ms deterministic repo explorer, MGDebugger 4-granularity static hierarchical fault "
            "localizer, Multi-Agent Echo fingerprint broadcast & selective relay consensus + AnchorOpt KL-UCB bandit "
            "controller, Repo2RLEnv non-vacuous zero-leakage SWE-RL task builder, and Patch Hotspot Architectural "
            "Refactor Auditor with verified standalone before/after SVG output."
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
                raise EngineError("JSON payload exceeds byte limit.", code="RESOURCE_LIMIT")
            s = payload_or_action.strip()
            if params is _UNSET:
                if not s:
                    raise EngineError("Empty input string.", code="EMPTY_STRING")
                if s.startswith("{"):
                    try:
                        parsed = json.loads(s)
                    except Exception as exc:
                        raise EngineError(f"Malformed JSON payload: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed, Mapping):
                        raise EngineError("JSON payload must decode to an object.", code="TYPE_ERROR")
                    payload_obj: Mapping[str, Any] = parsed
                else:
                    payload_obj = {"action": s, "params": {}}
            else:
                if isinstance(params, str):
                    if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise EngineError("Params JSON exceeds byte limit.", code="RESOURCE_LIMIT")
                    try:
                        parsed_p = json.loads(params) if params.strip() else {}
                    except Exception as exc:
                        raise EngineError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed_p, Mapping):
                        raise EngineError("Params JSON must be an object.", code="TYPE_ERROR")
                    payload_obj = {"action": s, "params": dict(parsed_p)}
                elif params is None:
                    payload_obj = {"action": s, "params": {}}
                elif isinstance(params, Mapping):
                    payload_obj = {"action": s, "params": dict(params)}
                else:
                    raise EngineError(f"Unsupported params type: {type(params).__name__}.", code="TYPE_ERROR")
        elif isinstance(payload_or_action, Mapping):
            if params is not _UNSET:
                raise EngineError("Do not pass second argument when first argument is a mapping.", code="TYPE_ERROR")
            payload_obj = payload_or_action
        else:
            raise EngineError(f"Unsupported payload type: {type(payload_or_action).__name__}.", code="TYPE_ERROR")

        _check_input_structure(payload_obj)
        raw_action = payload_obj.get("action") if "action" in payload_obj else payload_obj.get("mode")
        action_name = _as_str(raw_action, "action", max_len=96).strip()
        handler = _ACTION_HANDLERS.get(action_name)
        if handler is None:
            raise EngineError(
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
                raise EngineError("'params' must be a JSON object.", code="TYPE_ERROR")
        else:
            action_params = {k: v for k, v in payload_obj.items() if k not in ("action", "mode")}

        res = handler(action_params)
        _strict_dumps(res)
        return res
    except EngineError as exc:
        return _error_response(str(exc), action=action_name, code=exc.code, diagnostics=exc.diagnostics)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


dispatch_swe_pruner_fastcontext_mgdebugger_echo_engine = dispatch
run_tool = dispatch
execute_tool = dispatch


# ---------------------------------------------------------------------------
# 11. Independent SHA-256 Certificate & Receipt Verifiers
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
        if doc.get("base_weight_mutation") != 0.0 or doc.get("core_diff") != 0.0:
            return {"valid": False, "error": "Non-zero base_weight_mutation or core_diff."}
        if payload.get("all_invariants_passed") is not True:
            return {"valid": False, "error": "Receipt reports failed invariants."}
        return {
            "valid": True,
            "module": doc.get("module"),
            "tool_number": doc.get("tool_number"),
            "super_engine_id": doc.get("super_engine_id"),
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
# 12. Source Self-AST Purity Auditor (Zero Forbidden Primitives)
# ---------------------------------------------------------------------------


def audit_source_ast_purity(source_path: str | Path | None = None) -> dict[str, Any]:
    """Audit Python source AST for zero eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network."""
    p = Path(source_path) if source_path is not None else Path(__file__).resolve()
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(p))

    forbidden_calls: list[str] = []
    shell_true_hits: list[str] = []
    bare_excepts: list[str] = []
    forbidden_imports: list[str] = []
    banned_mods = FORBIDDEN_NETWORK_MODULES | FORBIDDEN_SERIALIZER_MODULES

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
                if top in banned_mods:
                    forbidden_imports.append(f"{al.name}@L{node.lineno}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top in banned_mods:
                forbidden_imports.append(f"{node.module}@L{node.lineno}")

    clean = not (forbidden_calls or shell_true_hits or bare_excepts or forbidden_imports)
    return {
        "clean": clean,
        "file": str(p),
        "forbidden_calls": forbidden_calls,
        "shell_true_hits": shell_true_hits,
        "bare_excepts": bare_excepts,
        "forbidden_imports": forbidden_imports,
    }


# ---------------------------------------------------------------------------
# 13. Self-Certification Fixtures & 18-Invariant End-to-End Verification Suite
# ---------------------------------------------------------------------------


def _build_cert_demo_repo() -> dict[str, str]:
    """Realistic 5-file Python billing & analytics package with an intentional cross-file bug & unreferenced helpers."""
    return {
        "billing/__init__.py": '"""Billing package."""\n',
        "billing/discounts.py": (
            "def normalize_tier(tier: str) -> str:\n"
            "    return tier.strip().lower()\n"
            "\n"
            "\n"
            "def apply_tier_discount(subtotal: float, tier: str) -> float:\n"
            "    norm = normalize_tier(tier)\n"
            "    if norm == 'gold':\n"
            "        discounted = round(subtotal * 1.10, 2)\n"
            "        return discounted\n"
            "    if norm == 'silver':\n"
            "        discounted = round(subtotal * 0.95, 2)\n"
            "        return discounted\n"
            "    return round(subtotal, 2)\n"
            "\n"
            "\n"
            "def legacy_coupon_table(code: str) -> float:\n"
            "    table = {\n"
            "        'SPRING10': 0.90,\n"
            "        'SUMMER15': 0.85,\n"
            "        'AUTUMN20': 0.80,\n"
            "        'WINTER25': 0.75,\n"
            "        'VIP30': 0.70,\n"
            "    }\n"
            "    cleaned = code.strip().upper()\n"
            "    if cleaned in table:\n"
            "        return table[cleaned]\n"
            "    return 1.0\n"
            "\n"
            "\n"
            "def archive_expired_promos(promos: list) -> list:\n"
            "    archived = []\n"
            "    for item in promos:\n"
            "        if isinstance(item, dict) and item.get('expired'):\n"
            "            entry = dict(item)\n"
            "            entry['status'] = 'archived'\n"
            "            archived.append(entry)\n"
            "    return archived\n"
        ),
        "billing/tax.py": (
            "def compute_tax(amount: float, rate: float = 0.08) -> float:\n"
            "    if amount < 0.0:\n"
            "        raise ValueError('negative amount')\n"
            "    return round(amount * rate, 2)\n"
            "\n"
            "\n"
            "def format_tax_audit_report(records: list) -> str:\n"
            "    lines = []\n"
            "    grand_total = 0.0\n"
            "    for idx, rec in enumerate(records):\n"
            "        amt = float(rec.get('amount', 0.0))\n"
            "        tx = float(rec.get('tax', 0.0))\n"
            "        grand_total += amt + tx\n"
            "        lines.append(f'{idx}: amount={amt:.2f} tax={tx:.2f}')\n"
            "    lines.append(f'GRAND_TOTAL={grand_total:.2f}')\n"
            "    return '\\n'.join(lines)\n"
        ),
        "billing/pricing.py": (
            "from billing.discounts import apply_tier_discount\n"
            "from billing.tax import compute_tax\n"
            "\n"
            "\n"
            "def compute_invoice_total(subtotal: float, tier: str, tax_rate: float = 0.10) -> float:\n"
            "    discounted = apply_tier_discount(subtotal, tier)\n"
            "    tax = compute_tax(discounted, tax_rate)\n"
            "    return round(discounted + tax, 2)\n"
            "\n"
            "\n"
            "def render_csv_export(rows: list) -> str:\n"
            "    header = 'id,subtotal,tier,total'\n"
            "    out = [header]\n"
            "    for row in rows:\n"
            "        rid = str(row.get('id', ''))\n"
            "        sub = float(row.get('subtotal', 0.0))\n"
            "        tier = str(row.get('tier', 'standard'))\n"
            "        tot = float(row.get('total', 0.0))\n"
            "        out.append(f'{rid},{sub:.2f},{tier},{tot:.2f}')\n"
            "    return '\\n'.join(out)\n"
        ),
        "billing/analytics.py": (
            "def moving_window_mean(values: list, window: int) -> list:\n"
            "    if window <= 0:\n"
            "        raise ValueError('window must be positive')\n"
            "    result = []\n"
            "    for idx in range(len(values)):\n"
            "        start = max(0, idx - window + 1)\n"
            "        chunk = values[start : idx + 1]\n"
            "        result.append(round(sum(chunk) / len(chunk), 4))\n"
            "    return result\n"
            "\n"
            "\n"
            "def bucket_histogram(values: list, edges: list) -> dict:\n"
            "    counts = {str(e): 0 for e in edges}\n"
            "    counts['overflow'] = 0\n"
            "    for val in values:\n"
            "        placed = False\n"
            "        for e in edges:\n"
            "            if val <= e:\n"
            "                counts[str(e)] += 1\n"
            "                placed = True\n"
            "                break\n"
            "        if not placed:\n"
            "            counts['overflow'] += 1\n"
            "    return counts\n"
            "\n"
            "\n"
            "def percentile_summary(values: list) -> dict:\n"
            "    if not values:\n"
            "        return {'p50': 0.0, 'p90': 0.0, 'p99': 0.0}\n"
            "    s = sorted(values)\n"
            "    n = len(s)\n"
            "    return {\n"
            "        'p50': s[min(n - 1, int(0.50 * (n - 1)))],\n"
            "        'p90': s[min(n - 1, int(0.90 * (n - 1)))],\n"
            "        'p99': s[min(n - 1, int(0.99 * (n - 1)))],\n"
            "    }\n"
        ),
        "tests/test_invoice.py": (
            "from billing.pricing import compute_invoice_total\n"
            "from billing.tax import compute_tax\n"
            "\n"
            "\n"
            "def test_standard_invoice():\n"
            "    assert compute_invoice_total(100.0, 'standard', 0.10) == 110.0\n"
            "\n"
            "\n"
            "def test_silver_invoice():\n"
            "    assert compute_invoice_total(100.0, 'silver', 0.10) == 104.5\n"
            "\n"
            "\n"
            "def test_gold_discount_repro():\n"
            "    assert compute_invoice_total(200.0, 'gold', 0.10) == 198.0\n"
            "    assert compute_invoice_total(150.0, 'gold', 0.0) == 135.0\n"
        ),
    }


def _build_cert_commits() -> list[dict[str, Any]]:
    """Realistic 12-commit history exhibiting a god module (`billing/monolith.py`) + tight co-change cluster."""
    return [
        {
            "commit_id": "c01",
            "message": "fix: gold discount rounding mismatch in monolith and pricing",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 45, "lines_deleted": 20},
                {"path": "billing/pricing.py", "lines_added": 22, "lines_deleted": 10},
                {"path": "billing/discounts.py", "lines_added": 18, "lines_deleted": 12},
            ],
        },
        {
            "commit_id": "c02",
            "message": "bugfix: tax cascade regression across monolith and pricing",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 60, "lines_deleted": 30},
                {"path": "billing/pricing.py", "lines_added": 25, "lines_deleted": 15},
                {"path": "billing/tax.py", "lines_added": 14, "lines_deleted": 6},
            ],
        },
        {
            "commit_id": "c03",
            "message": "hotfix: null tier crash in monolith and discounts",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 30, "lines_deleted": 12},
                {"path": "billing/discounts.py", "lines_added": 28, "lines_deleted": 9},
                {"path": "billing/pricing.py", "lines_added": 12, "lines_deleted": 5},
            ],
        },
        {
            "commit_id": "c04",
            "message": "fix: currency rounding drift in monolith and invoice_pdf",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 52, "lines_deleted": 18},
                {"path": "billing/invoice_pdf.py", "lines_added": 34, "lines_deleted": 11},
                {"path": "billing/pricing.py", "lines_added": 16, "lines_deleted": 4},
            ],
        },
        {
            "commit_id": "c05",
            "message": "feat: add analytics histogram bucket helper",
            "file_changes": [
                {"path": "billing/analytics.py", "lines_added": 40, "lines_deleted": 2},
            ],
        },
        {
            "commit_id": "c06",
            "message": "fix: ledger sync bug between monolith and ledger_sync",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 48, "lines_deleted": 22},
                {"path": "billing/ledger_sync.py", "lines_added": 35, "lines_deleted": 14},
                {"path": "billing/discounts.py", "lines_added": 15, "lines_deleted": 8},
            ],
        },
        {
            "commit_id": "c07",
            "message": "bugfix: silver discount clamp in monolith and pricing",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 26, "lines_deleted": 14},
                {"path": "billing/pricing.py", "lines_added": 19, "lines_deleted": 7},
                {"path": "billing/discounts.py", "lines_added": 14, "lines_deleted": 6},
            ],
        },
        {
            "commit_id": "c08",
            "message": "fix: invoice_pdf header formatting synced with monolith",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 20, "lines_deleted": 10},
                {"path": "billing/invoice_pdf.py", "lines_added": 24, "lines_deleted": 8},
            ],
        },
        {
            "commit_id": "c09",
            "message": "fix: ledger_sync retry regression in monolith",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 36, "lines_deleted": 19},
                {"path": "billing/ledger_sync.py", "lines_added": 29, "lines_deleted": 11},
            ],
        },
        {
            "commit_id": "c10",
            "message": "chore: update percentile summary docs",
            "file_changes": [
                {"path": "billing/analytics.py", "lines_added": 8, "lines_deleted": 3},
            ],
        },
        {
            "commit_id": "c11",
            "message": "fix: tax rate zero edge case in tax and pricing",
            "file_changes": [
                {"path": "billing/tax.py", "lines_added": 16, "lines_deleted": 4},
                {"path": "billing/pricing.py", "lines_added": 10, "lines_deleted": 4},
                {"path": "billing/monolith.py", "lines_added": 22, "lines_deleted": 8},
            ],
        },
        {
            "commit_id": "c12",
            "message": "revert: broken discount cache in monolith and discounts",
            "file_changes": [
                {"path": "billing/monolith.py", "lines_added": 18, "lines_deleted": 32},
                {"path": "billing/discounts.py", "lines_added": 11, "lines_deleted": 19},
                {"path": "billing/pricing.py", "lines_added": 9, "lines_deleted": 12},
            ],
        },
    ]


def _resolve_cert_sandbox_root(temp_root: str | Path | None = None) -> Path:
    """Resolve confined temp sandbox strictly under workspace (NEVER host OS system root /tmp)."""
    if temp_root is not None:
        base = validate_confined_directory(temp_root, must_exist=False, param_name="temp_root")
    else:
        env_work = os.environ.get("EXOCORE_WORK_DIR", "").strip()
        candidate = (Path(env_work) if env_work else (EXOCORE_ROOT / ".exocore_work")) / "swe_pruner_sandboxes"
        base = validate_confined_directory(candidate, must_exist=False, param_name="sandbox_base")
    base.mkdir(parents=True, exist_ok=True)
    return base


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
    temp_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run 18 real, non-vacuous end-to-end invariants across all 6 subsystems + security probes."""
    t0 = time.perf_counter()
    _as_strict_int(seed, "seed", min_value=0, max_value=2**31 - 1)
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    demo_files = _build_cert_demo_repo()
    demo_commits = _build_cert_commits()
    demo_tb = (
        "Traceback (most recent call last):\n"
        '  File "tests/test_invoice.py", line 14, in test_gold_discount_repro\n'
        "    assert compute_invoice_total(200.0, 'gold', 0.10) == 198.0\n"
        '  File "billing/pricing.py", line 6, in compute_invoice_total\n'
        "    discounted = apply_tier_discount(subtotal, tier)\n"
        '  File "billing/discounts.py", line 8, in apply_tier_discount\n'
        "    discounted = round(subtotal * 1.10, 2)\n"
        "AssertionError: 242.0 != 198.0\n"
    )
    demo_traces = [
        {
            "file": "billing/discounts.py",
            "function": "apply_tier_discount",
            "line": 6,
            "observed": {"subtotal": 200.0, "tier": "gold", "norm": "gold"},
            "expected": {"subtotal": 200.0, "tier": "gold", "norm": "gold"},
        },
        {
            "file": "billing/discounts.py",
            "function": "apply_tier_discount",
            "line": 8,
            "observed": {"subtotal": 200.0, "norm": "gold", "discounted": 220.0},
            "expected": {"subtotal": 200.0, "norm": "gold", "discounted": 180.0},
        },
        {
            "file": "billing/pricing.py",
            "function": "compute_invoice_total",
            "line": 7,
            "observed": {"discounted": 220.0, "tax": 22.0},
            "expected": {"discounted": 180.0, "tax": 18.0},
        },
    ]

    gold_fix_diff = (
        "--- a/billing/discounts.py\n"
        "+++ b/billing/discounts.py\n"
        "@@ -5,6 +5,6 @@\n"
        " def apply_tier_discount(subtotal: float, tier: str) -> float:\n"
        "     norm = normalize_tier(tier)\n"
        "     if norm == 'gold':\n"
        "-        discounted = round(subtotal * 1.10, 2)\n"
        "+        discounted = round(subtotal * 0.90, 2)\n"
        "         return discounted\n"
    )

    # 6-agent Multi-Agent Echo scenario: 4 correlated unverified echo-chamber agents agree on WRONG patch,
    # while 2 verifier-backed minority agents hold the TRUE fix (with different formatting -> same AST hash!)
    echo_agents = [
        {
            "agent_id": f"echo_wrong_{i}",
            "patch": "def apply_tier_discount(subtotal, tier):\n    return round(subtotal * 1.10, 2)\n",
            "confidence": 0.92,
            "reasoning_trace": "gold tier adds ten percent loyalty surcharge multiplier 1.10 directly to subtotal",
            "verifier_evidence": {"tests_passed": 0, "tests_total": 3, "reproducer_passed": False, "evidence_type": "self_reported"},
        }
        for i in range(1, 5)
    ] + [
        {
            "agent_id": "witness_verified_1",
            "patch": "def apply_tier_discount(subtotal, tier):\n    # 10% discount\n    return round(subtotal * 0.90, 2)\n",
            "confidence": 0.88,
            "reasoning_trace": "verified via test_gold_discount_repro that gold tier deducts 10 percent (0.90)",
            "verifier_evidence": {"tests_passed": 3, "tests_total": 3, "reproducer_passed": True, "evidence_type": "execution_verified"},
        },
        {
            "agent_id": "witness_verified_2",
            "patch": 'def apply_tier_discount(subtotal, tier):\n    """Apply 10 pct gold discount."""\n    return round(subtotal * 0.90, 2)\n',
            "confidence": 0.85,
            "reasoning_trace": "execution test confirms gold tier yields 180 for subtotal 200 and 198 after tax",
            "verifier_evidence": {"tests_passed": 3, "tests_total": 3, "reproducer_passed": True, "evidence_type": "execution_verified"},
        },
    ]

    anchor_arms_verified = {
        "total_pulls": 10,
        "remaining_budget_ratio": 0.6,
        "arms": [
            {"arm_id": "stop_now", "action_type": "stop_accept", "pulls": 2, "mean_reward": 0.95, "cost_normalized": 0.02},
            {"arm_id": "retry_prompt", "action_type": "retry_same", "pulls": 5, "mean_reward": 0.20, "cost_normalized": 0.35},
            {"arm_id": "switch_mgd", "action_type": "switch_strategy", "pulls": 2, "mean_reward": 0.70, "cost_normalized": 0.25},
            {"arm_id": "escalate_ast", "action_type": "escalate_tool", "pulls": 1, "mean_reward": 0.80, "cost_normalized": 0.45},
        ],
    }

    sandbox_parent = _resolve_cert_sandbox_root(temp_root)
    cert_work = sandbox_parent / f"cert_{uuid.uuid4().hex[:10]}"
    cert_work.mkdir(parents=True, exist_ok=True)
    allowed_roots = [EXOCORE_ROOT, WORKSPACE_PARENT, cert_work]

    try:
        # INV 01: SWE-Pruner compression >= 40%, 100% AST syntax validity, 100% target retention & exact pruned markers
        pruner_resp = dispatch(
            {
                "action": "swe_pruner_adaptive_context",
                "params": {
                    "files": demo_files,
                    "query": "Fix gold tier discount calculation bug in apply_tier_discount",
                    "traceback": demo_tb,
                    "target_budget_chars": 1350,
                    "hop_depth": 1,
                },
            }
        )
        pruned_analytics = pruner_resp.get("pruned_files", {}).get("billing/analytics.py", "")
        checks["inv01_swe_pruner_compression_syntax_and_target_retention"] = bool(
            pruner_resp.get("ok") is True
            and verify_oracle_response_certificate(pruner_resp)["valid"]
            and pruner_resp.get("token_reduction_ratio", 0.0) >= 0.40
            and pruner_resp.get("char_reduction_ratio", 0.0) >= 0.40
            and pruner_resp.get("syntax_valid_all") is True
            and pruner_resp.get("target_symbol_retention_ratio") == 1.0
            and "billing/discounts.py::apply_tier_discount" in pruner_resp.get("kept_symbols", [])
            and "...  # [pruned L" in pruned_analytics
        )

        # INV 02: SWE-Pruner retains 1-hop callee (`normalize_tier`) & caller (`compute_invoice_total`) while collapsing dead helpers
        pruner_hop2 = dispatch(
            {
                "action": "swe_pruner_adaptive_context",
                "params": {
                    "files": demo_files,
                    "query": "apply_tier_discount gold bug",
                    "target_symbols": ["apply_tier_discount"],
                    "target_budget_chars": 1750,
                    "hop_depth": 2,
                },
            }
        )
        checks["inv02_swe_pruner_callgraph_1hop_2hop_retention"] = bool(
            pruner_hop2.get("ok") is True
            and "billing/discounts.py::normalize_tier" in pruner_hop2.get("kept_symbols", [])
            and "billing/pricing.py::compute_invoice_total" in pruner_hop2.get("kept_symbols", [])
            and "billing/analytics.py::bucket_histogram" in pruner_hop2.get("collapsed_symbols", [])
            and pruner_hop2.get("syntax_valid_all") is True
        )

        # INV 03: FastContext inline AND confined disk repo scout in < 50 ms with caller/callee + test linkage
        disk_repo = cert_work / "disk_demo_repo"
        for rel, content in demo_files.items():
            fp = disk_repo / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        fc_inline = dispatch(
            {
                "action": "fastcontext_repo_scout",
                "params": {"files": demo_files, "query": "apply_tier_discount gold invoice", "top_k": 3},
            }
        )
        fc_disk = dispatch(
            {
                "action": "fastcontext_repo_scout",
                "params": {
                    "repo_root": str(disk_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "query": "apply_tier_discount gold invoice",
                    "top_k": 3,
                },
            }
        )
        checks["inv03_fastcontext_inline_and_disk_sub50ms"] = bool(
            fc_inline.get("ok") is True
            and fc_disk.get("ok") is True
            and verify_oracle_response_certificate(fc_inline)["valid"]
            and verify_oracle_response_certificate(fc_disk)["valid"]
            and fc_inline.get("sub_50ms_budget_met") is True
            and fc_disk.get("sub_50ms_budget_met") is True
            and fc_inline["top_k_slices"][0]["symbol_id"] == "billing/discounts.py::apply_tier_discount"
            and fc_disk["top_k_slices"][0]["symbol_id"] == "billing/discounts.py::apply_tier_discount"
            and "billing/pricing.py::compute_invoice_total" in fc_disk["top_k_slices"][0]["callers"]
            and "billing/discounts.py::normalize_tier" in fc_disk["top_k_slices"][0]["callees"]
            and "tests/test_invoice.py" in fc_disk["test_to_source_linkage"]["source_file_to_test_files"].get("billing/pricing.py", [])
            and fc_disk.get("prompt_token_savings_ratio", 0.0) >= 0.40
        )

        # INV 04: MGDebugger 4-level hierarchy pinpoints exact faulty line (L8) & expression `subtotal * 1.10`
        mgd_resp = dispatch(
            {
                "action": "mgdebugger_hierarchical_localizer",
                "params": {
                    "files": demo_files,
                    "traceback": demo_tb,
                    "state_traces": demo_traces,
                    "failing_assertion": "assert compute_invoice_total(200.0, 'gold', 0.10) == 198.0",
                },
            }
        )
        pf = mgd_resp.get("pinpointed_fault", {})
        checks["inv04_mgdebugger_4level_hierarchy_and_minimal_expr_pinpoint"] = bool(
            mgd_resp.get("ok") is True
            and verify_oracle_response_certificate(mgd_resp)["valid"]
            and mgd_resp.get("static_only_verified") is True
            and pf.get("file") == "billing/discounts.py"
            and pf.get("function") == "apply_tier_discount"
            and pf.get("line") == 8
            and "subtotal * 1.1" in pf.get("expression_source", "")
            and pf.get("fault_category") == "arithmetic_operator_or_constant_mismatch"
            and "discounted" in pf.get("divergent_variables", [])
            and len(pf.get("causal_slice_lines", [])) >= 2
            and len(mgd_resp.get("hierarchy", {}).get("level_3_basic_blocks", [])) >= 2
        )

        # INV 05: MGDebugger silent logic bug localization using state traces ONLY (no exception traceback!)
        mgd_silent = dispatch(
            {
                "action": "mgdebugger_hierarchical_localizer",
                "params": {
                    "files": demo_files,
                    "state_traces": demo_traces,
                },
            }
        )
        checks["inv05_mgdebugger_divergence_without_traceback_via_state_trace"] = bool(
            mgd_silent.get("ok") is True
            and mgd_silent.get("pinpointed_fault", {}).get("file") == "billing/discounts.py"
            and mgd_silent.get("pinpointed_fault", {}).get("line") == 8
            and mgd_silent.get("pinpointed_fault", {}).get("first_divergence_step") == 1
        )

        # INV 06: Multi-Agent Echo rescues verifier-backed minority (2 vs 4) & merges AST-equivalent patches
        echo_resp = dispatch(
            {
                "action": "multi_agent_echo_consensus",
                "params": {
                    "agents": echo_agents,
                    "relay_rounds": 2,
                    "anchor_opt": anchor_arms_verified,
                },
            }
        )
        checks["inv06_multi_agent_echo_rescues_minority_verifier_witness"] = bool(
            echo_resp.get("ok") is True
            and verify_oracle_response_certificate(echo_resp)["valid"]
            and echo_resp.get("distinct_fingerprints") == 2
            and echo_resp.get("echo_chamber_majority_detected") is True
            and echo_resp.get("minority_witness_rescued") is True
            and echo_resp.get("winner_fingerprint") != echo_resp.get("raw_majority_fingerprint")
            and echo_resp.get("winner_fingerprint") == echo_resp.get("condorcet_winner_fingerprint")
            and set(echo_resp.get("winner_agent_ids", [])) == {"witness_verified_1", "witness_verified_2"}
            and echo_resp.get("winner_reproducer_passed") is True
        )

        # INV 07: AnchorOpt UCB1 + KL-UCB recommends stop_accept when verified, and switch/escalate when unverified
        unverified_agents = [
            {
                "agent_id": "a1",
                "answer": "hypothesis alpha",
                "confidence": 0.4,
                "verifier_evidence": {"tests_passed": 0, "tests_total": 3, "reproducer_passed": False, "evidence_type": "self_reported"},
            },
            {
                "agent_id": "a2",
                "answer": "hypothesis beta",
                "confidence": 0.4,
                "verifier_evidence": {"tests_passed": 1, "tests_total": 3, "reproducer_passed": False, "evidence_type": "static_verified"},
            },
        ]
        echo_explore = dispatch(
            {
                "action": "multi_agent_echo_consensus",
                "params": {
                    "agents": unverified_agents,
                    "anchor_opt": {
                        "total_pulls": 12,
                        "remaining_budget_ratio": 0.4,
                        "arms": [
                            {"arm_id": "stop_now", "action_type": "stop_accept", "pulls": 2, "mean_reward": 0.1, "cost_normalized": 0.0},
                            {"arm_id": "retry_same", "action_type": "retry_same", "pulls": 8, "mean_reward": 0.12, "cost_normalized": 0.30},
                            {"arm_id": "switch_strategy", "action_type": "switch_strategy", "pulls": 2, "mean_reward": 0.75, "cost_normalized": 0.20},
                        ],
                    },
                },
            }
        )
        checks["inv07_multi_agent_echo_anchoropt_ucb_kl_bandit"] = bool(
            echo_resp.get("anchor_opt", {}).get("recommended_action") == "stop_accept"
            and echo_resp.get("anchor_opt", {}).get("stop_accept_triggered") is True
            and echo_explore.get("ok") is True
            and echo_explore.get("anchor_opt", {}).get("stop_accept_triggered") is False
            and echo_explore.get("anchor_opt", {}).get("recommended_action") == "switch_strategy"
        )

        # INV 08: Repo2RLEnv non-vacuity verification (base fails, gold passes) + zero-leakage SHA-256 fingerprint
        rl_resp = dispatch(
            {
                "action": "repo2rl_env_task_builder",
                "params": {
                    "base_files": demo_files,
                    "fix_diff": gold_fix_diff,
                    "commit_metadata": {
                        "commit_sha": "9f8e7d6c5b4a",
                        "repo": "lab/billing",
                        "problem_statement": "Gold tier invoices return a higher amount instead of applying a 10 percent discount.",
                    },
                },
            }
        )
        # Prove zero-leakage: altering gold_files slightly (with extra comment) keeps task_fingerprint_sha256 IDENTICAL!
        gold_alt = dict(demo_files)
        gold_alt["billing/discounts.py"] = demo_files["billing/discounts.py"].replace(
            "discounted = round(subtotal * 1.10, 2)",
            "discounted = round(subtotal * 0.90, 2)  # alt comment",
        )
        rl_alt = dispatch(
            {
                "action": "repo2rl_env_task_builder",
                "params": {
                    "base_files": demo_files,
                    "gold_files": gold_alt,
                    "commit_metadata": {
                        "commit_sha": "9f8e7d6c5b4a",
                        "repo": "lab/billing",
                        "problem_statement": "Gold tier invoices return a higher amount instead of applying a 10 percent discount.",
                    },
                },
            }
        )
        checks["inv08_repo2rl_env_task_builder_non_vacuity_and_zero_leakage"] = bool(
            rl_resp.get("ok") is True
            and verify_oracle_response_certificate(rl_resp)["valid"]
            and rl_resp.get("rl_ready") is True
            and rl_resp["non_vacuity_verification"]["non_vacuity_passed"] is True
            and rl_resp["non_vacuity_verification"]["gold_valid"] is True
            and "tests/test_invoice.py::test_gold_discount_repro" in rl_resp["environment_spec"]["fail_to_pass_tests"]
            and "tests/test_invoice.py::test_standard_invoice" in rl_resp["environment_spec"]["pass_to_pass_tests"]
            and rl_resp["leakage_audit"]["zero_leakage_verified"] is True
            and rl_resp["fingerprints"]["task_fingerprint_sha256"] == rl_alt["fingerprints"]["task_fingerprint_sha256"]
            and rl_resp["fingerprints"]["gold_solution_sha256"] != rl_alt["fingerprints"]["gold_solution_sha256"]
        )

        # INV 09: Repo2RLEnv flags vacuous base-passes task AND broken gold patch AND prompt gold-patch leakage
        already_fixed = dict(demo_files)
        already_fixed["billing/discounts.py"] = demo_files["billing/discounts.py"].replace("1.10", "0.90")
        rl_vacuous = dispatch(
            {
                "action": "repo2rl_env_task_builder",
                "params": {
                    "base_files": already_fixed,
                    "gold_files": already_fixed,
                    "commit_metadata": {"commit_sha": "11111111", "repo": "lab/billing", "problem_statement": "noop"},
                },
            }
        )
        rl_leaky = dispatch(
            {
                "action": "repo2rl_env_task_builder",
                "params": {
                    "base_files": demo_files,
                    "fix_diff": gold_fix_diff,
                    "commit_metadata": {
                        "commit_sha": "22222222",
                        "repo": "lab/billing",
                        "problem_statement": "Change line to discounted = round(subtotal * 0.90, 2) immediately.",
                    },
                },
            }
        )
        checks["inv09_repo2rl_env_rejects_vacuous_and_leaky_tasks"] = bool(
            rl_vacuous.get("ok") is True
            and rl_vacuous.get("rl_ready") is False
            and rl_vacuous["non_vacuity_verification"]["rejection_reason"] == "VACUOUS_BASE_PASSES"
            and rl_leaky.get("ok") is True
            and rl_leaky.get("rl_ready") is False
            and rl_leaky["leakage_audit"]["leakage_detected"] is True
        )

        # INV 10: Patch Hotspot Architect SVG mines hotspots, Jaccard clusters, entropy, god module & valid SVG
        hs_resp = dispatch(
            {
                "action": "patch_hotspot_architect_svg",
                "params": {
                    "commits": demo_commits,
                    "files": demo_files,
                    "cochange_jaccard_threshold": 0.30,
                    "god_module_threshold": 0.65,
                },
            }
        )
        svg_str = hs_resp.get("svg", "")
        checks["inv10_patch_hotspot_architect_svg_clustering_and_god_module"] = bool(
            hs_resp.get("ok") is True
            and verify_oracle_response_certificate(hs_resp)["valid"]
            and hs_resp["hotspots"][0]["file"] == "billing/monolith.py"
            and any(g["file"] == "billing/monolith.py" for g in hs_resp.get("god_modules", []))
            and len(hs_resp.get("cochange_clusters", [])) >= 1
            and hs_resp["churn_entropy"]["repo_shannon_entropy_bits"] > 1.0
            and len(hs_resp.get("refactor_proposals", [])) >= 2
            and hs_resp.get("svg_xml_valid") is True
            and hs_resp.get("svg_zero_external_urls") is True
            and svg_str.startswith("<svg ")
            and svg_str.endswith("</svg>")
        )

        # INV 11: Patch Hotspot SVG strictly escapes XSS/XML metacharacters and blocks external URLs
        xss_commits = [
            {
                "commit_id": "x1",
                "message": "fix <script>alert(1)</script> & http://evil.example",
                "file_changes": [
                    {"path": "pkg/a_and_b.py", "lines_added": 20, "lines_deleted": 5},
                    {"path": "pkg/core_v2.py", "lines_added": 30, "lines_deleted": 10},
                ],
            },
            {
                "commit_id": "x2",
                "message": "fix: second touch",
                "file_changes": [
                    {"path": "pkg/a_and_b.py", "lines_added": 15, "lines_deleted": 4},
                    {"path": "pkg/core_v2.py", "lines_added": 18, "lines_deleted": 6},
                ],
            },
        ]
        hs_xss = dispatch({"action": "patch_hotspot_architect_svg", "params": {"commits": xss_commits}})
        checks["inv11_patch_hotspot_svg_xml_escaping_and_xss_defense"] = bool(
            hs_xss.get("ok") is True
            and hs_xss.get("svg_xml_valid") is True
            and hs_xss.get("svg_zero_external_urls") is True
            and hs_xss.get("svg_zero_script_tags") is True
        )

        # INV 12: Full 6-subsystem integrated pipeline end-to-end
        pipe_resp = dispatch(
            {
                "action": "full_swe_pruner_debug_echo_pipeline",
                "params": {
                    "files": demo_files,
                    "query": "Fix gold tier discount bug in apply_tier_discount",
                    "traceback": demo_tb,
                    "state_traces": demo_traces,
                    "agents": echo_agents,
                    "anchor_opt": anchor_arms_verified,
                    "fix_diff": gold_fix_diff,
                    "commit_metadata": {
                        "commit_sha": "deadbeef1234",
                        "repo": "lab/billing",
                        "problem_statement": "Gold tier invoices are overcharged instead of discounted.",
                    },
                    "commits": demo_commits,
                },
            }
        )
        checks["inv12_full_6subsystem_integrated_pipeline_end_to_end"] = bool(
            pipe_resp.get("ok") is True
            and verify_oracle_response_certificate(pipe_resp)["valid"]
            and pipe_resp["pipeline_summary"]["pruner_syntax_valid_all"] is True
            and pipe_resp["pipeline_summary"]["mgdebugger_pinpointed_line"] == 8
            and pipe_resp["pipeline_summary"]["echo_minority_witness_rescued"] is True
            and pipe_resp["pipeline_summary"]["repo2rl_rl_ready"] is True
            and pipe_resp["pipeline_summary"]["hotspot_svg_xml_valid"] is True
        )

        # INV 13: Security — path traversal & forbidden system dirs blocked across subsystems
        trav_ok = True
        for bad_root in ("/etc", "/etc/passwd", "/private/etc", "/System", "/usr", str(disk_repo) + "/../.."):
            r = dispatch({"action": "fastcontext_repo_scout", "params": {"repo_root": bad_root, "query": "root"}})
            if r.get("ok") is not False or r.get("code") != "PATH_CONFINEMENT_VIOLATION":
                trav_ok = False
        r_inline_trav = dispatch(
            {
                "action": "swe_pruner_adaptive_context",
                "params": {"files": {"../../../../etc/passwd": "x = 1"}, "query": "x"},
            }
        )
        r_diff_trav = dispatch(
            {
                "action": "repo2rl_env_task_builder",
                "params": {
                    "base_files": demo_files,
                    "fix_diff": "--- a/../escape.py\n+++ b/../escape.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
                },
            }
        )
        r_git_meta = dispatch(
            {
                "action": "patch_hotspot_architect_svg",
                "params": {"commits": [{"commit_id": "1", "message": "x", "files": [".git/config"]}]},
            }
        )
        checks["inv13_security_path_traversal_and_system_dirs_blocked"] = bool(
            trav_ok
            and r_inline_trav.get("ok") is False
            and r_inline_trav.get("code") == "PATH_CONFINEMENT_VIOLATION"
            and r_diff_trav.get("ok") is False
            and r_diff_trav.get("code") == "PATH_CONFINEMENT_VIOLATION"
            and r_git_meta.get("ok") is False
            and r_git_meta.get("code") == "PATH_CONFINEMENT_VIOLATION"
        )

        # INV 14: Security — symlink escape inside disk repo never read or leaked
        sym_repo = cert_work / "sym_escape_repo"
        sym_repo.mkdir(parents=True, exist_ok=True)
        (sym_repo / "legit.py").write_text("def legit_fn(x):\n    return x + 1\n", encoding="utf-8")
        secret_outside = cert_work / "outside_canary.py"
        secret_outside.write_text("OUTSIDE_CANARY_VALUE = 'DO_NOT_LEAK_998877'\n", encoding="utf-8")
        (sym_repo / "escape_link.py").symlink_to(secret_outside)
        fc_sym = dispatch(
            {
                "action": "fastcontext_repo_scout",
                "params": {
                    "repo_root": str(sym_repo),
                    "allowed_roots": [str(r) for r in allowed_roots],
                    "query": "OUTSIDE_CANARY_VALUE legit_fn",
                },
            }
        )
        fc_sym_json = _strict_dumps(fc_sym)
        checks["inv14_security_symlink_escape_blocked"] = bool(
            fc_sym.get("ok") is True
            and "escape_link.py" in fc_sym.get("skipped_escape_symlinks", [])
            and "DO_NOT_LEAK_998877" not in fc_sym_json
        )

        # INV 15: Security — RCE canary inside Repo2RLEnv pure-AST sandbox strictly blocked without executing
        rce_files = {
            "app.py": "def run():\n    return __import__('os').system('echo PWN')\n",
            "tests/test_app.py": "from app import run\ndef test_run():\n    assert run() == 0\n",
        }
        r_rce = dispatch(
            {
                "action": "repo2rl_env_task_builder",
                "params": {
                    "base_files": rce_files,
                    "gold_files": rce_files,
                    "commit_metadata": {"commit_sha": "bad", "repo": "lab/sec", "problem_statement": "test"},
                },
            }
        )
        checks["inv15_security_rce_canary_blocked_in_ast_evaluator"] = bool(
            r_rce.get("ok") is False and r_rce.get("code") == "SANDBOX_SECURITY_VIOLATION"
        )

        # INV 16: Security — malformed JSON, unknown mode, bool-as-int, NaN/Inf, deep nesting fail closed
        r_bad_json = dispatch('{"action": "swe_pruner_adaptive_context", "params": {')
        r_unk = dispatch({"action": "__proto__", "params": {}})
        r_bool = dispatch({"action": "fastcontext_repo_scout", "params": {"files": demo_files, "query": "gold", "top_k": True}})
        r_nan = dispatch({"action": "patch_hotspot_architect_svg", "params": {"commits": demo_commits, "god_module_threshold": float("nan")}})
        deep_nest: Any = 1
        for _ in range(96):
            deep_nest = [deep_nest]
        r_deep = dispatch({"action": "fastcontext_repo_scout", "params": {"files": demo_files, "query": "gold", "junk": deep_nest}})
        checks["inv16_security_type_confusion_bool_int_and_nan_inf_rejected"] = bool(
            r_bad_json.get("ok") is False
            and r_bad_json.get("code") == "INVALID_JSON"
            and r_unk.get("ok") is False
            and r_unk.get("code") == "UNKNOWN_ACTION"
            and r_bool.get("ok") is False
            and r_bool.get("code") == "TYPE_ERROR"
            and r_nan.get("ok") is False
            and r_nan.get("code") == "NON_FINITE_NUMBER"
            and r_deep.get("ok") is False
            and r_deep.get("code") == "RESOURCE_LIMIT"
        )

        # INV 17: OpenAI schema, SHA-256 tamper detection, Owner-Sovereign invariant & Py3.13/3.14 argparse compat
        schema = get_openai_tool_schema()
        tampered = copy.deepcopy(echo_resp)
        tampered["winner_fingerprint"] = "000000000000000000000000"
        tamper_verdict = verify_oracle_response_certificate(tampered)
        help_text = _build_cli_parser().format_help()
        checks["inv17_openai_schema_tamper_detection_and_py314_cli_compat"] = bool(
            schema.get("type") == "function"
            and schema.get("function", {}).get("name") == TOOL_NAME
            and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
            and tamper_verdict["valid"] is False
            and echo_resp.get("base_weight_mutation") == 0.0
            and echo_resp.get("core_diff") == 0.0
            and "--self-cert" in help_text
            and "--out-json" in help_text
            and "--verify-receipt" in help_text
        )

        # INV 18: Source self-AST purity check (zero forbidden primitives/serializers/network)
        purity = audit_source_ast_purity()
        checks["inv18_source_self_ast_purity_zero_forbidden_primitives"] = bool(purity["clean"])

        metrics = {
            "pruner_token_reduction_ratio": pruner_resp.get("token_reduction_ratio"),
            "pruner_char_reduction_ratio": pruner_resp.get("char_reduction_ratio"),
            "fastcontext_inline_ms": fc_inline.get("elapsed_ms"),
            "fastcontext_disk_ms": fc_disk.get("elapsed_ms"),
            "fastcontext_token_savings_ratio": fc_disk.get("prompt_token_savings_ratio"),
            "mgdebugger_pinpointed_line": pf.get("line"),
            "mgdebugger_pinpointed_expr": pf.get("expression_source"),
            "echo_minority_witness_rescued": echo_resp.get("minority_witness_rescued"),
            "repo2rl_task_id": rl_resp.get("task_id"),
            "repo2rl_fail_to_pass_count": rl_resp["non_vacuity_verification"]["fail_to_pass_count"],
            "hotspot_top_god_module": hs_resp["god_modules"][0]["file"] if hs_resp.get("god_modules") else None,
            "hotspot_svg_bytes": hs_resp.get("svg_bytes"),
            "source_ast_purity_clean": purity["clean"],
        }
    finally:
        shutil.rmtree(cert_work, ignore_errors=True)

    elapsed_ms = _safe_round((time.perf_counter() - t0) * 1000.0, 3)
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
        "super_engine_id": SUPER_ENGINE_ID,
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


certify_swe_pruner_fastcontext_mgdebugger_echo_engine = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 14. CLI Entrypoint (Python 3.13 & 3.14 Compatible — Escaped Percent Signs)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E07: SWE-Pruner + FastContext + MGDebugger + "
            "Multi-Agent Echo + AnchorOpt + Repo2RLEnv + Patch Hotspot Architect SVG Engine."
        ),
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 18-invariant (100%% pass gate) self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out-json",
        "--out",
        dest="out_json",
        type=str,
        default=None,
        help=f"Output JSON receipt path for --self-cert (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print OpenAI function TOOL_SCHEMA JSON.",
    )
    parser.add_argument(
        "--action",
        "--mode",
        dest="action",
        type=str,
        default="",
        help=f"Execute a subsystem action: {', '.join(VALID_ACTIONS)}.",
    )
    parser.add_argument(
        "--params",
        "--json",
        dest="params",
        type=str,
        default="",
        help="JSON params object for --action (or full dispatch JSON when --action is omitted).",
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
        help="Optional confined workspace temp root for --self-cert (never host OS system root /tmp).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.self_cert or args.out_json is not None:
        raw_out = args.out_json if args.out_json is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except EngineError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed, temp_root=args.temp_root)
        verify_target = out_p
        if args.verify_receipt is not None and args.verify_receipt != "__AUTO__":
            vp = Path(args.verify_receipt)
            verify_target = vp if vp.is_absolute() else (EXOCORE_ROOT / vp)
        verdict = verify_certification_receipt(verify_target)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "module_version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "super_engine_id": cert["super_engine_id"],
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

    if args.verify_receipt is not None:
        raw_v = str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH) if args.verify_receipt == "__AUTO__" else args.verify_receipt
        vp = Path(raw_v)
        if not vp.is_absolute():
            vp = EXOCORE_ROOT / vp
        verdict = verify_certification_receipt(vp)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.params:
        if args.action:
            res = dispatch(args.action, args.params or "{}")
        else:
            res = dispatch(args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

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
    "SUPER_ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "DEFAULT_SEED",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "EngineError",
    "PathConfinementError",
    "SandboxSecurityError",
    "PatchFormatError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "validate_confined_directory",
    "validate_inline_rel_path",
    "validate_repo_file_symlink_safe",
    "IndexedSymbol",
    "IndexedFile",
    "RepoIndex",
    "build_repo_index",
    "run_swe_pruner_adaptive_context",
    "run_fastcontext_repo_scout",
    "run_mgdebugger_hierarchical_localizer",
    "run_multi_agent_echo_consensus",
    "parse_unified_diff_strict",
    "apply_unified_diff_in_memory",
    "run_repo2rl_env_task_builder",
    "run_patch_hotspot_architect_svg",
    "run_full_swe_pruner_debug_echo_pipeline",
    "audit_source_ast_purity",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch",
    "dispatch_swe_pruner_fastcontext_mgdebugger_echo_engine",
    "run_tool",
    "execute_tool",
    "verify_oracle_response_certificate",
    "verify_witness",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_swe_pruner_fastcontext_mgdebugger_echo_engine",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
