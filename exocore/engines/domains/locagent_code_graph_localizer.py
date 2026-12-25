#!/usr/bin/env python3
"""Tool #38: ACL 2025 LocAgent + Agentless Staged Bug-Localization Graph Oracle.

Pure-Python-stdlib Directed Heterogeneous Codebase Knowledge Graph and 3-Stage
Hierarchical Bug-Localization Engine for the ExoCore Deterministic Verification Suite,
uniting two foundational research architectures:

1. **LocAgent** (ACL 2025, arXiv:2503.09089 — *Graph-Guided LLM Agents for Code
   Localization*):
   - Pure-stdlib ``ast`` parser indexing Python repositories into a directed
     heterogeneous code graph with typed nodes (``FILE``, ``CLASS``,
     ``FUNCTION``, ``METHOD``) and typed directed edges (``CONTAINS``,
     ``IMPORTS``, ``INHERITS``, ``CALLS``, ``TESTS``), recording exact
     ``file_path``, ``start_line``, ``end_line``, ``signature``, ``docstring``,
     and ``token_estimate`` for every entity.
   - Identifier-aware Okapi BM25 lexical search (CamelCase / snake_case / path
     splitting) seeded onto matching code entities, combined with multi-hop
     typed BFS traversal (``traverse_neighborhood``) and deterministic power-
     iteration Personalized PageRank (``rank_bug_suspects_ppr``) with causal
     trace-flow propagation across ``CALLS`` / ``IMPORTS`` / ``INHERITS`` /
     ``TESTS`` edges.

2. **Agentless** (arXiv:2407.01489 — *Demystifying LLM-based Software
   Engineering Agents*):
   - Deterministic 3-Stage Hierarchical Localization Funnel
     (``localize_bug_funnel``):
       * Stage 1: Rank suspect repository files.
       * Stage 2: Narrow to top suspect classes, functions, and methods using
         parsed traceback frames, exception/error clues, BM25 semantics, and
         multi-hop heterogeneous graph neighbors.
       * Stage 3: Extract minimal exact line-numbered AST code slices within a
         strict token budget, reporting exact ``token_reduction_pct`` vs dumping
         the raw repository so fast JIT routers (Inkling-2-Mini /
         Nemotron-Cascade-3) hand ONLY verified top-k AST slices to
         ExoCore-Local-LLM.

3. **Security & Adversarial Fail-Closed Guarantees**:
   - Strict path-traversal & symlink-escape guard (``_validate_repo_root`` and
     ``_resolve_within_root``) blocking ``..`` traversal segments, ``/etc``,
     ``/proc``, ``/var``, ``/sys``, ``/dev``, ``/root``, ``/boot``, null bytes,
     and symlinks escaping the repository root.
   - Hard caps on file count, file size, AST node count, traversal depth
     (``max_hops``), string lengths, and nesting depth.
   - Strictly fail-closed OpenAI tool dispatchers
     (``tool_locagent_code_graph_localizer`` & ``run_locagent_localizer``)
     guaranteeing zero unhandled exceptions and strict finite JSON
     (``json.dumps(res, allow_nan=False)``) on all outputs.
   - Pure Python standard library ONLY: zero third-party dependencies, zero
     ``eval``/``exec``/``compile``/``__import__``, zero ``subprocess`` or
     ``shell=True``, zero network/SSH access.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import tempfile
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Constants & Hard Resource Caps
# ---------------------------------------------------------------------------
TOOL_NUMBER = 38
TOOL_NAME = "locagent_code_graph_localizer"
SCHEMA_VERSION = "exocore.locagent_code_graph_localizer.v1"

PAPER_REFERENCES: tuple[str, ...] = (
    "arXiv:2503.09089 (LocAgent: Graph-Guided LLM Agents for Code Localization, ACL 2025)",
    "arXiv:2407.01489 (Agentless: Demystifying LLM-based Software Engineering Agents)",
)

NODE_FILE = "FILE"
NODE_CLASS = "CLASS"
NODE_FUNCTION = "FUNCTION"
NODE_METHOD = "METHOD"
VALID_NODE_TYPES: frozenset[str] = frozenset(
    {NODE_FILE, NODE_CLASS, NODE_FUNCTION, NODE_METHOD}
)

EDGE_CONTAINS = "CONTAINS"
EDGE_IMPORTS = "IMPORTS"
EDGE_INHERITS = "INHERITS"
EDGE_CALLS = "CALLS"
EDGE_TESTS = "TESTS"
VALID_EDGE_TYPES: frozenset[str] = frozenset(
    {EDGE_CONTAINS, EDGE_IMPORTS, EDGE_INHERITS, EDGE_CALLS, EDGE_TESTS}
)

VALID_MODES: tuple[str, ...] = (
    "build_graph",
    "search_entity",
    "traverse_graph",
    "localize_bug",
    "impact_radius",
)
VALID_DIRECTIONS: frozenset[str] = frozenset({"outgoing", "incoming", "both"})

# Bounded resource caps (fail-closed adversarial safety)
DEFAULT_MAX_FILES = 2000
HARD_MAX_FILES = 5000
DEFAULT_MAX_FILE_BYTES = 512_000
HARD_MAX_FILE_BYTES = 2_000_000
DEFAULT_MAX_TOTAL_BYTES = 50_000_000
MAX_AST_NODES_PER_FILE = 50_000

DEFAULT_MAX_HOPS = 2
HARD_MAX_HOPS = 6
DEFAULT_TOP_K = 10
HARD_MAX_TOP_K = 100
DEFAULT_TOP_FILES = 5
HARD_MAX_TOP_FILES = 50
DEFAULT_TOP_ENTITIES = 5
HARD_MAX_TOP_ENTITIES = 50
DEFAULT_MAX_NODES_OUTPUT = 200
HARD_MAX_NODES_OUTPUT = 2000
DEFAULT_MAX_EDGES_OUTPUT = 1000
HARD_MAX_EDGES_OUTPUT = 5000
DEFAULT_MAX_SLICE_TOKENS = 2500
HARD_MAX_SLICE_TOKENS = 32_000
DEFAULT_CONTEXT_LINES = 2
HARD_MAX_CONTEXT_LINES = 25

MAX_PATH_CHARS = 4096
MAX_QUERY_CHARS = 8192
MAX_TRACEBACK_CHARS = 32_768
MAX_DOCSTRING_CHARS = 500
MAX_SIGNATURE_CHARS = 300
MAX_PARAMS_NESTING_DEPTH = 16
MAX_PARAMS_ITEMS = 2000

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    ".eggs",
    ".idea",
    ".vscode",
    "site-packages",
})

# Sensitive OS directories strictly blocked by `_validate_repo_root`
FORBIDDEN_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/var",
    "/private/var",
    "/sbin",
    "/usr/sbin",
)

# Generic builtin/container method names excluded from fuzzy fallback method matching
_GENERIC_METHOD_NAMES: frozenset[str] = frozenset({
    "__init__",
    "__repr__",
    "__str__",
    "__len__",
    "__iter__",
    "__next__",
    "__enter__",
    "__exit__",
    "__eq__",
    "__hash__",
    "get",
    "set",
    "put",
    "pop",
    "add",
    "remove",
    "clear",
    "copy",
    "update",
    "items",
    "keys",
    "values",
    "append",
    "extend",
    "insert",
    "sort",
    "reverse",
    "strip",
    "lstrip",
    "rstrip",
    "split",
    "rsplit",
    "join",
    "replace",
    "format",
    "lower",
    "upper",
    "startswith",
    "endswith",
    "read",
    "write",
    "close",
    "flush",
    "seek",
    "encode",
    "decode",
    "count",
    "index",
    "find",
})

_STOP_WORDS: frozenset[str] = frozenset({
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "by",
    "can",
    "class",
    "cls",
    "def",
    "do",
    "does",
    "elif",
    "else",
    "error",
    "except",
    "exception",
    "false",
    "finally",
    "for",
    "from",
    "has",
    "have",
    "if",
    "import",
    "in",
    "into",
    "is",
    "it",
    "its",
    "lambda",
    "none",
    "not",
    "of",
    "on",
    "or",
    "pass",
    "py",
    "raise",
    "return",
    "self",
    "should",
    "that",
    "the",
    "their",
    "then",
    "this",
    "to",
    "true",
    "try",
    "was",
    "were",
    "when",
    "where",
    "which",
    "while",
    "with",
    "yield",
})

_TRACEBACK_FILE_RE = re.compile(
    r'File\s+"([^"\n]+)",\s+line\s+(\d+)(?:,\s+in\s+([A-Za-z0-9_<>.]+))?'
)
_PYTEST_FRAME_RE = re.compile(
    r"(?:^|\s)([A-Za-z0-9_./\\-]+\.py):(\d+):(?:\s+in\s+([A-Za-z0-9_<>.]+))?"
)
_EXCEPTION_LINE_RE = re.compile(
    r"^\s*([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt|Exit))(?::\s*(.*))?$"
)
_INLINE_EXCEPTION_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception))\b(?::\s*([^\n.;]+))?"
)
_CAMEL_BOUNDARY_1 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9_]+")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,80}")


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
LOCAGENT_LOCALIZER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "ACL 2025 LocAgent + Agentless Pure-Stdlib Directed Heterogeneous Codebase "
            "Knowledge Graph & Staged Bug-Localization Oracle (Tool #38). "
            "Indexes Python repositories via AST into typed nodes (FILE, CLASS, FUNCTION, "
            "METHOD) and typed directed edges (CONTAINS, IMPORTS, INHERITS, CALLS, TESTS), "
            "then localizes multi-hop bugs via BM25 + Personalized PageRank (PPR) + k-hop "
            "traversal and extracts minimal line-numbered AST code slices (cutting token "
            "cost ~85% vs dumping raw repositories). "
            "Modes: "
            "`build_graph` (build heterogeneous AST knowledge graph with security/size caps), "
            "`search_entity` (identifier-aware BM25 lexical search over files/classes/functions/methods), "
            "`traverse_graph` (bounded k-hop typed BFS over CONTAINS/IMPORTS/INHERITS/CALLS/TESTS), "
            "`localize_bug` (Agentless 3-stage hierarchical funnel: suspect files -> suspect "
            "entities via PPR + traceback + BM25 -> minimal line-numbered AST slices + token_reduction_pct), "
            "`impact_radius` (exact reverse-dependency blast radius & covering tests up to max_hops)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(VALID_MODES),
                    "description": "Operation mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific parameters.",
                    "properties": {
                        "repo_root": {
                            "type": "string",
                            "description": "Path to the target Python repository root (path traversal and system directories blocked).",
                        },
                        "exclude_dirs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Additional directory names to skip during indexing.",
                        },
                        "max_files": {
                            "type": "integer",
                            "description": "Maximum number of Python files to index (1..5000).",
                        },
                        "max_file_bytes": {
                            "type": "integer",
                            "description": "Maximum size per file in bytes (1024..2000000).",
                        },
                        "include_edges": {
                            "type": "boolean",
                            "description": "(build_graph) Include serialized edge list in response (default true).",
                        },
                        "max_nodes": {
                            "type": "integer",
                            "description": "(build_graph, traverse_graph) Cap on returned node entries (1..2000).",
                        },
                        "max_edges": {
                            "type": "integer",
                            "description": "(build_graph) Cap on returned edge entries (1..5000).",
                        },
                        "fail_on_symlink_escape": {
                            "type": "boolean",
                            "description": "(build_graph) Raise path_traversal_blocked if any escaping symlink exists inside repo_root.",
                        },
                        "query": {
                            "type": "string",
                            "description": "(search_entity) Lexical/identifier search query.",
                        },
                        "node_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["FILE", "CLASS", "FUNCTION", "METHOD"],
                            },
                            "description": "Optional node-type filter.",
                        },
                        "edge_types": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": ["CONTAINS", "IMPORTS", "INHERITS", "CALLS", "TESTS"],
                            },
                            "description": "(traverse_graph) Optional edge-type filter.",
                        },
                        "file_filter": {
                            "type": "string",
                            "description": "(search_entity) Relative file path or substring filter inside repo_root.",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "(search_entity) Number of top matches to return (1..100).",
                        },
                        "include_snippets": {
                            "type": "boolean",
                            "description": "(search_entity) Include line-numbered AST code slices for top matches.",
                        },
                        "seed_nodes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(traverse_graph) Starting node IDs, symbol names, qualnames, or relative file paths.",
                        },
                        "max_hops": {
                            "type": "integer",
                            "description": "(traverse_graph, impact_radius) Maximum traversal hops (0..6).",
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["outgoing", "incoming", "both"],
                            "description": "(traverse_graph) Edge traversal direction (default 'both').",
                        },
                        "bug_description": {
                            "type": "string",
                            "description": "(localize_bug) Natural-language bug report, symptom description, or failing behavior.",
                        },
                        "traceback_text": {
                            "type": "string",
                            "description": "(localize_bug) Optional Python traceback or pytest failure output.",
                        },
                        "seed_entities": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(localize_bug) Optional explicit suspect entity IDs or names.",
                        },
                        "focus_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(localize_bug) Optional relative file paths inside repo_root to prioritize.",
                        },
                        "top_files": {
                            "type": "integer",
                            "description": "(localize_bug) Stage-1 suspect file count (1..50, default 5).",
                        },
                        "top_entities": {
                            "type": "integer",
                            "description": "(localize_bug) Stage-2/3 suspect entity count (1..50, default 5).",
                        },
                        "context_lines": {
                            "type": "integer",
                            "description": "(localize_bug) Extra surrounding context lines per AST slice (0..25, default 2).",
                        },
                        "max_slice_tokens": {
                            "type": "integer",
                            "description": "(localize_bug) Strict token budget for Stage-3 AST slices (64..32000, default 2500).",
                        },
                        "exclude_tests": {
                            "type": "boolean",
                            "description": "(localize_bug) Exclude test files/functions from suspect rankings while keeping TESTS edges active (default true).",
                        },
                        "damping": {
                            "type": "number",
                            "description": "(localize_bug) Personalized PageRank damping factor in (0.05, 0.99) (default 0.85).",
                        },
                        "target_entities": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(impact_radius) Target entity IDs, symbol names, or relative file paths to compute reverse blast radius for.",
                        },
                        "target_file": {
                            "type": "string",
                            "description": "(impact_radius) Optional single relative file path target inside repo_root.",
                        },
                        "include_tests": {
                            "type": "boolean",
                            "description": "(impact_radius) Include affected tests via TESTS/CALLS/IMPORTS edges (default true).",
                        },
                    },
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Security, Path Sandboxing & Strict Input Validation
# ---------------------------------------------------------------------------
class PathSandboxError(ValueError):
    """Raised when a path violates repository root or system-directory sandboxing."""


def _allowed_macos_user_temp_prefixes() -> tuple[str, ...]:
    """Return strict per-user macOS temp prefixes under /var/folders or /private/var/folders."""
    prefixes: list[str] = []
    try:
        raw_tmp = tempfile.gettempdir().replace("\\", "/").rstrip("/")
        res_tmp = Path(raw_tmp).resolve(strict=False).as_posix().rstrip("/")
        for cand in (raw_tmp, res_tmp):
            if cand.startswith(("/var/folders/", "/private/var/folders/")) and cand not in prefixes:
                prefixes.append(cand)
    except Exception:
        pass
    return tuple(prefixes)


def _is_forbidden_system_path(posix_path: str) -> bool:
    """Return True if *posix_path* points to `/` or a forbidden OS system directory."""
    norm = posix_path.rstrip("/") or "/"
    if norm == "/":
        return True
    for allowed_tmp in _allowed_macos_user_temp_prefixes():
        if norm.startswith(allowed_tmp + "/"):
            return False
    for prefix in FORBIDDEN_SYSTEM_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "/"):
            return True
    return False


def _has_traversal_segments(raw_str: str) -> bool:
    """Detect explicit `..` path traversal segments across POSIX/Windows separators."""
    parts = re.split(r"[\\/]+", raw_str)
    return ".." in parts


def _validate_repo_root(
    raw_root: Any,
    *,
    allowed_base: str | Path | None = None,
) -> Path:
    """Strictly validate *raw_root* against path traversal, system directories, and symlink escapes.

    Blocks:
      - Non-string / empty / oversized (>4096 chars) / NUL-byte / control-char paths.
      - Any lexical ``..`` traversal component (e.g., ``../``, ``../../../../etc/passwd``).
      - Filesystem root ``/`` and sensitive OS prefixes (``/etc``, ``/private/etc``,
        ``/proc``, ``/var``, ``/private/var``, ``/sys``, ``/dev``, ``/boot``,
        ``/root``, ``/sbin``, ``/usr/sbin``) on BOTH raw and symlink-resolved paths.
      - Direct symlink ``repo_root`` escaping its parent directory or ``allowed_base``.
      - Non-existent paths or non-directory targets.
    """
    if not isinstance(raw_root, (str, Path)):
        raise PathSandboxError("Parameter 'repo_root' must be a non-empty string or Path")
    raw_str = str(raw_root).strip()
    if not raw_str:
        raise PathSandboxError("Parameter 'repo_root' must be non-empty")
    if len(raw_str) > MAX_PATH_CHARS:
        raise PathSandboxError(
            f"Parameter 'repo_root' exceeds max length ({MAX_PATH_CHARS} chars)"
        )
    if "\x00" in raw_str or any(ord(ch) < 32 for ch in raw_str):
        raise PathSandboxError("Control characters or NUL bytes are not allowed in 'repo_root'")
    if _has_traversal_segments(raw_str):
        raise PathSandboxError(
            f"Path traversal ('..') blocked in repo_root: {raw_str!r}"
        )

    raw_posix = raw_str.replace("\\", "/")
    if _is_forbidden_system_path(raw_posix):
        raise PathSandboxError(
            f"Access to restricted system path is blocked: {raw_str!r}"
        )

    candidate = Path(raw_str)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise PathSandboxError(f"Cannot resolve repo_root {raw_str!r}: {exc}") from exc

    resolved_posix = resolved.as_posix()
    if _is_forbidden_system_path(resolved_posix):
        raise PathSandboxError(
            f"Resolved repo_root points into restricted system directory: {resolved_posix!r}"
        )

    # Block symlinked repo_root escaping its parent directory
    if candidate.is_symlink():
        try:
            parent_real = candidate.parent.resolve(strict=True)
        except OSError as exc:
            raise PathSandboxError(f"Cannot resolve symlink parent for {raw_str!r}: {exc}") from exc
        if not resolved.is_relative_to(parent_real):
            raise PathSandboxError(
                f"Symlink escape blocked: repo_root {raw_str!r} points outside parent directory"
            )

    if allowed_base is not None:
        base_real = Path(allowed_base).resolve(strict=True)
        if not resolved.is_relative_to(base_real):
            raise PathSandboxError(
                f"Path escape blocked: repo_root {resolved_posix!r} is outside allowed base"
            )

    if not candidate.exists():
        raise ValueError(f"Repository root does not exist: {raw_str}")
    if not candidate.is_dir():
        raise ValueError(f"Repository root is not a directory: {raw_str}")

    return resolved


def _resolve_within_root(
    root_real: Path,
    raw_path: Any,
    *,
    allow_root_itself: bool = False,
) -> tuple[Path, str]:
    """Resolve *raw_path* and strictly enforce containment inside *root_real*.

    Blocks lexical ``..`` traversal, NUL bytes, restricted system paths, absolute
    paths outside ``root_real``, and any symlink component escaping ``root_real``.
    """
    if not isinstance(raw_path, (str, Path)):
        raise PathSandboxError("File path must be a string")
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise PathSandboxError("File path must be non-empty")
    if len(raw_str) > MAX_PATH_CHARS:
        raise PathSandboxError(f"File path exceeds max length ({MAX_PATH_CHARS} chars)")
    if "\x00" in raw_str or any(ord(ch) < 32 for ch in raw_str):
        raise PathSandboxError("Control characters or NUL bytes are not allowed in file path")
    if _has_traversal_segments(raw_str):
        raise PathSandboxError(f"Path traversal ('..') blocked: {raw_str!r}")
    if _is_forbidden_system_path(raw_str.replace("\\", "/")):
        raise PathSandboxError(f"Restricted system path blocked: {raw_str!r}")

    candidate_input = Path(raw_str)
    candidate = candidate_input if candidate_input.is_absolute() else (root_real / candidate_input)

    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise PathSandboxError(f"Cannot resolve path {raw_str!r}: {exc}") from exc

    if _is_forbidden_system_path(resolved.as_posix()):
        raise PathSandboxError(f"Resolved path enters restricted system directory: {raw_str!r}")
    if not resolved.is_relative_to(root_real):
        raise PathSandboxError(
            f"Path traversal blocked: {raw_str!r} resolves outside repo_root"
        )

    rel = resolved.relative_to(root_real)

    # Walk each component to block intermediate or leaf symlink escapes
    parts_to_walk = candidate_input.parts if not candidate_input.is_absolute() else rel.parts
    check_path = root_real
    for part in parts_to_walk:
        if part in ("", "."):
            continue
        check_path = check_path / part
        if check_path.is_symlink():
            link_target = check_path.resolve(strict=False)
            if _is_forbidden_system_path(link_target.as_posix()) or not link_target.is_relative_to(root_real):
                raise PathSandboxError(
                    f"Symlink escape blocked: {raw_str!r} traverses symlink outside repo_root"
                )

    if not allow_root_itself and resolved == root_real:
        raise PathSandboxError(f"Path {raw_str!r} resolves to repo_root directory itself, not a file")

    return resolved, rel.as_posix()


def _as_strict_int(
    val: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Strictly parse an integer parameter, rejecting bool, None, NaN, Inf, and out-of-range values."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        out = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Parameter '{name}' must be a finite integer, got {val!r}")
        if abs(val) > 1e15:
            raise ValueError(f"Parameter '{name}' magnitude exceeds safe integer range")
        out = int(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 32 or not re.fullmatch(r"[+-]?\d+", s):
            raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
        out = int(s, 10)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if minimum is not None and out < minimum:
        raise ValueError(f"Parameter '{name}' must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"Parameter '{name}' must be <= {maximum}, got {out}")
    return out


def _as_finite_float(
    val: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Strictly parse a finite float parameter, rejecting bool, None, NaN, Inf."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    if isinstance(val, (int, float)):
        out = float(val)
    elif isinstance(val, str) and val.strip() and len(val.strip()) <= 64:
        try:
            out = float(val.strip())
        except ValueError as exc:
            raise ValueError(f"Parameter '{name}' must be a finite number, got {val!r}") from exc
    else:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    if not math.isfinite(out):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"Parameter '{name}' must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"Parameter '{name}' must be <= {maximum}, got {out}")
    return out


def _as_strict_bool(val: Any, name: str) -> bool:
    """Strictly validate a boolean parameter."""
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _as_bounded_str(
    val: Any,
    name: str,
    *,
    max_chars: int = MAX_QUERY_CHARS,
    allow_empty: bool = False,
) -> str:
    """Validate a string parameter with strict length and NUL-byte limits."""
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if "\x00" in val:
        raise ValueError(f"Parameter '{name}' must not contain NUL bytes")
    if len(val) > max_chars:
        raise ValueError(f"Parameter '{name}' exceeds max length ({max_chars} chars)")
    if not allow_empty and not val.strip():
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    return val


def _as_str_list(
    val: Any,
    name: str,
    *,
    max_items: int = 200,
    max_item_chars: int = MAX_PATH_CHARS,
) -> list[str]:
    """Validate a list of non-empty bounded strings."""
    if val is None:
        return []
    if not isinstance(val, list):
        raise ValueError(f"Parameter '{name}' must be a list of strings, got {type(val).__name__}")
    if len(val) > max_items:
        raise ValueError(f"Parameter '{name}' exceeds max items ({max_items})")
    out: list[str] = []
    for idx, item in enumerate(val):
        if not isinstance(item, str):
            raise ValueError(f"Parameter '{name}[{idx}]' must be a string, got {type(item).__name__}")
        if "\x00" in item:
            raise ValueError(f"Parameter '{name}[{idx}]' must not contain NUL bytes")
        if len(item) > max_item_chars:
            raise ValueError(f"Parameter '{name}[{idx}]' exceeds max length ({max_item_chars} chars)")
        stripped = item.strip()
        if stripped:
            out.append(stripped)
    return out


def _validate_params_envelope(params: Any) -> None:
    """Iteratively check params for excessive nesting depth, NaN/Inf, or oversized containers."""
    if not isinstance(params, dict):
        raise ValueError("Parameter 'params' must be a JSON object (dict)")
    stack: list[tuple[Any, int]] = [(params, 0)]
    seen_items = 0
    while stack:
        cur, depth = stack.pop()
        seen_items += 1
        if seen_items > MAX_PARAMS_ITEMS:
            raise ValueError(f"Parameter payload exceeds max element budget ({MAX_PARAMS_ITEMS})")
        if depth > MAX_PARAMS_NESTING_DEPTH:
            raise ValueError(
                f"Parameter payload exceeds maximum nesting depth ({MAX_PARAMS_NESTING_DEPTH})"
            )
        if isinstance(cur, float) and not math.isfinite(cur):
            raise ValueError(f"Non-finite float value ({cur!r}) is not allowed in params")
        if isinstance(cur, dict):
            if len(cur) > 512:
                raise ValueError("Parameter dictionary exceeds maximum key count (512)")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Parameter dict keys must be strings, got {type(k).__name__}")
                if isinstance(v, str) and len(v) > MAX_TRACEBACK_CHARS:
                    raise ValueError(
                        f"Parameter '{k}' exceeds hard string cap ({MAX_TRACEBACK_CHARS} chars)"
                    )
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > 512:
                raise ValueError("Parameter list exceeds maximum length (512)")
            for item in cur:
                if isinstance(item, str) and len(item) > MAX_TRACEBACK_CHARS:
                    raise ValueError(
                        f"List element exceeds hard string cap ({MAX_TRACEBACK_CHARS} chars)"
                    )
                stack.append((item, depth + 1))


def _ensure_finite_json(obj: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON serializability (`allow_nan=False`) before returning."""
    try:
        json.dumps(obj, allow_nan=False)
        return obj
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "schema_version": SCHEMA_VERSION,
            "error_type": "serialization_guard",
            "error": f"Blocked non-finite or non-JSON response: {exc}",
        }


# ---------------------------------------------------------------------------
# Tokenization & Token Estimation Utilities
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Deterministic ~4-char/token estimator matching modern BPE tokenizers."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def tokenize_code_identifier(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Identifier-aware tokenizer splitting CamelCase, snake_case, and dotted/slash paths.

    Preserves both the full lowercased identifier (for exact symbol boosts) and
    its constituent subtokens so ``computeProgressiveTax`` matches ``progressive``
    and ``tax`` as well as ``compute_progressive_tax``.
    """
    if not text:
        return []
    tokens: list[str] = []
    for raw_chunk in _TOKEN_SPLIT_RE.split(text):
        if not raw_chunk:
            continue
        low_full = raw_chunk.lower()
        # Split CamelCase first, then underscores
        expanded = _CAMEL_BOUNDARY_1.sub(r"\1_\2", raw_chunk)
        expanded = _CAMEL_BOUNDARY_2.sub(r"\1_\2", expanded)
        sub_parts = [p.lower() for p in expanded.split("_") if p]

        if len(low_full) >= 2 and (not drop_stopwords or low_full not in _STOP_WORDS):
            tokens.append(low_full)
        if len(sub_parts) > 1:
            for part in sub_parts:
                if len(part) >= 2 and (not drop_stopwords or part not in _STOP_WORDS):
                    tokens.append(part)
    return tokens


def _is_test_file(rel_posix: str) -> bool:
    """Return True if *rel_posix* is a Python test module."""
    parts = Path(rel_posix).parts
    fname = parts[-1] if parts else rel_posix
    if fname == "conftest.py":
        return True
    if fname.startswith("test_") or fname.endswith("_test.py"):
        return True
    if any(p in ("tests", "test") for p in parts[:-1]):
        return True
    return False


def _safe_unparse(node: ast.AST, max_chars: int = MAX_SIGNATURE_CHARS) -> str:
    """Safely unparse an AST expression with strict length cap."""
    try:
        rendered = ast.unparse(node)
    except Exception:
        return "..."
    if len(rendered) > max_chars:
        return rendered[: max_chars - 3] + "..."
    return rendered


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Render a compact, readable Python signature for a function or method."""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = node.args
    parts: list[str] = []

    def _fmt_arg(a: ast.arg, default: ast.AST | None = None) -> str:
        txt = a.arg
        if a.annotation is not None:
            txt += f": {_safe_unparse(a.annotation, 64)}"
        if default is not None:
            txt += f" = {_safe_unparse(default, 48)}"
        return txt

    pos_all = list(args.posonlyargs) + list(args.args)
    n_defaults = len(args.defaults)
    default_offset = len(pos_all) - n_defaults

    for idx, a in enumerate(args.posonlyargs):
        d = args.defaults[idx - default_offset] if idx >= default_offset else None
        parts.append(_fmt_arg(a, d))
    if args.posonlyargs:
        parts.append("/")

    for idx, a in enumerate(args.args, start=len(args.posonlyargs)):
        d = args.defaults[idx - default_offset] if idx >= default_offset else None
        parts.append(_fmt_arg(a, d))

    if args.vararg is not None:
        parts.append("*" + _fmt_arg(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")

    for kw, kd in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_fmt_arg(kw, kd))

    if args.kwarg is not None:
        parts.append("**" + _fmt_arg(args.kwarg))

    ret = f" -> {_safe_unparse(node.returns, 64)}" if node.returns is not None else ""
    sig = f"{prefix} {node.name}({', '.join(parts)}){ret}"
    if len(sig) > MAX_SIGNATURE_CHARS:
        sig = sig[: MAX_SIGNATURE_CHARS - 3] + "..."
    return sig


def _format_class_signature(node: ast.ClassDef) -> tuple[str, tuple[str, ...]]:
    """Render a class signature and extract base class expressions."""
    bases = tuple(_safe_unparse(b, 80) for b in node.bases)
    if bases:
        sig = f"class {node.name}({', '.join(bases)})"
    else:
        sig = f"class {node.name}"
    if len(sig) > MAX_SIGNATURE_CHARS:
        sig = sig[: MAX_SIGNATURE_CHARS - 3] + "..."
    return sig, bases


def _attr_chain(expr: ast.AST) -> tuple[str, ...] | None:
    """Extract dotted attribute chain from an AST Name/Attribute/super() call."""
    parts: list[str] = []
    cur: ast.AST = expr
    depth = 0
    while depth < 16:
        depth += 1
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts.reverse()
            return tuple(parts)
        if isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
            continue
        if isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Name) and cur.func.id == "super":
                parts.append("super()")
                parts.reverse()
                return tuple(parts)
            # Chained instantiation: `Engine().compute()` -> ("Engine", "compute")
            inner = _attr_chain(cur.func)
            if inner:
                parts.reverse()
                return inner + tuple(parts)
            return None
        return None
    return None


def _type_name_from_annotation(ann: ast.AST | None) -> str | None:
    """Extract a primary class/type name from a Python type annotation AST node."""
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        ch = _attr_chain(ann)
        return ".".join(ch) if ch else None
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        cleaned = ann.value.strip().split("[", 1)[0].strip()
        return cleaned if cleaned else None
    if isinstance(ann, ast.Subscript):
        # Optional[Foo] or Annotated[Foo, ...] -> unwrap Foo
        base_ch = _attr_chain(ann.value)
        if base_ch and base_ch[-1] in ("Optional", "Annotated", "ClassVar", "Final"):
            sl = ann.slice
            if isinstance(sl, ast.Tuple) and sl.elts:
                return _type_name_from_annotation(sl.elts[0])
            return _type_name_from_annotation(sl)
        return _type_name_from_annotation(ann.value)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        # Foo | None
        left = _type_name_from_annotation(ann.left)
        if left and left != "None":
            return left
        return _type_name_from_annotation(ann.right)
    return None


# ---------------------------------------------------------------------------
# Core Graph Data Structures (`GraphNode`, `GraphEdge`, `CodebaseKnowledgeGraph`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GraphNode:
    """Typed node in the heterogeneous codebase knowledge graph."""

    node_id: str
    kind: str  # FILE | CLASS | FUNCTION | METHOD
    name: str
    qualname: str
    file_path: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    token_estimate: int
    is_test: bool = False
    parent_id: str | None = None
    bases: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    line_count: int = 0
    raised_exceptions: tuple[str, ...] = ()
    has_division: bool = False
    has_subscript: bool = False
    body_terms: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "name": self.name,
            "qualname": self.qualname,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "line_count": self.line_count,
            "signature": self.signature,
            "docstring": self.docstring,
            "token_estimate": self.token_estimate,
            "is_test": self.is_test,
            "parent_id": self.parent_id,
            "bases": list(self.bases),
            "decorators": list(self.decorators),
        }


@dataclass(frozen=True)
class GraphEdge:
    """Typed directed edge in the heterogeneous codebase knowledge graph."""

    source_id: str
    target_id: str
    edge_type: str  # CONTAINS | IMPORTS | INHERITS | CALLS | TESTS
    weight: float = 1.0
    lineno: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type,
            "weight": round(float(self.weight), 4),
            "lineno": self.lineno,
        }


@dataclass
class _BM25Index:
    """Lightweight in-memory Okapi BM25 index over graph nodes."""

    doc_tokens: dict[str, Counter[str]]
    doc_lengths: dict[str, float]
    avg_doc_len: float
    doc_freq: Counter[str]
    num_docs: int


@dataclass
class CodebaseKnowledgeGraph:
    """Directed Heterogeneous Codebase Knowledge Graph (`LocAgent` representation)."""

    repo_root: str
    nodes: dict[str, GraphNode]
    edges: list[GraphEdge]
    out_edges: dict[str, list[GraphEdge]]
    in_edges: dict[str, list[GraphEdge]]
    nodes_by_kind: dict[str, list[str]]
    nodes_by_name: dict[str, list[str]]
    nodes_by_qualname: dict[str, list[str]]
    nodes_by_file: dict[str, list[str]]
    file_sources: dict[str, list[str]]
    file_token_estimates: dict[str, int]
    total_repo_tokens: int
    parse_errors: list[dict[str, Any]] = field(default_factory=list)
    blocked_symlinks: list[dict[str, Any]] = field(default_factory=list)
    skipped_files: list[dict[str, Any]] = field(default_factory=list)
    build_time_ms: float = 0.0
    _bm25_cache: _BM25Index | None = field(default=None, repr=False, compare=False)

    def get_node(self, node_id: str) -> GraphNode | None:
        return self.nodes.get(node_id)

    def resolve_entity_ids(self, identifier: str) -> list[str]:
        """Resolve an entity ID, relative file path, qualname, or short name to canonical node_ids."""
        raw = identifier.strip()
        if not raw:
            return []
        if raw in self.nodes:
            return [raw]
        norm_posix = raw.replace("\\", "/").lstrip("./")
        if norm_posix in self.nodes:
            return [norm_posix]
        # file::qualname match
        if "::" in raw:
            fpath, qname = raw.split("::", 1)
            cand = f"{fpath.replace('\\', '/').lstrip('./')}::{qname}"
            if cand in self.nodes:
                return [cand]
        # qualname match
        if raw in self.nodes_by_qualname:
            return list(self.nodes_by_qualname[raw])
        # short name match
        if raw in self.nodes_by_name:
            return list(self.nodes_by_name[raw])
        # dotted module.qualname suffix match
        matches: list[str] = []
        for nid, node in self.nodes.items():
            if node.file_path.endswith(norm_posix) and node.kind == NODE_FILE:
                matches.append(nid)
            elif raw == f"{node.file_path}::{node.name}":
                matches.append(nid)
        return sorted(set(matches))

    def extract_code_slice(
        self,
        node_id: str,
        *,
        context_lines: int = 0,
        max_lines: int = 200,
    ) -> dict[str, Any]:
        """Extract an exact 1-indexed line-numbered AST code slice for *node_id*."""
        node = self.nodes.get(node_id)
        if node is None:
            raise KeyError(f"Unknown node_id: {node_id}")
        lines = self.file_sources.get(node.file_path, [])
        total_lines = len(lines)
        if total_lines == 0:
            return {
                "node_id": node_id,
                "kind": node.kind,
                "file_path": node.file_path,
                "start_line": node.start_line,
                "end_line": node.end_line,
                "signature": node.signature,
                "code": "",
                "token_estimate": 0,
                "truncated": False,
            }

        ctx = max(0, min(context_lines, HARD_MAX_CONTEXT_LINES))
        s_line = max(1, node.start_line - ctx)
        e_line = min(total_lines, node.end_line + ctx)
        truncated = False
        if (e_line - s_line + 1) > max_lines:
            e_line = s_line + max_lines - 1
            truncated = True

        numbered = [
            f"{ln:4d} | {lines[ln - 1]}"
            for ln in range(s_line, e_line + 1)
        ]
        if truncated:
            numbered.append(f"     | ... (truncated at {max_lines} lines)")
        code_text = "\n".join(numbered)
        return {
            "node_id": node_id,
            "kind": node.kind,
            "name": node.name,
            "qualname": node.qualname,
            "file_path": node.file_path,
            "start_line": s_line,
            "end_line": e_line,
            "entity_start_line": node.start_line,
            "entity_end_line": node.end_line,
            "signature": node.signature,
            "code": code_text,
            "token_estimate": estimate_tokens(code_text),
            "truncated": truncated,
        }

    def summary(self) -> dict[str, Any]:
        node_counts = {k: len(self.nodes_by_kind.get(k, [])) for k in sorted(VALID_NODE_TYPES)}
        edge_counts = {k: 0 for k in sorted(VALID_EDGE_TYPES)}
        for edge in self.edges:
            edge_counts[edge.edge_type] = edge_counts.get(edge.edge_type, 0) + 1
        return {
            "repo_root": self.repo_root,
            "total_files": node_counts.get(NODE_FILE, 0),
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "node_counts_by_type": node_counts,
            "edge_counts_by_type": edge_counts,
            "total_repo_tokens": self.total_repo_tokens,
            "parse_error_count": len(self.parse_errors),
            "blocked_symlink_count": len(self.blocked_symlinks),
            "skipped_file_count": len(self.skipped_files),
            "build_time_ms": round(self.build_time_ms, 3),
        }

    def to_dict(
        self,
        *,
        include_edges: bool = True,
        max_nodes: int = DEFAULT_MAX_NODES_OUTPUT,
        max_edges: int = DEFAULT_MAX_EDGES_OUTPUT,
    ) -> dict[str, Any]:
        sorted_node_ids = sorted(self.nodes.keys())
        nodes_out = [self.nodes[nid].to_dict() for nid in sorted_node_ids[:max_nodes]]
        edges_out = (
            [e.to_dict() for e in self.edges[:max_edges]]
            if include_edges
            else []
        )
        return {
            "summary": self.summary(),
            "nodes": nodes_out,
            "nodes_truncated": len(sorted_node_ids) > max_nodes,
            "edges": edges_out,
            "edges_truncated": include_edges and len(self.edges) > max_edges,
            "parse_errors": list(self.parse_errors),
            "blocked_symlinks": list(self.blocked_symlinks),
            "skipped_files": list(self.skipped_files),
        }


# ---------------------------------------------------------------------------
# AST Extraction Visitor & Cross-File Graph Resolution
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _ImportRec:
    file_path: str
    lineno: int
    kind: str  # "import" | "from"
    module: str
    level: int
    names: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _RawCallRef:
    caller_id: str
    caller_file: str
    enclosing_class_id: str | None
    lineno: int
    ref_kind: str  # "call" | "attr_call" | "decorator" | "callback_ref"
    chain: tuple[str, ...]
    local_type_hint: str | None = None


@dataclass
class _ParsedFileArtifacts:
    file_path: str
    module_name: str
    package_parts: tuple[str, ...]
    is_package_init: bool
    is_test: bool
    lines: list[str]
    token_estimate: int
    imports: list[_ImportRec] = field(default_factory=list)
    nodes: list[GraphNode] = field(default_factory=list)
    contains_edges: list[tuple[str, str, int]] = field(default_factory=list)
    raw_bases: list[tuple[str, str, int]] = field(default_factory=list)  # (class_id, base_expr, lineno)
    raw_calls: list[_RawCallRef] = field(default_factory=list)
    top_level_symbols: dict[str, str] = field(default_factory=dict)  # short_name -> node_id
    class_methods: dict[str, dict[str, str]] = field(default_factory=dict)  # class_id -> {method_name: node_id}
    class_attr_types: dict[str, dict[str, str]] = field(default_factory=dict)  # class_id -> {attr: type_expr}
    import_bindings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dotted_module_bindings: dict[str, str] = field(default_factory=dict)


class _FileASTExtractor(ast.NodeVisitor):
    """Single-pass AST extractor producing typed nodes, imports, inheritance, and call references."""

    def __init__(
        self,
        file_path: str,
        module_name: str,
        lines: list[str],
        is_test: bool,
    ) -> None:
        self.file_path = file_path
        self.module_name = module_name
        self.lines = lines
        self.is_test = is_test

        self.imports: list[_ImportRec] = []
        self.nodes: list[GraphNode] = []
        self.contains_edges: list[tuple[str, str, int]] = []
        self.raw_bases: list[tuple[str, str, int]] = []
        self.raw_calls: list[_RawCallRef] = []
        self.top_level_symbols: dict[str, str] = {}
        self.class_methods: dict[str, dict[str, str]] = defaultdict(dict)
        self.class_attr_types: dict[str, dict[str, str]] = defaultdict(dict)

        self._scope_stack: list[tuple[str, str, str]] = [(file_path, NODE_FILE, "")]
        self._class_stack: list[str] = []
        self._local_types_stack: list[dict[str, str]] = [{}]

    def _current_caller(self) -> str:
        return self._scope_stack[-1][0]

    def _current_class(self) -> str | None:
        return self._class_stack[-1] if self._class_stack else None

    def _current_qual_prefix(self) -> str:
        return self._scope_stack[-1][2]

    def _lookup_local_type(self, var_name: str) -> str | None:
        for env in reversed(self._local_types_stack):
            if var_name in env:
                return env[var_name]
        return None

    def _slice_text(self, start_line: int, end_line: int) -> str:
        s = max(1, start_line)
        e = min(len(self.lines), max(start_line, end_line))
        return "\n".join(self.lines[s - 1 : e])

    def _extract_body_signals(
        self, node: ast.AST
    ) -> tuple[tuple[str, ...], bool, bool, tuple[str, ...]]:
        """Collect raised exceptions, division/subscript ops, and body lexical terms."""
        raised: set[str] = set()
        has_div = False
        has_sub = False
        terms_counter: Counter[str] = Counter()

        for sub in ast.walk(node):
            if isinstance(sub, ast.Raise) and sub.exc is not None:
                exc_node = sub.exc
                if isinstance(exc_node, ast.Call):
                    ch = _attr_chain(exc_node.func)
                    if ch:
                        raised.add(ch[-1])
                else:
                    ch = _attr_chain(exc_node)
                    if ch:
                        raised.add(ch[-1])
            elif isinstance(sub, (ast.Div, ast.FloorDiv, ast.Mod)):
                has_div = True
            elif isinstance(sub, ast.Subscript):
                has_sub = True
            elif isinstance(sub, ast.Name):
                for tok in tokenize_code_identifier(sub.id):
                    terms_counter[tok] += 1
            elif isinstance(sub, ast.Attribute):
                for tok in tokenize_code_identifier(sub.attr):
                    terms_counter[tok] += 1
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                # Cap string constant scanning so large embedded blobs stay bounded
                sample = sub.value[:240]
                for tok in tokenize_code_identifier(sample):
                    terms_counter[tok] += 1

        # Keep top 80 most informative distinct terms per entity
        top_terms = tuple(tok for tok, _ in terms_counter.most_common(80))
        return tuple(sorted(raised)), has_div, has_sub, top_terms

    def _record_decorators(self, owner_id: str, decorators: list[ast.expr]) -> tuple[str, ...]:
        dec_strs: list[str] = []
        for dec in decorators:
            dec_strs.append(_safe_unparse(dec, 80))
            target_expr = dec.func if isinstance(dec, ast.Call) else dec
            ch = _attr_chain(target_expr)
            if ch:
                self.raw_calls.append(
                    _RawCallRef(
                        caller_id=owner_id,
                        caller_file=self.file_path,
                        enclosing_class_id=self._current_class(),
                        lineno=getattr(dec, "lineno", 0),
                        ref_kind="decorator",
                        chain=ch,
                    )
                )
        return tuple(dec_strs)

    def visit_Import(self, node: ast.Import) -> None:
        names = tuple((alias.name, alias.asname or alias.name.split(".")[0]) for alias in node.names)
        self.imports.append(
            _ImportRec(
                file_path=self.file_path,
                lineno=node.lineno,
                kind="import",
                module="",
                level=0,
                names=names,
            )
        )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        names = tuple((alias.name, alias.asname or alias.name) for alias in node.names)
        self.imports.append(
            _ImportRec(
                file_path=self.file_path,
                lineno=node.lineno,
                kind="from",
                module=node.module or "",
                level=node.level or 0,
                names=names,
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent_id, parent_kind, prefix = self._scope_stack[-1]
        qualname = f"{prefix}.{node.name}" if prefix else node.name
        node_id = f"{self.file_path}::{qualname}"

        start_line = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end_line = node.end_lineno or node.lineno
        sig, bases = _format_class_signature(node)
        doc = (ast.get_docstring(node, clean=True) or "")[:MAX_DOCSTRING_CHARS]
        source_slice = self._slice_text(start_line, end_line)
        decs = self._record_decorators(node_id, node.decorator_list)
        raised, has_div, has_sub, body_terms = self._extract_body_signals(node)

        gnode = GraphNode(
            node_id=node_id,
            kind=NODE_CLASS,
            name=node.name,
            qualname=qualname,
            file_path=self.file_path,
            start_line=start_line,
            end_line=end_line,
            signature=sig,
            docstring=doc,
            token_estimate=estimate_tokens(source_slice),
            is_test=self.is_test or node.name.startswith("Test"),
            parent_id=parent_id,
            bases=bases,
            decorators=decs,
            line_count=max(1, end_line - start_line + 1),
            raised_exceptions=raised,
            has_division=has_div,
            has_subscript=has_sub,
            body_terms=body_terms,
        )
        self.nodes.append(gnode)
        self.contains_edges.append((parent_id, node_id, start_line))
        if parent_kind == NODE_FILE:
            self.top_level_symbols[node.name] = node_id

        for base_expr in node.bases:
            ch = _attr_chain(base_expr)
            if ch:
                self.raw_bases.append((node_id, ".".join(ch), getattr(base_expr, "lineno", node.lineno)))

        self._scope_stack.append((node_id, NODE_CLASS, qualname))
        self._class_stack.append(node_id)
        self._local_types_stack.append({})
        for stmt in node.body:
            self.visit(stmt)
        self._local_types_stack.pop()
        self._class_stack.pop()
        self._scope_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent_id, parent_kind, prefix = self._scope_stack[-1]
        kind = NODE_METHOD if parent_kind == NODE_CLASS else NODE_FUNCTION
        qualname = f"{prefix}.{node.name}" if prefix else node.name
        node_id = f"{self.file_path}::{qualname}"

        start_line = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end_line = node.end_lineno or node.lineno
        sig = _format_func_signature(node)
        doc = (ast.get_docstring(node, clean=True) or "")[:MAX_DOCSTRING_CHARS]
        source_slice = self._slice_text(start_line, end_line)
        decs = self._record_decorators(node_id, node.decorator_list)
        raised, has_div, has_sub, body_terms = self._extract_body_signals(node)

        gnode = GraphNode(
            node_id=node_id,
            kind=kind,
            name=node.name,
            qualname=qualname,
            file_path=self.file_path,
            start_line=start_line,
            end_line=end_line,
            signature=sig,
            docstring=doc,
            token_estimate=estimate_tokens(source_slice),
            is_test=self.is_test or node.name.startswith("test_"),
            parent_id=parent_id,
            decorators=decs,
            line_count=max(1, end_line - start_line + 1),
            raised_exceptions=raised,
            has_division=has_div,
            has_subscript=has_sub,
            body_terms=body_terms,
        )
        self.nodes.append(gnode)
        self.contains_edges.append((parent_id, node_id, start_line))
        if parent_kind == NODE_FILE:
            self.top_level_symbols[node.name] = node_id
        elif parent_kind == NODE_CLASS:
            self.class_methods[parent_id][node.name] = node_id

        # Seed local type map from parameter annotations
        local_types: dict[str, str] = {}
        all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        for arg in all_args:
            tname = _type_name_from_annotation(arg.annotation)
            if tname:
                local_types[arg.arg] = tname

        self._scope_stack.append((node_id, kind, qualname))
        self._local_types_stack.append(local_types)
        for stmt in node.body:
            self.visit(stmt)
        self._local_types_stack.pop()
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        inferred_type: str | None = None
        if isinstance(node.value, ast.Call):
            ch = _attr_chain(node.value.func)
            if ch:
                inferred_type = ".".join(ch)
        if inferred_type:
            cls_id = self._current_class()
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    self._local_types_stack[-1][tgt.id] = inferred_type
                elif (
                    cls_id
                    and isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id in ("self", "cls")
                ):
                    self.class_attr_types[cls_id][tgt.attr] = inferred_type
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        tname = _type_name_from_annotation(node.annotation)
        if not tname and isinstance(node.value, ast.Call):
            ch = _attr_chain(node.value.func)
            if ch:
                tname = ".".join(ch)
        if tname:
            cls_id = self._current_class()
            if isinstance(node.target, ast.Name):
                self._local_types_stack[-1][node.target.id] = tname
            elif (
                cls_id
                and isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id in ("self", "cls")
            ):
                self.class_attr_types[cls_id][node.target.attr] = tname
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        ch = _attr_chain(node.func)
        if ch:
            local_hint: str | None = None
            ref_kind = "call" if len(ch) == 1 else "attr_call"
            if len(ch) >= 2:
                head = ch[0]
                if head not in ("self", "cls", "super()"):
                    local_hint = self._lookup_local_type(head)
                elif len(ch) == 3 and head in ("self", "cls"):
                    # e.g., `self.engine.compute()`
                    cls_id = self._current_class()
                    if cls_id:
                        local_hint = self.class_attr_types.get(cls_id, {}).get(ch[1])
            self.raw_calls.append(
                _RawCallRef(
                    caller_id=self._current_caller(),
                    caller_file=self.file_path,
                    enclosing_class_id=self._current_class(),
                    lineno=getattr(node, "lineno", 0),
                    ref_kind=ref_kind,
                    chain=ch,
                    local_type_hint=local_hint,
                )
            )
        # Also record function references passed directly as callback arguments (e.g. `apply(fn)`)
        for arg in list(node.args) + [kw.value for kw in node.keywords]:
            if isinstance(arg, ast.Name):
                self.raw_calls.append(
                    _RawCallRef(
                        caller_id=self._current_caller(),
                        caller_file=self.file_path,
                        enclosing_class_id=self._current_class(),
                        lineno=getattr(arg, "lineno", getattr(node, "lineno", 0)),
                        ref_kind="callback_ref",
                        chain=(arg.id,),
                    )
                )
        self.generic_visit(node)


def _compute_module_name(rel_posix: str) -> tuple[str, tuple[str, ...], bool]:
    """Convert relative POSIX file path into (module_name, package_parts, is_package_init)."""
    p = Path(rel_posix)
    parts = list(p.parts)
    if not parts:
        return "", (), False
    is_init = parts[-1] == "__init__.py"
    if is_init:
        pkg_parts = tuple(parts[:-1])
        mod = ".".join(pkg_parts) if pkg_parts else "__init__"
        return mod, pkg_parts, True
    stem = parts[-1][:-3] if parts[-1].endswith(".py") else parts[-1]
    pkg_parts = tuple(parts[:-1])
    mod = ".".join(list(pkg_parts) + [stem]) if pkg_parts else stem
    return mod, pkg_parts, False


def _assemble_graph_from_parsed(
    repo_label: str,
    parsed_files: dict[str, _ParsedFileArtifacts],
    file_sources: dict[str, list[str]],
    file_token_estimates: dict[str, int],
    parse_errors: list[dict[str, Any]],
    blocked_symlinks: list[dict[str, Any]],
    skipped_files: list[dict[str, Any]],
    t0: float,
) -> CodebaseKnowledgeGraph:
    """Resolve cross-file imports, inheritance, calls, and test links into a CodebaseKnowledgeGraph."""
    nodes: dict[str, GraphNode] = {}
    nodes_by_kind: dict[str, list[str]] = {k: [] for k in VALID_NODE_TYPES}
    nodes_by_name: dict[str, list[str]] = defaultdict(list)
    nodes_by_qualname: dict[str, list[str]] = defaultdict(list)
    nodes_by_file: dict[str, list[str]] = defaultdict(list)

    module_to_file: dict[str, str] = {}
    alias_module_to_file: dict[str, str] = {}

    for rel_posix in sorted(parsed_files.keys()):
        pf = parsed_files[rel_posix]
        if pf.module_name:
            module_to_file[pf.module_name] = rel_posix
            # Support `src/` layout alias
            if pf.module_name.startswith("src.") and len(pf.module_name) > 4:
                alias_module_to_file[pf.module_name[4:]] = rel_posix
        for gnode in pf.nodes:
            nodes[gnode.node_id] = gnode
            nodes_by_kind[gnode.kind].append(gnode.node_id)
            nodes_by_name[gnode.name].append(gnode.node_id)
            nodes_by_qualname[gnode.qualname].append(gnode.node_id)
            nodes_by_file[gnode.file_path].append(gnode.node_id)

    def _lookup_module_file(mod_name: str) -> str | None:
        if not mod_name:
            return None
        if mod_name in module_to_file:
            return module_to_file[mod_name]
        if mod_name in alias_module_to_file:
            return alias_module_to_file[mod_name]
        return None

    # Edge accumulator: (source_id, target_id, edge_type) -> [weight, min_lineno]
    edge_acc: dict[tuple[str, str, str], list[Any]] = {}

    def _add_edge(src: str, dst: str, etype: str, weight: float = 1.0, lineno: int = 0) -> None:
        if src == dst or src not in nodes or dst not in nodes:
            return
        key = (src, dst, etype)
        if key in edge_acc:
            edge_acc[key][0] += weight
            if lineno > 0 and (edge_acc[key][1] == 0 or lineno < edge_acc[key][1]):
                edge_acc[key][1] = lineno
        else:
            edge_acc[key] = [weight, lineno]

    # 1. CONTAINS edges
    for pf in parsed_files.values():
        for src, dst, ln in pf.contains_edges:
            _add_edge(src, dst, EDGE_CONTAINS, weight=1.0, lineno=ln)

    # 2. Resolve IMPORTS bindings and file->file IMPORTS edges
    file_imported_files: dict[str, set[str]] = defaultdict(set)

    for rel_posix, pf in parsed_files.items():
        for imp in pf.imports:
            if imp.kind == "import":
                for orig_mod, local_alias in imp.names:
                    tgt_file = _lookup_module_file(orig_mod)
                    if tgt_file is None and "." in orig_mod:
                        # Try prefix matches (e.g., `import pkg.sub`)
                        parts = orig_mod.split(".")
                        for cut in range(len(parts), 0, -1):
                            cand = _lookup_module_file(".".join(parts[:cut]))
                            if cand:
                                tgt_file = cand
                                break
                    if tgt_file and tgt_file != rel_posix:
                        _add_edge(rel_posix, tgt_file, EDGE_IMPORTS, weight=1.0, lineno=imp.lineno)
                        file_imported_files[rel_posix].add(tgt_file)
                        pf.import_bindings[local_alias] = ("module", tgt_file)
                        pf.dotted_module_bindings[orig_mod] = tgt_file
                        if pf.is_test and not parsed_files[tgt_file].is_test:
                            _add_edge(rel_posix, tgt_file, EDGE_TESTS, weight=1.0, lineno=imp.lineno)
            else:
                # `from ... import ...`
                if imp.level > 0:
                    # Relative import: level=1 -> current package, level=2 -> parent package, etc.
                    base_pkg = list(pf.package_parts)
                    ascend = imp.level - 1
                    if ascend > len(base_pkg):
                        base_mod = ""
                    else:
                        kept = base_pkg[: len(base_pkg) - ascend] if ascend > 0 else base_pkg
                        if imp.module:
                            base_mod = ".".join(kept + imp.module.split("."))
                        else:
                            base_mod = ".".join(kept)
                else:
                    base_mod = imp.module

                base_file = _lookup_module_file(base_mod) if base_mod else None
                if base_file and base_file != rel_posix:
                    _add_edge(rel_posix, base_file, EDGE_IMPORTS, weight=1.0, lineno=imp.lineno)
                    file_imported_files[rel_posix].add(base_file)
                    if pf.is_test and not parsed_files[base_file].is_test:
                        _add_edge(rel_posix, base_file, EDGE_TESTS, weight=1.0, lineno=imp.lineno)

                for orig_name, local_alias in imp.names:
                    if orig_name == "*":
                        if base_file:
                            for sym_name, sym_id in parsed_files[base_file].top_level_symbols.items():
                                pf.import_bindings[sym_name] = ("symbol_hint", base_file, sym_name)
                        continue
                    # Could be importing a submodule `from pkg import submod`
                    sub_mod = f"{base_mod}.{orig_name}" if base_mod else orig_name
                    sub_file = _lookup_module_file(sub_mod)
                    if sub_file and sub_file != rel_posix:
                        _add_edge(rel_posix, sub_file, EDGE_IMPORTS, weight=1.0, lineno=imp.lineno)
                        file_imported_files[rel_posix].add(sub_file)
                        pf.import_bindings[local_alias] = ("module", sub_file)
                        pf.dotted_module_bindings[local_alias] = sub_file
                        if pf.is_test and not parsed_files[sub_file].is_test:
                            _add_edge(rel_posix, sub_file, EDGE_TESTS, weight=1.0, lineno=imp.lineno)
                    elif base_file:
                        pf.import_bindings[local_alias] = ("symbol_hint", base_file, orig_name)

    def _resolve_symbol_in_file(target_file: str, sym_name: str, _depth: int = 0) -> str | None:
        """Resolve *sym_name* inside *target_file*, following package re-exports."""
        if _depth > 5 or target_file not in parsed_files:
            return None
        tf = parsed_files[target_file]
        if sym_name in tf.top_level_symbols:
            return tf.top_level_symbols[sym_name]
        b = tf.import_bindings.get(sym_name)
        if b:
            if b[0] == "symbol_hint":
                return _resolve_symbol_in_file(b[1], b[2], _depth + 1)
            if b[0] == "module":
                return b[1]
        return None

    # Emit file -> imported entity IMPORTS (and TESTS) edges for explicit `from mod import Entity`
    for rel_posix, pf in parsed_files.items():
        for local_alias, binding in pf.import_bindings.items():
            if binding[0] == "symbol_hint":
                _, target_file, orig_name = binding
                sym_id = _resolve_symbol_in_file(target_file, orig_name)
                if sym_id and sym_id in nodes and nodes[sym_id].file_path != rel_posix:
                    _add_edge(rel_posix, sym_id, EDGE_IMPORTS, weight=1.0, lineno=0)
                    if pf.is_test and not nodes[sym_id].is_test:
                        _add_edge(rel_posix, sym_id, EDGE_TESTS, weight=1.0, lineno=0)

    def _resolve_type_expr(caller_file: str, type_expr: str) -> str | None:
        """Resolve a class/type expression (e.g. `Base`, `mod.Base`) to a CLASS node_id."""
        if not type_expr:
            return None
        pf = parsed_files[caller_file]
        parts = type_expr.split(".")
        if len(parts) == 1:
            name = parts[0]
            if name in pf.top_level_symbols:
                sid = pf.top_level_symbols[name]
                if nodes[sid].kind == NODE_CLASS:
                    return sid
            b = pf.import_bindings.get(name)
            if b and b[0] == "symbol_hint":
                sid = _resolve_symbol_in_file(b[1], b[2])
                if sid and sid in nodes and nodes[sid].kind == NODE_CLASS:
                    return sid
            cands = [nid for nid in nodes_by_name.get(name, []) if nodes[nid].kind == NODE_CLASS]
            if len(cands) == 1:
                return cands[0]
            imported_cands = [nid for nid in cands if nodes[nid].file_path in file_imported_files[caller_file]]
            if len(imported_cands) == 1:
                return imported_cands[0]
            return None

        prefix = ".".join(parts[:-1])
        cls_name = parts[-1]
        tgt_file = pf.dotted_module_bindings.get(prefix)
        if tgt_file is None and len(parts) == 2:
            b = pf.import_bindings.get(parts[0])
            if b and b[0] == "module":
                tgt_file = b[1]
        if tgt_file:
            sid = _resolve_symbol_in_file(tgt_file, cls_name)
            if sid and sid in nodes and nodes[sid].kind == NODE_CLASS:
                return sid
        return None

    # 3. Resolve INHERITS edges (CLASS -> CLASS)
    class_bases: dict[str, list[str]] = defaultdict(list)
    for rel_posix, pf in parsed_files.items():
        for cls_id, base_expr, ln in pf.raw_bases:
            base_cls_id = _resolve_type_expr(rel_posix, base_expr)
            if base_cls_id and base_cls_id != cls_id:
                class_bases[cls_id].append(base_cls_id)
                _add_edge(cls_id, base_cls_id, EDGE_INHERITS, weight=1.0, lineno=ln)

    def _resolve_method_on_class(
        cls_id: str,
        method_name: str,
        *,
        skip_self: bool = False,
    ) -> str | None:
        """BFS over class and its INHERITS ancestors to resolve *method_name*."""
        visited: set[str] = set()
        queue: deque[str] = deque()
        if skip_self:
            for base_id in class_bases.get(cls_id, []):
                queue.append(base_id)
        else:
            queue.append(cls_id)
        while queue:
            cur = queue.popleft()
            if cur in visited or cur not in nodes:
                continue
            visited.add(cur)
            cur_file = nodes[cur].file_path
            methods_map = parsed_files[cur_file].class_methods.get(cur, {})
            if method_name in methods_map:
                return methods_map[method_name]
            for base_id in class_bases.get(cur, []):
                if base_id not in visited:
                    queue.append(base_id)
        return None

    def _resolve_class_attr_type(cls_id: str, attr_name: str) -> str | None:
        """Look up `self.<attr_name>` inferred type across class and its bases."""
        visited: set[str] = set()
        queue: deque[str] = deque([cls_id])
        while queue:
            cur = queue.popleft()
            if cur in visited or cur not in nodes:
                continue
            visited.add(cur)
            cur_file = nodes[cur].file_path
            t = parsed_files[cur_file].class_attr_types.get(cur, {}).get(attr_name)
            if t:
                return t
            for base_id in class_bases.get(cur, []):
                if base_id not in visited:
                    queue.append(base_id)
        return None

    # 4. Resolve CALLS & TESTS edges
    for rel_posix, pf in parsed_files.items():
        for ref in pf.raw_calls:
            chain = ref.chain
            resolved_targets: list[tuple[str, float]] = []

            if len(chain) == 1:
                name = chain[0]
                w_scale = 0.6 if ref.ref_kind == "callback_ref" else 1.0
                # A. Same-file top-level symbol
                if name in pf.top_level_symbols:
                    sid = pf.top_level_symbols[name]
                    if ref.ref_kind != "callback_ref" or nodes[sid].kind in (NODE_FUNCTION, NODE_METHOD):
                        resolved_targets.append((sid, 1.0 * w_scale))
                # B. Imported symbol
                elif name in pf.import_bindings:
                    b = pf.import_bindings[name]
                    if b[0] == "symbol_hint":
                        sid = _resolve_symbol_in_file(b[1], b[2])
                        if sid and sid in nodes:
                            if ref.ref_kind != "callback_ref" or nodes[sid].kind in (NODE_FUNCTION, NODE_METHOD):
                                resolved_targets.append((sid, 1.5 * w_scale))
                # C. Unique repo-wide function/class fallback (only for real calls/decorators)
                elif ref.ref_kind in ("call", "decorator"):
                    cands = [
                        nid
                        for nid in nodes_by_name.get(name, [])
                        if nodes[nid].kind in (NODE_FUNCTION, NODE_CLASS)
                    ]
                    if len(cands) == 1:
                        resolved_targets.append((cands[0], 0.9))
            else:
                head = chain[0]
                attr = chain[-1]
                prefix = ".".join(chain[:-1])

                # A. `self.method()` / `cls.method()` / `super().method()`
                if len(chain) == 2 and head in ("self", "cls", "super()") and ref.enclosing_class_id:
                    m_id = _resolve_method_on_class(
                        ref.enclosing_class_id,
                        attr,
                        skip_self=(head == "super()"),
                    )
                    if m_id:
                        resolved_targets.append((m_id, 1.2))

                # B. `self.attr.method()` via class attribute type inference
                if not resolved_targets and len(chain) == 3 and head in ("self", "cls") and ref.enclosing_class_id:
                    attr_type = ref.local_type_hint or _resolve_class_attr_type(ref.enclosing_class_id, chain[1])
                    if attr_type:
                        cls_id = _resolve_type_expr(rel_posix, attr_type)
                        if cls_id:
                            m_id = _resolve_method_on_class(cls_id, attr)
                            if m_id:
                                resolved_targets.append((m_id, 1.4))

                # C. Module prefix `mod.func()` or `pkg.sub.func()`
                if not resolved_targets:
                    tgt_file = pf.dotted_module_bindings.get(prefix)
                    if tgt_file is None and len(chain) == 2:
                        b = pf.import_bindings.get(head)
                        if b and b[0] == "module":
                            tgt_file = b[1]
                    if tgt_file:
                        sid = _resolve_symbol_in_file(tgt_file, attr)
                        if sid and sid in nodes:
                            resolved_targets.append((sid, 1.5))

                # D. Class method / static method / chained instantiation `ClassName.method()`
                if not resolved_targets:
                    cls_id = _resolve_type_expr(rel_posix, prefix)
                    if cls_id:
                        m_id = _resolve_method_on_class(cls_id, attr)
                        if m_id:
                            resolved_targets.append((m_id, 1.4))

                # E. Local variable type hint `eng = Engine(); eng.run()`
                if not resolved_targets and ref.local_type_hint:
                    cls_id = _resolve_type_expr(rel_posix, ref.local_type_hint)
                    if cls_id:
                        m_id = _resolve_method_on_class(cls_id, attr)
                        if m_id:
                            resolved_targets.append((m_id, 1.4))

                # F. Cautious fallback for unresolved `obj.method()` on non-generic method names
                if not resolved_targets and ref.ref_kind == "attr_call" and attr not in _GENERIC_METHOD_NAMES:
                    cands = [
                        nid
                        for nid in nodes_by_name.get(attr, [])
                        if nodes[nid].kind == NODE_METHOD
                    ]
                    if 1 <= len(cands) <= 3:
                        imp_cands = [nid for nid in cands if nodes[nid].file_path in file_imported_files[rel_posix]]
                        chosen = imp_cands if imp_cands else cands
                        w = (1.0 if imp_cands else 0.5) / len(chosen)
                        for nid in chosen:
                            resolved_targets.append((nid, w))

            caller_node = nodes.get(ref.caller_id)
            caller_is_test = bool(caller_node and caller_node.is_test) or pf.is_test

            for target_id, weight in resolved_targets:
                _add_edge(ref.caller_id, target_id, EDGE_CALLS, weight=weight, lineno=ref.lineno)
                target_node = nodes[target_id]

                # Calling a CLASS also invokes its `__init__` constructor if present
                if ref.ref_kind in ("call", "attr_call") and target_node.kind == NODE_CLASS:
                    init_id = _resolve_method_on_class(target_id, "__init__")
                    if init_id:
                        _add_edge(ref.caller_id, init_id, EDGE_CALLS, weight=weight * 0.7, lineno=ref.lineno)
                        if caller_is_test and not nodes[init_id].is_test:
                            _add_edge(ref.caller_id, init_id, EDGE_TESTS, weight=weight * 0.7, lineno=ref.lineno)

                # Test entity calling production entity -> TESTS edge
                if caller_is_test and not target_node.is_test:
                    _add_edge(ref.caller_id, target_id, EDGE_TESTS, weight=weight, lineno=ref.lineno)
                    if target_node.file_path != rel_posix:
                        _add_edge(rel_posix, target_node.file_path, EDGE_TESTS, weight=0.8, lineno=ref.lineno)

    # Materialize deterministic sorted edge list & adjacency tables
    edges: list[GraphEdge] = []
    out_edges: dict[str, list[GraphEdge]] = defaultdict(list)
    in_edges: dict[str, list[GraphEdge]] = defaultdict(list)

    for (src, dst, etype) in sorted(edge_acc.keys()):
        w, ln = edge_acc[(src, dst, etype)]
        e = GraphEdge(source_id=src, target_id=dst, edge_type=etype, weight=float(w), lineno=int(ln))
        edges.append(e)
        out_edges[src].append(e)
        in_edges[dst].append(e)

    # Sort node index lists deterministically
    for k in nodes_by_kind:
        nodes_by_kind[k].sort()
    for k in nodes_by_name:
        nodes_by_name[k].sort()
    for k in nodes_by_qualname:
        nodes_by_qualname[k].sort()
    for k in nodes_by_file:
        nodes_by_file[k].sort()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_repo_tokens = sum(file_token_estimates.values())

    return CodebaseKnowledgeGraph(
        repo_root=repo_label,
        nodes=nodes,
        edges=edges,
        out_edges=dict(out_edges),
        in_edges=dict(in_edges),
        nodes_by_kind=nodes_by_kind,
        nodes_by_name=dict(nodes_by_name),
        nodes_by_qualname=dict(nodes_by_qualname),
        nodes_by_file=dict(nodes_by_file),
        file_sources=file_sources,
        file_token_estimates=file_token_estimates,
        total_repo_tokens=total_repo_tokens,
        parse_errors=sorted(parse_errors, key=lambda e: (e.get("file", ""), e.get("lineno", 0))),
        blocked_symlinks=sorted(blocked_symlinks, key=lambda s: s.get("path", "")),
        skipped_files=sorted(skipped_files, key=lambda s: s.get("file", "")),
        build_time_ms=elapsed_ms,
    )


def _parse_single_python_source(
    rel_posix: str,
    source_text: str,
    parse_errors: list[dict[str, Any]],
) -> _ParsedFileArtifacts | None:
    """Parse one Python source string into `_ParsedFileArtifacts` safely."""
    lines = source_text.splitlines()
    mod_name, pkg_parts, is_init = _compute_module_name(rel_posix)
    is_test = _is_test_file(rel_posix)
    tok_est = estimate_tokens(source_text)

    try:
        tree = ast.parse(source_text, filename=rel_posix)
    except (SyntaxError, ValueError, RecursionError) as exc:
        parse_errors.append({
            "file": rel_posix,
            "lineno": int(getattr(exc, "lineno", 0) or 0),
            "error": f"{type(exc).__name__}: {exc}",
        })
        # Still emit a FILE node so the file is visible even if syntax is broken
        file_node = GraphNode(
            node_id=rel_posix,
            kind=NODE_FILE,
            name=Path(rel_posix).name,
            qualname=mod_name or rel_posix,
            file_path=rel_posix,
            start_line=1,
            end_line=max(1, len(lines)),
            signature=f"module {mod_name or rel_posix} ({len(lines)} lines, syntax error)",
            docstring="",
            token_estimate=tok_est,
            is_test=is_test,
            parent_id=None,
            line_count=len(lines),
        )
        return _ParsedFileArtifacts(
            file_path=rel_posix,
            module_name=mod_name,
            package_parts=pkg_parts,
            is_package_init=is_init,
            is_test=is_test,
            lines=lines,
            token_estimate=tok_est,
            nodes=[file_node],
        )

    # Guard against pathological AST node counts (DoS prevention)
    ast_count = 0
    for _ in ast.walk(tree):
        ast_count += 1
        if ast_count > MAX_AST_NODES_PER_FILE:
            parse_errors.append({
                "file": rel_posix,
                "lineno": 0,
                "error": f"AST node count exceeded cap ({MAX_AST_NODES_PER_FILE})",
            })
            return None

    doc = (ast.get_docstring(tree, clean=True) or "")[:MAX_DOCSTRING_CHARS]
    extractor = _FileASTExtractor(rel_posix, mod_name, lines, is_test)
    try:
        extractor.visit(tree)
    except RecursionError as exc:
        parse_errors.append({
            "file": rel_posix,
            "lineno": 0,
            "error": f"RecursionError during AST traversal: {exc}",
        })
        return None

    # Build lightweight top-level terms for FILE node
    file_terms_counter: Counter[str] = Counter()
    for tok in tokenize_code_identifier(rel_posix):
        file_terms_counter[tok] += 2
    for tok in tokenize_code_identifier(doc):
        file_terms_counter[tok] += 1
    for n in extractor.nodes:
        file_terms_counter[n.name.lower()] += 1
    file_terms = tuple(tok for tok, _ in file_terms_counter.most_common(60))

    file_node = GraphNode(
        node_id=rel_posix,
        kind=NODE_FILE,
        name=Path(rel_posix).name,
        qualname=mod_name or rel_posix,
        file_path=rel_posix,
        start_line=1,
        end_line=max(1, len(lines)),
        signature=f"module {mod_name or rel_posix} ({len(lines)} lines)",
        docstring=doc,
        token_estimate=tok_est,
        is_test=is_test,
        parent_id=None,
        line_count=len(lines),
        body_terms=file_terms,
    )

    return _ParsedFileArtifacts(
        file_path=rel_posix,
        module_name=mod_name,
        package_parts=pkg_parts,
        is_package_init=is_init,
        is_test=is_test,
        lines=lines,
        token_estimate=tok_est,
        imports=extractor.imports,
        nodes=[file_node] + extractor.nodes,
        contains_edges=extractor.contains_edges,
        raw_bases=extractor.raw_bases,
        raw_calls=extractor.raw_calls,
        top_level_symbols=extractor.top_level_symbols,
        class_methods=dict(extractor.class_methods),
        class_attr_types=dict(extractor.class_attr_types),
    )


def build_codebase_graph_from_sources(
    sources: Mapping[str, str],
    *,
    repo_label: str = "<virtual_repo>",
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> CodebaseKnowledgeGraph:
    """Build a `CodebaseKnowledgeGraph` directly from an in-memory `{rel_path: source}` dict.

    Ideal for zero-disk-write demos and deterministic testing.
    """
    t0 = time.perf_counter()
    cap_files = _as_strict_int(max_files, "max_files", minimum=1, maximum=HARD_MAX_FILES)
    cap_bytes = _as_strict_int(max_file_bytes, "max_file_bytes", minimum=64, maximum=HARD_MAX_FILE_BYTES)

    parsed_files: dict[str, _ParsedFileArtifacts] = {}
    file_sources: dict[str, list[str]] = {}
    file_token_estimates: dict[str, int] = {}
    parse_errors: list[dict[str, Any]] = []
    skipped_files: list[dict[str, Any]] = []

    for rel_raw in sorted(sources.keys()):
        if _has_traversal_segments(rel_raw) or _is_forbidden_system_path(rel_raw.replace("\\", "/")):
            raise PathSandboxError(f"Unsafe virtual file path blocked: {rel_raw!r}")
        rel_posix = rel_raw.replace("\\", "/").lstrip("./")
        if not rel_posix.endswith(".py"):
            continue
        if len(parsed_files) >= cap_files:
            skipped_files.append({"file": rel_posix, "reason": f"max_files cap ({cap_files}) reached"})
            continue
        text = sources[rel_raw]
        raw_bytes = len(text.encode("utf-8", errors="replace"))
        if raw_bytes > cap_bytes:
            skipped_files.append({"file": rel_posix, "reason": f"file exceeds max_file_bytes ({cap_bytes})"})
            continue
        pf = _parse_single_python_source(rel_posix, text, parse_errors)
        if pf is not None:
            parsed_files[rel_posix] = pf
            file_sources[rel_posix] = pf.lines
            file_token_estimates[rel_posix] = pf.token_estimate

    return _assemble_graph_from_parsed(
        repo_label=repo_label,
        parsed_files=parsed_files,
        file_sources=file_sources,
        file_token_estimates=file_token_estimates,
        parse_errors=parse_errors,
        blocked_symlinks=[],
        skipped_files=skipped_files,
        t0=t0,
    )


def build_codebase_graph(
    repo_root: str | Path,
    *,
    exclude_dirs: Sequence[str] | None = None,
    max_files: int = DEFAULT_MAX_FILES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    fail_on_symlink_escape: bool = False,
    allowed_base: str | Path | None = None,
) -> CodebaseKnowledgeGraph:
    """Index a Python repository on disk into a directed heterogeneous `CodebaseKnowledgeGraph`.

    Enforces strict path-traversal & symlink-escape sandboxing via `_validate_repo_root`
    and bounded file-count / file-size caps.
    """
    t0 = time.perf_counter()
    root_real = _validate_repo_root(repo_root, allowed_base=allowed_base)
    cap_files = _as_strict_int(max_files, "max_files", minimum=1, maximum=HARD_MAX_FILES)
    cap_bytes = _as_strict_int(max_file_bytes, "max_file_bytes", minimum=1024, maximum=HARD_MAX_FILE_BYTES)
    cap_total = _as_strict_int(
        max_total_bytes, "max_total_bytes", minimum=1024, maximum=200_000_000
    )

    skip_set = set(DEFAULT_SKIP_DIRS)
    if exclude_dirs:
        for d in exclude_dirs:
            ds = str(d).strip()
            if ds:
                skip_set.add(ds)

    parsed_files: dict[str, _ParsedFileArtifacts] = {}
    file_sources: dict[str, list[str]] = {}
    file_token_estimates: dict[str, int] = {}
    parse_errors: list[dict[str, Any]] = []
    blocked_symlinks: list[dict[str, Any]] = []
    skipped_files: list[dict[str, Any]] = []
    total_bytes_read = 0

    for dirpath, dirnames, filenames in os.walk(root_real, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in skip_set or dname.startswith(".pytest_tmp"):
                continue
            cand_dir = cur_dir / dname
            if cand_dir.is_symlink():
                target = cand_dir.resolve(strict=False)
                if _is_forbidden_system_path(target.as_posix()) or not target.is_relative_to(root_real):
                    rel_link = cand_dir.relative_to(root_real).as_posix()
                    blocked_symlinks.append({
                        "path": rel_link,
                        "target": target.as_posix(),
                        "reason": "directory symlink escapes repo_root",
                    })
                    if fail_on_symlink_escape:
                        raise PathSandboxError(
                            f"Symlink escape blocked: directory {rel_link!r} points outside repo_root"
                        )
                # Never descend into symlinks during walk
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            fpath = cur_dir / fname
            rel_posix = fpath.relative_to(root_real).as_posix()

            # Strictly guard against symlink escapes before reading a single byte
            if fpath.is_symlink():
                target = fpath.resolve(strict=False)
                if _is_forbidden_system_path(target.as_posix()) or not target.is_relative_to(root_real):
                    blocked_symlinks.append({
                        "path": rel_posix,
                        "target": target.as_posix(),
                        "reason": "file symlink escapes repo_root",
                    })
                    if fail_on_symlink_escape:
                        raise PathSandboxError(
                            f"Symlink escape blocked: file {rel_posix!r} points outside repo_root"
                        )
                    continue

            try:
                resolved_file = fpath.resolve(strict=True)
            except OSError as exc:
                skipped_files.append({"file": rel_posix, "reason": f"stat/resolve failed: {exc}"})
                continue

            if _is_forbidden_system_path(resolved_file.as_posix()) or not resolved_file.is_relative_to(root_real):
                blocked_symlinks.append({
                    "path": rel_posix,
                    "target": resolved_file.as_posix(),
                    "reason": "resolved file path escapes repo_root",
                })
                if fail_on_symlink_escape:
                    raise PathSandboxError(
                        f"Symlink escape blocked: {rel_posix!r} resolves outside repo_root"
                    )
                continue

            if len(parsed_files) >= cap_files:
                skipped_files.append({"file": rel_posix, "reason": f"max_files cap ({cap_files}) reached"})
                continue

            try:
                st = resolved_file.stat()
            except OSError as exc:
                skipped_files.append({"file": rel_posix, "reason": f"stat failed: {exc}"})
                continue

            if st.st_size > cap_bytes:
                skipped_files.append({
                    "file": rel_posix,
                    "reason": f"file size {st.st_size} exceeds max_file_bytes ({cap_bytes})",
                })
                continue
            if total_bytes_read + st.st_size > cap_total:
                skipped_files.append({
                    "file": rel_posix,
                    "reason": f"repo total byte cap ({cap_total}) reached",
                })
                continue

            try:
                raw_data = resolved_file.read_bytes()
            except OSError as exc:
                skipped_files.append({"file": rel_posix, "reason": f"read failed: {exc}"})
                continue

            if b"\x00" in raw_data:
                skipped_files.append({"file": rel_posix, "reason": "binary file containing NUL bytes"})
                continue

            try:
                source_text = raw_data.decode("utf-8")
            except UnicodeDecodeError:
                source_text = raw_data.decode("utf-8", errors="replace")

            total_bytes_read += len(raw_data)
            pf = _parse_single_python_source(rel_posix, source_text, parse_errors)
            if pf is not None:
                parsed_files[rel_posix] = pf
                file_sources[rel_posix] = pf.lines
                file_token_estimates[rel_posix] = pf.token_estimate

    return _assemble_graph_from_parsed(
        repo_label=root_real.as_posix(),
        parsed_files=parsed_files,
        file_sources=file_sources,
        file_token_estimates=file_token_estimates,
        parse_errors=parse_errors,
        blocked_symlinks=blocked_symlinks,
        skipped_files=skipped_files,
        t0=t0,
    )


# ---------------------------------------------------------------------------
# Component 2: Identifier-Aware BM25 Search, k-Hop Traversal & Personalized PageRank
# ---------------------------------------------------------------------------
def _get_or_build_bm25(graph: CodebaseKnowledgeGraph) -> _BM25Index:
    """Build (or reuse cached) weighted field Okapi BM25 index over all graph nodes."""
    if graph._bm25_cache is not None:
        return graph._bm25_cache

    doc_tokens: dict[str, Counter[str]] = {}
    doc_lengths: dict[str, float] = {}
    doc_freq: Counter[str] = Counter()

    for nid, node in graph.nodes.items():
        tf: Counter[str] = Counter()
        # Field weights: name (4x), qualname (3x), file_path (2x), signature (2x), docstring (2x), body_terms (1x)
        for tok in tokenize_code_identifier(node.name):
            tf[tok] += 4
        for tok in tokenize_code_identifier(node.qualname):
            tf[tok] += 3
        for tok in tokenize_code_identifier(node.file_path):
            tf[tok] += 2
        for tok in tokenize_code_identifier(node.signature):
            tf[tok] += 2
        if node.docstring:
            for tok in tokenize_code_identifier(node.docstring):
                tf[tok] += 2
        for tok in node.body_terms:
            tf[tok] += 1
        for exc_name in node.raised_exceptions:
            for tok in tokenize_code_identifier(exc_name):
                tf[tok] += 3

        doc_tokens[nid] = tf
        doc_lengths[nid] = float(sum(tf.values()))
        for term in tf.keys():
            doc_freq[term] += 1

    num_docs = len(graph.nodes)
    avg_len = (sum(doc_lengths.values()) / num_docs) if num_docs > 0 else 1.0
    idx = _BM25Index(
        doc_tokens=doc_tokens,
        doc_lengths=doc_lengths,
        avg_doc_len=max(1.0, avg_len),
        doc_freq=doc_freq,
        num_docs=num_docs,
    )
    graph._bm25_cache = idx
    return idx


def _score_bm25_all(
    graph: CodebaseKnowledgeGraph,
    query: str,
    *,
    allowed_kinds: frozenset[str] | None = None,
    file_filter: str | None = None,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Compute Okapi BM25 + exact-identifier match scores across matching graph nodes."""
    idx = _get_or_build_bm25(graph)
    if idx.num_docs == 0 or not query.strip():
        return {}, {}

    q_tokens = tokenize_code_identifier(query)
    if not q_tokens:
        return {}, {}
    q_counts = Counter(q_tokens)
    q_raw_lower = query.strip().lower()
    raw_idents = {m.group(0).lower() for m in _IDENT_RE.finditer(query)}

    k1 = 1.5
    b = 0.75
    n_docs = float(idx.num_docs)
    avgdl = idx.avg_doc_len

    scores: dict[str, float] = {}
    matched_terms: dict[str, list[str]] = {}

    file_filter_norm = file_filter.replace("\\", "/").lstrip("./").lower() if file_filter else None

    for nid, node in graph.nodes.items():
        if allowed_kinds is not None and node.kind not in allowed_kinds:
            continue
        if file_filter_norm and file_filter_norm not in node.file_path.lower():
            continue

        tf = idx.doc_tokens[nid]
        dl = idx.doc_lengths[nid]
        score = 0.0
        hits: list[str] = []

        for term, q_mult in q_counts.items():
            f = tf.get(term, 0)
            if f <= 0:
                continue
            df = idx.doc_freq.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            term_score = idf * ((f * (k1 + 1.0)) / denom) * min(3.0, float(q_mult))
            score += term_score
            hits.append(term)

        # Exact symbol / qualname / identifier bonus
        name_low = node.name.lower()
        qual_low = node.qualname.lower()
        if q_raw_lower == nid.lower() or q_raw_lower == qual_low or q_raw_lower == name_low:
            score += 12.0
            if name_low not in hits:
                hits.append(name_low)
        elif name_low in raw_idents and len(name_low) >= 3:
            score += 6.0
            if name_low not in hits:
                hits.append(name_low)
        elif qual_low in raw_idents and len(qual_low) >= 3:
            score += 6.0
            if qual_low not in hits:
                hits.append(qual_low)

        if score > 0.0 and math.isfinite(score):
            scores[nid] = score
            matched_terms[nid] = sorted(set(hits))

    return scores, matched_terms


def search_entities(
    graph: CodebaseKnowledgeGraph,
    query: str,
    *,
    node_types: Sequence[str] | None = None,
    file_filter: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    include_snippets: bool = False,
) -> list[dict[str, Any]]:
    """Search graph entities using identifier-aware Okapi BM25 lexical ranking."""
    q_clean = _as_bounded_str(query, "query", max_chars=MAX_QUERY_CHARS, allow_empty=False)
    k = _as_strict_int(top_k, "top_k", minimum=1, maximum=HARD_MAX_TOP_K)

    allowed_kinds: frozenset[str] | None = None
    if node_types is not None:
        normalized_types: set[str] = set()
        for nt in node_types:
            nt_up = str(nt).strip().upper()
            if nt_up not in VALID_NODE_TYPES:
                raise ValueError(
                    f"Invalid node_type {nt!r}; expected one of {sorted(VALID_NODE_TYPES)}"
                )
            normalized_types.add(nt_up)
        allowed_kinds = frozenset(normalized_types)

    if file_filter is not None:
        ff_str = _as_bounded_str(file_filter, "file_filter", max_chars=MAX_PATH_CHARS, allow_empty=True)
        if _has_traversal_segments(ff_str) or _is_forbidden_system_path(ff_str.replace("\\", "/")):
            raise PathSandboxError(f"Unsafe file_filter blocked: {ff_str!r}")
        file_filter = ff_str.strip() or None

    scores, matched_terms = _score_bm25_all(
        graph,
        q_clean,
        allowed_kinds=allowed_kinds,
        file_filter=file_filter,
    )
    ranked_ids = sorted(scores.keys(), key=lambda nid: (-scores[nid], nid))[:k]

    results: list[dict[str, Any]] = []
    for rank_idx, nid in enumerate(ranked_ids, start=1):
        node = graph.nodes[nid]
        entry: dict[str, Any] = {
            "rank": rank_idx,
            "score": round(scores[nid], 6),
            "matched_terms": matched_terms.get(nid, []),
            **node.to_dict(),
        }
        if include_snippets:
            entry["snippet"] = graph.extract_code_slice(nid, context_lines=0, max_lines=60)
        results.append(entry)
    return results


def traverse_neighborhood(
    graph: CodebaseKnowledgeGraph,
    seed_nodes: Sequence[str] | str,
    *,
    max_hops: int = DEFAULT_MAX_HOPS,
    direction: str = "both",
    edge_types: Sequence[str] | None = None,
    node_types: Sequence[str] | None = None,
    max_nodes: int = DEFAULT_MAX_NODES_OUTPUT,
) -> dict[str, Any]:
    """Perform deterministic bounded k-hop BFS over typed edges of `CodebaseKnowledgeGraph`."""
    hops = _as_strict_int(max_hops, "max_hops", minimum=0, maximum=HARD_MAX_HOPS)
    cap_nodes = _as_strict_int(max_nodes, "max_nodes", minimum=1, maximum=HARD_MAX_NODES_OUTPUT)

    dir_clean = str(direction or "both").strip().lower()
    if dir_clean not in VALID_DIRECTIONS:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {sorted(VALID_DIRECTIONS)}")

    allowed_edges: frozenset[str] = VALID_EDGE_TYPES
    if edge_types is not None:
        et_set: set[str] = set()
        for et in edge_types:
            et_up = str(et).strip().upper()
            if et_up not in VALID_EDGE_TYPES:
                raise ValueError(f"Invalid edge_type {et!r}; expected one of {sorted(VALID_EDGE_TYPES)}")
            et_set.add(et_up)
        allowed_edges = frozenset(et_set)

    allowed_nodes: frozenset[str] = VALID_NODE_TYPES
    if node_types is not None:
        nt_set: set[str] = set()
        for nt in node_types:
            nt_up = str(nt).strip().upper()
            if nt_up not in VALID_NODE_TYPES:
                raise ValueError(f"Invalid node_type {nt!r}; expected one of {sorted(VALID_NODE_TYPES)}")
            nt_set.add(nt_up)
        allowed_nodes = frozenset(nt_set)

    raw_seeds = [seed_nodes] if isinstance(seed_nodes, str) else list(seed_nodes)
    resolved_seeds: list[str] = []
    unresolved_seeds: list[str] = []
    seen_seed_set: set[str] = set()

    for raw in raw_seeds:
        if not isinstance(raw, str) or not raw.strip():
            continue
        if _has_traversal_segments(raw) or _is_forbidden_system_path(raw.replace("\\", "/")):
            raise PathSandboxError(f"Unsafe seed identifier blocked: {raw!r}")
        hits = graph.resolve_entity_ids(raw)
        if not hits:
            unresolved_seeds.append(raw)
        else:
            for h in hits:
                if h not in seen_seed_set:
                    seen_seed_set.add(h)
                    resolved_seeds.append(h)

    dist: dict[str, int] = {}
    via_edges: dict[str, set[str]] = defaultdict(set)
    parent_path: dict[str, list[str]] = {}
    queue: deque[str] = deque()

    for sid in resolved_seeds:
        dist[sid] = 0
        parent_path[sid] = [sid]
        queue.append(sid)

    truncated = False
    while queue:
        cur = queue.popleft()
        cur_d = dist[cur]
        if cur_d >= hops:
            continue

        neighbors: list[tuple[str, str]] = []
        if dir_clean in ("outgoing", "both"):
            for e in graph.out_edges.get(cur, []):
                if e.edge_type in allowed_edges:
                    neighbors.append((e.target_id, e.edge_type))
        if dir_clean in ("incoming", "both"):
            for e in graph.in_edges.get(cur, []):
                if e.edge_type in allowed_edges:
                    neighbors.append((e.source_id, e.edge_type))

        for nxt, etype in neighbors:
            if nxt not in graph.nodes:
                continue
            via_edges[nxt].add(etype)
            if nxt not in dist:
                if len(dist) >= cap_nodes:
                    truncated = True
                    continue
                dist[nxt] = cur_d + 1
                parent_path[nxt] = parent_path[cur] + [nxt]
                queue.append(nxt)

    # Filter output nodes by `allowed_nodes` (always preserve seeds that match or all discovered)
    kept_ids = [
        nid
        for nid in sorted(dist.keys(), key=lambda x: (dist[x], x))
        if graph.nodes[nid].kind in allowed_nodes
    ]
    kept_set = set(kept_ids)

    nodes_out: list[dict[str, Any]] = []
    nodes_by_hop: dict[str, list[str]] = defaultdict(list)
    for nid in kept_ids:
        d = dist[nid]
        nodes_by_hop[str(d)].append(nid)
        nodes_out.append({
            "hop_distance": d,
            "via_edge_types": sorted(via_edges.get(nid, set())),
            "path_from_seed": parent_path.get(nid, [nid]),
            **graph.nodes[nid].to_dict(),
        })

    # Edges connecting kept nodes matching edge filter
    edges_out: list[dict[str, Any]] = []
    for e in graph.edges:
        if e.edge_type not in allowed_edges:
            continue
        if e.source_id in kept_set and e.target_id in kept_set:
            edges_out.append(e.to_dict())

    return {
        "seed_nodes": resolved_seeds,
        "unresolved_seeds": unresolved_seeds,
        "max_hops": hops,
        "direction": dir_clean,
        "edge_types": sorted(allowed_edges),
        "node_types": sorted(allowed_nodes),
        "node_count": len(nodes_out),
        "edge_count": len(edges_out),
        "nodes": nodes_out,
        "edges": edges_out,
        "nodes_by_hop": dict(nodes_by_hop),
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# Traceback Parsing & Exact Deterministic Personalized PageRank (PPR)
# ---------------------------------------------------------------------------
def parse_traceback_frames(
    graph: CodebaseKnowledgeGraph,
    text: str,
) -> dict[str, Any]:
    """Parse Python/pytest stack frames, exception types, and error messages against *graph*."""
    if not text or not text.strip():
        return {
            "frames": [],
            "matched_node_ids": [],
            "exception_types": [],
            "error_messages": [],
        }

    raw_frames: list[tuple[str, int, str]] = []
    for m in _TRACEBACK_FILE_RE.finditer(text):
        raw_frames.append((m.group(1), int(m.group(2)), (m.group(3) or "").strip()))
    for m in _PYTEST_FRAME_RE.finditer(text):
        cand = (m.group(1), int(m.group(2)), (m.group(3) or "").strip())
        if cand not in raw_frames:
            raw_frames.append(cand)

    exception_types: list[str] = []
    error_messages: list[str] = []
    for line in text.splitlines():
        em = _EXCEPTION_LINE_RE.match(line)
        if em:
            exc_t = em.group(1).strip()
            msg = (em.group(2) or "").strip()
            if exc_t not in exception_types:
                exception_types.append(exc_t)
            if msg and msg not in error_messages:
                error_messages.append(msg)
    for m in _INLINE_EXCEPTION_RE.finditer(text):
        exc_t = m.group(1).strip()
        msg = (m.group(2) or "").strip()
        if exc_t not in exception_types:
            exception_types.append(exc_t)
        if msg and msg not in error_messages:
            error_messages.append(msg)

    all_repo_files = sorted(graph.nodes_by_file.keys())

    def _match_repo_file(raw_fpath: str) -> str | None:
        norm = raw_fpath.replace("\\", "/").lstrip("./")
        if norm in graph.nodes_by_file:
            return norm
        # Suffix match for absolute paths like `/app/src/pkg/mod.py` -> `pkg/mod.py`
        best: str | None = None
        for rf in all_repo_files:
            if norm.endswith("/" + rf) or norm == rf:
                if best is None or len(rf) > len(best):
                    best = rf
        return best

    def _find_innermost_entity(rel_file: str, lineno: int, func_name: str) -> str:
        cands: list[GraphNode] = []
        for nid in graph.nodes_by_file.get(rel_file, []):
            node = graph.nodes[nid]
            if node.kind == NODE_FILE:
                continue
            if node.start_line <= lineno <= node.end_line:
                cands.append(node)
        if cands:
            # Prefer exact function name match among enclosing entities, then smallest span
            cands.sort(
                key=lambda n: (
                    0 if (func_name and n.name == func_name) else 1,
                    n.end_line - n.start_line,
                    0 if n.kind in (NODE_METHOD, NODE_FUNCTION) else 1,
                    n.node_id,
                )
            )
            return cands[0].node_id
        # Fallback: match func_name in that file even if line number drifted
        if func_name and func_name != "<module>":
            for nid in graph.nodes_by_file.get(rel_file, []):
                if graph.nodes[nid].name == func_name:
                    return nid
        return rel_file

    matched_frames: list[dict[str, Any]] = []
    matched_node_ids: list[str] = []
    for raw_fp, lineno, fn in raw_frames:
        rf = _match_repo_file(raw_fp)
        if rf is None:
            continue
        ent_id = _find_innermost_entity(rf, lineno, fn)
        matched_frames.append({
            "raw_file": raw_fp,
            "file_path": rf,
            "lineno": lineno,
            "func_name": fn,
            "node_id": ent_id,
        })
        if ent_id not in matched_node_ids:
            matched_node_ids.append(ent_id)

    return {
        "frames": matched_frames,
        "matched_node_ids": matched_node_ids,
        "exception_types": exception_types,
        "error_messages": error_messages,
    }


def _strip_traceback_headers(text: str) -> str:
    """Strip raw traceback frame headers and echoed frame source lines before BM25 scoring.

    Preserves exception lines (e.g. ``ZeroDivisionError: division by zero``),
    pytest ``E   `` failure diagnostics, and any free-form error description,
    while preventing caller lines echoed in stack frames from polluting lexical
    symptom matching.
    """
    kept: list[str] = []
    skip_echo_lines = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Traceback (most recent call last):"):
            skip_echo_lines = False
            continue
        if _TRACEBACK_FILE_RE.search(line):
            skip_echo_lines = True
            continue
        if skip_echo_lines:
            # Skip indented source echo line and Python 3.11+ caret indicator lines (`~~~^^^`)
            if not stripped:
                skip_echo_lines = False
                continue
            if line.startswith(("    ", "\t")) or set(stripped) <= {"^", "~", " "}:
                continue
            skip_echo_lines = False
        if _PYTEST_FRAME_RE.search(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def _compute_personalized_pagerank(
    node_ids: list[str],
    outgoing: dict[str, dict[str, float]],
    personalization: dict[str, float],
    *,
    damping: float = 0.85,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> tuple[dict[str, float], int, bool]:
    """Deterministic power-iteration Personalized PageRank with exact dangling redistribution."""
    n = len(node_ids)
    if n == 0:
        return {}, 0, True

    node_set = set(node_ids)
    p_sum = sum(max(0.0, personalization.get(u, 0.0)) for u in node_ids)
    if p_sum <= 0.0:
        p = {u: 1.0 / n for u in node_ids}
    else:
        p = {u: max(0.0, personalization.get(u, 0.0)) / p_sum for u in node_ids}

    transitions: dict[str, list[tuple[str, float]]] = {}
    dangling: list[str] = []
    for u in node_ids:
        raw = outgoing.get(u)
        if not raw:
            dangling.append(u)
            continue
        cleaned = [(v, w) for v, w in sorted(raw.items()) if v in node_set and w > 0.0]
        total_w = sum(w for _, w in cleaned)
        if total_w <= 0.0:
            dangling.append(u)
        else:
            transitions[u] = [(v, w / total_w) for v, w in cleaned]

    rank = dict(p)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        dangling_mass = sum(rank[u] for u in dangling)
        base_scale = (1.0 - damping) + damping * dangling_mass
        new_rank = {u: base_scale * p[u] for u in node_ids}
        for u, edges in transitions.items():
            ru = damping * rank[u]
            for v, prob in edges:
                new_rank[v] += ru * prob
        diff = sum(abs(new_rank[u] - rank[u]) for u in node_ids)
        rank = new_rank
        if diff < tol:
            converged = True
            break

    total = sum(rank.values())
    if total > 0.0 and math.isfinite(total):
        rank = {u: v / total for u, v in rank.items()}
    return rank, iters, converged


def _build_weighted_transitions(
    graph: CodebaseKnowledgeGraph,
    fwd_weights: Mapping[str, float],
    rev_weights: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    """Build directed transition adjacency dict from typed graph edges."""
    adj: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for e in graph.edges:
        fw = fwd_weights.get(e.edge_type, 0.0)
        if fw > 0.0:
            adj[e.source_id][e.target_id] += fw * max(0.1, e.weight)
        rw = rev_weights.get(e.edge_type, 0.0)
        if rw > 0.0:
            adj[e.target_id][e.source_id] += rw * max(0.1, e.weight)
    return {k: dict(v) for k, v in adj.items()}


def _forward_causal_distances(
    graph: CodebaseKnowledgeGraph,
    seed_ids: Sequence[str],
    *,
    max_hops: int = 4,
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Compute shortest forward causal hop distance & path from *seed_ids* over CALLS/TESTS/INHERITS/CONTAINS."""
    causal_edges = {EDGE_CALLS, EDGE_TESTS, EDGE_INHERITS, EDGE_CONTAINS}
    dist: dict[str, int] = {}
    paths: dict[str, list[str]] = {}
    queue: deque[str] = deque()

    for sid in seed_ids:
        if sid in graph.nodes and sid not in dist:
            dist[sid] = 0
            paths[sid] = [sid]
            queue.append(sid)

    while queue:
        cur = queue.popleft()
        cur_d = dist[cur]
        if cur_d >= max_hops:
            continue
        # Prioritize CALLS/TESTS/INHERITS before CONTAINS for crisp call-chain explanations
        ordered = sorted(
            graph.out_edges.get(cur, []),
            key=lambda e: (
                0 if e.edge_type in (EDGE_CALLS, EDGE_TESTS) else (1 if e.edge_type == EDGE_INHERITS else 2),
                e.target_id,
            ),
        )
        for e in ordered:
            if e.edge_type not in causal_edges:
                continue
            nxt = e.target_id
            if nxt not in dist:
                dist[nxt] = cur_d + 1
                paths[nxt] = paths[cur] + [nxt]
                queue.append(nxt)
    return dist, paths


def rank_bug_suspects_ppr(
    graph: CodebaseKnowledgeGraph,
    bug_description: str = "",
    *,
    traceback_text: str = "",
    seed_entities: Sequence[str] | None = None,
    focus_files: Sequence[str] | None = None,
    damping: float = 0.85,
    max_iter: int = 200,
    tol: float = 1e-10,
    top_k: int = 15,
    exclude_tests: bool = True,
) -> dict[str, Any]:
    """Rank suspect entities & files using BM25 + Heterogeneous Personalized PageRank + Causal Flow."""
    desc = _as_bounded_str(bug_description or "", "bug_description", max_chars=MAX_QUERY_CHARS, allow_empty=True)
    tb = _as_bounded_str(traceback_text or "", "traceback_text", max_chars=MAX_TRACEBACK_CHARS, allow_empty=True)
    d = _as_finite_float(damping, "damping", minimum=0.05, maximum=0.99)
    iters_cap = _as_strict_int(max_iter, "max_iter", minimum=5, maximum=500)
    tol_val = _as_finite_float(tol, "tol", minimum=1e-14, maximum=1e-2)
    k = _as_strict_int(top_k, "top_k", minimum=1, maximum=HARD_MAX_TOP_K)

    all_node_ids = sorted(graph.nodes.keys())
    if not all_node_ids:
        return {
            "ranked_entities": [],
            "ranked_files": [],
            "seed_nodes": [],
            "parsed_traceback": {"frames": [], "matched_node_ids": [], "exception_types": [], "error_messages": []},
            "ppr_converged": True,
            "ppr_iterations": 0,
        }

    # 1. Parse traceback & inline frames/exceptions
    combined_tb_source = f"{tb}\n{desc}" if tb else desc
    parsed_tb = parse_traceback_frames(graph, combined_tb_source)

    structural_seeds: dict[str, float] = defaultdict(float)
    frames = parsed_tb["frames"]
    n_frames = len(frames)
    for idx, frame in enumerate(frames):
        # Deeper frames (closer to the exception) receive higher weight
        fw = 0.6 + 0.4 * ((idx + 1) / max(1, n_frames))
        structural_seeds[frame["node_id"]] += fw

    if seed_entities:
        for raw_seed in seed_entities:
            if not isinstance(raw_seed, str) or not raw_seed.strip():
                continue
            if _has_traversal_segments(raw_seed) or _is_forbidden_system_path(raw_seed.replace("\\", "/")):
                raise PathSandboxError(f"Unsafe seed_entity blocked: {raw_seed!r}")
            for nid in graph.resolve_entity_ids(raw_seed):
                structural_seeds[nid] += 1.0

    focus_file_set: set[str] = set()
    if focus_files:
        for raw_ff in focus_files:
            if not isinstance(raw_ff, str) or not raw_ff.strip():
                continue
            if _has_traversal_segments(raw_ff) or _is_forbidden_system_path(raw_ff.replace("\\", "/")):
                raise PathSandboxError(f"Unsafe focus_file blocked: {raw_ff!r}")
            ff_norm = raw_ff.replace("\\", "/").lstrip("./")
            if ff_norm in graph.nodes:
                focus_file_set.add(ff_norm)
                structural_seeds[ff_norm] += 0.8
            else:
                for nid in graph.resolve_entity_ids(ff_norm):
                    focus_file_set.add(graph.nodes[nid].file_path)
                    structural_seeds[nid] += 0.8

    # 2. Build clean lexical query (strip raw traceback File header boilerplate)
    lex_parts = [desc]
    if parsed_tb["exception_types"]:
        lex_parts.append(" ".join(parsed_tb["exception_types"]))
    if parsed_tb["error_messages"]:
        lex_parts.append(" ".join(parsed_tb["error_messages"]))
    if tb:
        stripped_tb = _strip_traceback_headers(tb)
        if stripped_tb.strip():
            lex_parts.append(stripped_tb)
    lexical_query = "\n".join(p for p in lex_parts if p.strip())

    bm25_raw, matched_terms = _score_bm25_all(graph, lexical_query)
    # Normalize BM25 separately for non-FILE entities so FILE nodes don't skew entity scale
    entity_bm25_vals = [
        sc for nid, sc in bm25_raw.items() if graph.nodes[nid].kind != NODE_FILE
    ]
    max_ent_bm25 = max(entity_bm25_vals) if entity_bm25_vals else 0.0
    max_all_bm25 = max(bm25_raw.values()) if bm25_raw else 0.0

    lex_norm: dict[str, float] = {}
    for nid in all_node_ids:
        raw_sc = bm25_raw.get(nid, 0.0)
        denom = max_all_bm25 if graph.nodes[nid].kind == NODE_FILE else max_ent_bm25
        lex_norm[nid] = (raw_sc / denom) if denom > 0.0 else 0.0

    # AST structural fault-type hints (principled exception <-> AST match)
    exc_set = set(parsed_tb["exception_types"])
    fault_hint: dict[str, float] = {}
    for nid in all_node_ids:
        node = graph.nodes[nid]
        hint = 0.0
        if exc_set and node.kind != NODE_FILE:
            if any(exc in exc_set for exc in node.raised_exceptions):
                hint += 0.30
            if "ZeroDivisionError" in exc_set and node.has_division:
                hint += 0.25
            if ("IndexError" in exc_set or "KeyError" in exc_set) and node.has_subscript:
                hint += 0.10
        fault_hint[nid] = min(0.40, hint)

    # 3. Unified Heterogeneous Personalized PageRank
    p_unified: dict[str, float] = {}
    has_struct = bool(structural_seeds)
    has_lex = max_all_bm25 > 0.0

    struct_sum = sum(structural_seeds.values()) or 1.0
    lex_sum = sum(lex_norm.values()) or 1.0
    for nid in all_node_ids:
        ps = (structural_seeds.get(nid, 0.0) / struct_sum) if has_struct else 0.0
        pl = (lex_norm.get(nid, 0.0) / lex_sum) if has_lex else 0.0
        if has_struct and has_lex:
            p_unified[nid] = 0.55 * ps + 0.45 * pl
        elif has_struct:
            p_unified[nid] = ps
        elif has_lex:
            p_unified[nid] = pl
        else:
            p_unified[nid] = 1.0 / len(all_node_ids)

    unified_adj = _build_weighted_transitions(
        graph,
        fwd_weights={
            EDGE_CALLS: 3.0,
            EDGE_TESTS: 3.0,
            EDGE_INHERITS: 2.0,
            EDGE_IMPORTS: 1.2,
            EDGE_CONTAINS: 1.0,
        },
        rev_weights={
            EDGE_CALLS: 1.0,
            EDGE_TESTS: 0.4,
            EDGE_INHERITS: 1.2,
            EDGE_IMPORTS: 0.5,
            EDGE_CONTAINS: 0.6,
        },
    )
    ppr_unified, ppr_iters, ppr_conv = _compute_personalized_pagerank(
        all_node_ids,
        unified_adj,
        p_unified,
        damping=d,
        max_iter=iters_cap,
        tol=tol_val,
    )

    entity_ppr_max = max(
        (ppr_unified.get(nid, 0.0) for nid in all_node_ids if graph.nodes[nid].kind != NODE_FILE),
        default=0.0,
    )
    ppr_norm: dict[str, float] = {
        nid: (ppr_unified.get(nid, 0.0) / entity_ppr_max) if entity_ppr_max > 0.0 else 0.0
        for nid in all_node_ids
    }

    # 4. Forward Causal Trace-Flow PPR (isolating multi-hop propagated blame from 0-hop restart)
    causal_reach: dict[str, float] = {nid: 0.0 for nid in all_node_ids}
    hop_from_trace: dict[str, int | None] = {nid: None for nid in all_node_ids}
    trace_paths: dict[str, list[str]] = {}

    if has_struct:
        p_trace = {nid: structural_seeds.get(nid, 0.0) / struct_sum for nid in all_node_ids}
        trace_adj = _build_weighted_transitions(
            graph,
            fwd_weights={
                EDGE_CALLS: 3.5,
                EDGE_TESTS: 4.0,
                EDGE_INHERITS: 2.5,
                EDGE_IMPORTS: 1.0,
                EDGE_CONTAINS: 1.2,
            },
            rev_weights={
                EDGE_CALLS: 0.35,
                EDGE_INHERITS: 1.0,
                EDGE_CONTAINS: 0.25,
            },
        )
        r_trace, _, _ = _compute_personalized_pagerank(
            all_node_ids,
            trace_adj,
            p_trace,
            damping=d,
            max_iter=iters_cap,
            tol=tol_val,
        )
        # Subtract 0-hop teleportation spike (1 - d) * p_trace[u] to obtain pure multi-hop flow
        propagated = {
            nid: max(0.0, r_trace.get(nid, 0.0) - (1.0 - d) * p_trace.get(nid, 0.0))
            for nid in all_node_ids
        }
        max_prop = max(
            (propagated[nid] for nid in all_node_ids if graph.nodes[nid].kind != NODE_FILE),
            default=0.0,
        )
        prop_norm = {
            nid: (propagated[nid] / max_prop) if max_prop > 0.0 else 0.0
            for nid in all_node_ids
        }

        dist_map, path_map = _forward_causal_distances(
            graph, list(structural_seeds.keys()), max_hops=4
        )
        trace_paths = path_map

        for nid in all_node_ids:
            h = dist_map.get(nid)
            hop_from_trace[nid] = h
            if h == 0:
                # Check whether this direct trace frame delegates via CALLS to other repo functions
                has_prod_callees = any(
                    e.edge_type == EDGE_CALLS and not graph.nodes[e.target_id].is_test
                    for e in graph.out_edges.get(nid, [])
                )
                causal_reach[nid] = 0.65 if has_prod_callees else 1.0
            elif h is not None and h >= 1:
                hop_decay = d ** h
                causal_reach[nid] = max(prop_norm[nid], hop_decay)
            else:
                # Unreachable via forward causal edges: allow small reverse/import flow only
                causal_reach[nid] = 0.25 * prop_norm[nid]

    # 5. Composite Suspect Scoring for Entities (FUNCTION / METHOD / CLASS)
    has_non_test_entities = any(
        (not n.is_test and n.kind != NODE_FILE) for n in graph.nodes.values()
    )
    skip_tests = exclude_tests and has_non_test_entities

    entity_rows: list[dict[str, Any]] = []
    entity_score_map: dict[str, float] = {}

    for nid in all_node_ids:
        node = graph.nodes[nid]
        if node.kind == NODE_FILE:
            continue
        if skip_tests and node.is_test and node.file_path not in focus_file_set:
            continue

        lex_plus_fault = min(1.0, lex_norm[nid] + fault_hint[nid])
        granularity_tiebreak = 0.03 if node.kind in (NODE_FUNCTION, NODE_METHOD) else 0.0

        if has_struct:
            synergy = causal_reach[nid] * lex_plus_fault
            fault_bonus = 0.15 * fault_hint[nid] * (0.4 + 0.6 * causal_reach[nid])
            composite = (
                0.22 * ppr_norm[nid]
                + 0.20 * lex_plus_fault
                + 0.43 * synergy
                + 0.15 * causal_reach[nid]
                + fault_bonus
                + granularity_tiebreak
            )
        else:
            fault_bonus = 0.12 * fault_hint[nid]
            composite = (
                0.45 * ppr_norm[nid]
                + 0.55 * lex_plus_fault
                + fault_bonus
                + granularity_tiebreak
            )

        if node.file_path in focus_file_set:
            composite += 0.10

        entity_score_map[nid] = composite
        entity_rows.append({
            "node_id": nid,
            "score": round(composite, 6),
            "ppr_score": round(ppr_unified.get(nid, 0.0), 8),
            "ppr_norm": round(ppr_norm[nid], 6),
            "lexical_score": round(lex_norm[nid], 6),
            "fault_hint_score": round(fault_hint[nid], 6),
            "trace_flow_score": round(causal_reach[nid], 6),
            "hop_from_trace": hop_from_trace[nid],
            "trace_path": trace_paths.get(nid, []),
            "matched_terms": matched_terms.get(nid, []),
            **node.to_dict(),
        })

    entity_rows.sort(key=lambda r: (-r["score"], -r["lexical_score"], r["node_id"]))
    for rank_idx, row in enumerate(entity_rows, start=1):
        row["rank"] = rank_idx

    # 6. File-level aggregation (Stage 1 foundation)
    file_rows: list[dict[str, Any]] = []
    file_ppr_max = max(
        (ppr_unified.get(fid, 0.0) for fid in graph.nodes_by_kind.get(NODE_FILE, [])),
        default=0.0,
    )
    has_non_test_files = any(
        not graph.nodes[fid].is_test for fid in graph.nodes_by_kind.get(NODE_FILE, [])
    )
    skip_test_files = exclude_tests and has_non_test_files

    for fid in graph.nodes_by_kind.get(NODE_FILE, []):
        fnode = graph.nodes[fid]
        if skip_test_files and fnode.is_test and fid not in focus_file_set:
            continue
        child_scores = sorted(
            (
                entity_score_map[cid]
                for cid in graph.nodes_by_file.get(fid, [])
                if cid in entity_score_map
            ),
            reverse=True,
        )
        top_ent = child_scores[0] if child_scores else 0.0
        second_ent = child_scores[1] if len(child_scores) > 1 else 0.0
        fppr_norm = (ppr_unified.get(fid, 0.0) / file_ppr_max) if file_ppr_max > 0.0 else 0.0
        f_lex = lex_norm.get(fid, 0.0)

        file_score = 0.65 * top_ent + 0.15 * second_ent + 0.12 * fppr_norm + 0.08 * f_lex
        if fid in focus_file_set:
            file_score += 0.15

        child_entities = [
            graph.nodes[cid].signature
            for cid in graph.nodes_by_file.get(fid, [])
            if cid != fid and graph.nodes[cid].kind in (NODE_CLASS, NODE_FUNCTION, NODE_METHOD)
        ]
        file_rows.append({
            "file_path": fid,
            "node_id": fid,
            "score": round(file_score, 6),
            "top_entity_score": round(top_ent, 6),
            "file_ppr_score": round(ppr_unified.get(fid, 0.0), 8),
            "file_lexical_score": round(f_lex, 6),
            "token_estimate": fnode.token_estimate,
            "line_count": fnode.line_count,
            "is_test": fnode.is_test,
            "entity_count": len(child_entities),
            "skeleton_signatures": child_entities[:25],
        })

    file_rows.sort(key=lambda r: (-r["score"], r["file_path"]))
    for rank_idx, row in enumerate(file_rows, start=1):
        row["rank"] = rank_idx

    return {
        "ranked_entities": entity_rows[:k],
        "all_ranked_entities": entity_rows,
        "ranked_files": file_rows,
        "seed_nodes": sorted(structural_seeds.keys()),
        "parsed_traceback": parsed_tb,
        "ppr_converged": ppr_conv,
        "ppr_iterations": ppr_iters,
        "damping": d,
    }


# ---------------------------------------------------------------------------
# Component 3: Agentless 3-Stage Hierarchical Localization Funnel
# ---------------------------------------------------------------------------
def localize_bug_funnel(
    graph: CodebaseKnowledgeGraph,
    bug_description: str,
    *,
    traceback_text: str = "",
    seed_entities: Sequence[str] | None = None,
    focus_files: Sequence[str] | None = None,
    top_files: int = DEFAULT_TOP_FILES,
    top_entities: int = DEFAULT_TOP_ENTITIES,
    context_lines: int = DEFAULT_CONTEXT_LINES,
    max_slice_tokens: int = DEFAULT_MAX_SLICE_TOKENS,
    exclude_tests: bool = True,
    damping: float = 0.85,
) -> dict[str, Any]:
    """Execute the Agentless 3-Stage Hierarchical Bug-Localization Funnel.

    - Stage 1: Rank and select top-`top_files` suspect files.
    - Stage 2: Narrow to top-`top_entities` suspect classes/functions/methods across
      Stage-1 files and their direct graph neighbors (`CALLS`/`INHERITS`), enriched
      with callers, callees, covering tests, and causal trace paths.
    - Stage 3: Extract minimal exact line-numbered AST code slices within
      `max_slice_tokens`, reporting exact `token_reduction_pct` vs whole-repo dump.
    """
    desc = _as_bounded_str(bug_description or "", "bug_description", max_chars=MAX_QUERY_CHARS, allow_empty=True)
    tb = _as_bounded_str(traceback_text or "", "traceback_text", max_chars=MAX_TRACEBACK_CHARS, allow_empty=True)
    if not desc.strip() and not tb.strip() and not seed_entities and not focus_files:
        raise ValueError(
            "At least one of 'bug_description', 'traceback_text', 'seed_entities', or 'focus_files' is required"
        )

    n_files = _as_strict_int(top_files, "top_files", minimum=1, maximum=HARD_MAX_TOP_FILES)
    n_entities = _as_strict_int(top_entities, "top_entities", minimum=1, maximum=HARD_MAX_TOP_ENTITIES)
    ctx_lines = _as_strict_int(context_lines, "context_lines", minimum=0, maximum=HARD_MAX_CONTEXT_LINES)
    tok_budget = _as_strict_int(
        max_slice_tokens, "max_slice_tokens", minimum=64, maximum=HARD_MAX_SLICE_TOKENS
    )

    ppr_out = rank_bug_suspects_ppr(
        graph,
        bug_description=desc,
        traceback_text=tb,
        seed_entities=seed_entities,
        focus_files=focus_files,
        damping=damping,
        top_k=max(n_entities * 4, 20),
        exclude_tests=exclude_tests,
    )

    # Stage 1: Top suspect files
    stage1_files = ppr_out["ranked_files"][:n_files]
    stage1_file_set = {f["file_path"] for f in stage1_files}

    # Expand candidate pool to include 1-hop CALLS/INHERITS neighbors of Stage-1 entities
    stage1_neighbor_ids: set[str] = set()
    for fid in stage1_file_set:
        for nid in graph.nodes_by_file.get(fid, []):
            stage1_neighbor_ids.add(nid)
            for e in graph.out_edges.get(nid, []):
                if e.edge_type in (EDGE_CALLS, EDGE_INHERITS):
                    stage1_neighbor_ids.add(e.target_id)
            for e in graph.in_edges.get(nid, []):
                if e.edge_type in (EDGE_CALLS, EDGE_INHERITS):
                    stage1_neighbor_ids.add(e.source_id)

    # Stage 2: Top suspect classes / functions / methods narrowed via Stage 1 + graph neighborhood
    stage2_candidates = [
        ent
        for ent in ppr_out["all_ranked_entities"]
        if ent["file_path"] in stage1_file_set or ent["node_id"] in stage1_neighbor_ids
    ]
    if not stage2_candidates:
        stage2_candidates = list(ppr_out["all_ranked_entities"])

    stage2_entities: list[dict[str, Any]] = []
    for rank_idx, ent in enumerate(stage2_candidates[:n_entities], start=1):
        nid = ent["node_id"]
        callers = sorted({
            e.source_id
            for e in graph.in_edges.get(nid, [])
            if e.edge_type == EDGE_CALLS and not graph.nodes[e.source_id].is_test
        })[:8]
        callees = sorted({
            e.target_id
            for e in graph.out_edges.get(nid, [])
            if e.edge_type == EDGE_CALLS
        })[:8]
        covering_tests = sorted({
            e.source_id
            for e in graph.in_edges.get(nid, [])
            if e.edge_type == EDGE_TESTS
        })[:8]
        enriched = dict(ent)
        enriched["rank"] = rank_idx
        enriched["callers"] = callers
        enriched["callees"] = callees
        enriched["covering_tests"] = covering_tests
        stage2_entities.append(enriched)

    # Stage 3: Minimal exact line-numbered AST code slices within strict token budget
    stage3_slices: list[dict[str, Any]] = []
    selected_entity_ids = {e["node_id"] for e in stage2_entities}
    selected_method_parents = {
        graph.nodes[nid].parent_id
        for nid in selected_entity_ids
        if graph.nodes[nid].kind == NODE_METHOD and graph.nodes[nid].parent_id
    }

    used_tokens = 0
    covered_ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for ent in stage2_entities:
        nid = ent["node_id"]
        node = graph.nodes[nid]
        # Avoid redundant whole-class dump when one of its specific methods is already selected
        if node.kind == NODE_CLASS and nid in selected_method_parents:
            continue

        # Skip if completely covered by an already-extracted slice in the same file
        already_covered = any(
            s <= node.start_line and node.end_line <= e
            for s, e in covered_ranges.get(node.file_path, [])
        )
        if already_covered:
            continue

        slice_obj = graph.extract_code_slice(nid, context_lines=ctx_lines, max_lines=160)
        slice_toks = slice_obj["token_estimate"]

        # Respect strict token budget (always allow the #1 suspect truncated to budget if needed)
        if used_tokens + slice_toks > tok_budget:
            remaining = tok_budget - used_tokens
            if not stage3_slices and remaining >= 32:
                max_chars = remaining * 4
                trimmed_code = slice_obj["code"][:max_chars]
                slice_obj["code"] = trimmed_code
                slice_obj["token_estimate"] = estimate_tokens(trimmed_code)
                slice_obj["truncated"] = True
                slice_toks = slice_obj["token_estimate"]
            else:
                continue

        slice_obj["rank"] = ent["rank"]
        slice_obj["suspect_score"] = ent["score"]
        slice_obj["hop_from_trace"] = ent["hop_from_trace"]
        slice_obj["trace_path"] = ent["trace_path"]
        stage3_slices.append(slice_obj)
        used_tokens += slice_toks
        covered_ranges[node.file_path].append((slice_obj["start_line"], slice_obj["end_line"]))

    raw_repo_tokens = graph.total_repo_tokens
    selected_slice_tokens = used_tokens
    tokens_saved = max(0, raw_repo_tokens - selected_slice_tokens)
    token_reduction_pct = (
        round(100.0 * (1.0 - (selected_slice_tokens / raw_repo_tokens)), 2)
        if raw_repo_tokens > 0
        else 0.0
    )

    total_files_count = len(graph.nodes_by_kind.get(NODE_FILE, []))
    file_reduction_pct = (
        round(100.0 * (1.0 - (len(stage1_files) / total_files_count)), 2)
        if total_files_count > 0
        else 0.0
    )

    # Compact handoff text ready to inject directly into ExoCore-Local-LLM prompt
    handoff_blocks: list[str] = [
        f"# LocAgent + Agentless Verified Localization Handoff "
        f"(token_reduction={token_reduction_pct:.1f}%, {raw_repo_tokens} -> {selected_slice_tokens} tok)"
    ]
    for sl in stage3_slices:
        path_note = f" | trace_path={' -> '.join(sl['trace_path'])}" if sl["trace_path"] else ""
        handoff_blocks.append(
            f"## Suspect #{sl['rank']}: {sl['node_id']} "
            f"(L{sl['start_line']}-L{sl['end_line']}, score={sl['suspect_score']:.4f}{path_note})\n"
            f"```python\n{sl['code']}\n```"
        )
    handoff_context = "\n\n".join(handoff_blocks)

    token_metrics = {
        "raw_repo_tokens": raw_repo_tokens,
        "selected_slice_tokens": selected_slice_tokens,
        "tokens_saved": tokens_saved,
        "token_reduction_pct": token_reduction_pct,
        "total_repo_files": total_files_count,
        "stage1_suspect_file_count": len(stage1_files),
        "file_reduction_pct": file_reduction_pct,
        "slice_budget_tokens": tok_budget,
    }

    return {
        "stage1_suspect_files": stage1_files,
        "stage2_suspect_entities": stage2_entities,
        "stage3_code_slices": stage3_slices,
        "token_metrics": token_metrics,
        "token_reduction_pct": token_reduction_pct,
        "ppr_diagnostics": {
            "converged": ppr_out["ppr_converged"],
            "iterations": ppr_out["ppr_iterations"],
            "damping": ppr_out["damping"],
            "seed_nodes": ppr_out["seed_nodes"],
        },
        "parsed_traceback": ppr_out["parsed_traceback"],
        "handoff_context": handoff_context,
    }


# ---------------------------------------------------------------------------
# Impact Radius Analysis (Reverse-Dependency Blast Radius + Covering Tests)
# ---------------------------------------------------------------------------
def compute_impact_radius(
    graph: CodebaseKnowledgeGraph,
    target_entities: Sequence[str] | str,
    *,
    max_hops: int = 3,
    include_tests: bool = True,
) -> dict[str, Any]:
    """Compute exact multi-hop reverse-dependency blast radius and affected tests."""
    hops = _as_strict_int(max_hops, "max_hops", minimum=0, maximum=HARD_MAX_HOPS)
    raw_targets = [target_entities] if isinstance(target_entities, str) else list(target_entities)

    seed_ids: list[str] = []
    unresolved: list[str] = []
    seed_set: set[str] = set()

    for raw in raw_targets:
        if not isinstance(raw, str) or not raw.strip():
            continue
        if _has_traversal_segments(raw) or _is_forbidden_system_path(raw.replace("\\", "/")):
            raise PathSandboxError(f"Unsafe target_entity blocked: {raw!r}")
        hits = graph.resolve_entity_ids(raw)
        if not hits:
            unresolved.append(raw)
        else:
            for h in hits:
                if h not in seed_set:
                    seed_set.add(h)
                    seed_ids.append(h)

    # Expand FILE / CLASS seeds to include their CONTAINS members at hop 0
    dist: dict[str, int] = {}
    paths: dict[str, list[str]] = {}
    via_types: dict[str, set[str]] = defaultdict(set)
    queue: deque[str] = deque()

    expand_stack = list(seed_ids)
    while expand_stack:
        cur = expand_stack.pop()
        if cur in dist or cur not in graph.nodes:
            continue
        dist[cur] = 0
        paths[cur] = [cur]
        queue.append(cur)
        if graph.nodes[cur].kind in (NODE_FILE, NODE_CLASS):
            for e in graph.out_edges.get(cur, []):
                if e.edge_type == EDGE_CONTAINS and e.target_id not in dist:
                    expand_stack.append(e.target_id)

    reverse_dep_edges = {EDGE_CALLS, EDGE_IMPORTS, EDGE_INHERITS, EDGE_TESTS}
    while queue:
        cur = queue.popleft()
        cur_d = dist[cur]
        if cur_d >= hops:
            continue
        for e in graph.in_edges.get(cur, []):
            if e.edge_type not in reverse_dep_edges:
                continue
            src = e.source_id
            if not include_tests and graph.nodes[src].is_test:
                continue
            via_types[src].add(e.edge_type)
            if src not in dist:
                dist[src] = cur_d + 1
                paths[src] = paths[cur] + [src]
                queue.append(src)

    impacted_entities: list[dict[str, Any]] = []
    impacted_files: set[str] = set()
    impacted_test_entities: list[dict[str, Any]] = []
    impacted_test_files: set[str] = set()

    for nid in sorted(dist.keys(), key=lambda x: (dist[x], x)):
        d = dist[nid]
        if d == 0:
            continue
        node = graph.nodes[nid]
        entry = {
            "hop_distance": d,
            "via_edge_types": sorted(via_types.get(nid, set())),
            "impact_path": paths.get(nid, [nid]),
            **node.to_dict(),
        }
        if node.is_test:
            if include_tests:
                impacted_test_entities.append(entry)
                impacted_test_files.add(node.file_path)
        else:
            impacted_entities.append(entry)
            impacted_files.add(node.file_path)

    return {
        "seed_entities": seed_ids,
        "unresolved_targets": unresolved,
        "max_hops": hops,
        "blast_radius_count": len(impacted_entities),
        "impacted_entities": impacted_entities,
        "impacted_files": sorted(impacted_files),
        "impacted_tests": impacted_test_entities,
        "impacted_test_files": sorted(impacted_test_files),
    }


# ---------------------------------------------------------------------------
# Component 4: Adversarial-Safe Fail-Closed OpenAI Tool Dispatchers
# ---------------------------------------------------------------------------
def _dispatch_build_graph(params: dict[str, Any]) -> dict[str, Any]:
    repo_root = params.get("repo_root")
    exclude_dirs = _as_str_list(params.get("exclude_dirs"), "exclude_dirs", max_items=100)
    max_files = _as_strict_int(
        params.get("max_files", DEFAULT_MAX_FILES), "max_files", minimum=1, maximum=HARD_MAX_FILES
    )
    max_file_bytes = _as_strict_int(
        params.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES),
        "max_file_bytes",
        minimum=1024,
        maximum=HARD_MAX_FILE_BYTES,
    )
    include_edges = _as_strict_bool(params.get("include_edges", True), "include_edges")
    max_nodes = _as_strict_int(
        params.get("max_nodes", DEFAULT_MAX_NODES_OUTPUT),
        "max_nodes",
        minimum=1,
        maximum=HARD_MAX_NODES_OUTPUT,
    )
    max_edges = _as_strict_int(
        params.get("max_edges", DEFAULT_MAX_EDGES_OUTPUT),
        "max_edges",
        minimum=1,
        maximum=HARD_MAX_EDGES_OUTPUT,
    )
    fail_on_sym = _as_strict_bool(
        params.get("fail_on_symlink_escape", False), "fail_on_symlink_escape"
    )

    graph = build_codebase_graph(
        repo_root,
        exclude_dirs=exclude_dirs,
        max_files=max_files,
        max_file_bytes=max_file_bytes,
        fail_on_symlink_escape=fail_on_sym,
    )
    data = graph.to_dict(
        include_edges=include_edges,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "build_graph",
        "repo_root": graph.repo_root,
        **data,
    }


def _dispatch_search_entity(params: dict[str, Any]) -> dict[str, Any]:
    repo_root = params.get("repo_root")
    query = _as_bounded_str(params.get("query"), "query", max_chars=MAX_QUERY_CHARS, allow_empty=False)
    node_types = params.get("node_types")
    if node_types is not None:
        node_types = _as_str_list(node_types, "node_types", max_items=10, max_item_chars=32)
    file_filter = params.get("file_filter")
    if file_filter is not None:
        file_filter = _as_bounded_str(file_filter, "file_filter", max_chars=MAX_PATH_CHARS, allow_empty=True)
    top_k = _as_strict_int(params.get("top_k", DEFAULT_TOP_K), "top_k", minimum=1, maximum=HARD_MAX_TOP_K)
    include_snippets = _as_strict_bool(params.get("include_snippets", False), "include_snippets")
    exclude_dirs = _as_str_list(params.get("exclude_dirs"), "exclude_dirs", max_items=100)

    graph = build_codebase_graph(repo_root, exclude_dirs=exclude_dirs)
    # If file_filter looks like a specific path, validate containment against root
    if file_filter and ("/" in file_filter or "\\" in file_filter or file_filter.endswith(".py")):
        _resolve_within_root(Path(graph.repo_root), file_filter)

    results = search_entities(
        graph,
        query,
        node_types=node_types,
        file_filter=file_filter,
        top_k=top_k,
        include_snippets=include_snippets,
    )
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "search_entity",
        "repo_root": graph.repo_root,
        "query": query,
        "result_count": len(results),
        "results": results,
        "graph_summary": graph.summary(),
    }


def _dispatch_traverse_graph(params: dict[str, Any]) -> dict[str, Any]:
    repo_root = params.get("repo_root")
    raw_seeds = params.get("seed_nodes")
    if raw_seeds is None:
        single = params.get("seed_entity") or params.get("entity_id") or params.get("seed")
        if single is not None:
            raw_seeds = [single] if isinstance(single, str) else single
    seeds = _as_str_list(raw_seeds, "seed_nodes", max_items=50)
    if not seeds:
        raise ValueError("Parameter 'seed_nodes' must contain at least one entity identifier")

    max_hops = _as_strict_int(
        params.get("max_hops", DEFAULT_MAX_HOPS), "max_hops", minimum=0, maximum=HARD_MAX_HOPS
    )
    direction = _as_bounded_str(
        params.get("direction", "both"), "direction", max_chars=32, allow_empty=False
    )
    edge_types = params.get("edge_types")
    if edge_types is not None:
        edge_types = _as_str_list(edge_types, "edge_types", max_items=10, max_item_chars=32)
    node_types = params.get("node_types")
    if node_types is not None:
        node_types = _as_str_list(node_types, "node_types", max_items=10, max_item_chars=32)
    max_nodes = _as_strict_int(
        params.get("max_nodes", DEFAULT_MAX_NODES_OUTPUT),
        "max_nodes",
        minimum=1,
        maximum=HARD_MAX_NODES_OUTPUT,
    )
    exclude_dirs = _as_str_list(params.get("exclude_dirs"), "exclude_dirs", max_items=100)

    graph = build_codebase_graph(repo_root, exclude_dirs=exclude_dirs)
    traversal = traverse_neighborhood(
        graph,
        seeds,
        max_hops=max_hops,
        direction=direction,
        edge_types=edge_types,
        node_types=node_types,
        max_nodes=max_nodes,
    )
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "traverse_graph",
        "repo_root": graph.repo_root,
        "traversal": traversal,
        "graph_summary": graph.summary(),
    }


def _dispatch_localize_bug(params: dict[str, Any]) -> dict[str, Any]:
    repo_root = params.get("repo_root")
    raw_desc = params.get("bug_description")
    if raw_desc is None:
        raw_desc = params.get("query") or params.get("issue") or ""
    bug_description = _as_bounded_str(
        raw_desc, "bug_description", max_chars=MAX_QUERY_CHARS, allow_empty=True
    )
    raw_tb = params.get("traceback_text")
    if raw_tb is None:
        raw_tb = params.get("traceback") or ""
    traceback_text = _as_bounded_str(
        raw_tb, "traceback_text", max_chars=MAX_TRACEBACK_CHARS, allow_empty=True
    )

    seed_entities = _as_str_list(params.get("seed_entities"), "seed_entities", max_items=50)
    focus_files = _as_str_list(params.get("focus_files"), "focus_files", max_items=50)
    top_files = _as_strict_int(
        params.get("top_files", DEFAULT_TOP_FILES), "top_files", minimum=1, maximum=HARD_MAX_TOP_FILES
    )
    top_entities = _as_strict_int(
        params.get("top_entities", DEFAULT_TOP_ENTITIES),
        "top_entities",
        minimum=1,
        maximum=HARD_MAX_TOP_ENTITIES,
    )
    context_lines = _as_strict_int(
        params.get("context_lines", DEFAULT_CONTEXT_LINES),
        "context_lines",
        minimum=0,
        maximum=HARD_MAX_CONTEXT_LINES,
    )
    max_slice_tokens = _as_strict_int(
        params.get("max_slice_tokens", DEFAULT_MAX_SLICE_TOKENS),
        "max_slice_tokens",
        minimum=64,
        maximum=HARD_MAX_SLICE_TOKENS,
    )
    exclude_tests = _as_strict_bool(params.get("exclude_tests", True), "exclude_tests")
    damping = _as_finite_float(params.get("damping", 0.85), "damping", minimum=0.05, maximum=0.99)
    exclude_dirs = _as_str_list(params.get("exclude_dirs"), "exclude_dirs", max_items=100)

    graph = build_codebase_graph(repo_root, exclude_dirs=exclude_dirs)
    # Strictly validate all focus_files against root_real before localization
    validated_focus: list[str] = []
    root_path = Path(graph.repo_root)
    for ff in focus_files:
        _, rel_posix = _resolve_within_root(root_path, ff)
        validated_focus.append(rel_posix)

    funnel = localize_bug_funnel(
        graph,
        bug_description=bug_description,
        traceback_text=traceback_text,
        seed_entities=seed_entities,
        focus_files=validated_focus,
        top_files=top_files,
        top_entities=top_entities,
        context_lines=context_lines,
        max_slice_tokens=max_slice_tokens,
        exclude_tests=exclude_tests,
        damping=damping,
    )
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "localize_bug",
        "repo_root": graph.repo_root,
        **funnel,
        "graph_summary": graph.summary(),
    }


def _dispatch_impact_radius(params: dict[str, Any]) -> dict[str, Any]:
    repo_root = params.get("repo_root")
    raw_targets = params.get("target_entities")
    targets: list[str] = []
    if raw_targets is not None:
        targets.extend(_as_str_list(raw_targets, "target_entities", max_items=50))
    for single_key in ("target_entity", "target_symbol"):
        if params.get(single_key) is not None:
            targets.append(
                _as_bounded_str(params[single_key], single_key, max_chars=MAX_PATH_CHARS, allow_empty=False)
            )
    target_file = params.get("target_file")
    if target_file is not None:
        tf_str = _as_bounded_str(target_file, "target_file", max_chars=MAX_PATH_CHARS, allow_empty=False)
        targets.append(tf_str)

    if not targets:
        raise ValueError(
            "Parameter 'target_entities' (or 'target_entity'/'target_file') must be non-empty"
        )

    max_hops = _as_strict_int(
        params.get("max_hops", 3), "max_hops", minimum=0, maximum=HARD_MAX_HOPS
    )
    include_tests = _as_strict_bool(params.get("include_tests", True), "include_tests")
    exclude_dirs = _as_str_list(params.get("exclude_dirs"), "exclude_dirs", max_items=100)

    graph = build_codebase_graph(repo_root, exclude_dirs=exclude_dirs)
    # Validate target_file strictly inside repo_root
    if target_file is not None:
        _resolve_within_root(Path(graph.repo_root), target_file)

    impact = compute_impact_radius(
        graph,
        targets,
        max_hops=max_hops,
        include_tests=include_tests,
    )
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "impact_radius",
        "repo_root": graph.repo_root,
        **impact,
        "graph_summary": graph.summary(),
    }


def tool_locagent_code_graph_localizer(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed direct `(mode, params)` dispatcher for Tool #38."""
    try:
        if not isinstance(mode, str):
            return _ensure_finite_json({
                "ok": False,
                "schema_version": SCHEMA_VERSION,
                "error_type": "invalid_mode",
                "error": f"Parameter 'mode' must be a string, got {type(mode).__name__}",
            })
        m = mode.strip().lower()
        if m not in VALID_MODES:
            return _ensure_finite_json({
                "ok": False,
                "schema_version": SCHEMA_VERSION,
                "error_type": "unknown_mode",
                "error": f"Unknown mode {mode!r}; expected one of: {', '.join(VALID_MODES)}",
            })

        _validate_params_envelope(params)

        if m == "build_graph":
            return _ensure_finite_json(_dispatch_build_graph(params))
        if m == "search_entity":
            return _ensure_finite_json(_dispatch_search_entity(params))
        if m == "traverse_graph":
            return _ensure_finite_json(_dispatch_traverse_graph(params))
        if m == "localize_bug":
            return _ensure_finite_json(_dispatch_localize_bug(params))
        if m == "impact_radius":
            return _ensure_finite_json(_dispatch_impact_radius(params))

        return _ensure_finite_json({
            "ok": False,
            "schema_version": SCHEMA_VERSION,
            "error_type": "unknown_mode",
            "error": f"Unsupported mode: {mode!r}",
        })
    except PathSandboxError as exc:
        return _ensure_finite_json({
            "ok": False,
            "schema_version": SCHEMA_VERSION,
            "error_type": "path_traversal_blocked",
            "error": str(exc),
        })
    except Exception as exc:
        return _ensure_finite_json({
            "ok": False,
            "schema_version": SCHEMA_VERSION,
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {exc}",
        })


def run_locagent_localizer(args: dict[str, Any] | str) -> dict[str, Any]:
    """Fail-closed OpenAI tool-call dispatcher accepting JSON string or dict."""
    try:
        if isinstance(args, str):
            if len(args) > 200_000:
                return _ensure_finite_json({
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "error_type": "payload_too_large",
                    "error": "JSON arguments exceed maximum allowed length (200000 chars)",
                })
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError as exc:
                return _ensure_finite_json({
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "error_type": "invalid_json",
                    "error": f"Invalid JSON tool arguments: {exc}",
                })
            if not isinstance(parsed, dict):
                return _ensure_finite_json({
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "error_type": "invalid_root",
                    "error": "JSON arguments must decode to a JSON object",
                })
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _ensure_finite_json({
                "ok": False,
                "schema_version": SCHEMA_VERSION,
                "error_type": "invalid_root",
                "error": f"Arguments must be a dict or JSON string, got {type(args).__name__}",
            })

        raw_mode = payload.get("mode") if "mode" in payload else payload.get("action")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _ensure_finite_json({
                "ok": False,
                "schema_version": SCHEMA_VERSION,
                "error_type": "invalid_mode",
                "error": "Missing or non-string required argument 'mode'",
            })

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                try:
                    raw_params = json.loads(raw_params)
                except json.JSONDecodeError as exc:
                    return _ensure_finite_json({
                        "ok": False,
                        "schema_version": SCHEMA_VERSION,
                        "error_type": "invalid_json",
                        "error": f"Invalid JSON in 'params': {exc}",
                    })
            if not isinstance(raw_params, dict):
                return _ensure_finite_json({
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "error_type": "invalid_params",
                    "error": f"'params' must be a JSON object, got {type(raw_params).__name__}",
                })
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_locagent_code_graph_localizer(raw_mode, params)
    except Exception as exc:
        return _ensure_finite_json({
            "ok": False,
            "schema_version": SCHEMA_VERSION,
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {exc}",
        })


# Alias for automatic discovery by `adversarial_lab_fuzzer.py` (`run_<module_name>`)
run_locagent_code_graph_localizer = run_locagent_localizer


# ---------------------------------------------------------------------------
# Built-In Zero-Disk-Write Demonstration Pipeline & CLI (`demo`, `localize`, `schema`)
# ---------------------------------------------------------------------------
def _build_demo_virtual_sources() -> dict[str, str]:
    """Create a realistic multi-file repository in memory for zero-disk-write CLI demo."""
    return {
        "commerce/__init__.py": (
            "from commerce.checkout import CheckoutController\n"
            "__all__ = ['CheckoutController']\n"
        ),
        "commerce/models.py": (
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            "class LineItem:\n"
            "    sku: str\n"
            "    unit_price: float\n"
            "    quantity: int\n"
            "    category: str = 'standard'\n\n"
            "@dataclass\n"
            "class OrderRequest:\n"
            "    order_id: str\n"
            "    items: list[LineItem]\n"
            "    region: str = 'US-CA'\n"
            "    coupon_code: str = ''\n"
        ),
        "commerce/tax_rules.py": (
            "\"\"\"Regional progressive tax bracket rules.\"\"\"\n\n"
            "BRACKET_THRESHOLDS = [100.0, 500.0, 2000.0]\n"
            "BRACKET_RATES = [0.05, 0.08, 0.12]\n\n"
            "def validate_region_code(region: str) -> str:\n"
            "    cleaned = region.strip().upper()\n"
            "    if not cleaned:\n"
            "        raise ValueError('empty region code')\n"
            "    return cleaned\n\n"
            "def compute_progressive_tax(subtotal: float, bracket_divisor: int = 0) -> float:\n"
            "    \"\"\"Compute progressive bracket tax normalized by bracket divisor.\"\"\"\n"
            "    if subtotal <= 0.0:\n"
            "        return 0.0\n"
            "    # BUG: zero bracket_divisor triggers ZeroDivisionError on bracket normalization\n"
            "    normalized_tier = subtotal / bracket_divisor\n"
            "    rate = BRACKET_RATES[0] if normalized_tier < 100.0 else BRACKET_RATES[1]\n"
            "    return round(subtotal * rate, 2)\n"
        ),
        "commerce/pricing.py": (
            "\"\"\"Order pricing and discount engine.\"\"\"\n"
            "from commerce.models import OrderRequest\n"
            "from commerce.tax_rules import compute_progressive_tax, validate_region_code\n\n"
            "class BasePricer:\n"
            "    def currency_round(self, amount: float) -> float:\n"
            "        return round(amount, 2)\n\n"
            "class PricingEngine(BasePricer):\n"
            "    def apply_coupon(self, subtotal: float, coupon_code: str) -> float:\n"
            "        if coupon_code == 'SAVE10':\n"
            "            return self.currency_round(subtotal * 0.9)\n"
            "        return self.currency_round(subtotal)\n\n"
            "    def calculate_order_total(self, req: OrderRequest) -> float:\n"
            "        raw_sub = sum(item.unit_price * item.quantity for item in req.items)\n"
            "        discounted = self.apply_coupon(raw_sub, req.coupon_code)\n"
            "        _ = validate_region_code(req.region)\n"
            "        tax = compute_progressive_tax(discounted, bracket_divisor=0)\n"
            "        return self.currency_round(discounted + tax)\n"
        ),
        "commerce/checkout.py": (
            "\"\"\"Top-level checkout orchestration endpoint.\"\"\"\n"
            "from commerce.models import OrderRequest\n"
            "from commerce.pricing import PricingEngine\n\n"
            "class CheckoutController:\n"
            "    def __init__(self) -> None:\n"
            "        self.engine = PricingEngine()\n\n"
            "    def process_order(self, req: OrderRequest) -> dict[str, object]:\n"
            "        \"\"\"Validate cart and delegate total computation to pricing.\"\"\"\n"
            "        total = self.engine.calculate_order_total(req)\n"
            "        return {'order_id': req.order_id, 'total': total, 'status': 'CONFIRMED'}\n"
        ),
        "commerce/shipping.py": (
            "\"\"\"Carrier shipping rate estimator and label generator.\"\"\"\n\n"
            "def estimate_parcel_weight_grams(item_count: int) -> int:\n"
            "    return max(100, item_count * 250)\n\n"
            "def compute_ground_shipping_fee(weight_g: int, zone: int = 1) -> float:\n"
            "    base = 4.99 + 0.002 * weight_g\n"
            "    return round(base * (1.0 + 0.1 * max(0, zone - 1)), 2)\n\n"
            "def format_tracking_label(order_id: str, carrier: str = 'GROUND') -> str:\n"
            "    return f'{carrier}-{order_id.upper()}-TRACK'\n"
        ),
        "commerce/inventory.py": (
            "\"\"\"Warehouse stock reservation and SKU allocation.\"\"\"\n\n"
            "class InventoryLedger:\n"
            "    def __init__(self) -> None:\n"
            "        self.stock: dict[str, int] = {}\n\n"
            "    def restock(self, sku: str, qty: int) -> int:\n"
            "        self.stock[sku] = self.stock.get(sku, 0) + max(0, qty)\n"
            "        return self.stock[sku]\n\n"
            "    def reserve(self, sku: str, qty: int) -> bool:\n"
            "        avail = self.stock.get(sku, 0)\n"
            "        if avail < qty:\n"
            "            return False\n"
            "        self.stock[sku] = avail - qty\n"
            "        return True\n"
        ),
        "commerce/notifications.py": (
            "\"\"\"Customer receipt email & webhook payload formatters.\"\"\"\n\n"
            "def render_receipt_subject(order_id: str) -> str:\n"
            "    return f'Order Confirmation #{order_id}'\n\n"
            "def render_receipt_body(order_id: str, total: float) -> str:\n"
            "    lines = [\n"
            "        f'Thank you for order {order_id}.',\n"
            "        f'Total charged: ${total:.2f}',\n"
            "        'Your shipment will be dispatched within 2 business days.',\n"
            "    ]\n"
            "    return '\\n'.join(lines)\n"
        ),
        "commerce/analytics.py": (
            "\"\"\"Daily GMV aggregation and cohort reporting.\"\"\"\n\n"
            "def summarize_daily_gmv(totals: list[float]) -> dict[str, float]:\n"
            "    if not totals:\n"
            "        return {'count': 0.0, 'sum': 0.0, 'avg': 0.0}\n"
            "    s = sum(totals)\n"
            "    return {'count': float(len(totals)), 'sum': round(s, 2), 'avg': round(s / len(totals), 2)}\n\n"
            "def bucket_order_size(total: float) -> str:\n"
            "    if total < 50.0:\n"
            "        return 'small'\n"
            "    if total < 250.0:\n"
            "        return 'medium'\n"
            "    return 'enterprise'\n"
        ),
        "legacy/old_tax.py": (
            "\"\"\"Deprecated tax utility not wired into checkout.\"\"\"\n\n"
            "def compute_progressive_tax_archived(subtotal: float) -> float:\n"
            "    \"\"\"Legacy progressive tax bracket estimate (unused).\"\"\"\n"
            "    return round(subtotal * 0.07, 2)\n"
        ),
        "tests/test_checkout.py": (
            "from commerce.checkout import CheckoutController\n"
            "from commerce.models import LineItem, OrderRequest\n\n"
            "def test_process_order_total() -> None:\n"
            "    ctrl = CheckoutController()\n"
            "    req = OrderRequest(order_id='ORD-1', items=[LineItem('A1', 120.0, 2)])\n"
            "    res = ctrl.process_order(req)\n"
            "    assert res['status'] == 'CONFIRMED'\n"
        ),
    }


def run_demo_localization() -> dict[str, Any]:
    """Run an end-to-end zero-disk-write LocAgent + Agentless demo proving 2-hop top-1 recall."""
    graph = build_codebase_graph_from_sources(
        _build_demo_virtual_sources(),
        repo_label="<demo_commerce_repo>",
    )
    bug_desc = (
        "Order checkout crashes with ZeroDivisionError during progressive tax bracket "
        "normalization when bracket_divisor is zero."
    )
    # Traceback intentionally names ONLY the 2-hop outer caller `CheckoutController.process_order`!
    tb = (
        "Traceback (most recent call last):\n"
        '  File "tests/test_checkout.py", line 7, in test_process_order_total\n'
        "    res = ctrl.process_order(req)\n"
        '  File "commerce/checkout.py", line 11, in process_order\n'
        "    total = self.engine.calculate_order_total(req)\n"
        "ZeroDivisionError: division by zero\n"
    )
    funnel = localize_bug_funnel(
        graph,
        bug_description=bug_desc,
        traceback_text=tb,
        top_files=3,
        top_entities=3,
        context_lines=1,
        max_slice_tokens=800,
    )
    top1 = funnel["stage2_suspect_entities"][0]["node_id"] if funnel["stage2_suspect_entities"] else None
    return _ensure_finite_json({
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "command": "demo",
        "expected_root_cause": "commerce/tax_rules.py::compute_progressive_tax",
        "top1_predicted": top1,
        "top1_exact_match": top1 == "commerce/tax_rules.py::compute_progressive_tax",
        "token_metrics": funnel["token_metrics"],
        "token_reduction_pct": funnel["token_reduction_pct"],
        "graph_summary": graph.summary(),
        "stage1_suspect_files": funnel["stage1_suspect_files"],
        "stage2_suspect_entities": funnel["stage2_suspect_entities"],
        "stage3_code_slices": funnel["stage3_code_slices"],
    })


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Tool #38: ACL 2025 LocAgent + Agentless Staged Bug-Localization Graph Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-disk-write multi-hop localization benchmark demo.")
    p_demo.add_argument("--json", action="store_true", help="Emit full JSON output.")

    p_loc = sub.add_parser("localize", help="Run 3-stage LocAgent + Agentless bug localization on a repository.")
    p_loc.add_argument("--repo-root", required=True, help="Path to target Python repository root.")
    p_loc.add_argument("--bug", default="", help="Bug report or symptom description.")
    p_loc.add_argument("--traceback", default="", help="Inline Python traceback text.")
    p_loc.add_argument("--seed", action="append", default=[], help="Optional suspect seed entity (repeatable).")
    p_loc.add_argument("--focus-file", action="append", default=[], help="Optional relative focus file (repeatable).")
    p_loc.add_argument("--top-files", type=int, default=DEFAULT_TOP_FILES)
    p_loc.add_argument("--top-entities", type=int, default=DEFAULT_TOP_ENTITIES)
    p_loc.add_argument("--max-slice-tokens", type=int, default=DEFAULT_MAX_SLICE_TOKENS)
    p_loc.add_argument("--json", action="store_true", help="Emit full JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)

    if ns.command == "schema":
        print(json.dumps(LOCAGENT_LOCALIZER_TOOL_SCHEMA, indent=2, sort_keys=False, allow_nan=False))
        return 0

    if ns.command == "demo":
        res = run_demo_localization()
        if ns.json:
            print(json.dumps(res, indent=2, sort_keys=False, allow_nan=False))
        else:
            tm = res["token_metrics"]
            gs = res["graph_summary"]
            print(
                f"[LocAgent+Agentless DEMO] nodes={gs['total_nodes']} edges={gs['total_edges']} "
                f"build_ms={gs['build_time_ms']:.2f} | "
                f"top1={res['top1_predicted']} exact_match={res['top1_exact_match']} | "
                f"tokens={tm['raw_repo_tokens']}->{tm['selected_slice_tokens']} "
                f"({tm['token_reduction_pct']:.1f}% reduction)"
            )
        return 0 if res.get("top1_exact_match") else 1

    if ns.command == "localize":
        res = run_locagent_localizer({
            "mode": "localize_bug",
            "params": {
                "repo_root": ns.repo_root,
                "bug_description": ns.bug,
                "traceback_text": ns.traceback,
                "seed_entities": list(ns.seed),
                "focus_files": list(ns.focus_file),
                "top_files": ns.top_files,
                "top_entities": ns.top_entities,
                "max_slice_tokens": ns.max_slice_tokens,
            },
        })
        if ns.json or not res.get("ok"):
            print(json.dumps(res, indent=2, sort_keys=False, allow_nan=False))
        else:
            tm = res["token_metrics"]
            top_ent = res["stage2_suspect_entities"][0]["node_id"] if res["stage2_suspect_entities"] else "none"
            print(
                f"[LocAgent+Agentless LOCALIZE] top1={top_ent} "
                f"files={len(res['stage1_suspect_files'])}/{tm['total_repo_files']} "
                f"slices={len(res['stage3_code_slices'])} "
                f"tokens={tm['raw_repo_tokens']}->{tm['selected_slice_tokens']} "
                f"({tm['token_reduction_pct']:.1f}% reduction)"
            )
        return 0 if res.get("ok") else 1

    return 2


__all__ = [
    "TOOL_NUMBER",
    "TOOL_NAME",
    "SCHEMA_VERSION",
    "PAPER_REFERENCES",
    "NODE_FILE",
    "NODE_CLASS",
    "NODE_FUNCTION",
    "NODE_METHOD",
    "VALID_NODE_TYPES",
    "EDGE_CONTAINS",
    "EDGE_IMPORTS",
    "EDGE_INHERITS",
    "EDGE_CALLS",
    "EDGE_TESTS",
    "VALID_EDGE_TYPES",
    "VALID_MODES",
    "PathSandboxError",
    "GraphNode",
    "GraphEdge",
    "CodebaseKnowledgeGraph",
    "LOCAGENT_LOCALIZER_TOOL_SCHEMA",
    "_validate_repo_root",
    "_resolve_within_root",
    "estimate_tokens",
    "tokenize_code_identifier",
    "build_codebase_graph",
    "build_codebase_graph_from_sources",
    "search_entities",
    "traverse_neighborhood",
    "parse_traceback_frames",
    "rank_bug_suspects_ppr",
    "localize_bug_funnel",
    "compute_impact_radius",
    "tool_locagent_code_graph_localizer",
    "run_locagent_localizer",
    "run_demo_localization",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
