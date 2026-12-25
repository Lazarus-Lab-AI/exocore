#!/usr/bin/env python3
"""Repository AST Call-Graph, Token-Budgeted PageRank Repo Map & Atomic Multi-File Patch Verifier.

Tool #17 for the ExoCore Deterministic Verification Suite (pure Python standard library, zero external deps).

Provides three deterministic, security-hardened software-engineering primitives:
  1. `build_repo_map`:
       Aider-style token-budgeted repository map. Recursively parses Python files via `ast`
       (skipping `.git`, `.venv`, `__pycache__`, `node_modules`, etc.), extracts exact modules,
       classes, methods, functions, reconstructed signatures, imports, line ranges, and
       call/inheritance/reference edges, runs deterministic personalized power-iteration PageRank
       (supporting `focus_files` and `query_symbols` boosts), and packs a compact repo map
       strictly bounded by `max_chars`.
  2. `impact_and_health`:
       Exact reverse-dependency blast-radius analyzer (`callers`, `affected_files`,
       `affected_tests`) up to `max_hops` for any symbol or file target, combined with iterative
       Tarjan Strongly Connected Components circular-import detection (`sccs` of size >= 2,
       distinguishing runtime cycles from `TYPE_CHECKING`-guarded imports) and unresolved
       intra-repo import diagnostics.
  3. `atomic_patch_and_verify`:
       Transactional multi-file search-and-replace patch engine with strict `repo_root` path
       sandboxing (`.resolve().is_relative_to(repo_root)`), full pre-validation before writing
       a single byte, raw-byte + SHA-256 snapshotting, isolated `python3 -m py_compile` +
       optional `verify_cmd` subprocess verification with timeout, bit-exact SHA-256-verified
       rollback on any failure (or `dry_run=True`), and SHA-256-sealed patch receipts on commit.

Exports:
  - `REPO_GRAPH_PATCH_TOOL_SCHEMA`: OpenAI function-calling schema.
  - `tool_repo_graph_and_patch_engine(mode, params)`: Direct mode/params dispatcher.
  - `run_repo_graph_and_patch_engine(args)`: Safe OpenAI tool-call JSON/dict dispatcher.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "exocore.repo_graph_and_patch_engine.v1"

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".eggs",
    "dist",
    "build",
    ".idea",
    ".vscode",
    "site-packages",
})

_MAX_TRACEBACK_CHARS = 24_000
_STDLIB_MODULES: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
REPO_GRAPH_PATCH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "repo_graph_and_patch_engine",
        "description": (
            "Pure-stdlib Repository AST Call-Graph, Aider-style Token-Budgeted PageRank Repo Map, "
            "Blast-Radius & Circular-Import Health Analyzer, and Transactional Atomic Multi-File "
            "Patch Verifier with bit-exact SHA-256 rollback. "
            "Modes: "
            "`build_repo_map` (recursively parse Python repo with `ast`, build cross-file dependency "
            "& symbol call graph, run deterministic power-iteration PageRank with optional "
            "`focus_files` / `query_symbols` boost, and emit compact `repo_map` capped at `max_chars`), "
            "`impact_and_health` (exact reverse-dependency blast radius `callers`, `affected_files`, "
            "`affected_tests` up to `max_hops`, plus iterative Tarjan SCC circular-import detection "
            "and unresolved intra-repo import diagnostics), "
            "`atomic_patch_and_verify` (path-sandboxed multi-file search/replace with pre-validation, "
            "isolated `py_compile` + `verify_cmd` test gate, bit-exact SHA-256 rollback on failure "
            "or `dry_run=True`, and SHA-256-sealed receipt on pass)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "build_repo_map",
                        "impact_and_health",
                        "atomic_patch_and_verify",
                    ],
                    "description": "Operation mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific parameters.",
                    "properties": {
                        "repo_root": {
                            "type": "string",
                            "description": "Absolute or relative path to the target Python repository root.",
                        },
                        "max_chars": {
                            "type": "integer",
                            "description": "(build_repo_map) Strict maximum character budget for `repo_map` (default 8000).",
                        },
                        "focus_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(build_repo_map) Relative file paths to personalize/boost in PageRank.",
                        },
                        "query_symbols": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(build_repo_map) Symbol names or qualified names to personalize/boost in PageRank.",
                        },
                        "top_k_symbols": {
                            "type": "integer",
                            "description": "(build_repo_map) Number of top-ranked symbols to include in `ranked_symbols` (default 50).",
                        },
                        "exclude_dirs": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Additional directory names to skip while scanning.",
                        },
                        "target_symbol": {
                            "type": "string",
                            "description": "(impact_and_health) Symbol name, qualname, module.qualname, or file::qualname to analyze.",
                        },
                        "target_file": {
                            "type": "string",
                            "description": "(impact_and_health) Relative file path inside `repo_root` to analyze.",
                        },
                        "targets": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "(impact_and_health) Optional list of multiple symbol/file targets.",
                        },
                        "max_hops": {
                            "type": "integer",
                            "description": "(impact_and_health) Maximum reverse-dependency traversal depth (default 5).",
                        },
                        "patches": {
                            "type": "array",
                            "description": "(atomic_patch_and_verify) List of structured multi-file search-and-replace patches.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "search": {"type": "string"},
                                    "replace": {"type": "string"},
                                    "expected_count": {"type": "integer"},
                                    "edits": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "search": {"type": "string"},
                                                "replace": {"type": "string"},
                                                "expected_count": {"type": "integer"},
                                            },
                                            "required": ["search", "replace"],
                                        },
                                    },
                                },
                                "required": ["path"],
                            },
                        },
                        "verify_cmd": {
                            "description": "(atomic_patch_and_verify) Verification command (argv list or command string, e.g. ['pytest', '-q']).",
                            "oneOf": [
                                {"type": "array", "items": {"type": "string"}},
                                {"type": "string"},
                            ],
                        },
                        "timeout_sec": {
                            "type": "number",
                            "description": "(atomic_patch_and_verify) Subprocess timeout in seconds (default 30.0).",
                        },
                        "dry_run": {
                            "type": "boolean",
                            "description": "(atomic_patch_and_verify) If true, verify patches then always roll back bit-for-bit.",
                        },
                        "compile_check": {
                            "type": "boolean",
                            "description": "(atomic_patch_and_verify) Run `python3 -m py_compile` on touched `.py` files (default true).",
                        },
                    },
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Security & Path Sandboxing Helpers
# ---------------------------------------------------------------------------
class PathSandboxError(ValueError):
    """Raised when a candidate path attempts to escape `repo_root`."""


def _validate_repo_root(raw_root: Any) -> Path:
    if not isinstance(raw_root, (str, Path)) or not str(raw_root).strip():
        raise ValueError("Parameter 'repo_root' must be a non-empty directory path")
    raw_str = str(raw_root)
    if "\x00" in raw_str:
        raise PathSandboxError("Null byte not allowed in 'repo_root'")
    p = Path(raw_str)
    if not p.exists():
        raise ValueError(f"Repository root does not exist: {raw_str}")
    if not p.is_dir():
        raise ValueError(f"Repository root is not a directory: {raw_str}")
    return p.resolve(strict=True)


def _resolve_within_root(
    root_real: Path,
    raw_path: Any,
    *,
    allow_root_itself: bool = False,
) -> tuple[Path, str]:
    """Resolve `raw_path` and strictly enforce containment inside `root_real`.

    Catches lexical traversal (`../outside.py`), absolute paths outside `repo_root`,
    NUL bytes, and symlinks pointing outside `repo_root` before any file I/O occurs.
    """
    if not isinstance(raw_path, (str, Path)):
        raise PathSandboxError("File path must be a string")
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise PathSandboxError("File path must be non-empty")
    if "\x00" in raw_str:
        raise PathSandboxError(f"Null byte not allowed in path: {raw_str!r}")

    candidate_input = Path(raw_str)
    candidate = candidate_input if candidate_input.is_absolute() else (root_real / candidate_input)

    # Check lexical normalization first so even nonexistent traversal paths are blocked cleanly
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise PathSandboxError(f"Cannot resolve path '{raw_str}': {exc}") from exc

    if not resolved.is_relative_to(root_real):
        raise PathSandboxError(
            f"Path traversal blocked: '{raw_str}' resolves outside repo_root '{root_real}'"
        )

    # Also verify no intermediate symlink component escapes root_real
    rel = resolved.relative_to(root_real)
    if not candidate_input.is_absolute():
        check_path = root_real
        for part in candidate_input.parts:
            if part in ("", "."):
                continue
            check_path = check_path / part
            if check_path.is_symlink():
                link_target = check_path.resolve(strict=False)
                if not link_target.is_relative_to(root_real):
                    raise PathSandboxError(
                        f"Symlink traversal blocked: '{raw_str}' traverses symlink outside repo_root"
                    )
    else:
        # Walk components under root_real to detect symlink escapes on absolute paths too
        check_path = root_real
        for part in rel.parts:
            check_path = check_path / part
            if check_path.is_symlink():
                link_target = check_path.resolve(strict=False)
                if not link_target.is_relative_to(root_real):
                    raise PathSandboxError(
                        f"Symlink traversal blocked: '{raw_str}' traverses symlink outside repo_root"
                    )

    if not allow_root_itself and resolved == root_real:
        raise PathSandboxError(f"Path '{raw_str}' resolves to repo_root directory itself, not a file")

    return resolved, rel.as_posix()


def _as_strict_int(val: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        out = val
    elif isinstance(val, str) and val.strip():
        out = int(val.strip(), 10)
    elif isinstance(val, float) and val.is_integer() and math.isfinite(val):
        out = int(val)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"Parameter '{name}' must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"Parameter '{name}' must be <= {maximum}, got {out}")
    return out


def _as_finite_float(val: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"Parameter '{name}' must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"Parameter '{name}' must be <= {maximum}, got {out}")
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _truncate_output(text: str, limit: int = _MAX_TRACEBACK_CHARS) -> str:
    if len(text) <= limit:
        return text
    head_len = limit // 2 - 40
    tail_len = limit - head_len - 80
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [{omitted} chars truncated] ...\n{text[-tail_len:]}"


def _is_test_file(rel_posix: str) -> bool:
    parts = Path(rel_posix).parts
    fname = parts[-1] if parts else rel_posix
    if fname == "conftest.py":
        return True
    if fname.startswith("test_") or fname.endswith("_test.py"):
        return True
    if any(p in ("tests", "test") for p in parts[:-1]):
        return True
    return False


# ---------------------------------------------------------------------------
# AST Repository Indexer & Call-Graph Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ImportRecord:
    file: str
    lineno: int
    kind: str  # "import" | "from"
    module: str  # raw module text (may be empty for `from . import x`)
    level: int  # 0 for absolute, >=1 for relative
    names: tuple[tuple[str, str], ...]  # ((orig_name, local_alias), ...)
    type_checking_only: bool
    stmt: str


@dataclass(frozen=True)
class RawReference:
    caller_id: str  # symbol_id or f"{file}::<module>"
    caller_file: str
    lineno: int
    ref_kind: str  # "call" | "attr_call" | "inherit" | "decorator" | "name_ref"
    chain: tuple[str, ...]  # e.g. ("foo",) or ("self", "bar") or ("mod", "func")
    local_type_hint: str | None = None  # resolved local var type name if inferred
    enclosing_class_id: str | None = None


@dataclass
class SymbolInfo:
    symbol_id: str  # f"{file}::{qualname}"
    file: str
    module: str
    name: str
    qualname: str
    full_name: str  # f"{module}.{qualname}"
    kind: str  # "class" | "function" | "method"
    signature: str
    lineno: int
    end_lineno: int
    parent_class_id: str | None = None
    bases: list[str] = field(default_factory=list)
    decorators: list[str] = field(default_factory=list)


@dataclass
class FileInfo:
    file: str  # relative POSIX path
    abs_path: Path
    module: str  # canonical dotted module name
    package_parts: tuple[str, ...]
    is_package_init: bool
    line_count: int
    imports: list[ImportRecord] = field(default_factory=list)
    symbols: list[SymbolInfo] = field(default_factory=list)
    top_level_exports: set[str] = field(default_factory=set)
    has_dynamic_exports: bool = False
    raw_references: list[RawReference] = field(default_factory=list)
    # Local import bindings: local_name -> ("module", target_file) | ("symbol_hint", target_file, imported_name)
    import_bindings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Resolved dotted import prefix bindings for `import a.b.c` (no alias): "a.b.c" -> target_file
    dotted_module_bindings: dict[str, str] = field(default_factory=dict)
    # Class attribute types inferred in __init__ or class body: class_symbol_id -> {attr_name: type_expr}
    class_attr_types: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class RepoGraph:
    repo_root: Path
    files: dict[str, FileInfo]
    module_to_file: dict[str, str]
    alias_module_to_file: dict[str, str]
    repo_root_packages: set[str]
    symbols: dict[str, SymbolInfo]
    symbols_by_name: dict[str, list[str]]
    symbols_by_qualname: dict[str, list[str]]
    symbols_by_full_name: dict[str, str]
    parse_errors: list[dict[str, Any]]
    # File-level import graph (file -> set of imported files)
    runtime_import_edges: dict[str, list[dict[str, Any]]]
    type_checking_import_edges: dict[str, list[dict[str, Any]]]
    unresolved_imports: list[dict[str, Any]]
    # Resolved symbol call/reference edges: caller_id -> {callee_id: weight}
    symbol_edges: dict[str, dict[str, float]]
    symbol_edge_kinds: dict[tuple[str, str], set[str]]
    # Reverse symbol edges: callee_id -> set of caller_ids
    reverse_symbol_edges: dict[str, set[str]]
    # File-level dependency graph (imports + cross-file symbol calls)
    file_deps: dict[str, set[str]]
    reverse_file_deps: dict[str, set[str]]


# ---------------------------------------------------------------------------
# AST Extraction Visitor
# ---------------------------------------------------------------------------
def _expr_to_chain(node: ast.AST) -> tuple[str, ...] | None:
    """Convert Name / Attribute / super() expression into a dotted tuple."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return tuple(parts)
    if (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Name)
        and cur.func.id == "super"
    ):
        parts.append("super()")
        parts.reverse()
        return tuple(parts)
    return None


def _annotation_type_name(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        chain = _expr_to_chain(node)
        return ".".join(chain) if chain else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        # Forward reference like `client: "HttpClient"`
        txt = node.value.strip()
        if txt and all(ch.isalnum() or ch in ("_", ".") for ch in txt):
            return txt
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        # Handle `MyClass | None`
        left = _annotation_type_name(node.left)
        right = _annotation_type_name(node.right)
        if left and left != "None":
            return left
        if right and right != "None":
            return right
    if isinstance(node, ast.Subscript):
        # Handle `Optional[MyClass]`
        base = _annotation_type_name(node.value)
        if base in ("Optional", "typing.Optional"):
            return _annotation_type_name(node.slice)
    return None


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


def _format_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    try:
        args_str = ast.unparse(node.args)
    except Exception:
        args_str = "..."
    ret_str = ""
    if node.returns is not None:
        try:
            ret_str = f" -> {ast.unparse(node.returns)}"
        except Exception:
            ret_str = " -> ..."
    return f"{prefix} {node.name}({args_str}){ret_str}"


def _format_class_signature(node: ast.ClassDef) -> tuple[str, list[str]]:
    bases: list[str] = []
    for base in node.bases:
        try:
            bases.append(ast.unparse(base))
        except Exception:
            bases.append("...")
    if bases:
        return f"class {node.name}({', '.join(bases)}):", bases
    return f"class {node.name}:", bases


def _format_import_stmt(node: ast.Import | ast.ImportFrom) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<import>"


class _ModuleASTExtractor(ast.NodeVisitor):
    """Single-pass AST extractor capturing symbols, imports, local type hints, and references."""

    def __init__(self, file_info: FileInfo) -> None:
        self.file_info = file_info
        self.module_caller_id = f"{file_info.file}::<module>"
        self._class_stack: list[SymbolInfo] = []
        self._func_stack: list[str] = []
        self._local_types_stack: list[dict[str, str]] = [{}]
        self._in_type_checking = False
        self._func_nesting_depth = 0

    @property
    def _current_caller(self) -> str:
        if self._func_stack:
            return self._func_stack[-1]
        if self._class_stack:
            return self._class_stack[-1].symbol_id
        return self.module_caller_id

    @property
    def _current_class_id(self) -> str | None:
        return self._class_stack[-1].symbol_id if self._class_stack else None

    def _lookup_local_type(self, var_name: str) -> str | None:
        for env in reversed(self._local_types_stack):
            if var_name in env:
                return env[var_name]
        return None

    def _record_local_type(self, var_name: str, type_name: str | None) -> None:
        if type_name and var_name:
            self._local_types_stack[-1][var_name] = type_name

    def _extract_stmt_list(self, stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            self.visit(stmt)

    def visit_Module(self, node: ast.Module) -> None:
        # Collect module-level exported names (assignments, defs, classes)
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.file_info.top_level_exports.add(stmt.name)
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__getattr__":
                    self.file_info.has_dynamic_exports = True
            elif isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    for name in _extract_assigned_names(tgt):
                        self.file_info.top_level_exports.add(name)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                self.file_info.top_level_exports.add(stmt.target.id)
        self._extract_stmt_list(node.body)

    def visit_If(self, node: ast.If) -> None:
        if _is_type_checking_guard(node.test):
            prev = self._in_type_checking
            self._in_type_checking = True
            self._extract_stmt_list(node.body)
            self._in_type_checking = prev
            self._extract_stmt_list(node.orelse)
            return
        self.visit(node.test)
        self._extract_stmt_list(node.body)
        self._extract_stmt_list(node.orelse)

    def visit_Import(self, node: ast.Import) -> None:
        names = tuple((alias.name, alias.asname or alias.name.split(".")[0]) for alias in node.names)
        self.file_info.imports.append(
            ImportRecord(
                file=self.file_info.file,
                lineno=node.lineno,
                kind="import",
                module="",
                level=0,
                names=names,
                type_checking_only=self._in_type_checking,
                stmt=_format_import_stmt(node),
            )
        )
        if not self._class_stack and not self._func_stack:
            for orig, local in names:
                self.file_info.top_level_exports.add(local)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        names = tuple((alias.name, alias.asname or alias.name) for alias in node.names)
        self.file_info.imports.append(
            ImportRecord(
                file=self.file_info.file,
                lineno=node.lineno,
                kind="from",
                module=mod,
                level=node.level,
                names=names,
                type_checking_only=self._in_type_checking,
                stmt=_format_import_stmt(node),
            )
        )
        if not self._class_stack and not self._func_stack:
            for orig, local in names:
                if orig == "*":
                    self.file_info.has_dynamic_exports = True
                else:
                    self.file_info.top_level_exports.add(local)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent_cls = self._class_stack[-1] if self._class_stack else None
        if self._func_nesting_depth == 0:
            qualname = f"{parent_cls.qualname}.{node.name}" if parent_cls else node.name
            sym_id = f"{self.file_info.file}::{qualname}"
            sig, bases = _format_class_signature(node)
            decorators = []
            for dec in node.decorator_list:
                try:
                    decorators.append(ast.unparse(dec))
                except Exception:
                    decorators.append("...")
            sym = SymbolInfo(
                symbol_id=sym_id,
                file=self.file_info.file,
                module=self.file_info.module,
                name=node.name,
                qualname=qualname,
                full_name=f"{self.file_info.module}.{qualname}",
                kind="class",
                signature=sig,
                lineno=node.lineno,
                end_lineno=getattr(node, "end_lineno", node.lineno) or node.lineno,
                parent_class_id=parent_cls.symbol_id if parent_cls else None,
                bases=bases,
                decorators=decorators,
            )
            self.file_info.symbols.append(sym)
            self.file_info.class_attr_types.setdefault(sym_id, {})

            # Record decorator & base-class references attributed to the class itself
            for dec in node.decorator_list:
                chain = _expr_to_chain(dec.func if isinstance(dec, ast.Call) else dec)
                if chain:
                    self.file_info.raw_references.append(
                        RawReference(
                            caller_id=sym_id,
                            caller_file=self.file_info.file,
                            lineno=dec.lineno,
                            ref_kind="decorator",
                            chain=chain,
                            enclosing_class_id=parent_cls.symbol_id if parent_cls else None,
                        )
                    )
                self.visit(dec)
            for base in node.bases:
                chain = _expr_to_chain(base)
                if chain:
                    self.file_info.raw_references.append(
                        RawReference(
                            caller_id=sym_id,
                            caller_file=self.file_info.file,
                            lineno=base.lineno,
                            ref_kind="inherit",
                            chain=chain,
                            enclosing_class_id=sym_id,
                        )
                    )
                self.visit(base)

            self._class_stack.append(sym)
            self._local_types_stack.append({})
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    tname = _annotation_type_name(stmt.annotation)
                    if tname:
                        self.file_info.class_attr_types[sym_id][stmt.target.id] = tname
                self.visit(stmt)
            self._local_types_stack.pop()
            self._class_stack.pop()
        else:
            # Class defined locally inside a function — still visit body under enclosing caller
            for dec in node.decorator_list:
                self.visit(dec)
            for base in node.bases:
                self.visit(base)
            self._extract_stmt_list(node.body)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent_cls = self._class_stack[-1] if self._class_stack else None
        is_primary = self._func_nesting_depth == 0

        if is_primary:
            if parent_cls is not None:
                qualname = f"{parent_cls.qualname}.{node.name}"
                kind = "method"
            else:
                qualname = node.name
                kind = "function"
            sym_id = f"{self.file_info.file}::{qualname}"
            decorators = []
            for dec in node.decorator_list:
                try:
                    decorators.append(ast.unparse(dec))
                except Exception:
                    decorators.append("...")
            sym = SymbolInfo(
                symbol_id=sym_id,
                file=self.file_info.file,
                module=self.file_info.module,
                name=node.name,
                qualname=qualname,
                full_name=f"{self.file_info.module}.{qualname}",
                kind=kind,
                signature=_format_function_signature(node),
                lineno=node.lineno,
                end_lineno=getattr(node, "end_lineno", node.lineno) or node.lineno,
                parent_class_id=parent_cls.symbol_id if parent_cls else None,
                decorators=decorators,
            )
            self.file_info.symbols.append(sym)

            # Decorators reference symbols from this function
            for dec in node.decorator_list:
                chain = _expr_to_chain(dec.func if isinstance(dec, ast.Call) else dec)
                if chain:
                    self.file_info.raw_references.append(
                        RawReference(
                            caller_id=sym_id,
                            caller_file=self.file_info.file,
                            lineno=dec.lineno,
                            ref_kind="decorator",
                            chain=chain,
                            enclosing_class_id=parent_cls.symbol_id if parent_cls else None,
                        )
                    )
                self.visit(dec)

            self._func_stack.append(sym_id)
        else:
            for dec in node.decorator_list:
                self.visit(dec)

        self._func_nesting_depth += 1
        self._local_types_stack.append({})

        # Record parameter type annotations for lightweight receiver resolution
        all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        if node.args.vararg:
            all_args.append(node.args.vararg)
        if node.args.kwarg:
            all_args.append(node.args.kwarg)
        for arg in all_args:
            if arg.annotation is not None:
                tname = _annotation_type_name(arg.annotation)
                self._record_local_type(arg.arg, tname)
                self.visit(arg.annotation)
        for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
            self.visit(default)
        if node.returns is not None:
            self.visit(node.returns)

        self._extract_stmt_list(node.body)

        self._local_types_stack.pop()
        self._func_nesting_depth -= 1
        if is_primary:
            self._func_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        # Lightweight instantiation tracking: `x = MyClass(...)` or `self.client = Client(...)`
        inferred_type: str | None = None
        if isinstance(node.value, ast.Call):
            chain = _expr_to_chain(node.value.func)
            if chain:
                inferred_type = ".".join(chain)
        if inferred_type:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    self._record_local_type(tgt.id, inferred_type)
                elif (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                    and self._current_class_id is not None
                ):
                    self.file_info.class_attr_types.setdefault(self._current_class_id, {})[tgt.attr] = inferred_type
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        tname = _annotation_type_name(node.annotation)
        if tname:
            if isinstance(node.target, ast.Name):
                self._record_local_type(node.target.id, tname)
            elif (
                isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id == "self"
                and self._current_class_id is not None
            ):
                self.file_info.class_attr_types.setdefault(self._current_class_id, {})[node.target.attr] = tname
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        chain = _expr_to_chain(node.func)
        if chain:
            local_hint: str | None = None
            if len(chain) == 2 and chain[0] not in ("self", "cls", "super()"):
                local_hint = self._lookup_local_type(chain[0])
            elif len(chain) == 3 and chain[0] == "self" and self._current_class_id is not None:
                local_hint = self.file_info.class_attr_types.get(self._current_class_id, {}).get(chain[1])
            ref_kind = "call" if len(chain) == 1 else "attr_call"
            self.file_info.raw_references.append(
                RawReference(
                    caller_id=self._current_caller,
                    caller_file=self.file_info.file,
                    lineno=node.lineno,
                    ref_kind=ref_kind,
                    chain=chain,
                    local_type_hint=local_hint,
                    enclosing_class_id=self._current_class_id,
                )
            )
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
            # Support fluent instantiation calls like `MyClass().run()`
            ctor_chain = _expr_to_chain(node.func.value.func)
            if ctor_chain:
                self.file_info.raw_references.append(
                    RawReference(
                        caller_id=self._current_caller,
                        caller_file=self.file_info.file,
                        lineno=node.lineno,
                        ref_kind="attr_call",
                        chain=("<ctor>", node.func.attr),
                        local_type_hint=".".join(ctor_chain),
                        enclosing_class_id=self._current_class_id,
                    )
                )
        # Visit arguments/keywords and receiver subexpressions (skip direct Name/Attribute func duplication)
        if isinstance(node.func, ast.Call):
            self.visit(node.func)
        elif isinstance(node.func, ast.Attribute) and not isinstance(node.func.value, (ast.Name, ast.Attribute)):
            self.visit(node.func.value)
        for arg in node.args:
            self.visit(arg)
        for kw in node.keywords:
            self.visit(kw.value)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.file_info.raw_references.append(
                RawReference(
                    caller_id=self._current_caller,
                    caller_file=self.file_info.file,
                    lineno=node.lineno,
                    ref_kind="name_ref",
                    chain=(node.id,),
                    enclosing_class_id=self._current_class_id,
                )
            )


def _extract_assigned_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_extract_assigned_names(elt))
        return out
    return []


# ---------------------------------------------------------------------------
# Repository Indexing & Cross-File Graph Resolution
# ---------------------------------------------------------------------------
def _discover_python_files(root_real: Path, extra_exclude_dirs: set[str] | None = None) -> list[tuple[Path, str]]:
    skip = set(DEFAULT_SKIP_DIRS)
    if extra_exclude_dirs:
        skip.update(extra_exclude_dirs)

    discovered: list[tuple[Path, str]] = []
    visited_dirs: set[Path] = set()

    def _walk(cur_dir: Path) -> None:
        try:
            cur_real = cur_dir.resolve(strict=True)
        except OSError:
            return
        if not cur_real.is_relative_to(root_real) or cur_real in visited_dirs:
            return
        visited_dirs.add(cur_real)

        try:
            entries = sorted(cur_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return

        for entry in entries:
            name = entry.name
            if entry.is_dir():
                if name in skip or name.endswith(".egg-info"):
                    continue
                _walk(entry)
            elif entry.is_file() and name.endswith(".py"):
                try:
                    entry_real = entry.resolve(strict=True)
                except OSError:
                    continue
                if not entry_real.is_relative_to(root_real):
                    continue
                rel_posix = entry_real.relative_to(root_real).as_posix()
                discovered.append((entry_real, rel_posix))

    _walk(root_real)
    discovered.sort(key=lambda item: item[1])
    return discovered


def _file_to_module_info(rel_posix: str) -> tuple[str, tuple[str, ...], bool]:
    parts = list(Path(rel_posix).parts)
    if not parts:
        return "", (), False
    if parts[-1] == "__init__.py":
        pkg_parts = tuple(parts[:-1])
        mod = ".".join(pkg_parts) if pkg_parts else "__init__"
        return mod, pkg_parts, True
    stem = parts[-1][:-3] if parts[-1].endswith(".py") else parts[-1]
    pkg_parts = tuple(parts[:-1])
    mod = ".".join(list(pkg_parts) + [stem]) if pkg_parts else stem
    return mod, pkg_parts, False


def index_python_repository(
    repo_root: str | Path,
    *,
    exclude_dirs: list[str] | None = None,
) -> RepoGraph:
    """Recursively parse Python files and build exact file & symbol dependency graphs."""
    root_real = _validate_repo_root(repo_root)
    extra_skip = {str(d).strip() for d in (exclude_dirs or []) if str(d).strip()}
    py_files = _discover_python_files(root_real, extra_exclude_dirs=extra_skip)

    files: dict[str, FileInfo] = {}
    module_to_file: dict[str, str] = {}
    alias_module_to_file: dict[str, str] = {}
    repo_root_packages: set[str] = set()
    parse_errors: list[dict[str, Any]] = []

    # Phase 1: Parse every Python file with AST
    for abs_path, rel_posix in py_files:
        mod_name, pkg_parts, is_pkg_init = _file_to_module_info(rel_posix)
        try:
            raw_text = abs_path.read_text(encoding="utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            parse_errors.append({
                "file": rel_posix,
                "lineno": 1,
                "offset": 0,
                "error": f"UnicodeDecodeError: {exc}",
            })
            continue
        except OSError as exc:
            parse_errors.append({
                "file": rel_posix,
                "lineno": 1,
                "offset": 0,
                "error": f"OSError: {exc}",
            })
            continue

        line_count = len(raw_text.splitlines())
        finfo = FileInfo(
            file=rel_posix,
            abs_path=abs_path,
            module=mod_name,
            package_parts=pkg_parts,
            is_package_init=is_pkg_init,
            line_count=line_count,
        )

        try:
            tree = ast.parse(raw_text, filename=rel_posix)
        except SyntaxError as exc:
            parse_errors.append({
                "file": rel_posix,
                "lineno": exc.lineno or 1,
                "offset": exc.offset or 0,
                "error": f"SyntaxError: {exc.msg}",
            })
            continue

        _ModuleASTExtractor(finfo).visit(tree)
        files[rel_posix] = finfo
        if mod_name:
            module_to_file[mod_name] = rel_posix
            top_root = mod_name.split(".")[0]
            if top_root:
                repo_root_packages.add(top_root)

    # Register `src/` layout aliases (e.g., `src/mylib/core.py` -> `mylib.core`)
    # and non-package top-level source dirs (like `scripts/foo.py` -> `foo` if unambiguous).
    stem_candidates: dict[str, list[str]] = defaultdict(list)
    for rel_posix, finfo in files.items():
        parts = Path(rel_posix).parts
        if len(parts) >= 2 and parts[0] == "src":
            sub_rel = Path(*parts[1:]).as_posix()
            sub_mod, _, _ = _file_to_module_info(sub_rel)
            if sub_mod and sub_mod not in module_to_file and sub_mod not in alias_module_to_file:
                alias_module_to_file[sub_mod] = rel_posix
                repo_root_packages.add(sub_mod.split(".")[0])
        elif len(parts) == 2 and parts[0] not in ("tests", "test"):
            init_path = f"{parts[0]}/__init__.py"
            if init_path not in files and not finfo.is_package_init:
                stem_candidates[Path(rel_posix).stem].append(rel_posix)
    for stem, flist in stem_candidates.items():
        if len(flist) == 1 and stem not in module_to_file and stem not in alias_module_to_file:
            alias_module_to_file[stem] = flist[0]

    # Build symbol lookup tables
    symbols: dict[str, SymbolInfo] = {}
    symbols_by_name: dict[str, list[str]] = defaultdict(list)
    symbols_by_qualname: dict[str, list[str]] = defaultdict(list)
    symbols_by_full_name: dict[str, str] = {}
    file_symbol_by_qualname: dict[str, dict[str, str]] = defaultdict(dict)

    for rel_posix, finfo in files.items():
        for sym in finfo.symbols:
            symbols[sym.symbol_id] = sym
            symbols_by_name[sym.name].append(sym.symbol_id)
            symbols_by_qualname[sym.qualname].append(sym.symbol_id)
            symbols_by_full_name[sym.full_name] = sym.symbol_id
            file_symbol_by_qualname[rel_posix][sym.qualname] = sym.symbol_id

    # Helper to look up a module name in this repository
    # Also collect all directory prefixes that represent namespace/real packages in this repo
    repo_package_prefixes: set[str] = set()
    for mod in list(module_to_file.keys()) + list(alias_module_to_file.keys()):
        parts = mod.split(".")
        for i in range(1, len(parts)):
            repo_package_prefixes.add(".".join(parts[:i]))

    def _lookup_module(mod_name: str) -> str | None:
        if not mod_name:
            return None
        if mod_name in module_to_file:
            return module_to_file[mod_name]
        if mod_name in alias_module_to_file:
            return alias_module_to_file[mod_name]
        return None

    def _is_repo_namespace_pkg(mod_name: str) -> bool:
        return bool(mod_name) and mod_name in repo_package_prefixes

    def _is_intra_repo_root(mod_name: str) -> bool:
        if not mod_name:
            return False
        root_seg = mod_name.split(".")[0]
        return root_seg in repo_root_packages and root_seg not in _STDLIB_MODULES

    # Phase 2: Resolve imports, build runtime & type-checking import graphs, detect unresolved intra-repo imports
    runtime_import_edges: dict[str, list[dict[str, Any]]] = {f: [] for f in files}
    type_checking_import_edges: dict[str, list[dict[str, Any]]] = {f: [] for f in files}
    unresolved_imports: list[dict[str, Any]] = []
    file_deps: dict[str, set[str]] = {f: set() for f in files}
    reverse_file_deps: dict[str, set[str]] = {f: set() for f in files}

    # Deferred `from mod import sym` checks so re-export bindings are populated first
    deferred_symbol_import_checks: list[tuple[str, ImportRecord, str, str, str]] = []

    def _record_import_edge(src_file: str, dst_file: str, rec: ImportRecord) -> None:
        edge_dict = {
            "from_file": src_file,
            "to_file": dst_file,
            "lineno": rec.lineno,
            "stmt": rec.stmt,
            "type_checking_only": rec.type_checking_only,
        }
        if rec.type_checking_only:
            type_checking_import_edges[src_file].append(edge_dict)
        else:
            runtime_import_edges[src_file].append(edge_dict)
        if src_file != dst_file:
            file_deps[src_file].add(dst_file)
            reverse_file_deps[dst_file].add(src_file)

    for rel_posix, finfo in files.items():
        # Determine effective package parts (also handling src/ stripped prefix if needed)
        pkg_parts = finfo.package_parts
        for rec in finfo.imports:
            if rec.kind == "import":
                for orig_mod, local_alias in rec.names:
                    target_file = _lookup_module(orig_mod)
                    if target_file is not None:
                        _record_import_edge(rel_posix, target_file, rec)
                        if local_alias == orig_mod.split(".")[0] and "." in orig_mod:
                            finfo.dotted_module_bindings[orig_mod] = target_file
                        else:
                            finfo.import_bindings[local_alias] = ("module", target_file)
                            finfo.dotted_module_bindings[local_alias] = target_file
                    elif _is_repo_namespace_pkg(orig_mod):
                        # Valid namespace package directory without __init__.py
                        pass
                    elif _is_intra_repo_root(orig_mod):
                        unresolved_imports.append({
                            "file": rel_posix,
                            "lineno": rec.lineno,
                            "module": orig_mod,
                            "name": orig_mod,
                            "level": 0,
                            "stmt": rec.stmt,
                            "reason": "intra_repo_module_not_found",
                        })
            else:
                # `from ... import ...`
                if rec.level >= 1:
                    up = rec.level - 1
                    if up > len(pkg_parts):
                        unresolved_imports.append({
                            "file": rel_posix,
                            "lineno": rec.lineno,
                            "module": rec.module,
                            "name": ",".join(n for n, _ in rec.names),
                            "level": rec.level,
                            "stmt": rec.stmt,
                            "reason": "relative_import_beyond_top_level",
                        })
                        continue
                    base_parts = list(pkg_parts[: len(pkg_parts) - up])
                    if rec.module:
                        base_parts.extend(rec.module.split("."))
                    full_base = ".".join(base_parts)
                else:
                    full_base = rec.module

                base_file = _lookup_module(full_base) if full_base else None
                base_is_ns = _is_repo_namespace_pkg(full_base) if full_base else False

                for orig_name, local_alias in rec.names:
                    if orig_name == "*":
                        if base_file is not None:
                            _record_import_edge(rel_posix, base_file, rec)
                            for exp_name in files[base_file].top_level_exports:
                                finfo.import_bindings[exp_name] = ("symbol_hint", base_file, exp_name)
                        elif rec.level >= 1 or _is_intra_repo_root(full_base):
                            unresolved_imports.append({
                                "file": rel_posix,
                                "lineno": rec.lineno,
                                "module": full_base,
                                "name": "*",
                                "level": rec.level,
                                "stmt": rec.stmt,
                                "reason": "relative_import_not_found" if rec.level >= 1 else "intra_repo_module_not_found",
                            })
                        continue

                    sub_mod_name = f"{full_base}.{orig_name}" if full_base else orig_name
                    sub_file = _lookup_module(sub_mod_name)
                    if sub_file is not None:
                        _record_import_edge(rel_posix, sub_file, rec)
                        if base_file is not None and base_file != sub_file:
                            _record_import_edge(rel_posix, base_file, rec)
                        finfo.import_bindings[local_alias] = ("module", sub_file)
                        finfo.dotted_module_bindings[local_alias] = sub_file
                        continue

                    if base_file is not None:
                        _record_import_edge(rel_posix, base_file, rec)
                        finfo.import_bindings[local_alias] = ("symbol_hint", base_file, orig_name)
                        deferred_symbol_import_checks.append((rel_posix, rec, base_file, orig_name, local_alias))
                    elif _is_repo_namespace_pkg(sub_mod_name):
                        # Importing a namespace subpackage directory
                        pass
                    elif base_is_ns:
                        unresolved_imports.append({
                            "file": rel_posix,
                            "lineno": rec.lineno,
                            "module": full_base,
                            "name": orig_name,
                            "level": rec.level,
                            "stmt": rec.stmt,
                            "reason": "submodule_not_found_in_namespace_package",
                        })
                    elif rec.level >= 1:
                        unresolved_imports.append({
                            "file": rel_posix,
                            "lineno": rec.lineno,
                            "module": full_base,
                            "name": orig_name,
                            "level": rec.level,
                            "stmt": rec.stmt,
                            "reason": "relative_import_not_found",
                        })
                    elif _is_intra_repo_root(full_base):
                        unresolved_imports.append({
                            "file": rel_posix,
                            "lineno": rec.lineno,
                            "module": full_base,
                            "name": orig_name,
                            "level": 0,
                            "stmt": rec.stmt,
                            "reason": "intra_repo_module_not_found",
                        })

    # Helper: transitively resolve re-exported symbol `(target_file, sym_name)` -> `symbol_id | None`
    def _resolve_symbol_in_file(
        target_file: str,
        sym_name: str,
        visited: set[tuple[str, str]] | None = None,
    ) -> str | None:
        if visited is None:
            visited = set()
        key = (target_file, sym_name)
        if key in visited:
            return None
        visited.add(key)

        direct = file_symbol_by_qualname.get(target_file, {}).get(sym_name)
        if direct is not None:
            return direct
        tf = files.get(target_file)
        if tf is None:
            return None
        binding = tf.import_bindings.get(sym_name)
        if binding and binding[0] == "symbol_hint":
            return _resolve_symbol_in_file(binding[1], binding[2], visited)
        return None

    # Validate deferred `from repo_module import name` symbol existence
    symbol_edges: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    symbol_edge_kinds: dict[tuple[str, str], set[str]] = defaultdict(set)
    reverse_symbol_edges: dict[str, set[str]] = defaultdict(set)

    def _add_symbol_edge(caller_id: str, callee_id: str, weight: float, kind: str) -> None:
        if caller_id == callee_id or callee_id not in symbols:
            return
        symbol_edges[caller_id][callee_id] += weight
        symbol_edge_kinds[(caller_id, callee_id)].add(kind)
        reverse_symbol_edges[callee_id].add(caller_id)
        caller_file = caller_id.split("::", 1)[0]
        callee_file = symbols[callee_id].file
        if caller_file != callee_file and caller_file in file_deps and callee_file in file_deps:
            file_deps[caller_file].add(callee_file)
            reverse_file_deps[callee_file].add(caller_file)

    for rel_posix, rec, base_file, orig_name, _local_alias in deferred_symbol_import_checks:
        tf = files[base_file]
        resolved_sym = _resolve_symbol_in_file(base_file, orig_name)
        if resolved_sym is not None:
            # Explicit import creates a module-level dependency edge to the imported symbol
            _add_symbol_edge(f"{rel_posix}::<module>", resolved_sym, 1.0, "import")
        elif orig_name not in tf.top_level_exports and not tf.has_dynamic_exports:
            unresolved_imports.append({
                "file": rel_posix,
                "lineno": rec.lineno,
                "module": tf.module,
                "name": orig_name,
                "level": rec.level,
                "stmt": rec.stmt,
                "reason": "missing_symbol_in_module",
            })

    # Phase 3: Build class base-class map for method inheritance resolution
    class_bases_resolved: dict[str, list[str]] = defaultdict(list)

    def _resolve_type_expr(caller_file: str, type_expr: str) -> str | None:
        """Resolve a class/type expression (e.g. `MyClass` or `mod.MyClass`) to a class symbol_id."""
        finfo = files.get(caller_file)
        if finfo is None or not type_expr:
            return None
        parts = tuple(type_expr.split("."))
        if len(parts) == 1:
            name = parts[0]
            # 1. Same file
            local_sym = file_symbol_by_qualname.get(caller_file, {}).get(name)
            if local_sym and symbols[local_sym].kind == "class":
                return local_sym
            # 2. Imported binding
            binding = finfo.import_bindings.get(name)
            if binding and binding[0] == "symbol_hint":
                rs = _resolve_symbol_in_file(binding[1], binding[2])
                if rs and symbols[rs].kind == "class":
                    return rs
            # 3. Unique repo-wide class match
            cands = [sid for sid in symbols_by_name.get(name, []) if symbols[sid].kind == "class"]
            if len(cands) == 1:
                return cands[0]
            return None
        # Dotted type: e.g. `mod.MyClass` or `pkg.mod.MyClass`
        prefix = ".".join(parts[:-1])
        cls_name = parts[-1]
        target_file = finfo.dotted_module_bindings.get(prefix)
        if target_file is None:
            b = finfo.import_bindings.get(parts[0])
            if b and b[0] == "module" and len(parts) == 2:
                target_file = b[1]
        if target_file:
            rs = _resolve_symbol_in_file(target_file, cls_name)
            if rs and symbols[rs].kind == "class":
                return rs
        return None

    for sym in symbols.values():
        if sym.kind == "class":
            for base_expr in sym.bases:
                base_id = _resolve_type_expr(sym.file, base_expr)
                if base_id:
                    class_bases_resolved[sym.symbol_id].append(base_id)

    def _resolve_method_on_class(class_id: str, method_name: str, skip_self: bool = False) -> str | None:
        queue = deque([class_id] if not skip_self else list(class_bases_resolved.get(class_id, [])))
        seen: set[str] = set()
        while queue:
            cid = queue.popleft()
            if cid in seen or cid not in symbols:
                continue
            seen.add(cid)
            csym = symbols[cid]
            cand_id = f"{csym.file}::{csym.qualname}.{method_name}"
            if cand_id in symbols:
                return cand_id
            for b_id in class_bases_resolved.get(cid, []):
                if b_id not in seen:
                    queue.append(b_id)
        return None

    # Phase 4: Resolve every AST call, inheritance, decorator, and name reference
    for rel_posix, finfo in files.items():
        same_file_syms = file_symbol_by_qualname.get(rel_posix, {})
        for ref in finfo.raw_references:
            chain = ref.chain
            if not chain:
                continue
            resolved_targets: list[tuple[str, float]] = []

            if len(chain) == 1:
                name = chain[0]
                is_call_like = ref.ref_kind in ("call", "inherit", "decorator")
                # 1. Imported symbol binding
                binding = finfo.import_bindings.get(name)
                if binding and binding[0] == "symbol_hint":
                    target_sym = _resolve_symbol_in_file(binding[1], binding[2])
                    if target_sym:
                        w = 2.0 if is_call_like else 0.75
                        resolved_targets.append((target_sym, w))
                # 2. Same-file definition
                elif name in same_file_syms:
                    target_sym = same_file_syms[name]
                    w = 0.75 if is_call_like else 0.25
                    resolved_targets.append((target_sym, w))
                # 3. Call to a unique repo-wide function/class (handles star-imports / dynamic globals)
                elif is_call_like:
                    cands = [
                        sid
                        for sid in symbols_by_name.get(name, [])
                        if symbols[sid].kind in ("function", "class")
                    ]
                    if len(cands) == 1:
                        w = 1.5 if symbols[cands[0]].file != rel_posix else 0.5
                        resolved_targets.append((cands[0], w))
            else:
                # Attribute chain: e.g. `self.foo`, `cls.foo`, `super().foo`, `mod.func`, `a.b.func`, `obj.method`
                head = chain[0]
                attr = chain[-1]
                prefix = ".".join(chain[:-1])

                # A. `self.method` / `cls.method` / `super().method`
                if len(chain) == 2 and head in ("self", "cls", "super()") and ref.enclosing_class_id:
                    m_id = _resolve_method_on_class(
                        ref.enclosing_class_id,
                        attr,
                        skip_self=(head == "super()"),
                    )
                    if m_id:
                        w = 2.0 if symbols[m_id].file != rel_posix else 0.75
                        resolved_targets.append((m_id, w))

                # B. Module prefix lookup (`import pkg.mod as m; m.func()` or `import pkg.mod; pkg.mod.func()`)
                if not resolved_targets:
                    target_file = finfo.dotted_module_bindings.get(prefix)
                    if target_file is None and len(chain) == 2:
                        b = finfo.import_bindings.get(head)
                        if b and b[0] == "module":
                            target_file = b[1]
                    if target_file is not None:
                        ts = _resolve_symbol_in_file(target_file, attr)
                        if ts:
                            w = 2.0 if target_file != rel_posix else 0.75
                            resolved_targets.append((ts, w))

                # C. Static/class method call `ClassName.method()` or `mod.ClassName.method()`
                if not resolved_targets:
                    cls_id = _resolve_type_expr(rel_posix, prefix)
                    if cls_id:
                        m_id = _resolve_method_on_class(cls_id, attr)
                        if m_id:
                            w = 2.0 if symbols[m_id].file != rel_posix else 0.75
                            resolved_targets.append((m_id, w))

                # D. Receiver local/attribute type hint (`client = MyClient(); client.send()` or `self.client.send()`)
                if not resolved_targets and ref.local_type_hint:
                    cls_id = _resolve_type_expr(rel_posix, ref.local_type_hint)
                    if cls_id:
                        m_id = _resolve_method_on_class(cls_id, attr)
                        if m_id:
                            w = 2.0 if symbols[m_id].file != rel_posix else 0.75
                            resolved_targets.append((m_id, w))

                # E. Fallback method match for unresolved `obj.method()` calls (Aider-style split weight)
                if not resolved_targets and ref.ref_kind == "attr_call":
                    # Exclude ultra-generic dunder/builtin method names that aren't repo-specific
                    cands = [
                        sid
                        for sid in symbols_by_name.get(attr, [])
                        if symbols[sid].kind == "method"
                    ]
                    if 1 <= len(cands) <= 4:
                        # Prefer methods in files imported by caller_file if any
                        imported_cands = [sid for sid in cands if symbols[sid].file in file_deps[rel_posix]]
                        chosen = imported_cands if imported_cands else cands
                        w = (1.0 if imported_cands else 0.4) / len(chosen)
                        for sid in chosen:
                            resolved_targets.append((sid, w))

            for target_sym_id, weight in resolved_targets:
                _add_symbol_edge(ref.caller_id, target_sym_id, weight, ref.ref_kind)
                # Calling a class (`MyClass(...)`) also invokes its `__init__` constructor if defined
                if (
                    ref.ref_kind in ("call", "attr_call")
                    and target_sym_id in symbols
                    and symbols[target_sym_id].kind == "class"
                ):
                    init_id = _resolve_method_on_class(target_sym_id, "__init__")
                    if init_id:
                        _add_symbol_edge(ref.caller_id, init_id, weight * 0.5, ref.ref_kind)

    # Sort unresolved imports deterministically
    unresolved_imports.sort(key=lambda u: (u["file"], u["lineno"], u["module"], u["name"]))
    parse_errors.sort(key=lambda e: (e["file"], e["lineno"]))

    return RepoGraph(
        repo_root=root_real,
        files=files,
        module_to_file=module_to_file,
        alias_module_to_file=alias_module_to_file,
        repo_root_packages=repo_root_packages,
        symbols=symbols,
        symbols_by_name=dict(symbols_by_name),
        symbols_by_qualname=dict(symbols_by_qualname),
        symbols_by_full_name=symbols_by_full_name,
        parse_errors=parse_errors,
        runtime_import_edges=runtime_import_edges,
        type_checking_import_edges=type_checking_import_edges,
        unresolved_imports=unresolved_imports,
        symbol_edges={k: dict(v) for k, v in symbol_edges.items()},
        symbol_edge_kinds=dict(symbol_edge_kinds),
        reverse_symbol_edges={k: set(v) for k, v in reverse_symbol_edges.items()},
        file_deps=file_deps,
        reverse_file_deps=reverse_file_deps,
    )


# ---------------------------------------------------------------------------
# Deterministic Personalized Power-Iteration PageRank
# ---------------------------------------------------------------------------
def _compute_personalized_pagerank(
    nodes: list[str],
    outgoing: dict[str, dict[str, float]],
    personalization: dict[str, float],
    *,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> tuple[dict[str, float], int, bool]:
    """Deterministic power-iteration PageRank with exact dangling-node redistribution."""
    n = len(nodes)
    if n == 0:
        return {}, 0, True

    node_set = set(nodes)
    p_sum = sum(max(0.0, personalization.get(u, 0.0)) for u in nodes)
    if p_sum <= 0.0:
        p = {u: 1.0 / n for u in nodes}
    else:
        p = {u: max(0.0, personalization.get(u, 0.0)) / p_sum for u in nodes}

    # Precompute outgoing sums and clean transitions restricted to node_set
    out_edges: dict[str, list[tuple[str, float]]] = {}
    dangling: list[str] = []
    for u in nodes:
        raw = outgoing.get(u)
        if not raw:
            dangling.append(u)
            continue
        cleaned = [(v, w) for v, w in sorted(raw.items()) if v in node_set and w > 0.0]
        total_w = sum(w for _, w in cleaned)
        if total_w <= 0.0:
            dangling.append(u)
        else:
            out_edges[u] = [(v, w / total_w) for v, w in cleaned]

    rank = dict(p)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        dangling_mass = sum(rank[u] for u in dangling)
        new_rank = {u: ((1.0 - damping) + damping * dangling_mass) * p[u] for u in nodes}
        for u, edges in out_edges.items():
            ru = damping * rank[u]
            for v, prob in edges:
                new_rank[v] += ru * prob
        diff = sum(abs(new_rank[u] - rank[u]) for u in nodes)
        rank = new_rank
        if diff < tol:
            converged = True
            break

    # Final normalization safeguard
    total = sum(rank.values())
    if total > 0.0:
        rank = {u: v / total for u, v in rank.items()}
    return rank, iters, converged


# ---------------------------------------------------------------------------
# Mode 1: build_repo_map
# ---------------------------------------------------------------------------
def _render_repo_map_subset(
    graph: RepoGraph,
    selected_symbol_ids: list[str],
    symbol_rank_order: dict[str, int],
    extra_files_without_symbols: list[str] | None = None,
) -> str:
    """Render an Aider-style compact tree for the selected symbols."""
    by_file: dict[str, set[str]] = defaultdict(set)
    for sid in selected_symbol_ids:
        sym = graph.symbols[sid]
        by_file[sym.file].add(sid)
        # Always pull in parent class header(s) when a method/nested class is selected
        parent_id = sym.parent_class_id
        while parent_id is not None and parent_id in graph.symbols:
            by_file[sym.file].add(parent_id)
            parent_id = graph.symbols[parent_id].parent_class_id

    for f in (extra_files_without_symbols or []):
        by_file.setdefault(f, set())

    def _file_sort_key(rel_file: str) -> tuple[int, str]:
        sids = by_file[rel_file]
        if not sids:
            return (10**9, rel_file)
        best = min(symbol_rank_order.get(sid, 10**9) for sid in sids)
        return (best, rel_file)

    blocks: list[str] = []
    for rel_file in sorted(by_file.keys(), key=_file_sort_key):
        sids = by_file[rel_file]
        lines = [f"{rel_file}:"]
        if not sids:
            finfo = graph.files.get(rel_file)
            lc = finfo.line_count if finfo else 0
            lines.append(f"│ # (module, {lc} lines)")
        else:
            file_syms = sorted((graph.symbols[sid] for sid in sids), key=lambda s: (s.lineno, s.qualname))
            for sym in file_syms:
                depth = sym.qualname.count(".")
                indent = "  " * depth
                lines.append(f"│ {indent}{sym.signature}  # L{sym.lineno}-L{sym.end_lineno}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def build_repo_map(params: dict[str, Any]) -> dict[str, Any]:
    """Mode `build_repo_map`: AST-indexed, PageRank-prioritized, token-budgeted repo map."""
    repo_root = params.get("repo_root")
    max_chars = _as_strict_int(params.get("max_chars", 8000), "max_chars", minimum=1)
    top_k_symbols = _as_strict_int(params.get("top_k_symbols", 50), "top_k_symbols", minimum=1, maximum=10_000)
    exclude_dirs = params.get("exclude_dirs")
    if exclude_dirs is not None and not isinstance(exclude_dirs, list):
        return {"ok": False, "error": "Parameter 'exclude_dirs' must be a list of directory names"}

    raw_focus_files = params.get("focus_files") or []
    raw_query_symbols = params.get("query_symbols") or []
    if not isinstance(raw_focus_files, list) or not isinstance(raw_query_symbols, list):
        return {"ok": False, "error": "'focus_files' and 'query_symbols' must be lists of strings"}

    graph = index_python_repository(repo_root, exclude_dirs=exclude_dirs)

    # Normalize focus_files against repo_root (blocking path traversal if someone passes `../...`)
    focus_file_set: set[str] = set()
    for raw_ff in raw_focus_files:
        ff_str = str(raw_ff).strip()
        if not ff_str:
            continue
        _, rel_posix = _resolve_within_root(graph.repo_root, ff_str)
        focus_file_set.add(rel_posix)

    query_sym_terms = [str(q).strip() for q in raw_query_symbols if str(q).strip()]
    query_sym_lower = [q.lower() for q in query_sym_terms]

    # Build unified graph for PageRank containing every symbol node + every module node
    all_nodes: list[str] = sorted(
        list(graph.symbols.keys()) + [f"{f}::<module>" for f in graph.files.keys()]
    )

    # Combine symbol call edges + file import edges (as module -> module) with focus amplification
    pr_outgoing: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    edge_count = 0
    for src, targets in graph.symbol_edges.items():
        src_file = src.split("::", 1)[0]
        focus_mult = 3.0 if src_file in focus_file_set else 1.0
        for dst, w in targets.items():
            pr_outgoing[src][dst] += w * focus_mult
            edge_count += 1

    # Also add file-level import edges (`src::<module> -> dst::<module>`) and mild membership edges
    # from module node to top-level symbols defined in imported files so module centrality flows smoothly
    for src_file, dst_files in graph.file_deps.items():
        src_mod_node = f"{src_file}::<module>"
        focus_mult = 3.0 if src_file in focus_file_set else 1.0
        for dst_file in dst_files:
            dst_mod_node = f"{dst_file}::<module>"
            pr_outgoing[src_mod_node][dst_mod_node] += 0.5 * focus_mult

    # Build personalization vector (per-file normalized focus boost so small focus files aren't drowned out)
    nodes_per_file: dict[str, int] = defaultdict(int)
    for node in all_nodes:
        nodes_per_file[node.split("::", 1)[0]] += 1

    personalization: dict[str, float] = {}
    focus_file_budget = max(40.0, float(len(all_nodes)) * 1.5)
    query_exact_boost = max(40.0, float(len(all_nodes)) * 1.5)
    query_sub_boost = max(12.0, float(len(all_nodes)) * 0.4)

    for node in all_nodes:
        weight = 1.0
        node_file = node.split("::", 1)[0]
        if node_file in focus_file_set:
            # Distribute focus_file_budget across the file's nodes (with extra weight on real symbols)
            n_in_file = max(1, nodes_per_file[node_file])
            weight += focus_file_budget / n_in_file
        if node in graph.symbols and query_sym_terms:
            sym = graph.symbols[node]
            if (
                sym.symbol_id in query_sym_terms
                or sym.full_name in query_sym_terms
                or sym.qualname in query_sym_terms
                or sym.name in query_sym_terms
            ):
                weight += query_exact_boost
            elif any(
                ql in sym.name.lower() or ql in sym.qualname.lower() or ql in sym.full_name.lower()
                for ql in query_sym_lower
            ):
                weight += query_sub_boost
        personalization[node] = weight

    pr_scores, pr_iters, pr_converged = _compute_personalized_pagerank(
        all_nodes,
        pr_outgoing,
        personalization,
        damping=0.85,
        max_iter=100,
        tol=1e-10,
    )

    # Rank symbols deterministically
    sym_ids_sorted = sorted(
        graph.symbols.keys(),
        key=lambda sid: (
            -pr_scores.get(sid, 0.0),
            graph.symbols[sid].file,
            graph.symbols[sid].lineno,
            sid,
        ),
    )
    symbol_rank_order = {sid: idx for idx, sid in enumerate(sym_ids_sorted)}

    # Compute file centrality (sum of symbol PageRank + module node PageRank)
    file_scores: dict[str, float] = {}
    for f, finfo in graph.files.items():
        score = pr_scores.get(f"{f}::<module>", 0.0) + sum(
            pr_scores.get(sym.symbol_id, 0.0) for sym in finfo.symbols
        )
        file_scores[f] = score

    files_sorted = sorted(graph.files.keys(), key=lambda f: (-file_scores.get(f, 0.0), f))

    # Pack repo_map strictly within `max_chars` using binary search on top-K symbols
    total_syms = len(sym_ids_sorted)
    extra_symbolless = [f for f in files_sorted if not graph.files[f].symbols]

    if total_syms == 0:
        # Repo has no functions/classes; render file headers if any
        best_map = ""
        for k in range(len(extra_symbolless), -1, -1):
            cand = _render_repo_map_subset(graph, [], symbol_rank_order, extra_symbolless[:k])
            if len(cand) <= max_chars:
                best_map = cand
                break
        if len(best_map) > max_chars:
            best_map = best_map[:max_chars]
        included_count = 0
        omitted_count = 0
        truncated = len(extra_symbolless) > 0 and best_map == ""
    else:
        lo, hi = 0, total_syms
        best_k = 0
        best_text = ""
        while lo <= hi:
            mid = (lo + hi) // 2
            # Include symbolless files only when all symbols fit
            extras = extra_symbolless if mid == total_syms else []
            cand = _render_repo_map_subset(graph, sym_ids_sorted[:mid], symbol_rank_order, extras)
            if len(cand) <= max_chars:
                best_k = mid
                best_text = cand
                lo = mid + 1
            else:
                hi = mid - 1

        # Edge case: even 1 symbol exceeds tiny max_chars -> emit clean hard-capped snippet
        if best_k == 0 and total_syms > 0:
            single = _render_repo_map_subset(graph, sym_ids_sorted[:1], symbol_rank_order)
            if max_chars >= 4:
                best_text = single[: max_chars - 3] + "..."
            else:
                best_text = single[:max_chars]
            included_count = 0
            omitted_count = total_syms
            truncated = True
        else:
            included_count = best_k
            omitted_count = total_syms - best_k
            truncated = omitted_count > 0
            if truncated:
                footer = f"\n... (+{omitted_count} more symbols omitted)"
                if len(best_text) + len(footer) <= max_chars:
                    best_text = best_text + footer
                elif best_k > 1:
                    # Try trading 1 symbol so the omission notice fits cleanly when useful
                    alt_omitted = total_syms - (best_k - 1)
                    alt_text = _render_repo_map_subset(graph, sym_ids_sorted[: best_k - 1], symbol_rank_order)
                    alt_footer = f"\n... (+{alt_omitted} more symbols omitted)"
                    if len(alt_text) + len(alt_footer) <= max_chars:
                        best_text = alt_text + alt_footer
                        included_count = best_k - 1
                        omitted_count = alt_omitted
        best_map = best_text

    # Hard invariant guarantee
    if len(best_map) > max_chars:
        best_map = best_map[:max_chars]

    # Build structured ranked symbol & file summaries
    ranked_symbols_out: list[dict[str, Any]] = []
    for sid in sym_ids_sorted[:top_k_symbols]:
        sym = graph.symbols[sid]
        in_deg = len(graph.reverse_symbol_edges.get(sid, set()))
        out_deg = len(graph.symbol_edges.get(sid, {}))
        ranked_symbols_out.append({
            "symbol_id": sym.symbol_id,
            "file": sym.file,
            "module": sym.module,
            "name": sym.name,
            "qualname": sym.qualname,
            "full_name": sym.full_name,
            "kind": sym.kind,
            "signature": sym.signature,
            "lineno": sym.lineno,
            "end_lineno": sym.end_lineno,
            "line_range": [sym.lineno, sym.end_lineno],
            "decorators": sym.decorators,
            "pagerank": round(pr_scores.get(sid, 0.0), 8),
            "in_degree": in_deg,
            "out_degree": out_deg,
        })

    ranked_files_out: list[dict[str, Any]] = []
    for f in files_sorted:
        finfo = graph.files[f]
        ranked_files_out.append({
            "file": f,
            "module": finfo.module,
            "line_count": finfo.line_count,
            "symbol_count": len(finfo.symbols),
            "pagerank": round(file_scores.get(f, 0.0), 8),
            "imports_internal": sorted(graph.file_deps.get(f, set())),
            "imported_by": sorted(graph.reverse_file_deps.get(f, set())),
            "imported_by_count": len(graph.reverse_file_deps.get(f, set())),
        })

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "build_repo_map",
        "repo_root": str(graph.repo_root),
        "file_count": len(graph.files),
        "symbol_count": total_syms,
        "edge_count": edge_count,
        "pagerank_iterations": pr_iters,
        "pagerank_converged": pr_converged,
        "focus_files": sorted(focus_file_set),
        "query_symbols": query_sym_terms,
        "max_chars": max_chars,
        "repo_map_chars": len(best_map),
        "approx_tokens": math.ceil(len(best_map) / 4) if best_map else 0,
        "truncated": truncated,
        "included_symbol_count": included_count,
        "omitted_symbol_count": omitted_count,
        "repo_map": best_map,
        "ranked_symbols": ranked_symbols_out,
        "ranked_files": ranked_files_out,
        "parse_errors": graph.parse_errors,
    }


# ---------------------------------------------------------------------------
# Mode 2: impact_and_health (Blast Radius + Iterative Tarjan SCC)
# ---------------------------------------------------------------------------
def _tarjan_scc_iterative(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Iterative Tarjan Strongly Connected Components algorithm (recursion-limit safe)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, edge_idx = call_stack[-1]
            neighbors = adj.get(v, [])
            if edge_idx < len(neighbors):
                call_stack[-1] = (v, edge_idx + 1)
                w = neighbors[edge_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

    sccs.sort()
    return sccs


def _find_sample_cycle(comp: list[str], adj: dict[str, list[str]]) -> list[str]:
    """Extract a concrete shortest directed cycle inside an SCC of size >= 2."""
    comp_set = set(comp)
    start = comp[0]
    queue: deque[list[str]] = deque([[start]])
    visited: set[str] = set()
    while queue:
        path = queue.popleft()
        cur = path[-1]
        for nxt in adj.get(cur, []):
            if nxt not in comp_set:
                continue
            if nxt == start:
                return path + [start]
            if nxt not in visited:
                visited.add(nxt)
                queue.append(path + [nxt])
    return comp + [start]


def _resolve_target_specs(
    graph: RepoGraph,
    target_symbol: str | None,
    target_file: str | None,
    targets: list[str] | None,
) -> tuple[set[str], set[str], list[str]]:
    """Resolve user-supplied symbol/file targets into (seed_symbols, seed_files, whole_file_seeds)."""
    seed_symbols: set[str] = set()
    seed_files: set[str] = set()
    whole_file_seeds: list[str] = []

    scoped_file: str | None = None
    if target_file is not None and str(target_file).strip():
        _, rel_posix = _resolve_within_root(graph.repo_root, target_file)
        if rel_posix not in graph.files:
            raise ValueError(f"target_file '{rel_posix}' is not an indexed Python file in repo_root")
        scoped_file = rel_posix
        seed_files.add(rel_posix)
        if not target_symbol and not targets:
            whole_file_seeds.append(rel_posix)
            for sym in graph.files[rel_posix].symbols:
                seed_symbols.add(sym.symbol_id)

    def _match_symbol_spec(spec: str, file_filter: str | None) -> list[str]:
        s = spec.strip()
        if not s:
            return []
        matches: list[str] = []
        if s in graph.symbols:
            matches = [s]
        elif s in graph.symbols_by_full_name:
            matches = [graph.symbols_by_full_name[s]]
        elif s in graph.symbols_by_qualname:
            matches = list(graph.symbols_by_qualname[s])
        elif s in graph.symbols_by_name:
            matches = list(graph.symbols_by_name[s])
        if file_filter is not None:
            matches = [sid for sid in matches if graph.symbols[sid].file == file_filter]
        return sorted(set(matches))

    if target_symbol is not None and str(target_symbol).strip():
        matched = _match_symbol_spec(str(target_symbol), scoped_file)
        if not matched:
            raise ValueError(
                f"target_symbol '{target_symbol}' not found"
                + (f" in '{scoped_file}'" if scoped_file else "")
            )
        for sid in matched:
            seed_symbols.add(sid)
            seed_files.add(graph.symbols[sid].file)

    for raw_t in (targets or []):
        t_str = str(raw_t).strip()
        if not t_str:
            continue
        # Check if it's a symbol first, else a file path inside repo_root
        matched = _match_symbol_spec(t_str, scoped_file)
        if matched:
            for sid in matched:
                seed_symbols.add(sid)
                seed_files.add(graph.symbols[sid].file)
        else:
            _, rel_posix = _resolve_within_root(graph.repo_root, t_str)
            if rel_posix not in graph.files:
                raise ValueError(f"Target '{t_str}' matched neither an indexed symbol nor a Python file")
            seed_files.add(rel_posix)
            whole_file_seeds.append(rel_posix)
            for sym in graph.files[rel_posix].symbols:
                seed_symbols.add(sym.symbol_id)

    # If a class is in seed_symbols, include its methods so callers of `MyClass.method` are also traced
    expanded_class_methods: set[str] = set()
    for sid in list(seed_symbols):
        sym = graph.symbols.get(sid)
        if sym and sym.kind == "class":
            for cand in graph.files[sym.file].symbols:
                if cand.parent_class_id == sid:
                    expanded_class_methods.add(cand.symbol_id)
    seed_symbols.update(expanded_class_methods)

    return seed_symbols, seed_files, sorted(set(whole_file_seeds))


def analyze_impact_and_health(params: dict[str, Any]) -> dict[str, Any]:
    """Mode `impact_and_health`: Blast-radius caller analysis + Tarjan circular-import & health audit."""
    repo_root = params.get("repo_root")
    max_hops = _as_strict_int(params.get("max_hops", 5), "max_hops", minimum=0, maximum=100)
    exclude_dirs = params.get("exclude_dirs")
    if exclude_dirs is not None and not isinstance(exclude_dirs, list):
        return {"ok": False, "error": "Parameter 'exclude_dirs' must be a list of directory names"}

    target_symbol = params.get("target_symbol")
    target_file = params.get("target_file")
    targets = params.get("targets")
    if targets is not None and not isinstance(targets, list):
        return {"ok": False, "error": "Parameter 'targets' must be a list of strings"}

    graph = index_python_repository(repo_root, exclude_dirs=exclude_dirs)

    # 1. Iterative Tarjan SCC on runtime import graph
    all_files = sorted(graph.files.keys())
    runtime_adj: dict[str, list[str]] = {f: [] for f in all_files}
    runtime_edge_lookup: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    self_imports: list[dict[str, Any]] = []
    for f in all_files:
        seen_dst: set[str] = set()
        for edge in graph.runtime_import_edges.get(f, []):
            dst = edge["to_file"]
            if dst == f:
                self_imports.append(edge)
                continue
            runtime_edge_lookup[(f, dst)].append(edge)
            if dst not in seen_dst:
                seen_dst.add(dst)
                runtime_adj[f].append(dst)
        runtime_adj[f].sort()

    all_sccs = _tarjan_scc_iterative(all_files, runtime_adj)
    circular_sccs: list[dict[str, Any]] = []
    for comp in all_sccs:
        if len(comp) >= 2:
            comp_set = set(comp)
            cycle_edges: list[dict[str, Any]] = []
            for u in comp:
                for v in runtime_adj[u]:
                    if v in comp_set:
                        cycle_edges.extend(runtime_edge_lookup[(u, v)])
            cycle_edges.sort(key=lambda e: (e["from_file"], e["lineno"], e["to_file"]))
            circular_sccs.append({
                "files": comp,
                "modules": [graph.files[f].module for f in comp],
                "size": len(comp),
                "sample_cycle": _find_sample_cycle(comp, runtime_adj),
                "edges": cycle_edges,
            })

    # Also detect cycles that only exist when TYPE_CHECKING imports are included (informational)
    combined_adj: dict[str, list[str]] = {f: list(runtime_adj[f]) for f in all_files}
    for f in all_files:
        seen = set(combined_adj[f])
        for edge in graph.type_checking_import_edges.get(f, []):
            dst = edge["to_file"]
            if dst != f and dst not in seen:
                seen.add(dst)
                combined_adj[f].append(dst)
        combined_adj[f].sort()
    runtime_scc_sets = {tuple(c["files"]) for c in circular_sccs}
    type_checking_only_cycles: list[list[str]] = [
        comp
        for comp in _tarjan_scc_iterative(all_files, combined_adj)
        if len(comp) >= 2 and tuple(comp) not in runtime_scc_sets
    ]

    # 2. Reverse-Dependency Blast Radius (if target_symbol / target_file / targets provided)
    has_target = bool(
        (target_symbol is not None and str(target_symbol).strip())
        or (target_file is not None and str(target_file).strip())
        or (targets and len(targets) > 0)
    )

    blast_radius: dict[str, Any] = {
        "requested": has_target,
        "max_hops": max_hops,
        "seed_symbols": [],
        "seed_files": [],
        "callers": [],
        "affected_files": [],
        "affected_file_details": [],
        "affected_tests": [],
        "affected_test_functions": [],
    }

    if has_target:
        seed_symbols, seed_files, whole_file_seeds = _resolve_target_specs(
            graph, target_symbol, target_file, targets
        )
        blast_radius["seed_symbols"] = sorted(seed_symbols)
        blast_radius["seed_files"] = sorted(seed_files)

        # Reverse BFS on symbol call/reference graph up to max_hops
        # Each queue item: (node_id, hop, chain_from_seed)
        visited_sym_hop: dict[str, int] = {}
        visited_sym_path: dict[str, list[str]] = {}
        runtime_module_callers: set[str] = set()
        sym_queue: deque[tuple[str, int, list[str]]] = deque()

        for sid in sorted(seed_symbols):
            visited_sym_hop[sid] = 0
            visited_sym_path[sid] = [sid]
            sym_queue.append((sid, 0, [sid]))

        while sym_queue:
            cur_id, hop, path = sym_queue.popleft()
            if hop >= max_hops:
                continue
            for caller_id in sorted(graph.reverse_symbol_edges.get(cur_id, set())):
                edge_kinds = graph.symbol_edge_kinds.get((caller_id, cur_id), set())
                is_import_only_module = (
                    caller_id.endswith("::<module>") and edge_kinds == {"import"}
                )
                if caller_id.endswith("::<module>") and not is_import_only_module:
                    runtime_module_callers.add(caller_id)
                nxt_hop = hop + 1
                if caller_id not in visited_sym_hop:
                    visited_sym_hop[caller_id] = nxt_hop
                    nxt_path = path + [caller_id]
                    visited_sym_path[caller_id] = nxt_path
                    # Only expand further from real symbols or runtime module callers
                    if not is_import_only_module:
                        sym_queue.append((caller_id, nxt_hop, nxt_path))

        # Track which files already have at least one non-module symbol caller
        files_with_symbol_callers: set[str] = {
            cid.split("::", 1)[0]
            for cid, h in visited_sym_hop.items()
            if h >= 1 and cid in graph.symbols
        }

        callers_out: list[dict[str, Any]] = []
        affected_file_hop: dict[str, tuple[int, str, list[str]]] = {}
        affected_test_funcs: list[dict[str, Any]] = []

        for caller_id, hop in visited_sym_hop.items():
            if hop == 0:
                continue
            path_chain = visited_sym_path[caller_id]
            caller_file = caller_id.split("::", 1)[0]
            if caller_id in graph.symbols:
                sym = graph.symbols[caller_id]
                rec = {
                    "symbol_id": sym.symbol_id,
                    "file": sym.file,
                    "module": sym.module,
                    "name": sym.name,
                    "qualname": sym.qualname,
                    "kind": sym.kind,
                    "lineno": sym.lineno,
                    "hop": hop,
                    "path": path_chain,
                }
                callers_out.append(rec)
                if _is_test_file(sym.file) or sym.name.startswith("test_"):
                    affected_test_funcs.append(rec)
            else:
                # Include `<module>` in callers if it executes the symbol at import time
                # OR if no function/class/method in that file calls it (e.g., pure re-export module)
                if caller_id in runtime_module_callers or caller_file not in files_with_symbol_callers:
                    finfo = graph.files.get(caller_file)
                    rec = {
                        "symbol_id": caller_id,
                        "file": caller_file,
                        "module": finfo.module if finfo else "",
                        "name": "<module>",
                        "qualname": "<module>",
                        "kind": "module",
                        "lineno": 1,
                        "hop": hop,
                        "path": path_chain,
                    }
                    callers_out.append(rec)

            if caller_file not in seed_files:
                prev = affected_file_hop.get(caller_file)
                reason = "direct_caller" if hop == 1 else "transitive_caller"
                if prev is None or hop < prev[0]:
                    affected_file_hop[caller_file] = (hop, reason, path_chain)

        # File-level reverse BFS for whole-file targets AND modules executing target at import time
        file_bfs_seeds: list[tuple[str, int, list[str]]] = []
        for wf in whole_file_seeds:
            file_bfs_seeds.append((wf, 0, [wf]))
        for mod_caller_id in sorted(runtime_module_callers):
            hop = visited_sym_hop.get(mod_caller_id, 0)
            if hop >= 1:
                cfile = mod_caller_id.split("::", 1)[0]
                file_bfs_seeds.append((cfile, hop, [cfile]))

        visited_file_bfs: dict[str, int] = {}
        fqueue: deque[tuple[str, int, list[str]]] = deque()
        for fseed, start_hop, fpath in sorted(file_bfs_seeds, key=lambda x: (x[1], x[0])):
            if fseed not in visited_file_bfs or start_hop < visited_file_bfs[fseed]:
                visited_file_bfs[fseed] = start_hop
                fqueue.append((fseed, start_hop, fpath))

        while fqueue:
            cur_f, hop, fpath = fqueue.popleft()
            if hop >= max_hops:
                continue
            for importer in sorted(graph.reverse_file_deps.get(cur_f, set())):
                nxt_hop = hop + 1
                if importer not in visited_file_bfs or nxt_hop < visited_file_bfs[importer]:
                    visited_file_bfs[importer] = nxt_hop
                    nxt_path = fpath + [importer]
                    fqueue.append((importer, nxt_hop, nxt_path))
                    if importer not in seed_files:
                        prev = affected_file_hop.get(importer)
                        if prev is None or nxt_hop < prev[0]:
                            affected_file_hop[importer] = (nxt_hop, "importer", nxt_path)

        callers_out.sort(key=lambda c: (c["hop"], c["file"], c["lineno"], c["symbol_id"]))
        affected_test_funcs.sort(key=lambda c: (c["hop"], c["file"], c["lineno"], c["symbol_id"]))
        affected_files_sorted = sorted(affected_file_hop.keys())
        affected_tests_sorted = [f for f in affected_files_sorted if _is_test_file(f)]
        affected_file_details = [
            {
                "file": f,
                "hop": affected_file_hop[f][0],
                "reason": affected_file_hop[f][1],
                "is_test": _is_test_file(f),
                "path": affected_file_hop[f][2],
            }
            for f in sorted(affected_file_hop.keys(), key=lambda x: (affected_file_hop[x][0], x))
        ]

        blast_radius["callers"] = callers_out
        blast_radius["affected_files"] = affected_files_sorted
        blast_radius["affected_file_details"] = affected_file_details
        blast_radius["affected_tests"] = affected_tests_sorted
        blast_radius["affected_test_functions"] = affected_test_funcs

    healthy = (
        len(circular_sccs) == 0
        and len(self_imports) == 0
        and len(graph.unresolved_imports) == 0
        and len(graph.parse_errors) == 0
    )

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "impact_and_health",
        "repo_root": str(graph.repo_root),
        "file_count": len(graph.files),
        "symbol_count": len(graph.symbols),
        "blast_radius": blast_radius,
        # Top-level convenience mirrors for ergonomic caller access
        "callers": blast_radius["callers"],
        "affected_files": blast_radius["affected_files"],
        "affected_tests": blast_radius["affected_tests"],
        "health": {
            "healthy": healthy,
            "circular_import_count": len(circular_sccs),
            "circular_import_sccs": circular_sccs,
            "sccs": [c["files"] for c in circular_sccs],
            "self_imports": self_imports,
            "type_checking_only_cycles": type_checking_only_cycles,
            "unresolved_import_count": len(graph.unresolved_imports),
            "unresolved_imports": graph.unresolved_imports,
            "parse_errors": graph.parse_errors,
        },
        "sccs": [c["files"] for c in circular_sccs],
        "unresolved_imports": graph.unresolved_imports,
    }


# ---------------------------------------------------------------------------
# Mode 3: atomic_patch_and_verify (Transactional Patch + Isolated Gate + Rollback)
# ---------------------------------------------------------------------------
@dataclass
class _FileSnapshot:
    rel_path: str
    resolved_path: Path
    orig_bytes: bytes
    orig_sha256: str
    orig_mode: int
    staged_bytes: bytes = b""
    staged_sha256: str = ""
    unified_diff: str = ""


def _atomic_write_bytes(target_path: Path, data: bytes, mode: int) -> None:
    """Crash-safe atomic file write inside the target's own directory preserving permissions."""
    fd, tmp_name = tempfile.mkstemp(prefix=".rgpe_atomic_", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target_path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _normalize_verify_cmd(raw_cmd: Any) -> list[str] | None:
    if raw_cmd is None:
        return None
    if isinstance(raw_cmd, str):
        stripped = raw_cmd.strip()
        if not stripped:
            return None
        argv = shlex.split(stripped)
    elif isinstance(raw_cmd, list):
        if len(raw_cmd) == 0:
            return None
        if not all(isinstance(tok, str) and tok.strip() for tok in raw_cmd):
            raise ValueError("Every token in 'verify_cmd' list must be a non-empty string")
        argv = list(raw_cmd)
    else:
        raise ValueError("'verify_cmd' must be a list of strings or a command string")

    if not argv:
        return None

    # Normalize python/pytest invocations to the active Python interpreter for hermetic execution
    head = argv[0]
    if head in ("python", "python3"):
        argv = [sys.executable] + argv[1:]
    elif head == "pytest":
        argv = [sys.executable, "-m", "pytest"] + argv[1:]
    return argv


def _build_isolated_env(root_real: Path, scratch_dir: Path) -> dict[str, str]:
    """Construct a clean subprocess environment that never pollutes repo_root with bytecode."""
    env: dict[str, str] = {}
    for key in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "HOME", "USER"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPYCACHEPREFIX"] = str(scratch_dir / "pycache")
    env["TMPDIR"] = str(scratch_dir)
    env["TEMP"] = str(scratch_dir)
    env["TMP"] = str(scratch_dir)
    existing_pp = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root_real}{os.pathsep}{existing_pp}" if existing_pp else str(root_real)
    return env


def _run_subprocess_gate(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float,
) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "argv": argv,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "timed_out": False,
            "duration_ms": duration_ms,
            "stdout": _truncate_output(proc.stdout or ""),
            "stderr": _truncate_output(proc.stderr or ""),
        }
    except subprocess.TimeoutExpired as exc:
        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        out_raw = exc.stdout or ""
        err_raw = exc.stderr or ""
        if isinstance(out_raw, bytes):
            out_raw = out_raw.decode("utf-8", errors="replace")
        if isinstance(err_raw, bytes):
            err_raw = err_raw.decode("utf-8", errors="replace")
        return {
            "argv": argv,
            "passed": False,
            "returncode": None,
            "timed_out": True,
            "duration_ms": duration_ms,
            "stdout": _truncate_output(out_raw),
            "stderr": _truncate_output(
                f"Subprocess timed out after {timeout_sec:.2f}s\n{err_raw}".strip()
            ),
        }
    except OSError as exc:
        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "argv": argv,
            "passed": False,
            "returncode": None,
            "timed_out": False,
            "duration_ms": duration_ms,
            "stdout": "",
            "stderr": f"Failed to execute command {argv!r}: {exc}",
        }


def _normalize_patch_operations(raw_patches: Any) -> list[tuple[str, list[dict[str, Any]]]]:
    """Parse structured patch items into [(raw_path, [{search, replace, expected_count}, ...])]."""
    if not isinstance(raw_patches, list) or len(raw_patches) == 0:
        raise ValueError("Parameter 'patches' must be a non-empty list of patch objects")

    parsed: list[tuple[str, list[dict[str, Any]]]] = []
    for idx, item in enumerate(raw_patches):
        if not isinstance(item, dict):
            raise ValueError(f"Patch at index {idx} must be a JSON object")
        raw_path = item.get("path") or item.get("file") or item.get("file_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Patch at index {idx} is missing a non-empty 'path'")

        edits_list: list[dict[str, Any]] = []
        if "edits" in item:
            raw_edits = item["edits"]
            if not isinstance(raw_edits, list) or len(raw_edits) == 0:
                raise ValueError(f"Patch at index {idx} has empty or invalid 'edits' list")
            for eidx, ed in enumerate(raw_edits):
                if not isinstance(ed, dict):
                    raise ValueError(f"Patch[{idx}].edits[{eidx}] must be an object")
                search = ed.get("search", ed.get("old_text", ed.get("old_str")))
                replace = ed.get("replace", ed.get("new_text", ed.get("new_str")))
                if not isinstance(search, str) or search == "":
                    raise ValueError(f"Patch[{idx}].edits[{eidx}] 'search' must be a non-empty string")
                if not isinstance(replace, str):
                    raise ValueError(f"Patch[{idx}].edits[{eidx}] 'replace' must be a string")
                exp = _as_strict_int(ed.get("expected_count", 1), "expected_count", minimum=1)
                edits_list.append({"search": search, "replace": replace, "expected_count": exp})
        else:
            search = item.get("search", item.get("old_text", item.get("old_str")))
            replace = item.get("replace", item.get("new_text", item.get("new_str")))
            if not isinstance(search, str) or search == "":
                raise ValueError(f"Patch at index {idx} 'search' must be a non-empty string")
            if not isinstance(replace, str):
                raise ValueError(f"Patch at index {idx} 'replace' must be a string")
            exp = _as_strict_int(item.get("expected_count", 1), "expected_count", minimum=1)
            edits_list.append({"search": search, "replace": replace, "expected_count": exp})

        parsed.append((raw_path, edits_list))
    return parsed


def atomic_patch_and_verify(params: dict[str, Any]) -> dict[str, Any]:
    """Mode `atomic_patch_and_verify`: Transactional multi-file patch + test gate + bit-exact rollback."""
    root_real = _validate_repo_root(params.get("repo_root"))
    timeout_sec = _as_finite_float(params.get("timeout_sec", 30.0), "timeout_sec", minimum=0.1, maximum=300.0)
    dry_run = bool(params.get("dry_run", False))
    compile_check = bool(params.get("compile_check", True))
    verify_argv = _normalize_verify_cmd(params.get("verify_cmd"))
    patch_ops = _normalize_patch_operations(params.get("patches"))

    # ------------------------------------------------------------------
    # PHASE 1: Strict Path Sandboxing & Target Existence Check
    # (NEVER reads outside repo_root and NEVER writes a single byte on error)
    # ------------------------------------------------------------------
    ordered_resolved_ops: list[tuple[Path, str, list[dict[str, Any]]]] = []
    for raw_path, edits in patch_ops:
        try:
            resolved_path, rel_posix = _resolve_within_root(root_real, raw_path)
        except PathSandboxError as exc:
            return {
                "ok": False,
                "schema_version": SCHEMA_VERSION,
                "mode": "atomic_patch_and_verify",
                "error_type": "path_traversal_blocked",
                "error": str(exc),
                "committed": False,
                "rolled_back": False,
                "dry_run": dry_run,
                "files_written": 0,
            }
        if not resolved_path.exists() or not resolved_path.is_file():
            return {
                "ok": False,
                "schema_version": SCHEMA_VERSION,
                "mode": "atomic_patch_and_verify",
                "error_type": "target_file_not_found",
                "error": f"Target file does not exist inside repo_root: '{rel_posix}'",
                "committed": False,
                "rolled_back": False,
                "dry_run": dry_run,
                "files_written": 0,
            }
        ordered_resolved_ops.append((resolved_path, rel_posix, edits))

    # ------------------------------------------------------------------
    # PHASE 2: Exact Binary Snapshot & Full In-Memory Pre-Validation
    # (ALL targets & search blocks validated BEFORE writing a single byte)
    # ------------------------------------------------------------------
    snapshots: dict[Path, _FileSnapshot] = {}
    staged_texts: dict[Path, str] = {}
    file_order: list[Path] = []

    for resolved_path, rel_posix, _ in ordered_resolved_ops:
        if resolved_path not in snapshots:
            raw_bytes = resolved_path.read_bytes()
            orig_mode = os.stat(resolved_path).st_mode & 0o7777
            try:
                decoded = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                return {
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "mode": "atomic_patch_and_verify",
                    "error_type": "non_utf8_file",
                    "error": f"Cannot patch non-UTF-8 file '{rel_posix}': {exc}",
                    "committed": False,
                    "rolled_back": False,
                    "dry_run": dry_run,
                    "files_written": 0,
                }
            snapshots[resolved_path] = _FileSnapshot(
                rel_path=rel_posix,
                resolved_path=resolved_path,
                orig_bytes=raw_bytes,
                orig_sha256=_sha256_bytes(raw_bytes),
                orig_mode=orig_mode,
            )
            staged_texts[resolved_path] = decoded
            file_order.append(resolved_path)

    for patch_idx, (resolved_path, rel_posix, edits) in enumerate(ordered_resolved_ops):
        cur_text = staged_texts[resolved_path]
        for edit_idx, ed in enumerate(edits):
            search = ed["search"]
            replace = ed["replace"]
            expected = ed["expected_count"]
            actual_count = cur_text.count(search)
            if actual_count == 0:
                return {
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "mode": "atomic_patch_and_verify",
                    "error_type": "search_not_found",
                    "error": (
                        f"Pre-validation failed for '{rel_posix}' (patch {patch_idx}, edit {edit_idx}): "
                        f"search block not found (0 occurrences)"
                    ),
                    "file": rel_posix,
                    "patch_index": patch_idx,
                    "edit_index": edit_idx,
                    "committed": False,
                    "rolled_back": False,
                    "dry_run": dry_run,
                    "files_written": 0,
                }
            if actual_count != expected:
                return {
                    "ok": False,
                    "schema_version": SCHEMA_VERSION,
                    "mode": "atomic_patch_and_verify",
                    "error_type": "ambiguous_match",
                    "error": (
                        f"Pre-validation failed for '{rel_posix}' (patch {patch_idx}, edit {edit_idx}): "
                        f"expected {expected} occurrence(s) of search block, found {actual_count}"
                    ),
                    "file": rel_posix,
                    "patch_index": patch_idx,
                    "edit_index": edit_idx,
                    "expected_count": expected,
                    "actual_count": actual_count,
                    "committed": False,
                    "rolled_back": False,
                    "dry_run": dry_run,
                    "files_written": 0,
                }
            cur_text = cur_text.replace(search, replace, expected)
        staged_texts[resolved_path] = cur_text

    unified_diffs: list[str] = []
    for p in file_order:
        snap = snapshots[p]
        orig_text = snap.orig_bytes.decode("utf-8")
        new_text = staged_texts[p]
        snap.staged_bytes = new_text.encode("utf-8")
        snap.staged_sha256 = _sha256_bytes(snap.staged_bytes)
        diff_str = "".join(
            difflib.unified_diff(
                orig_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{snap.rel_path}",
                tofile=f"b/{snap.rel_path}",
            )
        )
        snap.unified_diff = diff_str
        if diff_str:
            unified_diffs.append(diff_str)

    # ------------------------------------------------------------------
    # PHASE 3: Transactional Apply -> Isolated Verification -> Commit or Bit-Exact Rollback
    # ------------------------------------------------------------------
    def _rollback_all() -> tuple[bool, list[dict[str, Any]]]:
        """Restore EVERY touched file bit-for-bit and re-hash disk bytes to prove parity."""
        rollback_entries: list[dict[str, Any]] = []
        all_exact = True
        for p in file_order:
            snap = snapshots[p]
            _atomic_write_bytes(snap.resolved_path, snap.orig_bytes, snap.orig_mode)
            disk_bytes = snap.resolved_path.read_bytes()
            post_sha = _sha256_bytes(disk_bytes)
            exact = (post_sha == snap.orig_sha256) and (len(disk_bytes) == len(snap.orig_bytes))
            if not exact:
                all_exact = False
            rollback_entries.append({
                "path": snap.rel_path,
                "pre_sha256": snap.orig_sha256,
                "post_rollback_sha256": post_sha,
                "pre_bytes": len(snap.orig_bytes),
                "post_rollback_bytes": len(disk_bytes),
                "bit_exact_match": exact,
            })
        return all_exact, rollback_entries

    py_compile_res: dict[str, Any] | None = None
    verify_res: dict[str, Any] | None = None
    failed_stage: str | None = None
    error_traceback = ""

    written_any = False
    try:
        # Apply staged writes atomically per file
        for p in file_order:
            snap = snapshots[p]
            _atomic_write_bytes(snap.resolved_path, snap.staged_bytes, snap.orig_mode)
            written_any = True

        # Run isolated verification gates using a self-cleaning temp scratch dir for pycache/tmp
        with tempfile.TemporaryDirectory(prefix="rgpe_verify_") as tmp_str:
            scratch_dir = Path(tmp_str)
            (scratch_dir / "pycache").mkdir(parents=True, exist_ok=True)
            iso_env = _build_isolated_env(root_real, scratch_dir)

            # Gate 1: `python3 -m py_compile` on all touched `.py` files
            touched_py = [snapshots[p].rel_path for p in file_order if snapshots[p].rel_path.endswith(".py")]
            if compile_check and touched_py:
                py_compile_res = _run_subprocess_gate(
                    [sys.executable, "-m", "py_compile", *touched_py],
                    cwd=root_real,
                    env=iso_env,
                    timeout_sec=timeout_sec,
                )
                if not py_compile_res["passed"]:
                    failed_stage = "py_compile"
                    error_traceback = "\n".join(
                        part for part in (py_compile_res["stderr"], py_compile_res["stdout"]) if part
                    ).strip()
            else:
                py_compile_res = {
                    "skipped": True,
                    "passed": True,
                    "checked_files": touched_py,
                }

            # Gate 2: Optional caller-provided verification command (`pytest`, `unittest`, etc.)
            if failed_stage is None and verify_argv is not None:
                run_argv = list(verify_argv)
                # Redirect pytest's cache_dir into scratch_dir so repo_root stays spotless on dry_run/rollback
                is_pytest_cmd = (
                    (len(run_argv) >= 3 and run_argv[1] == "-m" and run_argv[2] == "pytest")
                    or (Path(run_argv[0]).name == "pytest")
                )
                has_cache_opt = any(
                    "cache_dir=" in tok or tok == "no:cacheprovider" for tok in run_argv
                )
                if is_pytest_cmd and not has_cache_opt:
                    insert_at = 3 if (len(run_argv) >= 3 and run_argv[1] == "-m" and run_argv[2] == "pytest") else 1
                    run_argv[insert_at:insert_at] = ["-o", f"cache_dir={scratch_dir / 'pytest_cache'}"]

                verify_res = _run_subprocess_gate(
                    run_argv,
                    cwd=root_real,
                    env=iso_env,
                    timeout_sec=timeout_sec,
                )
                if not verify_res["passed"]:
                    failed_stage = "verify_cmd"
                    error_traceback = "\n".join(
                        part for part in (verify_res["stdout"], verify_res["stderr"]) if part
                    ).strip()
            elif verify_argv is None:
                verify_res = {
                    "skipped": True,
                    "passed": True,
                }
    except BaseException as exc:
        if written_any:
            _rollback_all()
        raise exc

    verification_passed = failed_stage is None

    # Rollback on ANY verification failure OR when dry_run=True
    if (not verification_passed) or dry_run:
        rb_verified, rb_files = _rollback_all()
        rollback_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "repo_root": str(root_real),
            "rollback_verified": rb_verified,
            "files": rb_files,
        }
        rb_canonical = json.dumps(rollback_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        rollback_payload["rollback_receipt_sha256"] = _sha256_bytes(rb_canonical)

        return {
            "ok": bool(dry_run and verification_passed and rb_verified),
            "schema_version": SCHEMA_VERSION,
            "mode": "atomic_patch_and_verify",
            "repo_root": str(root_real),
            "dry_run": dry_run,
            "committed": False,
            "rolled_back": True,
            "rollback_verified": rb_verified,
            "verification_passed": verification_passed,
            "failed_stage": failed_stage,
            "error": (
                f"Patch verification failed at stage '{failed_stage}'; all {len(file_order)} file(s) rolled back bit-for-bit"
                if failed_stage
                else None
            ),
            "error_traceback": error_traceback,
            "py_compile": py_compile_res,
            "verify_cmd": verify_res,
            "rollback_receipt": rollback_payload,
            "files": rb_files,
            "unified_diff": _truncate_output("\n".join(unified_diffs)),
        }

    # All verification gates passed & dry_run=False -> Seal commit receipt from ACTUAL on-disk bytes!
    committed_files: list[dict[str, Any]] = []
    disk_parity_ok = True
    for p in file_order:
        snap = snapshots[p]
        disk_bytes = snap.resolved_path.read_bytes()
        disk_sha = _sha256_bytes(disk_bytes)
        if disk_sha != snap.staged_sha256:
            disk_parity_ok = False
        committed_files.append({
            "path": snap.rel_path,
            "pre_sha256": snap.orig_sha256,
            "post_sha256": disk_sha,
            "pre_bytes": len(snap.orig_bytes),
            "post_bytes": len(disk_bytes),
            "changed": snap.orig_sha256 != disk_sha,
        })

    if not disk_parity_ok:
        # Defensive guard: if something externally mutated a file mid-commit, roll back immediately
        rb_verified, rb_files = _rollback_all()
        return {
            "ok": False,
            "schema_version": SCHEMA_VERSION,
            "mode": "atomic_patch_and_verify",
            "error_type": "post_commit_parity_mismatch",
            "error": "On-disk bytes differed from staged patch after verification; rolled back",
            "committed": False,
            "rolled_back": True,
            "rollback_verified": rb_verified,
            "files": rb_files,
        }

    ts_utc = datetime.now(timezone.utc).isoformat()
    receipt_body = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": ts_utc,
        "repo_root": str(root_real),
        "file_count": len(committed_files),
        "files": committed_files,
        "py_compile_passed": bool(py_compile_res and py_compile_res.get("passed")),
        "verify_cmd_passed": bool(verify_res and verify_res.get("passed")),
        "verify_cmd_argv": verify_argv,
    }
    receipt_canonical = json.dumps(receipt_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt_sha256 = _sha256_bytes(receipt_canonical)
    receipt = {
        **receipt_body,
        "receipt_sha256": receipt_sha256,
    }

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "mode": "atomic_patch_and_verify",
        "repo_root": str(root_real),
        "dry_run": False,
        "committed": True,
        "rolled_back": False,
        "rollback_verified": None,
        "verification_passed": True,
        "failed_stage": None,
        "py_compile": py_compile_res,
        "verify_cmd": verify_res,
        "receipt": receipt,
        "files": committed_files,
        "unified_diff": _truncate_output("\n".join(unified_diffs)),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers (matching optimization_graph_oracle & frontier_science_math_oracle)
# ---------------------------------------------------------------------------
def tool_repo_graph_and_patch_engine(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching `tool_optimization_graph_oracle` style."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").strip().lower()
        if m == "build_repo_map":
            return build_repo_map(params)
        if m == "impact_and_health":
            return analyze_impact_and_health(params)
        if m == "atomic_patch_and_verify":
            return atomic_patch_and_verify(params)
        return {
            "ok": False,
            "error": (
                f"Unknown repo_graph_and_patch_engine mode '{mode}'; expected one of: "
                "build_repo_map, impact_and_health, atomic_patch_and_verify"
            ),
        }
    except PathSandboxError as exc:
        return {"ok": False, "error_type": "path_traversal_blocked", "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_repo_graph_and_patch_engine(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting JSON string or dict (`{mode, params}` or flat)."""
    try:
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Invalid JSON tool arguments: {exc}"}
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode") or payload.get("action") or "").strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload and payload["params"] is not None:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_repo_graph_and_patch_engine(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Repository AST Call-Graph, Repo-Map & Atomic Multi-File Patch Verifier (Tool #17)"
    )
    parser.add_argument(
        "--mode",
        choices=["build_repo_map", "impact_and_health", "atomic_patch_and_verify"],
        required=True,
    )
    parser.add_argument("--params-json", default="{}", help="JSON object of mode parameters")
    ns = parser.parse_args(argv)
    res = run_repo_graph_and_patch_engine({"mode": ns.mode, "params": ns.params_json})
    print(json.dumps(res, indent=2, sort_keys=False))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
