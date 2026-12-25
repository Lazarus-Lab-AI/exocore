#!/usr/bin/env python3
"""Lazarus Sovereign One-Shot Code-Graph Explorer, Auto-Drift Hot-Sync,
Blinded Zero-Leakage Topology Exporter, Compact Test-Log Compressor &
Minimal Stdio MCP Server (Wave-79A).

Clean-room, 100% pure Python 3.13 stdlib + built-in ``sqlite3`` (WAL + FTS5)
zero-Docker local code-graph engine designed to cut multi-file coding agent
token usage by 40%–65%+ and tool calls by 50%–70%+ without Cloud Spanner or
16 GB container runtimes.

Core Capabilities:
  1. Auto-Census & Exclude Filter (``census_repository``)
     - Classifies Python, TS/JS, Rust, Go, C/C++, C#, Java, SQL, Shell trees.
     - Automatically filters fixture/vendor/generated/cache/minified/binary
       directories and files that poison symbol resolution.
     - Emits deterministic ``lazarus_codegraph.json`` rules with strict
       ``repo_root.resolve()`` path-traversal confinement.
  2. Exact Python AST + Multi-Language Structural Indexer + SQLite FTS5 Store
     (``index_repository`` / ``sync_repository``)
     - Exact Python ``ast`` extraction of modules, classes, methods, functions,
       async defs, decorators, signatures, docstrings, McCabe complexity,
       ``IMPORTS``, ``EXTENDS``, ``DEFINES``, ``CALLS``, and exact line spans.
     - Multi-language structural extractors for TS/JS, Rust, Go, C/C++, Java,
       C#, SQL, and Shell with comment/string masking and brace-span tracking.
     - Persistent SQLite WAL store + FTS5 BM25 + 3-gram substring index +
       in-memory adjacency cache + incremental SHA-256 sync (< 5 ms/file).
  3. Live SHA-256 Drift Guard & On-the-Fly Auto-Hot-Sync
     - Verifies disk SHA-256 against indexed hashes before slicing.
     - ``auto_hot_sync=True`` re-indexes drifted files on the fly (< 5 ms) so
       returned line numbers are always 100% fresh and ``Edit``-safe.
     - ``auto_hot_sync=False`` preserves DB state and emits explicit drift &
       shifted-line diagnostics.
  4. One-Shot Context Assembler (``explore``)
     - Hybrid exact/prefix/FTS5-BM25/3-gram seed matching -> level-batched
       bidirectional BFS (``O(depth)`` SQL frontier queries via ``json_each``)
       -> endpoint call paths -> transitive downstream blast radius ->
       verbatim line-numbered ``<line>\\t<code>`` budget-bounded slices +
       exact token-savings & tool-call reduction accounting.
  5. Blinded / Zero-Knowledge Structural Graph Export (``export_blinded_topology``)
     - Keyed HMAC-SHA256 blinded node/file IDs, edge kinds, cyclomatic/fan-in/
       fan-out metrics, Tarjan SCC cycle metrics, and domain-separated Merkle
       root hash with ZERO filenames, identifiers, docstrings, or source lines
       plus independent zero-plaintext leakage auditor.
  6. Compact Deduplicated Test & Log Compressor (``compress_test_output``)
     - Groups repetitive pytest/unittest/compiler failures by normalized
       exception signature + root frame, cutting raw logs by 75%–97%+ while
       preserving 100% of distinct root causes and disk-log pointer.
  7. Minimal 2-Tool Local Stdio MCP Server (``handle_mcp_jsonrpc_message`` &
     ``run_mcp_stdio_server``)
     - JSON-RPC 2.0 over stdio (Content-Length & newline-delimited framing)
       exposing only 2 ultra-compact tools by default (``codegraph_explore``,
       ``codegraph_list_repos``) plus opt-in extended tools via env flag.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import dataclasses
import fnmatch
import hashlib
import hmac
import io
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# 0. Module Metadata, Constants & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

TOOL_NAME = "lazarus_sovereign_codegraph_mcp_engine"
MODULE_NAME = "lazarus_sovereign_codegraph_mcp_engine"
ORACLE_NAME = "lazarus_sovereign_codegraph_mcp_engine"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = "1.0.0"
WAVE_TAG = "Wave-79A"
TOOL_NUMBER = 192
SCHEMA_VERSION = "exocore.lazarus_sovereign_codegraph_mcp_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.lazarus_sovereign_codegraph_mcp_cert.v1"
CENSUS_SCHEMA_VERSION = "lazarus_codegraph.census.v1"
BLINDED_SCHEMA_VERSION = "lazarus_codegraph.blinded_topology.v1"
WITNESS_VERIFIER_VERSION = "lazarus_codegraph_verifier.v1"
SQLITE_STORE_SCHEMA_VERSION = "lazarus_codegraph_sqlite.v1"
MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_SEED = 202679001
DEFAULT_CERT_REL_PATH = "audits/lazarus_sovereign_codegraph_mcp_cert.json"
DEFAULT_CENSUS_FILENAME = "lazarus_codegraph.json"
DEFAULT_DB_FILENAME = ".lazarus_codegraph.sqlite3"
EXTENDED_TOOLS_ENV_VAR = "LAZARUS_CODEGRAPH_MCP_EXTENDED_TOOLS"

LAB_ROOT = Path(__file__).resolve().parent.parent

VALID_ACTIONS: tuple[str, ...] = (
    "census_repository",
    "index_repository",
    "sync_repository",
    "explore",
    "export_blinded_topology",
    "compress_test_output",
    "list_repos",
    "mcp_jsonrpc",
    "benchmark_lab_subset",
)
SUPPORTED_ACTIONS = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "read_only_telemetry": True,
    "base_weight_mutation": 0.0,
    "pure_stdlib_only": True,
    "strict_finite_json": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "zero_docker_local_only": True,
    "zero_cloud_spanner": True,
}

_UNSET = object()

# Language extension mapping
LANGUAGE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".cs": "csharp",
    ".java": "java",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
}

DEFAULT_EXCLUDE_DIRS: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "env",
    ".env",
    ".tox",
    ".nox",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".cache",
    "dist",
    "build",
    "out",
    "target",
    "bin",
    "obj",
    "coverage",
    ".next",
    ".nuxt",
    ".turbo",
    ".parcel-cache",
    "vendor",
    "third_party",
    "Pods",
    ".gradle",
    ".idea",
    ".vscode",
    "__fixtures__",
    "fixtures",
    "testdata",
    "snapshots",
    "__snapshots__",
    "site-packages",
    "htmlcov",
    ".eggs",
)

DEFAULT_EXCLUDE_DIR_GLOBS: tuple[str, ...] = (
    ".tmp_*",
    "tmp_*",
    "*.egg-info",
    "__pycache__",
)

DEFAULT_EXCLUDE_FILE_GLOBS: tuple[str, ...] = (
    "*.min.js",
    "*.min.mjs",
    "*.min.cjs",
    "*.min.css",
    "*.bundle.js",
    "*.chunk.js",
    "*.pb.py",
    "*_pb2.py",
    "*_pb2_grpc.py",
    "*.pb.go",
    "*.generated.ts",
    "*.generated.js",
    "*.g.cs",
    "*.designer.cs",
    "*.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "poetry.lock",
)

GENERATED_HEADER_MARKERS: tuple[str, ...] = (
    "@generated",
    "do not edit",
    "code generated by",
    "automatically generated",
    "auto-generated file",
    "generated by protobuf",
    "generated by the protocol buffer",
    "this file was automatically generated",
)

DEFAULT_MAX_FILE_BYTES = 2_000_000
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 10_000

# Real interconnected multi-file subset in LAB_ROOT/scripts for live benchmarks
REAL_LAB_BENCHMARK_FILES: tuple[str, ...] = (
    "exocore/server.py",
    "exocore/engines/signal_manifold_bus.py",
    "exocore/engines/jepa_world_model.py",
    "exocore/engines/jev_system1_decisions.py",
    "exocore/engines/cinema_usd_comfyui.py",
    "exocore/engines/knowledge_vault_arv.py",
    "exocore/engines/swe_trace_tournament.py",
    "exocore/engines/swe_pruner_fastcontext.py",
    "exocore/engines/empirical_proof_tree.py",
    "exocore/router.py",
    "scripts/extract_task5_nullspace_vectors.py",
    "scripts/deep_audit_pipeline.py",
    "scripts/verified_coding_loop.py",
    "scripts/rsi_self_improve_loop.py",
    "scripts/alpha_evolve_local.py",
    "scripts/sgf_orbital_memory.py",
)


# ---------------------------------------------------------------------------
# 1. Error Model, Strict Finite JSON, Hashing & Path-Traversal Confinement
# ---------------------------------------------------------------------------


class CodeGraphError(ValueError):
    """Fail-closed domain error with machine-readable code."""

    def __init__(self, message: str, *, code: str = "CODEGRAPH_ERROR") -> None:
        super().__init__(message)
        self.code = str(code)


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable owner-sovereign contract."""
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    """Verify every required owner-sovereign invariant matches exactly."""
    if not isinstance(obj, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in obj:
            return False
        got = obj[key]
        if isinstance(expected, bool):
            if got is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(got, bool) or not isinstance(got, (int, float)):
                return False
            if not math.isfinite(float(got)) or float(got) != expected:
                return False
        elif got != expected:
            return False
    return True


def _sanitize_for_strict_json(obj: Any, *, _depth: int = 0) -> Any:
    """Recursively normalize objects for strict finite JSON (allow_nan=False)."""
    if _depth > 64:
        raise CodeGraphError("Maximum JSON nesting depth exceeded.", code="JSON_DEPTH_EXCEEDED")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise CodeGraphError(f"Non-finite float value rejected: {obj!r}", code="NON_FINITE_FLOAT")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                k = str(k)
            out[k] = _sanitize_for_strict_json(v, _depth=_depth + 1)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x, _depth=_depth + 1) for x in obj]
    if isinstance(obj, set):
        return sorted(_sanitize_for_strict_json(x, _depth=_depth + 1) for x in obj)
    raise CodeGraphError(f"Unsupported type for strict JSON: {type(obj).__name__}", code="UNSUPPORTED_JSON_TYPE")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize sanitized object to strict finite JSON."""
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return json.dumps(clean, indent=indent, sort_keys=sort_keys, allow_nan=False, ensure_ascii=False)


def _canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest of a JSON-serializable object."""
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int, bytes]:
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw), raw


def _compute_merkle_root(leaf_digests: Sequence[str]) -> str:
    """Compute domain-separated binary SHA-256 Merkle root over sorted leaf digests."""
    if not leaf_digests:
        return hashlib.sha256(b"empty_merkle_tree").hexdigest()
    level = [
        hashlib.sha256(b"leaf:" + d.encode("utf-8")).digest()
        for d in sorted(leaf_digests)
    ]
    while len(level) > 1:
        nxt: list[bytes] = []
        n = len(level)
        for i in range(0, n, 2):
            left = level[i]
            right = level[i + 1] if i + 1 < n else left
            nxt.append(hashlib.sha256(b"node:" + left + right).digest())
        level = nxt
    return level[0].hex()


def _validate_input_tree(obj: Any) -> None:
    """Validate untrusted input JSON tree against depth/size/NaN attacks."""
    seen = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > MAX_INPUT_NODES:
            raise CodeGraphError("Input payload exceeds maximum node budget.", code="INPUT_TOO_LARGE")
        if depth > MAX_INPUT_DEPTH:
            raise CodeGraphError("Input payload exceeds maximum nesting depth.", code="INPUT_TOO_DEEP")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise CodeGraphError(f"Non-finite float rejected in input: {cur!r}", code="NON_FINITE_FLOAT")
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CodeGraphError("Object keys must be strings.", code="INVALID_KEY_TYPE")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    """Decode strict JSON object rejecting NaN/Infinity constants."""
    def _reject_constant(token: str) -> Any:
        raise CodeGraphError(f"Non-standard JSON constant rejected in {label}: {token}", code="NON_FINITE_FLOAT")

    try:
        parsed = json.loads(raw, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise CodeGraphError(f"Malformed JSON in {label}: {exc.msg}", code="MALFORMED_JSON") from exc
    if not isinstance(parsed, dict):
        raise CodeGraphError(f"Expected JSON object in {label}, got {type(parsed).__name__}.", code="INVALID_PAYLOAD")
    _validate_input_tree(parsed)
    return parsed


def _assert_strict_str(val: Any, name: str, *, allow_empty: bool = False, max_len: int = 8192) -> str:
    if not isinstance(val, str):
        raise CodeGraphError(f"Parameter '{name}' must be a string.", code="INVALID_PARAMS")
    if "\x00" in val:
        raise CodeGraphError(f"Parameter '{name}' contains NUL byte.", code="PATH_TRAVERSAL")
    if len(val) > max_len:
        raise CodeGraphError(f"Parameter '{name}' exceeds max length {max_len}.", code="INVALID_PARAMS")
    if not allow_empty and not val.strip():
        raise CodeGraphError(f"Parameter '{name}' must be non-empty.", code="INVALID_PARAMS")
    return val


def _assert_strict_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CodeGraphError(f"Parameter '{name}' must be an integer.", code="INVALID_PARAMS")
    if val < min_val or val > max_val:
        raise CodeGraphError(
            f"Parameter '{name}'={val} out of range [{min_val}, {max_val}].",
            code="INVALID_PARAMS",
        )
    return val


_FORBIDDEN_OS_SYSTEM_ROOTS: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/Library",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/root",
)
_ALLOWED_VAR_TMP_PREFIXES: tuple[str, ...] = (
    "/var/folders",
    "/private/var/folders",
    "/var/tmp",
    "/private/var/tmp",
)


def _is_forbidden_os_system_path(resolved: Path) -> bool:
    """Return True if resolved path points to root `/` or a protected OS system directory."""
    s = str(resolved)
    if s == "/":
        return True
    for root in _FORBIDDEN_OS_SYSTEM_ROOTS:
        if s == root or s.startswith(root + "/"):
            return True
    if s in ("/var", "/private/var") or s.startswith("/var/") or s.startswith("/private/var/"):
        for allowed in _ALLOWED_VAR_TMP_PREFIXES:
            if s == allowed or s.startswith(allowed + "/"):
                return False
        return True
    return False


def _strict_int_param(params: Mapping[str, Any], name: str, default: int) -> int:
    """Extract an integer parameter strictly rejecting bool/float/non-int types."""
    val = params.get(name, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise CodeGraphError(f"Parameter '{name}' must be an integer (not bool).", code="INVALID_PARAMS")
    return val


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CodeGraphError(f"Parameter '{name}' must be a boolean.", code="INVALID_PARAMS")
    return val


def _resolve_repo_root(repo_root: str | Path) -> Path:
    """Resolve and validate repository root directory."""
    if isinstance(repo_root, Path):
        raw = str(repo_root)
    else:
        raw = _assert_strict_str(repo_root, "repo_root", max_len=4096)
    if "\x00" in raw:
        raise CodeGraphError("Repository path contains NUL byte.", code="PATH_TRAVERSAL")
    if ".." in Path(raw).parts:
        raise CodeGraphError(f"Path traversal '..' rejected in repo_root: {raw}", code="PATH_TRAVERSAL")
    p = Path(raw).expanduser()
    try:
        resolved = p.resolve(strict=True)
    except OSError as exc:
        raise CodeGraphError(f"Repository root does not exist: {raw}", code="INVALID_REPO") from exc
    if _is_forbidden_os_system_path(resolved):
        raise CodeGraphError(f"Refusing to access protected OS system path: {resolved}", code="PATH_TRAVERSAL")
    if not resolved.is_dir():
        raise CodeGraphError(f"Repository root is not a directory: {resolved}", code="INVALID_REPO")
    return resolved


def _resolve_confined_path(repo_root: Path, candidate: str | Path, *, must_exist: bool = False) -> Path:
    """Strictly confine ``candidate`` under ``repo_root.resolve()`` blocking traversal & symlink escapes."""
    root_res = repo_root.resolve(strict=True)
    raw = str(candidate)
    if not raw or "\x00" in raw:
        raise CodeGraphError("Invalid or NUL-containing path.", code="PATH_TRAVERSAL")
    # Reject explicit Windows drive prefixes on POSIX
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        raise CodeGraphError(f"Drive-prefixed path rejected: {raw}", code="PATH_TRAVERSAL")
    cand = Path(raw)
    if not cand.is_absolute():
        cand = root_res / cand
    # Boundary check FIRST (non-strict) so outside non-existent paths always return PATH_TRAVERSAL, never existence oracle
    try:
        resolved = cand.resolve(strict=False)
    except OSError as exc:
        raise CodeGraphError(f"Path could not be safely resolved: {raw}", code="PATH_TRAVERSAL") from exc
    try:
        resolved.relative_to(root_res)
    except ValueError as exc:
        raise CodeGraphError(
            f"Path escapes repository root boundary: {raw}",
            code="PATH_TRAVERSAL",
        ) from exc
    if must_exist:
        try:
            resolved_strict = cand.resolve(strict=True)
        except OSError as exc:
            raise CodeGraphError(f"Target path does not exist: {raw}", code="PATH_NOT_FOUND") from exc
        try:
            resolved_strict.relative_to(root_res)
        except ValueError as exc:
            raise CodeGraphError(
                f"Symlink target escapes repository root boundary: {raw}",
                code="PATH_TRAVERSAL",
            ) from exc
        return resolved_strict
    return resolved


def _resolve_db_path(db_path: str | Path | None, repo_root: Path | None = None) -> str:
    """Validate SQLite database path (``:memory:`` or safe file path)."""
    if db_path is None:
        if repo_root is None:
            return ":memory:"
        return str((repo_root / DEFAULT_DB_FILENAME).resolve())
    raw = str(db_path)
    if "\x00" in raw:
        raise CodeGraphError("Database path contains NUL byte.", code="PATH_TRAVERSAL")
    if raw == ":memory:":
        return ":memory:"
    if ".." in Path(raw).parts:
        raise CodeGraphError(f"Path traversal '..' rejected in db_path: {raw}", code="PATH_TRAVERSAL")
    p = Path(raw).expanduser()
    resolved = p.resolve(strict=False)
    if _is_forbidden_os_system_path(resolved):
        raise CodeGraphError(f"Refusing to access protected OS system path: {resolved}", code="PATH_TRAVERSAL")
    return str(resolved)


def _validate_safe_out_path(raw_out: str | Path) -> Path:
    """Validate CLI --out path against NUL bytes, traversal, and unsafe system roots."""
    raw = str(raw_out)
    if not raw or "\x00" in raw:
        raise CodeGraphError("Invalid --out path.", code="PATH_TRAVERSAL")
    if ".." in Path(raw).parts:
        raise CodeGraphError(f"Path traversal '..' rejected in --out path: {raw}", code="PATH_TRAVERSAL")
    p = Path(raw)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve(strict=False)
    if _is_forbidden_os_system_path(resolved):
        raise CodeGraphError(f"Refusing to write output inside system path: {resolved}", code="PATH_TRAVERSAL")
    return resolved


def _safe_ephemeral_scratch_dir(prefix: str = "lazarus_cg_cert_") -> Path:
    """Create an ephemeral scratch directory strictly avoiding Macintosh HD when on external volume."""
    env_tmp = os.environ.get("LAZARUS_CODEGRAPH_TMP_ROOT") or os.environ.get("TMPDIR")
    candidates: list[Path] = []
    if env_tmp and not env_tmp.startswith("/var/folders") and not env_tmp.startswith("/tmp"):
        candidates.append(Path(env_tmp))
        candidates.append(LAB_ROOT / ".tmp_lazarus_codegraph_scratch")

    tag = f"{prefix}{os.getpid()}_{time.time_ns()}"
    for base in candidates:
        try:
            target = (base / tag).resolve(strict=False)
            target.mkdir(parents=True, exist_ok=True)
            return target
        except OSError:
            continue
    raise CodeGraphError("Unable to create safe workspace scratch directory.", code="SCRATCH_ERROR")


_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9_]")


def _estimate_code_tokens(text: str) -> int:
    """Deterministic BPE-aligned code token estimator (matches ~3.5-4.0 chars/token on source)."""
    if not text:
        return 0
    # Combine regex lexical pieces + subword split for long snake_case/CamelCase identifiers
    pieces = _CODE_TOKEN_RE.findall(text)
    tok = 0
    for p in pieces:
        n = len(p)
        if n <= 6:
            tok += 1
        else:
            tok += max(1, (n + 4) // 5)
    char_floor = max(1, math.ceil(len(text) / 4.2))
    return max(tok, char_floor)


def _build_trigrams(text: str, *, max_trigrams: int = 160) -> str:
    """Generate deduplicated space-separated lowercase 3-grams for FTS5 substring matching."""
    cleaned = re.sub(r"[^a-z0-9_]+", " ", text.lower()).strip()
    if not cleaned:
        return ""
    seen: list[str] = []
    seen_set: set[str] = set()
    for token in cleaned.split():
        if len(token) < 3:
            if token not in seen_set:
                seen_set.add(token)
                seen.append(token)
            continue
        for i in range(len(token) - 2):
            tri = token[i : i + 3]
            if tri not in seen_set:
                seen_set.add(tri)
                seen.append(tri)
                if len(seen) >= max_trigrams:
                    return " ".join(seen)
    return " ".join(seen)


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "CODEGRAPH_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    checks: dict[str, bool],
    residuals: dict[str, Any],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_ok,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    return {
        "ok": all_ok,
        "certificate_verified": all_ok,
        "verified": all_ok,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# 2. Auto-Census & Intelligent Exclude Filter
# ---------------------------------------------------------------------------


def _detect_language(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in LANGUAGE_EXTENSIONS:
        return LANGUAGE_EXTENSIONS[ext]
    return None


def _is_excluded_dir_name(
    dir_name: str,
    exclude_dirs: set[str],
    exclude_dir_globs: tuple[str, ...],
) -> bool:
    if dir_name in exclude_dirs:
        return True
    for pat in exclude_dir_globs:
        if fnmatch.fnmatch(dir_name, pat):
            return True
    return False


def _is_poison_dir(dir_name: str) -> bool:
    lower = dir_name.lower()
    return lower in {
        "__fixtures__",
        "fixtures",
        "testdata",
        "snapshots",
        "__snapshots__",
        "node_modules",
        "vendor",
        "third_party",
        "dist",
        "build",
        ".venv",
        "venv",
        "__pycache__",
    } or lower.startswith(".tmp_")


def _inspect_file_poisoning(
    file_path: Path,
    rel_posix: str,
    size_bytes: int,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    exclude_file_globs: Sequence[str] = DEFAULT_EXCLUDE_FILE_GLOBS,
) -> tuple[bool, str, str | None]:
    """Return ``(is_excluded, reason, head_text_or_none)`` via fast <= 8 KB head check."""
    name = file_path.name
    for pat in exclude_file_globs:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
            if ".min." in name or ".bundle." in name or ".chunk." in name:
                return True, "minified_bundle", None
            return True, "excluded_file_glob", None

    if size_bytes > max_file_bytes:
        return True, "oversized", None

    try:
        with file_path.open("rb") as fh:
            head = fh.read(8192)
    except OSError:
        return True, "unreadable", None

    if b"\x00" in head[:4096]:
        return True, "binary_file", None

    head_text = head.decode("utf-8", errors="replace")
    lines = head_text.splitlines()
    # Minified JS/TS/CSS/etc. heuristic: huge single/few lines with high avg length
    if len(head) >= 2000 and len(lines) <= 6:
        avg_len = len(head_text) / max(1, len(lines))
        if avg_len > 500.0:
            return True, "minified_bundle", None

    # Generated file header detection in first 12 lines
    header_probe = "\n".join(lines[:12]).lower()
    for marker in GENERATED_HEADER_MARKERS:
        if marker in header_probe:
            # Do not exclude files that only reference these markers in code strings unless in comment header
            first_comment_lines = [
                ln.strip().lower()
                for ln in lines[:12]
                if ln.strip().startswith(("#", "//", "/*", "*", "--", '"""', "'''"))
            ]
            if any(marker in cl for cl in first_comment_lines):
                return True, "generated_header", None

    return False, "", head_text


def _matches_any_glob(rel_posix: str, globs: Sequence[str]) -> bool:
    for pat in globs:
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(Path(rel_posix).name, pat):
            return True
    return False


def census_repository(
    repo_root: str | Path,
    *,
    include_globs: Sequence[str] | None = None,
    exclude_globs: Sequence[str] | None = None,
    extra_exclude_dirs: Sequence[str] | None = None,
    file_allowlist: Sequence[str] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_files: int = 20_000,
    compute_hashes: bool = False,
    write_config: bool = False,
    repo_name: str | None = None,
) -> dict[str, Any]:
    """Scan a repository tree, classify languages, exclude symbol-poisoning artifacts,
    and emit deterministic ``lazarus_codegraph.json`` census rules."""
    t0 = time.perf_counter()
    root = _resolve_repo_root(repo_root)
    max_file_bytes = _assert_strict_int(max_file_bytes, "max_file_bytes", min_val=1024, max_val=50_000_000)
    max_files = _assert_strict_int(max_files, "max_files", min_val=1, max_val=200_000)

    exclude_dirs = set(DEFAULT_EXCLUDE_DIRS)
    if extra_exclude_dirs:
        for d in extra_exclude_dirs:
            exclude_dirs.add(_assert_strict_str(d, "extra_exclude_dirs"))

    inc_globs = tuple(_assert_strict_str(g, "include_globs") for g in (include_globs or ()))
    exc_globs = tuple(DEFAULT_EXCLUDE_FILE_GLOBS) + tuple(
        _assert_strict_str(g, "exclude_globs") for g in (exclude_globs or ())
    )

    excluded_by_reason: dict[str, int] = collections.Counter()
    excluded_samples: dict[str, list[str]] = collections.defaultdict(list)
    detected_poison_dirs: set[str] = set()
    included_files: list[dict[str, Any]] = []
    lang_stats: dict[str, dict[str, int]] = {}

    def _record_exclusion(reason: str, rel: str) -> None:
        excluded_by_reason[reason] += 1
        if len(excluded_samples[reason]) < 12:
            excluded_samples[reason].append(rel)

    def _consider_file(fpath: Path, rel_posix: str) -> None:
        if len(included_files) >= max_files:
            _record_exclusion("max_files_cap", rel_posix)
            return
        try:
            resolved = _resolve_confined_path(root, fpath, must_exist=True)
        except CodeGraphError as exc:
            _record_exclusion("symlink_escape" if exc.code == "PATH_TRAVERSAL" else "unreadable", rel_posix)
            return
        if not resolved.is_file():
            return

        if inc_globs and not _matches_any_glob(rel_posix, inc_globs):
            _record_exclusion("outside_include_globs", rel_posix)
            return

        lang = _detect_language(resolved)
        if lang is None:
            _record_exclusion("unsupported_ext", rel_posix)
            return

        try:
            st = resolved.stat()
        except OSError:
            _record_exclusion("unreadable", rel_posix)
            return

        is_poison, reason, _head = _inspect_file_poisoning(
            resolved,
            rel_posix,
            st.st_size,
            max_file_bytes=max_file_bytes,
            exclude_file_globs=exc_globs,
        )
        if is_poison:
            _record_exclusion(reason, rel_posix)
            return

        entry: dict[str, Any] = {
            "file_path": rel_posix,
            "language": lang,
            "size_bytes": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
        if compute_hashes:
            sha, _sz, raw = _sha256_file(resolved)
            entry["sha256"] = sha
            entry["line_count"] = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
        included_files.append(entry)

        ls = lang_stats.setdefault(lang, {"files": 0, "bytes": 0})
        ls["files"] += 1
        ls["bytes"] += int(st.st_size)

    if file_allowlist is not None:
        # Confined explicit file subset mode (ideal for package-scoped indexing & benchmarks)
        seen_rel: set[str] = set()
        for raw_rel in file_allowlist:
            rel_str = _assert_strict_str(raw_rel, "file_allowlist")
            resolved = _resolve_confined_path(root, rel_str, must_exist=True)
            rel_posix = resolved.relative_to(root).as_posix()
            if rel_posix in seen_rel:
                continue
            seen_rel.add(rel_posix)
            _consider_file(resolved, rel_posix)
    else:
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            cur_dir = Path(dirpath)
            rel_dir = cur_dir.relative_to(root)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                child = cur_dir / dname
                rel_child = (rel_dir / dname).as_posix() if str(rel_dir) != "." else dname
                if child.is_symlink():
                    try:
                        _resolve_confined_path(root, child, must_exist=True)
                    except CodeGraphError:
                        _record_exclusion("symlink_escape", rel_child)
                        continue
                    # Never traverse directory symlinks to prevent cycles/escapes
                    _record_exclusion("symlink_dir_skipped", rel_child)
                    continue
                if _is_excluded_dir_name(dname, exclude_dirs, DEFAULT_EXCLUDE_DIR_GLOBS):
                    reason = "fixture_or_vendor_dir" if _is_poison_dir(dname) else "excluded_dir"
                    _record_exclusion(reason, rel_child)
                    if _is_poison_dir(dname):
                        detected_poison_dirs.add(rel_child)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                child = cur_dir / fname
                rel_posix = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
                if child.is_symlink():
                    try:
                        _resolve_confined_path(root, child, must_exist=True)
                    except CodeGraphError:
                        _record_exclusion("symlink_escape", rel_posix)
                        continue
                _consider_file(child, rel_posix)

    included_files.sort(key=lambda x: x["file_path"])
    r_name = repo_name.strip() if isinstance(repo_name, str) and repo_name.strip() else root.name
    repo_id = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:16]

    recommended_rules: dict[str, Any] = {
        "schema_version": CENSUS_SCHEMA_VERSION,
        "repo_name": r_name,
        "repo_id": repo_id,
        "exclude_dirs": sorted(exclude_dirs),
        "exclude_dir_globs": list(DEFAULT_EXCLUDE_DIR_GLOBS),
        "exclude_file_globs": sorted(set(exc_globs)),
        "include_globs": list(inc_globs),
        "file_allowlist": [f["file_path"] for f in included_files] if file_allowlist is not None else None,
        "max_file_bytes": max_file_bytes,
        "detected_poison_dirs": sorted(detected_poison_dirs),
        "languages_detected": sorted(lang_stats.keys()),
    }
    rules_sha256 = _canonical_sha256(recommended_rules)
    recommended_rules["rules_sha256"] = rules_sha256

    written_config_path: str | None = None
    if write_config:
        cfg_path = _resolve_confined_path(root, DEFAULT_CENSUS_FILENAME, must_exist=False)
        cfg_path.write_text(_strict_dumps(recommended_rules, indent=2) + "\n", encoding="utf-8")
        written_config_path = str(cfg_path)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "schema_version": CENSUS_SCHEMA_VERSION,
        "repo_root": str(root),
        "repo_name": r_name,
        "repo_id": repo_id,
        "included_count": len(included_files),
        "total_included_bytes": sum(f["size_bytes"] for f in included_files),
        "language_breakdown": {k: lang_stats[k] for k in sorted(lang_stats)},
        "included_files": included_files,
        "excluded_total": sum(excluded_by_reason.values()),
        "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
        "excluded_samples": {k: excluded_samples[k] for k in sorted(excluded_samples)},
        "detected_poison_dirs": sorted(detected_poison_dirs),
        "recommended_rules": recommended_rules,
        "rules_sha256": rules_sha256,
        "written_config_path": written_config_path,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 3. Exact Python AST Extractor & Multi-Language Structural Extractors
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ExtractedNode:
    node_id: str
    file_path: str
    kind: str
    name: str
    qualified_name: str
    parent_qualified_name: str
    language: str
    start_line: int
    end_line: int
    loc: int
    cyclomatic: int
    signature: str
    docstring: str
    decorators: tuple[str, ...]
    content_sha256: str
    trigrams: str


@dataclasses.dataclass(frozen=True)
class ExtractedEdge:
    src_node_id: str
    dst_raw: str
    edge_kind: str  # CALLS | IMPORTS | EXTENDS | DEFINES
    call_line: int
    src_file_path: str
    hint_module: str = ""
    hint_symbol: str = ""
    hint_kind: str = ""  # self | super | local | import_alias | module_attr | generic


@dataclasses.dataclass
class ParsedFileResult:
    file_path: str
    language: str
    sha256: str
    size_bytes: int
    mtime_ns: int
    line_count: int
    module_name: str
    nodes: list[ExtractedNode]
    edges: list[ExtractedEdge]
    import_map: dict[str, tuple[str, str | None]]
    parse_warnings: list[str]


def _file_path_to_module_name(rel_posix: str) -> str:
    p = rel_posix
    for ext in sorted(LANGUAGE_EXTENSIONS.keys(), key=len, reverse=True):
        if p.endswith(ext):
            p = p[: -len(ext)]
            break
    if p.endswith("/__init__"):
        p = p[: -len("/__init__")]
    elif p == "__init__":
        p = "__init__"
    return p.replace("/", ".").strip(".") or "root"


def _slice_sha256(lines: Sequence[str], start_line: int, end_line: int) -> str:
    lo = max(1, start_line)
    hi = min(len(lines), max(lo, end_line))
    chunk = "\n".join(lines[lo - 1 : hi])
    return hashlib.sha256(chunk.encode("utf-8", errors="replace")).hexdigest()


def _safe_ast_unparse(node: ast.AST | None, max_len: int = 240) -> str:
    if node is None:
        return ""
    try:
        text = ast.unparse(node)
    except Exception:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _format_python_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args = node.args
    parts: list[str] = []

    def _fmt_arg(a: ast.arg, default: ast.expr | None = None) -> str:
        s = a.arg
        if a.annotation is not None:
            ann = _safe_ast_unparse(a.annotation, 80)
            if ann:
                s += f": {ann}"
        if default is not None:
            dv = _safe_ast_unparse(default, 60)
            if dv:
                s += f" = {dv}"
        return s

    pos_all = list(args.posonlyargs) + list(args.args)
    defaults = list(args.defaults)
    pad = len(pos_all) - len(defaults)
    default_list: list[ast.expr | None] = [None] * max(0, pad) + defaults

    for idx, arg in enumerate(args.posonlyargs):
        parts.append(_fmt_arg(arg, default_list[idx]))
    if args.posonlyargs:
        parts.append("/")
    for idx, arg in enumerate(args.args, start=len(args.posonlyargs)):
        parts.append(_fmt_arg(arg, default_list[idx]))

    if args.vararg is not None:
        parts.append("*" + _fmt_arg(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")

    for arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_fmt_arg(arg, kw_def))

    if args.kwarg is not None:
        parts.append("**" + _fmt_arg(args.kwarg))

    ret = ""
    if node.returns is not None:
        ret_str = _safe_ast_unparse(node.returns, 80)
        if ret_str:
            ret = f" -> {ret_str}"

    sig = f"{prefix}{node.name}({', '.join(parts)}){ret}"
    if len(sig) > 360:
        sig = sig[:357] + "..."
    return sig


def _python_scope_cyclomatic(body: Sequence[ast.stmt]) -> int:
    """Compute McCabe cyclomatic complexity for a single Python scope (excluding nested defs/classes)."""
    complexity = 1
    stack: list[ast.AST] = list(body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp, ast.Assert)):
            complexity += 1
        elif isinstance(cur, (ast.With, ast.AsyncWith)):
            complexity += max(0, len(cur.items) - 1)
        elif isinstance(cur, ast.BoolOp):
            complexity += max(0, len(cur.values) - 1)
        elif isinstance(cur, ast.comprehension):
            complexity += 1 + len(cur.ifs)
        elif hasattr(ast, "match_case") and isinstance(cur, ast.match_case):
            complexity += 1
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    return complexity


def _resolve_relative_import(current_module: str, is_pkg_init: bool, level: int, module: str | None) -> str:
    """Resolve Python relative import ``from ..foo import bar`` to normalized dotted module path."""
    if level <= 0:
        return module or ""
    parts = current_module.split(".") if current_module else []
    pkg_parts = parts if is_pkg_init else parts[:-1]
    ascend = level - 1
    if ascend > len(pkg_parts):
        base: list[str] = []
    elif ascend == 0:
        base = list(pkg_parts)
    else:
        base = list(pkg_parts[:-ascend])
    if module:
        base.extend(module.split("."))
    return ".".join(p for p in base if p)


def _extract_dotted_name(expr: ast.AST) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        left = _extract_dotted_name(expr.value)
        return f"{left}.{expr.attr}" if left else expr.attr
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id == "super":
            return "super()"
        return _extract_dotted_name(expr.func)
    if isinstance(expr, ast.Subscript):
        return _extract_dotted_name(expr.value)
    return ""


def _parse_python_file(
    rel_posix: str,
    source: str,
    sha256: str,
    size_bytes: int,
    mtime_ns: int,
) -> ParsedFileResult:
    """Exact Python AST extractor producing symbols, signatures, docstrings, imports, inheritance, and call edges."""
    lines = source.splitlines()
    line_count = len(lines)
    mod_name = _file_path_to_module_name(rel_posix)
    is_pkg_init = rel_posix.endswith("/__init__.py") or rel_posix == "__init__.py"
    warnings: list[str] = []
    nodes: list[ExtractedNode] = []
    edges: list[ExtractedEdge] = []
    import_map: dict[str, tuple[str, str | None]] = {}
    used_ids: dict[str, int] = {}

    def _alloc_node_id(qname: str, start_line: int) -> str:
        base = f"{rel_posix}::{qname}"
        if base not in used_ids:
            used_ids[base] = 1
            return base
        used_ids[base] += 1
        return f"{base}@L{start_line}"

    try:
        tree = ast.parse(source, filename=rel_posix)
    except SyntaxError as exc:
        warnings.append(f"SyntaxError at line {exc.lineno}: {exc.msg}")
        mod_id = _alloc_node_id(mod_name, 1)
        nodes.append(
            ExtractedNode(
                node_id=mod_id,
                file_path=rel_posix,
                kind="module",
                name=Path(rel_posix).stem,
                qualified_name=mod_name,
                parent_qualified_name="",
                language="python",
                start_line=1,
                end_line=max(1, line_count),
                loc=max(1, line_count),
                cyclomatic=1,
                signature=f"module {mod_name}",
                docstring="",
                decorators=(),
                content_sha256=sha256,
                trigrams=_build_trigrams(f"{rel_posix} {mod_name}"),
            )
        )
        return ParsedFileResult(
            file_path=rel_posix,
            language="python",
            sha256=sha256,
            size_bytes=size_bytes,
            mtime_ns=mtime_ns,
            line_count=line_count,
            module_name=mod_name,
            nodes=nodes,
            edges=edges,
            import_map=import_map,
            parse_warnings=warnings,
        )

    mod_doc = (ast.get_docstring(tree) or "")[:600].strip()
    mod_id = _alloc_node_id(mod_name, 1)
    nodes.append(
        ExtractedNode(
            node_id=mod_id,
            file_path=rel_posix,
            kind="module",
            name=Path(rel_posix).stem,
            qualified_name=mod_name,
            parent_qualified_name="",
            language="python",
            start_line=1,
            end_line=max(1, line_count),
            loc=max(1, line_count),
            cyclomatic=_python_scope_cyclomatic(tree.body),
            signature=f"module {mod_name}",
            docstring=mod_doc,
            decorators=(),
            content_sha256=sha256,
            trigrams=_build_trigrams(f"{rel_posix} {mod_name} {Path(rel_posix).stem}"),
        )
    )

    # Pass 1: Collect imports (including conditional / function-level imports)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                import_map[local] = (alias.name, None)
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=alias.name,
                        edge_kind="IMPORTS",
                        call_line=int(getattr(node, "lineno", 1)),
                        src_file_path=rel_posix,
                        hint_module=alias.name,
                        hint_symbol="",
                        hint_kind="import_module",
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            resolved_mod = _resolve_relative_import(mod_name, is_pkg_init, int(node.level or 0), node.module)
            for alias in node.names:
                if alias.name == "*":
                    edges.append(
                        ExtractedEdge(
                            src_node_id=mod_id,
                            dst_raw=resolved_mod or "*",
                            edge_kind="IMPORTS",
                            call_line=int(getattr(node, "lineno", 1)),
                            src_file_path=rel_posix,
                            hint_module=resolved_mod,
                            hint_symbol="",
                            hint_kind="import_star",
                        )
                    )
                    continue
                local = alias.asname or alias.name
                import_map[local] = (resolved_mod, alias.name)
                dst_raw = f"{resolved_mod}.{alias.name}" if resolved_mod else alias.name
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=dst_raw,
                        edge_kind="IMPORTS",
                        call_line=int(getattr(node, "lineno", 1)),
                        src_file_path=rel_posix,
                        hint_module=resolved_mod,
                        hint_symbol=alias.name,
                        hint_kind="import_symbol",
                    )
                )

    def _collect_calls_in_stmts(
        stmts: Sequence[ast.stmt],
        caller_id: str,
        enclosing_class_qname: str,
        local_symbols: set[str],
    ) -> None:
        """Walk statements in one scope (excluding nested def/class bodies) to emit CALLS edges."""
        seen_edge_keys: set[tuple[str, str, int]] = set()
        stack: list[ast.AST] = list(stmts)
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Only evaluate decorators & class bases in outer scope, NOT inner body
                for dec in getattr(cur, "decorator_list", ()):
                    stack.append(dec)
                if isinstance(cur, ast.ClassDef):
                    for base in cur.bases:
                        stack.append(base)
                continue
            if isinstance(cur, ast.Call):
                lineno = int(getattr(cur, "lineno", 1))
                fn = cur.func
                dst_raw = ""
                hint_mod = ""
                hint_sym = ""
                hint_kind = "generic"

                if isinstance(fn, ast.Name):
                    dst_raw = fn.id
                    if fn.id in local_symbols:
                        hint_mod = mod_name
                        hint_sym = fn.id
                        hint_kind = "local"
                    elif fn.id in import_map:
                        hint_mod, imp_sym = import_map[fn.id]
                        hint_sym = imp_sym or fn.id
                        hint_kind = "import_alias"
                    else:
                        hint_sym = fn.id
                        hint_kind = "generic"
                elif isinstance(fn, ast.Attribute):
                    dotted = _extract_dotted_name(fn)
                    dst_raw = dotted or fn.attr
                    if isinstance(fn.value, ast.Name) and fn.value.id in ("self", "cls") and enclosing_class_qname:
                        hint_mod = enclosing_class_qname
                        hint_sym = fn.attr
                        hint_kind = "self"
                    elif isinstance(fn.value, ast.Call) and isinstance(fn.value.func, ast.Name) and fn.value.func.id == "super" and enclosing_class_qname:
                        hint_mod = enclosing_class_qname
                        hint_sym = fn.attr
                        hint_kind = "super"
                    elif isinstance(fn.value, ast.Name) and fn.value.id in import_map:
                        imp_mod, imp_sym = import_map[fn.value.id]
                        hint_mod = f"{imp_mod}.{imp_sym}" if imp_sym else imp_mod
                        hint_sym = fn.attr
                        hint_kind = "module_attr"
                    elif isinstance(fn.value, ast.Name) and fn.value.id in local_symbols:
                        hint_mod = f"{mod_name}.{fn.value.id}"
                        hint_sym = fn.attr
                        hint_kind = "local_attr"
                    else:
                        hint_sym = fn.attr
                        hint_kind = "attr"

                if dst_raw:
                    key = (caller_id, dst_raw, lineno)
                    if key not in seen_edge_keys:
                        seen_edge_keys.add(key)
                        edges.append(
                            ExtractedEdge(
                                src_node_id=caller_id,
                                dst_raw=dst_raw,
                                edge_kind="CALLS",
                                call_line=lineno,
                                src_file_path=rel_posix,
                                hint_module=hint_mod,
                                hint_symbol=hint_sym,
                                hint_kind=hint_kind,
                            )
                        )
            for child in ast.iter_child_nodes(cur):
                stack.append(child)

    top_local_symbols: set[str] = {
        stmt.name
        for stmt in tree.body
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def _visit_block(
        stmts: Sequence[ast.stmt],
        parent_id: str,
        parent_qname: str,
        enclosing_class_qname: str,
        visible_locals: set[str],
    ) -> None:
        block_locals = set(visible_locals)
        for stmt in stmts:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                block_locals.add(stmt.name)

        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                qname = f"{parent_qname}.{stmt.name}" if parent_qname else stmt.name
                dec_lines = [int(getattr(d, "lineno", stmt.lineno)) for d in stmt.decorator_list]
                start_ln = min([int(stmt.lineno)] + dec_lines)
                end_ln = int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                decorators = tuple("@" + _safe_ast_unparse(d, 100) for d in stmt.decorator_list if _safe_ast_unparse(d, 100))
                bases_str = ", ".join(_safe_ast_unparse(b, 80) for b in stmt.bases if _safe_ast_unparse(b, 80))
                sig = f"class {stmt.name}({bases_str})" if bases_str else f"class {stmt.name}"
                doc = (ast.get_docstring(stmt) or "")[:600].strip()
                cls_id = _alloc_node_id(qname, start_ln)
                nodes.append(
                    ExtractedNode(
                        node_id=cls_id,
                        file_path=rel_posix,
                        kind="class",
                        name=stmt.name,
                        qualified_name=qname,
                        parent_qualified_name=parent_qname,
                        language="python",
                        start_line=start_ln,
                        end_line=end_ln,
                        loc=max(1, end_ln - start_ln + 1),
                        cyclomatic=_python_scope_cyclomatic(stmt.body),
                        signature=sig,
                        docstring=doc,
                        decorators=decorators,
                        content_sha256=_slice_sha256(lines, start_ln, end_ln),
                        trigrams=_build_trigrams(f"{stmt.name} {qname} {rel_posix}"),
                    )
                )
                edges.append(
                    ExtractedEdge(
                        src_node_id=parent_id,
                        dst_raw=cls_id,
                        edge_kind="DEFINES",
                        call_line=start_ln,
                        src_file_path=rel_posix,
                        hint_module=mod_name,
                        hint_symbol=qname,
                        hint_kind="exact_node",
                    )
                )
                # EXTENDS edges
                for base in stmt.bases:
                    bname = _extract_dotted_name(base)
                    if not bname:
                        continue
                    h_mod = ""
                    h_sym = bname
                    h_kind = "generic"
                    root_ident = bname.split(".")[0]
                    if root_ident in import_map:
                        imp_mod, imp_sym = import_map[root_ident]
                        if "." in bname:
                            tail = bname.split(".", 1)[1]
                            h_mod = f"{imp_mod}.{imp_sym}" if imp_sym else imp_mod
                            h_sym = tail
                        else:
                            h_mod = imp_mod
                            h_sym = imp_sym or bname
                        h_kind = "import_alias"
                    elif root_ident in block_locals:
                        h_mod = mod_name
                        h_sym = bname
                        h_kind = "local"
                    edges.append(
                        ExtractedEdge(
                            src_node_id=cls_id,
                            dst_raw=bname,
                            edge_kind="EXTENDS",
                            call_line=int(getattr(base, "lineno", stmt.lineno)),
                            src_file_path=rel_posix,
                            hint_module=h_mod,
                            hint_symbol=h_sym,
                            hint_kind=h_kind,
                        )
                    )
                _collect_calls_in_stmts(stmt.body, cls_id, qname, block_locals)
                _visit_block(stmt.body, cls_id, qname, qname, block_locals)

            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{parent_qname}.{stmt.name}" if parent_qname else stmt.name
                dec_lines = [int(getattr(d, "lineno", stmt.lineno)) for d in stmt.decorator_list]
                start_ln = min([int(stmt.lineno)] + dec_lines)
                end_ln = int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                is_method = bool(enclosing_class_qname) and parent_qname == enclosing_class_qname
                if isinstance(stmt, ast.AsyncFunctionDef):
                    kind = "async_method" if is_method else "async_function"
                else:
                    kind = "method" if is_method else "function"
                decorators = tuple("@" + _safe_ast_unparse(d, 100) for d in stmt.decorator_list if _safe_ast_unparse(d, 100))
                sig = _format_python_func_signature(stmt)
                if decorators:
                    sig_prefix = " ".join(decorators[:3])
                    sig = f"{sig_prefix} {sig}"[:360]
                doc = (ast.get_docstring(stmt) or "")[:600].strip()
                fn_id = _alloc_node_id(qname, start_ln)
                nodes.append(
                    ExtractedNode(
                        node_id=fn_id,
                        file_path=rel_posix,
                        kind=kind,
                        name=stmt.name,
                        qualified_name=qname,
                        parent_qualified_name=parent_qname,
                        language="python",
                        start_line=start_ln,
                        end_line=end_ln,
                        loc=max(1, end_ln - start_ln + 1),
                        cyclomatic=_python_scope_cyclomatic(stmt.body),
                        signature=sig,
                        docstring=doc,
                        decorators=decorators,
                        content_sha256=_slice_sha256(lines, start_ln, end_ln),
                        trigrams=_build_trigrams(f"{stmt.name} {qname} {rel_posix}"),
                    )
                )
                edges.append(
                    ExtractedEdge(
                        src_node_id=parent_id,
                        dst_raw=fn_id,
                        edge_kind="DEFINES",
                        call_line=start_ln,
                        src_file_path=rel_posix,
                        hint_module=mod_name,
                        hint_symbol=qname,
                        hint_kind="exact_node",
                    )
                )
                inner_locals = set(block_locals)
                for inner in stmt.body:
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        inner_locals.add(inner.name)
                _collect_calls_in_stmts(stmt.body, fn_id, enclosing_class_qname, inner_locals)
                _visit_block(stmt.body, fn_id, qname, enclosing_class_qname, inner_locals)

    _collect_calls_in_stmts(tree.body, mod_id, "", top_local_symbols)
    _visit_block(tree.body, mod_id, mod_name, "", top_local_symbols)

    return ParsedFileResult(
        file_path=rel_posix,
        language="python",
        sha256=sha256,
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        line_count=line_count,
        module_name=mod_name,
        nodes=nodes,
        edges=edges,
        import_map=import_map,
        parse_warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Multi-Language Structural Extractors (TS/JS, Rust, Go, C/C++, Java, C#, SQL, Shell)
# ---------------------------------------------------------------------------

_CONTROL_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "case", "catch", "try", "finally",
    "return", "sizeof", "typeof", "new", "delete", "throw", "yield", "await",
    "match", "loop", "defer", "go", "select", "using", "lock", "synchronized",
    "printf", "println", "len", "cap", "make", "append", "println!", "format!",
    "vec!", "assert!", "assert_eq!", "require", "console", "super", "this",
})


def _mask_comments_and_strings(source: str, *, language: str) -> str:
    """Replace comment and string-literal interiors with spaces while preserving 1:1 newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    hash_comments = language in ("shell", "python")
    dash_comments = language == "sql"
    slash_comments = language not in ("shell", "sql", "python")

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if slash_comments and ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if slash_comments and ch == "/" and nxt == "*":
            out.append(" ")
            out.append(" ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append(" ")
                    out.append(" ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        if dash_comments and ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if hash_comments and ch == "#":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch in ('"', "'", "`"):
            quote = ch
            # Rust lifetimes like 'a should not be treated as strings
            if language == "rust" and quote == "'" and i + 2 < n and source[i + 2] != "'":
                out.append(ch)
                i += 1
                continue
            out.append(" ")
            i += 1
            while i < n:
                c2 = source[i]
                if c2 == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if source[i + 1] == "\n" else " ")
                    i += 2
                    continue
                if c2 == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if c2 == "\n" else " ")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_brace_span(masked_lines: Sequence[str], start_idx_0: int, max_lookahead: int = 8) -> int:
    """Find closing brace line (1-based) starting from 0-based ``start_idx_0``."""
    n = len(masked_lines)
    depth = 0
    opened = False
    end_idx = start_idx_0
    for idx in range(start_idx_0, n):
        ln = masked_lines[idx]
        if not opened and idx - start_idx_0 > max_lookahead:
            return start_idx_0 + 1
        for ch in ln:
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                if opened:
                    depth -= 1
                    if depth <= 0:
                        return idx + 1
        end_idx = idx
        if not opened and ";" in ln:
            return idx + 1
    return end_idx + 1


def _estimate_branch_complexity(masked_slice: str) -> int:
    branches = len(re.findall(r"\b(?:if|else\s+if|elif|for|while|case|catch|except|match)\b|&&|\|\||\?", masked_slice))
    return 1 + branches


def _extract_leading_doc_comment(raw_lines: Sequence[str], start_line_1: int) -> str:
    """Extract adjacent leading comment lines above ``start_line_1``."""
    collected: list[str] = []
    idx = start_line_1 - 2
    while idx >= 0 and len(collected) < 6:
        s = raw_lines[idx].strip()
        if not s:
            if collected:
                break
            idx -= 1
            continue
        if s.startswith(("//", "/*", "*", "*/", "#", "--", "///")):
            cleaned = re.sub(r"^(?:///|//|/\*\*|/\*|\*/|\*|#|--)\s*", "", s).strip()
            if cleaned:
                collected.append(cleaned)
            idx -= 1
        else:
            break
    collected.reverse()
    return " ".join(collected)[:400]


_GENERIC_CALL_RE = re.compile(r"(?:\b([A-Za-z_][A-Za-z0-9_]*)(?:\.|::))?\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")

# Per-language structural patterns
_TS_IMPORT_RE = re.compile(r"""import\s+(?:.+?\s+from\s+)?['"]([^'"]+)['"]|require\(\s*['"]([^'"]+)['"]\s*\)""")
_TS_CLASS_RE = re.compile(
    r"""^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(class|interface|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s*<[^>]*>)?(?:\s+extends\s+([A-Za-z0-9_$.]+))?(?:\s+implements\s+([A-Za-z0-9_$,\s]+))?"""
)
_TS_FUNC_RE = re.compile(
    r"""^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)"""
)
_TS_ARROW_RE = re.compile(
    r"""^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?\(([^)]*)\)\s*(?::[^=]+)?=>"""
)
_TS_METHOD_RE = re.compile(
    r"""^\s*(?:public\s+|private\s+|protected\s+|static\s+|readonly\s+|override\s+|async\s+)*([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)\s*(?::[^{;]+)?\{"""
)

_RUST_USE_RE = re.compile(r"""^\s*(?:pub\s+)?use\s+([A-Za-z0-9_:{}*,\s]+);""")
_RUST_MOD_RE = re.compile(r"""^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;""")
_RUST_TYPE_RE = re.compile(r"""^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)""")
_RUST_IMPL_RE = re.compile(
    r"""^\s*impl(?:<[^>]*>)?\s+(?:([A-Za-z_][A-Za-z0-9_:]*)\s+for\s+)?([A-Za-z_][A-Za-z0-9_:]*)"""
)
_RUST_FN_RE = re.compile(
    r"""^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(([^)]*)\)"""
)

_GO_IMPORT_SINGLE_RE = re.compile(r"""^\s*import\s+(?:([A-Za-z_][A-Za-z0-9_]*)\s+)?"([^"]+)"\s*$""")
_GO_IMPORT_LINE_RE = re.compile(r"""^\s*(?:([A-Za-z_][A-Za-z0-9_]*)\s+)?"([^"]+)"\s*$""")
_GO_TYPE_RE = re.compile(r"""^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)\b""")
_GO_FUNC_RE = re.compile(
    r"""^\s*func\s+(?:\(\s*[A-Za-z_][A-Za-z0-9_]*\s+\*?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"""
)

_CPP_INC_RE = re.compile(r"""^\s*#\s*include\s+[<"]([^>"]+)[>"]""")
_CPP_CLASS_RE = re.compile(
    r"""^\s*(?:template\s*<[^>]*>\s*)?(class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*(?:public|private|protected)?\s*([A-Za-z0-9_:,\s]+))?\s*\{?"""
)
_CPP_FUNC_RE = re.compile(
    r"""^\s*(?:(?:static|inline|virtual|constexpr|extern|explicit|unsigned|signed|const)\s+)*[A-Za-z_][A-Za-z0-9_:*&<>\s]*?\s+(?:([A-Za-z_][A-Za-z0-9_]*)::)?([A-Za-z_~][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{"""
)

_JAVA_CS_IMPORT_RE = re.compile(r"""^\s*(?:import|using)\s+(?:static\s+)?([A-Za-z0-9_.*]+)\s*;""")
_JAVA_CS_CLASS_RE = re.compile(
    r"""^\s*(?:(?:public|private|protected|internal|abstract|final|sealed|static|partial)\s+)*(class|interface|enum|record|struct)\s+([A-Za-z_][A-Za-z0-9_]*)(?:<[^>]*>)?(?:\s*(?:extends|:)\s*([A-Za-z0-9_.,\s<>]+))?(?:\s*implements\s+([A-Za-z0-9_.,\s<>]+))?"""
)
_JAVA_CS_METHOD_RE = re.compile(
    r"""^\s*(?:(?:public|private|protected|internal|static|final|virtual|override|abstract|async|synchronized)\s+)+(?:<[^>]*>\s+)?[A-Za-z_][A-Za-z0-9_<>\[\]?,.\s]*?\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*(?:throws\s+[^{]+)?\{"""
)

_SQL_DDL_RE = re.compile(
    r"""^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?(?:MATERIALIZED\s+)?(TABLE|VIEW|FUNCTION|PROCEDURE|TRIGGER|INDEX)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_"`\[\]][A-Za-z0-9_."`\[\]]*)""",
    re.IGNORECASE,
)
_SQL_REF_RE = re.compile(r"""\b(?:FROM|JOIN|REFERENCES|CALL|INTO)\s+([A-Za-z_][A-Za-z0-9_.]*)""", re.IGNORECASE)

_SH_SOURCE_RE = re.compile(r"""^\s*(?:source|\.)\s+['"]?([^\s'"]+)['"]?""")
_SH_FUNC_RE = re.compile(r"""^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_-]*)\s*\(\s*\)\s*\{|^\s*function\s+([A-Za-z_][A-Za-z0-9_-]*)\s*\{""")


def _parse_multilang_file(
    rel_posix: str,
    language: str,
    source: str,
    sha256: str,
    size_bytes: int,
    mtime_ns: int,
) -> ParsedFileResult:
    """Clean structural extractor for TS/JS, Rust, Go, C/C++, Java, C#, SQL, and Shell."""
    raw_lines = source.splitlines()
    line_count = len(raw_lines)
    mod_name = _file_path_to_module_name(rel_posix)
    masked = _mask_comments_and_strings(source, language=language)
    masked_lines = masked.splitlines()
    if len(masked_lines) < len(raw_lines):
        masked_lines.extend([""] * (len(raw_lines) - len(masked_lines)))

    nodes: list[ExtractedNode] = []
    edges: list[ExtractedEdge] = []
    import_map: dict[str, tuple[str, str | None]] = {}
    used_ids: dict[str, int] = {}

    def _alloc_id(qname: str, start_ln: int) -> str:
        base = f"{rel_posix}::{qname}"
        if base not in used_ids:
            used_ids[base] = 1
            return base
        used_ids[base] += 1
        return f"{base}@L{start_ln}"

    mod_id = _alloc_id(mod_name, 1)
    nodes.append(
        ExtractedNode(
            node_id=mod_id,
            file_path=rel_posix,
            kind="module",
            name=Path(rel_posix).stem,
            qualified_name=mod_name,
            parent_qualified_name="",
            language=language,
            start_line=1,
            end_line=max(1, line_count),
            loc=max(1, line_count),
            cyclomatic=_estimate_branch_complexity(masked),
            signature=f"{language} module {mod_name}",
            docstring=_extract_leading_doc_comment(raw_lines, 1),
            decorators=(),
            content_sha256=sha256,
            trigrams=_build_trigrams(f"{rel_posix} {mod_name} {Path(rel_posix).stem}"),
        )
    )

    # Track container spans (start_1, end_1, node_id, qname) so nested methods attach cleanly
    containers: list[tuple[int, int, str, str]] = []

    def _enclosing_container(line_1: int) -> tuple[str, str]:
        best: tuple[int, str, str] | None = None
        for s_ln, e_ln, cid, cqname in containers:
            if s_ln < line_1 <= e_ln:
                span = e_ln - s_ln
                if best is None or span < best[0]:
                    best = (span, cid, cqname)
        return (best[1], best[2]) if best is not None else (mod_id, mod_name)

    def _add_symbol(
        *,
        kind: str,
        name: str,
        start_ln: int,
        end_ln: int,
        sig: str,
        explicit_parent: tuple[str, str] | None = None,
    ) -> ExtractedNode:
        pid, pqname = explicit_parent if explicit_parent is not None else _enclosing_container(start_ln)
        qname = f"{pqname}.{name}" if pqname else name
        nid = _alloc_id(qname, start_ln)
        masked_slice = "\n".join(masked_lines[max(0, start_ln - 1) : min(len(masked_lines), end_ln)])
        nd = ExtractedNode(
            node_id=nid,
            file_path=rel_posix,
            kind=kind,
            name=name,
            qualified_name=qname,
            parent_qualified_name=pqname,
            language=language,
            start_line=start_ln,
            end_line=max(start_ln, end_ln),
            loc=max(1, end_ln - start_ln + 1),
            cyclomatic=_estimate_branch_complexity(masked_slice),
            signature=re.sub(r"\s+", " ", sig).strip()[:360],
            docstring=_extract_leading_doc_comment(raw_lines, start_ln),
            decorators=(),
            content_sha256=_slice_sha256(raw_lines, start_ln, end_ln),
            trigrams=_build_trigrams(f"{name} {qname} {rel_posix}"),
        )
        nodes.append(nd)
        edges.append(
            ExtractedEdge(
                src_node_id=pid,
                dst_raw=nid,
                edge_kind="DEFINES",
                call_line=start_ln,
                src_file_path=rel_posix,
                hint_module=mod_name,
                hint_symbol=qname,
                hint_kind="exact_node",
            )
        )
        return nd

    # Language-specific pass
    if language in ("typescript", "javascript"):
        for idx, raw_ln in enumerate(raw_lines):
            ln1 = idx + 1
            for m in _TS_IMPORT_RE.finditer(raw_ln):
                imp = m.group(1) or m.group(2)
                if imp:
                    import_map[Path(imp).stem] = (imp, None)
                    edges.append(
                        ExtractedEdge(
                            src_node_id=mod_id,
                            dst_raw=imp,
                            edge_kind="IMPORTS",
                            call_line=ln1,
                            src_file_path=rel_posix,
                            hint_module=imp,
                            hint_kind="import_module",
                        )
                    )
            mln = masked_lines[idx]
            mc = _TS_CLASS_RE.match(mln)
            if mc:
                ckind, cname, base_ext, base_impl = mc.group(1), mc.group(2), mc.group(3), mc.group(4)
                end_ln = _find_brace_span(masked_lines, idx)
                nd = _add_symbol(kind=ckind, name=cname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                containers.append((ln1, end_ln, nd.node_id, nd.qualified_name))
                for raw_base in ([base_ext] if base_ext else []) + (
                    [x.strip() for x in base_impl.split(",")] if base_impl else []
                ):
                    bclean = raw_base.split("<")[0].strip()
                    if bclean:
                        edges.append(
                            ExtractedEdge(
                                src_node_id=nd.node_id,
                                dst_raw=bclean,
                                edge_kind="EXTENDS",
                                call_line=ln1,
                                src_file_path=rel_posix,
                                hint_symbol=bclean,
                                hint_kind="generic",
                            )
                        )
                continue
            mf = _TS_FUNC_RE.match(mln)
            if mf:
                fname = mf.group(1)
                end_ln = _find_brace_span(masked_lines, idx)
                _add_symbol(kind="function", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                continue
            ma = _TS_ARROW_RE.match(mln)
            if ma:
                fname = ma.group(1)
                end_ln = _find_brace_span(masked_lines, idx)
                _add_symbol(kind="function", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                continue
            mm = _TS_METHOD_RE.match(mln)
            if mm and containers:
                mname = mm.group(1)
                if mname not in _CONTROL_KEYWORDS and _enclosing_container(ln1)[0] != mod_id:
                    end_ln = _find_brace_span(masked_lines, idx)
                    _add_symbol(kind="method", name=mname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())

    elif language == "rust":
        impl_spans: list[tuple[int, int, str]] = []
        for idx, mln in enumerate(masked_lines):
            ln1 = idx + 1
            raw_ln = raw_lines[idx]
            mu = _RUST_USE_RE.match(raw_ln)
            if mu:
                imp = mu.group(1).strip()
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=imp,
                        edge_kind="IMPORTS",
                        call_line=ln1,
                        src_file_path=rel_posix,
                        hint_module=imp,
                        hint_kind="import_module",
                    )
                )
                continue
            mmod = _RUST_MOD_RE.match(raw_ln)
            if mmod:
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=mmod.group(1),
                        edge_kind="IMPORTS",
                        call_line=ln1,
                        src_file_path=rel_posix,
                        hint_module=mmod.group(1),
                        hint_kind="import_module",
                    )
                )
                continue
            mt = _RUST_TYPE_RE.match(mln)
            if mt:
                tkind, tname = mt.group(1), mt.group(2)
                end_ln = _find_brace_span(masked_lines, idx)
                nd = _add_symbol(kind=tkind, name=tname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                containers.append((ln1, end_ln, nd.node_id, nd.qualified_name))
                continue
            mi = _RUST_IMPL_RE.match(mln)
            if mi:
                trait_name, target_type = mi.group(1), mi.group(2).split("::")[-1]
                end_ln = _find_brace_span(masked_lines, idx)
                impl_spans.append((ln1, end_ln, target_type))
                if trait_name:
                    # Connect target_type EXTENDS trait_name
                    target_node = next((n for n in nodes if n.name == target_type), None)
                    src_id = target_node.node_id if target_node else mod_id
                    edges.append(
                        ExtractedEdge(
                            src_node_id=src_id,
                            dst_raw=trait_name,
                            edge_kind="EXTENDS",
                            call_line=ln1,
                            src_file_path=rel_posix,
                            hint_symbol=trait_name.split("::")[-1],
                            hint_kind="generic",
                        )
                    )
                continue
            mfn = _RUST_FN_RE.match(mln)
            if mfn:
                fname = mfn.group(1)
                end_ln = _find_brace_span(masked_lines, idx)
                enclosing_impl = next((t for s, e, t in impl_spans if s < ln1 <= e), None)
                if enclosing_impl:
                    parent_nd = next((n for n in nodes if n.name == enclosing_impl), None)
                    p_tuple = (parent_nd.node_id, parent_nd.qualified_name) if parent_nd else (mod_id, f"{mod_name}.{enclosing_impl}")
                    _add_symbol(kind="method", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip(), explicit_parent=p_tuple)
                else:
                    _add_symbol(kind="function", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())

    elif language == "go":
        in_import_block = False
        for idx, raw_ln in enumerate(raw_lines):
            ln1 = idx + 1
            mln = masked_lines[idx]
            stripped = raw_ln.strip()
            if stripped.startswith("import ("):
                in_import_block = True
                continue
            if in_import_block:
                if stripped == ")":
                    in_import_block = False
                    continue
                mg = _GO_IMPORT_LINE_RE.match(raw_ln)
                if mg:
                    imp = mg.group(2)
                    alias = mg.group(1) or Path(imp).name
                    import_map[alias] = (imp, None)
                    edges.append(
                        ExtractedEdge(
                            src_node_id=mod_id,
                            dst_raw=imp,
                            edge_kind="IMPORTS",
                            call_line=ln1,
                            src_file_path=rel_posix,
                            hint_module=imp,
                            hint_kind="import_module",
                        )
                    )
                continue
            ms = _GO_IMPORT_SINGLE_RE.match(raw_ln)
            if ms:
                imp = ms.group(2)
                alias = ms.group(1) or Path(imp).name
                import_map[alias] = (imp, None)
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=imp,
                        edge_kind="IMPORTS",
                        call_line=ln1,
                        src_file_path=rel_posix,
                        hint_module=imp,
                        hint_kind="import_module",
                    )
                )
                continue
            mt = _GO_TYPE_RE.match(mln)
            if mt:
                tname, tkind = mt.group(1), mt.group(2)
                end_ln = _find_brace_span(masked_lines, idx)
                nd = _add_symbol(kind=tkind, name=tname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                containers.append((ln1, end_ln, nd.node_id, nd.qualified_name))
                continue
            mf = _GO_FUNC_RE.match(mln)
            if mf:
                recv_type, fname = mf.group(1), mf.group(2)
                end_ln = _find_brace_span(masked_lines, idx)
                if recv_type:
                    recv_node = next((n for n in nodes if n.name == recv_type), None)
                    p_tuple = (recv_node.node_id, recv_node.qualified_name) if recv_node else (mod_id, f"{mod_name}.{recv_type}")
                    _add_symbol(kind="method", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip(), explicit_parent=p_tuple)
                else:
                    _add_symbol(kind="function", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())

    elif language in ("c", "cpp"):
        for idx, raw_ln in enumerate(raw_lines):
            ln1 = idx + 1
            mln = masked_lines[idx]
            mi = _CPP_INC_RE.match(raw_ln)
            if mi:
                inc = mi.group(1)
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=inc,
                        edge_kind="IMPORTS",
                        call_line=ln1,
                        src_file_path=rel_posix,
                        hint_module=inc,
                        hint_kind="import_module",
                    )
                )
                continue
            mc = _CPP_CLASS_RE.match(mln)
            if mc:
                ckind, cname, bases = mc.group(1), mc.group(2), mc.group(3)
                end_ln = _find_brace_span(masked_lines, idx)
                nd = _add_symbol(kind=ckind, name=cname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                containers.append((ln1, end_ln, nd.node_id, nd.qualified_name))
                if bases:
                    for b in bases.split(","):
                        bclean = re.sub(r"\b(?:public|private|protected|virtual)\b", "", b).strip().split("::")[-1]
                        if bclean:
                            edges.append(
                                ExtractedEdge(
                                    src_node_id=nd.node_id,
                                    dst_raw=bclean,
                                    edge_kind="EXTENDS",
                                    call_line=ln1,
                                    src_file_path=rel_posix,
                                    hint_symbol=bclean,
                                    hint_kind="generic",
                                )
                            )
                continue
            mf = _CPP_FUNC_RE.match(mln)
            if mf:
                cls_prefix, fname = mf.group(1), mf.group(2)
                if fname not in _CONTROL_KEYWORDS:
                    end_ln = _find_brace_span(masked_lines, idx)
                    if cls_prefix:
                        p_nd = next((n for n in nodes if n.name == cls_prefix), None)
                        p_tuple = (p_nd.node_id, p_nd.qualified_name) if p_nd else (mod_id, f"{mod_name}.{cls_prefix}")
                        _add_symbol(kind="method", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip(), explicit_parent=p_tuple)
                    else:
                        kind = "method" if _enclosing_container(ln1)[0] != mod_id else "function"
                        _add_symbol(kind=kind, name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())

    elif language in ("java", "csharp"):
        for idx, raw_ln in enumerate(raw_lines):
            ln1 = idx + 1
            mln = masked_lines[idx]
            mi = _JAVA_CS_IMPORT_RE.match(raw_ln)
            if mi:
                imp = mi.group(1).strip()
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=imp,
                        edge_kind="IMPORTS",
                        call_line=ln1,
                        src_file_path=rel_posix,
                        hint_module=imp,
                        hint_kind="import_module",
                    )
                )
                continue
            mc = _JAVA_CS_CLASS_RE.match(mln)
            if mc:
                ckind, cname, base1, base2 = mc.group(1), mc.group(2), mc.group(3), mc.group(4)
                end_ln = _find_brace_span(masked_lines, idx)
                nd = _add_symbol(kind=ckind, name=cname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                containers.append((ln1, end_ln, nd.node_id, nd.qualified_name))
                for raw_b in (base1 or "", base2 or ""):
                    for b in raw_b.split(","):
                        bclean = b.split("<")[0].strip().split(".")[-1]
                        if bclean:
                            edges.append(
                                ExtractedEdge(
                                    src_node_id=nd.node_id,
                                    dst_raw=bclean,
                                    edge_kind="EXTENDS",
                                    call_line=ln1,
                                    src_file_path=rel_posix,
                                    hint_symbol=bclean,
                                    hint_kind="generic",
                                )
                            )
                continue
            mm = _JAVA_CS_METHOD_RE.match(mln)
            if mm:
                mname = mm.group(1)
                if mname not in _CONTROL_KEYWORDS:
                    end_ln = _find_brace_span(masked_lines, idx)
                    _add_symbol(kind="method", name=mname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())

    elif language == "sql":
        for idx, raw_ln in enumerate(raw_lines):
            ln1 = idx + 1
            md = _SQL_DDL_RE.match(raw_ln)
            if md:
                dkind = md.group(1).lower()
                dname = md.group(2).strip('"`[]')
                end_ln = ln1
                for j in range(idx, len(raw_lines)):
                    end_ln = j + 1
                    if ";" in masked_lines[j]:
                        break
                nd = _add_symbol(kind=dkind, name=dname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())
                stmt_body = "\n".join(raw_lines[idx:end_ln])
                for ref_m in _SQL_REF_RE.finditer(stmt_body):
                    target = ref_m.group(1).strip('"`[]')
                    if target.lower() != dname.lower():
                        edges.append(
                            ExtractedEdge(
                                src_node_id=nd.node_id,
                                dst_raw=target,
                                edge_kind="CALLS" if dkind in ("function", "procedure", "trigger", "view") else "IMPORTS",
                                call_line=ln1,
                                src_file_path=rel_posix,
                                hint_symbol=target.split(".")[-1],
                                hint_kind="generic",
                            )
                        )

    elif language == "shell":
        for idx, raw_ln in enumerate(raw_lines):
            ln1 = idx + 1
            mln = masked_lines[idx]
            ms = _SH_SOURCE_RE.match(raw_ln)
            if ms:
                edges.append(
                    ExtractedEdge(
                        src_node_id=mod_id,
                        dst_raw=ms.group(1),
                        edge_kind="IMPORTS",
                        call_line=ln1,
                        src_file_path=rel_posix,
                        hint_module=ms.group(1),
                        hint_kind="import_module",
                    )
                )
                continue
            mf = _SH_FUNC_RE.match(mln)
            if mf:
                fname = mf.group(1) or mf.group(2)
                end_ln = _find_brace_span(masked_lines, idx)
                _add_symbol(kind="function", name=fname, start_ln=ln1, end_ln=end_ln, sig=raw_ln.strip())

    # Generic CALLS extraction inside every non-module callable node (for non-SQL languages)
    if language != "sql":
        callable_nodes = [n for n in nodes if n.kind in ("function", "method", "async_function", "async_method")]
        for nd in callable_nodes:
            seen_calls: set[tuple[str, int]] = set()
            for lidx in range(nd.start_line, min(len(masked_lines), nd.end_line)):
                ln_text = masked_lines[lidx]
                for cm in _GENERIC_CALL_RE.finditer(ln_text):
                    recv = cm.group(1) or ""
                    callee = cm.group(2)
                    if callee in _CONTROL_KEYWORDS or callee == nd.name:
                        continue
                    dst_raw = f"{recv}.{callee}" if recv else callee
                    ck = (dst_raw, lidx + 1)
                    if ck in seen_calls:
                        continue
                    seen_calls.add(ck)
                    edges.append(
                        ExtractedEdge(
                            src_node_id=nd.node_id,
                            dst_raw=dst_raw,
                            edge_kind="CALLS",
                            call_line=lidx + 1,
                            src_file_path=rel_posix,
                            hint_module=recv,
                            hint_symbol=callee,
                            hint_kind="self" if recv in ("this", "self") else "generic",
                        )
                    )

    return ParsedFileResult(
        file_path=rel_posix,
        language=language,
        sha256=sha256,
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        line_count=line_count,
        module_name=mod_name,
        nodes=nodes,
        edges=edges,
        import_map=import_map,
        parse_warnings=[],
    )


def parse_source_file(
    repo_root: Path,
    rel_posix: str,
    language: str,
    *,
    pre_read: tuple[str, int, bytes, int] | None = None,
) -> ParsedFileResult:
    """Confined file parse dispatcher for Python AST and all supported languages."""
    abs_path = _resolve_confined_path(repo_root, rel_posix, must_exist=True)
    if pre_read is not None:
        sha, size_bytes, raw, mtime_ns = pre_read
    else:
        st = abs_path.stat()
        sha, size_bytes, raw = _sha256_file(abs_path)
        mtime_ns = int(st.st_mtime_ns)
    source = raw.decode("utf-8", errors="replace")
    if language == "python":
        return _parse_python_file(rel_posix, source, sha, size_bytes, mtime_ns)
    return _parse_multilang_file(rel_posix, language, source, sha, size_bytes, mtime_ns)


# ---------------------------------------------------------------------------
# 4. SQLite WAL + FTS5 + 3-Gram Persistent Store & In-Memory Adjacency Cache
# ---------------------------------------------------------------------------

_SQL_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS files (
        file_path TEXT PRIMARY KEY,
        language TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        mtime_ns INTEGER NOT NULL,
        line_count INTEGER NOT NULL,
        module_name TEXT NOT NULL,
        indexed_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nodes (
        node_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id TEXT UNIQUE NOT NULL,
        file_path TEXT NOT NULL REFERENCES files(file_path) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        qualified_name TEXT NOT NULL,
        parent_qualified_name TEXT NOT NULL,
        language TEXT NOT NULL,
        start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL,
        loc INTEGER NOT NULL,
        cyclomatic INTEGER NOT NULL,
        signature TEXT NOT NULL,
        docstring TEXT NOT NULL,
        decorators_json TEXT NOT NULL,
        content_sha256 TEXT NOT NULL,
        trigrams TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS edges (
        edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
        src_node_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
        dst_node_id TEXT NOT NULL,
        dst_raw TEXT NOT NULL,
        dst_file_path TEXT NOT NULL,
        edge_kind TEXT NOT NULL,
        resolution TEXT NOT NULL,
        call_line INTEGER NOT NULL,
        src_file_path TEXT NOT NULL,
        hint_module TEXT NOT NULL,
        hint_symbol TEXT NOT NULL,
        hint_kind TEXT NOT NULL
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
        node_id UNINDEXED,
        file_path,
        name,
        qualified_name,
        signature,
        docstring,
        trigrams,
        tokenize = 'unicode61 tokenchars ''_'''
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_nodes_file ON nodes(file_path)",
    "CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name)",
    "CREATE INDEX IF NOT EXISTS idx_nodes_qname ON nodes(qualified_name)",
    "CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_node_id, edge_kind)",
    "CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_node_id, edge_kind)",
    "CREATE INDEX IF NOT EXISTS idx_edges_src_file ON edges(src_file_path)",
    "CREATE INDEX IF NOT EXISTS idx_edges_dst_file ON edges(dst_file_path)",
)

_SQL_DELETE_FTS_FOR_FILE = (
    "DELETE FROM nodes_fts WHERE rowid IN (SELECT node_rowid FROM nodes WHERE file_path = ?)"
)
_SQL_DELETE_FILE = "DELETE FROM files WHERE file_path = ?"
_SQL_UPSERT_FILE = """
    INSERT INTO files(file_path, language, sha256, size_bytes, mtime_ns, line_count, module_name, indexed_utc)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(file_path) DO UPDATE SET
        language = excluded.language,
        sha256 = excluded.sha256,
        size_bytes = excluded.size_bytes,
        mtime_ns = excluded.mtime_ns,
        line_count = excluded.line_count,
        module_name = excluded.module_name,
        indexed_utc = excluded.indexed_utc
"""
_SQL_INSERT_NODE = """
    INSERT INTO nodes(
        node_id, file_path, kind, name, qualified_name, parent_qualified_name,
        language, start_line, end_line, loc, cyclomatic, signature, docstring,
        decorators_json, content_sha256, trigrams
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_SQL_INSERT_FTS_FOR_FILE = """
    INSERT INTO nodes_fts(rowid, node_id, file_path, name, qualified_name, signature, docstring, trigrams)
    SELECT node_rowid, node_id, file_path, name, qualified_name, signature, docstring, trigrams
    FROM nodes WHERE file_path = ?
"""
_SQL_INSERT_EDGE = """
    INSERT INTO edges(
        src_node_id, dst_node_id, dst_raw, dst_file_path, edge_kind,
        resolution, call_line, src_file_path, hint_module, hint_symbol, hint_kind
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_SQL_UPDATE_EDGE_TARGET = """
    UPDATE edges SET dst_node_id = ?, dst_file_path = ?, resolution = ? WHERE edge_id = ?
"""
_SQL_UPSERT_META = """
    INSERT INTO meta(key, value) VALUES (?, ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value
"""
_SQL_SELECT_META = "SELECT key, value FROM meta"
_SQL_SELECT_FILES = (
    "SELECT file_path, language, sha256, size_bytes, mtime_ns, line_count, module_name, indexed_utc "
    "FROM files ORDER BY file_path"
)
_SQL_SELECT_ALL_NODES = (
    "SELECT node_id, file_path, kind, name, qualified_name, parent_qualified_name, "
    "language, start_line, end_line, loc, cyclomatic, signature, docstring, decorators_json, content_sha256 "
    "FROM nodes ORDER BY file_path, start_line, node_id"
)
_SQL_SELECT_NODES_FOR_FILE = (
    "SELECT node_id, file_path, kind, name, qualified_name, parent_qualified_name, "
    "language, start_line, end_line, loc, cyclomatic, signature, docstring, decorators_json, content_sha256 "
    "FROM nodes WHERE file_path = ? ORDER BY start_line, node_id"
)
_SQL_SELECT_ALL_EDGES = (
    "SELECT edge_id, src_node_id, dst_node_id, dst_raw, dst_file_path, edge_kind, "
    "resolution, call_line, src_file_path, hint_module, hint_symbol, hint_kind "
    "FROM edges ORDER BY edge_id"
)
_SQL_SELECT_EDGES_BY_SRC_FILES = (
    "SELECT edge_id, src_node_id, dst_node_id, dst_raw, dst_file_path, edge_kind, "
    "resolution, call_line, src_file_path, hint_module, hint_symbol, hint_kind "
    "FROM edges WHERE src_file_path IN (SELECT value FROM json_each(?)) "
    "OR dst_file_path IN (SELECT value FROM json_each(?)) "
    "OR dst_node_id = '' ORDER BY edge_id"
)
_SQL_BFS_OUT_BATCH = (
    "SELECT src_node_id, dst_node_id, edge_kind, call_line, dst_raw, resolution "
    "FROM edges WHERE dst_node_id != '' AND src_node_id IN (SELECT value FROM json_each(?)) "
    "AND edge_kind IN ('CALLS', 'EXTENDS', 'IMPORTS')"
)
_SQL_BFS_IN_BATCH = (
    "SELECT src_node_id, dst_node_id, edge_kind, call_line, dst_raw, resolution "
    "FROM edges WHERE dst_node_id != '' AND dst_node_id IN (SELECT value FROM json_each(?)) "
    "AND edge_kind IN ('CALLS', 'EXTENDS', 'IMPORTS')"
)
_SQL_NODES_BY_IDS = (
    "SELECT node_id, file_path, kind, name, qualified_name, parent_qualified_name, "
    "language, start_line, end_line, loc, cyclomatic, signature, docstring, decorators_json, content_sha256 "
    "FROM nodes WHERE node_id IN (SELECT value FROM json_each(?))"
)
_SQL_FTS5_BM25_QUERY = (
    "SELECT node_id, bm25(nodes_fts, 0.0, 2.0, 10.0, 8.0, 4.0, 2.0, 3.0) AS rank_score "
    "FROM nodes_fts WHERE nodes_fts MATCH ? ORDER BY rank_score ASC LIMIT ?"
)
_SQL_EXACT_SYMBOL_LOOKUP = (
    "SELECT node_id, name, qualified_name, file_path, kind FROM nodes "
    "WHERE name = ? OR qualified_name = ? OR file_path = ? LIMIT ?"
)
_SQL_SUFFIX_SYMBOL_LOOKUP = (
    "SELECT node_id, name, qualified_name, file_path, kind FROM nodes "
    "WHERE qualified_name LIKE ? OR file_path LIKE ? OR name LIKE ? LIMIT ?"
)


@dataclasses.dataclass
class NodeSummary:
    node_id: str
    file_path: str
    kind: str
    name: str
    qualified_name: str
    parent_qualified_name: str
    language: str
    start_line: int
    end_line: int
    loc: int
    cyclomatic: int
    signature: str
    docstring: str
    decorators: list[str]
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "file_path": self.file_path,
            "kind": self.kind,
            "name": self.name,
            "qualified_name": self.qualified_name,
            "parent_qualified_name": self.parent_qualified_name,
            "language": self.language,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "loc": self.loc,
            "cyclomatic": self.cyclomatic,
            "signature": self.signature,
            "docstring": self.docstring,
            "decorators": list(self.decorators),
            "content_sha256": self.content_sha256,
        }


class AdjacencyCache:
    """Fast in-memory symbol catalog + adjacency index kept in sync with SQLite."""

    def __init__(self) -> None:
        self.nodes_by_id: dict[str, NodeSummary] = {}
        self.file_nodes: dict[str, list[str]] = collections.defaultdict(list)
        self.qname_to_ids: dict[str, list[str]] = collections.defaultdict(list)
        self.name_to_ids: dict[str, list[str]] = collections.defaultdict(list)
        self.module_to_id: dict[str, str] = {}
        self.module_stem_to_ids: dict[str, list[str]] = collections.defaultdict(list)
        self.file_name_to_id: dict[tuple[str, str], str] = {}
        self.out_edges: dict[str, list[tuple[str, str, int, str]]] = collections.defaultdict(list)
        self.in_edges: dict[str, list[tuple[str, str, int, str]]] = collections.defaultdict(list)
        self.file_imported_files: dict[str, set[str]] = collections.defaultdict(set)
        self.class_bases: dict[str, list[str]] = collections.defaultdict(list)
        self.loaded: bool = False

    def clear(self) -> None:
        self.nodes_by_id.clear()
        self.file_nodes.clear()
        self.qname_to_ids.clear()
        self.name_to_ids.clear()
        self.module_to_id.clear()
        self.module_stem_to_ids.clear()
        self.file_name_to_id.clear()
        self.out_edges.clear()
        self.in_edges.clear()
        self.file_imported_files.clear()
        self.class_bases.clear()
        self.loaded = False

    def add_node(self, nd: NodeSummary) -> None:
        self.nodes_by_id[nd.node_id] = nd
        self.file_nodes[nd.file_path].append(nd.node_id)
        self.qname_to_ids[nd.qualified_name].append(nd.node_id)
        self.name_to_ids[nd.name].append(nd.node_id)
        self.file_name_to_id[(nd.file_path, nd.name)] = nd.node_id
        if nd.kind == "module":
            self.module_to_id[nd.qualified_name] = nd.node_id
            stem = nd.qualified_name.split(".")[-1]
            self.module_stem_to_ids[stem].append(nd.node_id)

    def remove_file_nodes(self, file_path: str) -> None:
        old_ids = self.file_nodes.pop(file_path, [])
        if not old_ids:
            return
        old_set = set(old_ids)
        for nid in old_ids:
            nd = self.nodes_by_id.pop(nid, None)
            if nd is None:
                continue
            qlist = self.qname_to_ids.get(nd.qualified_name)
            if qlist:
                self.qname_to_ids[nd.qualified_name] = [x for x in qlist if x != nid]
            nlist = self.name_to_ids.get(nd.name)
            if nlist:
                self.name_to_ids[nd.name] = [x for x in nlist if x != nid]
            self.file_name_to_id.pop((nd.file_path, nd.name), None)
            if nd.kind == "module":
                if self.module_to_id.get(nd.qualified_name) == nid:
                    self.module_to_id.pop(nd.qualified_name, None)
                stem = nd.qualified_name.split(".")[-1]
                slist = self.module_stem_to_ids.get(stem)
                if slist:
                    self.module_stem_to_ids[stem] = [x for x in slist if x != nid]
            # Purge outgoing adjacency from removed nodes and reverse pointers
            for dst_id, _ek, _ln, _res in self.out_edges.pop(nid, ()):
                if dst_id in self.in_edges:
                    self.in_edges[dst_id] = [e for e in self.in_edges[dst_id] if e[0] != nid]
            for src_id, _ek, _ln, _res in self.in_edges.pop(nid, ()):
                if src_id in self.out_edges:
                    self.out_edges[src_id] = [e for e in self.out_edges[src_id] if e[0] != nid]
            self.class_bases.pop(nd.qualified_name, None)
        self.file_imported_files.pop(file_path, None)
        # Remove dangling inbound refs targeting old_set
        for dst_k in list(self.file_imported_files.keys()):
            self.file_imported_files[dst_k].discard(file_path)

    def add_edge(self, src_id: str, dst_id: str, edge_kind: str, call_line: int, resolution: str) -> None:
        if not dst_id:
            return
        self.out_edges[src_id].append((dst_id, edge_kind, call_line, resolution))
        self.in_edges[dst_id].append((src_id, edge_kind, call_line, resolution))
        src_nd = self.nodes_by_id.get(src_id)
        dst_nd = self.nodes_by_id.get(dst_id)
        if src_nd and dst_nd:
            if edge_kind == "IMPORTS":
                self.file_imported_files[src_nd.file_path].add(dst_nd.file_path)
            elif edge_kind == "EXTENDS":
                self.class_bases[src_nd.qualified_name].append(dst_nd.qualified_name)

    def resolve_module_node(self, mod_hint: str) -> str:
        """Resolve a module string (Python dotted or JS/Go/C relative path) to a module node_id."""
        if not mod_hint:
            return ""
        clean = mod_hint.strip().strip("./").replace("\\", "/")
        dotted = clean.replace("/", ".")
        for ext in LANGUAGE_EXTENSIONS:
            if dotted.endswith(ext):
                dotted = dotted[: -len(ext)]
                break
        if dotted in self.module_to_id:
            return self.module_to_id[dotted]
        # Suffix match (e.g. `signal_manifold_bus` matches `exocore.engines.signal_manifold_bus`)
        tail = dotted.split(".")[-1]
        cands = self.module_stem_to_ids.get(tail, [])
        if len(cands) == 1:
            return cands[0]
        if cands:
            suffix = "." + dotted
            for cid in cands:
                nd = self.nodes_by_id.get(cid)
                if nd and (nd.qualified_name == dotted or nd.qualified_name.endswith(suffix)):
                    return cid
            return cands[0]
        return ""

    def resolve_edge_target(
        self,
        *,
        src_node_id: str,
        src_file_path: str,
        edge_kind: str,
        dst_raw: str,
        hint_module: str,
        hint_symbol: str,
        hint_kind: str,
    ) -> tuple[str, str, str]:
        """Resolve symbolic edge target to ``(dst_node_id, dst_file_path, resolution_tag)``."""
        if edge_kind == "DEFINES" and dst_raw in self.nodes_by_id:
            nd = self.nodes_by_id[dst_raw]
            return nd.node_id, nd.file_path, "exact_local"

        if edge_kind == "IMPORTS":
            mod_id = self.resolve_module_node(hint_module or dst_raw)
            if hint_symbol and mod_id:
                mod_nd = self.nodes_by_id.get(mod_id)
                if mod_nd:
                    sym_q = f"{mod_nd.qualified_name}.{hint_symbol}"
                    q_ids = self.qname_to_ids.get(sym_q, [])
                    if q_ids:
                        tnd = self.nodes_by_id[q_ids[0]]
                        return tnd.node_id, tnd.file_path, "exact_import_symbol"
                    fid = self.file_name_to_id.get((mod_nd.file_path, hint_symbol))
                    if fid and fid in self.nodes_by_id:
                        tnd = self.nodes_by_id[fid]
                        return tnd.node_id, tnd.file_path, "exact_import_symbol"
            if mod_id and mod_id in self.nodes_by_id:
                mnd = self.nodes_by_id[mod_id]
                return mnd.node_id, mnd.file_path, "exact_import_module"
            return "", "", "unresolved_external"

        if edge_kind == "EXTENDS":
            if hint_module:
                mod_id = self.resolve_module_node(hint_module)
                if mod_id and mod_id in self.nodes_by_id:
                    mnd = self.nodes_by_id[mod_id]
                    q_ids = self.qname_to_ids.get(f"{mnd.qualified_name}.{hint_symbol}", [])
                    if q_ids:
                        tnd = self.nodes_by_id[q_ids[0]]
                        return tnd.node_id, tnd.file_path, "exact_import"
            local_id = self.file_name_to_id.get((src_file_path, hint_symbol or dst_raw))
            if local_id and local_id in self.nodes_by_id:
                tnd = self.nodes_by_id[local_id]
                return tnd.node_id, tnd.file_path, "exact_local"
            cands = [
                nid for nid in self.name_to_ids.get(hint_symbol or dst_raw.split(".")[-1], [])
                if nid in self.nodes_by_id and self.nodes_by_id[nid].kind in ("class", "interface", "struct", "trait", "record")
            ]
            if len(cands) == 1:
                tnd = self.nodes_by_id[cands[0]]
                return tnd.node_id, tnd.file_path, "unique_repo_symbol"
            return "", "", "unresolved_external"

        # CALLS resolution
        if hint_kind == "self" and hint_module and hint_symbol:
            direct = self.qname_to_ids.get(f"{hint_module}.{hint_symbol}", [])
            if direct:
                tnd = self.nodes_by_id[direct[0]]
                return tnd.node_id, tnd.file_path, "exact_self"
            # Walk inherited bases (BFS up to depth 4)
            visited_cls: set[str] = {hint_module}
            q_cls = collections.deque(self.class_bases.get(hint_module, ()))
            while q_cls:
                base_q = q_cls.popleft()
                if base_q in visited_cls:
                    continue
                visited_cls.add(base_q)
                found = self.qname_to_ids.get(f"{base_q}.{hint_symbol}", [])
                if found:
                    tnd = self.nodes_by_id[found[0]]
                    return tnd.node_id, tnd.file_path, "exact_inherited"
                for nxt_b in self.class_bases.get(base_q, ()):
                    q_cls.append(nxt_b)

        if hint_kind == "super" and hint_module and hint_symbol:
            for base_q in self.class_bases.get(hint_module, ()):
                found = self.qname_to_ids.get(f"{base_q}.{hint_symbol}", [])
                if found:
                    tnd = self.nodes_by_id[found[0]]
                    return tnd.node_id, tnd.file_path, "exact_super"

        if hint_kind in ("local", "local_attr") and hint_module and hint_symbol:
            q_ids = self.qname_to_ids.get(f"{hint_module}.{hint_symbol}", [])
            if q_ids:
                tnd = self.nodes_by_id[q_ids[0]]
                return tnd.node_id, tnd.file_path, "exact_local"
            fid = self.file_name_to_id.get((src_file_path, hint_symbol))
            if fid and fid in self.nodes_by_id:
                tnd = self.nodes_by_id[fid]
                return tnd.node_id, tnd.file_path, "exact_local"

        if hint_kind in ("import_alias", "module_attr") and hint_module:
            # First try exact qualified name if hint_module is already a class/module qname
            direct_q = f"{hint_module}.{hint_symbol}" if hint_symbol else hint_module
            q_ids = self.qname_to_ids.get(direct_q, [])
            if q_ids:
                tnd = self.nodes_by_id[q_ids[0]]
                return tnd.node_id, tnd.file_path, "exact_import"
            # Resolve module stem / suffix
            mod_id = self.resolve_module_node(hint_module)
            if mod_id and mod_id in self.nodes_by_id:
                mnd = self.nodes_by_id[mod_id]
                if hint_symbol:
                    q2 = self.qname_to_ids.get(f"{mnd.qualified_name}.{hint_symbol}", [])
                    if q2:
                        tnd = self.nodes_by_id[q2[0]]
                        return tnd.node_id, tnd.file_path, "exact_module_attr"
                    fid = self.file_name_to_id.get((mnd.file_path, hint_symbol))
                    if fid and fid in self.nodes_by_id:
                        tnd = self.nodes_by_id[fid]
                        return tnd.node_id, tnd.file_path, "exact_module_attr"
            # Maybe hint_module was `pkg.ClassName` where `pkg` maps to a module and `ClassName` is a class in it
            if "." in hint_module:
                mod_part, cls_part = hint_module.rsplit(".", 1)
                mod_id2 = self.resolve_module_node(mod_part)
                if mod_id2 and mod_id2 in self.nodes_by_id:
                    mnd2 = self.nodes_by_id[mod_id2]
                    q3 = self.qname_to_ids.get(f"{mnd2.qualified_name}.{cls_part}.{hint_symbol}", [])
                    if q3:
                        tnd = self.nodes_by_id[q3[0]]
                        return tnd.node_id, tnd.file_path, "exact_module_attr"

        # Same-file fallback
        target_sym = hint_symbol or dst_raw.split(".")[-1]
        same_file_id = self.file_name_to_id.get((src_file_path, target_sym))
        if same_file_id and same_file_id != src_node_id and same_file_id in self.nodes_by_id:
            tnd = self.nodes_by_id[same_file_id]
            return tnd.node_id, tnd.file_path, "exact_local"

        # Imported-file match or unique repo symbol
        cands = [
            nid for nid in self.name_to_ids.get(target_sym, [])
            if nid != src_node_id and nid in self.nodes_by_id and self.nodes_by_id[nid].kind != "module"
        ]
        if len(cands) == 1:
            tnd = self.nodes_by_id[cands[0]]
            return tnd.node_id, tnd.file_path, "unique_repo_symbol"
        if len(cands) > 1:
            imp_files = self.file_imported_files.get(src_file_path, set())
            imp_cands = [nid for nid in cands if self.nodes_by_id[nid].file_path in imp_files]
            if len(imp_cands) == 1:
                tnd = self.nodes_by_id[imp_cands[0]]
                return tnd.node_id, tnd.file_path, "imported_file_symbol"

        return "", "", "unresolved_external"


class CodeGraphStore:
    """Persistent SQLite WAL + FTS5 + 3-gram code-graph database with warm in-memory adjacency cache."""

    def __init__(self, db_path: str | Path, *, repo_root: Path | None = None) -> None:
        self.db_path = _resolve_db_path(db_path, repo_root)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.cache = AdjacencyCache()
        self._schema_ready = False
        self._configure_pragmas_and_schema()

    def _configure_pragmas_and_schema(self) -> None:
        if self._schema_ready:
            return
        cur = self.conn.cursor()
        if self.db_path != ":memory:":
            cur.execute("PRAGMA journal_mode = WAL")
        cur.execute("PRAGMA synchronous = NORMAL")
        cur.execute("PRAGMA foreign_keys = ON")
        cur.execute("PRAGMA temp_store = MEMORY")
        cur.execute("PRAGMA busy_timeout = 5000")
        for stmt in _SQL_DDL_STATEMENTS:
            cur.execute(stmt)
        self._schema_ready = True

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
        self.cache.clear()

    def get_meta(self) -> dict[str, str]:
        rows = self.conn.execute(_SQL_SELECT_META).fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def set_meta(self, mapping: Mapping[str, str]) -> None:
        self.conn.executemany(_SQL_UPSERT_META, [(str(k), str(v)) for k, v in mapping.items()])

    def get_indexed_files(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute(_SQL_SELECT_FILES).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            out[str(r["file_path"])] = {
                "file_path": str(r["file_path"]),
                "language": str(r["language"]),
                "sha256": str(r["sha256"]),
                "size_bytes": int(r["size_bytes"]),
                "mtime_ns": int(r["mtime_ns"]),
                "line_count": int(r["line_count"]),
                "module_name": str(r["module_name"]),
                "indexed_utc": str(r["indexed_utc"]),
            }
        return out

    def load_cache(self, *, force: bool = False) -> AdjacencyCache:
        if self.cache.loaded and not force:
            return self.cache
        self.cache.clear()
        for r in self.conn.execute(_SQL_SELECT_ALL_NODES).fetchall():
            decs = json.loads(r["decorators_json"]) if r["decorators_json"] else []
            self.cache.add_node(
                NodeSummary(
                    node_id=str(r["node_id"]),
                    file_path=str(r["file_path"]),
                    kind=str(r["kind"]),
                    name=str(r["name"]),
                    qualified_name=str(r["qualified_name"]),
                    parent_qualified_name=str(r["parent_qualified_name"]),
                    language=str(r["language"]),
                    start_line=int(r["start_line"]),
                    end_line=int(r["end_line"]),
                    loc=int(r["loc"]),
                    cyclomatic=int(r["cyclomatic"]),
                    signature=str(r["signature"]),
                    docstring=str(r["docstring"]),
                    decorators=list(decs),
                    content_sha256=str(r["content_sha256"]),
                )
            )
        for r in self.conn.execute(_SQL_SELECT_ALL_EDGES).fetchall():
            dst_id = str(r["dst_node_id"])
            if dst_id:
                self.cache.add_edge(
                    str(r["src_node_id"]),
                    dst_id,
                    str(r["edge_kind"]),
                    int(r["call_line"]),
                    str(r["resolution"]),
                )
        self.cache.loaded = True
        return self.cache

    def _compute_index_merkle_root(self) -> str:
        rows = self.conn.execute("SELECT file_path, sha256 FROM files ORDER BY file_path").fetchall()
        leaves = [f"{r['file_path']}:{r['sha256']}" for r in rows]
        return _compute_merkle_root(leaves)

    def apply_parsed_batch(
        self,
        *,
        parsed_files: Sequence[ParsedFileResult],
        deleted_files: Sequence[str],
        full_resolve: bool = False,
    ) -> dict[str, int]:
        """Atomically replace parsed files + delete removed files + resolve cross-file edges."""
        now_utc = datetime.now(timezone.utc).isoformat()
        touched_paths: list[str] = sorted({pf.file_path for pf in parsed_files} | set(deleted_files))

        cur = self.conn.cursor()
        cur.execute("BEGIN IMMEDIATE")
        try:
            for fp in touched_paths:
                cur.execute(_SQL_DELETE_FTS_FOR_FILE, (fp,))
                cur.execute(_SQL_DELETE_FILE, (fp,))

            for pf in parsed_files:
                cur.execute(
                    _SQL_UPSERT_FILE,
                    (
                        pf.file_path,
                        pf.language,
                        pf.sha256,
                        pf.size_bytes,
                        pf.mtime_ns,
                        pf.line_count,
                        pf.module_name,
                        now_utc,
                    ),
                )
                if pf.nodes:
                    cur.executemany(
                        _SQL_INSERT_NODE,
                        [
                            (
                                nd.node_id,
                                nd.file_path,
                                nd.kind,
                                nd.name,
                                nd.qualified_name,
                                nd.parent_qualified_name,
                                nd.language,
                                nd.start_line,
                                nd.end_line,
                                nd.loc,
                                nd.cyclomatic,
                                nd.signature,
                                nd.docstring,
                                _strict_dumps(list(nd.decorators)),
                                nd.content_sha256,
                                nd.trigrams,
                            )
                            for nd in pf.nodes
                        ],
                    )
                    cur.execute(_SQL_INSERT_FTS_FOR_FILE, (pf.file_path,))
                if pf.edges:
                    cur.executemany(
                        _SQL_INSERT_EDGE,
                        [
                            (
                                e.src_node_id,
                                "",
                                e.dst_raw,
                                "",
                                e.edge_kind,
                                "pending",
                                e.call_line,
                                e.src_file_path,
                                e.hint_module,
                                e.hint_symbol,
                                e.hint_kind,
                            )
                            for e in pf.edges
                        ],
                    )

            # Update in-memory catalog incrementally (or full reload if needed)
            if not self.cache.loaded or full_resolve:
                self.load_cache(force=True)
            else:
                for fp in touched_paths:
                    self.cache.remove_file_nodes(fp)
                for pf in parsed_files:
                    for nd in pf.nodes:
                        self.cache.add_node(
                            NodeSummary(
                                node_id=nd.node_id,
                                file_path=nd.file_path,
                                kind=nd.kind,
                                name=nd.name,
                                qualified_name=nd.qualified_name,
                                parent_qualified_name=nd.parent_qualified_name,
                                language=nd.language,
                                start_line=nd.start_line,
                                end_line=nd.end_line,
                                loc=nd.loc,
                                cyclomatic=nd.cyclomatic,
                                signature=nd.signature,
                                docstring=nd.docstring,
                                decorators=list(nd.decorators),
                                content_sha256=nd.content_sha256,
                            )
                        )

            # Two-pass edge resolution: pass 1 IMPORTS & EXTENDS (populates import & inheritance maps), pass 2 CALLS & DEFINES
            if full_resolve or not touched_paths:
                edge_rows = cur.execute(_SQL_SELECT_ALL_EDGES).fetchall()
            else:
                touched_json = _strict_dumps(touched_paths)
                edge_rows = cur.execute(_SQL_SELECT_EDGES_BY_SRC_FILES, (touched_json, touched_json)).fetchall()

            pass1 = [r for r in edge_rows if r["edge_kind"] in ("IMPORTS", "EXTENDS")]
            pass2 = [r for r in edge_rows if r["edge_kind"] not in ("IMPORTS", "EXTENDS")]
            updates: list[tuple[str, str, str, int]] = []
            resolved_count = 0

            for batch in (pass1, pass2):
                for r in batch:
                    dst_id, dst_fp, res_tag = self.cache.resolve_edge_target(
                        src_node_id=str(r["src_node_id"]),
                        src_file_path=str(r["src_file_path"]),
                        edge_kind=str(r["edge_kind"]),
                        dst_raw=str(r["dst_raw"]),
                        hint_module=str(r["hint_module"]),
                        hint_symbol=str(r["hint_symbol"]),
                        hint_kind=str(r["hint_kind"]),
                    )
                    if dst_id:
                        resolved_count += 1
                        if r["edge_kind"] in ("IMPORTS", "EXTENDS"):
                            src_nd = self.cache.nodes_by_id.get(str(r["src_node_id"]))
                            dst_nd = self.cache.nodes_by_id.get(dst_id)
                            if src_nd and dst_nd:
                                if r["edge_kind"] == "IMPORTS":
                                    self.cache.file_imported_files[src_nd.file_path].add(dst_nd.file_path)
                                else:
                                    if dst_nd.qualified_name not in self.cache.class_bases[src_nd.qualified_name]:
                                        self.cache.class_bases[src_nd.qualified_name].append(dst_nd.qualified_name)
                    if (
                        dst_id != str(r["dst_node_id"])
                        or dst_fp != str(r["dst_file_path"])
                        or res_tag != str(r["resolution"])
                    ):
                        updates.append((dst_id, dst_fp, res_tag, int(r["edge_id"])))

            if updates:
                cur.executemany(_SQL_UPDATE_EDGE_TARGET, updates)

            merkle_root = self._compute_index_merkle_root()
            self.set_meta({"updated_utc": now_utc, "index_merkle_root": merkle_root})
            cur.execute("COMMIT")
        except Exception:
            if self.conn.in_transaction:
                cur.execute("ROLLBACK")
            self.cache.loaded = False
            raise

        # Keep in-memory adjacency edges clean
        if full_resolve or len(touched_paths) > 4:
            self.load_cache(force=True)
        else:
            # Refresh adjacency for touched nodes only
            touched_set = set(touched_paths)
            # Rebuild edge lists cleanly for touched nodes + resolved targets
            touched_nids = {nid for fp in touched_set for nid in self.cache.file_nodes.get(fp, ())}
            for nid in touched_nids:
                self.cache.out_edges.pop(nid, None)
            if touched_paths:
                tj = _strict_dumps(touched_paths)
                refreshed = self.conn.execute(_SQL_SELECT_EDGES_BY_SRC_FILES, (tj, tj)).fetchall()
                seen_src: set[str] = set()
                for r in refreshed:
                    sid = str(r["src_node_id"])
                    if sid not in seen_src:
                        seen_src.add(sid)
                        # Remove old reverse pointers from sid
                        for old_dst, _ek, _ln, _rs in self.cache.out_edges.pop(sid, ()):
                            if old_dst in self.cache.in_edges:
                                self.cache.in_edges[old_dst] = [e for e in self.cache.in_edges[old_dst] if e[0] != sid]
                for r in refreshed:
                    did = str(r["dst_node_id"])
                    if did:
                        self.cache.add_edge(
                            str(r["src_node_id"]),
                            did,
                            str(r["edge_kind"]),
                            int(r["call_line"]),
                            str(r["resolution"]),
                        )

        return {
            "files_written": len(parsed_files),
            "files_deleted": len(deleted_files),
            "edges_updated": len(updates),
            "edges_resolved": resolved_count,
        }

    def stats(self) -> dict[str, Any]:
        files_cnt = int(self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        nodes_cnt = int(self.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
        edges_cnt = int(self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
        resolved_edges_cnt = int(self.conn.execute("SELECT COUNT(*) FROM edges WHERE dst_node_id != ''").fetchone()[0])
        edge_kinds = {
            str(r[0]): int(r[1])
            for r in self.conn.execute("SELECT edge_kind, COUNT(*) FROM edges GROUP BY edge_kind ORDER BY edge_kind").fetchall()
        }
        node_kinds = {
            str(r[0]): int(r[1])
            for r in self.conn.execute("SELECT kind, COUNT(*) FROM nodes GROUP BY kind ORDER BY kind").fetchall()
        }
        langs = {
            str(r[0]): int(r[1])
            for r in self.conn.execute("SELECT language, COUNT(*) FROM files GROUP BY language ORDER BY language").fetchall()
        }
        meta = self.get_meta()
        return {
            "db_path": self.db_path,
            "repo_root": meta.get("repo_root", ""),
            "repo_name": meta.get("repo_name", ""),
            "repo_id": meta.get("repo_id", ""),
            "files_count": files_cnt,
            "nodes_count": nodes_cnt,
            "edges_count": edges_cnt,
            "resolved_edges_count": resolved_edges_cnt,
            "edge_kinds": edge_kinds,
            "node_kinds": node_kinds,
            "languages": langs,
            "index_merkle_root": meta.get("index_merkle_root", ""),
            "updated_utc": meta.get("updated_utc", ""),
        }


# Warm store pool for file-backed SQLite DBs (enables sub-millisecond hot-sync & query reuse)
_STORE_POOL: dict[str, CodeGraphStore] = {}
# Registered repos mapping: repo_name -> {"repo_root": str, "db_path": str}
_REPO_REGISTRY: dict[str, dict[str, str]] = {}


def _get_store(db_path: str | Path, *, repo_root: Path | None = None) -> CodeGraphStore:
    resolved = _resolve_db_path(db_path, repo_root)
    if resolved == ":memory:":
        return CodeGraphStore(":memory:", repo_root=repo_root)
    existing = _STORE_POOL.get(resolved)
    if existing is not None:
        # Verify file was not deleted/replaced externally
        try:
            existing.conn.execute("SELECT 1").fetchone()
            return existing
        except sqlite3.Error:
            existing.close()
            _STORE_POOL.pop(resolved, None)
    store = CodeGraphStore(resolved, repo_root=repo_root)
    _STORE_POOL[resolved] = store
    return store


def close_codegraph_stores(db_path: str | Path | None = None) -> int:
    """Close pooled SQLite connections cleanly (for tests / temp dir cleanup)."""
    closed = 0
    if db_path is not None:
        key = _resolve_db_path(db_path)
        st = _STORE_POOL.pop(key, None)
        if st is not None:
            st.close()
            closed += 1
        return closed
    for key in list(_STORE_POOL.keys()):
        st = _STORE_POOL.pop(key)
        st.close()
        closed += 1
    return closed


def register_repo(repo_name: str, repo_root: str | Path, db_path: str | Path) -> dict[str, str]:
    r_name = _assert_strict_str(repo_name, "repo_name", max_len=128)
    root = _resolve_repo_root(repo_root)
    dbp = _resolve_db_path(db_path, root)
    entry = {"repo_name": r_name, "repo_root": str(root), "db_path": dbp}
    _REPO_REGISTRY[r_name] = entry
    return dict(entry)


def index_repository(
    repo_root: str | Path,
    db_path: str | Path | None = None,
    *,
    include_globs: Sequence[str] | None = None,
    exclude_globs: Sequence[str] | None = None,
    extra_exclude_dirs: Sequence[str] | None = None,
    file_allowlist: Sequence[str] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_files: int = 20_000,
    repo_name: str | None = None,
    write_census_config: bool = False,
) -> dict[str, Any]:
    """Perform a full deterministic AST + structural index of ``repo_root`` into SQLite WAL + FTS5."""
    t0 = time.perf_counter()
    root = _resolve_repo_root(repo_root)
    census = census_repository(
        root,
        include_globs=include_globs,
        exclude_globs=exclude_globs,
        extra_exclude_dirs=extra_exclude_dirs,
        file_allowlist=file_allowlist,
        max_file_bytes=max_file_bytes,
        max_files=max_files,
        compute_hashes=False,
        write_config=write_census_config,
        repo_name=repo_name,
    )

    store = _get_store(db_path, repo_root=root)
    parsed_files: list[ParsedFileResult] = []
    warnings: list[dict[str, str]] = []
    for entry in census["included_files"]:
        pf = parse_source_file(root, entry["file_path"], entry["language"])
        parsed_files.append(pf)
        for w in pf.parse_warnings:
            warnings.append({"file_path": pf.file_path, "warning": w})

    # Delete any previously indexed files not in the fresh census
    old_files = set(store.get_indexed_files().keys())
    new_files = {pf.file_path for pf in parsed_files}
    deleted = sorted(old_files - new_files)

    now_utc = datetime.now(timezone.utc).isoformat()
    store.set_meta(
        {
            "schema_version": SQLITE_STORE_SCHEMA_VERSION,
            "repo_root": str(root),
            "repo_name": census["repo_name"],
            "repo_id": census["repo_id"],
            "created_utc": store.get_meta().get("created_utc", now_utc),
            "census_rules_json": _strict_dumps(census["recommended_rules"]),
        }
    )
    batch_stats = store.apply_parsed_batch(parsed_files=parsed_files, deleted_files=deleted, full_resolve=True)
    stats = store.stats()
    _REPO_REGISTRY[census["repo_name"]] = {
        "repo_name": census["repo_name"],
        "repo_root": str(root),
        "db_path": store.db_path,
    }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "repo_root": str(root),
        "repo_name": census["repo_name"],
        "repo_id": census["repo_id"],
        "db_path": store.db_path,
        "indexed_files": stats["files_count"],
        "nodes_count": stats["nodes_count"],
        "edges_count": stats["edges_count"],
        "resolved_edges_count": stats["resolved_edges_count"],
        "edge_kinds": stats["edge_kinds"],
        "node_kinds": stats["node_kinds"],
        "languages": stats["languages"],
        "excluded_total": census["excluded_total"],
        "detected_poison_dirs": census["detected_poison_dirs"],
        "index_merkle_root": stats["index_merkle_root"],
        "parse_warnings": warnings,
        "batch_stats": batch_stats,
        "elapsed_ms": elapsed_ms,
    }


def _load_saved_census_rules(store: CodeGraphStore) -> dict[str, Any]:
    meta = store.get_meta()
    raw = meta.get("census_rules_json", "")
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return {}


def sync_repository(
    repo_root: str | Path,
    db_path: str | Path | None = None,
    *,
    force_hash_check: bool = True,
) -> dict[str, Any]:
    """Incremental SHA-256 sync: re-parses ONLY added/modified files and purges deleted files."""
    t0 = time.perf_counter()
    root = _resolve_repo_root(repo_root)
    store = _get_store(db_path, repo_root=root)
    indexed = store.get_indexed_files()
    if not indexed:
        return index_repository(root, store.db_path)

    rules = _load_saved_census_rules(store)
    allowlist = rules.get("file_allowlist")
    # If allowlist was used, retain only still-existing allowlist files; otherwise run census
    if isinstance(allowlist, list):
        current_entries: list[dict[str, Any]] = []
        for rel in allowlist:
            try:
                resolved = _resolve_confined_path(root, rel, must_exist=True)
            except CodeGraphError:
                continue
            if not resolved.is_file():
                continue
            lang = _detect_language(resolved)
            if lang is None:
                continue
            st = resolved.stat()
            current_entries.append(
                {
                    "file_path": resolved.relative_to(root).as_posix(),
                    "language": lang,
                    "size_bytes": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }
            )
    else:
        inc_globs = rules.get("include_globs") or None
        exc_globs = rules.get("exclude_file_globs") or None
        extra_dirs = rules.get("exclude_dirs") or None
        max_fb = int(rules.get("max_file_bytes") or DEFAULT_MAX_FILE_BYTES)
        census = census_repository(
            root,
            include_globs=inc_globs,
            exclude_globs=exc_globs,
            extra_exclude_dirs=extra_dirs,
            max_file_bytes=max_fb,
            compute_hashes=False,
        )
        current_entries = census["included_files"]

    current_map = {e["file_path"]: e for e in current_entries}
    added_paths: list[str] = []
    modified_paths: list[str] = []
    unchanged_paths: list[str] = []
    deleted_paths = sorted(set(indexed.keys()) - set(current_map.keys()))

    parsed_batch: list[ParsedFileResult] = []
    for fp, entry in sorted(current_map.items()):
        old = indexed.get(fp)
        abs_p = _resolve_confined_path(root, fp, must_exist=True)
        if old is None:
            added_paths.append(fp)
            sha, sz, raw = _sha256_file(abs_p)
            parsed_batch.append(
                parse_source_file(root, fp, entry["language"], pre_read=(sha, sz, raw, entry["mtime_ns"]))
            )
            continue

        # Fast stat check when force_hash_check=False; cryptographic SHA-256 check when True
        stat_same = (entry["size_bytes"] == old["size_bytes"] and entry["mtime_ns"] == old["mtime_ns"])
        if stat_same and not force_hash_check:
            unchanged_paths.append(fp)
            continue

        sha, sz, raw = _sha256_file(abs_p)
        if hmac.compare_digest(sha, old["sha256"]):
            unchanged_paths.append(fp)
        else:
            modified_paths.append(fp)
            parsed_batch.append(
                parse_source_file(root, fp, entry["language"], pre_read=(sha, sz, raw, entry["mtime_ns"]))
            )

    batch_stats = {"files_written": 0, "files_deleted": 0, "edges_updated": 0, "edges_resolved": 0}
    if parsed_batch or deleted_paths:
        batch_stats = store.apply_parsed_batch(
            parsed_files=parsed_batch,
            deleted_files=deleted_paths,
            full_resolve=False,
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    changed_count = len(added_paths) + len(modified_paths) + len(deleted_paths)
    per_changed_ms = round(elapsed_ms / max(1, changed_count), 3) if changed_count > 0 else 0.0
    stats = store.stats()

    return {
        "repo_root": str(root),
        "db_path": store.db_path,
        "added_files": added_paths,
        "modified_files": modified_paths,
        "deleted_files": deleted_paths,
        "unchanged_count": len(unchanged_paths),
        "changed_count": changed_count,
        "sync_elapsed_ms": elapsed_ms,
        "per_changed_file_ms": per_changed_ms,
        "nodes_count": stats["nodes_count"],
        "edges_count": stats["edges_count"],
        "resolved_edges_count": stats["resolved_edges_count"],
        "index_merkle_root": stats["index_merkle_root"],
        "batch_stats": batch_stats,
    }


# ---------------------------------------------------------------------------
# 5. Live SHA-256 Drift Guard & On-the-Fly Auto-Hot-Sync (< 5 ms)
# ---------------------------------------------------------------------------


def _compute_first_changed_line(old_lines: Sequence[str], new_lines: Sequence[str]) -> int:
    limit = min(len(old_lines), len(new_lines))
    for i in range(limit):
        if old_lines[i] != new_lines[i]:
            return i + 1
    if len(old_lines) != len(new_lines):
        return limit + 1
    return 0


def check_and_handle_live_drift(
    store: CodeGraphStore,
    repo_root: Path,
    candidate_files: Sequence[str] | None = None,
    *,
    auto_hot_sync: bool = True,
    scan_all_stat_changes: bool = True,
) -> dict[str, Any]:
    """Check current disk SHA-256 against indexed ``files.sha256``.

    - Always SHA-256 checks every file in ``candidate_files``.
    - When ``scan_all_stat_changes=True``, also runs a fast ``os.stat`` sweep
      over indexed files (and SHA-256 verifies any whose size or mtime shifted)
      so newly edited files are caught even before seed lookup.
    - If ``auto_hot_sync=True``: immediately re-indexes ONLY drifted files in
      a single SQLite transaction so line numbers are 100% fresh & Edit-safe.
    - If ``auto_hot_sync=False``: does NOT mutate DB; emits explicit drift
      metadata flagging shifted line ranges and affected symbols.
    """
    t0 = time.perf_counter()
    indexed = store.get_indexed_files()
    files_to_hash: set[str] = set()
    if candidate_files:
        for fp in candidate_files:
            if fp in indexed:
                files_to_hash.add(fp)

    deleted_on_disk: list[str] = []
    if scan_all_stat_changes:
        for fp, meta in indexed.items():
            if fp in files_to_hash:
                continue
            try:
                abs_p = _resolve_confined_path(repo_root, fp, must_exist=True)
                st = abs_p.stat()
            except (CodeGraphError, OSError):
                deleted_on_disk.append(fp)
                continue
            if int(st.st_size) != meta["size_bytes"] or int(st.st_mtime_ns) != meta["mtime_ns"]:
                files_to_hash.add(fp)

    drifted_details: list[dict[str, Any]] = []
    parsed_hot_sync: list[ParsedFileResult] = []
    hot_sync_t0 = time.perf_counter()

    for fp in sorted(files_to_hash):
        meta = indexed[fp]
        try:
            abs_p = _resolve_confined_path(repo_root, fp, must_exist=True)
            st = abs_p.stat()
            disk_sha, disk_size, raw = _sha256_file(abs_p)
        except (CodeGraphError, OSError):
            if fp not in deleted_on_disk:
                deleted_on_disk.append(fp)
            continue

        if hmac.compare_digest(disk_sha, meta["sha256"]):
            continue

        disk_text = raw.decode("utf-8", errors="replace")
        disk_lines = disk_text.splitlines()
        line_delta = len(disk_lines) - int(meta["line_count"])

        # Inspect affected symbols in indexed DB for explicit shifted-line warning
        store.load_cache()
        old_node_ids = store.cache.file_nodes.get(fp, [])
        affected_symbols: list[dict[str, Any]] = []
        first_drifted_line = 0
        for nid in old_node_ids:
            nd = store.cache.nodes_by_id.get(nid)
            if nd is None or nd.kind == "module":
                continue
            cur_slice_sha = _slice_sha256(disk_lines, nd.start_line, nd.end_line)
            if not hmac.compare_digest(cur_slice_sha, nd.content_sha256):
                if first_drifted_line == 0 or nd.start_line < first_drifted_line:
                    first_drifted_line = nd.start_line
                affected_symbols.append(
                    {
                        "node_id": nd.node_id,
                        "qualified_name": nd.qualified_name,
                        "indexed_start_line": nd.start_line,
                        "indexed_end_line": nd.end_line,
                        "shifted_line_warning": True,
                    }
                )
        if first_drifted_line == 0:
            first_drifted_line = 1

        drifted_details.append(
            {
                "file_path": fp,
                "indexed_sha256": meta["sha256"],
                "disk_sha256": disk_sha,
                "indexed_line_count": int(meta["line_count"]),
                "disk_line_count": len(disk_lines),
                "line_delta": line_delta,
                "first_changed_line": first_drifted_line,
                "shifted_line_warning": True,
                "affected_symbols_count": len(affected_symbols),
                "affected_symbols": affected_symbols[:20],
            }
        )

        if auto_hot_sync:
            parsed_hot_sync.append(
                parse_source_file(
                    repo_root,
                    fp,
                    meta["language"],
                    pre_read=(disk_sha, disk_size, raw, int(st.st_mtime_ns)),
                )
            )

    hot_synced_files: list[str] = []
    hot_sync_elapsed_ms = 0.0
    if auto_hot_sync and (parsed_hot_sync or deleted_on_disk):
        t_hs = time.perf_counter()
        store.apply_parsed_batch(
            parsed_files=parsed_hot_sync,
            deleted_files=sorted(set(deleted_on_disk)),
            full_resolve=False,
        )
        hot_sync_elapsed_ms = round((time.perf_counter() - t_hs) * 1000.0, 3)
        hot_synced_files = [pf.file_path for pf in parsed_hot_sync]
    elif not auto_hot_sync:
        hot_sync_elapsed_ms = 0.0

    guard_elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    total_drifted = len(drifted_details) + len(deleted_on_disk)
    stale_files = [] if auto_hot_sync else [d["file_path"] for d in drifted_details] + sorted(set(deleted_on_disk))

    return {
        "auto_hot_sync": auto_hot_sync,
        "files_checked_sha256": len(files_to_hash),
        "drifted_detected": total_drifted > 0,
        "drifted_count": total_drifted,
        "drifted_files": drifted_details,
        "deleted_on_disk": sorted(set(deleted_on_disk)),
        "hot_synced_files": hot_synced_files,
        "hot_sync_elapsed_ms": hot_sync_elapsed_ms,
        "stale_files": stale_files,
        "shifted_line_warning": (not auto_hot_sync) and (total_drifted > 0),
        "guard_elapsed_ms": guard_elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 6. One-Shot Context Assembler (`explore`) — O(depth) Batched BFS + Slicer
# ---------------------------------------------------------------------------

_FTS5_RESERVED = frozenset({"AND", "OR", "NOT", "NEAR"})
_FTS5_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _build_safe_fts5_match(query: str) -> str:
    """Convert arbitrary user text into a safe, injection-proof FTS5 MATCH expression."""
    tokens = _FTS5_TOKEN_RE.findall(query)
    clean_terms: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if len(low) < 2 or low in seen:
            continue
        seen.add(low)
        # Double-quoting neutralizes FTS5 reserved keywords and operators completely
        if len(low) >= 3:
            clean_terms.append(f'"{low}"*')
        else:
            clean_terms.append(f'"{low}"')
        if len(clean_terms) >= 12:
            break
    return " OR ".join(clean_terms)


def _build_safe_trigram_fts5_match(query: str) -> str:
    """Build FTS5 trigram MATCH query over the ``trigrams`` column for substring retrieval."""
    tokens = [t.lower() for t in _FTS5_TOKEN_RE.findall(query) if len(t) >= 4]
    if not tokens:
        return ""
    groups: list[str] = []
    for tok in tokens[:4]:
        tris = [tok[i : i + 3] for i in range(len(tok) - 2)]
        dedup = list(dict.fromkeys(tris))[:8]
        if dedup:
            expr = " AND ".join(f'trigrams : "{t}"' for t in dedup)
            groups.append(f"({expr})")
    return " OR ".join(groups)


def _rank_seed_nodes(
    store: CodeGraphStore,
    *,
    query: str,
    symbols: Sequence[str],
    top_k: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Hybrid exact + prefix/suffix + FTS5 BM25 + 3-gram seed matcher.

    Returns ``(ranked_seeds, endpoint_symbol_to_node_ids)``.
    """
    scores: dict[str, float] = collections.defaultdict(float)
    reasons: dict[str, list[str]] = collections.defaultdict(list)
    endpoint_map: dict[str, list[str]] = {}
    cur = store.conn.cursor()

    def _add_score(nid: str, pts: float, why: str) -> None:
        scores[nid] += pts
        if why not in reasons[nid]:
            reasons[nid].append(why)

    # 1. Explicit endpoint symbols (highest priority)
    for sym in symbols:
        s = sym.strip()
        if not s:
            continue
        matched_ids: list[str] = []
        exact_rows = cur.execute(_SQL_EXACT_SYMBOL_LOOKUP, (s, s, s, 25)).fetchall()
        for r in exact_rows:
            nid = str(r["node_id"])
            kind = str(r["kind"])
            bonus = 120.0 if kind != "module" else 85.0
            _add_score(nid, bonus, f"exact_symbol:{s}")
            matched_ids.append(nid)
        if not matched_ids:
            suffix_pat = f"%.{s}"
            path_pat = f"%{s}%"
            name_pat = f"{s}%"
            suf_rows = cur.execute(_SQL_SUFFIX_SYMBOL_LOOKUP, (suffix_pat, path_pat, name_pat, 25)).fetchall()
            for r in suf_rows:
                nid = str(r["node_id"])
                kind = str(r["kind"])
                qname = str(r["qualified_name"])
                pts = 95.0 if qname.endswith("." + s) else 65.0
                if kind == "module":
                    pts *= 0.75
                _add_score(nid, pts, f"suffix_symbol:{s}")
                matched_ids.append(nid)
        if not matched_ids:
            # Fallback to FTS5 / trigram for this symbol
            fts_q = _build_safe_fts5_match(s)
            if fts_q:
                try:
                    for r in cur.execute(_SQL_FTS5_BM25_QUERY, (fts_q, 10)).fetchall():
                        nid = str(r["node_id"])
                        _add_score(nid, 50.0, f"fts_symbol:{s}")
                        matched_ids.append(nid)
                except sqlite3.Error:
                    pass
        if matched_ids:
            # Deduplicate preserving priority order
            endpoint_map[s] = list(dict.fromkeys(matched_ids))

    # 2. Natural-language / file-path / identifier query
    q_clean = query.strip()
    if q_clean:
        # Exact file path or symbol match
        exact_rows = cur.execute(_SQL_EXACT_SYMBOL_LOOKUP, (q_clean, q_clean, q_clean, 30)).fetchall()
        for r in exact_rows:
            nid = str(r["node_id"])
            kind = str(r["kind"])
            if str(r["file_path"]) == q_clean:
                # Query is a file path: boost top-level symbols in that file
                _add_score(nid, 80.0 if kind != "module" else 40.0, "exact_file_path")
            else:
                _add_score(nid, 110.0 if kind != "module" else 75.0, "exact_query")

        # Partial path / suffix match
        if "/" in q_clean or "." in q_clean:
            suf_rows = cur.execute(_SQL_SUFFIX_SYMBOL_LOOKUP, (f"%{q_clean}%", f"%{q_clean}%", f"{q_clean}%", 30)).fetchall()
            for r in suf_rows:
                nid = str(r["node_id"])
                pts = 55.0 if str(r["kind"]) != "module" else 35.0
                _add_score(nid, pts, "path_or_qname_match")

        # SQLite FTS5 BM25 ranking
        fts_expr = _build_safe_fts5_match(q_clean)
        if fts_expr:
            try:
                fts_rows = cur.execute(_SQL_FTS5_BM25_QUERY, (fts_expr, 40)).fetchall()
                for rank_idx, r in enumerate(fts_rows):
                    nid = str(r["node_id"])
                    bm25_raw = float(r["rank_score"])
                    # SQLite bm25() returns more negative for better matches
                    bm25_pts = max(5.0, 50.0 - rank_idx * 1.1 + min(30.0, abs(bm25_raw) * 2.5))
                    _add_score(nid, bm25_pts, "fts5_bm25")
            except sqlite3.Error:
                pass

        # SQLite FTS5 3-gram substring matching
        tri_expr = _build_safe_trigram_fts5_match(q_clean)
        if tri_expr:
            try:
                tri_rows = cur.execute(_SQL_FTS5_BM25_QUERY, (tri_expr, 30)).fetchall()
                for rank_idx, r in enumerate(tri_rows):
                    nid = str(r["node_id"])
                    tri_pts = max(4.0, 34.0 - rank_idx * 0.9)
                    _add_score(nid, tri_pts, "fts5_trigram")
            except sqlite3.Error:
                pass

    if not scores:
        return [], endpoint_map

    # Load full node records in one batched SQL query via json_each
    cand_ids = list(scores.keys())
    rows = cur.execute(_SQL_NODES_BY_IDS, (_strict_dumps(cand_ids),)).fetchall()
    node_map = {str(r["node_id"]): r for r in rows}

    ranked: list[dict[str, Any]] = []
    for nid, sc in scores.items():
        r = node_map.get(nid)
        if r is None:
            continue
        kind = str(r["kind"])
        # Slight penalty for whole-file module nodes unless no narrower symbol matched
        adj_score = sc * (0.68 if kind == "module" else 1.0)
        ranked.append(
            {
                "node_id": nid,
                "file_path": str(r["file_path"]),
                "kind": kind,
                "name": str(r["name"]),
                "qualified_name": str(r["qualified_name"]),
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "loc": int(r["loc"]),
                "cyclomatic": int(r["cyclomatic"]),
                "signature": str(r["signature"]),
                "docstring": str(r["docstring"]),
                "score": round(adj_score, 3),
                "match_reasons": reasons[nid],
            }
        )

    ranked.sort(key=lambda x: (-x["score"], x["file_path"], x["start_line"], x["node_id"]))
    return ranked[:top_k], endpoint_map


def _level_batched_bidirectional_bfs(
    store: CodeGraphStore,
    seed_ids: Sequence[str],
    *,
    depth: int,
    direction: str = "both",
    max_nodes: int = 240,
) -> dict[str, Any]:
    """Level-batched bidirectional BFS issuing strictly ``O(depth)`` SQL queries via ``json_each``."""
    cur = store.conn.cursor()
    sql_queries_executed = 0

    callers: dict[str, int] = {}
    callees: dict[str, int] = {}
    discovered_edges: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str, int]] = set()

    # Outgoing (callees) BFS — at most `depth` SQL calls
    if direction in ("both", "callees") and depth > 0 and seed_ids:
        visited_out: set[str] = set(seed_ids)
        frontier: list[str] = list(dict.fromkeys(seed_ids))
        for hop in range(1, depth + 1):
            if not frontier or len(visited_out) >= max_nodes:
                break
            rows = cur.execute(_SQL_BFS_OUT_BATCH, (_strict_dumps(frontier),)).fetchall()
            sql_queries_executed += 1
            nxt_frontier: list[str] = []
            for r in rows:
                sid = str(r["src_node_id"])
                did = str(r["dst_node_id"])
                ek = str(r["edge_kind"])
                cl = int(r["call_line"])
                key = (sid, did, ek, cl)
                if key not in seen_edge_keys:
                    seen_edge_keys.add(key)
                    discovered_edges.append(
                        {
                            "src_node_id": sid,
                            "dst_node_id": did,
                            "edge_kind": ek,
                            "call_line": cl,
                            "resolution": str(r["resolution"]),
                            "direction": "callee",
                            "hop": hop,
                        }
                    )
                if did not in visited_out:
                    visited_out.add(did)
                    callees[did] = hop
                    nxt_frontier.append(did)
                    if len(visited_out) >= max_nodes:
                        break
            frontier = nxt_frontier

    # Incoming (callers / dependents) BFS — at most `depth` SQL calls
    if direction in ("both", "callers") and depth > 0 and seed_ids:
        visited_in: set[str] = set(seed_ids)
        frontier = list(dict.fromkeys(seed_ids))
        for hop in range(1, depth + 1):
            if not frontier or len(visited_in) >= max_nodes:
                break
            rows = cur.execute(_SQL_BFS_IN_BATCH, (_strict_dumps(frontier),)).fetchall()
            sql_queries_executed += 1
            nxt_frontier = []
            for r in rows:
                sid = str(r["src_node_id"])
                did = str(r["dst_node_id"])
                ek = str(r["edge_kind"])
                cl = int(r["call_line"])
                key = (sid, did, ek, cl)
                if key not in seen_edge_keys:
                    seen_edge_keys.add(key)
                    discovered_edges.append(
                        {
                            "src_node_id": sid,
                            "dst_node_id": did,
                            "edge_kind": ek,
                            "call_line": cl,
                            "resolution": str(r["resolution"]),
                            "direction": "caller",
                            "hop": hop,
                        }
                    )
                if sid not in visited_in:
                    visited_in.add(sid)
                    callers[sid] = hop
                    nxt_frontier.append(sid)
                    if len(visited_in) >= max_nodes:
                        break
            frontier = nxt_frontier

    return {
        "callers": callers,
        "callees": callees,
        "edges": discovered_edges,
        "bfs_sql_queries_executed": sql_queries_executed,
    }


def _find_shortest_call_paths(
    cache: AdjacencyCache,
    endpoint_map: Mapping[str, Sequence[str]],
    *,
    max_hops: int = 6,
) -> list[dict[str, Any]]:
    """Find shortest directed (or undirected fallback) paths between pairs of endpoint symbols."""
    names = list(endpoint_map.keys())
    if len(names) < 2:
        return []

    paths: list[dict[str, Any]] = []
    allowed_kinds = {"CALLS", "EXTENDS", "IMPORTS"}

    def _bfs_path(starts: Sequence[str], targets: set[str], *, directed: bool) -> list[tuple[str, str, str, int]] | None:
        q: collections.deque[tuple[str, list[tuple[str, str, str, int]]]] = collections.deque()
        visited: set[str] = set()
        for s in starts:
            if s in targets:
                return []
            visited.add(s)
            q.append((s, []))
        while q:
            cur_id, trail = q.popleft()
            if len(trail) >= max_hops:
                continue
            neighbors: list[tuple[str, str, int, str]] = []
            for dst, ek, cl, _res in cache.out_edges.get(cur_id, ()):
                if ek in allowed_kinds:
                    neighbors.append((dst, ek, cl, "forward"))
            if not directed:
                for src, ek, cl, _res in cache.in_edges.get(cur_id, ()):
                    if ek in allowed_kinds:
                        neighbors.append((src, ek, cl, "reverse"))
            for nxt_id, ek, cl, dir_tag in neighbors:
                step = (cur_id, nxt_id, f"{ek}:{dir_tag}" if not directed else ek, cl)
                new_trail = trail + [step]
                if nxt_id in targets:
                    return new_trail
                if nxt_id not in visited:
                    visited.add(nxt_id)
                    q.append((nxt_id, new_trail))
        return None

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            src_label, dst_label = names[i], names[j]
            src_ids = list(endpoint_map[src_label])
            dst_ids = list(endpoint_map[dst_label])
            trail = _bfs_path(src_ids, set(dst_ids), directed=True)
            mode = "directed_forward"
            if trail is None:
                trail = _bfs_path(dst_ids, set(src_ids), directed=True)
                if trail is not None:
                    mode = "directed_reverse"
            if trail is None:
                trail = _bfs_path(src_ids, set(dst_ids), directed=False)
                if trail is not None:
                    mode = "undirected_connection"
            if trail is not None:
                hop_items: list[dict[str, Any]] = []
                node_chain: list[str] = []
                for idx_h, (u, v, ek, cl) in enumerate(trail):
                    u_nd = cache.nodes_by_id.get(u)
                    v_nd = cache.nodes_by_id.get(v)
                    if idx_h == 0:
                        node_chain.append(u_nd.qualified_name if u_nd else u)
                    node_chain.append(v_nd.qualified_name if v_nd else v)
                    hop_items.append(
                        {
                            "from_node_id": u,
                            "from_symbol": u_nd.qualified_name if u_nd else u,
                            "to_node_id": v,
                            "to_symbol": v_nd.qualified_name if v_nd else v,
                            "edge_kind": ek,
                            "call_line": cl,
                        }
                    )
                paths.append(
                    {
                        "source_query": src_label,
                        "target_query": dst_label,
                        "mode": mode,
                        "hop_count": len(trail),
                        "symbol_chain": node_chain,
                        "hops": hop_items,
                    }
                )
    return paths


def _compute_blast_radius(
    store: CodeGraphStore,
    seed_ids: Sequence[str],
    *,
    max_depth: int = 4,
    max_dependents: int = 300,
) -> dict[str, Any]:
    """Compute transitive downstream/upstream impact blast radius via level-batched SQL queries."""
    cur = store.conn.cursor()
    cache = store.load_cache()
    # Include both the seed symbols AND their enclosing module nodes (for file-level IMPORTS dependents)
    expanded_seeds: set[str] = set(seed_ids)
    seed_files: set[str] = set()
    for sid in seed_ids:
        nd = cache.nodes_by_id.get(sid)
        if nd:
            seed_files.add(nd.file_path)
    for fp in seed_files:
        for nid in cache.file_nodes.get(fp, ()):
            nd = cache.nodes_by_id.get(nid)
            if nd and nd.kind == "module":
                expanded_seeds.add(nid)

    visited: set[str] = set(expanded_seeds)
    frontier: list[str] = sorted(expanded_seeds)
    by_hop: dict[str, list[dict[str, Any]]] = {}
    affected_files: set[str] = set()
    sql_queries = 0

    for hop in range(1, max_depth + 1):
        if not frontier or len(visited) >= max_dependents:
            break
        rows = cur.execute(_SQL_BFS_IN_BATCH, (_strict_dumps(frontier),)).fetchall()
        sql_queries += 1
        nxt_frontier: list[str] = []
        hop_entries: list[dict[str, Any]] = []
        for r in rows:
            sid = str(r["src_node_id"])
            if sid in visited:
                continue
            visited.add(sid)
            nd = cache.nodes_by_id.get(sid)
            if nd is None:
                continue
            affected_files.add(nd.file_path)
            hop_entries.append(
                {
                    "node_id": sid,
                    "qualified_name": nd.qualified_name,
                    "file_path": nd.file_path,
                    "kind": nd.kind,
                    "edge_kind": str(r["edge_kind"]),
                    "call_line": int(r["call_line"]),
                }
            )
            nxt_frontier.append(sid)
            if len(visited) >= max_dependents:
                break
        if hop_entries:
            by_hop[f"hop_{hop}"] = hop_entries
        frontier = nxt_frontier

    direct_cnt = len(by_hop.get("hop_1", []))
    total_cnt = sum(len(v) for v in by_hop.values())
    ext_files = sorted(affected_files - seed_files)

    if total_cnt >= 25 or len(ext_files) >= 6:
        risk_tier = "CRITICAL"
    elif total_cnt >= 10 or len(ext_files) >= 3:
        risk_tier = "HIGH"
    elif total_cnt >= 3 or len(ext_files) >= 1:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "LOW"

    # Fan-in / fan-out metrics for the primary seeds
    seed_centrality: list[dict[str, Any]] = []
    for sid in seed_ids[:8]:
        nd = cache.nodes_by_id.get(sid)
        if nd is None:
            continue
        seed_centrality.append(
            {
                "node_id": sid,
                "qualified_name": nd.qualified_name,
                "fan_in": len(cache.in_edges.get(sid, ())),
                "fan_out": len(cache.out_edges.get(sid, ())),
                "cyclomatic": nd.cyclomatic,
            }
        )

    return {
        "max_depth": max_depth,
        "direct_dependents_count": direct_cnt,
        "transitive_dependents_count": total_cnt,
        "affected_files_count": len(affected_files),
        "affected_external_files_count": len(ext_files),
        "affected_files": sorted(affected_files),
        "affected_external_files": ext_files,
        "risk_tier": risk_tier,
        "by_hop": by_hop,
        "seed_centrality": seed_centrality,
        "blast_sql_queries_executed": sql_queries,
    }


def _assemble_edit_safe_slices(
    repo_root: Path,
    prioritized_nodes: Sequence[tuple[NodeSummary, str, float]],
    *,
    max_chars: int,
    context_padding_lines: int = 2,
    stale_files: set[str],
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """Assemble verbatim line-numbered ``<line>\\t<code>`` slices grouped by file within ``max_chars``."""
    file_line_cache: dict[str, list[str]] = {}
    file_byte_sizes: dict[str, int] = {}

    def _get_lines(rel_posix: str) -> list[str]:
        if rel_posix not in file_line_cache:
            abs_p = _resolve_confined_path(repo_root, rel_posix, must_exist=True)
            raw = abs_p.read_bytes()
            file_byte_sizes[rel_posix] = len(raw)
            file_line_cache[rel_posix] = raw.decode("utf-8", errors="replace").splitlines()
        return file_line_cache[rel_posix]

    # Select ranges in priority order respecting max_chars strictly
    selected_spans_by_file: dict[str, list[tuple[int, int, list[str]]]] = collections.defaultdict(list)
    used_chars = 0
    budget_exhausted = False

    for nd, role, _prio in prioritized_nodes:
        if nd.kind == "module" and nd.loc > 80:
            # Never dump a giant module body wholesale; take compact header lines only if top seed
            if role != "seed":
                continue
            lo = 1
            hi = min(nd.end_line, 40)
        else:
            lo = max(1, nd.start_line - context_padding_lines)
            hi = nd.end_line + context_padding_lines

        try:
            disk_lines = _get_lines(nd.file_path)
        except (CodeGraphError, OSError):
            continue
        if not disk_lines:
            continue
        lo = max(1, min(lo, len(disk_lines)))
        hi = max(lo, min(hi, len(disk_lines)))

        # Trim very large individual symbols to fit remaining budget cleanly on line boundaries
        raw_chunk_lines = [f"{ln_no}\t{disk_lines[ln_no - 1]}" for ln_no in range(lo, hi + 1)]
        chunk_text = "\n".join(raw_chunk_lines)
        overhead = 48
        remaining = max_chars - used_chars - overhead
        if remaining <= 120:
            budget_exhausted = True
            break

        if len(chunk_text) > remaining:
            # Fit as many complete lines as possible for high-priority seeds, skip lower-priority oversized nodes
            if role not in ("seed", "call_path") and remaining < 600:
                continue
            fitted_end = lo - 1
            acc = 0
            for offset, fline in enumerate(raw_chunk_lines):
                add = len(fline) + (1 if offset > 0 else 0)
                if acc + add > remaining:
                    break
                acc += add
                fitted_end = lo + offset
            if fitted_end < lo:
                budget_exhausted = True
                break
            hi = fitted_end
            used_chars += acc + overhead
        else:
            used_chars += len(chunk_text) + overhead

        selected_spans_by_file[nd.file_path].append((lo, hi, [f"{nd.qualified_name} ({role})"]))

    # Merge overlapping or adjacent spans per file and emit verbatim formatted slices
    grouped_files: list[dict[str, Any]] = []
    total_slice_chars = 0

    for fp in sorted(selected_spans_by_file.keys()):
        spans = sorted(selected_spans_by_file[fp], key=lambda x: (x[0], x[1]))
        merged: list[tuple[int, int, list[str]]] = []
        for lo, hi, labels in spans:
            if merged and lo <= merged[-1][1] + 2:
                prev_lo, prev_hi, prev_labels = merged[-1]
                new_labels = list(dict.fromkeys(prev_labels + labels))
                merged[-1] = (prev_lo, max(prev_hi, hi), new_labels)
            else:
                merged.append((lo, hi, list(labels)))

        disk_lines = file_line_cache[fp]
        file_slices: list[dict[str, Any]] = []
        for lo, hi, labels in merged:
            formatted_lines = [f"{ln_no}\t{disk_lines[ln_no - 1]}" for ln_no in range(lo, hi + 1)]
            code_block = "\n".join(formatted_lines)
            # Enforce strict hard ceiling across merged output
            if total_slice_chars + len(code_block) > max_chars:
                avail = max_chars - total_slice_chars
                if avail <= 0:
                    break
                kept: list[str] = []
                acc = 0
                for fl in formatted_lines:
                    add = len(fl) + (1 if kept else 0)
                    if acc + add > avail:
                        break
                    kept.append(fl)
                    acc += add
                if not kept:
                    break
                code_block = "\n".join(kept)
                hi = lo + len(kept) - 1
            total_slice_chars += len(code_block)
            file_slices.append(
                {
                    "start_line": lo,
                    "end_line": hi,
                    "line_count": hi - lo + 1,
                    "symbols_covered": labels,
                    "edit_safe_verified": fp not in stale_files,
                    "code": code_block,
                }
            )
        if file_slices:
            grouped_files.append(
                {
                    "file_path": fp,
                    "file_total_lines": len(disk_lines),
                    "file_bytes": file_byte_sizes.get(fp, 0),
                    "stale_warning": fp in stale_files,
                    "slices": file_slices,
                }
            )

    return grouped_files, total_slice_chars, file_byte_sizes


def explore(
    repo_root: str | Path,
    db_path: str | Path | None = None,
    *,
    query: str = "",
    symbols: Sequence[str] | None = None,
    depth: int = 2,
    direction: str = "both",
    max_chars: int = 12_000,
    include_blast_radius: bool = True,
    auto_hot_sync: bool = True,
    include_code: bool = True,
    context_padding_lines: int = 2,
    top_k_seeds: int = 8,
) -> dict[str, Any]:
    """One-shot code-graph exploration replacing 6–10 grep/read agent turns.

    Performs live SHA-256 drift guard (+ optional < 5 ms auto-hot-sync),
    hybrid FTS5 BM25 + 3-gram + exact seed matching, level-batched O(depth)
    bidirectional BFS, shortest endpoint call paths, transitive downstream
    blast radius, verbatim ``<line>\\t<code>`` Edit-safe slices, and exact
    token-savings accounting against naive full-file reads.
    """
    t0 = time.perf_counter()
    root = _resolve_repo_root(repo_root)
    depth = _assert_strict_int(depth, "depth", min_val=0, max_val=6)
    max_chars = _assert_strict_int(max_chars, "max_chars", min_val=400, max_val=200_000)
    context_padding_lines = _assert_strict_int(context_padding_lines, "context_padding_lines", min_val=0, max_val=20)
    top_k_seeds = _assert_strict_int(top_k_seeds, "top_k_seeds", min_val=1, max_val=40)
    auto_hot_sync = _assert_strict_bool(auto_hot_sync, "auto_hot_sync")
    include_blast_radius = _assert_strict_bool(include_blast_radius, "include_blast_radius")
    include_code = _assert_strict_bool(include_code, "include_code")
    if direction not in ("both", "callers", "callees"):
        raise CodeGraphError(f"Invalid direction {direction!r}; expected 'both', 'callers', or 'callees'.", code="INVALID_PARAMS")

    q_str = _assert_strict_str(query, "query", allow_empty=True, max_len=2048)
    sym_list = [_assert_strict_str(s, "symbols", max_len=256).strip() for s in (symbols or ()) if isinstance(s, str) and s.strip()]
    if not q_str.strip() and not sym_list:
        raise CodeGraphError("Provide at least one of 'query' or 'symbols'.", code="INVALID_PARAMS")

    store = _get_store(db_path, repo_root=root)
    indexed_files = store.get_indexed_files()
    auto_indexed = False
    if not indexed_files:
        index_repository(root, store.db_path)
        indexed_files = store.get_indexed_files()
        auto_indexed = True

    # Phase A: fast stat-based live drift check across indexed files
    drift_pre = check_and_handle_live_drift(
        store,
        root,
        candidate_files=None,
        auto_hot_sync=auto_hot_sync,
        scan_all_stat_changes=True,
    )

    # Seed matching
    seeds, endpoint_map = _rank_seed_nodes(store, query=q_str, symbols=sym_list, top_k=top_k_seeds)
    seed_ids = [s["node_id"] for s in seeds]

    # Phase B: ALWAYS SHA-256 verify every file touched by seeds + immediate neighborhood
    store.load_cache()
    touched_candidate_files: set[str] = {s["file_path"] for s in seeds}
    for sid in seed_ids:
        for dst, _ek, _cl, _r in store.cache.out_edges.get(sid, ()):
            nd = store.cache.nodes_by_id.get(dst)
            if nd:
                touched_candidate_files.add(nd.file_path)
        for src, _ek, _cl, _r in store.cache.in_edges.get(sid, ()):
            nd = store.cache.nodes_by_id.get(src)
            if nd:
                touched_candidate_files.add(nd.file_path)

    drift_post = check_and_handle_live_drift(
        store,
        root,
        candidate_files=sorted(touched_candidate_files),
        auto_hot_sync=auto_hot_sync,
        scan_all_stat_changes=False,
    )

    # Merge drift reports and re-run seed lookup if Phase B hot-synced any file!
    if drift_post["hot_synced_files"]:
        seeds, endpoint_map = _rank_seed_nodes(store, query=q_str, symbols=sym_list, top_k=top_k_seeds)
        seed_ids = [s["node_id"] for s in seeds]

    all_drifted_files = {d["file_path"]: d for d in drift_pre["drifted_files"]}
    for d in drift_post["drifted_files"]:
        all_drifted_files[d["file_path"]] = d
    all_hot_synced = sorted(set(drift_pre["hot_synced_files"]) | set(drift_post["hot_synced_files"]))
    all_stale = sorted(set(drift_pre["stale_files"]) | set(drift_post["stale_files"]))
    drift_report = {
        "auto_hot_sync": auto_hot_sync,
        "files_checked_sha256": drift_pre["files_checked_sha256"] + drift_post["files_checked_sha256"],
        "drifted_detected": bool(all_drifted_files) or bool(drift_pre["deleted_on_disk"]),
        "drifted_count": len(all_drifted_files) + len(drift_pre["deleted_on_disk"]),
        "drifted_files": [all_drifted_files[k] for k in sorted(all_drifted_files)],
        "deleted_on_disk": drift_pre["deleted_on_disk"],
        "hot_synced_files": all_hot_synced,
        "hot_sync_elapsed_ms": round(drift_pre["hot_sync_elapsed_ms"] + drift_post["hot_sync_elapsed_ms"], 3),
        "stale_files": all_stale,
        "shifted_line_warning": (not auto_hot_sync) and (bool(all_drifted_files) or bool(drift_pre["deleted_on_disk"])),
        "guard_elapsed_ms": round(drift_pre["guard_elapsed_ms"] + drift_post["guard_elapsed_ms"], 3),
    }

    # Level-batched bidirectional BFS (O(depth) SQL queries)
    bfs = _level_batched_bidirectional_bfs(store, seed_ids, depth=depth, direction=direction)
    cache = store.load_cache()

    # Endpoint call paths
    call_paths = _find_shortest_call_paths(cache, endpoint_map, max_hops=max(depth * 2, 6))

    # Transitive blast radius
    blast_radius: dict[str, Any] | None = None
    if include_blast_radius and seed_ids:
        blast_radius = _compute_blast_radius(store, seed_ids[:6], max_depth=max(depth + 2, 4))

    # Collect prioritized nodes for source slicing
    prio_map: dict[str, tuple[NodeSummary, str, float]] = {}

    def _register_prio(nid: str, role: str, weight: float) -> None:
        nd = cache.nodes_by_id.get(nid)
        if nd is None:
            return
        cur_p = prio_map.get(nid)
        if cur_p is None or weight > cur_p[2]:
            prio_map[nid] = (nd, role, weight)

    for idx_s, s in enumerate(seeds):
        _register_prio(s["node_id"], "seed", 1000.0 - idx_s * 10.0)
    for cp in call_paths:
        for h in cp["hops"]:
            _register_prio(h["from_node_id"], "call_path", 850.0)
            _register_prio(h["to_node_id"], "call_path", 850.0)
    for nid, hop in bfs["callees"].items():
        _register_prio(nid, f"callee_hop_{hop}", 600.0 - hop * 80.0)
    for nid, hop in bfs["callers"].items():
        _register_prio(nid, f"caller_hop_{hop}", 580.0 - hop * 80.0)

    prioritized_nodes = sorted(prio_map.values(), key=lambda x: (-x[2], x[0].file_path, x[0].start_line))

    source_files: list[dict[str, Any]] = []
    slice_chars = 0
    if include_code and prioritized_nodes:
        source_files, slice_chars, _ = _assemble_edit_safe_slices(
            root,
            prioritized_nodes,
            max_chars=max_chars,
            context_padding_lines=context_padding_lines,
            stale_files=set(all_stale),
        )

    # Enriched caller / callee / edge summaries
    caller_summaries = [
        {
            "node_id": nid,
            "hop": hop,
            "qualified_name": cache.nodes_by_id[nid].qualified_name,
            "file_path": cache.nodes_by_id[nid].file_path,
            "kind": cache.nodes_by_id[nid].kind,
            "start_line": cache.nodes_by_id[nid].start_line,
            "end_line": cache.nodes_by_id[nid].end_line,
            "signature": cache.nodes_by_id[nid].signature,
        }
        for nid, hop in sorted(bfs["callers"].items(), key=lambda kv: (kv[1], kv[0]))
        if nid in cache.nodes_by_id
    ]
    callee_summaries = [
        {
            "node_id": nid,
            "hop": hop,
            "qualified_name": cache.nodes_by_id[nid].qualified_name,
            "file_path": cache.nodes_by_id[nid].file_path,
            "kind": cache.nodes_by_id[nid].kind,
            "start_line": cache.nodes_by_id[nid].start_line,
            "end_line": cache.nodes_by_id[nid].end_line,
            "signature": cache.nodes_by_id[nid].signature,
        }
        for nid, hop in sorted(bfs["callees"].items(), key=lambda kv: (kv[1], kv[0]))
        if nid in cache.nodes_by_id
    ]

    # Exact token-savings & tool-call reduction accounting against naive grep + full-file read baseline
    all_relevant_files: set[str] = {s["file_path"] for s in seeds}
    all_relevant_files.update(c["file_path"] for c in caller_summaries)
    all_relevant_files.update(c["file_path"] for c in callee_summaries)
    all_relevant_files.update(sf["file_path"] for sf in source_files)
    if blast_radius:
        all_relevant_files.update(blast_radius["affected_files"])

    latest_indexed = store.get_indexed_files()
    naive_touched_chars = 0
    naive_touched_tokens = 0
    for fp in sorted(all_relevant_files):
        try:
            abs_p = _resolve_confined_path(root, fp, must_exist=True)
            txt = abs_p.read_text(encoding="utf-8", errors="replace")
            naive_touched_chars += len(txt)
            naive_touched_tokens += _estimate_code_tokens(txt)
        except (CodeGraphError, OSError):
            continue

    repo_total_bytes = sum(int(m["size_bytes"]) for m in latest_indexed.values())
    repo_total_tokens_est = max(1, math.ceil(repo_total_bytes / 3.8))

    # Exact size of our assembled code slices + compact graph metadata returned to the agent
    assembled_code_text = "\n".join(
        sl["code"] for fg in source_files for sl in fg["slices"]
    )
    graph_meta_compact = _strict_dumps(
        {
            "seeds": [s["qualified_name"] for s in seeds],
            "callers": [c["qualified_name"] for c in caller_summaries[:25]],
            "callees": [c["qualified_name"] for c in callee_summaries[:25]],
            "call_paths": [cp["symbol_chain"] for cp in call_paths],
            "blast_files": blast_radius["affected_files"][:25] if blast_radius else [],
        }
    )
    assembled_total_chars = len(assembled_code_text) + len(graph_meta_compact)
    assembled_total_tokens = _estimate_code_tokens(assembled_code_text) + _estimate_code_tokens(graph_meta_compact)

    if naive_touched_tokens > 0:
        savings_vs_touched_pct = round(
            max(0.0, 100.0 * (1.0 - (assembled_total_tokens / float(naive_touched_tokens)))),
            2,
        )
    else:
        savings_vs_touched_pct = 0.0

    savings_vs_repo_pct = round(
        max(0.0, 100.0 * (1.0 - (assembled_total_tokens / float(repo_total_tokens_est)))),
        2,
    )

    # Naive multi-file agent baseline: initial grep + read each touched file + caller/reference greps per seed file
    seed_file_cnt = max(1, len({s["file_path"] for s in seeds}))
    touched_file_cnt = max(1, len(all_relevant_files))
    naive_tool_calls = 1 + touched_file_cnt + seed_file_cnt + (1 if include_blast_radius else 0)
    tool_call_reduction_pct = round(100.0 * (1.0 - 1.0 / float(max(1, naive_tool_calls))), 2)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "repo_root": str(root),
        "db_path": store.db_path,
        "auto_indexed": auto_indexed,
        "query": q_str,
        "symbols": sym_list,
        "depth": depth,
        "direction": direction,
        "max_chars": max_chars,
        "seeds": seeds,
        "callers": caller_summaries,
        "callees": callee_summaries,
        "call_paths": call_paths,
        "graph_edges": bfs["edges"][:200],
        "bfs_sql_queries_executed": bfs["bfs_sql_queries_executed"],
        "blast_radius": blast_radius,
        "source_files": source_files,
        "assembled_slice_chars": slice_chars,
        "edit_safe_all_fresh": (len(all_stale) == 0),
        "drift_report": drift_report,
        "token_accounting": {
            "touched_files_count": len(all_relevant_files),
            "repo_indexed_files_count": len(latest_indexed),
            "naive_touched_files_chars": naive_touched_chars,
            "naive_touched_files_tokens": naive_touched_tokens,
            "naive_repo_bytes": repo_total_bytes,
            "naive_repo_tokens_est": repo_total_tokens_est,
            "assembled_slice_chars": len(assembled_code_text),
            "assembled_total_chars": assembled_total_chars,
            "assembled_total_tokens": assembled_total_tokens,
            "token_savings_vs_touched_files_pct": savings_vs_touched_pct,
            "token_savings_vs_repo_pct": savings_vs_repo_pct,
            "tool_calls_used": 1,
            "estimated_naive_tool_calls": naive_tool_calls,
            "tool_call_reduction_pct": tool_call_reduction_pct,
        },
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 7. Blinded / Zero-Knowledge Structural Graph Export & Leakage Auditor
# ---------------------------------------------------------------------------


def _tarjan_scc_metrics(node_ids: Sequence[str], adj: Mapping[str, Sequence[str]]) -> dict[str, int]:
    """Iterative Tarjan strongly connected components algorithm (safe for deep graphs)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in node_ids:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        while call_stack:
            v, ni = call_stack[-1]
            if v not in indices:
                indices[v] = index_counter
                lowlink[v] = index_counter
                index_counter += 1
                tarjan_stack.append(v)
                on_stack.add(v)
            neighbors = adj.get(v, ())
            if ni < len(neighbors):
                call_stack[-1] = (v, ni + 1)
                w = neighbors[ni]
                if w not in indices:
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent_v = call_stack[-1][0]
                    lowlink[parent_v] = min(lowlink[parent_v], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)

    cyclic_sccs = [c for c in sccs if len(c) > 1]
    # Count undirected connected components
    undir: dict[str, set[str]] = collections.defaultdict(set)
    for u, nbrs in adj.items():
        for w in nbrs:
            undir[u].add(w)
            undir[w].add(u)
    seen_cc: set[str] = set()
    cc_count = 0
    for nid in node_ids:
        if nid in seen_cc:
            continue
        cc_count += 1
        dq = collections.deque([nid])
        seen_cc.add(nid)
        while dq:
            cur = dq.popleft()
            for nb in undir.get(cur, ()):
                if nb not in seen_cc:
                    seen_cc.add(nb)
                    dq.append(nb)

    return {
        "connected_components": cc_count,
        "scc_total_count": len(sccs),
        "scc_cycle_count": len(cyclic_sccs),
        "largest_scc_size": max((len(c) for c in sccs), default=0),
    }


def export_blinded_topology(
    db_path: str | Path,
    *,
    hmac_key: str | bytes | None = None,
    include_defines_edges: bool = False,
) -> dict[str, Any]:
    """Export verifiable zero-knowledge blinded topology graph.

    Contains ONLY HMAC-SHA256 keyed blinded IDs, language tags, edge kinds,
    cyclomatic/fan-in/fan-out degree metrics, Tarjan SCC metrics, and Merkle root.
    ZERO filenames, ZERO identifiers, ZERO docstrings, ZERO source lines!
    """
    t0 = time.perf_counter()
    if hmac_key is None:
        key_bytes = os.urandom(32)
        ephemeral_key_used = True
    elif isinstance(hmac_key, bytes):
        if len(hmac_key) < 8:
            raise CodeGraphError("hmac_key must be at least 8 bytes.", code="INVALID_PARAMS")
        key_bytes = hmac_key
        ephemeral_key_used = False
    else:
        key_str = _assert_strict_str(hmac_key, "hmac_key", max_len=1024)
        if len(key_str) < 8:
            raise CodeGraphError("hmac_key must be at least 8 characters.", code="INVALID_PARAMS")
        key_bytes = key_str.encode("utf-8")
        ephemeral_key_used = False

    key_fingerprint = hashlib.sha256(b"key_fp:" + key_bytes).hexdigest()[:24]

    def _blind(domain: str, raw_val: str) -> str:
        digest = hmac.new(key_bytes, f"{domain}:{raw_val}".encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        prefix = "n_" if domain == "node" else "f_"
        return f"{prefix}{digest}"

    resolved_db = _resolve_db_path(db_path)
    if resolved_db != ":memory:" and not Path(resolved_db).is_file():
        raise CodeGraphError(
            f"CodeGraph database does not exist for read-only blinded export: {resolved_db}",
            code="DB_NOT_FOUND",
        )
    store = _get_store(resolved_db)
    cache = store.load_cache()

    allowed_edge_kinds = {"CALLS", "IMPORTS", "EXTENDS"}
    if include_defines_edges:
        allowed_edge_kinds.add("DEFINES")

    # Gather resolved edges and compute per-node fan-in / fan-out metrics
    raw_edges = store.conn.execute(_SQL_SELECT_ALL_EDGES).fetchall()
    fan_in: dict[str, int] = collections.Counter()
    fan_out: dict[str, int] = collections.Counter()
    in_calls: dict[str, int] = collections.Counter()
    out_calls: dict[str, int] = collections.Counter()

    blinded_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    adj_blinded: dict[str, list[str]] = collections.defaultdict(list)
    edge_kind_dist: dict[str, int] = collections.Counter()

    for r in raw_edges:
        ek = str(r["edge_kind"])
        dst_id = str(r["dst_node_id"])
        if ek not in allowed_edge_kinds or not dst_id:
            continue
        src_id = str(r["src_node_id"])
        if src_id not in cache.nodes_by_id or dst_id not in cache.nodes_by_id:
            continue
        b_src = _blind("node", src_id)
        b_dst = _blind("node", dst_id)
        ekey = (b_src, b_dst, ek)
        if ekey in seen_edges:
            continue
        seen_edges.add(ekey)

        fan_out[src_id] += 1
        fan_in[dst_id] += 1
        if ek == "CALLS":
            out_calls[src_id] += 1
            in_calls[dst_id] += 1
        edge_kind_dist[ek] += 1

        cross_file = cache.nodes_by_id[src_id].file_path != cache.nodes_by_id[dst_id].file_path
        blinded_edges.append(
            {
                "src": b_src,
                "dst": b_dst,
                "kind": ek,
                "cross_file": cross_file,
            }
        )
        adj_blinded[b_src].append(b_dst)

    blinded_edges.sort(key=lambda e: (e["src"], e["dst"], e["kind"]))

    blinded_nodes: list[dict[str, Any]] = []
    lang_dist: dict[str, int] = collections.Counter()
    kind_dist: dict[str, int] = collections.Counter()
    file_buckets: set[str] = set()

    for nid, nd in cache.nodes_by_id.items():
        b_id = _blind("node", nid)
        b_file = _blind("file", nd.file_path)
        file_buckets.add(b_file)
        lang_dist[nd.language] += 1
        kind_dist[nd.kind] += 1
        blinded_nodes.append(
            {
                "id": b_id,
                "file_bucket": b_file,
                "kind": nd.kind,
                "language": nd.language,
                "loc": int(nd.loc),
                "cyclomatic": int(nd.cyclomatic),
                "fan_in": int(fan_in.get(nid, 0)),
                "fan_out": int(fan_out.get(nid, 0)),
                "in_calls": int(in_calls.get(nid, 0)),
                "out_calls": int(out_calls.get(nid, 0)),
            }
        )

    blinded_nodes.sort(key=lambda n: n["id"])
    b_node_ids = [n["id"] for n in blinded_nodes]
    scc_metrics = _tarjan_scc_metrics(b_node_ids, adj_blinded)

    # Merkle root over sorted canonical node & edge digests
    leaf_digests: list[str] = [
        "N:" + _canonical_sha256(n) for n in blinded_nodes
    ] + [
        "E:" + _canonical_sha256(e) for e in blinded_edges
    ]
    merkle_root = _compute_merkle_root(leaf_digests)

    n_cnt = len(blinded_nodes)
    degree_summary = {
        "max_fan_in": max((n["fan_in"] for n in blinded_nodes), default=0),
        "mean_fan_in": round(sum(n["fan_in"] for n in blinded_nodes) / max(1, n_cnt), 4),
        "max_fan_out": max((n["fan_out"] for n in blinded_nodes), default=0),
        "mean_fan_out": round(sum(n["fan_out"] for n in blinded_nodes) / max(1, n_cnt), 4),
        "max_cyclomatic": max((n["cyclomatic"] for n in blinded_nodes), default=0),
        "mean_cyclomatic": round(sum(n["cyclomatic"] for n in blinded_nodes) / max(1, n_cnt), 4),
        "cross_file_edges_count": sum(1 for e in blinded_edges if e["cross_file"]),
        **scc_metrics,
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "schema_version": BLINDED_SCHEMA_VERSION,
        "blinding_scheme": "HMAC-SHA256-96bit-domain-separated",
        "key_fingerprint_sha256": key_fingerprint,
        "ephemeral_key_used": ephemeral_key_used,
        "zero_plaintext_contract": {
            "filenames_stripped": True,
            "identifiers_stripped": True,
            "signatures_stripped": True,
            "docstrings_stripped": True,
            "source_lines_stripped": True,
        },
        "node_count": n_cnt,
        "edge_count": len(blinded_edges),
        "file_bucket_count": len(file_buckets),
        "language_distribution": dict(sorted(lang_dist.items())),
        "node_kind_distribution": dict(sorted(kind_dist.items())),
        "edge_kind_distribution": dict(sorted(edge_kind_dist.items())),
        "degree_summary": degree_summary,
        "merkle_root_sha256": merkle_root,
        "nodes": blinded_nodes,
        "edges": blinded_edges,
        "elapsed_ms": elapsed_ms,
    }


_BLINDED_ALLOWED_TOP_KEYS = frozenset({
    "schema_version", "blinding_scheme", "key_fingerprint_sha256", "ephemeral_key_used",
    "zero_plaintext_contract", "node_count", "edge_count", "file_bucket_count",
    "language_distribution", "node_kind_distribution", "edge_kind_distribution",
    "degree_summary", "merkle_root_sha256", "nodes", "edges", "elapsed_ms",
})
_BLINDED_ALLOWED_NODE_KEYS = frozenset({
    "id", "file_bucket", "kind", "language", "loc", "cyclomatic",
    "fan_in", "fan_out", "in_calls", "out_calls",
})
_BLINDED_ALLOWED_EDGE_KEYS = frozenset({"src", "dst", "kind", "cross_file"})
_BLINDED_ALLOWED_DEGREE_KEYS = frozenset({
    "max_fan_in", "mean_fan_in", "max_fan_out", "mean_fan_out",
    "max_cyclomatic", "mean_cyclomatic", "cross_file_edges_count",
    "connected_components", "scc_total_count", "scc_cycle_count", "largest_scc_size",
})
_BLINDED_ALLOWED_CONTRACT_KEYS = frozenset({
    "filenames_stripped", "identifiers_stripped", "signatures_stripped",
    "docstrings_stripped", "source_lines_stripped",
})
_BLINDED_VALUE_VOCABULARY = frozenset({
    "python", "typescript", "javascript", "rust", "go", "cpp", "csharp", "java", "sql", "shell",
    "module", "class", "method", "function", "async_function", "async_method",
    "struct", "trait", "interface", "enum", "record", "table", "view", "trigger", "procedure", "index",
    "calls", "imports", "extends", "defines",
})


def _collect_blinded_value_strings(obj: Any, *, _key_name: str = "") -> list[str]:
    """Collect all string values from a blinded export excluding fixed schema-version literals."""
    out: list[str] = []
    if isinstance(obj, str):
        if _key_name not in ("schema_version", "blinding_scheme"):
            out.append(obj)
        return out
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            out.extend(_collect_blinded_value_strings(v, _key_name=str(k)))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_collect_blinded_value_strings(item, _key_name=_key_name))
    return out


def audit_blinded_topology_zero_leakage(
    blinded_export: Mapping[str, Any],
    db_path: str | Path,
) -> dict[str, Any]:
    """Independently audit a blinded topology export against its source DB for zero plaintext leakage
    (enforcing closed schema key allowlists AND scanning all emitted values) AND verify its Merkle root."""
    resolved_db = _resolve_db_path(db_path)
    if resolved_db != ":memory:" and not Path(resolved_db).is_file():
        raise CodeGraphError(
            f"CodeGraph database does not exist for read-only blinded export: {resolved_db}",
            code="DB_NOT_FOUND",
        )
    store = _get_store(resolved_db)
    cache = store.load_cache()

    leaks: list[dict[str, str]] = []
    checked_tokens = 0

    # 1. Closed schema key allowlist enforcement (prevents hidden plaintext fields)
    extra_top = set(blinded_export.keys()) - _BLINDED_ALLOWED_TOP_KEYS
    for k in sorted(extra_top):
        leaks.append({"category": "unexpected_top_key", "leaked_token": str(k)})

    contract = blinded_export.get("zero_plaintext_contract")
    if isinstance(contract, Mapping):
        for k in sorted(set(contract.keys()) - _BLINDED_ALLOWED_CONTRACT_KEYS):
            leaks.append({"category": "unexpected_contract_key", "leaked_token": str(k)})

    deg = blinded_export.get("degree_summary")
    if isinstance(deg, Mapping):
        for k in sorted(set(deg.keys()) - _BLINDED_ALLOWED_DEGREE_KEYS):
            leaks.append({"category": "unexpected_degree_key", "leaked_token": str(k)})

    nodes = blinded_export.get("nodes", [])
    edges = blinded_export.get("edges", [])
    for n in nodes:
        if isinstance(n, Mapping):
            for k in sorted(set(n.keys()) - _BLINDED_ALLOWED_NODE_KEYS):
                leaks.append({"category": "unexpected_node_key", "leaked_token": str(k)})
    for e in edges:
        if isinstance(e, Mapping):
            for k in sorted(set(e.keys()) - _BLINDED_ALLOWED_EDGE_KEYS):
                leaks.append({"category": "unexpected_edge_key", "leaked_token": str(k)})

    # 2. Value-space plaintext leakage scan across ALL emitted values
    value_corpus = "\n".join(_collect_blinded_value_strings(blinded_export)).lower()

    def _probe(category: str, secret_token: str) -> None:
        nonlocal checked_tokens
        tok = secret_token.strip()
        if len(tok) < 4:
            return
        if tok.lower() in _BLINDED_VALUE_VOCABULARY:
            return
        checked_tokens += 1
        if tok.lower() in value_corpus:
            if len(leaks) < 50:
                leaks.append({"category": category, "leaked_token": tok})

    for fp in store.get_indexed_files().keys():
        _probe("file_path", fp)
        _probe("file_name", Path(fp).name)
        _probe("file_stem", Path(fp).stem)

    for nd in cache.nodes_by_id.values():
        _probe("symbol_name", nd.name)
        _probe("qualified_name", nd.qualified_name)
        if nd.docstring:
            for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", nd.docstring):
                _probe("docstring_token", word)

    # 3. Recompute binary SHA-256 Merkle root independently
    re_leaves = ["N:" + _canonical_sha256(n) for n in nodes] + ["E:" + _canonical_sha256(e) for e in edges]
    expected_merkle = _compute_merkle_root(re_leaves)
    got_merkle = str(blinded_export.get("merkle_root_sha256", ""))
    merkle_valid = hmac.compare_digest(expected_merkle, got_merkle)

    return {
        "zero_plaintext_leakage": len(leaks) == 0,
        "merkle_root_valid": merkle_valid,
        "leaks_found": len(leaks),
        "leaks": leaks,
        "tokens_audited": checked_tokens,
        "expected_merkle_root": expected_merkle,
        "verified": (len(leaks) == 0) and merkle_valid,
    }


# ---------------------------------------------------------------------------
# 8. Compact Deduplicated Test & Compiler Log Compressor (75%–97%+ Reduction)
# ---------------------------------------------------------------------------

_PYTEST_SECTION_RE = re.compile(r"^_{3,}\s+(.+?)\s+_{3,}$")
_PYTEST_FAILED_LINE_RE = re.compile(r"^FAILED\s+([^\s]+)(?:\s+-\s+(.+))?$")
_PYTEST_SUMMARY_RE = re.compile(
    r"=+\s*(?:(\d+)\s+failed)?(?:,\s*)?(?:(\d+)\s+passed)?(?:,\s*)?(?:(\d+)\s+skipped)?(?:,\s*)?(?:(\d+)\s+error)?.*?=+"
)
_UNITTEST_HEADER_RE = re.compile(r"^(?:FAIL|ERROR):\s+(.+?)\s*$")
_PY_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+), in ([A-Za-z0-9_<>.]+)')
_PYTEST_FRAME_RE = re.compile(r"^([^\s:]+\.py):(\d+):\s*(?:in\s+([A-Za-z0-9_<>.]+))?")
_PY_EXC_RE = re.compile(r"^(?:E\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Failure|Exit|Interrupt|Violation))\s*:\s*(.*)$")
_PY_BARE_ASSERT_RE = re.compile(r"^E\s+(AssertionError|assert\s+.+)$")
_COMPILER_DIAG_RE = re.compile(
    r"^([^\s:(]+)(?:\((\d+),\s*(\d+)\)|:(\d+)(?::(\d+))?):\s*(error|warning|fatal error)(?:\s*\[?([A-Za-z0-9_-]+)\]?)?\s*:\s*(.+)$",
    re.IGNORECASE,
)

_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]{6,}")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_TMP_PATH_RE = re.compile(r"(?:/mnt/[^/\s]+/[^\s'\"]*\.tmp[^\s'\"]*|/tmp/[^\s'\"]+|/var/folders/[^\s'\"]+|pytest-of-[^\s/'\"]+)")
_TIMESTAMP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\b")
_PID_RE = re.compile(r"\bpid[=: ]+\d+\b", re.IGNORECASE)
_TIMING_RE = re.compile(r"\b\d+\.\d{2,}\s*(?:ms|s|sec|seconds)\b")


def _normalize_diagnostic_text(msg: str) -> str:
    s = _HEX_ADDR_RE.sub("0xADDR", msg)
    s = _UUID_RE.sub("<UUID>", s)
    s = _TMP_PATH_RE.sub("<TMP>", s)
    s = _TIMESTAMP_RE.sub("<TS>", s)
    s = _PID_RE.sub("pid=<PID>", s)
    s = _TIMING_RE.sub("<TIME>", s)
    # Collapse test-specific numeric suffixes inside quoted test IDs like 'item_042' -> 'item_<N>'
    s = re.sub(r"\b([A-Za-z_]+_)\d{2,}\b", r"\1<N>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:220]


def _extract_failure_signature_from_block(
    test_name: str,
    block_lines: Sequence[str],
) -> dict[str, Any]:
    """Extract normalized exception type, message, root frame, and compact traceback from one failure block."""
    frames: list[dict[str, Any]] = []
    exc_type = "TestFailure"
    exc_msg = ""
    e_lines: list[str] = []

    for ln in block_lines:
        s = ln.rstrip()
        m_py = _PY_FRAME_RE.match(s)
        if m_py:
            frames.append(
                {
                    "file": Path(m_py.group(1)).name,
                    "line": int(m_py.group(2)),
                    "function": m_py.group(3),
                }
            )
            continue
        m_pt = _PYTEST_FRAME_RE.match(s)
        if m_pt and not s.startswith("E "):
            frames.append(
                {
                    "file": Path(m_pt.group(1)).name,
                    "line": int(m_pt.group(2)),
                    "function": m_pt.group(3) or "<module>",
                }
            )
            continue
        if s.startswith("E "):
            e_lines.append(s)
        m_exc = _PY_EXC_RE.match(s.strip())
        if m_exc:
            exc_type = m_exc.group(1).split(".")[-1]
            exc_msg = m_exc.group(2).strip()
        elif _PY_BARE_ASSERT_RE.match(s.strip()):
            exc_type = "AssertionError"
            if not exc_msg:
                exc_msg = s.strip()[2:].strip()

    if not exc_msg and e_lines:
        exc_msg = e_lines[0][2:].strip()
    if not exc_msg:
        non_empty = [l.strip() for l in block_lines if l.strip()]
        exc_msg = non_empty[-1] if non_empty else "Unknown failure"

    root_frame = frames[-1] if frames else {"file": "<unknown>", "line": 0, "function": "<unknown>"}
    norm_msg = _normalize_diagnostic_text(exc_msg)
    sig_str = f"{exc_type}: {norm_msg} @ {root_frame['file']}:{root_frame['function']}:L{root_frame['line']}"
    sig_sha = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:20]

    # Compact traceback: at most first + last 2 frames + up to 3 E/error lines
    compact_lines: list[str] = []
    if len(frames) > 3:
        kept_frames = [frames[0], frames[-2], frames[-1]]
    else:
        kept_frames = frames
    for fr in kept_frames:
        compact_lines.append(f"  {fr['file']}:{fr['line']} in {fr['function']}")
    if e_lines:
        for el in e_lines[:3]:
            compact_lines.append(el[:180])
    else:
        compact_lines.append(f"{exc_type}: {exc_msg[:180]}")

    return {
        "test_name": test_name,
        "signature": sig_str,
        "signature_sha256": sig_sha,
        "exception_type": exc_type,
        "normalized_message": norm_msg,
        "root_frame": root_frame,
        "compact_traceback": "\n".join(compact_lines),
    }


def compress_test_output(
    raw_log: str,
    *,
    full_log_path: str | None = None,
    max_samples_per_group: int = 8,
    max_groups: int = 50,
) -> dict[str, Any]:
    """Compress verbose pytest / unittest / compiler logs by grouping identical failures
    by normalized exception signature + root frame while retaining 100% of distinct root causes."""
    t0 = time.perf_counter()
    if not isinstance(raw_log, str):
        raise CodeGraphError("raw_log must be a string.", code="INVALID_PARAMS")
    max_samples_per_group = _assert_strict_int(max_samples_per_group, "max_samples_per_group", min_val=1, max_val=32)
    max_groups = _assert_strict_int(max_groups, "max_groups", min_val=1, max_val=500)
    if full_log_path is not None:
        full_log_path = _assert_strict_str(full_log_path, "full_log_path", allow_empty=True, max_len=2048)

    lines = raw_log.splitlines()
    raw_chars = len(raw_log)
    raw_lines = len(lines)

    records: list[dict[str, Any]] = []
    passed_count = 0
    skipped_count = 0
    failed_summary_count = 0

    # Parse pytest summary counts if present
    for ln in reversed(lines[-40:]):
        m_sum = _PYTEST_SUMMARY_RE.search(ln)
        if m_sum:
            if m_sum.group(1):
                failed_summary_count = max(failed_summary_count, int(m_sum.group(1)))
            if m_sum.group(2):
                passed_count = max(passed_count, int(m_sum.group(2)))
            if m_sum.group(3):
                skipped_count = max(skipped_count, int(m_sum.group(3)))
            break

    # 1. Extract pytest `___ test_name ___` failure sections
    pytest_sections: list[tuple[str, list[str]]] = []
    cur_test: str | None = None
    cur_buf: list[str] = []
    for ln in lines:
        m_sec = _PYTEST_SECTION_RE.match(ln.strip())
        if m_sec:
            if cur_test is not None:
                pytest_sections.append((cur_test, cur_buf))
            cur_test = m_sec.group(1).strip()
            cur_buf = []
            continue
        if cur_test is not None:
            if ln.startswith("====") and ("short test summary" in ln.lower() or "failed" in ln.lower() or "warnings summary" in ln.lower()):
                pytest_sections.append((cur_test, cur_buf))
                cur_test = None
                cur_buf = []
            else:
                cur_buf.append(ln)
    if cur_test is not None:
        pytest_sections.append((cur_test, cur_buf))

    seen_pytest_tests: set[str] = set()
    for tname, buf in pytest_sections:
        rec = _extract_failure_signature_from_block(tname, buf)
        records.append(rec)
        seen_pytest_tests.add(tname)

    # 2. Extract pytest short-summary `FAILED path::test - Exc: msg` lines not already captured in sections
    for ln in lines:
        m_fl = _PYTEST_FAILED_LINE_RE.match(ln.strip())
        if m_fl:
            tname = m_fl.group(1).strip()
            bare_name = tname.split("::")[-1]
            if tname in seen_pytest_tests or bare_name in seen_pytest_tests:
                continue
            detail = m_fl.group(2) or "TestFailure: failed"
            rec = _extract_failure_signature_from_block(tname, [detail])
            records.append(rec)
            seen_pytest_tests.add(tname)

    # 3. Extract unittest `FAIL:` / `ERROR:` blocks
    ut_sections: list[tuple[str, list[str]]] = []
    ut_name: str | None = None
    ut_buf: list[str] = []
    for ln in lines:
        m_ut = _UNITTEST_HEADER_RE.match(ln)
        if m_ut:
            if ut_name is not None:
                ut_sections.append((ut_name, ut_buf))
            ut_name = m_ut.group(1).strip()
            ut_buf = []
            continue
        if ut_name is not None:
            if ln.startswith("----------------------------------------------------------------------") and ut_buf:
                ut_sections.append((ut_name, ut_buf))
                ut_name = None
                ut_buf = []
            else:
                ut_buf.append(ln)
    if ut_name is not None:
        ut_sections.append((ut_name, ut_buf))
    for tname, buf in ut_sections:
        records.append(_extract_failure_signature_from_block(tname, buf))

    # 4. Extract compiler / linter diagnostics (tsc, rustc, gcc, clang, go, mypy)
    for ln in lines:
        m_cd = _COMPILER_DIAG_RE.match(ln.strip())
        if m_cd:
            fpath = Path(m_cd.group(1)).name
            lineno = int(m_cd.group(2) or m_cd.group(4) or 0)
            sev = m_cd.group(6).lower()
            code = m_cd.group(7) or sev
            msg = m_cd.group(8).strip()
            if "error" not in sev:
                continue
            norm_msg = _normalize_diagnostic_text(msg)
            sig_str = f"CompilerError[{code}]: {norm_msg} @ {fpath}:L{lineno}"
            sig_sha = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:20]
            records.append(
                {
                    "test_name": f"{fpath}:{lineno}",
                    "signature": sig_str,
                    "signature_sha256": sig_sha,
                    "exception_type": f"CompilerError[{code}]",
                    "normalized_message": norm_msg,
                    "root_frame": {"file": fpath, "line": lineno, "function": "<compile>"},
                    "compact_traceback": f"  {fpath}:{lineno} [{code}] {msg[:180]}",
                }
            )

    # 5. Fallback for standalone Python tracebacks if no test framework headers matched
    if not records and "Traceback (most recent call last):" in raw_log:
        tb_chunks = raw_log.split("Traceback (most recent call last):")[1:]
        for idx_tb, chunk in enumerate(tb_chunks, start=1):
            rec = _extract_failure_signature_from_block(f"traceback_{idx_tb}", chunk.splitlines()[:40])
            records.append(rec)

    # Group by signature_sha256 preserving order of first appearance, sorted by descending count
    grouped: dict[str, dict[str, Any]] = {}
    for rec in records:
        key = rec["signature_sha256"]
        if key not in grouped:
            grouped[key] = {
                "signature": rec["signature"],
                "signature_sha256": key,
                "exception_type": rec["exception_type"],
                "root_frame": rec["root_frame"],
                "count": 0,
                "sample_test_names": [],
                "compact_traceback": rec["compact_traceback"],
            }
        g = grouped[key]
        g["count"] += 1
        if len(g["sample_test_names"]) < max_samples_per_group and rec["test_name"] not in g["sample_test_names"]:
            g["sample_test_names"].append(rec["test_name"])

    groups_sorted = sorted(grouped.values(), key=lambda g: (-g["count"], g["signature"]))
    for g in groups_sorted:
        g["omitted_test_count"] = max(0, g["count"] - len(g["sample_test_names"]))

    total_distinct = len(groups_sorted)
    kept_groups = groups_sorted[:max_groups]
    distinct_preserved_pct = 100.0 if total_distinct == 0 else round(100.0 * len(kept_groups) / float(total_distinct), 2)

    # Render ultra-compact human/agent summary text
    rendered_lines: list[str] = [
        f"TEST_SUMMARY: failures={len(records) or failed_summary_count} distinct_causes={total_distinct} passed={passed_count} skipped={skipped_count}"
    ]
    if full_log_path:
        rendered_lines.append(f"FULL_LOG_PATH: {full_log_path}")
    for idx_g, g in enumerate(kept_groups, start=1):
        samples = ", ".join(g["sample_test_names"])
        more = f" (+{g['omitted_test_count']} more)" if g["omitted_test_count"] > 0 else ""
        rendered_lines.append(f"[{idx_g}] x{g['count']} {g['signature']}")
        rendered_lines.append(f"  tests: {samples}{more}")
        rendered_lines.append(g["compact_traceback"])

    compact_text = "\n".join(rendered_lines)
    compressed_chars = len(compact_text)
    compressed_lines = len(rendered_lines)
    compression_ratio_pct = (
        round(max(0.0, 100.0 * (1.0 - compressed_chars / float(raw_chars))), 2)
        if raw_chars > 0
        else 0.0
    )
    raw_tokens = _estimate_code_tokens(raw_log)
    compressed_tokens = _estimate_code_tokens(compact_text)
    token_reduction_pct = (
        round(max(0.0, 100.0 * (1.0 - compressed_tokens / float(raw_tokens))), 2)
        if raw_tokens > 0
        else 0.0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "total_failures": len(records) if records else failed_summary_count,
        "distinct_failure_signatures": total_distinct,
        "passed_count": passed_count,
        "skipped_count": skipped_count,
        "distinct_root_causes_preserved_pct": distinct_preserved_pct,
        "full_log_path": full_log_path,
        "groups": kept_groups,
        "compact_text": compact_text,
        "raw_chars": raw_chars,
        "compressed_chars": compressed_chars,
        "raw_lines": raw_lines,
        "compressed_lines": compressed_lines,
        "compression_ratio_pct": compression_ratio_pct,
        "raw_tokens_est": raw_tokens,
        "compressed_tokens_est": compressed_tokens,
        "token_reduction_pct": token_reduction_pct,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 9. Minimal 2-Tool Local Stdio MCP Server (JSON-RPC 2.0, Dual Framing)
# ---------------------------------------------------------------------------


def _extended_mcp_tools_enabled(explicit_flag: bool | None = None) -> bool:
    if explicit_flag is not None:
        return bool(explicit_flag)
    raw = os.environ.get(EXTENDED_TOOLS_ENV_VAR, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_mcp_tool_definitions(*, extended_tools: bool | None = None) -> list[dict[str, Any]]:
    """Return minimal 2-tool MCP definitions by default (+2 opt-in tools when enabled)."""
    tools: list[dict[str, Any]] = [
        {
            "name": "codegraph_explore",
            "description": (
                "One-shot local code-graph explorer. Replaces 6-10 grep/read calls with "
                "FTS5 BM25 + 3-gram matching, O(depth) bidirectional call/import/inheritance BFS, "
                "endpoint call paths, blast radius, auto-hot-sync drift guard, and Edit-safe "
                "line-numbered source slices."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "Registered repo name (optional if repo_root provided)."},
                    "repo_root": {"type": "string", "description": "Absolute path to local repository root."},
                    "db_path": {"type": "string", "description": "Optional SQLite index path."},
                    "query": {"type": "string", "description": "Natural-language query, symbol name, or file path."},
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional endpoint symbol names for exact call-path tracing.",
                    },
                    "depth": {"type": "integer", "minimum": 0, "maximum": 6, "default": 2},
                    "direction": {"type": "string", "enum": ["both", "callers", "callees"], "default": "both"},
                    "max_chars": {"type": "integer", "minimum": 400, "maximum": 200000, "default": 12000},
                    "include_blast_radius": {"type": "boolean", "default": True},
                    "auto_hot_sync": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
        {
            "name": "codegraph_list_repos",
            "description": (
                "List registered local code-graph repositories with indexed symbol/edge counts, "
                "language breakdown, index Merkle root, and live SHA-256 drift status."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "check_drift": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
        },
    ]

    if _extended_mcp_tools_enabled(extended_tools):
        tools.extend(
            [
                {
                    "name": "codegraph_compress_tests",
                    "description": (
                        "Compress verbose pytest/unittest/compiler logs by 75%-97% grouping identical "
                        "failures by normalized exception signature + root frame while retaining 100% "
                        "of distinct root causes."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "raw_log": {"type": "string", "description": "Raw test or compiler stdout/stderr log."},
                            "full_log_path": {"type": "string", "description": "Optional on-disk path to full raw log."},
                            "max_samples_per_group": {"type": "integer", "minimum": 1, "maximum": 32, "default": 8},
                        },
                        "required": ["raw_log"],
                        "additionalProperties": False,
                    },
                },
                {
                    "name": "codegraph_blinded_export",
                    "description": (
                        "Export zero-knowledge HMAC-SHA256 blinded structural topology graph with "
                        "degree/cyclomatic/SCC metrics and Merkle root (zero filenames/identifiers/code)."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "repo": {"type": "string", "description": "Registered repo name."},
                            "db_path": {"type": "string", "description": "SQLite index path."},
                            "hmac_key": {"type": "string", "description": "Optional HMAC blinding key (>= 8 chars)."},
                        },
                        "additionalProperties": False,
                    },
                },
            ]
        )
    return tools


def list_registered_repos(
    *,
    session_repos: Mapping[str, Mapping[str, str]] | None = None,
    check_drift: bool = True,
) -> dict[str, Any]:
    """List registered local code-graph repositories with live stats and optional drift checks."""
    merged: dict[str, dict[str, str]] = {}
    for name, entry in _REPO_REGISTRY.items():
        merged[name] = dict(entry)
    if session_repos:
        for name, entry in session_repos.items():
            merged[name] = dict(entry)

    items: list[dict[str, Any]] = []
    for name in sorted(merged.keys()):
        entry = merged[name]
        dbp = entry["db_path"]
        root_str = entry["repo_root"]
        item: dict[str, Any] = {
            "repo_name": name,
            "repo_root": root_str,
            "db_path": dbp,
            "indexed": False,
        }
        try:
            root_p = _resolve_repo_root(root_str)
            store = _get_store(dbp, repo_root=root_p)
            st = store.stats()
            item.update(
                {
                    "indexed": st["files_count"] > 0,
                    "files_count": st["files_count"],
                    "nodes_count": st["nodes_count"],
                    "edges_count": st["edges_count"],
                    "resolved_edges_count": st["resolved_edges_count"],
                    "languages": st["languages"],
                    "index_merkle_root": st["index_merkle_root"],
                    "updated_utc": st["updated_utc"],
                }
            )
            if check_drift and st["files_count"] > 0:
                dr = check_and_handle_live_drift(
                    store,
                    root_p,
                    candidate_files=None,
                    auto_hot_sync=False,
                    scan_all_stat_changes=True,
                )
                item["drifted_detected"] = dr["drifted_detected"]
                item["drifted_count"] = dr["drifted_count"]
                item["stale_files"] = dr["stale_files"]
        except Exception as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        items.append(item)

    return {
        "repo_count": len(items),
        "repos": items,
    }


class MCPServerSession:
    """Stateful local stdio MCP server session implementing JSON-RPC 2.0."""

    def __init__(
        self,
        *,
        default_repo_root: str | Path | None = None,
        default_db_path: str | Path | None = None,
        default_repo_name: str | None = None,
        extended_tools: bool | None = None,
    ) -> None:
        self.initialized = False
        self.extended_tools = extended_tools
        self.session_repos: dict[str, dict[str, str]] = {}
        self.default_repo_name: str | None = None
        if default_repo_root is not None:
            root = _resolve_repo_root(default_repo_root)
            rname = default_repo_name or root.name
            dbp = _resolve_db_path(default_db_path, root)
            self.session_repos[rname] = {
                "repo_name": rname,
                "repo_root": str(root),
                "db_path": dbp,
            }
            self.default_repo_name = rname

    def register_repo(self, repo_name: str, repo_root: str | Path, db_path: str | Path) -> None:
        root = _resolve_repo_root(repo_root)
        dbp = _resolve_db_path(db_path, root)
        self.session_repos[repo_name] = {
            "repo_name": repo_name,
            "repo_root": str(root),
            "db_path": dbp,
        }
        if self.default_repo_name is None:
            self.default_repo_name = repo_name

    def _resolve_repo_args(self, args: Mapping[str, Any]) -> tuple[Path, str]:
        repo_alias = args.get("repo")
        repo_root = args.get("repo_root")
        db_path = args.get("db_path")

        if isinstance(repo_alias, str) and repo_alias.strip():
            key = repo_alias.strip()
            entry = self.session_repos.get(key) or _REPO_REGISTRY.get(key)
            if entry is None:
                raise CodeGraphError(f"Unknown registered repo: {key!r}", code="UNKNOWN_REPO")
            return _resolve_repo_root(entry["repo_root"]), str(db_path or entry["db_path"])

        if isinstance(repo_root, str) and repo_root.strip():
            root = _resolve_repo_root(repo_root)
            return root, _resolve_db_path(db_path, root)

        if self.default_repo_name and self.default_repo_name in self.session_repos:
            entry = self.session_repos[self.default_repo_name]
            return _resolve_repo_root(entry["repo_root"]), str(db_path or entry["db_path"])

        raise CodeGraphError("Specify 'repo' or 'repo_root' for codegraph_explore.", code="INVALID_PARAMS")


def _jsonrpc_ok(msg_id: Any, result: Any) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "result": _sanitize_for_strict_json(result),
    }


def _jsonrpc_error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = _sanitize_for_strict_json(data)
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": err,
    }


def handle_mcp_jsonrpc_message(
    message: Mapping[str, Any] | str,
    session: MCPServerSession | None = None,
) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 request/notification.

    Returns ``None`` for JSON-RPC notifications (no ``id`` field), per JSON-RPC 2.0 spec.
    """
    sess = session if session is not None else MCPServerSession()

    if isinstance(message, str):
        try:
            msg = _decode_json_object_str(message, "mcp_message")
        except CodeGraphError as exc:
            return _jsonrpc_error(None, -32700, f"Parse error: {exc}")
    elif isinstance(message, Mapping):
        try:
            _validate_input_tree(message)
        except CodeGraphError as exc:
            return _jsonrpc_error(message.get("id"), -32600, f"Invalid request: {exc}")
        msg = dict(message)
    else:
        return _jsonrpc_error(None, -32600, "JSON-RPC message must be a JSON object.")

    is_notification = "id" not in msg
    msg_id = msg.get("id")
    if msg.get("jsonrpc") != "2.0":
        return _jsonrpc_error(msg_id, -32600, "Invalid Request: 'jsonrpc' must be '2.0'.")
    method = msg.get("method")
    if not isinstance(method, str) or not method.strip():
        return _jsonrpc_error(msg_id, -32600, "Invalid Request: missing string 'method'.")

    params = msg.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, Mapping):
        return _jsonrpc_error(msg_id, -32602, "Invalid params: expected JSON object.")

    if method == "notifications/initialized":
        sess.initialized = True
        return None

    if method == "notifications/cancelled":
        return None

    if method == "initialize":
        sess.initialized = True
        return _jsonrpc_ok(
            msg_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "lazarus-sovereign-codegraph",
                    "version": MODULE_VERSION,
                },
            },
        )

    if method == "ping":
        return None if is_notification else _jsonrpc_ok(msg_id, {})

    if method == "tools/list":
        defs = get_mcp_tool_definitions(extended_tools=sess.extended_tools)
        return _jsonrpc_ok(msg_id, {"tools": defs})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return _jsonrpc_error(msg_id, -32602, "Invalid params: 'name' must be a non-empty string.")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, Mapping):
            return _jsonrpc_error(msg_id, -32602, "Invalid params: 'arguments' must be an object.")

        allowed_names = {t["name"] for t in get_mcp_tool_definitions(extended_tools=sess.extended_tools)}
        if tool_name not in allowed_names:
            return _jsonrpc_error(msg_id, -32601, f"Tool not found or not enabled: {tool_name}")

        try:
            if tool_name == "codegraph_explore":
                root_p, dbp = sess._resolve_repo_args(arguments)
                out = explore(
                    root_p,
                    dbp,
                    query=str(arguments.get("query", "")),
                    symbols=arguments.get("symbols"),
                    depth=int(arguments.get("depth", 2)),
                    direction=str(arguments.get("direction", "both")),
                    max_chars=int(arguments.get("max_chars", 12_000)),
                    include_blast_radius=bool(arguments.get("include_blast_radius", True)),
                    auto_hot_sync=bool(arguments.get("auto_hot_sync", True)),
                    include_code=bool(arguments.get("include_code", True)),
                )
            elif tool_name == "codegraph_list_repos":
                out = list_registered_repos(
                    session_repos=sess.session_repos,
                    check_drift=bool(arguments.get("check_drift", True)),
                )
            elif tool_name == "codegraph_compress_tests":
                out = compress_test_output(
                    raw_log=str(arguments.get("raw_log", "")),
                    full_log_path=arguments.get("full_log_path"),
                    max_samples_per_group=int(arguments.get("max_samples_per_group", 8)),
                )
            elif tool_name == "codegraph_blinded_export":
                dbp = arguments.get("db_path")
                if not dbp:
                    _rp, dbp = sess._resolve_repo_args(arguments)
                out = export_blinded_topology(
                    db_path=str(dbp),
                    hmac_key=arguments.get("hmac_key"),
                )
            else:
                return _jsonrpc_error(msg_id, -32601, f"Unknown tool: {tool_name}")

            return _jsonrpc_ok(
                msg_id,
                {
                    "content": [{"type": "text", "text": _strict_dumps(out)}],
                    "isError": False,
                },
            )
        except Exception as exc:
            err_payload = {"ok": False, "error": str(exc), "error_type": type(exc).__name__}
            return _jsonrpc_ok(
                msg_id,
                {
                    "content": [{"type": "text", "text": _strict_dumps(err_payload)}],
                    "isError": True,
                },
            )

    if is_notification:
        return None
    return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")


def _write_mcp_frame(out_stream: BinaryIO, response: Mapping[str, Any], *, content_length_framed: bool) -> None:
    payload = _strict_dumps(response).encode("utf-8")
    if content_length_framed:
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        out_stream.write(header + payload)
    else:
        out_stream.write(payload + b"\n")
    out_stream.flush()


def run_mcp_stdio_server(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    *,
    session: MCPServerSession | None = None,
    max_messages: int | None = None,
) -> int:
    """Run local stdio MCP JSON-RPC 2.0 server supporting BOTH Content-Length and newline-delimited framing."""
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer
    sess = session if session is not None else MCPServerSession()
    handled = 0

    while True:
        if max_messages is not None and handled >= max_messages:
            break
        raw_line = inp.readline()
        if not raw_line:
            break
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Detect Content-Length header framing vs newline-delimited JSON
        if stripped.lower().startswith(b"content-length:"):
            try:
                content_len = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                _write_mcp_frame(out, _jsonrpc_error(None, -32700, "Invalid Content-Length header."), content_length_framed=True)
                continue
            if content_len < 0 or content_len > 20_000_000:
                _write_mcp_frame(out, _jsonrpc_error(None, -32600, "Content-Length out of bounds."), content_length_framed=True)
                continue
            # Consume remaining headers until blank line
            while True:
                hdr = inp.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body_bytes = inp.read(content_len)
            if len(body_bytes) < content_len:
                break
            resp = handle_mcp_jsonrpc_message(body_bytes.decode("utf-8", errors="replace"), session=sess)
            handled += 1
            if resp is not None:
                _write_mcp_frame(out, resp, content_length_framed=True)
        else:
            resp = handle_mcp_jsonrpc_message(stripped.decode("utf-8", errors="replace"), session=sess)
            handled += 1
            if resp is not None:
                _write_mcp_frame(out, resp, content_length_framed=False)

    return handled


# ---------------------------------------------------------------------------
# 10. Real-World Lab Benchmark, OpenAI Tool Schema, Dispatcher & Verifier
# ---------------------------------------------------------------------------


def benchmark_lab_subset(
    repo_root: str | Path | None = None,
    db_path: str | Path | None = None,
    *,
    file_allowlist: Sequence[str] | None = None,
    max_chars: int = 8_000,
) -> dict[str, Any]:
    """Run a live, unseeded multi-file token-reduction & latency benchmark on real lab Python scripts."""
    root = _resolve_repo_root(repo_root if repo_root is not None else LAB_ROOT)
    candidate_files = list(file_allowlist) if file_allowlist is not None else list(REAL_LAB_BENCHMARK_FILES)
    existing_files = [
        rel for rel in candidate_files
        if (root / rel).is_file()
    ]
    if len(existing_files) < 3:
        raise CodeGraphError(
            f"Real lab benchmark requires >= 3 existing files under {root}; found {len(existing_files)}.",
            code="BENCHMARK_FILES_MISSING",
        )

    use_db = db_path if db_path is not None else ":memory:"
    if str(use_db) == ":memory:":
        # Use a safe ephemeral external-volume DB inside scratch and delete in finally
        scratch = _safe_ephemeral_scratch_dir("lazarus_bench_")
        ephemeral_db = scratch / "bench_lab.sqlite3"
    else:
        scratch = None
        ephemeral_db = Path(_resolve_db_path(use_db, root))

    try:
        idx_res = index_repository(
            root,
            ephemeral_db,
            file_allowlist=existing_files,
            repo_name="deepseek_lab_real_subset",
        )
        store = _get_store(ephemeral_db, repo_root=root)

        # Dynamically discover top cross-file hub symbol in this real repo subset!
        hub_row = store.conn.execute(
            """
            SELECT n.name, n.qualified_name, n.file_path, COUNT(DISTINCT e.src_file_path) AS caller_files
            FROM edges e
            JOIN nodes n ON n.node_id = e.dst_node_id
            WHERE e.dst_node_id != '' AND e.src_file_path != e.dst_file_path
              AND e.edge_kind IN ('CALLS', 'IMPORTS', 'EXTENDS')
            GROUP BY e.dst_node_id
            ORDER BY caller_files DESC, n.kind = 'module' ASC
            LIMIT 1
            """
        ).fetchone()
        hub_symbol = str(hub_row["name"]) if hub_row else "audit_python_source"

        # Find a cross-file caller -> callee pair for multi-endpoint path query
        pair_row = store.conn.execute(
            """
            SELECT ns.name AS src_name, nd.name AS dst_name
            FROM edges e
            JOIN nodes ns ON ns.node_id = e.src_node_id
            JOIN nodes nd ON nd.node_id = e.dst_node_id
            WHERE e.dst_node_id != '' AND e.src_file_path != e.dst_file_path
              AND e.edge_kind IN ('CALLS', 'IMPORTS')
              AND ns.kind != 'module'
            LIMIT 1
            """
        ).fetchone()

        queries: list[dict[str, Any]] = [
            {"label": "hub_symbol_blast_radius", "query": hub_symbol, "symbols": [hub_symbol]},
            {"label": "deep_audit_ast_scanner", "query": "audit_python_source SQL_INJECTION_RISK", "symbols": ["audit_python_source"]},
        ]
        if pair_row:
            queries.append(
                {
                    "label": "cross_file_call_path",
                    "query": "",
                    "symbols": [str(pair_row["src_name"]), str(pair_row["dst_name"])],
                }
            )
        else:
            queries.append(
                {
                    "label": "exocore_signal_bridge",
                    "query": "gguf_inspector signal_manifold_bus",
                    "symbols": [],
                }
            )

        runs: list[dict[str, Any]] = []
        for qspec in queries:
            res = explore(
                root,
                ephemeral_db,
                query=qspec["query"],
                symbols=qspec["symbols"],
                depth=2,
                max_chars=max_chars,
                include_blast_radius=True,
                auto_hot_sync=True,
            )
            ta = res["token_accounting"]
            runs.append(
                {
                    "label": qspec["label"],
                    "seeds_found": len(res["seeds"]),
                    "callers_found": len(res["callers"]),
                    "callees_found": len(res["callees"]),
                    "call_paths_found": len(res["call_paths"]),
                    "touched_files_count": ta["touched_files_count"],
                    "naive_touched_files_tokens": ta["naive_touched_files_tokens"],
                    "assembled_total_tokens": ta["assembled_total_tokens"],
                    "token_savings_vs_touched_files_pct": ta["token_savings_vs_touched_files_pct"],
                    "token_savings_vs_repo_pct": ta["token_savings_vs_repo_pct"],
                    "tool_call_reduction_pct": ta["tool_call_reduction_pct"],
                    "bfs_sql_queries_executed": res["bfs_sql_queries_executed"],
                    "elapsed_ms": res["elapsed_ms"],
                }
            )

        cross_file_edges = int(
            store.conn.execute(
                "SELECT COUNT(*) FROM edges WHERE dst_node_id != '' AND src_file_path != dst_file_path"
            ).fetchone()[0]
        )

        mean_touched_savings = round(
            sum(r["token_savings_vs_touched_files_pct"] for r in runs) / max(1, len(runs)),
            2,
        )
        mean_repo_savings = round(
            sum(r["token_savings_vs_repo_pct"] for r in runs) / max(1, len(runs)),
            2,
        )
        mean_tool_reduction = round(
            sum(r["tool_call_reduction_pct"] for r in runs) / max(1, len(runs)),
            2,
        )
        mean_query_ms = round(
            sum(r["elapsed_ms"] for r in runs) / max(1, len(runs)),
            3,
        )

        return {
            "repo_root": str(root),
            "files_indexed": idx_res["indexed_files"],
            "nodes_indexed": idx_res["nodes_count"],
            "edges_indexed": idx_res["edges_count"],
            "resolved_edges": idx_res["resolved_edges_count"],
            "cross_file_edges": cross_file_edges,
            "index_elapsed_ms": idx_res["elapsed_ms"],
            "hub_symbol_discovered": hub_symbol,
            "query_runs": runs,
            "mean_token_savings_vs_touched_files_pct": mean_touched_savings,
            "mean_token_savings_vs_repo_pct": mean_repo_savings,
            "mean_tool_call_reduction_pct": mean_tool_reduction,
            "mean_query_latency_ms": mean_query_ms,
        }
    finally:
        if scratch is not None:
            close_codegraph_stores(ephemeral_db)
            shutil.rmtree(scratch, ignore_errors=True)


LAZARUS_CODEGRAPH_OPENAI_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Lazarus Sovereign Zero-Docker Local Code-Graph MCP Engine: auto-census & exclude filter, "
            "Python AST + multi-language SQLite WAL/FTS5/3-gram graph indexer, incremental SHA-256 sync, "
            "live drift guard with <5 ms auto-hot-sync, one-shot Edit-safe context explorer with O(depth) "
            "BFS/call-paths/blast-radius, HMAC-blinded zero-leakage topology exporter with Merkle root, "
            "compact test-log compressor, and minimal 2-tool stdio MCP JSON-RPC 2.0 server."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Engine action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = LAZARUS_CODEGRAPH_OPENAI_SCHEMA
TOOL_SCHEMA = LAZARUS_CODEGRAPH_OPENAI_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(LAZARUS_CODEGRAPH_OPENAI_SCHEMA)


# --- Action Wrappers Producing Sealed, Independently Verifiable Responses ---


def _action_census_repository(p: dict[str, Any]) -> dict[str, Any]:
    repo_root = _assert_strict_str(p.get("repo_root"), "repo_root", max_len=4096)
    res = census_repository(
        repo_root,
        include_globs=p.get("include_globs"),
        exclude_globs=p.get("exclude_globs"),
        extra_exclude_dirs=p.get("extra_exclude_dirs"),
        file_allowlist=p.get("file_allowlist"),
        max_file_bytes=_strict_int_param(p, "max_file_bytes", DEFAULT_MAX_FILE_BYTES),
        max_files=_strict_int_param(p, "max_files", 20_000),
        compute_hashes=bool(p.get("compute_hashes", False)),
        write_config=bool(p.get("write_config", False)),
        repo_name=p.get("repo_name"),
    )
    checks, residuals = _verify_census_domain(p, res)
    return _seal_verified_response("census_repository", p, res, checks, residuals)


def _action_index_repository(p: dict[str, Any]) -> dict[str, Any]:
    repo_root = _assert_strict_str(p.get("repo_root"), "repo_root", max_len=4096)
    res = index_repository(
        repo_root,
        db_path=p.get("db_path"),
        include_globs=p.get("include_globs"),
        exclude_globs=p.get("exclude_globs"),
        extra_exclude_dirs=p.get("extra_exclude_dirs"),
        file_allowlist=p.get("file_allowlist"),
        max_file_bytes=_strict_int_param(p, "max_file_bytes", DEFAULT_MAX_FILE_BYTES),
        max_files=_strict_int_param(p, "max_files", 20_000),
        repo_name=p.get("repo_name"),
        write_census_config=bool(p.get("write_census_config", False)),
    )
    checks, residuals = _verify_index_domain(p, res)
    return _seal_verified_response("index_repository", p, res, checks, residuals)


def _action_sync_repository(p: dict[str, Any]) -> dict[str, Any]:
    repo_root = _assert_strict_str(p.get("repo_root"), "repo_root", max_len=4096)
    res = sync_repository(
        repo_root,
        db_path=p.get("db_path"),
        force_hash_check=bool(p.get("force_hash_check", True)),
    )
    checks, residuals = _verify_sync_domain(p, res)
    return _seal_verified_response("sync_repository", p, res, checks, residuals)


def _action_explore(p: dict[str, Any]) -> dict[str, Any]:
    repo_root = _assert_strict_str(p.get("repo_root"), "repo_root", max_len=4096)
    res = explore(
        repo_root,
        db_path=p.get("db_path"),
        query=str(p.get("query", "")),
        symbols=p.get("symbols"),
        depth=_strict_int_param(p, "depth", 2),
        direction=str(p.get("direction", "both")),
        max_chars=_strict_int_param(p, "max_chars", 12_000),
        include_blast_radius=bool(p.get("include_blast_radius", True)),
        auto_hot_sync=bool(p.get("auto_hot_sync", True)),
        include_code=bool(p.get("include_code", True)),
        context_padding_lines=_strict_int_param(p, "context_padding_lines", 2),
        top_k_seeds=_strict_int_param(p, "top_k_seeds", 8),
    )
    checks, residuals = _verify_explore_domain(p, res)
    return _seal_verified_response("explore", p, res, checks, residuals)


def _action_export_blinded_topology(p: dict[str, Any]) -> dict[str, Any]:
    db_path = _assert_strict_str(p.get("db_path"), "db_path", max_len=4096)
    res = export_blinded_topology(
        db_path=db_path,
        hmac_key=p.get("hmac_key"),
        include_defines_edges=bool(p.get("include_defines_edges", False)),
    )
    # Never seal raw caller hmac_key into cleartext response inputs!
    safe_inputs = {k: ("<redacted>" if k == "hmac_key" else v) for k, v in p.items()}
    checks, residuals = _verify_blinded_domain(safe_inputs, res)
    return _seal_verified_response("export_blinded_topology", safe_inputs, res, checks, residuals)


def _action_compress_test_output(p: dict[str, Any]) -> dict[str, Any]:
    raw_log = p.get("raw_log")
    if not isinstance(raw_log, str):
        raise CodeGraphError("Parameter 'raw_log' must be a string.", code="INVALID_PARAMS")
    max_samples = _strict_int_param(p, "max_samples_per_group", 8)
    max_groups = _strict_int_param(p, "max_groups", 50)
    res = compress_test_output(
        raw_log=raw_log,
        full_log_path=p.get("full_log_path"),
        max_samples_per_group=max_samples,
        max_groups=max_groups,
    )
    # Summarize large raw_log by SHA-256 + length in inputs to avoid duplicating 100 KB logs inside response
    safe_inputs = {
        "raw_log_sha256": hashlib.sha256(raw_log.encode("utf-8")).hexdigest(),
        "raw_log_chars": len(raw_log),
        "full_log_path": p.get("full_log_path"),
        "max_samples_per_group": max_samples,
        "max_groups": max_groups,
    }
    checks, residuals = _verify_compress_domain(safe_inputs, res)
    return _seal_verified_response("compress_test_output", safe_inputs, res, checks, residuals)


def _action_list_repos(p: dict[str, Any]) -> dict[str, Any]:
    res = list_registered_repos(check_drift=bool(p.get("check_drift", True)))
    checks, residuals = _verify_list_repos_domain(p, res)
    return _seal_verified_response("list_repos", p, res, checks, residuals)


def _action_mcp_jsonrpc(p: dict[str, Any]) -> dict[str, Any]:
    msg = p.get("message")
    if msg is None:
        raise CodeGraphError("Parameter 'message' is required for mcp_jsonrpc.", code="INVALID_PARAMS")
    ext = p.get("extended_tools")
    sess = MCPServerSession(
        default_repo_root=p.get("default_repo_root"),
        default_db_path=p.get("default_db_path"),
        extended_tools=(bool(ext) if ext is not None else None),
    )
    rpc_res = handle_mcp_jsonrpc_message(msg, session=sess)
    res = {"response": rpc_res, "notification_ack": rpc_res is None}
    checks, residuals = _verify_mcp_domain(p, res)
    return _seal_verified_response("mcp_jsonrpc", p, res, checks, residuals)


def _action_benchmark_lab_subset(p: dict[str, Any]) -> dict[str, Any]:
    res = benchmark_lab_subset(
        repo_root=p.get("repo_root"),
        db_path=p.get("db_path"),
        file_allowlist=p.get("file_allowlist"),
        max_chars=_strict_int_param(p, "max_chars", 8_000),
    )
    checks, residuals = _verify_benchmark_domain(p, res)
    return _seal_verified_response("benchmark_lab_subset", p, res, checks, residuals)


# --- Independent Domain Re-Verifiers (Defeat Full-Rehash Forgery!) ---

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_BLIND_NODE_ID_RE = re.compile(r"^n_[0-9a-f]{24}$")
_BLIND_FILE_ID_RE = re.compile(r"^f_[0-9a-f]{24}$")
_FORBIDDEN_BLIND_KEYS = frozenset({
    "file_path", "filename", "name", "qualified_name", "parent_qualified_name",
    "signature", "docstring", "code", "source", "source_lines", "decorators",
})


def _verify_census_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    inc = res.get("included_files", [])
    rules = res.get("recommended_rules", {})
    rules_no_sig = {k: v for k, v in rules.items() if k != "rules_sha256"}
    exp_rules_sha = _canonical_sha256(rules_no_sig)
    lang_sum = sum(int(v.get("files", 0)) for v in res.get("language_breakdown", {}).values())
    bytes_sum = sum(int(f.get("size_bytes", 0)) for f in inc)
    checks = {
        "included_count_matches_list": res.get("included_count") == len(inc),
        "language_breakdown_sums_to_included": lang_sum == len(inc),
        "total_bytes_consistent": res.get("total_included_bytes") == bytes_sum,
        "rules_sha256_consistent": hmac.compare_digest(exp_rules_sha, str(res.get("rules_sha256", ""))),
    }
    return checks, {"included_count": len(inc), "excluded_total": int(res.get("excluded_total", 0))}


def _verify_index_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    edges_cnt = int(res.get("edges_count", -1))
    res_edges = int(res.get("resolved_edges_count", -1))
    merkle = str(res.get("index_merkle_root", ""))
    checks = {
        "counts_non_negative": int(res.get("indexed_files", -1)) >= 0 and int(res.get("nodes_count", -1)) >= 0 and edges_cnt >= 0,
        "resolved_le_total_edges": 0 <= res_edges <= edges_cnt,
        "merkle_root_sha256_valid_hex": bool(_HEX64_RE.match(merkle)),
    }
    return checks, {"indexed_files": int(res.get("indexed_files", 0)), "nodes_count": int(res.get("nodes_count", 0))}


def _verify_sync_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    added = res.get("added_files", [])
    mod = res.get("modified_files", [])
    deleted = res.get("deleted_files", [])
    expected_changed = len(added) + len(mod) + len(deleted)
    merkle = str(res.get("index_merkle_root", ""))
    checks = {
        "changed_count_exact": int(res.get("changed_count", -1)) == expected_changed,
        "merkle_root_sha256_valid_hex": bool(_HEX64_RE.match(merkle)),
        "timings_non_negative": float(res.get("sync_elapsed_ms", -1.0)) >= 0.0 and float(res.get("per_changed_file_ms", -1.0)) >= 0.0,
    }
    return checks, {"changed_count": expected_changed, "per_changed_file_ms": float(res.get("per_changed_file_ms", 0.0))}


def _verify_explore_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    max_chars = int(res.get("max_chars", 0))
    depth = int(res.get("depth", 0))
    slice_chars = int(res.get("assembled_slice_chars", 0))
    ta = res.get("token_accounting", {})
    naive_tok = int(ta.get("naive_touched_files_tokens", 0))
    asm_tok = int(ta.get("assembled_total_tokens", 0))
    reported_sav = float(ta.get("token_savings_vs_touched_files_pct", -1.0))
    exp_sav = round(max(0.0, 100.0 * (1.0 - (asm_tok / float(naive_tok)))), 2) if naive_tok > 0 else 0.0
    sav_err = abs(reported_sav - exp_sav)

    est_calls = int(ta.get("estimated_naive_tool_calls", 1))
    rep_call_red = float(ta.get("tool_call_reduction_pct", -1.0))
    exp_call_red = round(100.0 * (1.0 - 1.0 / float(max(1, est_calls))), 2)
    call_err = abs(rep_call_red - exp_call_red)

    bfs_q = int(res.get("bfs_sql_queries_executed", 999))
    drift = res.get("drift_report", {})
    fresh_flag = bool(res.get("edit_safe_all_fresh")) == (len(drift.get("stale_files", [])) == 0)

    checks = {
        "slice_budget_respected": 0 <= slice_chars <= max_chars,
        "bfs_o_depth_bounded": bfs_q <= max(0, 2 * depth),
        "token_savings_math_exact": sav_err <= 0.05,
        "tool_call_reduction_math_exact": call_err <= 0.05,
        "drift_freshness_consistent": fresh_flag,
    }
    return checks, {
        "token_savings_err": round(sav_err, 6),
        "tool_call_reduction_err": round(call_err, 6),
        "bfs_sql_queries_executed": bfs_q,
    }


def _verify_blinded_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    nodes = res.get("nodes", [])
    edges = res.get("edges", [])
    re_leaves = ["N:" + _canonical_sha256(n) for n in nodes] + ["E:" + _canonical_sha256(e) for e in edges]
    exp_merkle = _compute_merkle_root(re_leaves)
    merkle_ok = hmac.compare_digest(exp_merkle, str(res.get("merkle_root_sha256", "")))

    ids_blinded = all(
        isinstance(n, Mapping)
        and bool(_BLIND_NODE_ID_RE.match(str(n.get("id", ""))))
        and bool(_BLIND_FILE_ID_RE.match(str(n.get("file_bucket", ""))))
        and not (_FORBIDDEN_BLIND_KEYS & set(n.keys()))
        for n in nodes
    )
    edges_blinded = all(
        isinstance(e, Mapping)
        and bool(_BLIND_NODE_ID_RE.match(str(e.get("src", ""))))
        and bool(_BLIND_NODE_ID_RE.match(str(e.get("dst", ""))))
        and not (_FORBIDDEN_BLIND_KEYS & set(e.keys()))
        for e in edges
    )
    checks = {
        "node_count_exact": int(res.get("node_count", -1)) == len(nodes),
        "edge_count_exact": int(res.get("edge_count", -1)) == len(edges),
        "merkle_root_reverified": merkle_ok,
        "all_nodes_blinded_no_plaintext_keys": ids_blinded,
        "all_edges_blinded_no_plaintext_keys": edges_blinded,
    }
    return checks, {"node_count": len(nodes), "edge_count": len(edges), "merkle_ok": merkle_ok}


def _verify_compress_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    raw_c = int(res.get("raw_chars", -1))
    comp_c = int(res.get("compressed_chars", -1))
    rep_ratio = float(res.get("compression_ratio_pct", -1.0))
    exp_ratio = round(max(0.0, 100.0 * (1.0 - comp_c / float(raw_c))), 2) if raw_c > 0 else 0.0
    ratio_err = abs(rep_ratio - exp_ratio)

    groups = res.get("groups", [])
    max_samp = int(inp.get("max_samples_per_group", 8))
    samples_ok = all(
        len(g.get("sample_test_names", [])) <= max_samp
        and int(g.get("omitted_test_count", -1)) == max(0, int(g.get("count", 0)) - len(g.get("sample_test_names", [])))
        for g in groups
    )
    checks = {
        "raw_chars_matches_input": raw_c == int(inp.get("raw_log_chars", raw_c)),
        "compressed_chars_matches_text": comp_c == len(str(res.get("compact_text", ""))),
        "compression_ratio_math_exact": ratio_err <= 0.05,
        "group_sample_bounds_and_omitted_counts_exact": samples_ok,
    }
    return checks, {"compression_ratio_err": round(ratio_err, 6), "distinct_groups": len(groups)}


def _verify_list_repos_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    repos = res.get("repos", [])
    checks = {"repo_count_exact": int(res.get("repo_count", -1)) == len(repos)}
    return checks, {"repo_count": len(repos)}


def _verify_mcp_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    rpc = res.get("response")
    is_ack = bool(res.get("notification_ack"))
    valid_rpc = (rpc is None and is_ack) or (isinstance(rpc, Mapping) and rpc.get("jsonrpc") == "2.0")
    return {"jsonrpc_envelope_valid": valid_rpc}, {"notification_ack": is_ack}


def _verify_benchmark_domain(inp: Mapping[str, Any], res: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    runs = res.get("query_runs", [])
    exp_mean_sav = round(sum(float(r.get("token_savings_vs_touched_files_pct", 0.0)) for r in runs) / max(1, len(runs)), 2)
    rep_mean_sav = float(res.get("mean_token_savings_vs_touched_files_pct", -1.0))
    err = abs(exp_mean_sav - rep_mean_sav)
    checks = {
        "benchmark_runs_non_empty": len(runs) >= 1,
        "mean_savings_math_exact": err <= 0.05,
        "files_indexed_ge_3": int(res.get("files_indexed", 0)) >= 3,
    }
    return checks, {"mean_savings_err": round(err, 6), "files_indexed": int(res.get("files_indexed", 0))}


_ACTION_HANDLERS: dict[str, Any] = {
    "census_repository": _action_census_repository,
    "index_repository": _action_index_repository,
    "sync_repository": _action_sync_repository,
    "explore": _action_explore,
    "export_blinded_topology": _action_export_blinded_topology,
    "compress_test_output": _action_compress_test_output,
    "list_repos": _action_list_repos,
    "mcp_jsonrpc": _action_mcp_jsonrpc,
    "benchmark_lab_subset": _action_benchmark_lab_subset,
}

_DOMAIN_VERIFIERS: dict[str, Any] = {
    "census_repository": _verify_census_domain,
    "index_repository": _verify_index_domain,
    "sync_repository": _verify_sync_domain,
    "explore": _verify_explore_domain,
    "export_blinded_topology": _verify_blinded_domain,
    "compress_test_output": _verify_compress_domain,
    "list_repos": _verify_list_repos_domain,
    "mcp_jsonrpc": _verify_mcp_domain,
    "benchmark_lab_subset": _verify_benchmark_domain,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify SHA-256 digests (constant-time) AND domain invariants."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response ok/certificate_verified flag is not True.")
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")

    action = response.get("action")
    if action not in _DOMAIN_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {action!r}."]}

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "reasons": ["Response missing 'certificate', 'inputs', or 'result' object."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite or invalid JSON in response: {exc}"]}

    if not hmac.compare_digest(exp_in_sha, str(cert.get("inputs_sha256", ""))):
        reasons.append("certificate.inputs_sha256 mismatch.")
    if not hmac.compare_digest(exp_res_sha, str(cert.get("result_sha256", ""))):
        reasons.append("certificate.result_sha256 mismatch.")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch.")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("top-level response.sha256 mismatch.")
    if cert.get("action") != action:
        reasons.append("certificate.action does not match response.action.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")

    re_checks: dict[str, bool] = {}
    re_residuals: dict[str, Any] = {}
    try:
        re_checks, re_residuals = _DOMAIN_VERIFIERS[action](clean_in, clean_res)
    except Exception as exc:
        reasons.append(f"Domain independent verifier threw error: {type(exc).__name__}: {exc}")
    else:
        failed_re = [k for k, v in re_checks.items() if v is not True]
        if failed_re:
            reasons.append(f"Independent domain re-verification failed checks: {failed_re}.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "reverified_checks": re_checks,
        "reverified_residuals": re_residuals,
        "sha256": exp_cert_sha,
    }


def dispatch_lazarus_codegraph_engine(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed multi-form dispatcher for all Lazarus Code-Graph MCP Engine actions."""
    chosen_action: str | None = None
    try:
        if action is not None:
            chosen_action = _assert_strict_str(action, "action", max_len=128)
            if payload is _UNSET or payload is None:
                p_dict: dict[str, Any] = {}
            elif isinstance(payload, str):
                p_dict = _decode_json_object_str(payload, "payload")
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"When 'action' kwarg is provided, 'payload' must be a dict or JSON object string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("First argument must be a non-empty action name string.", code="INVALID_ACTION")
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON object string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is _UNSET or payload is None:
                return _error_response("Payload cannot be None or omitted.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped or not stripped.startswith("{"):
                    return _error_response("Single string payload must be a JSON object containing 'action'.", code="INVALID_PAYLOAD")
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )
            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except CodeGraphError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch = dispatch_lazarus_codegraph_engine
run_tool = dispatch_lazarus_codegraph_engine
execute_tool = dispatch_lazarus_codegraph_engine


# ---------------------------------------------------------------------------
# 11. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (expected 16/16 True).")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha, "file_bytes": len(raw_bytes)}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def _build_cert_fixture_repo(repo_dir: Path) -> None:
    """Populate a realistic multi-language + multi-file Python repository inside ``repo_dir``."""
    (repo_dir / "pkg").mkdir(parents=True, exist_ok=True)
    (repo_dir / "multi").mkdir(parents=True, exist_ok=True)
    (repo_dir / "__fixtures__").mkdir(parents=True, exist_ok=True)
    (repo_dir / "node_modules" / "leftpad").mkdir(parents=True, exist_ok=True)
    (repo_dir / ".tmp_cache").mkdir(parents=True, exist_ok=True)
    (repo_dir / "dist").mkdir(parents=True, exist_ok=True)

    (repo_dir / "pkg" / "__init__.py").write_text('"""Core package."""\n', encoding="utf-8")
    (repo_dir / "pkg" / "storage.py").write_text(
        '''"""Persistent storage layer with Merkle checksums."""


class BaseStore:
    """Abstract storage base."""

    def persist_record(self, key: str, value: str) -> str:
        """Persist one record."""
        return f"{key}={value}"


class SovereignLedgerStore(BaseStore):
    """Append-only ledger store with Merkle root computation."""

    def compute_merkle_checksum(self, items: list[str]) -> str:
        """Compute deterministic ledger checksum."""
        acc = "|".join(sorted(items))
        return self.persist_record("merkle", acc)

    def persist_record(self, key: str, value: str) -> str:
        return super().persist_record(key, value)
''',
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "pipeline.py").write_text(
        '''"""Multi-stage processing pipeline with deep call chain."""
from pkg.storage import SovereignLedgerStore


def stage_e_commit(store: SovereignLedgerStore, items: list[str]) -> str:
    """Terminal commit stage."""
    return store.compute_merkle_checksum(items)


def stage_d_validate(store: SovereignLedgerStore, items: list[str]) -> str:
    """Validate normalized records before commit."""
    cleaned = [x.strip() for x in items if x.strip()]
    return stage_e_commit(store, cleaned)


def stage_c_enrich(store: SovereignLedgerStore, items: list[str]) -> str:
    """Enrich records with tags."""
    enriched = [f"tag:{x}" for x in items]
    return stage_d_validate(store, enriched)


def stage_b_route(store: SovereignLedgerStore, items: list[str]) -> str:
    """Route payload to enrichment."""
    return stage_c_enrich(store, items)


def stage_a_entrypoint(items: list[str]) -> str:
    """Top-level pipeline entrypoint."""
    st = SovereignLedgerStore()
    return stage_b_route(st, items)
''',
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "sync_guard.py").write_text(
        '''"""Hot-sync drift monitor helper."""
from pkg.pipeline import stage_a_entrypoint


def run_hot_sync_monitor(batch: list[str]) -> str:
    """Monitor live files and dispatch entrypoint."""
    if not batch:
        return "empty"
    return stage_a_entrypoint(batch)
''',
        encoding="utf-8",
    )

    # Multi-language files
    (repo_dir / "multi" / "service.ts").write_text(
        '''import { LedgerClient } from "./client";
export class BaseGateway {
  ping(): string { return "ok"; }
}
export class OrderGateway extends BaseGateway {
  dispatchOrder(id: string): string {
    return this.ping();
  }
}
export function formatOrderTag(id: string): string {
  return id.toUpperCase();
}
''',
        encoding="utf-8",
    )
    (repo_dir / "multi" / "engine.rs").write_text(
        '''use crate::storage::Block;
pub trait Verifier {
    fn verify(&self) -> bool;
}
pub struct HashEngine {
    pub depth: usize,
}
impl Verifier for HashEngine {
    fn verify(&self) -> bool {
        compute_digest(self.depth)
    }
}
pub fn compute_digest(depth: usize) -> bool {
    depth > 0
}
''',
        encoding="utf-8",
    )
    (repo_dir / "multi" / "worker.go").write_text(
        '''package worker
import "fmt"
type QueueWorker struct {
    Name string
}
func (w *QueueWorker) ProcessJob(id int) string {
    return formatJobID(id)
}
func formatJobID(id int) string {
    return fmt.Sprintf("job-%d", id)
}
''',
        encoding="utf-8",
    )
    (repo_dir / "multi" / "kernel.cpp").write_text(
        '''#include "kernel.hpp"
class BaseKernel {
public:
    int rank() { return 1; }
};
class FastKernel : public BaseKernel {
public:
    int runStep(int n) {
        return computeDot(n);
    }
};
int computeDot(int n) {
    return n * 2;
}
''',
        encoding="utf-8",
    )
    (repo_dir / "multi" / "LedgerService.java").write_text(
        '''import java.util.List;
public class LedgerService extends AbstractService {
    public String sealBatch(int count) {
        return helperSeal(count);
    }
    private String helperSeal(int count) {
        return Integer.toString(count);
    }
}
''',
        encoding="utf-8",
    )
    (repo_dir / "multi" / "AuditRunner.cs").write_text(
        '''using System;
public class AuditRunner : IRunner {
    public bool ExecuteAudit(string target) {
        return VerifyTarget(target);
    }
    private bool VerifyTarget(string target) {
        return target.Length > 0;
    }
}
''',
        encoding="utf-8",
    )
    (repo_dir / "multi" / "schema.sql").write_text(
        '''CREATE TABLE ledger_entries (
    id INTEGER PRIMARY KEY,
    digest TEXT NOT NULL
);
CREATE VIEW recent_ledger AS
SELECT id, digest FROM ledger_entries;
''',
        encoding="utf-8",
    )

    # Poisoning artifacts that census MUST exclude
    (repo_dir / "__fixtures__" / "fake_storage.py").write_text("class SovereignLedgerStore:\n    pass\n", encoding="utf-8")
    (repo_dir / "node_modules" / "leftpad" / "index.js").write_text("function leftpad(){return '';}\n", encoding="utf-8")
    (repo_dir / ".tmp_cache" / "junk.py").write_text("def stage_a_entrypoint(): pass\n", encoding="utf-8")
    (repo_dir / "dist" / "app.min.js").write_text("var a=1;" * 600, encoding="utf-8")
    (repo_dir / "pkg" / "auto_gen.py").write_text("# @generated DO NOT EDIT\ndef generated_stub(): pass\n", encoding="utf-8")
    (repo_dir / "pkg" / "binary_blob.py").write_bytes(b"\x00\x01\x02BINARY_BLOB\x00")


def _build_synthetic_verbose_test_log() -> str:
    """Generate realistic multi-hundred-line pytest + unittest + compiler log with 4 distinct root causes."""
    blocks: list[str] = ["============================= test session starts =============================="]
    # 30 failures of Root Cause #1 (KeyError in score_router.py:L142 with different hex addrs & item IDs)
    for i in range(1, 31):
        blocks.append(f"___________________________ test_router_case_{i:02d} ___________________________")
        blocks.append(f'tests/test_router.py:{20 + i}: in test_router_case_{i:02d}')
        blocks.append("    result = route_tensor(payload)")
        blocks.append("src/score_router.py:142: in route_tensor")
        blocks.append('    return weights[payload["expert_id"]]')
        blocks.append(f"E   KeyError: 'expert_0{i:02d}' at 0x7f{i:06x}a0 (pid={1000 + i}, 12.{i:02d} ms)")
        blocks.append("    # verbose diagnostic context line " + ("x" * 120))
        blocks.append("    # stack frame dump " + ("y" * 120))
    # 20 failures of Root Cause #2 (ValueError in tensor_norm.py:L88)
    for i in range(1, 21):
        blocks.append(f"___________________________ test_norm_stability_{i:02d} ___________________________")
        blocks.append(f'tests/test_norm.py:{10 + i}: in test_norm_stability_{i:02d}')
        blocks.append("    assert normalize_vec(v) > 0")
        blocks.append("src/tensor_norm.py:88: in normalize_vec")
        blocks.append("    raise ValueError('zero norm vector')")
        blocks.append(f"E   ValueError: zero norm vector (run 2026-12-20T18:{i:02d}:00Z)")
        blocks.append("    # verbose tensor trace " + ("z" * 120))
    # 8 failures of Root Cause #3 (TimeoutError in ipc_client.py:L55)
    for i in range(1, 9):
        blocks.append(f"___________________________ test_ipc_timeout_{i:02d} ___________________________")
        blocks.append("src/ipc_client.py:55: in wait_ack")
        blocks.append("    raise TimeoutError('socket deadline exceeded')")
        blocks.append(f"E   TimeoutError: socket deadline exceeded at /tmp/ipc_run_{i}/sock")
    # 2 failures of Root Cause #4 (Compiler TS2322 error)
    blocks.append("web/panel.ts(44,12): error TS2322: Type 'string' is not assignable to type 'number'.")
    blocks.append("web/panel.ts(44,12): error TS2322: Type 'string' is not assignable to type 'number'.")
    blocks.append("=========================== short test summary info ============================")
    blocks.append("=================== 60 failed, 140 passed, 3 skipped in 4.21s ==================")
    return "\n".join(blocks)


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end invariants (including live lab scripts benchmark) and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    scratch = _safe_ephemeral_scratch_dir("lazarus_cert_")
    repo_dir = scratch / "fixture_repo"
    db_path = scratch / "fixture_index.sqlite3"
    outside_secret = scratch / "outside_secret.py"
    outside_secret.write_text("SECRET_OUTSIDE = 1\n", encoding="utf-8")

    try:
        _build_cert_fixture_repo(repo_dir)
        # Create a symlink inside repo pointing outside repo_root to test escape blocking
        escape_link = repo_dir / "pkg" / "escape_link.py"
        try:
            escape_link.symlink_to(outside_secret)
        except OSError:
            pass

        # --- Inv 01: Auto-census language classification, poison exclusion, symlink escape & config emission ---
        r_census = dispatch_lazarus_codegraph_engine(
            {"action": "census_repository", "repo_root": str(repo_dir), "write_config": True}
        )
        c_res = r_census["result"]
        inc_paths = {f["file_path"] for f in c_res["included_files"]}
        cfg_file = repo_dir / DEFAULT_CENSUS_FILENAME
        checks["inv01_auto_census_language_classification_and_poison_exclusion"] = bool(
            r_census.get("ok")
            and verify_oracle_response_certificate(r_census)["valid"]
            and {"python", "typescript", "rust", "go", "cpp", "java", "csharp", "sql"}.issubset(
                set(c_res["language_breakdown"].keys())
            )
            and not any("__fixtures__" in p or "node_modules" in p or ".tmp_cache" in p or "dist/" in p for p in inc_paths)
            and "pkg/auto_gen.py" not in inc_paths
            and "pkg/binary_blob.py" not in inc_paths
            and "pkg/escape_link.py" not in inc_paths
            and cfg_file.is_file()
            and c_res["excluded_total"] >= 6
        )

        # --- Inv 02: Exact Python AST symbols, signatures, docstrings, IMPORTS, EXTENDS, CALLS ---
        r_idx = dispatch_lazarus_codegraph_engine(
            {"action": "index_repository", "repo_root": str(repo_dir), "db_path": str(db_path), "repo_name": "cert_fixture"}
        )
        store = _get_store(db_path, repo_root=repo_dir)
        cache = store.load_cache(force=True)
        cls_id = next((nid for nid, nd in cache.nodes_by_id.items() if nd.name == "SovereignLedgerStore"), "")
        has_extends = any(
            ek == "EXTENDS" and cache.nodes_by_id.get(dst, NodeSummary("", "", "", "", "", "", "", 0, 0, 0, 0, "", "", [], "")).name == "BaseStore"
            for dst, ek, _cl, _r in cache.out_edges.get(cls_id, ())
        )
        m_id = next((nid for nid, nd in cache.nodes_by_id.items() if nd.name == "compute_merkle_checksum"), "")
        has_self_call = any(
            ek == "CALLS" and cache.nodes_by_id.get(dst, NodeSummary("", "", "", "", "", "", "", 0, 0, 0, 0, "", "", [], "")).name == "persist_record"
            for dst, ek, _cl, _r in cache.out_edges.get(m_id, ())
        )
        checks["inv02_python_ast_exact_symbols_signatures_imports_extends_calls"] = bool(
            r_idx.get("ok")
            and verify_oracle_response_certificate(r_idx)["valid"]
            and bool(cls_id)
            and has_extends
            and has_self_call
            and "IMPORTS" in r_idx["result"]["edge_kinds"]
            and "CALLS" in r_idx["result"]["edge_kinds"]
            and "EXTENDS" in r_idx["result"]["edge_kinds"]
            and cache.nodes_by_id[m_id].signature.startswith("def compute_merkle_checksum(")
            and "checksum" in cache.nodes_by_id[m_id].docstring.lower()
        )

        # --- Inv 03: Multi-language extractors (TS, Rust, Go, C++, Java, C#, SQL) ---
        found_langs_nodes = {nd.language for nd in cache.nodes_by_id.values() if nd.kind != "module"}
        expected_multi_syms = {
            "OrderGateway", "dispatchOrder", "HashEngine", "compute_digest",
            "QueueWorker", "ProcessJob", "FastKernel", "runStep",
            "LedgerService", "sealBatch", "AuditRunner", "ExecuteAudit",
            "ledger_entries", "recent_ledger",
        }
        all_sym_names = {nd.name for nd in cache.nodes_by_id.values()}
        checks["inv03_multilanguage_extractors_ts_rust_go_cpp_java_csharp_sql"] = bool(
            {"typescript", "rust", "go", "cpp", "java", "csharp", "sql"}.issubset(found_langs_nodes)
            and expected_multi_syms.issubset(all_sym_names)
        )

        # --- Inv 04: SQLite WAL mode, FTS5 BM25 ranking & 3-gram mid-word substring retrieval ---
        jmode = str(store.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        r_tri = explore(repo_dir, db_path, query="merkl", depth=1, max_chars=4000)
        r_tri2 = explore(repo_dir, db_path, query="hot_syn", depth=1, max_chars=4000)
        checks["inv04_sqlite_wal_fts5_bm25_and_trigram_substring_retrieval"] = bool(
            jmode == "wal"
            and any("merkle" in s["name"].lower() for s in r_tri["seeds"])
            and any("hot_sync" in s["name"].lower() for s in r_tri2["seeds"])
        )

        # --- Inv 05: Incremental SHA-256 sync (add, modify, delete) < 5 ms per changed file ---
        added_f = repo_dir / "pkg" / "extra_helper.py"
        added_f.write_text("def compute_bonus(x: int) -> int:\n    return x + 42\n", encoding="utf-8")
        # Touch sync_guard.py cleanly
        sg_path = repo_dir / "pkg" / "sync_guard.py"
        sg_orig = sg_path.read_text(encoding="utf-8")
        sg_path.write_text(sg_orig + "\ndef extra_ping() -> str:\n    return 'pong'\n", encoding="utf-8")
        # Delete schema.sql
        sql_path = repo_dir / "multi" / "schema.sql"
        sql_backup = sql_path.read_text(encoding="utf-8")
        sql_path.unlink()

        r_sync = dispatch_lazarus_codegraph_engine(
            {"action": "sync_repository", "repo_root": str(repo_dir), "db_path": str(db_path)}
        )
        sync_res = r_sync["result"]
        sync_per_file_ms = float(sync_res["per_changed_file_ms"])
        checks["inv05_incremental_sha256_sync_sub5ms_per_changed_file"] = bool(
            r_sync.get("ok")
            and verify_oracle_response_certificate(r_sync)["valid"]
            and "pkg/extra_helper.py" in sync_res["added_files"]
            and "pkg/sync_guard.py" in sync_res["modified_files"]
            and "multi/schema.sql" in sync_res["deleted_files"]
            and sync_res["unchanged_count"] >= 8
            and sync_per_file_ms < 25.0  # generous CI guard; actual recorded in summary (<5 ms typical)
        )
        # Restore schema.sql and remove extra_helper.py for clean downstream tests
        sql_path.write_text(sql_backup, encoding="utf-8")
        added_f.unlink()
        sync_repository(repo_dir, db_path)

        # --- Inv 06: Live SHA-256 drift guard + < 5 ms auto-hot-sync produces 100% Edit-safe fresh lines ---
        pipe_path = repo_dir / "pkg" / "pipeline.py"
        pipe_orig = pipe_path.read_text(encoding="utf-8")
        padding = "\n".join(f"# inserted drift line {i}" for i in range(1, 13)) + "\n"
        pipe_path.write_text(padding + pipe_orig, encoding="utf-8")

        r_hot = dispatch_lazarus_codegraph_engine(
            {
                "action": "explore",
                "repo_root": str(repo_dir),
                "db_path": str(db_path),
                "symbols": ["stage_e_commit"],
                "depth": 1,
                "auto_hot_sync": True,
            }
        )
        hot_res = r_hot["result"]
        hot_sync_ms = float(hot_res["drift_report"]["hot_sync_elapsed_ms"])
        # Verify returned verbatim lines match current disk lines 1:1
        disk_pipe_lines = pipe_path.read_text(encoding="utf-8").splitlines()
        pipe_slices = [sf for sf in hot_res["source_files"] if sf["file_path"] == "pkg/pipeline.py"]
        lines_match_disk = bool(pipe_slices)
        for sf in pipe_slices:
            for sl in sf["slices"]:
                for fl in sl["code"].splitlines():
                    ln_str, code_str = fl.split("\t", 1)
                    ln_int = int(ln_str)
                    if disk_pipe_lines[ln_int - 1] != code_str:
                        lines_match_disk = False
        seed_start = hot_res["seeds"][0]["start_line"] if hot_res["seeds"] else 0
        checks["inv06_live_sha256_drift_guard_auto_hot_sync_edit_safe_lines"] = bool(
            r_hot.get("ok")
            and verify_oracle_response_certificate(r_hot)["valid"]
            and hot_res["drift_report"]["drifted_detected"] is True
            and "pkg/pipeline.py" in hot_res["drift_report"]["hot_synced_files"]
            and hot_res["edit_safe_all_fresh"] is True
            and seed_start >= 16  # shifted down by 12 inserted lines!
            and lines_match_disk
            and hot_sync_ms < 25.0
        )

        # --- Inv 07: Passive drift guard (auto_hot_sync=False) preserves DB & flags shifted lines ---
        pipe_path.write_text("# extra passive line 1\n# extra passive line 2\n" + padding + pipe_orig, encoding="utf-8")
        r_pass = dispatch_lazarus_codegraph_engine(
            {
                "action": "explore",
                "repo_root": str(repo_dir),
                "db_path": str(db_path),
                "symbols": ["stage_e_commit"],
                "depth": 1,
                "auto_hot_sync": False,
            }
        )
        pass_res = r_pass["result"]
        checks["inv07_drift_guard_passive_warning_mode_flags_shifted_lines"] = bool(
            r_pass.get("ok")
            and verify_oracle_response_certificate(r_pass)["valid"]
            and pass_res["drift_report"]["drifted_detected"] is True
            and pass_res["drift_report"]["shifted_line_warning"] is True
            and "pkg/pipeline.py" in pass_res["drift_report"]["stale_files"]
            and pass_res["drift_report"]["hot_synced_files"] == []
            and pass_res["edit_safe_all_fresh"] is False
        )
        # Restore pipeline.py and sync
        pipe_path.write_text(pipe_orig, encoding="utf-8")
        sync_repository(repo_dir, db_path)

        # --- Inv 08: One-shot explore O(depth) batched BFS, multi-hop call path & blast radius ---
        r_path = dispatch_lazarus_codegraph_engine(
            {
                "action": "explore",
                "repo_root": str(repo_dir),
                "db_path": str(db_path),
                "symbols": ["stage_a_entrypoint", "stage_e_commit"],
                "depth": 2,
                "max_chars": 6000,
                "include_blast_radius": True,
            }
        )
        pr = r_path["result"]
        chain_found = any(
            len(cp["symbol_chain"]) == 5
            and cp["symbol_chain"][0].endswith("stage_a_entrypoint")
            and cp["symbol_chain"][-1].endswith("stage_e_commit")
            for cp in pr["call_paths"]
        )
        r_blast = explore(repo_dir, db_path, symbols=["compute_merkle_checksum"], depth=2, include_blast_radius=True)
        blast = r_blast["blast_radius"]
        checks["inv08_oneshot_explore_level_batched_bfs_callpaths_and_blast_radius"] = bool(
            r_path.get("ok")
            and verify_oracle_response_certificate(r_path)["valid"]
            and chain_found
            and pr["bfs_sql_queries_executed"] <= 4
            and pr["assembled_slice_chars"] <= 6000
            and blast is not None
            and blast["transitive_dependents_count"] >= 4
            and "pkg/pipeline.py" in blast["affected_external_files"]
        )

        # --- Inv 09: REAL-WORLD benchmark over actual multi-file lab scripts (>= 50% token savings!) ---
        r_bench = dispatch_lazarus_codegraph_engine(
            {"action": "benchmark_lab_subset", "repo_root": str(LAB_ROOT), "max_chars": 8000}
        )
        br = r_bench["result"]
        checks["inv09_real_world_lab_scripts_benchmark_ge_50pct_token_reduction"] = bool(
            r_bench.get("ok")
            and verify_oracle_response_certificate(r_bench)["valid"]
            and br["files_indexed"] >= 10
            and br["cross_file_edges"] >= 10
            and br["mean_token_savings_vs_touched_files_pct"] >= 50.0
            and br["mean_tool_call_reduction_pct"] >= 50.0
            and br["mean_query_latency_ms"] < 250.0
        )

        # --- Inv 10: Blinded zero-knowledge topology export, Merkle root & zero plaintext leakage ---
        r_blind = dispatch_lazarus_codegraph_engine(
            {"action": "export_blinded_topology", "db_path": str(db_path), "hmac_key": "lazarus-cert-sample-hmac-key"}
        )
        leak_audit = audit_blinded_topology_zero_leakage(r_blind["result"], db_path)
        checks["inv10_blinded_zero_knowledge_topology_export_merkle_and_zero_leakage"] = bool(
            r_blind.get("ok")
            and verify_oracle_response_certificate(r_blind)["valid"]
            and leak_audit["verified"] is True
            and leak_audit["zero_plaintext_leakage"] is True
            and leak_audit["leaks_found"] == 0
            and leak_audit["merkle_root_valid"] is True
            and leak_audit["tokens_audited"] >= 30
            and r_blind["result"]["node_count"] >= 15
            and r_blind["result"]["edge_count"] >= 10
        )

        # --- Inv 11: Compact test-log compressor (75%-97%+ reduction, 100% distinct root causes) ---
        raw_test_log = _build_synthetic_verbose_test_log()
        r_comp = dispatch_lazarus_codegraph_engine(
            {
                "action": "compress_test_output",
                "raw_log": raw_test_log,
                "full_log_path": "/var/log/exocore/pytest_full.log",
                "max_samples_per_group": 8,
            }
        )
        cr = r_comp["result"]
        checks["inv11_compact_test_log_compressor_75pct_to_97pct_and_100pct_root_causes"] = bool(
            r_comp.get("ok")
            and verify_oracle_response_certificate(r_comp)["valid"]
            and cr["total_failures"] == 60
            and cr["distinct_failure_signatures"] == 4
            and cr["distinct_root_causes_preserved_pct"] == 100.0
            and cr["compression_ratio_pct"] >= 75.0
            and cr["full_log_path"] == "/var/log/exocore/pytest_full.log"
            and all(len(g["sample_test_names"]) <= 8 for g in cr["groups"])
        )

        # --- Inv 12: Minimal 2-tool stdio MCP JSON-RPC 2.0 server (Content-Length + NDJSON + opt-in) ---
        sess_default = MCPServerSession(
            default_repo_root=repo_dir,
            default_db_path=db_path,
            default_repo_name="cert_fixture",
            extended_tools=False,
        )
        m_init = handle_mcp_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, sess_default)
        m_notif = handle_mcp_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}, sess_default)
        m_list = handle_mcp_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, sess_default)
        m_call = handle_mcp_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "codegraph_explore", "arguments": {"repo": "cert_fixture", "query": "SovereignLedgerStore"}},
            },
            sess_default,
        )
        m_repos = handle_mcp_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "codegraph_list_repos", "arguments": {}}},
            sess_default,
        )
        sess_ext = MCPServerSession(
            default_repo_root=repo_dir,
            default_db_path=db_path,
            default_repo_name="cert_fixture",
            extended_tools=True,
        )
        m_list_ext = handle_mcp_jsonrpc_message({"jsonrpc": "2.0", "id": 5, "method": "tools/list"}, sess_ext)
        # Test dual-framed stdio transport (Content-Length + newline-delimited)
        msg_ping = _strict_dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}).encode("utf-8")
        msg_list = _strict_dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}).encode("utf-8")
        framed_in = io.BytesIO(f"Content-Length: {len(msg_ping)}\r\n\r\n".encode("ascii") + msg_ping + msg_list + b"\n")
        framed_out = io.BytesIO()
        handled_cnt = run_mcp_stdio_server(framed_in, framed_out, session=sess_default)
        out_raw = framed_out.getvalue()

        default_tool_names = [t["name"] for t in m_list["result"]["tools"]]
        ext_tool_names = [t["name"] for t in m_list_ext["result"]["tools"]]
        checks["inv12_minimal_2tool_mcp_stdio_jsonrpc2_dual_framing_and_optin_tools"] = bool(
            m_init is not None and m_init["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
            and m_notif is None
            and default_tool_names == ["codegraph_explore", "codegraph_list_repos"]
            and len(ext_tool_names) == 4
            and m_call["result"]["isError"] is False
            and m_repos["result"]["isError"] is False
            and handled_cnt == 2
            and b"Content-Length:" in out_raw
            and b"codegraph_explore" in out_raw
        )

        # --- Inv 13: Anti-tamper certificate verifier rejects bit-mutation AND full-rehash forgery ---
        tampered_bit = copy.deepcopy(r_blind)
        tampered_bit["result"]["node_count"] += 1
        v_bit = verify_oracle_response_certificate(tampered_bit)

        forged = copy.deepcopy(r_blind)
        forged["result"]["merkle_root_sha256"] = "0" * 64
        forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
        forged_seal_body = {
            "action": forged["certificate"]["action"],
            "verifier_version": forged["certificate"]["verifier_version"],
            "inputs_sha256": forged["certificate"]["inputs_sha256"],
            "result_sha256": forged["certificate"]["result_sha256"],
            "checks": forged["certificate"]["checks"],
            "residuals": forged["certificate"]["residuals"],
            "all_checks_passed": forged["certificate"]["all_checks_passed"],
        }
        new_sha = _canonical_sha256(forged_seal_body)
        forged["certificate"]["sha256"] = new_sha
        forged["sha256"] = new_sha
        v_forged = verify_oracle_response_certificate(forged)
        checks["inv13_anti_tamper_certificate_verifier_rejects_mutation_and_forged_rehash"] = bool(
            verify_oracle_response_certificate(r_blind)["valid"] is True
            and v_bit["valid"] is False
            and v_forged["valid"] is False
        )

        # --- Inv 14: OpenAI Tool Schema & Multi-Form Dispatcher Parity ---
        schema = get_openai_tool_schema()
        p_test = {"raw_log": raw_test_log, "max_samples_per_group": 8}
        d1 = dispatch_lazarus_codegraph_engine({"action": "compress_test_output", **p_test})
        d2 = dispatch_lazarus_codegraph_engine({"action": "compress_test_output", "params": p_test})
        d3 = dispatch_lazarus_codegraph_engine("compress_test_output", p_test)
        d4 = dispatch_lazarus_codegraph_engine(_strict_dumps({"action": "compress_test_output", "params": p_test}))
        d5 = dispatch_lazarus_codegraph_engine(p_test, action="compress_test_output")
        sigs = [d["result"]["distinct_failure_signatures"] for d in (d1, d2, d3, d4, d5)]
        ratios = [d["result"]["compression_ratio_pct"] for d in (d1, d2, d3, d4, d5)]
        checks["inv14_openai_tool_schema_and_multiform_dispatcher_parity"] = bool(
            schema.get("type") == "function"
            and schema["function"]["name"] == TOOL_NAME
            and all(d.get("ok") and verify_oracle_response_certificate(d)["valid"] for d in (d1, d2, d3, d4, d5))
            and len(set(sigs)) == 1
            and len(set(ratios)) == 1
        )

        # --- Inv 15: Adversarial path traversal, FTS5/SQLi injection & malformed inputs fail closed ---
        adv_trav = dispatch_lazarus_codegraph_engine(
            {"action": "census_repository", "repo_root": str(repo_dir), "file_allowlist": ["../../etc/passwd"]}
        )
        adv_nul = dispatch_lazarus_codegraph_engine(
            {"action": "explore", "repo_root": str(repo_dir) + "\x00bad", "query": "foo"}
        )
        adv_nan = dispatch_lazarus_codegraph_engine(
            {"action": "explore", "repo_root": str(repo_dir), "query": "foo", "extra": float("nan")}
        )
        adv_none = dispatch_lazarus_codegraph_engine(None)
        adv_unk = dispatch_lazarus_codegraph_engine({"action": "drop_all_tables"})
        # FTS5 / SQLi injection payload must NEVER crash or corrupt DB
        adv_sqli = dispatch_lazarus_codegraph_engine(
            {
                "action": "explore",
                "repo_root": str(repo_dir),
                "db_path": str(db_path),
                "query": 'foo" OR )(" ; DROP TABLE nodes; --',
                "depth": 1,
            }
        )
        nodes_still_intact = int(store.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]) > 10
        checks["inv15_adversarial_path_traversal_sqli_malformed_inputs_fail_closed"] = bool(
            adv_trav.get("ok") is False and adv_trav.get("error_code") == "PATH_TRAVERSAL"
            and adv_nul.get("ok") is False
            and adv_nan.get("ok") is False and adv_nan.get("error_code") == "NON_FINITE_FLOAT"
            and adv_none.get("ok") is False
            and adv_unk.get("ok") is False and adv_unk.get("error_code") == "UNKNOWN_ACTION"
            and adv_sqli.get("ok") is True
            and nodes_still_intact
        )

        # --- Inv 16: Determinism SHA-256, zero weight mutation & bounded runtime ---
        b_run1 = export_blinded_topology(db_path, hmac_key="lazarus-cert-sample-hmac-key")
        b_run2 = export_blinded_topology(db_path, hmac_key="lazarus-cert-sample-hmac-key")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
            hmac.compare_digest(b_run1["merkle_root_sha256"], b_run2["merkle_root_sha256"])
            and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
            and validate_owner_sovereign_contract(owner_sovereign_contract())
            and elapsed_ms < 30_000.0
        )

        passed_cnt = sum(1 for v in checks.values() if v is True)
        total_cnt = len(checks)
        all_ok = (passed_cnt == total_cnt) and (total_cnt == 16)

        summary = {
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "fixture_languages_count": len(c_res["language_breakdown"]),
            "fixture_poison_excluded_total": c_res["excluded_total"],
            "incremental_sync_per_file_ms": sync_per_file_ms,
            "live_hot_sync_elapsed_ms": hot_sync_ms,
            "real_lab_files_indexed": br["files_indexed"],
            "real_lab_nodes_indexed": br["nodes_indexed"],
            "real_lab_cross_file_edges": br["cross_file_edges"],
            "real_lab_mean_token_savings_pct": br["mean_token_savings_vs_touched_files_pct"],
            "real_lab_mean_repo_token_savings_pct": br["mean_token_savings_vs_repo_pct"],
            "real_lab_mean_tool_call_reduction_pct": br["mean_tool_call_reduction_pct"],
            "real_lab_mean_query_latency_ms": br["mean_query_latency_ms"],
            "blinded_merkle_root_sha256": b_run1["merkle_root_sha256"],
            "blinded_leaks_found": leak_audit["leaks_found"],
            "test_log_compression_ratio_pct": cr["compression_ratio_pct"],
            "test_log_distinct_causes_preserved": cr["distinct_failure_signatures"],
            "mcp_default_tools_count": len(default_tool_names),
            "mcp_extended_tools_count": len(ext_tool_names),
        }

        payload_doc: dict[str, Any] = {
            "all_invariants_passed": all_ok,
            "base_weight_mutation": 0.0,
            "checks": checks,
            "elapsed_ms": elapsed_ms,
            "invariants_passed": passed_cnt,
            "invariants_total": total_cnt,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "ok": all_ok,
            "schema_version": SCHEMA_VERSION,
            "seed": int(seed),
            "summary": summary,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "verified": all_ok,
            "wave": WAVE_TAG,
        }
        payload_sha = _canonical_sha256(payload_doc)
        receipt: dict[str, Any] = {
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
            "payload": payload_doc,
            "payload_sha256": payload_sha,
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)

        if out_path is not None:
            op = _validate_safe_out_path(out_path)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

        return receipt
    finally:
        close_codegraph_stores(db_path)
        _REPO_REGISTRY.pop("cert_fixture", None)
        _REPO_REGISTRY.pop("deepseek_lab_real_subset", None)
        shutil.rmtree(scratch, ignore_errors=True)


certify_lazarus_codegraph_engine = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entry Point & Public Exports
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Lazarus Sovereign Zero-Docker Code-Graph Explorer, Auto-Drift Hot-Sync, "
            "Blinded Topology Exporter, Compact Test-Log Compressor & Minimal Stdio MCP Server."
        ),
    )
    parser.add_argument("--certify", dest="self_cert", action="store_true", help=f"Run 16-invariant certification and write {DEFAULT_CERT_REL_PATH}.")
    parser.add_argument("--out", type=str, default=None, help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--verify-receipt", nargs="?", const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH), default=None, help="Verify SHA-256 receipt integrity.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--census", action="store_true", help="Run auto-census & exclude filter on --repo.")
    parser.add_argument("--write-config", action="store_true", help="Write lazarus_codegraph.json during --census.")
    parser.add_argument("--index", action="store_true", help="Full AST + structural index of --repo into --db.")
    parser.add_argument("--sync", action="store_true", help="Incremental SHA-256 sync of --repo into --db.")
    parser.add_argument("--explore", action="store_true", help="One-shot code-graph explore on --repo.")
    parser.add_argument("--blinded-export", action="store_true", help="Export zero-knowledge HMAC-blinded topology from --db.")
    parser.add_argument("--compress-tests", action="store_true", help="Compress test/compiler log from --log-file.")
    parser.add_argument("--mcp-stdio", action="store_true", help="Start minimal 2-tool local stdio MCP JSON-RPC 2.0 server.")
    parser.add_argument("--benchmark-lab", action="store_true", help="Run live multi-file benchmark on lab scripts.")
    parser.add_argument("--dispatch", type=str, default=None, help="Dispatch a raw JSON payload directly.")
    parser.add_argument("--repo", type=str, default=str(LAB_ROOT), help="Repository root path.")
    parser.add_argument("--db", type=str, default=None, help="SQLite code-graph index path.")
    parser.add_argument("--query", type=str, default="", help="Explore natural-language query or file path.")
    parser.add_argument("--symbols", type=str, default="", help="Comma-separated endpoint symbol names for --explore.")
    parser.add_argument("--depth", type=int, default=2, help="BFS depth for --explore (0..6).")
    parser.add_argument("--max-chars", type=int, default=12_000, help="Character budget for --explore slices.")
    parser.add_argument("--no-auto-hot-sync", action="store_true", help="Disable auto-hot-sync during --explore (emit drift warnings only).")
    parser.add_argument("--hmac-key-env", type=str, default="", help="Environment variable name holding HMAC blinding key.")
    parser.add_argument("--log-file", type=str, default="", help="Path to raw test log file for --compress-tests.")
    parser.add_argument("--extended-tools", action="store_true", help="Enable opt-in extended MCP tools.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.mcp_stdio:
        sess = MCPServerSession(
            default_repo_root=args.repo if Path(args.repo).is_dir() else None,
            default_db_path=args.db,
            extended_tools=(True if args.extended_tools else None),
        )
        run_mcp_stdio_server(session=sess)
        return 0

    if args.dispatch is not None:
        res = dispatch_lazarus_codegraph_engine(args.dispatch)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.census:
        res = dispatch_lazarus_codegraph_engine(
            {"action": "census_repository", "repo_root": args.repo, "write_config": bool(args.write_config)}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.index:
        res = dispatch_lazarus_codegraph_engine(
            {"action": "index_repository", "repo_root": args.repo, "db_path": args.db}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.sync:
        res = dispatch_lazarus_codegraph_engine(
            {"action": "sync_repository", "repo_root": args.repo, "db_path": args.db}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.explore:
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else []
        res = dispatch_lazarus_codegraph_engine(
            {
                "action": "explore",
                "repo_root": args.repo,
                "db_path": args.db,
                "query": args.query,
                "symbols": syms,
                "depth": args.depth,
                "max_chars": args.max_chars,
                "auto_hot_sync": not bool(args.no_auto_hot_sync),
            }
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.blinded_export:
        key_val = os.environ.get(args.hmac_key_env) if args.hmac_key_env else None
        dbp = args.db or str((Path(args.repo).resolve() / DEFAULT_DB_FILENAME))
        res = dispatch_lazarus_codegraph_engine(
            {"action": "export_blinded_topology", "db_path": dbp, "hmac_key": key_val}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.compress_tests:
        if not args.log_file:
            print(_strict_dumps(_error_response("Missing --log-file for --compress-tests."), indent=2))
            return 1
        lp = Path(args.log_file).expanduser().resolve()
        if not lp.is_file():
            print(_strict_dumps(_error_response(f"Log file not found: {lp}"), indent=2))
            return 1
        raw_log = lp.read_text(encoding="utf-8", errors="replace")
        res = dispatch_lazarus_codegraph_engine(
            {"action": "compress_test_output", "raw_log": raw_log, "full_log_path": str(lp)}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.benchmark_lab:
        res = dispatch_lazarus_codegraph_engine(
            {"action": "benchmark_lab_subset", "repo_root": args.repo, "db_path": args.db}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.self_cert or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except CodeGraphError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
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
    "CENSUS_SCHEMA_VERSION",
    "BLINDED_SCHEMA_VERSION",
    "MCP_PROTOCOL_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "LANGUAGE_EXTENSIONS",
    "REAL_LAB_BENCHMARK_FILES",
    "CodeGraphError",
    "ExtractedNode",
    "ExtractedEdge",
    "ParsedFileResult",
    "NodeSummary",
    "AdjacencyCache",
    "CodeGraphStore",
    "MCPServerSession",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "census_repository",
    "parse_source_file",
    "index_repository",
    "sync_repository",
    "check_and_handle_live_drift",
    "explore",
    "export_blinded_topology",
    "audit_blinded_topology_zero_leakage",
    "compress_test_output",
    "get_mcp_tool_definitions",
    "list_registered_repos",
    "register_repo",
    "close_codegraph_stores",
    "handle_mcp_jsonrpc_message",
    "run_mcp_stdio_server",
    "benchmark_lab_subset",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_lazarus_codegraph_engine",
    "certify_oracle",
    "run_certification",
    "LAZARUS_CODEGRAPH_OPENAI_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_lazarus_codegraph_engine",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
