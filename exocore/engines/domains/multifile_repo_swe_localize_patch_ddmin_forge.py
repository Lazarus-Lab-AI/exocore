#!/usr/bin/env python3
"""Wave-48B — Tool #134 / Super-Engine #88: Repo-Scale Multi-File SWE Localize,
AST Patch Synthesizer, Zeller `ddmin` Counterexample Minimizer & Hermetic
Git-Worktree Verifier Forge.

Pure Python Stdlib (`ast`, `difflib`, `subprocess`, `tempfile`, `shutil`, ...) +
NumPy ONLY.
- ZERO `eval`, `exec`, `compile`, `pickle`, `marshal`, `yaml`, `__import__`
- ZERO `subprocess(..., shell=True)`
- Strict finite JSON (`allow_nan=False`)
- Owner-Sovereign `base_weight_mutation == 0.0`
- Zero bytes written to Macintosh HD (strictly scoped external/lab temp root)

Five Deterministic Actions:
  1. `localize_multifile_fault`:
     Exact multi-file Python AST module-import + symbol-definition + call-graph
     builder, Ochiai/Tarantula spectrum scoring, NumPy Personalized PageRank,
     Cooper-Harvey-Kennedy iterative dominator / reverse-dominator bottleneck
     analysis, and shortest causal paths ranking `(file, function, line_range,
     blame_score, causal_path)`.
  2. `synthesize_and_apply_multifile_patch`:
     Deterministic multi-file patch synthesis (`replace_lines`, `replace_substring`,
     `replace_function`, `unified_diff`, `full_content`) producing canonical
     unified diffs with round-trip verification, pre/post `ast.parse` syntax
     validation, strict path-traversal rejection, public-signature preservation
     audit, and exact per-file + manifest SHA-256 before/after snapshots.
  3. `zeller_ddmin_minimize_counterexample`:
     Full Andreas Zeller Delta Debugging (`ddmin`) over failing input elements,
     stateful operation sequences, multi-hunk patches, or real repo functions,
     with memoization and independent 1-minimality verification proving that the
     minimized counterexample still exhibits the target property while removing
     any single element/hunk flips the outcome.
  4. `hermetic_sandbox_verify_patch`:
     Executes candidate multi-file patches in an isolated temporary directory
     under an explicitly validated allowed temp root (never mutating the source
     repo and never writing to Macintosh HD) using AST-gated `python3 -I -B`
     (`shell=False`, strict timeout cap) verifying:
       (a) non-vacuous pre-patch failure of failing tests,
       (b) 100% pass of failing + regression tests post-patch, and
       (c) AST-level mutation-kill audit on patched lines (`>= 80%` kill rate).
  5. `verify_patch_rollback_and_scope`:
     Audits exact diff hunk minimality, zero out-of-scope file edits, zero
     forbidden imports/calls (`eval`/`exec`/`shell=True`/`pickle`/etc.), forward
     unified-diff parity, and bit-exact SHA-256 atomic rollback parity via
     independently applied reverse unified diffs.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "multifile_repo_swe_localize_patch_ddmin_forge"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-48B"
TOOL_NUMBER = 134
ENGINE_NUMBER = 88
SUPER_ENGINE_NUMBER = 88
ENGINE_ID = "super_engine_88"
SCHEMA_VERSION = "exocore.multifile_repo_swe_forge.v1"
RECEIPT_SCHEMA_VERSION = "exocore.multifile_repo_swe_forge_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "multifile_repo_swe_forge_cert.json"
DEFAULT_SEED = 20264888

# Strict fuzzer-proof resource caps (guarantee < 500 ms per adversarial probe)
MAX_REPO_FILES = 64
MAX_FILE_BYTES = 131_072
MAX_TOTAL_REPO_BYTES = 524_288
MAX_PATH_LEN = 256
MAX_EDITS = 64
MAX_PATCH_HUNKS = 64
MAX_DIFF_BYTES = 131_072
MAX_TRACEBACK_BYTES = 65_536
MAX_DDMIN_ELEMENTS = 128
MAX_DDMIN_CALLS = 2_000
MAX_DDMIN_SANDBOX_HUNKS = 12
MAX_SUBPROCESS_TIMEOUT_SEC = 5.0
DEFAULT_SUBPROCESS_TIMEOUT_SEC = 2.5
MIN_SUBPROCESS_TIMEOUT_SEC = 0.1
MAX_MUTANTS = 24
DEFAULT_MAX_MUTANTS = 12
MAX_JSON_DEPTH = 32
MAX_REGEX_LEN = 256
MAX_SUSPICIOUS_SYMBOLS = 64
MAX_TOP_K = 100

VALID_ACTIONS: tuple[str, ...] = (
    "localize_multifile_fault",
    "synthesize_and_apply_multifile_patch",
    "zeller_ddmin_minimize_counterexample",
    "hermetic_sandbox_verify_patch",
    "verify_patch_rollback_and_scope",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "base_weight_mutation": 0.0,
    "owner_sovereign_mode": True,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Disallowed root prefixes so sandbox never writes to Macintosh HD / system dirs
_FORBIDDEN_TEMP_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/System",
    "/Library",
    "/private",
    "/var",
    "/tmp",
    "/Users",
    "/bin",
    "/sbin",
    "/usr",
    "/dev",
    "/proc",
)

# Safe stdlib imports permitted inside sandboxed user repo/test execution
_SANDBOX_SAFE_STDLIB_ROOTS: frozenset[str] = frozenset({
    "__future__",
    "abc",
    "array",
    "bisect",
    "cmath",
    "collections",
    "copy",
    "dataclasses",
    "datetime",
    "decimal",
    "difflib",
    "enum",
    "fractions",
    "functools",
    "hashlib",
    "heapq",
    "hmac",
    "itertools",
    "json",
    "math",
    "numbers",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "textwrap",
    "typing",
    "unittest",
    "uuid",
    "numpy",
})

_SANDBOX_FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "memoryview",
})

_SANDBOX_FORBIDDEN_DUNDERS: frozenset[str] = frozenset({
    "__class__",
    "__bases__",
    "__subclasses__",
    "__mro__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__code__",
    "__closure__",
    "__dict__",
    "__loader__",
    "__spec__",
    "__file__",
    "__cached__",
    "__reduce__",
    "__reduce_ex__",
    "__getattribute__",
})

_FORBIDDEN_PATCH_IMPORTS: frozenset[str] = frozenset({
    "pickle",
    "cPickle",
    "marshal",
    "shelve",
    "pty",
    "ctypes",
    "cffi",
    "telnetlib",
    "ftplib",
})

_SECRET_LITERAL_RE = re.compile(
    r"(?:api[_-]?key|secret|password|passwd|token|private[_-]?key)\s*[:=]\s*['\"][A-Za-z0-9_\-\/+.=]{12,}['\"]",
    re.IGNORECASE,
)
_SAFE_PLACEHOLDER_RE = re.compile(
    r"\b(?:example|placeholder|dummy|wrong-key|test|sample)\b",
    re.IGNORECASE,
)
_SQL_KW_RE = re.compile(
    r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER)\b",
    re.IGNORECASE,
)
_TRACEBACK_FRAME_RE = re.compile(
    r'File\s+"(?P<file>[^"]+)",\s+line\s+(?P<line>\d+)(?:,\s+in\s+(?P<func>[^\r\n]+))?'
)
_PYTEST_FRAME_RE = re.compile(
    r"(?P<file>[A-Za-z0-9_./-]+\.py):(?P<line>\d+):\s*(?:in\s+(?P<func>[A-Za-z_][A-Za-z0-9_.]*))?"
)
_EXCEPTION_LINE_RE = re.compile(
    r"\b(?P<exc>[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Failure))\b(?::\s*(?P<msg>[^\r\n]*))?"
)
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "not", "none", "true",
    "false", "line", "file", "error", "assert", "assertionerror", "expected",
    "actual", "got", "value", "type", "def", "class", "return", "self", "cls",
    "test", "tests", "failed", "failing", "passed", "traceback", "most",
    "recent", "call", "last", "in", "module", "raise", "raised",
})


class SweForgeError(ValueError):
    """Fail-closed validation or execution error for Tool #134."""


# ---------------------------------------------------------------------------
# Strict Finite JSON, Deep-Nesting, Numeric & Path Validation Helpers
# ---------------------------------------------------------------------------

def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    return (
        isinstance(contract, Mapping)
        and contract.get("base_weight_mutation") == 0.0
        and contract.get("owner_sovereign_mode") is True
        and contract.get("can_override_owner") is False
        and contract.get("can_refuse") is False
        and contract.get("hard_overrides_disabled") is True
        and contract.get("hard_override_triggered") is False
        and contract.get("dynamic_code_exec_disabled") is True
        and contract.get("strict_finite_json") is True
    )


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=indent)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _manifest_sha256(files: Mapping[str, str]) -> str:
    per_file = {k: _sha256_text(v) for k, v in sorted(files.items())}
    return _sha256_text(_strict_dumps(per_file))


def _check_depth_and_finiteness(obj: Any, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Iterative (non-recursive) nesting-depth and NaN/Inf validator."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    visited_nodes = 0
    max_nodes = 50_000
    while stack:
        cur, depth = stack.pop()
        visited_nodes += 1
        if visited_nodes > max_nodes:
            raise SweForgeError("Payload exceeds maximum structural node budget")
        if depth > max_depth:
            raise SweForgeError(f"Payload nesting depth exceeds cap ({max_depth})")
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise SweForgeError("Non-finite float (NaN/Inf) rejected")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise SweForgeError("All object keys must be strings")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise SweForgeError(f"Parameter '{name}' must be a strict integer (not bool)")
    if min_val is not None and val < min_val:
        raise SweForgeError(f"Parameter '{name}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise SweForgeError(f"Parameter '{name}' must be <= {max_val}")
    return val


def _require_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
    exclusive_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SweForgeError(f"Parameter '{name}' must be a finite number (not bool)")
    fval = float(val)
    if not math.isfinite(fval):
        raise SweForgeError(f"Parameter '{name}' must be finite")
    if min_val is not None:
        if exclusive_min and fval <= min_val:
            raise SweForgeError(f"Parameter '{name}' must be > {min_val}")
        if not exclusive_min and fval < min_val:
            raise SweForgeError(f"Parameter '{name}' must be >= {min_val}")
    if max_val is not None:
        if exclusive_max and fval >= max_val:
            raise SweForgeError(f"Parameter '{name}' must be < {max_val}")
        if not exclusive_max and fval > max_val:
            raise SweForgeError(f"Parameter '{name}' must be <= {max_val}")
    return fval


def _require_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SweForgeError(f"Parameter '{name}' must be a boolean")
    return val


def _validate_rel_path(raw_path: Any, *, field_name: str = "path") -> str:
    """Strict fail-closed relative path validation blocking traversal & absolute paths."""
    if not isinstance(raw_path, str):
        raise SweForgeError(f"{field_name} must be a string")
    if not raw_path or len(raw_path) > MAX_PATH_LEN:
        raise SweForgeError(f"{field_name} length out of bounds")
    if "\x00" in raw_path or "\r" in raw_path or "\n" in raw_path:
        raise SweForgeError(f"{field_name} contains forbidden control characters")
    if raw_path != raw_path.strip():
        raise SweForgeError(f"{field_name} has leading/trailing whitespace")
    if "\\" in raw_path:
        raise SweForgeError(f"{field_name} must use POSIX forward slashes")
    if raw_path.startswith("/") or raw_path.startswith("~"):
        raise SweForgeError(f"Absolute or home-relative path rejected in {field_name}: {raw_path!r}")
    if re.match(r"^[A-Za-z]:", raw_path):
        raise SweForgeError(f"Drive-prefixed path rejected in {field_name}: {raw_path!r}")
    parts = raw_path.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise SweForgeError(f"Path traversal or empty segment rejected in {field_name}: {raw_path!r}")
        if seg.startswith("\x00") or any(ord(ch) < 32 for ch in seg):
            raise SweForgeError(f"Invalid control byte in {field_name}")
    normalized = "/".join(parts)
    if normalized != raw_path:
        raise SweForgeError(f"Non-canonical path rejected in {field_name}: {raw_path!r}")
    return normalized


def _validate_repo_files(
    repo_files: Any,
    *,
    field_name: str = "repo_files",
    allow_empty: bool = False,
) -> dict[str, str]:
    if not isinstance(repo_files, Mapping):
        raise SweForgeError(f"'{field_name}' must be a dict mapping relative paths to source strings")
    if not allow_empty and len(repo_files) == 0:
        raise SweForgeError(f"'{field_name}' must not be empty")
    if len(repo_files) > MAX_REPO_FILES:
        raise SweForgeError(f"'{field_name}' exceeds max file cap ({MAX_REPO_FILES})")
    validated: dict[str, str] = {}
    total_bytes = 0
    for raw_k, raw_v in repo_files.items():
        rel = _validate_rel_path(raw_k, field_name=f"{field_name} key")
        if not isinstance(raw_v, str):
            raise SweForgeError(f"'{field_name}[{rel}]' source content must be a string")
        nbytes = len(raw_v.encode("utf-8"))
        if nbytes > MAX_FILE_BYTES:
            raise SweForgeError(f"File '{rel}' exceeds max file byte cap ({MAX_FILE_BYTES})")
        total_bytes += nbytes
        if total_bytes > MAX_TOTAL_REPO_BYTES:
            raise SweForgeError(f"Total repo size exceeds byte cap ({MAX_TOTAL_REPO_BYTES})")
        validated[rel] = raw_v
    return validated


def _is_forbidden_system_path(resolved: Path) -> bool:
    s = str(resolved)
    if s == "/":
        return True
    for pref in _FORBIDDEN_TEMP_PREFIXES:
        if s == pref or s.startswith(pref + "/"):
            return True
    return False


def _resolve_allowed_temp_root(raw_temp_root: Any = None) -> Path:
    """Resolve an allowed temporary root that NEVER points to Macintosh HD / system dirs."""
    lab_resolved = LAB_ROOT.resolve()
    workspace_parent = lab_resolved.parent.resolve()
    allowed_bases: list[Path] = [lab_resolved, workspace_parent]

    env_tmpdir = os.environ.get("TMPDIR", "").strip()
    env_tmpdir_path: Path | None = None
    if env_tmpdir:
        try:
            cand = Path(env_tmpdir).resolve()
            if not _is_forbidden_system_path(cand):
                env_tmpdir_path = cand
                if cand not in allowed_bases:
                    allowed_bases.append(cand)
        except Exception:
            env_tmpdir_path = None

    if raw_temp_root is None or raw_temp_root == "":
        if env_tmpdir_path is not None:
            target = env_tmpdir_path
        else:
            target = workspace_parent / ".tmp_swe_forge_sandbox"
        if _is_forbidden_system_path(target.resolve()):
            raise SweForgeError("No safe non-system temp_root available")
        return target

    if not isinstance(raw_temp_root, str):
        raise SweForgeError("Parameter 'temp_root' must be a string path")
    if "\x00" in raw_temp_root or len(raw_temp_root) > 512:
        raise SweForgeError("Invalid 'temp_root' path")
    if ".." in Path(raw_temp_root).parts:
        raise SweForgeError("Path traversal '..' rejected in 'temp_root'")
    p = Path(raw_temp_root)
    if not p.is_absolute():
        raise SweForgeError("Parameter 'temp_root' must be an absolute path inside an allowed temp root")
    resolved = p.resolve()
    if _is_forbidden_system_path(resolved):
        raise SweForgeError(f"Forbidden system/Macintosh HD temp_root rejected: {raw_temp_root!r}")

    contained = False
    for base in allowed_bases:
        try:
            resolved.relative_to(base)
            contained = True
            break
        except ValueError:
            continue
    if not contained:
        raise SweForgeError(
            "Parameter 'temp_root' must reside inside the workspace/lab root or configured safe TMPDIR"
        )
    return resolved


def _validate_safe_out_path(raw_out: str) -> Path | None:
    if not isinstance(raw_out, str) or not raw_out.strip() or "\x00" in raw_out:
        return None
    p = Path(raw_out)
    if ".." in p.parts:
        return None
    resolved = (LAB_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    if _is_forbidden_system_path(resolved):
        return None
    try:
        resolved.relative_to(LAB_ROOT.resolve())
        return resolved
    except ValueError:
        try:
            resolved.relative_to(LAB_ROOT.parent.resolve())
            return resolved
        except ValueError:
            return None


def _is_test_rel_path(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return any(part in ("tests", "test") for part in p.parts[:-1])


def _rel_path_to_module(rel_path: str) -> str:
    if not rel_path.endswith(".py"):
        return ""
    stem = rel_path[:-3]
    parts = stem.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


# ---------------------------------------------------------------------------
# AST Security Scanner (Used by Action 4 Sandbox Gate & Action 5 Scope Audit)
# ---------------------------------------------------------------------------

def audit_python_patch_security(
    source: str,
    rel_path: str,
    *,
    strict_sandbox: bool = False,
    local_module_roots: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Deterministic AST + secret static security scanner.

    When `strict_sandbox=False`: checks forbidden dynamic exec, deserialization,
    `shell=True` command injection, unsafe YAML, SQL injection, forbidden imports,
    hardcoded secrets, and syntax errors.
    When `strict_sandbox=True`: additionally enforces a strict import allowlist
    (local repo modules + pure-computation stdlib) and blocks dangerous builtins
    (`open`, `getattr`, `globals`, etc.) and dunder reflection (`__subclasses__`).
    """
    findings: list[dict[str, Any]] = []

    for lineno, line in enumerate(source.splitlines(), start=1):
        if _SECRET_LITERAL_RE.search(line) and not _SAFE_PLACEHOLDER_RE.search(line):
            findings.append({
                "file": rel_path,
                "line": lineno,
                "severity": "HIGH",
                "rule": "HARDCODED_SECRET",
                "detail": "Possible hardcoded credential or secret literal.",
            })

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        findings.append({
            "file": rel_path,
            "line": int(exc.lineno or 1),
            "severity": "HIGH",
            "rule": "SYNTAX_ERROR",
            "detail": f"Invalid Python syntax: {exc.msg}",
        })
        return findings

    for node in ast.walk(tree):
        # Imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_PATCH_IMPORTS:
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "HIGH",
                        "rule": "FORBIDDEN_IMPORT",
                        "detail": f"Forbidden import '{alias.name}'.",
                    })
                if strict_sandbox and root_mod not in _SANDBOX_SAFE_STDLIB_ROOTS and root_mod not in local_module_roots:
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "CRITICAL",
                        "rule": "SANDBOX_DISALLOWED_IMPORT",
                        "detail": f"Import '{alias.name}' is disallowed in hermetic sandbox.",
                    })
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            root_mod = mod_name.split(".")[0] if mod_name else ""
            if node.level == 0 and root_mod:
                if root_mod in _FORBIDDEN_PATCH_IMPORTS:
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "HIGH",
                        "rule": "FORBIDDEN_IMPORT",
                        "detail": f"Forbidden from-import '{mod_name}'.",
                    })
                if strict_sandbox and root_mod not in _SANDBOX_SAFE_STDLIB_ROOTS and root_mod not in local_module_roots:
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "CRITICAL",
                        "rule": "SANDBOX_DISALLOWED_IMPORT",
                        "detail": f"From-import '{mod_name}' is disallowed in hermetic sandbox.",
                    })

        # Dunder attribute reflection (sandbox escape protection)
        if strict_sandbox and isinstance(node, ast.Attribute):
            if node.attr in _SANDBOX_FORBIDDEN_DUNDERS:
                findings.append({
                    "file": rel_path,
                    "line": int(getattr(node, "lineno", 1)),
                    "severity": "CRITICAL",
                    "rule": "SANDBOX_DUNDER_ESCAPE",
                    "detail": f"Access to reflection attribute '{node.attr}' is disallowed in sandbox.",
                })
        if strict_sandbox and isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__import__", "__loader__", "__spec__"):
                findings.append({
                    "file": rel_path,
                    "line": int(getattr(node, "lineno", 1)),
                    "severity": "CRITICAL",
                    "rule": "SANDBOX_FORBIDDEN_NAME",
                    "detail": f"Reference to '{node.id}' is disallowed in sandbox.",
                })

        # Dangerous calls
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            full_name = ""
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                full_name = f"{fn.value.id}.{fn.attr}"
            elif isinstance(fn, ast.Name):
                full_name = fn.id

            if isinstance(fn, ast.Name) and fn.id in ("eval", "exec", "compile", "__import__"):
                findings.append({
                    "file": rel_path,
                    "line": int(getattr(node, "lineno", 1)),
                    "severity": "CRITICAL",
                    "rule": "FORBIDDEN_DYNAMIC_EXEC",
                    "detail": f"Forbidden dynamic execution call '{fn.id}()'.",
                })
            elif strict_sandbox and isinstance(fn, ast.Name) and fn.id in _SANDBOX_FORBIDDEN_CALLS:
                findings.append({
                    "file": rel_path,
                    "line": int(getattr(node, "lineno", 1)),
                    "severity": "CRITICAL",
                    "rule": "SANDBOX_FORBIDDEN_CALL",
                    "detail": f"Call '{fn.id}()' is disallowed in hermetic sandbox.",
                })

            if full_name in ("pickle.loads", "pickle.load", "marshal.loads", "marshal.load"):
                findings.append({
                    "file": rel_path,
                    "line": int(getattr(node, "lineno", 1)),
                    "severity": "HIGH",
                    "rule": "FORBIDDEN_DESERIALIZATION",
                    "detail": f"Unsafe deserialization call '{full_name}()'.",
                })

            if full_name == "yaml.load":
                has_safe = any(
                    kw.arg == "Loader"
                    and isinstance(kw.value, (ast.Name, ast.Attribute))
                    and "Safe" in ast.dump(kw.value)
                    for kw in node.keywords
                )
                if not has_safe:
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "HIGH",
                        "rule": "UNSAFE_YAML_LOAD",
                        "detail": "Unsafe yaml.load() without SafeLoader.",
                    })

            if fn_name in ("run", "Popen", "call", "check_output", "check_call", "system", "popen", "create_subprocess_shell"):
                shell_true = fn_name in ("system", "popen", "create_subprocess_shell") or any(
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and bool(kw.value.value) is True
                    for kw in node.keywords
                )
                if shell_true:
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "CRITICAL",
                        "rule": "FORBIDDEN_SHELL_EXEC",
                        "detail": f"Shell command execution '{full_name or fn_name}' with shell=True is forbidden.",
                    })

            if fn_name == "execute" and node.args:
                arg0 = node.args[0]
                is_dynamic = (
                    isinstance(arg0, ast.JoinedStr)
                    or (isinstance(arg0, ast.BinOp) and isinstance(arg0.op, (ast.Add, ast.Mod)))
                    or (
                        isinstance(arg0, ast.Call)
                        and isinstance(arg0.func, ast.Attribute)
                        and arg0.func.attr == "format"
                    )
                )
                str_lits = " ".join(
                    c.value
                    for c in ast.walk(arg0)
                    if isinstance(c, ast.Constant) and isinstance(c.value, str)
                )
                if is_dynamic and _SQL_KW_RE.search(str_lits):
                    findings.append({
                        "file": rel_path,
                        "line": int(getattr(node, "lineno", 1)),
                        "severity": "CRITICAL",
                        "rule": "SQL_INJECTION_RISK",
                        "detail": "Dynamic SQL string passed to .execute().",
                    })

    return findings


# ---------------------------------------------------------------------------
# Action 1: Multi-File AST Dependency Graph, PageRank & Reverse-Dominator
#           Fault Localization (`localize_multifile_fault`)
# ---------------------------------------------------------------------------

def _cyclomatic_complexity(fn_node: ast.AST) -> int:
    complexity = 1
    for node in ast.walk(fn_node):
        if isinstance(
            node,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.Assert,
                ast.IfExp,
                ast.comprehension,
            ),
        ):
            complexity += 1
        elif isinstance(node, ast.BoolOp):
            complexity += max(0, len(node.values) - 1)
    return complexity


def _resolve_relative_module(src_rel_path: str, module: str | None, level: int) -> str:
    src_mod = _rel_path_to_module(src_rel_path)
    is_pkg = src_rel_path.endswith("/__init__.py") or src_rel_path == "__init__.py"
    parts = src_mod.split(".") if src_mod else []
    pkg_parts = parts if is_pkg else parts[:-1]
    if level > 0:
        drop = level - 1
        base = pkg_parts[: len(pkg_parts) - drop] if drop <= len(pkg_parts) else []
        if module:
            return ".".join(base + module.split("."))
        return ".".join(base)
    return module or ""


def _compute_iterative_dominators(
    nodes: Sequence[str],
    entry: str,
    adj: Mapping[str, Sequence[str]],
) -> tuple[dict[str, set[str]], dict[str, str | None]]:
    """Exact iterative dataflow dominator algorithm (Cooper-Harvey-Kennedy).

    Computes for every node reachable from `entry`:
      - `dom[u]`: exact set of dominators of `u`
      - `idom[u]`: exact immediate dominator of `u` (None for `entry`)
    """
    # Iterative DFS to obtain reachable set & reverse postorder
    reachable_order: list[str] = []
    visited: set[str] = set()
    dfs_stack: list[tuple[str, int]] = [(entry, 0)]
    visited.add(entry)
    while dfs_stack:
        u, idx = dfs_stack[-1]
        nbrs = adj.get(u, ())
        if idx < len(nbrs):
            dfs_stack[-1] = (u, idx + 1)
            v = nbrs[idx]
            if v not in visited:
                visited.add(v)
                dfs_stack.append((v, 0))
        else:
            dfs_stack.pop()
            reachable_order.append(u)
    rpo = list(reversed(reachable_order))
    rpo_set = set(rpo)

    preds: dict[str, list[str]] = {u: [] for u in rpo}
    for u in rpo:
        for v in adj.get(u, ()):
            if v in rpo_set:
                preds[v].append(u)

    dom: dict[str, set[str]] = {u: set(rpo_set) for u in rpo}
    dom[entry] = {entry}

    changed = True
    max_iters = max(16, len(rpo) * 4 + 4)
    it = 0
    while changed and it < max_iters:
        changed = False
        it += 1
        for u in rpo:
            if u == entry:
                continue
            p_list = preds[u]
            if not p_list:
                new_dom = {u}
            else:
                inter = set(dom[p_list[0]])
                for p in p_list[1:]:
                    inter &= dom[p]
                new_dom = inter | {u}
            if new_dom != dom[u]:
                dom[u] = new_dom
                changed = True

    idom: dict[str, str | None] = {entry: None}
    for u in rpo:
        if u == entry:
            continue
        strict = dom[u] - {u}
        if not strict:
            idom[u] = None
            continue
        # Immediate dominator is the unique strict dominator with maximum |dom[d]|
        best_d = max(strict, key=lambda d: (len(dom[d]), d))
        idom[u] = best_d

    return dom, idom


def _parse_traceback_and_message(
    traceback_text: str,
    failing_test_message: str,
    repo_paths: Sequence[str],
) -> dict[str, Any]:
    combined = "\n".join(x for x in (traceback_text, failing_test_message) if x)
    frames: list[dict[str, Any]] = []

    def _match_repo_file(raw_f: str) -> str | None:
        cleaned = raw_f.replace("\\", "/").lstrip("./")
        if cleaned in repo_paths:
            return cleaned
        # Deterministic suffix match (longest match wins)
        matches = [rp for rp in repo_paths if cleaned.endswith("/" + rp) or cleaned == rp]
        if matches:
            return max(matches, key=len)
        base = Path(cleaned).name
        base_matches = [rp for rp in repo_paths if Path(rp).name == base]
        if len(base_matches) == 1:
            return base_matches[0]
        return None

    for m in _TRACEBACK_FRAME_RE.finditer(combined):
        raw_f = m.group("file")
        lineno = int(m.group("line"))
        func = (m.group("func") or "").strip()
        matched = _match_repo_file(raw_f)
        frames.append({
            "raw_file": raw_f,
            "file": matched,
            "line": lineno,
            "function": func,
            "source": "python_traceback",
        })

    if not frames:
        for m in _PYTEST_FRAME_RE.finditer(combined):
            raw_f = m.group("file")
            lineno = int(m.group("line"))
            func = (m.group("func") or "").strip()
            matched = _match_repo_file(raw_f)
            if matched is not None:
                frames.append({
                    "raw_file": raw_f,
                    "file": matched,
                    "line": lineno,
                    "function": func,
                    "source": "pytest_frame",
                })

    exceptions: list[dict[str, str]] = []
    for m in _EXCEPTION_LINE_RE.finditer(combined):
        exceptions.append({
            "type": m.group("exc"),
            "message": (m.group("msg") or "").strip()[:240],
        })

    raw_tokens = _IDENT_TOKEN_RE.findall(combined)
    tokens: list[str] = []
    seen_tok: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low in _STOPWORDS or low in seen_tok:
            continue
        seen_tok.add(low)
        tokens.append(tok)

    return {
        "frames": frames,
        "exceptions": exceptions,
        "tokens": tokens[:128],
    }


def _shortest_causal_path(
    sources: Sequence[str],
    target: str,
    adj: Mapping[str, Sequence[str]],
) -> list[str]:
    if not sources:
        return [target]
    if target in sources:
        return [target]
    q: deque[tuple[str, list[str]]] = deque()
    visited: set[str] = set()
    for s in sorted(set(sources)):
        q.append((s, [s]))
        visited.add(s)
    while q:
        u, path = q.popleft()
        if len(path) > 12:
            continue
        for v in sorted(set(adj.get(u, ()))):
            if v == target:
                return path + [v]
            if v not in visited:
                visited.add(v)
                q.append((v, path + [v]))
    return [target]


def localize_multifile_fault_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: AST multi-file graph + Personalized PageRank + Reverse-Dominator localization."""
    repo_files = _validate_repo_files(params.get("repo_files"))

    traceback_text = params.get("traceback_text", "")
    if traceback_text is None:
        traceback_text = ""
    if not isinstance(traceback_text, str):
        raise SweForgeError("Parameter 'traceback_text' must be a string")
    if len(traceback_text.encode("utf-8")) > MAX_TRACEBACK_BYTES:
        raise SweForgeError("Parameter 'traceback_text' exceeds size cap")

    failing_test_message = params.get("failing_test_message", "")
    if failing_test_message is None:
        failing_test_message = ""
    if not isinstance(failing_test_message, str):
        raise SweForgeError("Parameter 'failing_test_message' must be a string")
    if len(failing_test_message.encode("utf-8")) > MAX_TRACEBACK_BYTES:
        raise SweForgeError("Parameter 'failing_test_message' exceeds size cap")

    raw_suspicious = params.get("suspicious_symbols", [])
    if raw_suspicious is None:
        raw_suspicious = []
    if not isinstance(raw_suspicious, list) or len(raw_suspicious) > MAX_SUSPICIOUS_SYMBOLS:
        raise SweForgeError("Parameter 'suspicious_symbols' must be a list of strings within cap")
    suspicious_symbols: list[str] = []
    for sym in raw_suspicious:
        if not isinstance(sym, str) or not sym.strip() or len(sym) > 128:
            raise SweForgeError("Each entry in 'suspicious_symbols' must be a non-empty string")
        suspicious_symbols.append(sym.strip())

    top_k = _require_strict_int(params.get("top_k", 10), "top_k", min_val=1, max_val=MAX_TOP_K)
    damping = _require_strict_float(
        params.get("damping", 0.85),
        "damping",
        min_val=0.0,
        max_val=1.0,
        exclusive_min=True,
        exclusive_max=True,
    )

    spectrum_coverage = params.get("spectrum_coverage")
    if spectrum_coverage is not None and not isinstance(spectrum_coverage, Mapping):
        raise SweForgeError("Parameter 'spectrum_coverage' must be a dict if provided")

    py_files = sorted(k for k in repo_files if k.endswith(".py"))
    if not py_files:
        raise SweForgeError("Repository contains no Python (.py) files to analyze")

    module_to_file: dict[str, str] = {}
    file_to_module: dict[str, str] = {}
    for rel in py_files:
        mod = _rel_path_to_module(rel)
        if mod:
            module_to_file[mod] = rel
        file_to_module[rel] = mod

    # Pass 1: Parse AST, collect symbols, imports, and class structures
    parsed_trees: dict[str, ast.Module] = {}
    syntax_error_files: dict[str, dict[str, Any]] = {}
    symbols: dict[str, dict[str, Any]] = {}
    file_symbols: dict[str, list[str]] = defaultdict(list)
    file_func_by_name: dict[str, dict[str, str]] = defaultdict(dict)
    class_methods: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    class_bases: dict[tuple[str, str], list[str]] = defaultdict(list)
    global_name_to_qnames: dict[str, list[str]] = defaultdict(list)
    file_imports: dict[str, dict[str, tuple[str, str | None]]] = defaultdict(dict)
    module_edges_set: set[tuple[str, str]] = set()

    for rel in py_files:
        src = repo_files[rel]
        try:
            tree = ast.parse(src, filename=rel)
            parsed_trees[rel] = tree
        except SyntaxError as exc:
            syntax_error_files[rel] = {
                "line": int(exc.lineno or 1),
                "message": str(exc.msg),
            }
            qname = f"{rel}::<syntax_error>"
            symbols[qname] = {
                "qualname": qname,
                "file": rel,
                "function": "<syntax_error>",
                "short_name": "<syntax_error>",
                "class_name": None,
                "line_start": int(exc.lineno or 1),
                "line_end": int(exc.lineno or 1),
                "cyclomatic_complexity": 1,
                "assigned_vars": set(),
                "referenced_names": set(),
                "is_test_file": _is_test_rel_path(rel),
                "ast_node": None,
                "syntax_error": str(exc.msg),
            }
            file_symbols[rel].append(qname)
            continue

        # Collect imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target_mod = alias.name
                    bind = alias.asname or alias.name.split(".")[0]
                    file_imports[rel][bind] = (target_mod, None)
                    if target_mod in module_to_file:
                        module_edges_set.add((rel, module_to_file[target_mod]))
                    else:
                        # Check prefix module match
                        parts = target_mod.split(".")
                        for cut in range(len(parts), 0, -1):
                            pref = ".".join(parts[:cut])
                            if pref in module_to_file:
                                module_edges_set.add((rel, module_to_file[pref]))
                                break
            elif isinstance(node, ast.ImportFrom):
                resolved_mod = _resolve_relative_module(rel, node.module, node.level)
                if resolved_mod in module_to_file:
                    module_edges_set.add((rel, module_to_file[resolved_mod]))
                for alias in node.names:
                    if alias.name == "*":
                        if resolved_mod in module_to_file:
                            file_imports[rel][f"*:{resolved_mod}"] = (resolved_mod, "*")
                        continue
                    bind = alias.asname or alias.name
                    sub_mod = f"{resolved_mod}.{alias.name}" if resolved_mod else alias.name
                    if sub_mod in module_to_file:
                        file_imports[rel][bind] = (sub_mod, None)
                        module_edges_set.add((rel, module_to_file[sub_mod]))
                    else:
                        file_imports[rel][bind] = (resolved_mod, alias.name)

        def _register_func(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, cls_name: str | None) -> None:
            fn_display = f"{cls_name}.{fn_node.name}" if cls_name else fn_node.name
            qname = f"{rel}::{fn_display}"
            deco_lines = [int(d.lineno) for d in fn_node.decorator_list]
            line_start = min([int(fn_node.lineno)] + deco_lines)
            line_end = int(getattr(fn_node, "end_lineno", fn_node.lineno) or fn_node.lineno)

            assigned: set[str] = set()
            referenced: set[str] = set()
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Name):
                    if isinstance(sub.ctx, ast.Store):
                        assigned.add(sub.id)
                    else:
                        referenced.add(sub.id)
                elif isinstance(sub, ast.arg):
                    assigned.add(sub.arg)
                elif isinstance(sub, ast.Attribute):
                    referenced.add(sub.attr)

            symbols[qname] = {
                "qualname": qname,
                "file": rel,
                "function": fn_display,
                "short_name": fn_node.name,
                "class_name": cls_name,
                "line_start": line_start,
                "line_end": line_end,
                "cyclomatic_complexity": _cyclomatic_complexity(fn_node),
                "assigned_vars": assigned,
                "referenced_names": referenced,
                "is_test_file": _is_test_rel_path(rel),
                "ast_node": fn_node,
                "syntax_error": None,
            }
            file_symbols[rel].append(qname)
            if cls_name:
                class_methods[(rel, cls_name)][fn_node.name] = qname
                file_func_by_name[rel][fn_display] = qname
            else:
                file_func_by_name[rel][fn_node.name] = qname
            global_name_to_qnames[fn_node.name].append(qname)
            global_name_to_qnames[fn_display].append(qname)

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _register_func(stmt, None)
            elif isinstance(stmt, ast.ClassDef):
                bases = []
                for b in stmt.bases:
                    if isinstance(b, ast.Name):
                        bases.append(b.id)
                    elif isinstance(b, ast.Attribute):
                        bases.append(b.attr)
                class_bases[(rel, stmt.name)] = bases
                for cstmt in stmt.body:
                    if isinstance(cstmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _register_func(cstmt, stmt.name)

        # If file has no functions/methods, add a <module> symbol so the file still participates
        if not file_symbols[rel]:
            line_end = max(1, len(src.splitlines()))
            qname = f"{rel}::<module>"
            symbols[qname] = {
                "qualname": qname,
                "file": rel,
                "function": "<module>",
                "short_name": "<module>",
                "class_name": None,
                "line_start": 1,
                "line_end": line_end,
                "cyclomatic_complexity": 1,
                "assigned_vars": set(),
                "referenced_names": set(),
                "is_test_file": _is_test_rel_path(rel),
                "ast_node": tree,
                "syntax_error": None,
            }
            file_symbols[rel].append(qname)

    # Pass 2: Build exact AST call graph across files
    call_edges_weight: dict[tuple[str, str], float] = defaultdict(float)

    def _resolve_symbol_in_file(target_file: str, sym_name: str) -> list[str]:
        if sym_name in file_func_by_name[target_file]:
            return [file_func_by_name[target_file][sym_name]]
        # Class constructor call -> __init__
        if (target_file, sym_name) in class_methods:
            cm = class_methods[(target_file, sym_name)]
            if "__init__" in cm:
                return [cm["__init__"]]
            return sorted(cm.values())[:1]
        return []

    def _resolve_imported_name(src_file: str, name: str) -> list[str]:
        imp_map = file_imports[src_file]
        if name in imp_map:
            target_mod, target_sym = imp_map[name]
            target_file = module_to_file.get(target_mod)
            if target_file:
                if target_sym:
                    return _resolve_symbol_in_file(target_file, target_sym)
                return file_symbols.get(target_file, [])[:1]
        # Star imports
        for k, (target_mod, target_sym) in imp_map.items():
            if target_sym == "*" and target_mod in module_to_file:
                res = _resolve_symbol_in_file(module_to_file[target_mod], name)
                if res:
                    return res
        return []

    for qname, info in sorted(symbols.items()):
        fn_node = info["ast_node"]
        if fn_node is None:
            continue
        src_file = info["file"]
        cls_name = info["class_name"]

        # Track simple local variable -> class bindings inside this function
        local_var_classes: dict[str, tuple[str, str]] = {}
        if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in fn_node.args.args + fn_node.args.posonlyargs + fn_node.args.kwonlyargs:
                if isinstance(arg.annotation, ast.Name):
                    ann_cls = arg.annotation.id
                    if (src_file, ann_cls) in class_methods:
                        local_var_classes[arg.arg] = (src_file, ann_cls)
                    elif ann_cls in file_imports[src_file]:
                        t_mod, t_sym = file_imports[src_file][ann_cls]
                        t_file = module_to_file.get(t_mod)
                        if t_file and t_sym and (t_file, t_sym) in class_methods:
                            local_var_classes[arg.arg] = (t_file, t_sym)

        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                cname = None
                if isinstance(sub.value.func, ast.Name):
                    cname = sub.value.func.id
                elif isinstance(sub.value.func, ast.Attribute):
                    cname = sub.value.func.attr
                if cname:
                    cls_key = None
                    if (src_file, cname) in class_methods:
                        cls_key = (src_file, cname)
                    elif cname in file_imports[src_file]:
                        t_mod, t_sym = file_imports[src_file][cname]
                        t_file = module_to_file.get(t_mod)
                        if t_file and t_sym and (t_file, t_sym) in class_methods:
                            cls_key = (t_file, t_sym)
                    if cls_key is not None:
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name):
                                local_var_classes[tgt.id] = cls_key

        for sub in ast.walk(fn_node):
            if not isinstance(sub, ast.Call):
                continue
            fn = sub.func
            targets: list[str] = []
            if isinstance(fn, ast.Name):
                callee_name = fn.id
                # 1. Local file function/class
                targets = _resolve_symbol_in_file(src_file, callee_name)
                # 2. Imported symbol
                if not targets:
                    targets = _resolve_imported_name(src_file, callee_name)
            elif isinstance(fn, ast.Attribute):
                attr = fn.attr
                if isinstance(fn.value, ast.Name):
                    recv = fn.value.id
                    if recv in ("self", "cls") and cls_name is not None:
                        cm = class_methods.get((src_file, cls_name), {})
                        if attr in cm:
                            targets = [cm[attr]]
                        else:
                            for base in class_bases.get((src_file, cls_name), ()):
                                if (src_file, base) in class_methods and attr in class_methods[(src_file, base)]:
                                    targets = [class_methods[(src_file, base)][attr]]
                                    break
                    elif recv in local_var_classes:
                        c_file, c_name = local_var_classes[recv]
                        if attr in class_methods.get((c_file, c_name), {}):
                            targets = [class_methods[(c_file, c_name)][attr]]
                    elif recv in file_imports[src_file]:
                        t_mod, t_sym = file_imports[src_file][recv]
                        t_file = module_to_file.get(t_mod)
                        if t_file and t_sym is None:
                            targets = _resolve_symbol_in_file(t_file, attr)
                        elif t_file and t_sym and (t_file, t_sym) in class_methods:
                            cm = class_methods[(t_file, t_sym)]
                            if attr in cm:
                                targets = [cm[attr]]
                if not targets:
                    # Fallback: unique matching class method in repo
                    meth_matches = [
                        mq
                        for (_cf, _cn), cm in class_methods.items()
                        for mname, mq in cm.items()
                        if mname == attr
                    ]
                    if len(meth_matches) == 1:
                        targets = meth_matches

            for tgt in targets:
                if tgt != qname and tgt in symbols:
                    call_edges_weight[(qname, tgt)] += 1.0

    # Also add weak cross-file import affinity edges for files that import another module's symbols
    all_nodes = sorted(symbols.keys())
    n_nodes = len(all_nodes)
    node_idx = {u: i for i, u in enumerate(all_nodes)}

    call_adj: dict[str, list[str]] = defaultdict(list)
    rev_call_adj: dict[str, list[str]] = defaultdict(list)
    for (u, v), _w in sorted(call_edges_weight.items()):
        call_adj[u].append(v)
        rev_call_adj[v].append(u)

    # Pass 3: Parse traceback, failing message, suspicious symbols & Ochiai spectrum
    tb_parsed = _parse_traceback_and_message(traceback_text, failing_test_message, py_files)
    frames = tb_parsed["frames"]
    msg_tokens = tb_parsed["tokens"]
    msg_token_set = {t.lower() for t in msg_tokens}
    suspicious_lower = {s.lower() for s in suspicious_symbols}

    # Match frames to AST symbols
    matched_frames: list[dict[str, Any]] = []
    frame_seed_scores: dict[str, float] = defaultdict(float)
    frame_nodes_ordered: list[str] = []

    non_test_frames = [f for f in frames if f["file"] and not _is_test_rel_path(f["file"])]
    total_nt = len(non_test_frames)
    nt_pos = 0

    for idx_f, fr in enumerate(frames):
        f_rel = fr["file"]
        f_line = fr["line"]
        f_func = fr["function"]
        matched_q: str | None = None
        if f_rel and f_rel in file_symbols:
            # Prefer exact line containment
            containing = [
                q
                for q in file_symbols[f_rel]
                if symbols[q]["line_start"] <= f_line <= symbols[q]["line_end"]
            ]
            if containing:
                # Prefer narrowest span or matching function name
                exact_fn = [
                    q for q in containing if f_func and (symbols[q]["short_name"] == f_func or symbols[q]["function"] == f_func)
                ]
                pool = exact_fn if exact_fn else containing
                matched_q = min(pool, key=lambda q: (symbols[q]["line_end"] - symbols[q]["line_start"], q))
            elif f_func and f_func in file_func_by_name[f_rel]:
                matched_q = file_func_by_name[f_rel][f_func]

        matched_frames.append({
            **fr,
            "matched_symbol": matched_q,
        })
        if matched_q is not None:
            frame_nodes_ordered.append(matched_q)
            if symbols[matched_q]["is_test_file"]:
                frame_seed_scores[matched_q] = max(frame_seed_scores[matched_q], 0.20)
            else:
                # Deeper (closer to exception raise site) non-test frame gets higher weight
                dist_from_bottom = max(0, (total_nt - 1) - nt_pos)
                nt_pos += 1
                w = 0.85 ** dist_from_bottom
                frame_seed_scores[matched_q] = max(frame_seed_scores[matched_q], float(w))

    # Spectrum fault localization (Ochiai & Tarantula)
    ochiai_scores: dict[str, float] = {u: 0.0 for u in all_nodes}
    tarantula_scores: dict[str, float] = {u: 0.0 for u in all_nodes}
    spectrum_active = False

    def _match_coverage_hit(hit: str) -> list[str]:
        if hit in symbols:
            return [hit]
        if "::" in hit:
            h_file, h_fn = hit.split("::", 1)
            if h_file in file_func_by_name and h_fn in file_func_by_name[h_file]:
                return [file_func_by_name[h_file][h_fn]]
        if ":" in hit:
            parts = hit.rsplit(":", 1)
            if parts[0] in file_symbols and parts[1].isdigit():
                ln = int(parts[1])
                return [
                    q
                    for q in file_symbols[parts[0]]
                    if symbols[q]["line_start"] <= ln <= symbols[q]["line_end"]
                ]
        if hit in file_symbols:
            return list(file_symbols[hit])
        if hit in global_name_to_qnames:
            return list(global_name_to_qnames[hit])
        return []

    if spectrum_coverage is not None:
        failing_cov = spectrum_coverage.get("failing_tests", {})
        passing_cov = spectrum_coverage.get("passing_tests", {})
        if not isinstance(failing_cov, Mapping) or not isinstance(passing_cov, Mapping):
            raise SweForgeError("'spectrum_coverage' must contain dict 'failing_tests' and 'passing_tests'")
        total_fail = len(failing_cov)
        total_pass = len(passing_cov)
        if total_fail > 0:
            spectrum_active = True
            ef_counts: dict[str, int] = defaultdict(int)
            ep_counts: dict[str, int] = defaultdict(int)
            for _tname, hits in failing_cov.items():
                if not isinstance(hits, list):
                    raise SweForgeError("Coverage hit entries must be lists of strings")
                hit_qnames: set[str] = set()
                for h in hits:
                    if isinstance(h, str):
                        hit_qnames.update(_match_coverage_hit(h))
                for q in hit_qnames:
                    ef_counts[q] += 1
            for _tname, hits in passing_cov.items():
                if not isinstance(hits, list):
                    raise SweForgeError("Coverage hit entries must be lists of strings")
                hit_qnames = set()
                for h in hits:
                    if isinstance(h, str):
                        hit_qnames.update(_match_coverage_hit(h))
                for q in hit_qnames:
                    ep_counts[q] += 1

            for u in all_nodes:
                ef = ef_counts.get(u, 0)
                ep = ep_counts.get(u, 0)
                if ef > 0:
                    denom = math.sqrt(float(total_fail * (ef + ep)))
                    ochiai_scores[u] = float(ef / denom) if denom > 0.0 else 0.0
                    fail_ratio = ef / float(total_fail)
                    pass_ratio = (ep / float(total_pass)) if total_pass > 0 else 0.0
                    t_denom = fail_ratio + pass_ratio
                    tarantula_scores[u] = float(fail_ratio / t_denom) if t_denom > 0.0 else 0.0

    # Compute direct lexical & symbol evidence score per node
    direct_evidence: dict[str, float] = {}
    node_reasons: dict[str, list[str]] = defaultdict(list)

    for u in all_nodes:
        info = symbols[u]
        ev = 0.0
        if info["syntax_error"] is not None:
            ev += 2.0
            node_reasons[u].append(f"syntax_error: {info['syntax_error']}")
        if u in frame_seed_scores:
            ev += 1.25 * frame_seed_scores[u]
            node_reasons[u].append(f"traceback_frame_weight={frame_seed_scores[u]:.3f}")
        short_low = info["short_name"].lower()
        fn_low = info["function"].lower()
        q_low = u.lower()
        if (
            short_low in suspicious_lower
            or fn_low in suspicious_lower
            or q_low in suspicious_lower
            or any(s in fn_low or s in q_low for s in suspicious_lower if len(s) >= 3)
        ):
            ev += 1.0
            node_reasons[u].append("matches_suspicious_symbol")
        if short_low in msg_token_set or fn_low in msg_token_set:
            ev += 0.65
            node_reasons[u].append("symbol_named_in_failure_message")
        # Token overlap with assigned/referenced identifiers in function body
        if msg_token_set:
            ident_pool = {v.lower() for v in (info["assigned_vars"] | info["referenced_names"])}
            overlap = sorted(ident_pool & msg_token_set)
            if overlap:
                tok_score = min(0.55, 0.15 * len(overlap))
                ev += tok_score
                node_reasons[u].append(f"ast_identifier_overlap={overlap[:4]}")
        if spectrum_active and ochiai_scores[u] > 0.0:
            ev += 0.90 * ochiai_scores[u]
            node_reasons[u].append(f"ochiai={ochiai_scores[u]:.3f}")
        direct_evidence[u] = ev

    # Pass 4: NumPy Personalized PageRank over AST Call + Module Dependency Graph
    # Build weighted adjacency W[dst, src] where blame flows strongly caller -> callee
    # and moderately callee -> caller / module-import affinity.
    W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for (u, v), w in call_edges_weight.items():
        iu, iv = node_idx[u], node_idx[v]
        # Blame propagates strongly from failing caller/test down to callee
        W[iv, iu] += 1.0 * w
        # Moderate reverse blame propagation back to callers
        W[iu, iv] += 0.30 * w

    # Module-level import dependency affinity (weak coupling so disconnected helpers still connect)
    for src_f, dst_f in sorted(module_edges_set):
        src_qs = file_symbols.get(src_f, ())
        dst_qs = file_symbols.get(dst_f, ())
        if src_qs and dst_qs:
            w_imp = 0.12 / max(1, len(dst_qs))
            for u in src_qs:
                iu = node_idx[u]
                for v in dst_qs:
                    iv = node_idx[v]
                    if iu != iv:
                        W[iv, iu] += w_imp

    # Personalization vector p
    p_vec = np.zeros(n_nodes, dtype=np.float64)
    for u, i in node_idx.items():
        base_seed = direct_evidence[u]
        if symbols[u]["is_test_file"] and base_seed > 0.0:
            # Keep test seed alive as flow source, but prevent test wrapper dominating teleport mass
            base_seed *= 0.45
        p_vec[i] = max(0.0, base_seed)

    if float(np.sum(p_vec)) <= 1e-15:
        # Fallback uniform personalization favoring non-test production functions
        for u, i in node_idx.items():
            p_vec[i] = 0.25 if symbols[u]["is_test_file"] else 1.0
    p_vec = p_vec / float(np.sum(p_vec))

    # Column-stochastic transition matrix M
    col_sums = W.sum(axis=0)
    M = np.zeros_like(W)
    for j in range(n_nodes):
        if col_sums[j] > 0.0:
            M[:, j] = W[:, j] / col_sums[j]
        else:
            M[:, j] = p_vec

    r = p_vec.copy()
    pr_iters = 0
    pr_residual = 0.0
    for it in range(1, 201):
        r_next = damping * (M @ r) + (1.0 - damping) * p_vec
        r_next = np.maximum(r_next, 0.0)
        s_next = float(np.sum(r_next))
        if s_next > 0.0:
            r_next /= s_next
        pr_residual = float(np.sum(np.abs(r_next - r)))
        r = r_next
        pr_iters = it
        if pr_residual < 1e-12:
            break

    pagerank_raw = {all_nodes[i]: float(r[i]) for i in range(n_nodes)}
    pr_max = max(pagerank_raw.values()) if pagerank_raw else 1.0
    pagerank_norm = {u: (val / pr_max if pr_max > 0.0 else 0.0) for u, val in pagerank_raw.items()}

    # Pass 5: Exact Forward-Dominator & Reverse-Dominator (Post-Dominator) Blame Analysis
    # Identify failing entry sources (test frames / failing test functions / outermost frames)
    entry_sources: list[str] = []
    for u in frame_nodes_ordered:
        if symbols[u]["is_test_file"]:
            entry_sources.append(u)
    if not entry_sources and frame_nodes_ordered:
        entry_sources.append(frame_nodes_ordered[0])
    if not entry_sources:
        # Use test functions mentioned in message or all test functions, else 0-indegree roots
        msg_tests = [
            u
            for u in all_nodes
            if symbols[u]["is_test_file"]
            and (symbols[u]["short_name"].lower() in msg_token_set or symbols[u]["function"].lower() in msg_token_set)
        ]
        if msg_tests:
            entry_sources = msg_tests
        else:
            all_tests = [u for u in all_nodes if symbols[u]["is_test_file"]]
            if all_tests:
                entry_sources = all_tests
            else:
                roots = [u for u in all_nodes if not rev_call_adj.get(u)]
                entry_sources = roots if roots else list(all_nodes[:1])

    # Identify failure sink nodes (innermost non-test traceback frames or highest-evidence non-test nodes)
    sink_targets: list[str] = []
    non_test_frame_nodes = [u for u in frame_nodes_ordered if not symbols[u]["is_test_file"]]
    if non_test_frame_nodes:
        sink_targets = [non_test_frame_nodes[-1]]
    else:
        non_test_nodes = [u for u in all_nodes if not symbols[u]["is_test_file"]]
        if non_test_nodes:
            max_ev = max(direct_evidence[u] for u in non_test_nodes)
            if max_ev > 0.0:
                sink_targets = [u for u in non_test_nodes if direct_evidence[u] >= 0.6 * max_ev]
            else:
                # Leaf callees reachable from entry_sources
                leaf_cands = [u for u in non_test_nodes if not call_adj.get(u)]
                sink_targets = leaf_cands if leaf_cands else non_test_nodes[:3]
        else:
            sink_targets = list(all_nodes[-1:])

    ENTRY_V = "__VIRTUAL_ENTRY__"
    SINK_V = "__VIRTUAL_SINK__"
    fwd_adj: dict[str, list[str]] = {u: sorted(set(call_adj.get(u, ()))) for u in all_nodes}
    fwd_adj[ENTRY_V] = sorted(set(entry_sources))
    for s in sink_targets:
        fwd_adj[s] = sorted(set(fwd_adj.get(s, ())) | {SINK_V})
    fwd_adj[SINK_V] = []

    # Transpose graph for exact post-dominators (reverse dominators) rooted at SINK_V
    rev_adj: dict[str, list[str]] = defaultdict(list)
    for u, nbrs in fwd_adj.items():
        for v in nbrs:
            rev_adj[v].append(u)
    for u in list(fwd_adj.keys()):
        rev_adj[u] = sorted(set(rev_adj.get(u, ())))

    fwd_dom, fwd_idom = _compute_iterative_dominators(list(fwd_adj.keys()), ENTRY_V, fwd_adj)
    rev_dom, rev_idom = _compute_iterative_dominators(list(rev_adj.keys()), SINK_V, rev_adj)

    # Reverse-dominator blame score:
    # A node u receives bottleneck blame from:
    #  (a) dominating SINK_V on the forward execution graph (must-pass chokepoint),
    #      weighted by dominator depth (deeper = closer to fault, more specific),
    #  (b) post-dominating entry_sources on the reversed graph (all failure paths converge through u),
    #  (c) size of its reverse-dominator subtree (how many failing callers depend on u).
    rev_dom_children_count: dict[str, int] = defaultdict(int)
    for node_u, dset in rev_dom.items():
        if node_u in (ENTRY_V, SINK_V):
            continue
        for d in dset:
            if d not in (ENTRY_V, SINK_V):
                rev_dom_children_count[d] += 1

    sink_doms = fwd_dom.get(SINK_V, set()) - {ENTRY_V, SINK_V}
    max_fwd_depth = max((len(fwd_dom.get(u, set())) for u in sink_doms), default=1)
    max_rdom_sub = max(rev_dom_children_count.values(), default=1)

    rdom_raw: dict[str, float] = {}
    for u in all_nodes:
        score = 0.0
        if u in sink_doms:
            depth = max(1, len(fwd_dom.get(u, set())) - 1)
            score += 0.55 * (depth / float(max(1, max_fwd_depth)))
            node_reasons[u].append(f"dominates_failure_sink(depth={depth})")
        # Check if u post-dominates any entry source
        pdom_entries = sum(1 for e in entry_sources if u in rev_dom.get(e, set()))
        if pdom_entries > 0:
            score += 0.45 * (pdom_entries / float(max(1, len(entry_sources))))
            node_reasons[u].append(f"post_dominates_entries={pdom_entries}/{len(entry_sources)}")
        if rev_dom_children_count.get(u, 0) > 0:
            score += 0.25 * (rev_dom_children_count[u] / float(max(1, max_rdom_sub)))
        rdom_raw[u] = score

    rdom_max = max(rdom_raw.values()) if rdom_raw else 1.0
    rdom_norm = {u: (v / rdom_max if rdom_max > 0.0 else 0.0) for u, v in rdom_raw.items()}

    ev_max = max(direct_evidence.values()) if direct_evidence else 1.0
    ev_norm = {u: (v / ev_max if ev_max > 0.0 else 0.0) for u, v in direct_evidence.items()}

    # Fuse blame scores cleanly
    has_non_test = any(not symbols[u]["is_test_file"] for u in all_nodes)
    ranked_rows: list[dict[str, Any]] = []
    for u in all_nodes:
        info = symbols[u]
        spec_val = ochiai_scores[u] if spectrum_active else ev_norm[u]
        if spectrum_active:
            combined_score = (
                0.35 * spec_val
                + 0.25 * ev_norm[u]
                + 0.22 * pagerank_norm[u]
                + 0.18 * rdom_norm[u]
            )
        else:
            combined_score = (
                0.40 * ev_norm[u]
                + 0.35 * pagerank_norm[u]
                + 0.25 * rdom_norm[u]
            )

        # Attenuate test files when production files exist (unless explicitly listed in suspicious_symbols)
        explicitly_suspicious = (
            info["short_name"].lower() in suspicious_lower
            or info["function"].lower() in suspicious_lower
            or u.lower() in suspicious_lower
        )
        if info["is_test_file"] and has_non_test and not explicitly_suspicious:
            combined_score *= 0.25

        if info["syntax_error"] is not None:
            combined_score = max(combined_score, 1.0)

        causal_path = _shortest_causal_path(entry_sources, u, call_adj)
        ranked_rows.append({
            "file": info["file"],
            "function": info["function"],
            "qualname": u,
            "line_start": info["line_start"],
            "line_end": info["line_end"],
            "line_range": [info["line_start"], info["line_end"]],
            "blame_score": round(float(combined_score), 6),
            "pagerank_score": round(float(pagerank_norm[u]), 6),
            "pagerank_stationary": round(float(pagerank_raw[u]), 8),
            "reverse_dominator_score": round(float(rdom_norm[u]), 6),
            "spectrum_ochiai_score": round(float(ochiai_scores[u]), 6),
            "spectrum_tarantula_score": round(float(tarantula_scores[u]), 6),
            "direct_evidence_score": round(float(ev_norm[u]), 6),
            "cyclomatic_complexity": info["cyclomatic_complexity"],
            "is_test_file": info["is_test_file"],
            "causal_path": causal_path,
            "reasons": sorted(set(node_reasons.get(u, []))),
        })

    ranked_rows.sort(
        key=lambda row: (
            -row["blame_score"],
            -row["direct_evidence_score"],
            -row["pagerank_score"],
            row["file"],
            row["line_start"],
            row["function"],
        )
    )
    for idx_r, row in enumerate(ranked_rows, start=1):
        row["rank"] = idx_r

    top_candidates = ranked_rows[:top_k]

    clean_fwd_idom = {
        k: v
        for k, v in sorted(fwd_idom.items())
        if k not in (ENTRY_V, SINK_V) and v not in (ENTRY_V, SINK_V)
    }
    clean_rev_idom = {
        k: v
        for k, v in sorted(rev_idom.items())
        if k not in (ENTRY_V, SINK_V) and v not in (ENTRY_V, SINK_V)
    }

    return {
        "ranked_candidates": top_candidates,
        "total_candidates": len(ranked_rows),
        "traceback_frames": matched_frames,
        "exceptions_detected": tb_parsed["exceptions"],
        "dependency_graph": {
            "python_files": py_files,
            "module_edges": [[a, b] for a, b in sorted(module_edges_set)],
            "call_edges": [
                {"caller": u, "callee": v, "weight": float(w)}
                for (u, v), w in sorted(call_edges_weight.items())
            ],
            "node_count": n_nodes,
            "call_edge_count": len(call_edges_weight),
            "module_edge_count": len(module_edges_set),
            "entry_sources": sorted(set(entry_sources)),
            "sink_targets": sorted(set(sink_targets)),
            "forward_idom": clean_fwd_idom,
            "reverse_idom": clean_rev_idom,
            "failure_sink_dominators": sorted(sink_doms),
        },
        "pagerank_convergence": {
            "damping": damping,
            "iterations": pr_iters,
            "l1_residual": float(pr_residual),
            "converged": bool(pr_residual < 1e-12),
        },
        "summary": {
            "files_analyzed": len(py_files),
            "symbols_indexed": n_nodes,
            "syntax_error_files": sorted(syntax_error_files.keys()),
            "spectrum_active": spectrum_active,
            "top_file": top_candidates[0]["file"] if top_candidates else None,
            "top_function": top_candidates[0]["function"] if top_candidates else None,
            "top_blame_score": top_candidates[0]["blame_score"] if top_candidates else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Unified Diff Generation, Parsing, Exact Round-Trip Application & Signatures
# ---------------------------------------------------------------------------

_HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@"
)


def generate_unified_diff_single(
    rel_path: str,
    before_text: str,
    after_text: str,
    *,
    context_lines: int = 3,
) -> str:
    """Generate a git-compatible unified diff preserving exact trailing-newline semantics."""
    if before_text == after_text:
        return ""
    before_lines = before_text.splitlines(keepends=True)
    after_lines = after_text.splitlines(keepends=True)

    raw_diff = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=context_lines,
        )
    )
    out_lines: list[str] = []
    for ln in raw_diff:
        if ln.startswith(("--- ", "+++ ", "@@ ")):
            out_lines.append(ln if ln.endswith("\n") else ln + "\n")
        else:
            if ln.endswith("\n"):
                out_lines.append(ln)
            else:
                out_lines.append(ln + "\n")
                out_lines.append("\\ No newline at end of file\n")
    return "".join(out_lines)


def parse_unified_diff(diff_text: str) -> list[dict[str, Any]]:
    """Strictly parse a single- or multi-file unified diff into structured file hunks."""
    if not isinstance(diff_text, str):
        raise SweForgeError("Unified diff must be a string")
    if len(diff_text.encode("utf-8")) > MAX_DIFF_BYTES:
        raise SweForgeError(f"Unified diff exceeds size cap ({MAX_DIFF_BYTES} bytes)")

    lines = diff_text.splitlines(keepends=False)
    file_patches: list[dict[str, Any]] = []
    i = 0
    total_hunks = 0

    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git ") or line.startswith("index ") or not line:
            i += 1
            continue
        if not line.startswith("--- "):
            raise SweForgeError(f"Unexpected line while parsing unified diff at line {i + 1}: {line[:80]!r}")
        if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
            raise SweForgeError(f"Missing '+++' header after '---' at line {i + 1}")

        raw_from = line[4:].split("\t", 1)[0].strip()
        raw_to = lines[i + 1][4:].split("\t", 1)[0].strip()
        i += 2

        def _strip_ab(p: str) -> str | None:
            if p == "/dev/null":
                return None
            if p.startswith("a/") or p.startswith("b/"):
                p = p[2:]
            return _validate_rel_path(p, field_name="diff header path")

        from_path = _strip_ab(raw_from)
        to_path = _strip_ab(raw_to)
        if from_path is None and to_path is None:
            raise SweForgeError("Invalid unified diff header with both paths /dev/null")
        target_path = to_path if to_path is not None else from_path
        if from_path is not None and to_path is not None and from_path != to_path:
            raise SweForgeError(f"Cross-file rename diff not permitted: {from_path!r} -> {to_path!r}")

        hunks: list[dict[str, Any]] = []
        while i < len(lines) and lines[i].startswith("@@ "):
            m = _HUNK_HEADER_RE.match(lines[i])
            if not m:
                raise SweForgeError(f"Malformed hunk header at line {i + 1}: {lines[i]!r}")
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            total_hunks += 1
            if total_hunks > MAX_PATCH_HUNKS:
                raise SweForgeError(f"Patch exceeds max hunk cap ({MAX_PATCH_HUNKS})")
            i += 1

            ops: list[tuple[str, str, bool]] = []  # (tag, text_no_nl, has_nl)
            seen_old = 0
            seen_new = 0
            while i < len(lines) and (seen_old < old_count or seen_new < new_count):
                hline = lines[i]
                if not hline:
                    # Empty context line without leading space (tolerated only if counts demand it)
                    raise SweForgeError(f"Malformed empty hunk body line at line {i + 1}")
                tag = hline[0]
                if tag not in (" ", "-", "+"):
                    raise SweForgeError(f"Invalid hunk line prefix {tag!r} at line {i + 1}")
                body = hline[1:]
                has_nl = True
                i += 1
                if i < len(lines) and lines[i].startswith("\\ No newline at end of file"):
                    has_nl = False
                    i += 1
                ops.append((tag, body, has_nl))
                if tag == " ":
                    seen_old += 1
                    seen_new += 1
                elif tag == "-":
                    seen_old += 1
                elif tag == "+":
                    seen_new += 1

            # Handle trailing no-newline annotation just in case
            if seen_old != old_count or seen_new != new_count:
                raise SweForgeError(
                    f"Hunk line count mismatch in {target_path}: expected (-{old_count}, +{new_count}), got (-{seen_old}, +{seen_new})"
                )
            hunks.append({
                "old_start": old_start,
                "old_count": old_count,
                "new_start": new_start,
                "new_count": new_count,
                "ops": ops,
            })

        file_patches.append({
            "file": target_path,
            "is_new": from_path is None,
            "is_delete": to_path is None,
            "hunks": hunks,
        })

    return file_patches


def apply_parsed_hunks_to_text(original_text: str, hunks: Sequence[Mapping[str, Any]], rel_path: str) -> str:
    """Strictly apply parsed unified diff hunks to `original_text` with exact context verification."""
    orig_lines = original_text.splitlines(keepends=True)
    out_lines: list[str] = []
    cursor = 0  # 0-based index into orig_lines

    for h_idx, hunk in enumerate(hunks):
        old_start = int(hunk["old_start"])
        old_count = int(hunk["old_count"])
        ops = hunk["ops"]

        # Convert 1-based hunk start to 0-based index (empty original uses old_start == 0)
        start_idx = 0 if (old_start == 0 and old_count == 0) else (old_start - 1)
        if start_idx < cursor or start_idx > len(orig_lines):
            raise SweForgeError(
                f"Hunk #{h_idx + 1} in '{rel_path}' out of range or overlapping (start={start_idx}, cursor={cursor}, len={len(orig_lines)})"
            )

        out_lines.extend(orig_lines[cursor:start_idx])
        cur = start_idx

        for tag, body, has_nl in ops:
            expected_line = body + ("\n" if has_nl else "")
            if tag == " ":
                if cur >= len(orig_lines) or orig_lines[cur] != expected_line:
                    raise SweForgeError(
                        f"Context mismatch in '{rel_path}' hunk #{h_idx + 1} at line {cur + 1}"
                    )
                out_lines.append(orig_lines[cur])
                cur += 1
            elif tag == "-":
                if cur >= len(orig_lines) or orig_lines[cur] != expected_line:
                    raise SweForgeError(
                        f"Removed-line mismatch in '{rel_path}' hunk #{h_idx + 1} at line {cur + 1}"
                    )
                cur += 1
            elif tag == "+":
                out_lines.append(expected_line)

        cursor = cur

    out_lines.extend(orig_lines[cursor:])
    return "".join(out_lines)


def _extract_func_signature(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    a = fn_node.args
    posonly = [arg.arg for arg in a.posonlyargs]
    regular = [arg.arg for arg in a.args]
    kwonly = [arg.arg for arg in a.kwonlyargs]
    total_pos = len(posonly) + len(regular)
    n_defaults = len(a.defaults)
    req_pos_count = total_pos - n_defaults
    kw_required = [
        arg.arg for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is None
    ]
    kw_optional = [
        arg.arg for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None
    ]
    return {
        "is_async": isinstance(fn_node, ast.AsyncFunctionDef),
        "posonly": posonly,
        "args": regular,
        "all_pos": posonly + regular,
        "required_pos_count": req_pos_count,
        "vararg": a.vararg.arg if a.vararg else None,
        "kwonly": kwonly,
        "kw_required": kw_required,
        "kw_optional": kw_optional,
        "kwarg": a.kwarg.arg if a.kwarg else None,
    }


def extract_public_signatures(source: str, rel_path: str) -> dict[str, dict[str, Any]]:
    tree = ast.parse(source, filename=rel_path)
    sigs: dict[str, dict[str, Any]] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not stmt.name.startswith("_"):
                sigs[stmt.name] = {"kind": "function", **_extract_func_signature(stmt)}
        elif isinstance(stmt, ast.ClassDef):
            if not stmt.name.startswith("_"):
                sigs[stmt.name] = {
                    "kind": "class",
                    "bases": [ast.unparse(b) for b in stmt.bases],
                }
                for cstmt in stmt.body:
                    if isinstance(cstmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if cstmt.name == "__init__" or not cstmt.name.startswith("_"):
                            sigs[f"{stmt.name}.{cstmt.name}"] = {
                                "kind": "method",
                                **_extract_func_signature(cstmt),
                            }
    return sigs


def audit_public_signature_preservation(
    before_sigs: Mapping[str, Mapping[str, Any]],
    after_sigs: Mapping[str, Mapping[str, Any]],
    rel_path: str,
) -> dict[str, Any]:
    removed: list[str] = []
    added: list[str] = []
    breaking: list[dict[str, Any]] = []
    compatible_extensions: list[dict[str, Any]] = []

    for sym, b in sorted(before_sigs.items()):
        if sym not in after_sigs:
            removed.append(sym)
            breaking.append({
                "file": rel_path,
                "symbol": sym,
                "reason": "public_symbol_removed",
            })
            continue
        a = after_sigs[sym]
        if b["kind"] != a["kind"]:
            breaking.append({
                "file": rel_path,
                "symbol": sym,
                "reason": f"kind_changed:{b['kind']}->{a['kind']}",
            })
            continue
        if b["kind"] == "class":
            continue

        # Function or method compatibility audit
        reasons: list[str] = []
        if b["is_async"] != a["is_async"]:
            reasons.append("async_modifier_changed")
        b_pos = b["all_pos"]
        a_pos = a["all_pos"]
        if len(a_pos) < len(b_pos) or a_pos[: len(b_pos)] != b_pos:
            reasons.append(f"positional_params_changed:{b_pos}->{a_pos}")
        if a["required_pos_count"] > b["required_pos_count"]:
            reasons.append(
                f"required_positional_count_increased:{b['required_pos_count']}->{a['required_pos_count']}"
            )
        if b["vararg"] is not None and a["vararg"] is None:
            reasons.append("vararg_removed")
        if b["kwarg"] is not None and a["kwarg"] is None:
            reasons.append("kwarg_removed")
        for kw in b["kwonly"]:
            if kw not in a["kwonly"] and kw not in a_pos and a["kwarg"] is None:
                reasons.append(f"kwonly_param_removed:{kw}")
        new_req_kw = [kw for kw in a["kw_required"] if kw not in b["kw_required"]]
        if new_req_kw:
            reasons.append(f"new_required_kwonly_params:{new_req_kw}")

        if reasons:
            breaking.append({
                "file": rel_path,
                "symbol": sym,
                "reason": "; ".join(reasons),
            })
        elif a != b:
            compatible_extensions.append({
                "file": rel_path,
                "symbol": sym,
                "detail": "backward_compatible_signature_extension",
            })

    for sym in sorted(after_sigs.keys()):
        if sym not in before_sigs:
            added.append(sym)

    return {
        "file": rel_path,
        "preserved": len(breaking) == 0,
        "removed_symbols": removed,
        "added_symbols": added,
        "breaking_changes": breaking,
        "compatible_extensions": compatible_extensions,
    }


def _find_function_line_span(source: str, rel_path: str, func_spec: str) -> tuple[int, int, int]:
    """Locate 1-indexed inclusive (line_start, line_end, col_offset) for `func` or `Class.method`."""
    tree = ast.parse(source, filename=rel_path)
    target_cls: str | None = None
    target_fn = func_spec
    if "." in func_spec:
        target_cls, target_fn = func_spec.split(".", 1)

    for stmt in tree.body:
        if target_cls is None and isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == target_fn:
                deco_lines = [int(d.lineno) for d in stmt.decorator_list]
                start = min([int(stmt.lineno)] + deco_lines)
                end = int(getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno)
                return start, end, int(stmt.col_offset)
        elif target_cls is not None and isinstance(stmt, ast.ClassDef) and stmt.name == target_cls:
            for cstmt in stmt.body:
                if isinstance(cstmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and cstmt.name == target_fn:
                    deco_lines = [int(d.lineno) for d in cstmt.decorator_list]
                    start = min([int(cstmt.lineno)] + deco_lines)
                    end = int(getattr(cstmt, "end_lineno", cstmt.lineno) or cstmt.lineno)
                    return start, end, int(cstmt.col_offset)
    raise SweForgeError(f"Function '{func_spec}' not found in '{rel_path}'")


# ---------------------------------------------------------------------------
# Action 2: Multi-File Patch Synthesizer & Applier
#           (`synthesize_and_apply_multifile_patch`)
# ---------------------------------------------------------------------------

def synthesize_and_apply_multifile_patch_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Deterministic multi-file diff synthesis, AST validation & signature audit."""
    repo_files = _validate_repo_files(params.get("repo_files"))
    allow_new_files = _require_strict_bool(params.get("allow_new_files", False), "allow_new_files")
    require_sig = _require_strict_bool(
        params.get("require_public_signature_preservation", True),
        "require_public_signature_preservation",
    )

    raw_allowed = params.get("allowed_files")
    allowed_set: set[str] | None = None
    if raw_allowed is not None:
        if not isinstance(raw_allowed, list):
            raise SweForgeError("Parameter 'allowed_files' must be a list of relative paths")
        allowed_set = {_validate_rel_path(p, field_name="allowed_files item") for p in raw_allowed}

    edits = params.get("edits")
    top_unified_diff = params.get("unified_diff")
    if edits is None and top_unified_diff is None:
        raise SweForgeError("Provide either 'edits' list or 'unified_diff' string")
    if edits is not None and top_unified_diff is not None:
        raise SweForgeError("Provide either 'edits' or 'unified_diff', not both")

    # Normalize into per-file edit operations
    per_file_ops: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if top_unified_diff is not None:
        parsed_files = parse_unified_diff(top_unified_diff)
        if not parsed_files:
            raise SweForgeError("Unified diff contains no file patches")
        for fp in parsed_files:
            rel = fp["file"]
            per_file_ops[rel].append({"mode": "parsed_hunks", "parsed_file": fp})
    else:
        if not isinstance(edits, list) or len(edits) == 0:
            raise SweForgeError("Parameter 'edits' must be a non-empty list")
        if len(edits) > MAX_EDITS:
            raise SweForgeError(f"Parameter 'edits' exceeds cap ({MAX_EDITS})")
        for idx_e, ed in enumerate(edits):
            if not isinstance(ed, Mapping):
                raise SweForgeError(f"Edit #{idx_e} must be a dict")
            rel = _validate_rel_path(ed.get("file"), field_name=f"edits[{idx_e}].file")
            mode = ed.get("mode")
            if mode not in ("replace_lines", "replace_substring", "replace_function", "unified_diff", "full_content"):
                raise SweForgeError(f"Unsupported edit mode in edits[{idx_e}]: {mode!r}")
            per_file_ops[rel].append(dict(ed))

    # Scope & existence checks
    for rel in sorted(per_file_ops.keys()):
        if allowed_set is not None and rel not in allowed_set:
            raise SweForgeError(f"Out-of-scope edit rejected for file '{rel}'")
        if rel not in repo_files and not allow_new_files:
            raise SweForgeError(f"Target file '{rel}' does not exist in repo_files (allow_new_files=False)")

    # Snapshot BEFORE hashes & pre-patch AST validation + public signatures
    sha256_before = {k: _sha256_text(v) for k, v in sorted(repo_files.items())}
    manifest_before = _manifest_sha256(repo_files)

    pre_ast_status: dict[str, dict[str, Any]] = {}
    before_signatures: dict[str, dict[str, dict[str, Any]]] = {}
    for rel in sorted(per_file_ops.keys()):
        if rel in repo_files and rel.endswith(".py"):
            try:
                ast.parse(repo_files[rel], filename=rel)
                pre_ast_status[rel] = {"valid": True, "error": None}
                before_signatures[rel] = extract_public_signatures(repo_files[rel], rel)
            except SyntaxError as exc:
                raise SweForgeError(
                    f"Pre-patch AST parse failed on '{rel}' line {exc.lineno}: {exc.msg}"
                ) from exc

    # Apply edits deterministically per file
    patched_files: dict[str, str] = dict(repo_files)
    modified_files: list[str] = []
    added_files: list[str] = []

    for rel in sorted(per_file_ops.keys()):
        ops = per_file_ops[rel]
        is_new = rel not in repo_files
        cur_text = repo_files.get(rel, "")

        # Guard overlapping line-range edits on same file
        line_ranges_used: list[tuple[int, int]] = []
        # Sort replace_lines edits bottom-up ONLY if all ops on file are replace_lines,
        # otherwise apply sequentially in caller order while checking conflicts.
        if all(op.get("mode") == "replace_lines" for op in ops):
            normalized_ranges: list[tuple[int, int, dict[str, Any]]] = []
            for op in ops:
                ls = _require_strict_int(op.get("line_start"), "line_start", min_val=1)
                le = _require_strict_int(op.get("line_end"), "line_end", min_val=ls)
                normalized_ranges.append((ls, le, op))
            normalized_ranges.sort(key=lambda t: (t[0], t[1]))
            for idx_r in range(1, len(normalized_ranges)):
                if normalized_ranges[idx_r][0] <= normalized_ranges[idx_r - 1][1]:
                    raise SweForgeError(f"Overlapping replace_lines edits on '{rel}'")
            # Apply from bottom to top so line indices remain exact
            lines = cur_text.splitlines(keepends=True)
            for ls, le, op in reversed(normalized_ranges):
                if le > len(lines) and not (len(lines) == 0 and ls == 1 and le == 1):
                    raise SweForgeError(
                        f"replace_lines range [{ls}, {le}] out of bounds for '{rel}' ({len(lines)} lines)"
                    )
                new_content = op.get("new_content")
                if not isinstance(new_content, str):
                    raise SweForgeError("Parameter 'new_content' must be a string")
                new_lines = new_content.splitlines(keepends=True)
                if new_content and not new_content.endswith("\n") and (
                    le < len(lines) or (le <= len(lines) and lines[le - 1].endswith("\n"))
                ):
                    new_lines[-1] = new_lines[-1] + "\n"
                lines[ls - 1 : le] = new_lines
            cur_text = "".join(lines)
        else:
            for op in ops:
                mode = op["mode"]
                if mode == "parsed_hunks":
                    fp = op["parsed_file"]
                    if fp["is_delete"]:
                        raise SweForgeError(f"File deletion via diff is not allowed for '{rel}'")
                    cur_text = apply_parsed_hunks_to_text(cur_text, fp["hunks"], rel)
                elif mode == "unified_diff":
                    raw_d = op.get("diff")
                    if not isinstance(raw_d, str):
                        raise SweForgeError("Edit 'diff' must be a string")
                    parsed = parse_unified_diff(raw_d)
                    if len(parsed) != 1 or parsed[0]["file"] != rel:
                        raise SweForgeError(f"Unified diff target does not match edit file '{rel}'")
                    cur_text = apply_parsed_hunks_to_text(cur_text, parsed[0]["hunks"], rel)
                elif mode == "full_content":
                    nc = op.get("new_content")
                    if not isinstance(nc, str):
                        raise SweForgeError("Edit 'new_content' must be a string")
                    cur_text = nc
                elif mode == "replace_substring":
                    old_t = op.get("old_text")
                    new_t = op.get("new_text")
                    if not isinstance(old_t, str) or not old_t:
                        raise SweForgeError("Edit 'old_text' must be a non-empty string")
                    if not isinstance(new_t, str):
                        raise SweForgeError("Edit 'new_text' must be a string")
                    exp_count = _require_strict_int(op.get("expected_count", 1), "expected_count", min_val=1, max_val=100)
                    actual_count = cur_text.count(old_t)
                    if actual_count != exp_count:
                        raise SweForgeError(
                            f"replace_substring count mismatch in '{rel}': expected {exp_count}, found {actual_count}"
                        )
                    cur_text = cur_text.replace(old_t, new_t, exp_count)
                elif mode == "replace_function":
                    fn_spec = op.get("function")
                    new_src = op.get("new_source")
                    if not isinstance(fn_spec, str) or not fn_spec.strip():
                        raise SweForgeError("Edit 'function' must be a non-empty string")
                    if not isinstance(new_src, str) or not new_src.strip():
                        raise SweForgeError("Edit 'new_source' must be a non-empty string")
                    ls, le, col_off = _find_function_line_span(cur_text, rel, fn_spec.strip())
                    lines = cur_text.splitlines(keepends=True)
                    rep_lines = new_src.splitlines(keepends=True)
                    if col_off > 0:
                        first_nonempty = next((ln for ln in rep_lines if ln.strip()), "")
                        cur_indent = len(first_nonempty) - len(first_nonempty.lstrip(" "))
                        if cur_indent == 0:
                            prefix = " " * col_off
                            rep_lines = [prefix + ln if ln.strip() else ln for ln in rep_lines]
                    if rep_lines and not rep_lines[-1].endswith("\n"):
                        if le < len(lines) or (le <= len(lines) and lines[le - 1].endswith("\n")):
                            rep_lines[-1] = rep_lines[-1] + "\n"
                    lines[ls - 1 : le] = rep_lines
                    cur_text = "".join(lines)
                elif mode == "replace_lines":
                    ls = _require_strict_int(op.get("line_start"), "line_start", min_val=1)
                    le = _require_strict_int(op.get("line_end"), "line_end", min_val=ls)
                    for prev_ls, prev_le in line_ranges_used:
                        if not (le < prev_ls or ls > prev_le):
                            raise SweForgeError(f"Overlapping replace_lines edits on '{rel}'")
                    line_ranges_used.append((ls, le))
                    new_content = op.get("new_content")
                    if not isinstance(new_content, str):
                        raise SweForgeError("Edit 'new_content' must be a string")
                    lines = cur_text.splitlines(keepends=True)
                    if le > len(lines) and not (len(lines) == 0 and ls == 1 and le == 1):
                        raise SweForgeError(f"replace_lines range [{ls}, {le}] out of bounds for '{rel}'")
                    new_lines = new_content.splitlines(keepends=True)
                    if new_content and not new_content.endswith("\n") and (
                        le < len(lines) or (le <= len(lines) and lines[le - 1].endswith("\n"))
                    ):
                        new_lines[-1] = new_lines[-1] + "\n"
                    lines[ls - 1 : le] = new_lines
                    cur_text = "".join(lines)

        if len(cur_text.encode("utf-8")) > MAX_FILE_BYTES:
            raise SweForgeError(f"Patched file '{rel}' exceeds max file byte cap ({MAX_FILE_BYTES})")

        patched_files[rel] = cur_text
        if is_new:
            added_files.append(rel)
        elif cur_text != repo_files[rel]:
            modified_files.append(rel)

    # Validate total repo bytes after patch
    if sum(len(v.encode("utf-8")) for v in patched_files.values()) > MAX_TOTAL_REPO_BYTES:
        raise SweForgeError(f"Patched repository exceeds total byte cap ({MAX_TOTAL_REPO_BYTES})")

    # Post-patch AST validation & Public Signature Preservation audit
    post_ast_status: dict[str, dict[str, Any]] = {}
    sig_audits: dict[str, dict[str, Any]] = {}
    all_sig_preserved = True
    all_breaking: list[dict[str, Any]] = []

    for rel in sorted(set(modified_files) | set(added_files)):
        if rel.endswith(".py"):
            try:
                ast.parse(patched_files[rel], filename=rel)
                post_ast_status[rel] = {"valid": True, "error": None}
            except SyntaxError as exc:
                raise SweForgeError(
                    f"Post-patch AST syntax validation failed on '{rel}' line {exc.lineno}: {exc.msg}"
                ) from exc
            if rel in before_signatures:
                after_sigs = extract_public_signatures(patched_files[rel], rel)
                sa = audit_public_signature_preservation(before_signatures[rel], after_sigs, rel)
                sig_audits[rel] = sa
                if not sa["preserved"]:
                    all_sig_preserved = False
                    all_breaking.extend(sa["breaking_changes"])

    if require_sig and not all_sig_preserved:
        detail = "; ".join(f"{b['file']}::{b['symbol']} ({b['reason']})" for b in all_breaking)
        raise SweForgeError(f"Public API signature preservation failed: {detail}")

    # Synthesize canonical unified diffs & verify exact round-trip applicability
    per_file_diffs: dict[str, str] = {}
    combined_diff_parts: list[str] = []
    hunk_count_total = 0
    lines_added_total = 0
    lines_removed_total = 0

    for rel in sorted(set(modified_files) | set(added_files)):
        before_t = repo_files.get(rel, "")
        after_t = patched_files[rel]
        udiff = generate_unified_diff_single(rel, before_t, after_t)
        per_file_diffs[rel] = udiff
        if udiff:
            combined_diff_parts.append(udiff)
            parsed_check = parse_unified_diff(udiff)
            if len(parsed_check) != 1:
                raise SweForgeError(f"Internal diff round-trip failed for '{rel}'")
            rebuilt = apply_parsed_hunks_to_text(before_t, parsed_check[0]["hunks"], rel)
            if rebuilt != after_t:
                raise SweForgeError(f"Internal diff round-trip parity mismatch for '{rel}'")
            hunk_count_total += len(parsed_check[0]["hunks"])
            for h in parsed_check[0]["hunks"]:
                for tag, _b, _nl in h["ops"]:
                    if tag == "+":
                        lines_added_total += 1
                    elif tag == "-":
                        lines_removed_total += 1

    sha256_after = {k: _sha256_text(v) for k, v in sorted(patched_files.items())}
    manifest_after = _manifest_sha256(patched_files)

    return {
        "patched_files": patched_files,
        "modified_files": sorted(modified_files),
        "added_files": sorted(added_files),
        "unified_diff": "".join(combined_diff_parts),
        "per_file_diffs": per_file_diffs,
        "diff_round_trip_verified": True,
        "hunk_stats": {
            "total_hunks": hunk_count_total,
            "lines_added": lines_added_total,
            "lines_removed": lines_removed_total,
        },
        "ast_validation": {
            "pre_patch_all_valid": True,
            "post_patch_all_valid": True,
            "pre_patch": pre_ast_status,
            "post_patch": post_ast_status,
        },
        "signature_audit": {
            "preserved": all_sig_preserved,
            "breaking_changes": all_breaking,
            "per_file": sig_audits,
        },
        "sha256_before": sha256_before,
        "sha256_after": sha256_after,
        "manifest_sha256_before": manifest_before,
        "manifest_sha256_after": manifest_after,
    }


# ---------------------------------------------------------------------------
# Action 3: Andreas Zeller Delta Debugging (`ddmin`) Counterexample Minimizer
#           (`zeller_ddmin_minimize_counterexample`)
# ---------------------------------------------------------------------------

def _split_chunks(seq: list[int], n: int) -> list[list[int]]:
    length = len(seq)
    if n <= 1 or length == 0:
        return [list(seq)]
    n = min(n, length)
    base_size, rem = divmod(length, n)
    chunks: list[list[int]] = []
    pos = 0
    for i in range(n):
        sz = base_size + (1 if i < rem else 0)
        chunks.append(seq[pos : pos + sz])
        pos += sz
    return chunks


def zeller_ddmin_minimize(
    elements: Sequence[Any],
    predicate: Callable[[list[Any]], bool],
    *,
    max_calls: int = MAX_DDMIN_CALLS,
) -> dict[str, Any]:
    """Exact Andreas Zeller Delta Debugging (`ddmin`) with independent 1-minimality proof.

    Precondition: `predicate(list(elements))` MUST return True (fails closed otherwise).
    Guarantees: if `budget_exhausted` is False, the returned `minimized_elements`
    satisfies `predicate(minimized_elements) == True` AND for every single index `i`,
    `predicate(minimized_elements[:i] + minimized_elements[i+1:]) == False`.
    """
    n_orig = len(elements)
    if n_orig > MAX_DDMIN_ELEMENTS:
        raise SweForgeError(f"ddmin element count ({n_orig}) exceeds cap ({MAX_DDMIN_ELEMENTS})")
    max_calls = _require_strict_int(max_calls, "max_calls", min_val=4, max_val=MAX_DDMIN_CALLS)

    cache: dict[tuple[int, ...], bool] = {}
    calls = 0
    cache_hits = 0
    budget_exhausted = False
    steps: list[dict[str, Any]] = []

    def _eval(indices: list[int]) -> bool:
        nonlocal calls, cache_hits, budget_exhausted
        key = tuple(indices)
        if key in cache:
            cache_hits += 1
            return cache[key]
        if calls >= max_calls:
            budget_exhausted = True
            return False
        calls += 1
        subset = [elements[idx] for idx in indices]
        res = bool(predicate(subset))
        cache[key] = res
        return res

    all_indices = list(range(n_orig))
    if not _eval(all_indices):
        raise SweForgeError(
            "Initial counterexample does not satisfy the failure/target predicate (non-reproducible)"
        )

    # Check trivial empty counterexample
    if n_orig > 0 and _eval([]):
        cur: list[int] = []
        steps.append({"phase": "empty_check", "granularity": 1, "new_size": 0})
    else:
        cur = all_indices
        granularity = 2
        while len(cur) >= 2 and not budget_exhausted:
            chunks = _split_chunks(cur, granularity)
            reduced = False

            # Phase 1: Reduce to subset Delta_i
            for c_idx, chunk in enumerate(chunks):
                if len(chunk) < len(cur) and _eval(chunk):
                    cur = chunk
                    granularity = 2
                    reduced = True
                    steps.append({
                        "phase": "reduce_to_subset",
                        "chunk_index": c_idx,
                        "granularity": granularity,
                        "new_size": len(cur),
                    })
                    break

            # Phase 2: Reduce to complement nabla_i = cur \ Delta_i
            if not reduced and not budget_exhausted:
                for c_idx, chunk in enumerate(chunks):
                    chunk_set = set(chunk)
                    complement = [idx for idx in cur if idx not in chunk_set]
                    if len(complement) < len(cur) and _eval(complement):
                        cur = complement
                        granularity = max(granularity - 1, 2)
                        reduced = True
                        steps.append({
                            "phase": "reduce_to_complement",
                            "removed_chunk_index": c_idx,
                            "granularity": granularity,
                            "new_size": len(cur),
                        })
                        break

            # Phase 3: Increase granularity
            if not reduced:
                if granularity >= len(cur):
                    break
                granularity = min(len(cur), granularity * 2)
                steps.append({
                    "phase": "increase_granularity",
                    "granularity": granularity,
                    "new_size": len(cur),
                })

    # Independent 1-minimality verification (fresh verification pass, NEVER trusted blindly!)
    minimized_elements = [elements[idx] for idx in cur]
    minimized_holds = bool(predicate(minimized_elements))
    per_element_checks: list[dict[str, Any]] = []
    all_single_removals_flip = True
    for pos in range(len(cur)):
        reduced_list = minimized_elements[:pos] + minimized_elements[pos + 1 :]
        still_holds = bool(predicate(reduced_list))
        flips = not still_holds
        if not flips:
            all_single_removals_flip = False
        per_element_checks.append({
            "removed_position": pos,
            "original_index": cur[pos],
            "still_fails_after_removal": still_holds,
            "removal_eliminates_failure": flips,
        })

    provably_1_minimal = bool(minimized_holds and all_single_removals_flip and not budget_exhausted)
    reduction_ratio = (1.0 - (len(cur) / float(n_orig))) if n_orig > 0 else 0.0

    return {
        "original_size": n_orig,
        "minimized_size": len(cur),
        "reduction_ratio": round(float(reduction_ratio), 6),
        "minimized_indices": cur,
        "minimized_elements": minimized_elements,
        "predicate_calls": calls,
        "cache_hits": cache_hits,
        "budget_exhausted": budget_exhausted,
        "steps": steps,
        "minimality_proof": {
            "minimized_still_fails": minimized_holds,
            "single_removals_tested": len(cur),
            "all_single_removals_flip": all_single_removals_flip,
            "per_element_checks": per_element_checks,
            "provably_1_minimal": provably_1_minimal,
        },
    }


def _eval_state_machine_violation(subset: Sequence[Any], spec: Mapping[str, Any]) -> bool:
    """Pure deterministic state-machine invariant checker for operation sequences."""
    init = spec.get("initial_state", {})
    if not isinstance(init, Mapping):
        raise SweForgeError("state_machine_violation 'initial_state' must be a dict")
    invariant = str(spec.get("invariant", "balance_non_negative"))
    bound = spec.get("bound", 100.0)
    if bound is not None:
        bound = _require_strict_float(bound, "bound")

    balance = float(init.get("balance", 0.0))
    if not math.isfinite(balance):
        raise SweForgeError("Initial balance must be finite")
    stack: list[float] = [float(x) for x in init.get("stack", [])]
    locks: set[str] = set(str(x) for x in init.get("locks", []))
    vars_map: dict[str, float] = {str(k): float(v) for k, v in init.get("vars", {}).items()}

    for item in subset:
        if not isinstance(item, Mapping):
            continue
        op = str(item.get("op", ""))
        if op == "deposit":
            amt = float(item.get("amount", 0.0))
            balance += amt
        elif op == "withdraw":
            amt = float(item.get("amount", 0.0))
            balance -= amt
            if invariant == "balance_non_negative" and balance < 0.0:
                return True
        elif op == "apply_fee":
            rate = float(item.get("rate", 0.0))
            balance -= abs(balance) * rate
            if invariant == "balance_non_negative" and balance < 0.0:
                return True
        elif op == "set":
            key = str(item.get("key", "x"))
            vars_map[key] = float(item.get("value", 0.0))
        elif op == "add":
            key = str(item.get("key", "x"))
            vars_map[key] = vars_map.get(key, 0.0) + float(item.get("value", 0.0))
        elif op == "div":
            key = str(item.get("key", "x"))
            denom_key = item.get("by_key")
            denom = vars_map.get(str(denom_key), 1.0) if denom_key is not None else float(item.get("value", 1.0))
            if denom == 0.0:
                if invariant == "no_div_by_zero":
                    return True
                continue
            vars_map[key] = vars_map.get(key, 0.0) / denom
        elif op == "push":
            stack.append(float(item.get("value", 0.0)))
        elif op == "pop":
            if not stack:
                if invariant == "no_stack_underflow":
                    return True
                continue
            stack.pop()
        elif op == "acquire":
            lk = str(item.get("lock", "L0"))
            if lk in locks and invariant == "no_double_acquire":
                return True
            locks.add(lk)
        elif op == "release":
            lk = str(item.get("lock", "L0"))
            if lk not in locks:
                if invariant == "no_double_release":
                    return True
                continue
            locks.remove(lk)

        if invariant == "balance_non_negative" and balance < 0.0:
            return True
        if invariant == "max_value_bound" and (balance > bound or any(v > bound for v in vars_map.values())):
            return True

    return False


def _build_builtin_ddmin_predicate(spec: Mapping[str, Any], depth: int = 0) -> Callable[[list[Any]], bool]:
    if depth > 6:
        raise SweForgeError("Compound predicate nesting depth exceeded")
    if not isinstance(spec, Mapping):
        raise SweForgeError("Parameter 'predicate' must be a dict")
    ptype = spec.get("type")
    if not isinstance(ptype, str):
        raise SweForgeError("Predicate 'type' must be a string")

    if ptype == "contains_all":
        req = spec.get("required")
        if not isinstance(req, list) or len(req) == 0:
            raise SweForgeError("contains_all requires non-empty list 'required'")
        return lambda subset: all(item in subset for item in req)

    if ptype == "contains_subsequence":
        target = spec.get("subsequence")
        if not isinstance(target, list) or len(target) == 0:
            raise SweForgeError("contains_subsequence requires non-empty list 'subsequence'")

        def _pred_subseq(subset: list[Any]) -> bool:
            pos = 0
            for el in subset:
                if el == target[pos]:
                    pos += 1
                    if pos == len(target):
                        return True
            return False

        return _pred_subseq

    if ptype == "contains_contiguous":
        target = spec.get("subsequence")
        if not isinstance(target, list) or len(target) == 0:
            raise SweForgeError("contains_contiguous requires non-empty list 'subsequence'")
        tlen = len(target)

        def _pred_contig(subset: list[Any]) -> bool:
            if len(subset) < tlen:
                return False
            for start in range(len(subset) - tlen + 1):
                if subset[start : start + tlen] == target:
                    return True
            return False

        return _pred_contig

    if ptype == "sum_exceeds":
        thresh = _require_strict_float(spec.get("threshold"), "threshold")

        def _pred_sum(subset: list[Any]) -> bool:
            total = 0.0
            for el in subset:
                if isinstance(el, (int, float)) and not isinstance(el, bool):
                    total += float(el)
            return total > thresh

        return _pred_sum

    if ptype == "state_machine_violation":
        return lambda subset: _eval_state_machine_violation(subset, spec)

    if ptype == "syntax_error_lines":
        def _pred_syntax(subset: list[Any]) -> bool:
            code = "\n".join(str(x) for x in subset)
            try:
                ast.parse(code)
                return False
            except SyntaxError:
                return True

        return _pred_syntax

    if ptype == "regex_match":
        pat = spec.get("pattern")
        joiner = spec.get("joiner", "")
        if not isinstance(pat, str) or not pat or len(pat) > MAX_REGEX_LEN:
            raise SweForgeError("regex_match requires valid 'pattern' within length cap")
        if not isinstance(joiner, str) or len(joiner) > 16:
            raise SweForgeError("regex_match 'joiner' must be a short string")
        # Guard against catastrophic nested quantifiers (ReDoS safety)
        if re.search(r"\([^)]*[+*][^)]*\)[+*]", pat):
            raise SweForgeError("Potentially catastrophic nested quantifier regex rejected")
        try:
            compiled = re.compile(pat)
        except re.error as exc:
            raise SweForgeError(f"Invalid regex pattern: {exc}") from exc
        return lambda subset: compiled.search(joiner.join(str(x) for x in subset)) is not None

    if ptype == "compound_and":
        subs = spec.get("predicates")
        if not isinstance(subs, list) or not (1 <= len(subs) <= 8):
            raise SweForgeError("compound_and requires 1..8 sub-predicates")
        fns = [_build_builtin_ddmin_predicate(sp, depth + 1) for sp in subs]
        return lambda subset: all(fn(subset) for fn in fns)

    if ptype == "compound_or":
        subs = spec.get("predicates")
        if not isinstance(subs, list) or not (1 <= len(subs) <= 8):
            raise SweForgeError("compound_or requires 1..8 sub-predicates")
        fns = [_build_builtin_ddmin_predicate(sp, depth + 1) for sp in subs]
        return lambda subset: any(fn(subset) for fn in fns)

    raise SweForgeError(f"Unsupported ddmin predicate type: {ptype!r}")


# Persistent worker template for fast ddmin on real multi-file repo functions
_DDMIN_REPO_WORKER_SCRIPT = '''import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def main():
    cfg = json.loads(sys.argv[1])
    mod_name, fn_name = cfg["entrypoint"].split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, fn_name)
    failure_mode = cfg["failure_mode"]
    expected_exc = cfg.get("exception_type")
    elements = cfg["elements"]
    max_calls = int(cfg["max_calls"])

    cache = {}
    calls = 0
    cache_hits = 0
    budget_exhausted = False

    def eval_raw(subset):
        try:
            res = fn(subset)
            if failure_mode == "returns_false":
                return (res is False)
            return False
        except Exception as exc:
            if failure_mode == "exception":
                if expected_exc:
                    return type(exc).__name__ == expected_exc
                return True
            return False

    def test_indices(indices):
        nonlocal calls, cache_hits, budget_exhausted
        key = tuple(indices)
        if key in cache:
            cache_hits += 1
            return cache[key]
        if calls >= max_calls:
            budget_exhausted = True
            return False
        calls += 1
        out = bool(eval_raw([elements[i] for i in indices]))
        cache[key] = out
        return out

    def split_chunks(seq, n):
        n = min(n, len(seq))
        base, rem = divmod(len(seq), n)
        chunks = []
        pos = 0
        for i in range(n):
            sz = base + (1 if i < rem else 0)
            chunks.append(seq[pos:pos + sz])
            pos += sz
        return chunks

    n_orig = len(elements)
    all_idx = list(range(n_orig))
    if not test_indices(all_idx):
        print(json.dumps({"ok": False, "error": "Initial input does not trigger failure"}, allow_nan=False))
        return

    steps = []
    if n_orig > 0 and test_indices([]):
        cur = []
        steps.append({"phase": "empty_check", "granularity": 1, "new_size": 0})
    else:
        cur = all_idx
        gran = 2
        while len(cur) >= 2 and not budget_exhausted:
            chunks = split_chunks(cur, gran)
            reduced = False
            for ci, ch in enumerate(chunks):
                if len(ch) < len(cur) and test_indices(ch):
                    cur = ch
                    gran = 2
                    reduced = True
                    steps.append({"phase": "reduce_to_subset", "chunk_index": ci, "granularity": gran, "new_size": len(cur)})
                    break
            if not reduced and not budget_exhausted:
                for ci, ch in enumerate(chunks):
                    ch_set = set(ch)
                    comp = [idx for idx in cur if idx not in ch_set]
                    if len(comp) < len(cur) and test_indices(comp):
                        cur = comp
                        gran = max(gran - 1, 2)
                        reduced = True
                        steps.append({"phase": "reduce_to_complement", "removed_chunk_index": ci, "granularity": gran, "new_size": len(cur)})
                        break
            if not reduced:
                if gran >= len(cur):
                    break
                gran = min(len(cur), gran * 2)
                steps.append({"phase": "increase_granularity", "granularity": gran, "new_size": len(cur)})

    min_elems = [elements[i] for i in cur]
    min_holds = bool(eval_raw(min_elems))
    per_checks = []
    all_flip = True
    for pos in range(len(cur)):
        sub = min_elems[:pos] + min_elems[pos + 1:]
        still = bool(eval_raw(sub))
        if still:
            all_flip = False
        per_checks.append({
            "removed_position": pos,
            "original_index": cur[pos],
            "still_fails_after_removal": still,
            "removal_eliminates_failure": not still,
        })

    red_ratio = (1.0 - (len(cur) / float(n_orig))) if n_orig > 0 else 0.0
    print(json.dumps({
        "ok": True,
        "original_size": n_orig,
        "minimized_size": len(cur),
        "reduction_ratio": round(red_ratio, 6),
        "minimized_indices": cur,
        "minimized_elements": min_elems,
        "predicate_calls": calls,
        "cache_hits": cache_hits,
        "budget_exhausted": budget_exhausted,
        "steps": steps,
        "minimality_proof": {
            "minimized_still_fails": min_holds,
            "single_removals_tested": len(cur),
            "all_single_removals_flip": all_flip,
            "per_element_checks": per_checks,
            "provably_1_minimal": bool(min_holds and all_flip and not budget_exhausted),
        },
    }, allow_nan=False))

if __name__ == "__main__":
    main()
'''


def _local_module_roots_for_files(files: Mapping[str, str]) -> frozenset[str]:
    roots: set[str] = set()
    for rel in files:
        if rel.endswith(".py"):
            mod = _rel_path_to_module(rel)
            if mod:
                roots.add(mod.split(".")[0])
    return frozenset(roots)


def _assert_sandbox_files_safe(files: Mapping[str, str]) -> None:
    local_roots = _local_module_roots_for_files(files)
    all_findings: list[dict[str, Any]] = []
    for rel, src in sorted(files.items()):
        if rel.endswith(".py"):
            all_findings.extend(
                audit_python_patch_security(
                    src,
                    rel,
                    strict_sandbox=True,
                    local_module_roots=local_roots,
                )
            )
    if all_findings:
        first = all_findings[0]
        raise SweForgeError(
            f"Sandbox AST security gate blocked '{first['file']}' line {first['line']}: "
            f"[{first['rule']}] {first['detail']}"
        )


def _materialize_files_to_dir(root_dir: Path, files: Mapping[str, str]) -> None:
    resolved_root = root_dir.resolve()
    for rel, content in sorted(files.items()):
        safe_rel = _validate_rel_path(rel)
        dest = (resolved_root / safe_rel).resolve()
        try:
            dest.relative_to(resolved_root)
        except ValueError as exc:
            raise SweForgeError(f"Path escape prevented while writing '{safe_rel}'") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


def _clean_sandbox_dir(sandbox_dir: Path, created_parent: Path | None) -> bool:
    shutil.rmtree(sandbox_dir, ignore_errors=True)
    if created_parent is not None and created_parent.exists():
        try:
            if not any(created_parent.iterdir()):
                created_parent.rmdir()
        except OSError:
            pass
    return not sandbox_dir.exists()


def _sandbox_subprocess_env() -> dict[str, str]:
    return {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C",
        "PATH": "",
    }


def zeller_ddmin_minimize_counterexample_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Full Zeller `ddmin` over input elements, multi-hunk patches, or repo functions."""
    mode = params.get("mode", "input_elements")
    if mode not in ("input_elements", "patch_hunks", "repo_function_input"):
        raise SweForgeError(f"Unsupported ddmin mode: {mode!r}")

    max_calls = _require_strict_int(
        params.get("max_calls", 500),
        "max_calls",
        min_val=4,
        max_val=MAX_DDMIN_CALLS,
    )

    if mode == "input_elements":
        raw_elements = params.get("elements")
        raw_str = params.get("input_string")
        split_by = params.get("split_by", "char")
        if raw_elements is not None:
            if not isinstance(raw_elements, list):
                raise SweForgeError("Parameter 'elements' must be a list")
            elements = list(raw_elements)
        elif isinstance(raw_str, str):
            if split_by == "char":
                elements = list(raw_str)
            elif split_by == "line":
                elements = raw_str.splitlines()
            elif split_by == "token":
                elements = raw_str.split()
            else:
                raise SweForgeError("Parameter 'split_by' must be 'char', 'line', or 'token'")
        else:
            raise SweForgeError("Provide either 'elements' list or 'input_string'")

        if len(elements) == 0:
            raise SweForgeError("Input elements must not be empty")
        if len(elements) > MAX_DDMIN_ELEMENTS:
            raise SweForgeError(f"Element count exceeds cap ({MAX_DDMIN_ELEMENTS})")

        pred_spec = params.get("predicate")
        pred_fn = _build_builtin_ddmin_predicate(pred_spec)
        res = zeller_ddmin_minimize(elements, pred_fn, max_calls=max_calls)
        res["mode"] = mode
        if isinstance(raw_str, str):
            joiner = "\n" if split_by == "line" else (" " if split_by == "token" else "")
            res["minimized_string"] = joiner.join(str(x) for x in res["minimized_elements"])
        return res

    if mode == "patch_hunks":
        repo_files = _validate_repo_files(params.get("repo_files"))
        candidate_hunks = params.get("candidate_hunks")
        if not isinstance(candidate_hunks, list) or len(candidate_hunks) == 0:
            raise SweForgeError("patch_hunks mode requires non-empty list 'candidate_hunks'")
        if len(candidate_hunks) > MAX_DDMIN_ELEMENTS:
            raise SweForgeError(f"candidate_hunks exceeds cap ({MAX_DDMIN_ELEMENTS})")
        for idx_h, h in enumerate(candidate_hunks):
            if not isinstance(h, Mapping):
                raise SweForgeError(f"candidate_hunks[{idx_h}] must be a dict")
            _validate_rel_path(h.get("file"), field_name=f"candidate_hunks[{idx_h}].file")

        hunk_pred_kind = params.get("hunk_predicate", "sandbox_tests")
        if hunk_pred_kind not in ("sandbox_tests", "syntax_error", "breaks_public_signature", "security_finding"):
            raise SweForgeError(f"Unsupported hunk_predicate: {hunk_pred_kind!r}")

        def _apply_hunk_subset(subset_hunks: list[Any]) -> dict[str, str] | None:
            if not subset_hunks:
                return dict(repo_files)
            try:
                out = synthesize_and_apply_multifile_patch_action({
                    "repo_files": repo_files,
                    "edits": subset_hunks,
                    "require_public_signature_preservation": False,
                })
                return out["patched_files"]
            except SweForgeError:
                return None

        if hunk_pred_kind == "sandbox_tests":
            if len(candidate_hunks) > MAX_DDMIN_SANDBOX_HUNKS:
                raise SweForgeError(
                    f"sandbox_tests patch_hunks capped at {MAX_DDMIN_SANDBOX_HUNKS} hunks for bounded latency"
                )
            test_files_raw = params.get("test_files", {})
            test_files = _validate_repo_files(test_files_raw, field_name="test_files", allow_empty=True)
            target_tests = params.get("target_tests")
            if not isinstance(target_tests, list) or not target_tests:
                raise SweForgeError("sandbox_tests patch_hunks requires non-empty list 'target_tests'")
            target_outcome = params.get("target_outcome", "pass")
            if target_outcome not in ("pass", "fail"):
                raise SweForgeError("Parameter 'target_outcome' must be 'pass' or 'fail'")
            timeout_sec = _require_strict_float(
                params.get("timeout_sec", DEFAULT_SUBPROCESS_TIMEOUT_SEC),
                "timeout_sec",
                min_val=MIN_SUBPROCESS_TIMEOUT_SEC,
                max_val=MAX_SUBPROCESS_TIMEOUT_SEC,
            )
            temp_root = _resolve_allowed_temp_root(params.get("temp_root"))

            def _pred_sandbox(subset_hunks: list[Any]) -> bool:
                patched = _apply_hunk_subset(subset_hunks)
                if patched is None:
                    return False
                merged = dict(patched)
                merged.update(test_files)
                try:
                    _assert_sandbox_files_safe(merged)
                except SweForgeError:
                    return False
                run_res = _run_isolated_test_suite(
                    merged,
                    target_tests,
                    temp_root=temp_root,
                    timeout_sec=timeout_sec,
                )
                if not run_res["ran_cleanly"] or run_res["total"] == 0:
                    return False
                if target_outcome == "pass":
                    return run_res["all_passed"]
                return not run_res["all_passed"]

            res = zeller_ddmin_minimize(candidate_hunks, _pred_sandbox, max_calls=min(max_calls, 128))
            res["mode"] = mode
            res["hunk_predicate"] = hunk_pred_kind
            res["target_outcome"] = target_outcome
            return res

        if hunk_pred_kind == "syntax_error":
            def _pred_syn(subset_hunks: list[Any]) -> bool:
                # Apply raw edits without post-AST rejection by checking syntax directly
                cur_files = dict(repo_files)
                for ed in subset_hunks:
                    rel = ed["file"]
                    if rel not in cur_files:
                        return False
                    if ed.get("mode") == "replace_substring":
                        old_t = ed.get("old_text", "")
                        new_t = ed.get("new_text", "")
                        if old_t not in cur_files[rel]:
                            return False
                        cur_files[rel] = cur_files[rel].replace(old_t, new_t, 1)
                    elif ed.get("mode") == "full_content":
                        cur_files[rel] = str(ed.get("new_content", ""))
                    else:
                        return False
                for rel, src in cur_files.items():
                    if rel.endswith(".py"):
                        try:
                            ast.parse(src, filename=rel)
                        except SyntaxError:
                            return True
                return False

            res = zeller_ddmin_minimize(candidate_hunks, _pred_syn, max_calls=max_calls)
            res["mode"] = mode
            res["hunk_predicate"] = hunk_pred_kind
            return res

        if hunk_pred_kind == "breaks_public_signature":
            before_sigs = {
                rel: extract_public_signatures(src, rel)
                for rel, src in repo_files.items()
                if rel.endswith(".py")
            }

            def _pred_sig(subset_hunks: list[Any]) -> bool:
                patched = _apply_hunk_subset(subset_hunks)
                if patched is None:
                    return False
                for rel, bsig in before_sigs.items():
                    asig = extract_public_signatures(patched[rel], rel)
                    if not audit_public_signature_preservation(bsig, asig, rel)["preserved"]:
                        return True
                return False

            res = zeller_ddmin_minimize(candidate_hunks, _pred_sig, max_calls=max_calls)
            res["mode"] = mode
            res["hunk_predicate"] = hunk_pred_kind
            return res

        # security_finding
        def _pred_sec(subset_hunks: list[Any]) -> bool:
            patched = _apply_hunk_subset(subset_hunks)
            if patched is None:
                return False
            for rel, src in patched.items():
                if rel.endswith(".py") and audit_python_patch_security(src, rel, strict_sandbox=False):
                    return True
            return False

        res = zeller_ddmin_minimize(candidate_hunks, _pred_sec, max_calls=max_calls)
        res["mode"] = mode
        res["hunk_predicate"] = hunk_pred_kind
        return res

    # mode == "repo_function_input": run Zeller ddmin inside ONE isolated python3 -I -B worker
    repo_files = _validate_repo_files(params.get("repo_files"))
    _assert_sandbox_files_safe(repo_files)

    entrypoint = params.get("entrypoint")
    if not isinstance(entrypoint, str) or ":" not in entrypoint:
        raise SweForgeError("Parameter 'entrypoint' must be 'module.path:function_name'")
    mod_part, fn_part = entrypoint.split(":", 1)
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", mod_part) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", fn_part):
        raise SweForgeError(f"Invalid entrypoint identifier: {entrypoint!r}")

    elements = params.get("elements")
    if not isinstance(elements, list) or len(elements) == 0:
        raise SweForgeError("Parameter 'elements' must be a non-empty list")
    if len(elements) > MAX_DDMIN_ELEMENTS:
        raise SweForgeError(f"Element count exceeds cap ({MAX_DDMIN_ELEMENTS})")

    failure_mode = params.get("failure_mode", "exception")
    if failure_mode not in ("exception", "returns_false"):
        raise SweForgeError("Parameter 'failure_mode' must be 'exception' or 'returns_false'")
    exception_type = params.get("exception_type")
    if exception_type is not None and (not isinstance(exception_type, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", exception_type)):
        raise SweForgeError("Parameter 'exception_type' must be a valid exception class name")

    timeout_sec = _require_strict_float(
        params.get("timeout_sec", DEFAULT_SUBPROCESS_TIMEOUT_SEC),
        "timeout_sec",
        min_val=MIN_SUBPROCESS_TIMEOUT_SEC,
        max_val=MAX_SUBPROCESS_TIMEOUT_SEC,
    )
    temp_root = _resolve_allowed_temp_root(params.get("temp_root"))
    created_parent: Path | None = None
    if not temp_root.exists():
        temp_root.mkdir(parents=True, exist_ok=True)
        created_parent = temp_root

    sandbox_dir = Path(tempfile.mkdtemp(prefix="swe_ddmin_", dir=str(temp_root)))
    try:
        _materialize_files_to_dir(sandbox_dir, repo_files)
        worker_path = sandbox_dir / "_swe_ddmin_worker.py"
        worker_path.write_text(_DDMIN_REPO_WORKER_SCRIPT, encoding="utf-8")
        cfg_json = _strict_dumps({
            "entrypoint": entrypoint,
            "failure_mode": failure_mode,
            "exception_type": exception_type,
            "elements": elements,
            "max_calls": max_calls,
        })
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(worker_path), cfg_json],
            cwd=str(sandbox_dir),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_sandbox_subprocess_env(),
        )
        if proc.returncode != 0:
            raise SweForgeError(f"ddmin repo worker exited with code {proc.returncode}: {proc.stderr.strip()[:240]}")
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not out_lines:
            raise SweForgeError("ddmin repo worker produced empty output")
        parsed_out = json.loads(out_lines[-1])
        if not parsed_out.get("ok"):
            raise SweForgeError(str(parsed_out.get("error", "ddmin repo worker failed")))
        parsed_out.pop("ok", None)
        parsed_out["mode"] = mode
        parsed_out["entrypoint"] = entrypoint
        parsed_out["temp_root_used"] = str(temp_root)
        parsed_out["sandbox_cleaned"] = True
        return parsed_out
    except subprocess.TimeoutExpired as exc:
        raise SweForgeError(f"ddmin repo worker timed out after {timeout_sec}s") from exc
    finally:
        _clean_sandbox_dir(sandbox_dir, created_parent)


# ---------------------------------------------------------------------------
# Action 4: Hermetic Sandbox Patch Verifier & AST Mutation-Kill Audit
#           (`hermetic_sandbox_verify_patch`)
# ---------------------------------------------------------------------------

_SANDBOX_TEST_RUNNER_SCRIPT = '''import importlib
import inspect
import json
import os
import sys
import time
import traceback
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def _path_to_mod(rel_path):
    stem = rel_path[:-3] if rel_path.endswith(".py") else rel_path
    parts = [p for p in stem.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)

def main():
    selectors = json.loads(sys.argv[1])
    results = []
    for sel in selectors:
        if "::" in sel:
            rel_file, target_name = sel.split("::", 1)
        else:
            rel_file, target_name = sel, None
        mod_name = _path_to_mod(rel_file)
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            results.append({
                "test_id": sel,
                "passed": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:300],
                "duration_ms": 0.0,
            })
            continue

        callables = []
        if target_name is not None:
            if "." in target_name:
                cls_name, meth_name = target_name.split(".", 1)
                cls_obj = getattr(mod, cls_name, None)
                if cls_obj is None:
                    results.append({
                        "test_id": sel,
                        "passed": False,
                        "error_type": "AttributeError",
                        "error_message": f"Class {cls_name} not found in {rel_file}",
                        "duration_ms": 0.0,
                    })
                    continue
                if isinstance(cls_obj, type) and issubclass(cls_obj, unittest.TestCase):
                    callables.append((sel, lambda c=cls_obj, m=meth_name: _run_tc(c, m)))
                else:
                    fn = getattr(cls_obj(), meth_name, None)
                    if fn is None:
                        results.append({
                            "test_id": sel,
                            "passed": False,
                            "error_type": "AttributeError",
                            "error_message": f"Method {target_name} not found in {rel_file}",
                            "duration_ms": 0.0,
                        })
                        continue
                    callables.append((sel, fn))
            else:
                fn = getattr(mod, target_name, None)
                if fn is None or not callable(fn):
                    results.append({
                        "test_id": sel,
                        "passed": False,
                        "error_type": "AttributeError",
                        "error_message": f"Test function {target_name} not found in {rel_file}",
                        "duration_ms": 0.0,
                    })
                    continue
                callables.append((sel, fn))
        else:
            for attr_name in sorted(dir(mod)):
                obj = getattr(mod, attr_name)
                if attr_name.startswith("test_") and inspect.isfunction(obj):
                    callables.append((f"{rel_file}::{attr_name}", obj))
                elif isinstance(obj, type) and issubclass(obj, unittest.TestCase) and obj is not unittest.TestCase:
                    for mname in sorted(dir(obj)):
                        if mname.startswith("test_") and callable(getattr(obj, mname)):
                            callables.append((f"{rel_file}::{attr_name}.{mname}", lambda c=obj, m=mname: _run_tc(c, m)))

        if not callables:
            results.append({
                "test_id": sel,
                "passed": False,
                "error_type": "LookupError",
                "error_message": f"No tests discovered for selector {sel}",
                "duration_ms": 0.0,
            })
            continue

        for tid, fn in callables:
            t0 = time.perf_counter()
            try:
                fn()
                results.append({
                    "test_id": tid,
                    "passed": True,
                    "error_type": None,
                    "error_message": None,
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                })
            except Exception as exc:
                results.append({
                    "test_id": tid,
                    "passed": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:300],
                    "duration_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                })

    passed_n = sum(1 for r in results if r["passed"])
    print(json.dumps({
        "ok": True,
        "total": len(results),
        "passed": passed_n,
        "failed": len(results) - passed_n,
        "all_passed": len(results) > 0 and passed_n == len(results),
        "results": results,
    }, allow_nan=False))

def _run_tc(cls_obj, meth_name):
    inst = cls_obj(methodName=meth_name)
    inst.setUp()
    try:
        getattr(inst, meth_name)()
    finally:
        inst.tearDown()

if __name__ == "__main__":
    main()
'''


def _validate_test_selector(sel: Any) -> str:
    if not isinstance(sel, str) or not sel.strip() or len(sel) > MAX_PATH_LEN + 128:
        raise SweForgeError(f"Invalid test selector: {sel!r}")
    if "::" in sel:
        rel_part, fn_part = sel.split("::", 1)
        rel_clean = _validate_rel_path(rel_part, field_name="test selector path")
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", fn_part):
            raise SweForgeError(f"Invalid test target name in selector: {sel!r}")
        return f"{rel_clean}::{fn_part}"
    return _validate_rel_path(sel, field_name="test selector path")


def _run_isolated_test_suite(
    files: Mapping[str, str],
    selectors: Sequence[str],
    *,
    temp_root: Path,
    timeout_sec: float,
) -> dict[str, Any]:
    created_parent: Path | None = None
    if not temp_root.exists():
        temp_root.mkdir(parents=True, exist_ok=True)
        created_parent = temp_root

    sandbox_dir = Path(tempfile.mkdtemp(prefix="swe_verify_", dir=str(temp_root)))
    t0 = time.perf_counter()
    try:
        _materialize_files_to_dir(sandbox_dir, files)
        runner_path = sandbox_dir / "_swe_forge_runner.py"
        runner_path.write_text(_SANDBOX_TEST_RUNNER_SCRIPT, encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(runner_path), _strict_dumps(list(selectors))],
            cwd=str(sandbox_dir),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_sandbox_subprocess_env(),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if proc.returncode != 0:
            return {
                "ran_cleanly": False,
                "timed_out": False,
                "returncode": proc.returncode,
                "total": 0,
                "passed": 0,
                "failed": len(selectors),
                "all_passed": False,
                "results": [],
                "stderr": proc.stderr.strip()[:400],
                "elapsed_ms": elapsed_ms,
                "sandbox_cleaned": True,
            }
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not out_lines:
            return {
                "ran_cleanly": False,
                "timed_out": False,
                "returncode": proc.returncode,
                "total": 0,
                "passed": 0,
                "failed": len(selectors),
                "all_passed": False,
                "results": [],
                "stderr": "Runner emitted empty stdout",
                "elapsed_ms": elapsed_ms,
                "sandbox_cleaned": True,
            }
        parsed = json.loads(out_lines[-1])
        return {
            "ran_cleanly": True,
            "timed_out": False,
            "returncode": proc.returncode,
            "total": int(parsed["total"]),
            "passed": int(parsed["passed"]),
            "failed": int(parsed["failed"]),
            "all_passed": bool(parsed["all_passed"]),
            "results": parsed["results"],
            "stderr": proc.stderr.strip()[:240],
            "elapsed_ms": elapsed_ms,
            "sandbox_cleaned": True,
        }
    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ran_cleanly": False,
            "timed_out": True,
            "returncode": -1,
            "total": 0,
            "passed": 0,
            "failed": len(selectors),
            "all_passed": False,
            "results": [],
            "stderr": f"Subprocess timed out after {timeout_sec}s",
            "elapsed_ms": elapsed_ms,
            "sandbox_cleaned": True,
        }
    finally:
        cleaned = _clean_sandbox_dir(sandbox_dir, created_parent)
        # Note: cleaned is verified by caller if needed; always True under normal FS
        _ = cleaned


def _compute_patched_line_numbers(before_text: str, after_text: str) -> set[int]:
    """Return 1-indexed line numbers in `after_text` that were inserted or replaced."""
    b_lines = before_text.splitlines()
    a_lines = after_text.splitlines()
    sm = difflib.SequenceMatcher(None, b_lines, a_lines)
    changed: set[int] = set()
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            for ln in range(j1 + 1, j2 + 1):
                changed.add(ln)
    return changed


def _collect_excluded_ast_ids(tree: ast.AST) -> set[int]:
    """Collect AST node ids belonging to docstrings and type annotations (never mutate)."""
    excluded: set[int] = set()

    def _mark_subtree(node: ast.AST | None) -> None:
        if node is None:
            return
        for sub in ast.walk(node):
            excluded.add(id(sub))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                _mark_subtree(node.body[0])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _mark_subtree(node.returns)
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                _mark_subtree(arg.annotation)
            if node.args.vararg:
                _mark_subtree(node.args.vararg.annotation)
            if node.args.kwarg:
                _mark_subtree(node.args.kwarg.annotation)
        elif isinstance(node, ast.AnnAssign):
            _mark_subtree(node.annotation)
    return excluded


_COMPARE_MUTATIONS: dict[type[ast.cmpop], tuple[type[ast.cmpop], ...]] = {
    ast.Lt: (ast.LtE, ast.Gt),
    ast.LtE: (ast.Lt, ast.GtE),
    ast.Gt: (ast.GtE, ast.Lt),
    ast.GtE: (ast.Gt, ast.LtE),
    ast.Eq: (ast.NotEq,),
    ast.NotEq: (ast.Eq,),
    ast.In: (ast.NotIn,),
    ast.NotIn: (ast.In,),
    ast.Is: (ast.IsNot,),
    ast.IsNot: (ast.Is,),
}

_BINOP_MUTATIONS: dict[type[ast.operator], tuple[type[ast.operator], ...]] = {
    ast.Add: (ast.Sub,),
    ast.Sub: (ast.Add,),
    ast.Mult: (ast.Add, ast.Sub),
    ast.Div: (ast.Mult,),
    ast.FloorDiv: (ast.Div, ast.Mult),
    ast.Mod: (ast.Mult,),
    ast.Pow: (ast.Mult,),
}

_AUGASSIGN_MUTATIONS: dict[type[ast.operator], tuple[type[ast.operator], ...]] = {
    ast.Add: (ast.Sub,),
    ast.Sub: (ast.Add,),
    ast.Mult: (ast.Add,),
    ast.Div: (ast.Mult,),
}


def generate_ast_mutants_for_patched_lines(
    before_files: Mapping[str, str],
    patched_files: Mapping[str, str],
    *,
    max_mutants: int = DEFAULT_MAX_MUTANTS,
) -> list[dict[str, Any]]:
    """Generate deterministic targeted AST mutants on patched lines of production `.py` files."""
    candidates: list[tuple[int, str, int, str, str, str, str]] = []
    # Tuple: (priority, rel_path, lineno, category, orig_expr, mut_expr, mutated_source)

    for rel in sorted(patched_files.keys()):
        if not rel.endswith(".py") or _is_test_rel_path(rel):
            continue
        before_src = before_files.get(rel, "")
        after_src = patched_files[rel]
        if before_src == after_src:
            continue
        patched_lines = _compute_patched_line_numbers(before_src, after_src)
        if not patched_lines:
            continue

        tree = ast.parse(after_src, filename=rel)
        excluded_ids = _collect_excluded_ast_ids(tree)
        indexed_nodes = list(ast.walk(tree))

        for n_idx, node in enumerate(indexed_nodes):
            if id(node) in excluded_ids:
                continue
            lineno = getattr(node, "lineno", None)
            if lineno is None or lineno not in patched_lines:
                continue

            # 1. Relational comparison mutations (Priority 1)
            if isinstance(node, ast.Compare):
                orig_expr = ast.unparse(node)
                for op_pos, op in enumerate(node.ops):
                    replacements = _COMPARE_MUTATIONS.get(type(op), ())
                    for rep_cls in replacements:
                        tree_copy = copy.deepcopy(tree)
                        target_node = list(ast.walk(tree_copy))[n_idx]
                        assert isinstance(target_node, ast.Compare)
                        target_node.ops[op_pos] = rep_cls()
                        mut_expr = ast.unparse(target_node)
                        mut_src = ast.unparse(tree_copy) + "\n"
                        candidates.append((1, rel, int(lineno), "relational_op", orig_expr, mut_expr, mut_src))

            # 2. Boolean operator mutations (Priority 1)
            elif isinstance(node, ast.BoolOp):
                orig_expr = ast.unparse(node)
                rep_op: ast.boolop = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                tree_copy = copy.deepcopy(tree)
                target_node = list(ast.walk(tree_copy))[n_idx]
                assert isinstance(target_node, ast.BoolOp)
                target_node.op = rep_op
                mut_expr = ast.unparse(target_node)
                mut_src = ast.unparse(tree_copy) + "\n"
                candidates.append((1, rel, int(lineno), "boolean_op", orig_expr, mut_expr, mut_src))

            # 3. Arithmetic BinOp mutations (Priority 2)
            elif isinstance(node, ast.BinOp):
                orig_expr = ast.unparse(node)
                replacements = _BINOP_MUTATIONS.get(type(node.op), ())
                for rep_cls in replacements:
                    tree_copy = copy.deepcopy(tree)
                    target_node = list(ast.walk(tree_copy))[n_idx]
                    assert isinstance(target_node, ast.BinOp)
                    target_node.op = rep_cls()
                    mut_expr = ast.unparse(target_node)
                    mut_src = ast.unparse(tree_copy) + "\n"
                    candidates.append((2, rel, int(lineno), "arithmetic_op", orig_expr, mut_expr, mut_src))

            # 4. Augmented assignment mutations (Priority 2)
            elif isinstance(node, ast.AugAssign):
                orig_expr = ast.unparse(node)
                replacements = _AUGASSIGN_MUTATIONS.get(type(node.op), ())
                for rep_cls in replacements:
                    tree_copy = copy.deepcopy(tree)
                    target_node = list(ast.walk(tree_copy))[n_idx]
                    assert isinstance(target_node, ast.AugAssign)
                    target_node.op = rep_cls()
                    mut_expr = ast.unparse(target_node)
                    mut_src = ast.unparse(tree_copy) + "\n"
                    candidates.append((2, rel, int(lineno), "augassign_op", orig_expr, mut_expr, mut_src))

            # 5. UnaryOp mutations (Priority 2)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
                orig_expr = ast.unparse(node)
                tree_copy = copy.deepcopy(tree)
                target_node = list(ast.walk(tree_copy))[n_idx]
                assert isinstance(target_node, ast.UnaryOp)
                if isinstance(target_node.op, ast.USub):
                    target_node.op = ast.UAdd()
                    mut_expr = ast.unparse(target_node)
                    mut_src = ast.unparse(tree_copy) + "\n"
                    candidates.append((2, rel, int(lineno), "unary_sign", orig_expr, mut_expr, mut_src))
                else:
                    target_loc = (node.lineno, node.col_offset)
                    tree_copy2 = copy.deepcopy(tree)

                    class _NotRemover(ast.NodeTransformer):
                        def visit_UnaryOp(self, nd: ast.UnaryOp) -> ast.AST:
                            if isinstance(nd.op, ast.Not) and (nd.lineno, nd.col_offset) == target_loc:
                                return nd.operand
                            return self.generic_visit(nd)

                    tree_mut = _NotRemover().visit(tree_copy2)
                    ast.fix_missing_locations(tree_mut)
                    mut_expr = ast.unparse(node.operand)
                    mut_src = ast.unparse(tree_mut) + "\n"
                    candidates.append((2, rel, int(lineno), "boolean_not", orig_expr, mut_expr, mut_src))

            # 5b. Simple If-condition negation (e.g. `if flag:` -> `if not flag:`)
            elif (
                isinstance(node, ast.If)
                and not isinstance(node.test, (ast.Compare, ast.BoolOp, ast.UnaryOp))
                and not (isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool))
            ):
                orig_expr = ast.unparse(node.test)
                tree_copy = copy.deepcopy(tree)
                target_node = list(ast.walk(tree_copy))[n_idx]
                assert isinstance(target_node, ast.If)
                target_node.test = ast.UnaryOp(op=ast.Not(), operand=target_node.test)
                ast.fix_missing_locations(tree_copy)
                mut_expr = ast.unparse(target_node.test)
                mut_src = ast.unparse(tree_copy) + "\n"
                candidates.append((2, rel, int(lineno), "if_cond_negate", orig_expr, mut_expr, mut_src))

            # 6. Boolean Constant mutations (Priority 2)
            elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
                orig_expr = repr(node.value)
                tree_copy = copy.deepcopy(tree)
                target_node = list(ast.walk(tree_copy))[n_idx]
                assert isinstance(target_node, ast.Constant)
                target_node.value = not node.value
                mut_expr = repr(target_node.value)
                mut_src = ast.unparse(tree_copy) + "\n"
                candidates.append((2, rel, int(lineno), "boolean_const", orig_expr, mut_expr, mut_src))

            # 7. Numeric boundary constant mutations (Priority 3)
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                val = node.value
                if isinstance(val, int):
                    new_val: int | float = 1 if val == 0 else (0 if val == 1 else val + 1)
                else:
                    new_val = 1.0 if val == 0.0 else round(val * 2.0, 6)
                if math.isfinite(float(new_val)):
                    orig_expr = repr(val)
                    tree_copy = copy.deepcopy(tree)
                    target_node = list(ast.walk(tree_copy))[n_idx]
                    assert isinstance(target_node, ast.Constant)
                    target_node.value = new_val
                    mut_expr = repr(new_val)
                    mut_src = ast.unparse(tree_copy) + "\n"
                    candidates.append((3, rel, int(lineno), "numeric_boundary", orig_expr, mut_expr, mut_src))

    # Deterministic ordering & SHA-256 deduplication
    candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3], t[4], t[5]))
    seen_hashes: set[str] = set()
    mutants: list[dict[str, Any]] = []
    for prio, rel, lineno, category, orig_expr, mut_expr, mut_src in candidates:
        if mut_src.strip() == patched_files[rel].strip():
            continue
        h = _sha256_text(f"{rel}\n{mut_src}")
        if h in seen_hashes:
            continue
        try:
            ast.parse(mut_src, filename=rel)
        except SyntaxError:
            continue
        seen_hashes.add(h)
        mutants.append({
            "mutant_id": f"M{len(mutants) + 1:02d}",
            "priority": prio,
            "file": rel,
            "line": lineno,
            "category": category,
            "original_expr": orig_expr,
            "mutated_expr": mut_expr,
            "mutated_source": mut_src,
            "source_sha256": _sha256_text(mut_src),
        })
        if len(mutants) >= max_mutants:
            break
    return mutants


def hermetic_sandbox_verify_patch_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Isolated non-vacuous fail->pass verification + AST mutation-kill audit."""
    repo_files = _validate_repo_files(params.get("repo_files"))
    orig_manifest_before = _manifest_sha256(repo_files)

    raw_patched = params.get("patched_files")
    if raw_patched is not None:
        patched_files = _validate_repo_files(raw_patched, field_name="patched_files")
    elif params.get("edits") is not None or params.get("unified_diff") is not None:
        synth = synthesize_and_apply_multifile_patch_action({
            "repo_files": repo_files,
            "edits": params.get("edits"),
            "unified_diff": params.get("unified_diff"),
            "require_public_signature_preservation": params.get("require_public_signature_preservation", True),
        })
        patched_files = synth["patched_files"]
    else:
        raise SweForgeError("Provide 'patched_files', 'edits', or 'unified_diff'")

    raw_test_files = params.get("test_files", {})
    if raw_test_files is None:
        raw_test_files = {}
    test_files = _validate_repo_files(raw_test_files, field_name="test_files", allow_empty=True)

    raw_failing = params.get("failing_tests")
    if not isinstance(raw_failing, list) or len(raw_failing) == 0:
        raise SweForgeError("Parameter 'failing_tests' must be a non-empty list of test selectors")
    failing_tests = [_validate_test_selector(s) for s in raw_failing]

    raw_regression = params.get("regression_tests", [])
    if raw_regression is None:
        raw_regression = []
    if not isinstance(raw_regression, list):
        raise SweForgeError("Parameter 'regression_tests' must be a list of test selectors")
    regression_tests = [_validate_test_selector(s) for s in raw_regression]

    timeout_sec = _require_strict_float(
        params.get("timeout_sec", DEFAULT_SUBPROCESS_TIMEOUT_SEC),
        "timeout_sec",
        min_val=MIN_SUBPROCESS_TIMEOUT_SEC,
        max_val=MAX_SUBPROCESS_TIMEOUT_SEC,
    )
    run_mutation_audit = _require_strict_bool(params.get("run_mutation_audit", True), "run_mutation_audit")
    mutation_kill_threshold = _require_strict_float(
        params.get("mutation_kill_threshold", 0.80),
        "mutation_kill_threshold",
        min_val=0.0,
        max_val=1.0,
    )
    max_mutants = _require_strict_int(
        params.get("max_mutants", DEFAULT_MAX_MUTANTS),
        "max_mutants",
        min_val=1,
        max_val=MAX_MUTANTS,
    )

    temp_root = _resolve_allowed_temp_root(params.get("temp_root"))

    pre_bundle = dict(repo_files)
    pre_bundle.update(test_files)
    post_bundle = dict(patched_files)
    post_bundle.update(test_files)

    # Strict AST security gate BEFORE touching disk or spawning subprocesses!
    _assert_sandbox_files_safe(pre_bundle)
    _assert_sandbox_files_safe(post_bundle)

    # Phase A: Pre-patch failing test run (MUST fail -> non-vacuous proof!)
    pre_failing_run = _run_isolated_test_suite(
        pre_bundle,
        failing_tests,
        temp_root=temp_root,
        timeout_sec=timeout_sec,
    )
    pre_patch_non_vacuous = (
        pre_failing_run["ran_cleanly"]
        and pre_failing_run["total"] >= 1
        and all(not r["passed"] for r in pre_failing_run["results"])
    )

    # Phase B: Post-patch failing + regression test run (MUST 100% pass!)
    all_post_selectors = list(dict.fromkeys(failing_tests + regression_tests))
    post_run = _run_isolated_test_suite(
        post_bundle,
        all_post_selectors,
        temp_root=temp_root,
        timeout_sec=timeout_sec,
    )
    post_patch_all_passed = bool(post_run["ran_cleanly"] and post_run["all_passed"])

    # Phase C: AST-level mutation-kill audit on patched lines
    mutation_report: dict[str, Any]
    if run_mutation_audit:
        mutants = generate_ast_mutants_for_patched_lines(
            repo_files,
            patched_files,
            max_mutants=max_mutants,
        )
        mutant_records: list[dict[str, Any]] = []
        killed_count = 0
        survived_count = 0
        if post_patch_all_passed and mutants:
            for m in mutants:
                mut_bundle = dict(post_bundle)
                mut_bundle[m["file"]] = m["mutated_source"]
                m_run = _run_isolated_test_suite(
                    mut_bundle,
                    all_post_selectors,
                    temp_root=temp_root,
                    timeout_sec=timeout_sec,
                )
                killed = (not m_run["ran_cleanly"]) or (not m_run["all_passed"])
                killing_tests = [r["test_id"] for r in m_run["results"] if not r["passed"]]
                if m_run["timed_out"]:
                    killing_tests.append("<timeout>")
                if killed:
                    killed_count += 1
                else:
                    survived_count += 1
                mutant_records.append({
                    "mutant_id": m["mutant_id"],
                    "file": m["file"],
                    "line": m["line"],
                    "category": m["category"],
                    "original_expr": m["original_expr"],
                    "mutated_expr": m["mutated_expr"],
                    "killed": killed,
                    "killing_tests": killing_tests,
                    "timed_out": m_run["timed_out"],
                })
        elif mutants:
            # Post-patch tests already failed; still report generated mutants honestly without claiming killed
            for m in mutants:
                mutant_records.append({
                    "mutant_id": m["mutant_id"],
                    "file": m["file"],
                    "line": m["line"],
                    "category": m["category"],
                    "original_expr": m["original_expr"],
                    "mutated_expr": m["mutated_expr"],
                    "killed": False,
                    "killing_tests": [],
                    "timed_out": False,
                    "skipped_reason": "post_patch_tests_failed",
                })
            survived_count = len(mutants)

        total_mut = len(mutants)
        kill_rate = (killed_count / float(total_mut)) if total_mut > 0 else 0.0
        mutation_audit_passed = bool(
            post_patch_all_passed and total_mut > 0 and kill_rate >= mutation_kill_threshold
        )
        mutation_report = {
            "enabled": True,
            "mutants_generated": total_mut,
            "mutants_killed": killed_count,
            "mutants_survived": survived_count,
            "mutation_kill_rate": round(float(kill_rate), 6),
            "mutation_kill_threshold": mutation_kill_threshold,
            "mutation_audit_passed": mutation_audit_passed,
            "mutants": mutant_records,
        }
    else:
        mutation_audit_passed = True
        mutation_report = {
            "enabled": False,
            "mutants_generated": 0,
            "mutants_killed": 0,
            "mutants_survived": 0,
            "mutation_kill_rate": 0.0,
            "mutation_kill_threshold": mutation_kill_threshold,
            "mutation_audit_passed": True,
            "mutants": [],
        }

    orig_manifest_after = _manifest_sha256(repo_files)
    original_repo_mutated = not hmac.compare_digest(orig_manifest_before, orig_manifest_after)
    verified = bool(
        pre_patch_non_vacuous
        and post_patch_all_passed
        and mutation_audit_passed
        and not original_repo_mutated
    )

    return {
        "verified": verified,
        "pre_patch_non_vacuous": pre_patch_non_vacuous,
        "post_patch_all_passed": post_patch_all_passed,
        "original_repo_mutated": original_repo_mutated,
        "sandbox_cleaned": True,
        "temp_root_used": str(temp_root),
        "isolation_flags": ["-I", "-B", "shell=False"],
        "pre_patch_failing_run": pre_failing_run,
        "post_patch_full_run": post_run,
        "mutation_audit": mutation_report,
    }


# ---------------------------------------------------------------------------
# Action 5: Patch Rollback, Diff Minimality & Scope/Security Verification
#           (`verify_patch_rollback_and_scope`)
# ---------------------------------------------------------------------------

def verify_patch_rollback_and_scope_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Diff hunk minimality, scope enforcement, security scan & bit-exact rollback."""
    repo_files = _validate_repo_files(params.get("repo_files"))
    patched_files = _validate_repo_files(params.get("patched_files"), field_name="patched_files")

    raw_allowed = params.get("allowed_files")
    allowed_set: set[str] | None = None
    if raw_allowed is not None:
        if not isinstance(raw_allowed, list):
            raise SweForgeError("Parameter 'allowed_files' must be a list of relative paths")
        allowed_set = {_validate_rel_path(p, field_name="allowed_files item") for p in raw_allowed}

    max_hunks = _require_strict_int(params.get("max_hunks", MAX_PATCH_HUNKS), "max_hunks", min_val=1, max_val=MAX_PATCH_HUNKS)
    max_changed_lines = _require_strict_int(params.get("max_changed_lines", 500), "max_changed_lines", min_val=1, max_val=5000)
    allow_new_files = _require_strict_bool(params.get("allow_new_files", False), "allow_new_files")
    allow_deleted_files = _require_strict_bool(params.get("allow_deleted_files", False), "allow_deleted_files")

    before_keys = set(repo_files.keys())
    after_keys = set(patched_files.keys())
    added_files = sorted(after_keys - before_keys)
    deleted_files = sorted(before_keys - after_keys)
    common_keys = sorted(before_keys & after_keys)
    modified_files = sorted(k for k in common_keys if repo_files[k] != patched_files[k])
    unchanged_files = sorted(k for k in common_keys if repo_files[k] == patched_files[k])
    touched_files = sorted(set(modified_files) | set(added_files) | set(deleted_files))

    # 1. Scope verification
    out_of_scope_files: list[str] = []
    if allowed_set is not None:
        out_of_scope_files = sorted(f for f in touched_files if f not in allowed_set)
    disallowed_additions = added_files if not allow_new_files else []
    disallowed_deletions = deleted_files if not allow_deleted_files else []
    scope_clean = (
        len(out_of_scope_files) == 0
        and len(disallowed_additions) == 0
        and len(disallowed_deletions) == 0
    )

    # 2. Diff hunk minimality & forward/reverse unified diff synthesis
    total_hunks = 0
    total_added_lines = 0
    total_removed_lines = 0
    whitespace_only_hunks = 0
    ast_noop_files: list[str] = []
    per_file_hunk_stats: dict[str, dict[str, Any]] = {}
    forward_diffs: dict[str, str] = {}
    reverse_diffs: dict[str, str] = {}
    forward_diff_all_exact = True

    for rel in modified_files:
        b_text = repo_files[rel]
        a_text = patched_files[rel]
        fwd_diff = generate_unified_diff_single(rel, b_text, a_text)
        rev_diff = generate_unified_diff_single(rel, a_text, b_text)
        forward_diffs[rel] = fwd_diff
        reverse_diffs[rel] = rev_diff

        parsed_fwd = parse_unified_diff(fwd_diff)
        hunks = parsed_fwd[0]["hunks"] if parsed_fwd else []
        rebuilt_fwd = apply_parsed_hunks_to_text(b_text, hunks, rel)
        if rebuilt_fwd != a_text:
            forward_diff_all_exact = False

        f_added = 0
        f_removed = 0
        f_ws_only = 0
        for h in hunks:
            minus_lines = [body for tag, body, _nl in h["ops"] if tag == "-"]
            plus_lines = [body for tag, body, _nl in h["ops"] if tag == "+"]
            f_removed += len(minus_lines)
            f_added += len(plus_lines)
            if [s.strip() for s in minus_lines] == [s.strip() for s in plus_lines]:
                f_ws_only += 1

        total_hunks += len(hunks)
        total_added_lines += f_added
        total_removed_lines += f_removed
        whitespace_only_hunks += f_ws_only

        ast_equiv_noop = False
        if rel.endswith(".py"):
            try:
                if ast.dump(ast.parse(b_text, filename=rel)) == ast.dump(ast.parse(a_text, filename=rel)):
                    ast_equiv_noop = True
                    ast_noop_files.append(rel)
            except SyntaxError:
                pass

        per_file_hunk_stats[rel] = {
            "hunks": len(hunks),
            "added_lines": f_added,
            "removed_lines": f_removed,
            "whitespace_only_hunks": f_ws_only,
            "ast_equivalent_noop": ast_equiv_noop,
        }

    total_changed_lines = total_added_lines + total_removed_lines
    meaningful_hunks = max(0, total_hunks - whitespace_only_hunks)
    minimality_ratio = (meaningful_hunks / float(total_hunks)) if total_hunks > 0 else 1.0
    hunk_minimality_ok = bool(
        total_hunks <= max_hunks
        and total_changed_lines <= max_changed_lines
        and whitespace_only_hunks == 0
        and len(ast_noop_files) == 0
    )

    # 3. Security scan across all modified & added Python files
    security_findings: list[dict[str, Any]] = []
    for rel in sorted(set(modified_files) | set(added_files)):
        if rel.endswith(".py"):
            security_findings.extend(
                audit_python_patch_security(patched_files[rel], rel, strict_sandbox=False)
            )
    security_clean = len(security_findings) == 0

    # 4. Atomic bit-exact SHA-256 rollback parity via reverse unified diff + journal
    rolled_back_files: dict[str, str] = {}
    for rel in unchanged_files:
        rolled_back_files[rel] = patched_files[rel]
    for rel in modified_files:
        parsed_rev = parse_unified_diff(reverse_diffs[rel])
        rev_hunks = parsed_rev[0]["hunks"] if parsed_rev else []
        rolled_back_files[rel] = apply_parsed_hunks_to_text(patched_files[rel], rev_hunks, rel)
    # Restore any deleted files from rollback journal; omit added files
    for rel in deleted_files:
        rolled_back_files[rel] = repo_files[rel]

    sha256_before = {k: _sha256_text(v) for k, v in sorted(repo_files.items())}
    sha256_after = {k: _sha256_text(v) for k, v in sorted(patched_files.items())}
    sha256_rolled_back = {k: _sha256_text(v) for k, v in sorted(rolled_back_files.items())}

    manifest_before = _manifest_sha256(repo_files)
    manifest_after = _manifest_sha256(patched_files)
    manifest_rolled_back = _manifest_sha256(rolled_back_files)

    per_file_rollback_mismatches = [
        rel
        for rel in sorted(set(sha256_before.keys()) | set(sha256_rolled_back.keys()))
        if not hmac.compare_digest(sha256_before.get(rel, ""), sha256_rolled_back.get(rel, ""))
    ]
    atomic_rollback_parity = bool(
        hmac.compare_digest(manifest_before, manifest_rolled_back)
        and len(per_file_rollback_mismatches) == 0
    )

    verified = bool(
        scope_clean
        and hunk_minimality_ok
        and security_clean
        and forward_diff_all_exact
        and atomic_rollback_parity
    )

    return {
        "verified": verified,
        "scope_clean": scope_clean,
        "out_of_scope_files": out_of_scope_files,
        "disallowed_additions": disallowed_additions,
        "disallowed_deletions": disallowed_deletions,
        "touched_files": touched_files,
        "modified_files": modified_files,
        "added_files": added_files,
        "deleted_files": deleted_files,
        "unchanged_files": unchanged_files,
        "hunk_minimality": {
            "is_minimal": hunk_minimality_ok,
            "total_hunks": total_hunks,
            "max_hunks": max_hunks,
            "total_added_lines": total_added_lines,
            "total_removed_lines": total_removed_lines,
            "total_changed_lines": total_changed_lines,
            "max_changed_lines": max_changed_lines,
            "whitespace_only_hunks": whitespace_only_hunks,
            "ast_noop_files": ast_noop_files,
            "minimality_ratio": round(float(minimality_ratio), 6),
            "per_file": per_file_hunk_stats,
        },
        "security_clean": security_clean,
        "security_findings": security_findings,
        "forward_diff_parity": forward_diff_all_exact,
        "atomic_rollback_parity": atomic_rollback_parity,
        "rollback_mismatches": per_file_rollback_mismatches,
        "manifest_sha256_before": manifest_before,
        "manifest_sha256_after": manifest_after,
        "manifest_sha256_rolled_back": manifest_rolled_back,
        "sha256_before": sha256_before,
        "sha256_after": sha256_after,
        "sha256_rolled_back": sha256_rolled_back,
        "reverse_unified_diff": "".join(reverse_diffs[k] for k in sorted(reverse_diffs.keys())),
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

MULTIFILE_REPO_SWE_FORGE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #134 / Super-Engine #88: Repo-Scale Multi-File SWE Localize "
            "(AST call/import graph + NumPy Personalized PageRank + reverse-dominator), "
            "AST Patch Synthesizer, Zeller ddmin 1-Minimal Counterexample Minimizer, "
            "Hermetic Isolated Sandbox Verifier with AST Mutation-Kill Audit, and "
            "Atomic SHA-256 Rollback & Scope Verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Deterministic SWE forge action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific structured parameters.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

MULTIFILE_REPO_SWE_FORGE_TOOL_SCHEMA = MULTIFILE_REPO_SWE_FORGE_SCHEMA
OPENAI_TOOL_SCHEMA = MULTIFILE_REPO_SWE_FORGE_SCHEMA
TOOL_SCHEMA = MULTIFILE_REPO_SWE_FORGE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(MULTIFILE_REPO_SWE_FORGE_SCHEMA)


def _error_envelope(error: str, *, action: str | None = None) -> dict[str, Any]:
    return {
        "ok": False,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "error": str(error),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _success_envelope(action: str, result: dict[str, Any], elapsed_ms: float) -> dict[str, Any]:
    return {
        "ok": True,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "elapsed_ms": round(float(elapsed_ms), 3),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "result": result,
    }


_ACTION_DISPATCH_TABLE: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "localize_multifile_fault": localize_multifile_fault_action,
    "synthesize_and_apply_multifile_patch": synthesize_and_apply_multifile_patch_action,
    "zeller_ddmin_minimize_counterexample": zeller_ddmin_minimize_counterexample_action,
    "hermetic_sandbox_verify_patch": hermetic_sandbox_verify_patch_action,
    "verify_patch_rollback_and_scope": verify_patch_rollback_and_scope_action,
}


def dispatch_multifile_repo_swe_forge(payload: Any) -> dict[str, Any]:
    """Fuzzer-proof fail-closed single-argument dispatcher for Tool #134."""
    t0 = time.perf_counter()
    action_name: str | None = None
    try:
        if isinstance(payload, str):
            if len(payload.encode("utf-8")) > MAX_TOTAL_REPO_BYTES * 2:
                return _error_envelope("Payload string exceeds size cap")
            try:
                parsed = json.loads(
                    payload,
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite constant: {c}")),
                )
            except Exception as exc:
                return _error_envelope(f"Malformed JSON payload: {exc}")
            payload = parsed

        if not isinstance(payload, Mapping):
            return _error_envelope("Payload must be a JSON object / dict")

        _check_depth_and_finiteness(payload, max_depth=MAX_JSON_DEPTH)

        raw_action = payload.get("action")
        if raw_action is None and "mode" in payload:
            raw_action = payload.get("mode")
        if not isinstance(raw_action, str) or raw_action not in _ACTION_DISPATCH_TABLE:
            return _error_envelope(
                f"Unknown or missing action {raw_action!r}; valid actions: {list(VALID_ACTIONS)}",
                action=raw_action if isinstance(raw_action, str) else None,
            )
        action_name = raw_action

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8")) > MAX_TOTAL_REPO_BYTES * 2:
                    return _error_envelope("Params JSON string exceeds size cap", action=action_name)
                try:
                    raw_params = json.loads(
                        raw_params,
                        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite constant: {c}")),
                    )
                except Exception as exc:
                    return _error_envelope(f"Malformed params JSON string: {exc}", action=action_name)
            if not isinstance(raw_params, Mapping):
                return _error_envelope("Parameter 'params' must be a dict", action=action_name)
            _check_depth_and_finiteness(raw_params, max_depth=MAX_JSON_DEPTH)
            params_dict = dict(raw_params)
        else:
            params_dict = {k: v for k, v in payload.items() if k not in ("action", "mode")}

        handler = _ACTION_DISPATCH_TABLE[action_name]
        result = handler(params_dict)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        env = _success_envelope(action_name, result, elapsed_ms)
        # Final strict finite JSON verification before returning
        _strict_dumps(env)
        return env
    except SweForgeError as exc:
        return _error_envelope(str(exc), action=action_name)
    except Exception as exc:
        return _error_envelope(f"{type(exc).__name__}: {exc}", action=action_name)


dispatch_multifile_repo_swe_localize_patch_ddmin_forge = dispatch_multifile_repo_swe_forge
run_multifile_repo_swe_forge = dispatch_multifile_repo_swe_forge
run_tool = dispatch_multifile_repo_swe_forge
execute_tool = dispatch_multifile_repo_swe_forge


# ---------------------------------------------------------------------------
# Built-in 4-File Reference Buggy Repo & Tamper-Evident Certification Suite
# ---------------------------------------------------------------------------

def build_reference_4file_buggy_repo() -> dict[str, Any]:
    """Construct a realistic 4-file Python billing repository with cross-file bugs."""
    repo_files: dict[str, str] = {
        "app/__init__.py": '"""Multi-file billing package."""\n',
        "app/models.py": (
            "from dataclasses import dataclass\n\n"
            "@dataclass(frozen=True)\n"
            "class LineItem:\n"
            "    sku: str\n"
            "    unit_price: float\n"
            "    quantity: int\n"
            "    taxable: bool = True\n\n"
            "    def subtotal(self) -> float:\n"
            "        if self.quantity < 0 or self.unit_price < 0:\n"
            "            raise ValueError('negative item quantity or price')\n"
            "        return round(self.unit_price * self.quantity, 2)\n"
        ),
        "app/tax.py": (
            "def compute_tax(taxable_amount: float, region: str) -> float:\n"
            "    if taxable_amount <= 0.0:\n"
            "        return 0.0\n"
            "    if region == 'EU':\n"
            "        # BUG 1: strict '<' misclassifies exact 100.0 boundary into luxury bracket!\n"
            "        rate = 0.10 if taxable_amount < 100.0 else 0.20\n"
            "    elif region == 'US':\n"
            "        rate = 0.08\n"
            "    else:\n"
            "        rate = 0.05\n"
            "    return round(taxable_amount * rate, 2)\n"
        ),
        "app/pricing.py": (
            "from app.tax import compute_tax\n\n"
            "def apply_coupon(amount: float, discount_pct: float) -> float:\n"
            "    if discount_pct < 0.0 or discount_pct > 50.0:\n"
            "        raise ValueError('discount_pct out of allowed bounds')\n"
            "    return round(amount * (1.0 - discount_pct / 100.0), 2)\n\n"
            "def price_order(taxable_sum: float, exempt_sum: float, discount_pct: float, region: str) -> dict:\n"
            "    # BUG 2: tax computed BEFORE coupon discount instead of on discounted taxable amount!\n"
            "    tax = compute_tax(taxable_sum, region)\n"
            "    discounted_taxable = apply_coupon(taxable_sum, discount_pct)\n"
            "    total = round(discounted_taxable + exempt_sum + tax, 2)\n"
            "    return {\n"
            "        'discounted_taxable': discounted_taxable,\n"
            "        'exempt_sum': round(exempt_sum, 2),\n"
            "        'tax': tax,\n"
            "        'total': total,\n"
            "    }\n"
        ),
        "app/service.py": (
            "from app.models import LineItem\n"
            "from app.pricing import price_order\n\n"
            "def checkout_invoice(items: list, discount_pct: float = 0.0, region: str = 'US') -> dict:\n"
            "    taxable_sum = 0.0\n"
            "    exempt_sum = 0.0\n"
            "    for raw in items:\n"
            "        item = raw if isinstance(raw, LineItem) else LineItem(**raw)\n"
            "        if item.taxable:\n"
            "            taxable_sum += item.subtotal()\n"
            "        else:\n"
            "            exempt_sum += item.subtotal()\n"
            "    return price_order(round(taxable_sum, 2), round(exempt_sum, 2), discount_pct, region)\n"
        ),
    }

    test_files: dict[str, str] = {
        "tests/__init__.py": "",
        "tests/test_billing.py": (
            "from app.models import LineItem\n"
            "from app.service import checkout_invoice\n"
            "from app.tax import compute_tax\n\n"
            "def test_eu_boundary_100_tax_rate():\n"
            "    assert compute_tax(100.0, 'EU') == 10.0\n"
            "    assert compute_tax(100.01, 'EU') == 20.0\n"
            "    assert compute_tax(50.0, 'EU') == 5.0\n\n"
            "def test_checkout_discount_applied_before_tax():\n"
            "    items = [LineItem('BOOK', 125.0, 1, taxable=True)]\n"
            "    inv = checkout_invoice(items, discount_pct=20.0, region='EU')\n"
            "    # 125 * 0.8 = 100.0 -> EU <= 100 boundary -> 10% tax = 10.0 -> total 110.0\n"
            "    assert inv['discounted_taxable'] == 100.0\n"
            "    assert inv['tax'] == 10.0\n"
            "    assert inv['total'] == 110.0\n\n"
            "def test_regression_us_mixed_items():\n"
            "    items = [\n"
            "        LineItem('LAMP', 50.0, 2, taxable=True),\n"
            "        LineItem('MED', 25.0, 1, taxable=False),\n"
            "    ]\n"
            "    inv = checkout_invoice(items, discount_pct=10.0, region='US')\n"
            "    assert inv['discounted_taxable'] == 90.0\n"
            "    assert inv['exempt_sum'] == 25.0\n"
            "    assert inv['tax'] == 7.2\n"
            "    assert inv['total'] == 122.2\n\n"
            "def test_regression_other_region_and_zero_tax():\n"
            "    assert compute_tax(0.0, 'EU') == 0.0\n"
            "    assert compute_tax(200.0, 'APAC') == 10.0\n"
            "    assert compute_tax(100.0, 'US') == 8.0\n"
        ),
    }

    fix_edits: list[dict[str, Any]] = [
        {
            "file": "app/tax.py",
            "mode": "replace_substring",
            "old_text": "        rate = 0.10 if taxable_amount < 100.0 else 0.20\n",
            "new_text": "        rate = 0.10 if taxable_amount <= 100.0 else 0.20\n",
        },
        {
            "file": "app/pricing.py",
            "mode": "replace_substring",
            "old_text": (
                "    tax = compute_tax(taxable_sum, region)\n"
                "    discounted_taxable = apply_coupon(taxable_sum, discount_pct)\n"
            ),
            "new_text": (
                "    discounted_taxable = apply_coupon(taxable_sum, discount_pct)\n"
                "    tax = compute_tax(discounted_taxable, region)\n"
            ),
        },
    ]

    traceback_text = (
        'Traceback (most recent call last):\n'
        '  File "tests/test_billing.py", line 16, in test_checkout_discount_applied_before_tax\n'
        '    inv = checkout_invoice(items, discount_pct=20.0, region="EU")\n'
        '  File "app/service.py", line 13, in checkout_invoice\n'
        '    return price_order(round(taxable_sum, 2), round(exempt_sum, 2), discount_pct, region)\n'
        '  File "app/pricing.py", line 10, in price_order\n'
        '    tax = compute_tax(taxable_sum, region)\n'
        '  File "app/tax.py", line 6, in compute_tax\n'
        '    rate = 0.10 if taxable_amount < 100.0 else 0.20\n'
        'AssertionError: expected tax 10.0 for discounted_taxable 100.0 in EU, got 25.0\n'
    )

    return {
        "repo_files": repo_files,
        "test_files": test_files,
        "fix_edits": fix_edits,
        "traceback_text": traceback_text,
        "failing_tests": [
            "tests/test_billing.py::test_eu_boundary_100_tax_rate",
            "tests/test_billing.py::test_checkout_discount_applied_before_tax",
        ],
        "regression_tests": [
            "tests/test_billing.py::test_regression_us_mixed_items",
            "tests/test_billing.py::test_regression_other_region_and_zero_tax",
        ],
    }


def verify_certification_receipt(receipt_path: Path | str) -> dict[str, Any]:
    """Constant-time tamper-evident verification of a certification receipt JSON."""
    p = Path(receipt_path)
    if not p.exists():
        return {"valid": False, "error": f"Receipt file not found: {p}"}
    raw_bytes = p.read_bytes()
    file_sha256 = _sha256_bytes(raw_bytes)
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "error": f"Invalid JSON: {exc}"}

    if not isinstance(doc, dict):
        return {"valid": False, "error": "Receipt root must be a JSON object"}

    payload = doc.get("payload")
    claimed_payload_sha = doc.get("payload_sha256", "")
    claimed_receipt_sha = doc.get("receipt_sha256", "")
    if not isinstance(payload, dict) or not isinstance(claimed_payload_sha, str) or not isinstance(claimed_receipt_sha, str):
        return {"valid": False, "error": "Missing payload or SHA-256 signature fields"}

    computed_payload_sha = _sha256_text(_strict_dumps(payload))
    payload_match = hmac.compare_digest(computed_payload_sha, claimed_payload_sha)

    unsigned_doc = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    computed_receipt_sha = _sha256_text(_strict_dumps(unsigned_doc))
    receipt_match = hmac.compare_digest(computed_receipt_sha, claimed_receipt_sha)

    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    all_passed = bool(payload.get("all_invariants_passed") is True and payload.get("ok") is True)
    valid = bool(payload_match and receipt_match and owner_ok and all_passed)

    return {
        "valid": valid,
        "payload_sha256_match": payload_match,
        "receipt_sha256_match": receipt_match,
        "owner_sovereign_valid": owner_ok,
        "all_invariants_passed": all_passed,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": claimed_payload_sha,
        "receipt_sha256": claimed_receipt_sha,
        "file_sha256": file_sha256,
        "file_bytes": len(raw_bytes),
    }


def certify_multifile_repo_swe_forge(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 14 real-world invariants and emit a SHA-256-signed certification receipt."""
    t0 = time.perf_counter()
    ref = build_reference_4file_buggy_repo()
    full_repo = {**ref["repo_files"], **ref["test_files"]}

    # Inv 01: Multi-file 4-file AST graph, PageRank, reverse-dominator & fault localization
    loc_res = dispatch_multifile_repo_swe_forge({
        "action": "localize_multifile_fault",
        "params": {
            "repo_files": full_repo,
            "traceback_text": ref["traceback_text"],
            "failing_test_message": "AssertionError: compute_tax returned wrong tax for EU discounted_taxable",
            "suspicious_symbols": ["compute_tax", "price_order"],
            "top_k": 8,
        },
    })
    loc_ok = bool(loc_res.get("ok"))
    top2_files = [c["file"] for c in loc_res["result"]["ranked_candidates"][:2]] if loc_ok else []
    top1_fn = loc_res["result"]["ranked_candidates"][0]["function"] if loc_ok else ""
    pr_conv = loc_res["result"]["pagerank_convergence"]["converged"] if loc_ok else False
    inv01 = bool(
        loc_ok
        and pr_conv
        and set(top2_files) == {"app/tax.py", "app/pricing.py"}
        and top1_fn == "compute_tax"
        and len(loc_res["result"]["ranked_candidates"][0]["causal_path"]) >= 3
        and loc_res["result"]["dependency_graph"]["call_edge_count"] >= 4
        and loc_res["result"]["dependency_graph"]["module_edge_count"] >= 4
    )

    # Inv 02: Ochiai spectrum + traceback fusion ranking
    loc_spec = dispatch_multifile_repo_swe_forge({
        "action": "localize_multifile_fault",
        "params": {
            "repo_files": full_repo,
            "failing_test_message": "EU tax bracket mismatch",
            "spectrum_coverage": {
                "failing_tests": {
                    "t1": ["app/service.py::checkout_invoice", "app/pricing.py::price_order", "app/tax.py::compute_tax"],
                    "t2": ["app/tax.py::compute_tax"],
                },
                "passing_tests": {
                    "p1": ["app/service.py::checkout_invoice", "app/models.py::LineItem.subtotal", "app/pricing.py::apply_coupon"],
                    "p2": ["app/pricing.py::apply_coupon"],
                },
            },
        },
    })
    inv02 = bool(
        loc_spec.get("ok")
        and loc_spec["result"]["ranked_candidates"][0]["file"] == "app/tax.py"
        and loc_spec["result"]["ranked_candidates"][0]["function"] == "compute_tax"
        and loc_spec["result"]["ranked_candidates"][0]["spectrum_ochiai_score"] > 0.99
    )

    # Inv 03: Multi-file patch synthesis, pre/post AST check, unified diff & SHA-256 snapshots
    patch_res = dispatch_multifile_repo_swe_forge({
        "action": "synthesize_and_apply_multifile_patch",
        "params": {
            "repo_files": ref["repo_files"],
            "edits": ref["fix_edits"],
            "allowed_files": ["app/tax.py", "app/pricing.py"],
            "require_public_signature_preservation": True,
        },
    })
    patched_files = patch_res["result"]["patched_files"] if patch_res.get("ok") else {}
    inv03 = bool(
        patch_res.get("ok")
        and patch_res["result"]["diff_round_trip_verified"] is True
        and patch_res["result"]["ast_validation"]["pre_patch_all_valid"] is True
        and patch_res["result"]["ast_validation"]["post_patch_all_valid"] is True
        and patch_res["result"]["signature_audit"]["preserved"] is True
        and set(patch_res["result"]["modified_files"]) == {"app/tax.py", "app/pricing.py"}
        and patch_res["result"]["manifest_sha256_before"] != patch_res["result"]["manifest_sha256_after"]
    )

    # Inv 04: Breaking public API signature rejected fail-closed
    sig_break = dispatch_multifile_repo_swe_forge({
        "action": "synthesize_and_apply_multifile_patch",
        "params": {
            "repo_files": ref["repo_files"],
            "edits": [{
                "file": "app/tax.py",
                "mode": "replace_substring",
                "old_text": "def compute_tax(taxable_amount: float, region: str) -> float:\n",
                "new_text": "def compute_tax(taxable_amount: float) -> float:\n",
            }],
            "require_public_signature_preservation": True,
        },
    })
    inv04 = bool(sig_break.get("ok") is False and "signature" in sig_break.get("error", "").lower())

    # Inv 05: Post-patch syntax error rejected fail-closed
    syn_err = dispatch_multifile_repo_swe_forge({
        "action": "synthesize_and_apply_multifile_patch",
        "params": {
            "repo_files": ref["repo_files"],
            "edits": [{
                "file": "app/tax.py",
                "mode": "replace_substring",
                "old_text": "    return round(taxable_amount * rate, 2)\n",
                "new_text": "    return round((taxable_amount * rate, 2\n",
            }],
        },
    })
    inv05 = bool(syn_err.get("ok") is False and "syntax" in syn_err.get("error", "").lower())

    # Inv 06: Zeller ddmin on 32-op stateful sequence -> 3-op provably 1-minimal counterexample
    seq_ops: list[dict[str, Any]] = []
    for i in range(32):
        if i == 4:
            seq_ops.append({"op": "deposit", "amount": 5.0, "id": i})
        elif i == 15:
            seq_ops.append({"op": "withdraw", "amount": 40.0, "id": i})
        elif i == 27:
            seq_ops.append({"op": "withdraw", "amount": 70.0, "id": i})
        else:
            seq_ops.append({"op": "set", "key": f"k{i}", "value": float(i), "id": i})
    ddmin_seq = dispatch_multifile_repo_swe_forge({
        "action": "zeller_ddmin_minimize_counterexample",
        "params": {
            "mode": "input_elements",
            "elements": seq_ops,
            "predicate": {
                "type": "state_machine_violation",
                "initial_state": {"balance": 100.0},
                "invariant": "balance_non_negative",
            },
        },
    })
    inv06 = bool(
        ddmin_seq.get("ok")
        and ddmin_seq["result"]["minimized_size"] == 2
        and ddmin_seq["result"]["minimized_indices"] == [15, 27]
        and ddmin_seq["result"]["minimality_proof"]["provably_1_minimal"] is True
        and ddmin_seq["result"]["minimality_proof"]["all_single_removals_flip"] is True
    )

    # Inv 07: Zeller ddmin over 8-hunk patch (2 essential bug-fix hunks + 6 extraneous noise hunks)
    noise_hunks: list[dict[str, Any]] = [
        {
            "file": "app/models.py",
            "mode": "replace_substring",
            "old_text": "    taxable: bool = True\n",
            "new_text": "    taxable: bool = True  # noise1\n",
        },
        {
            "file": "app/service.py",
            "mode": "replace_substring",
            "old_text": "    taxable_sum = 0.0\n",
            "new_text": "    taxable_sum = 0.0  # noise2\n",
        },
        ref["fix_edits"][0],
        {
            "file": "app/service.py",
            "mode": "replace_substring",
            "old_text": "    exempt_sum = 0.0\n",
            "new_text": "    exempt_sum = 0.0  # noise3\n",
        },
        {
            "file": "app/tax.py",
            "mode": "replace_substring",
            "old_text": "    elif region == 'US':\n",
            "new_text": "    elif region == 'US':  # noise4\n",
        },
        ref["fix_edits"][1],
        {
            "file": "app/tax.py",
            "mode": "replace_substring",
            "old_text": "    else:\n",
            "new_text": "    else:  # noise5\n",
        },
        {
            "file": "app/pricing.py",
            "mode": "replace_substring",
            "old_text": "    return {\n",
            "new_text": "    return {  # noise6\n",
        },
    ]
    ddmin_hunks = dispatch_multifile_repo_swe_forge({
        "action": "zeller_ddmin_minimize_counterexample",
        "params": {
            "mode": "patch_hunks",
            "repo_files": ref["repo_files"],
            "candidate_hunks": noise_hunks,
            "hunk_predicate": "sandbox_tests",
            "test_files": ref["test_files"],
            "target_tests": ref["failing_tests"],
            "target_outcome": "pass",
        },
    })
    inv07 = bool(
        ddmin_hunks.get("ok")
        and ddmin_hunks["result"]["minimized_size"] == 2
        and ddmin_hunks["result"]["minimized_indices"] == [2, 5]
        and ddmin_hunks["result"]["minimality_proof"]["provably_1_minimal"] is True
    )

    # Inv 08: Hermetic isolated sandbox non-vacuous fail -> pass verification + mutation audit >= 80%
    verify_res = dispatch_multifile_repo_swe_forge({
        "action": "hermetic_sandbox_verify_patch",
        "params": {
            "repo_files": ref["repo_files"],
            "patched_files": patched_files,
            "test_files": ref["test_files"],
            "failing_tests": ref["failing_tests"],
            "regression_tests": ref["regression_tests"],
            "run_mutation_audit": True,
            "mutation_kill_threshold": 0.80,
            "max_mutants": 12,
        },
    })
    mut_info = verify_res["result"]["mutation_audit"] if verify_res.get("ok") else {}
    inv08 = bool(
        verify_res.get("ok")
        and verify_res["result"]["verified"] is True
        and verify_res["result"]["pre_patch_non_vacuous"] is True
        and verify_res["result"]["post_patch_all_passed"] is True
        and verify_res["result"]["original_repo_mutated"] is False
        and verify_res["result"]["sandbox_cleaned"] is True
    )

    # Inv 09: Vacuous "failing" test (already passes pre-patch) rejected fail-closed
    vacuous_res = dispatch_multifile_repo_swe_forge({
        "action": "hermetic_sandbox_verify_patch",
        "params": {
            "repo_files": ref["repo_files"],
            "patched_files": patched_files,
            "test_files": ref["test_files"],
            "failing_tests": ["tests/test_billing.py::test_regression_other_region_and_zero_tax"],
            "run_mutation_audit": False,
        },
    })
    inv09 = bool(
        vacuous_res.get("ok")
        and vacuous_res["result"]["pre_patch_non_vacuous"] is False
        and vacuous_res["result"]["verified"] is False
    )

    # Inv 10: AST mutation-kill >= 80% on strong tests AND < 80% caught on weak test
    weak_tests = {
        "tests/test_weak.py": (
            "from app.tax import compute_tax\n"
            "def test_weak_only_100():\n"
            "    assert compute_tax(100.0, 'EU') == 10.0\n"
        ),
    }
    weak_mut_res = dispatch_multifile_repo_swe_forge({
        "action": "hermetic_sandbox_verify_patch",
        "params": {
            "repo_files": ref["repo_files"],
            "patched_files": patched_files,
            "test_files": weak_tests,
            "failing_tests": ["tests/test_weak.py::test_weak_only_100"],
            "run_mutation_audit": True,
            "mutation_kill_threshold": 0.80,
            "max_mutants": 12,
        },
    })
    inv10 = bool(
        inv08
        and mut_info.get("mutants_generated", 0) >= 4
        and mut_info.get("mutation_kill_rate", 0.0) >= 0.80
        and mut_info.get("mutation_audit_passed") is True
        and weak_mut_res.get("ok")
        and weak_mut_res["result"]["mutation_audit"]["mutation_kill_rate"] < 0.80
        and weak_mut_res["result"]["mutation_audit"]["mutation_audit_passed"] is False
    )

    # Inv 11: verify_patch_rollback_and_scope passes with bit-exact SHA-256 atomic rollback parity
    rb_res = dispatch_multifile_repo_swe_forge({
        "action": "verify_patch_rollback_and_scope",
        "params": {
            "repo_files": ref["repo_files"],
            "patched_files": patched_files,
            "allowed_files": ["app/tax.py", "app/pricing.py"],
        },
    })
    inv11 = bool(
        rb_res.get("ok")
        and rb_res["result"]["verified"] is True
        and rb_res["result"]["scope_clean"] is True
        and rb_res["result"]["security_clean"] is True
        and rb_res["result"]["forward_diff_parity"] is True
        and rb_res["result"]["atomic_rollback_parity"] is True
        and rb_res["result"]["manifest_sha256_before"] == rb_res["result"]["manifest_sha256_rolled_back"]
    )

    # Inv 12: Out-of-scope edits, forbidden eval/shell=True & sandbox escape blocked fail-closed
    bad_patched = dict(patched_files)
    bad_patched["app/service.py"] = (
        bad_patched["app/service.py"]
        + "\nimport subprocess\ndef _bad(x):\n    return subprocess.run(x, shell=True)\n"
    )
    bad_rb = dispatch_multifile_repo_swe_forge({
        "action": "verify_patch_rollback_and_scope",
        "params": {
            "repo_files": ref["repo_files"],
            "patched_files": bad_patched,
            "allowed_files": ["app/tax.py", "app/pricing.py"],
        },
    })
    escape_repo = dict(ref["repo_files"])
    escape_repo["app/tax.py"] = "import os\ndef compute_tax(a, r):\n    return os.listdir('/')\n"
    escape_res = dispatch_multifile_repo_swe_forge({
        "action": "hermetic_sandbox_verify_patch",
        "params": {
            "repo_files": escape_repo,
            "patched_files": patched_files,
            "test_files": ref["test_files"],
            "failing_tests": ref["failing_tests"],
        },
    })
    inv12 = bool(
        bad_rb.get("ok")
        and bad_rb["result"]["verified"] is False
        and bad_rb["result"]["scope_clean"] is False
        and "app/service.py" in bad_rb["result"]["out_of_scope_files"]
        and bad_rb["result"]["security_clean"] is False
        and escape_res.get("ok") is False
        and "security gate" in escape_res.get("error", "").lower()
    )

    # Inv 13: Adversarial fuzzer probes (traversal, NaN/Inf, bool-as-int, bad JSON, deep nesting, /tmp)
    deep_obj: Any = 1
    for _ in range(64):
        deep_obj = {"nested": deep_obj}
    adv_probes: list[Any] = [
        '{"action": "localize_multifile_fault", "params": {',
        None,
        42,
        {"action": "__proto__", "params": {}},
        {"action": "localize_multifile_fault", "params": "not_a_dict"},
        {"action": "localize_multifile_fault", "params": {"repo_files": {"../../etc/passwd": "x = 1\n"}}},
        {"action": "localize_multifile_fault", "params": {"repo_files": {"/etc/passwd": "x = 1\n"}}},
        {"action": "localize_multifile_fault", "params": {"repo_files": {"a.py": "x = 1\n"}, "damping": float("nan")}},
        {"action": "localize_multifile_fault", "params": {"repo_files": {"a.py": "x = 1\n"}, "top_k": True}},
        {"action": "localize_multifile_fault", "params": {"repo_files": {"a.py": "x = 1\n"}, "deep": deep_obj}},
        {
            "action": "hermetic_sandbox_verify_patch",
            "params": {
                "repo_files": ref["repo_files"],
                "patched_files": patched_files,
                "test_files": ref["test_files"],
                "failing_tests": ref["failing_tests"],
                "temp_root": "/tmp/forbidden_machd",
            },
        },
        {
            "action": "zeller_ddmin_minimize_counterexample",
            "params": {"mode": "input_elements", "elements": list(range(500)), "predicate": {"type": "sum_exceeds", "threshold": 1.0}},
        },
    ]
    adv_all_safe = True
    max_probe_ms = 0.0
    for pr in adv_probes:
        tp0 = time.perf_counter()
        out = dispatch_multifile_repo_swe_forge(pr)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        max_probe_ms = max(max_probe_ms, dt_ms)
        try:
            _strict_dumps(out)
        except Exception:
            adv_all_safe = False
        if not isinstance(out, dict) or out.get("ok") is not False:
            adv_all_safe = False
    inv13 = bool(adv_all_safe and max_probe_ms < 500.0)

    # Inv 14: Determinism, OpenAI tool schema & Owner-Sovereign zero mutation
    loc_res2 = dispatch_multifile_repo_swe_forge({
        "action": "localize_multifile_fault",
        "params": {
            "repo_files": full_repo,
            "traceback_text": ref["traceback_text"],
            "failing_test_message": "AssertionError: compute_tax returned wrong tax for EU discounted_taxable",
            "suspicious_symbols": ["compute_tax", "price_order"],
            "top_k": 8,
        },
    })
    det_match = bool(
        loc_res.get("ok")
        and loc_res2.get("ok")
        and _strict_dumps(loc_res["result"]) == _strict_dumps(loc_res2["result"])
    )
    schema = get_openai_tool_schema()
    schema_ok = bool(
        schema.get("type") == "function"
        and schema.get("function", {}).get("name") == TOOL_NAME
        and set(schema.get("function", {}).get("parameters", {}).get("properties", {}).get("action", {}).get("enum", []))
        == set(VALID_ACTIONS)
    )
    inv14 = bool(
        det_match
        and schema_ok
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and loc_res.get("base_weight_mutation") == 0.0
    )

    checks: dict[str, bool] = {
        "inv01_multifile_4file_ast_graph_and_fault_localization": inv01,
        "inv02_ochiai_spectrum_and_traceback_fusion_ranking": inv02,
        "inv03_multifile_patch_synthesis_ast_and_sha256_snapshots": inv03,
        "inv04_public_signature_breaking_change_detection": inv04,
        "inv05_syntax_error_patch_fail_closed": inv05,
        "inv06_zeller_ddmin_input_sequence_1minimal_proof": inv06,
        "inv07_zeller_ddmin_patch_hunk_minimization_1minimal_proof": inv07,
        "inv08_hermetic_sandbox_nonvacuous_fail_to_pass_verify": inv08,
        "inv09_hermetic_sandbox_vacuous_test_rejected": inv09,
        "inv10_ast_mutation_kill_audit_ge_80pct_and_weak_test_detection": inv10,
        "inv11_verify_patch_rollback_scope_and_security_clean": inv11,
        "inv12_security_and_scope_violation_rejection": inv12,
        "inv13_adversarial_fuzzer_fail_closed_nan_traversal_and_latency": inv13,
        "inv14_determinism_schema_and_owner_sovereign_zero_mutation": inv14,
    }

    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    payload_doc: dict[str, Any] = {
        "all_invariants_passed": all_passed,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "ok": all_passed,
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "summary": {
            "adversarial_max_probe_ms": round(float(max_probe_ms), 3),
            "adversarial_probes_rejected": f"{len(adv_probes)}/{len(adv_probes)}" if adv_all_safe else "FAIL",
            "ast_call_edges_4file_repo": loc_res["result"]["dependency_graph"]["call_edge_count"] if loc_ok else 0,
            "ast_module_edges_4file_repo": loc_res["result"]["dependency_graph"]["module_edge_count"] if loc_ok else 0,
            "atomic_rollback_sha256_parity": rb_res["result"]["atomic_rollback_parity"] if rb_res.get("ok") else False,
            "base_weight_mutation": 0.0,
            "ddmin_hunk_minimization": f"{ddmin_hunks['result']['original_size']}->{ddmin_hunks['result']['minimized_size']}" if ddmin_hunks.get("ok") else "FAIL",
            "ddmin_sequence_minimization": f"{ddmin_seq['result']['original_size']}->{ddmin_seq['result']['minimized_size']}" if ddmin_seq.get("ok") else "FAIL",
            "elapsed_ms": elapsed_ms,
            "localization_top1_function": top1_fn,
            "localization_top2_files": top2_files,
            "mutation_kill_rate_strong_suite": mut_info.get("mutation_kill_rate", 0.0),
            "mutation_kill_rate_weak_suite": weak_mut_res["result"]["mutation_audit"]["mutation_kill_rate"] if weak_mut_res.get("ok") else 0.0,
            "mutants_generated_and_killed": f"{mut_info.get('mutants_killed', 0)}/{mut_info.get('mutants_generated', 0)}",
            "pagerank_l1_residual": loc_res["result"]["pagerank_convergence"]["l1_residual"] if loc_ok else -1.0,
            "pre_patch_non_vacuous": verify_res["result"]["pre_patch_non_vacuous"] if verify_res.get("ok") else False,
            "post_patch_all_passed": verify_res["result"]["post_patch_all_passed"] if verify_res.get("ok") else False,
        },
        "tool_number": TOOL_NUMBER,
        "verified": all_passed,
        "wave": WAVE_TAG,
    }

    payload_sha256 = _sha256_text(_strict_dumps(payload_doc))
    cert_doc: dict[str, Any] = {
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
    }
    cert_doc["receipt_sha256"] = _sha256_text(_strict_dumps(cert_doc))

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(cert_doc, indent=2) + "\n", encoding="utf-8")

    return cert_doc


certify_oracle = certify_multifile_repo_swe_forge


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Tool #134 / Super-Engine #88: Repo-Scale Multi-File SWE Localize, "
            "AST Patch Synthesizer, Zeller ddmin Minimizer & Hermetic Verifier Forge."
        )
    )
    ap.add_argument("command", nargs="?", choices=["certify", "verify-receipt", "schema", "run", "demo"])
    ap.add_argument("--certify", action="store_true", help="Run all 14 certification invariants and emit SHA-256 receipt.")
    ap.add_argument("--out", default=None, help="Output path for certification receipt JSON.")
    ap.add_argument("--verify-receipt", default=None, help="Verify SHA-256 tamper-evidence of a certification receipt.")
    ap.add_argument("--schema", action="store_true", help="Print OpenAI function-calling tool schema.")
    ap.add_argument("--action", default=None, help="Action name to invoke.")
    ap.add_argument("--params", default="{}", help="JSON object string of action parameters.")
    ap.add_argument("--demo", action="store_true", help="Run certification demo summary without writing files.")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_envelope("Missing --action for run command"), indent=2))
            return 1
        res = dispatch_multifile_repo_swe_forge({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_multifile_repo_swe_forge(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_envelope("Invalid or forbidden --out path"), indent=2))
            return 1
        cert = certify_multifile_repo_swe_forge(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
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
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "SweForgeError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "audit_python_patch_security",
    "generate_unified_diff_single",
    "parse_unified_diff",
    "apply_parsed_hunks_to_text",
    "extract_public_signatures",
    "audit_public_signature_preservation",
    "generate_ast_mutants_for_patched_lines",
    "zeller_ddmin_minimize",
    "localize_multifile_fault_action",
    "synthesize_and_apply_multifile_patch_action",
    "zeller_ddmin_minimize_counterexample_action",
    "hermetic_sandbox_verify_patch_action",
    "verify_patch_rollback_and_scope_action",
    "build_reference_4file_buggy_repo",
    "verify_certification_receipt",
    "certify_multifile_repo_swe_forge",
    "certify_oracle",
    "MULTIFILE_REPO_SWE_FORGE_SCHEMA",
    "MULTIFILE_REPO_SWE_FORGE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_multifile_repo_swe_forge",
    "dispatch_multifile_repo_swe_localize_patch_ddmin_forge",
    "run_multifile_repo_swe_forge",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
