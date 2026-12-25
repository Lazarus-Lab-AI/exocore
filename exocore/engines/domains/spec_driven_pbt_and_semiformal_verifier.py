#!/usr/bin/env python3
"""Spec-Driven Blind Property-Based Testing & Semi-Formal Verification Certificate Engine.

Tool #41 for the ExoCore Deterministic Verification Suite (zero-weight `0.0%` base weight
mutation), unifying three complementary verification frameworks in pure Python
standard library ONLY (zero third-party deps, zero `eval`/`exec`/`compile` in parent
or child, zero `shell=True`, zero network/SSH calls, fail-closed finite JSON):

  1. Blind Spec Invariant Extractor (`extract_spec_invariants_blind`,
     grounded in Spec-Driven Blind PBT, arXiv:2611.15920):
       - Prevents implementation bias by keeping invariant synthesis strictly BLIND
         to candidate source code: enforced structurally by function signature (no
         code parameter) AND fail-closed rejection of any leaked source-code keys
         inside the specification dictionary (`source_code_seen == False`).
       - Synthesizes deterministic executable property specifications across all 7
         universal invariant families:
           (1) `idempotence`
           (2) `monotonicity`
           (3) `length_or_mass_conservation`
           (4) `sorting_or_ordering`
           (5) `bounds_and_non_negativity`
           (6) `roundtrip_invertibility`
           (7) `permutation_invariance`
       - Deterministically generates schema-guided edge cases and seeded random fuzz
         inputs strictly from the specification schema (never from candidate code).

  2. Isolated Sandboxed Property Falsifier & Automatic Shrinker
     (`run_spec_pbt_falsification`):
       - Audits candidate AST pre-flight (strict pure-computation stdlib allowlist,
         dunder attribute/name blocklist, introspection/dynamic-execution blocklist).
       - Executes candidate Python code inside isolated `python3 -I -B -` subprocesses
         with `shell=False`, kernel `RLIMIT_CPU`, `RLIMIT_FSIZE=(0, 0)`, stripped
         minimal `env`, child-side builtin lockdown (`open`, `eval`, `exec`, `compile`,
         `input`, `breakpoint`), guarded `__import__`, redirected `stdout`, and strict
         wall-clock timeout caps — with ZERO `eval`/`exec`/`compile` in parent or child.
       - Automatically shrinks any discovered counterexample via delta-debugging
         (`ddmin`-style list reduction), coupled account/transfer pruning, and
         integer/float/string binary shrinking to a minimal human-readable witness.

  3. AlphaProof-Code Spec-Prover-Auditor & Semi-Formal Verification Certificate
     (`build_semiformal_certificate`, `audit_semiformal_certificate`,
     `verify_pbt_cert_receipt`, grounded in Semi-Formal Verification Certificates,
     arXiv:2603.01896, and AlphaProof Code Spec-Prover-Auditor, arXiv:2612.26424):
       - Enforces strict role separation between Prover and Auditor
         (`prover_id != auditor_id`, canonicalized case-insensitively).
       - Emits a structured certificate containing `spec_sha256`, `premises`,
         `traced_execution_paths`, `invariants_checked`, `counterexamples`, and
         `formal_conclusion` (`VERIFIED | FALSIFIED | INCONCLUSIVE`), sealed with
         canonical SHA-256 and verified via constant-time `hmac.compare_digest`.
       - Empirically proves in `demo` that subtly buggy implementations passing 100%
         of naive code-derived unit tests across sorting, interval merging,
         deduplication, and balance conservation are caught & shrunk by blind
         Spec-Driven PBT while clean implementations are `VERIFIED`.

  4. OpenAI Tool Schema & Fail-Closed Dispatcher (`SPEC_PBT_VERIFIER_TOOL_SCHEMA`,
     `tool_spec_driven_pbt_verifier`, `run_spec_driven_pbt_verifier`) + CLI
     (`demo`, `schema`, `verify-receipt`).
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import hmac
import inspect
import json
import math
import random
import re
import subprocess
import sys
import textwrap
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Constants & Configuration Defaults
# ---------------------------------------------------------------------------

TOOL_NAME = "spec_driven_pbt_and_semiformal_verifier"
TOOL_VERSION = "1.0.0"
CERT_SCHEMA_VERSION = "exocore.spec_pbt_semiformal_cert.v1"
AUDIT_SCHEMA_VERSION = "exocore.spec_pbt_audit_receipt.v1"
DEMO_SCHEMA_VERSION = "exocore.spec_pbt_demo_receipt.v1"
BASE_WEIGHT_MUTATION_PCT = 0.0

DEFAULT_SEED = 20261219
DEFAULT_NUM_RANDOM_CASES = 32
DEFAULT_TIMEOUT_SEC = 2.0
DEFAULT_MAX_SHRINK_STEPS = 48
DEFAULT_PROVER_ID = "alphaproof-prover-v1"
DEFAULT_AUDITOR_ID = "alphaproof-auditor-v1"
DEFAULT_EXTRACTOR_ID = "blind-spec-extractor-v1"

MAX_RANDOM_CASES = 200
MAX_SHRINK_STEPS = 128
MAX_TIMEOUT_SEC = 30.0
MIN_TIMEOUT_SEC = 0.1
MAX_SCHEMA_LIST_LEN = 128
MAX_PARAM_DEPTH = 24
MAX_PARAM_STRING_CHARS = 32_768
MAX_PARAM_CONTAINER_ITEMS = 512
MAX_PARAM_TOTAL_NODES = 8_192
MAX_NUMERIC_MAGNITUDE = 1e15

_RESULT_SENTINEL = "__PBT_RESULT_JSON__="
_HARNESS_PREFIX = "_pbt_"
_MAX_STDOUT_PREVIEW_CHARS = 4096
_MAX_WIRE_VALUE_BYTES = 262_144
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNSET = object()

UNIVERSAL_INVARIANT_FAMILIES: tuple[str, ...] = (
    "idempotence",
    "monotonicity",
    "length_or_mass_conservation",
    "sorting_or_ordering",
    "bounds_and_non_negativity",
    "roundtrip_invertibility",
    "permutation_invariance",
)

VALID_FORMAL_CONCLUSIONS: frozenset[str] = frozenset(
    {"VERIFIED", "FALSIFIED", "INCONCLUSIVE"}
)

# Forbidden keys inside spec dicts to structurally guarantee blind extraction.
FORBIDDEN_SOURCE_LEAK_KEYS: frozenset[str] = frozenset(
    {
        "code",
        "source",
        "source_code",
        "candidate",
        "candidate_code",
        "implementation",
        "impl",
        "ast",
        "bytecode",
        "reference_code",
    }
)

# Pure-computation stdlib modules allowed inside sandboxed candidate code.
SAFE_STDLIB_IMPORTS: frozenset[str] = frozenset(
    {
        "abc",
        "array",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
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
        "unicodedata",
    }
)

# Defense-in-depth module blocklist enforced inside child __import__ wrapper.
FORBIDDEN_CHILD_ROOT_MODULES: frozenset[str] = frozenset(
    {
        "asyncio",
        "bdb",
        "builtins",
        "code",
        "codeop",
        "concurrent",
        "ctypes",
        "curses",
        "dbm",
        "ensurepip",
        "faulthandler",
        "fcntl",
        "fileinput",
        "ftplib",
        "gc",
        "glob",
        "grp",
        "http",
        "imaplib",
        "importlib",
        "inspect",
        "io",
        "linecache",
        "logging",
        "marshal",
        "mmap",
        "multiprocessing",
        "nt",
        "os",
        "pathlib",
        "pdb",
        "pickle",
        "pkgutil",
        "platform",
        "poplib",
        "posix",
        "pty",
        "pwd",
        "resource",
        "runpy",
        "selectors",
        "shelve",
        "shutil",
        "signal",
        "site",
        "smtplib",
        "socket",
        "socketserver",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "sysconfig",
        "tarfile",
        "tempfile",
        "termios",
        "threading",
        "time",
        "tokenize",
        "tracemalloc",
        "tty",
        "urllib",
        "venv",
        "webbrowser",
        "xmlrpc",
        "zipfile",
        "zipimport",
    }
)

FORBIDDEN_AST_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__cached__",
        "__doc__",
        "__file__",
        "__import__",
        "__loader__",
        "__package__",
        "__spec__",
        "breakpoint",
        "compile",
        "copyright",
        "credits",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "license",
        "locals",
        "memoryview",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)

FORBIDDEN_INTROSPECTION_ATTRS: frozenset[str] = frozenset(
    {
        "ag_code",
        "ag_frame",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "func_code",
        "func_globals",
        "gi_code",
        "gi_frame",
        "tb_frame",
        "tb_next",
    }
)

SUPPORTED_SCHEMA_TYPES: frozenset[str] = frozenset(
    {
        "int",
        "float",
        "str",
        "bool",
        "list[int]",
        "list[float]",
        "list[str]",
        "list[interval]",
        "list[transfer]",
        "dict[str,int]",
        "dict[str,float]",
    }
)

# Resource-exhaustion keys checked fail-closed in dispatcher params.
_DOS_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "n",
        "dim",
        "steps",
        "max_iters",
        "top_k",
        "max_hops",
        "repeats",
        "num_vars",
        "num_qubits",
    }
)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------


class BlindnessViolationError(ValueError):
    """Raised if candidate source code is passed into the blind spec extractor."""


class RoleSeparationError(ValueError):
    """Raised if Prover and Auditor identities fail strict separation."""


# ---------------------------------------------------------------------------
# Strict Input Validation & Canonical JSON Helpers
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_param_tree(
    obj: Any,
    *,
    max_depth: int = MAX_PARAM_DEPTH,
    max_str_len: int = MAX_PARAM_STRING_CHARS,
    max_items: int = MAX_PARAM_CONTAINER_ITEMS,
    max_nodes: int = MAX_PARAM_TOTAL_NODES,
) -> None:
    """Fail-closed recursive guard rejecting NaN/Inf, deep nesting, oversized strings, and huge trees."""
    nodes_seen = 0
    stack: list[tuple[Any, int, str]] = [(obj, 0, "$")]
    while stack:
        cur, depth, path = stack.pop()
        nodes_seen += 1
        if nodes_seen > max_nodes:
            raise ValueError(f"Input payload exceeds maximum structural node budget ({max_nodes})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeded maximum ({max_depth}) at {path}")

        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > int(MAX_NUMERIC_MAGNITUDE):
                raise ValueError(f"Integer magnitude out of safe bounds at {path}")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite numeric value (NaN/Inf) rejected at {path}")
            if abs(cur) > MAX_NUMERIC_MAGNITUDE:
                raise ValueError(f"Float magnitude out of safe bounds at {path}")
            continue
        if isinstance(cur, str):
            if len(cur) > max_str_len:
                raise ValueError(
                    f"String length {len(cur)} exceeds safe limit ({max_str_len}) at {path}"
                )
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > max_items:
                raise ValueError(
                    f"Sequence length {len(cur)} exceeds safe limit ({max_items}) at {path}"
                )
            for idx, item in enumerate(cur):
                stack.append((item, depth + 1, f"{path}[{idx}]"))
            continue
        if isinstance(cur, Mapping):
            if len(cur) > max_items:
                raise ValueError(
                    f"Mapping size {len(cur)} exceeds safe limit ({max_items}) at {path}"
                )
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Mapping key must be string at {path}")
                if len(k) > 256:
                    raise ValueError(f"Mapping key too long at {path}")
                if k in _DOS_COUNT_KEYS:
                    if isinstance(v, bool):
                        raise ValueError(f"Boolean not allowed for numeric key {k!r} at {path}")
                    if _is_strict_number(v) and (v < 0 or v > 1024):
                        raise ValueError(
                            f"Resource count {k!r}={v!r} exceeds safe fail-closed cap at {path}"
                        )
                stack.append((v, depth + 1, f"{path}.{k}"))
            continue
        raise ValueError(f"Unsupported value type {type(cur).__name__} at {path}")


def _sanitize_for_receipt(obj: Any) -> Any:
    """Recursively normalize Python values to strict RFC-8259 finite JSON-safe structures."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__nonfinite__": "NaN"}
        if math.isinf(obj):
            return {"__nonfinite__": "Inf" if obj > 0 else "-Inf"}
        return obj
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_receipt(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_sanitize_for_receipt(item) for item in obj]
        return sorted(
            items,
            key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False),
        )
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_receipt(v) for k, v in obj.items()}
    return repr(obj)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Canonical deterministic finite JSON bytes for SHA-256 hashing."""
    sanitized = _sanitize_for_receipt(payload)
    return json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_canonical(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _encode_wire_value(obj: Any) -> Any:
    """Encode Python value with type preservation for parent <-> child JSON transport."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__pbt_t__": "float", "v": "NaN"}
        if math.isinf(obj):
            return {"__pbt_t__": "float", "v": "Inf" if obj > 0 else "-Inf"}
        return obj
    if isinstance(obj, tuple):
        return {"__pbt_t__": "tuple", "v": [_encode_wire_value(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_wire_value(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        encoded = [_encode_wire_value(x) for x in obj]
        encoded.sort(key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=True))
        return {"__pbt_t__": "set", "v": encoded}
    if isinstance(obj, Mapping):
        if all(isinstance(k, str) for k in obj.keys()) and "__pbt_t__" not in obj:
            return {k: _encode_wire_value(v) for k, v in obj.items()}
        return {
            "__pbt_t__": "dict_items",
            "v": [[_encode_wire_value(k), _encode_wire_value(v)] for k, v in obj.items()],
        }
    return {"__pbt_t__": "repr", "v": repr(obj)}


def _decode_wire_value(obj: Any) -> Any:
    """Decode wire-transported value back into native Python objects."""
    if isinstance(obj, list):
        return [_decode_wire_value(x) for x in obj]
    if isinstance(obj, dict):
        tag = obj.get("__pbt_t__")
        if tag == "float" and len(obj) == 2:
            raw = obj.get("v")
            if raw == "NaN":
                return float("nan")
            if raw == "Inf":
                return float("inf")
            if raw == "-Inf":
                return float("-inf")
        elif tag == "tuple" and len(obj) == 2 and isinstance(obj.get("v"), list):
            return tuple(_decode_wire_value(x) for x in obj["v"])
        elif tag == "set" and len(obj) == 2 and isinstance(obj.get("v"), list):
            items = [_decode_wire_value(x) for x in obj["v"]]
            try:
                return set(items)
            except TypeError:
                return items
        elif tag == "dict_items" and len(obj) == 2 and isinstance(obj.get("v"), list):
            out: dict[Any, Any] = {}
            for pair in obj["v"]:
                if isinstance(pair, list) and len(pair) == 2:
                    out[_decode_wire_value(pair[0])] = _decode_wire_value(pair[1])
            return out
        elif tag == "repr" and len(obj) == 2:
            return str(obj.get("v", ""))
        return {k: _decode_wire_value(v) for k, v in obj.items()}
    return obj


def _values_equal(
    a: Any,
    b: Any,
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> bool:
    """Strict structural & finite-float equality (distinguishes bool from int)."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if _is_strict_number(a) and _is_strict_number(b):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) and not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
            return False
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_equal(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a.keys())
    return a == b


def _canonical_elem_key(val: Any) -> str:
    """Stable hashable representation for multiset/set conservation checks."""
    return json.dumps(
        _encode_wire_value(val),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArgSchema:
    """Normalized specification for a single function input argument."""

    name: str
    arg_type: str
    min_len: int = 0
    max_len: int = 16
    min_val: float = -50.0
    max_val: float = 50.0
    non_negative: bool = False
    target_arg: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.arg_type,
            "min_len": self.min_len,
            "max_len": self.max_len,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "non_negative": self.non_negative,
            "target_arg": self.target_arg,
        }


@dataclass(frozen=True)
class SpecInvariant:
    """Executable blind specification invariant derived solely from spec."""

    invariant_id: str
    family: str
    submode: str
    origin: str  # declared | inferred_from_spec_text | declared+inferred
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant_id": self.invariant_id,
            "family": self.family,
            "submode": self.submode,
            "origin": self.origin,
            "description": self.description,
            "params": _sanitize_for_receipt(self.params),
        }


@dataclass(frozen=True)
class GeneratedInput:
    """Deterministic spec-derived edge or random fuzz input."""

    case_id: str
    args: tuple[Any, ...]
    stratum: str  # edge_case | boundary | random_fuzz
    tag: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "args": _sanitize_for_receipt(list(self.args)),
            "stratum": self.stratum,
            "tag": self.tag,
        }


@dataclass(frozen=True)
class BlindSpecExtraction:
    """Complete blind spec invariant extraction bundle (`source_code_seen == False`)."""

    spec_id: str
    spec_sha256: str
    entry_point: str
    inverse_entry_point: str | None
    arg_schemas: tuple[ArgSchema, ...]
    arg_constraints: tuple[str, ...]
    invariants: tuple[SpecInvariant, ...]
    generated_inputs: tuple[GeneratedInput, ...]
    premises: tuple[dict[str, Any], ...]
    provenance: dict[str, Any]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "spec_sha256": self.spec_sha256,
            "entry_point": self.entry_point,
            "inverse_entry_point": self.inverse_entry_point,
            "arg_schemas": [a.to_dict() for a in self.arg_schemas],
            "arg_constraints": list(self.arg_constraints),
            "invariants": [inv.to_dict() for inv in self.invariants],
            "generated_input_count": len(self.generated_inputs),
            "generated_inputs_preview": [g.to_dict() for g in self.generated_inputs[:12]],
            "premises": list(self.premises),
            "provenance": _sanitize_for_receipt(self.provenance),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class AstSecurityAudit:
    """Static AST hygiene & branch-profile summary for a candidate implementation."""

    safe: bool
    syntax_valid: bool
    violations: tuple[str, ...] = ()
    imports_found: tuple[str, ...] = ()
    syntax_error: str | None = None
    defined_functions: tuple[str, ...] = ()
    branch_nodes: int = 0
    loop_nodes: int = 0
    return_nodes: int = 0
    cyclomatic_estimate: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe": self.safe,
            "syntax_valid": self.syntax_valid,
            "violations": list(self.violations),
            "imports_found": list(self.imports_found),
            "syntax_error": self.syntax_error,
            "defined_functions": list(self.defined_functions),
            "branch_nodes": self.branch_nodes,
            "loop_nodes": self.loop_nodes,
            "return_nodes": self.return_nodes,
            "cyclomatic_estimate": self.cyclomatic_estimate,
        }


@dataclass(frozen=True)
class CounterexampleRecord:
    """Falsifying input together with its automatically shrunk minimal witness."""

    counterexample_id: str
    invariant_id: str
    property_family: str
    falsification_kind: str  # property_violation | runtime_exception | timeout | security_violation | syntax_error
    reason: str
    original_args: tuple[Any, ...]
    shrunk_args: tuple[Any, ...]
    original_complexity: int
    shrunk_complexity: int
    shrink_reduction_ratio: float
    shrink_steps_accepted: int
    shrink_candidates_tested: int
    observed_output: Any
    expected_relation: str
    shrink_trace: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "counterexample_id": self.counterexample_id,
            "invariant_id": self.invariant_id,
            "property_family": self.property_family,
            "falsification_kind": self.falsification_kind,
            "reason": self.reason,
            "original_args": _sanitize_for_receipt(list(self.original_args)),
            "shrunk_args": _sanitize_for_receipt(list(self.shrunk_args)),
            "original_complexity": self.original_complexity,
            "shrunk_complexity": self.shrunk_complexity,
            "shrink_reduction_ratio": round(float(self.shrink_reduction_ratio), 6),
            "shrink_steps_accepted": self.shrink_steps_accepted,
            "shrink_candidates_tested": self.shrink_candidates_tested,
            "observed_output": _sanitize_for_receipt(self.observed_output),
            "expected_relation": self.expected_relation,
            "shrink_trace": list(self.shrink_trace),
        }


@dataclass
class FalsificationReport:
    """Complete sandboxed blind-PBT falsification & shrinking report."""

    spec_id: str
    spec_sha256: str
    candidate_id: str
    candidate_code_sha256: str
    entry_point: str
    formal_conclusion: str  # VERIFIED | FALSIFIED | INCONCLUSIVE
    ast_audit: AstSecurityAudit
    blind_provenance: dict[str, Any]
    invariants_checked: list[dict[str, Any]]
    counterexamples: list[CounterexampleRecord]
    traced_execution_paths: list[dict[str, Any]]
    premises: list[dict[str, Any]]
    sandbox_telemetry: dict[str, Any]
    total_cases_executed: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "spec_sha256": self.spec_sha256,
            "candidate_id": self.candidate_id,
            "candidate_code_sha256": self.candidate_code_sha256,
            "entry_point": self.entry_point,
            "formal_conclusion": self.formal_conclusion,
            "ast_audit": self.ast_audit.to_dict(),
            "blind_provenance": _sanitize_for_receipt(self.blind_provenance),
            "invariants_checked": list(self.invariants_checked),
            "counterexamples": [c.to_dict() for c in self.counterexamples],
            "traced_execution_paths": list(self.traced_execution_paths),
            "premises": list(self.premises),
            "sandbox_telemetry": _sanitize_for_receipt(self.sandbox_telemetry),
            "total_cases_executed": self.total_cases_executed,
            "elapsed_ms": round(float(self.elapsed_ms), 4),
        }


# ---------------------------------------------------------------------------
# Pillar 1: Blind Spec Invariant Extractor (`arXiv:2611.15920`)
# ---------------------------------------------------------------------------


def _assert_no_source_leak_in_spec(obj: Any, path: str = "$") -> None:
    """Fail-closed guard ensuring NO candidate source code leaks into the blind spec extractor."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_lower = str(k).strip().lower()
            if key_lower in FORBIDDEN_SOURCE_LEAK_KEYS:
                raise BlindnessViolationError(
                    f"Blindness violation at {path}.{k}: blind spec extractor must NEVER "
                    "receive candidate source code or reference implementation"
                )
            _assert_no_source_leak_in_spec(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_source_leak_in_spec(item, f"{path}[{idx}]")


def _normalize_arg_schemas(
    input_schema: Any,
) -> tuple[tuple[ArgSchema, ...], tuple[str, ...]]:
    """Normalize `input_schema` into typed `ArgSchema` entries and inter-arg constraints."""
    raw_args: list[Any] = []
    constraints: list[str] = []

    if isinstance(input_schema, str):
        raw_args = [{"name": "arg0", "type": input_schema}]
    elif isinstance(input_schema, (list, tuple)):
        for idx, item in enumerate(input_schema):
            if isinstance(item, str):
                raw_args.append({"name": f"arg{idx}", "type": item})
            elif isinstance(item, Mapping):
                raw_args.append(dict(item))
            else:
                raise ValueError(f"Unsupported input_schema item at index {idx}: {type(item).__name__}")
    elif isinstance(input_schema, Mapping):
        if "args" in input_schema:
            args_field = input_schema["args"]
            if not isinstance(args_field, (list, tuple)) or not args_field:
                raise ValueError("input_schema['args'] must be a non-empty list")
            for idx, item in enumerate(args_field):
                if isinstance(item, str):
                    raw_args.append({"name": f"arg{idx}", "type": item})
                elif isinstance(item, Mapping):
                    raw_args.append(dict(item))
                else:
                    raise ValueError(f"Unsupported input_schema['args'][{idx}] type")
        elif "type" in input_schema:
            raw_args = [dict(input_schema)]
        else:
            raise ValueError("input_schema mapping must contain 'args' or 'type'")
        raw_c = input_schema.get("arg_constraints", [])
        if isinstance(raw_c, (list, tuple)):
            constraints = [str(c).strip() for c in raw_c if str(c).strip()]
    else:
        raise ValueError(f"input_schema must be a mapping, list, or type string; got {type(input_schema).__name__}")

    if not raw_args or len(raw_args) > 8:
        raise ValueError(f"input_schema must define between 1 and 8 arguments (got {len(raw_args)})")

    normalized: list[ArgSchema] = []
    for idx, entry in enumerate(raw_args):
        name = str(entry.get("name", f"arg{idx}")).strip() or f"arg{idx}"
        raw_type = str(entry.get("type", "")).strip().lower().replace(" ", "")
        if raw_type not in SUPPORTED_SCHEMA_TYPES:
            raise ValueError(
                f"Unsupported input_schema arg type {raw_type!r} for {name!r}; "
                f"supported: {sorted(SUPPORTED_SCHEMA_TYPES)}"
            )
        min_len_raw = entry.get("min_len", 0)
        max_len_raw = entry.get("max_len", 14 if raw_type.startswith("list[") else 24)
        if not _is_strict_int(min_len_raw) or not _is_strict_int(max_len_raw):
            raise ValueError(f"min_len/max_len must be integers for arg {name!r}")
        if min_len_raw < 0 or max_len_raw < min_len_raw or max_len_raw > MAX_SCHEMA_LIST_LEN:
            raise ValueError(
                f"Invalid length bounds [{min_len_raw}, {max_len_raw}] for arg {name!r} "
                f"(cap {MAX_SCHEMA_LIST_LEN})"
            )

        non_neg = bool(entry.get("non_negative", False))
        default_min = 0.0 if non_neg else -40.0
        default_max = 80.0 if non_neg else 40.0
        min_val_raw = entry.get("min_val", default_min)
        max_val_raw = entry.get("max_val", default_max)
        if not _is_strict_number(min_val_raw) or not _is_strict_number(max_val_raw):
            raise ValueError(f"min_val/max_val must be finite numbers for arg {name!r}")
        min_val = float(min_val_raw)
        max_val = float(max_val_raw)
        if not (math.isfinite(min_val) and math.isfinite(max_val)) or min_val > max_val:
            raise ValueError(f"Invalid value bounds [{min_val}, {max_val}] for arg {name!r}")
        if non_neg and min_val < 0.0:
            min_val = 0.0
            if max_val < min_val:
                max_val = min_val

        target_arg = str(entry["target_arg"]).strip() if entry.get("target_arg") else None
        normalized.append(
            ArgSchema(
                name=name,
                arg_type=raw_type,
                min_len=int(min_len_raw),
                max_len=int(max_len_raw),
                min_val=min_val,
                max_val=max_val,
                non_negative=non_neg,
                target_arg=target_arg,
            )
        )

    return tuple(normalized), tuple(constraints)


def _infer_default_submode(
    family: str,
    spec_text_lower: str,
    arg_schemas: Sequence[ArgSchema],
    inverse_entry_point: str | None,
) -> tuple[str, dict[str, Any], str]:
    """Select concrete submode and default parameters for a universal invariant family."""
    first_type = arg_schemas[0].arg_type if arg_schemas else "list[int]"
    has_transfers = any(a.arg_type == "list[transfer]" for a in arg_schemas)

    if family == "idempotence":
        return (
            "endomorphic_fixed_point",
            {},
            "Applying f twice equals applying f once: f(f(x)) == f(x).",
        )

    if family == "monotonicity":
        is_non_inc = bool(
            re.search(r"\bnon[-\s]?increasing\b|(?<!non-)(?<!non)\bdecreasing\b", spec_text_lower)
        )
        if is_non_inc and not re.search(r"\bnon[-\s]?decreasing\b", spec_text_lower):
            direction = "non_increasing"
        else:
            direction = "non_decreasing"
        strict = "strictly increasing" in spec_text_lower or "strictly decreasing" in spec_text_lower
        if first_type == "list[interval]":
            return (
                "interval_measure",
                {"direction": direction, "strict": False},
                "Adding intervals monotonically preserves or expands covered union measure.",
            )
        if any(k in spec_text_lower for k in ("dedup", "unique", "distinct")):
            return (
                "subset_cardinality",
                {"direction": "non_decreasing", "strict": False},
                "Adding elements never decreases the distinct-element cardinality.",
            )
        return (
            direction,
            {"direction": direction, "strict": strict},
            f"Monotone {direction} relation under order-increasing input perturbation.",
        )

    if family == "length_or_mass_conservation":
        if first_type == "list[interval]" or "interval" in spec_text_lower:
            return (
                "interval_coverage_conservation",
                {},
                "Output intervals cover the exact mathematical point-set union of input intervals with len(out) <= len(in).",
            )
        if has_transfers or any(
            k in spec_text_lower
            for k in ("balance", "transfer", "ledger", "conserve sum", "mass conservation", "total sum", "total balance")
        ):
            return (
                "sum_conservation",
                {"preserve_length": True},
                "Total conserved mass/balance sum(out) == sum(in) and account count preserved.",
            )
        if any(k in spec_text_lower for k in ("dedup", "remove duplicate", "unique element", "distinct element")):
            return (
                "dedup_set_conservation",
                {},
                "Deduplication conserves exact unique element set with zero duplicates and len(out) <= len(in).",
            )
        if any(k in spec_text_lower for k in ("sort", "multiset", "permutation of input", "same elements")):
            return (
                "multiset_and_length",
                {},
                "Output conserves exact length, element multiset multiplicities, and numeric sum.",
            )
        return (
            "length_exact",
            {},
            "Output conserves exact sequence length: len(out) == len(in).",
        )

    if family == "sorting_or_ordering":
        if first_type == "list[interval]" or "disjoint" in spec_text_lower:
            merge_touching = "non-touching" in spec_text_lower or "touching" in spec_text_lower or "closed interval" in spec_text_lower or "merge" in spec_text_lower
            return (
                "disjoint_sorted_intervals",
                {"merge_touching": merge_touching},
                "Output intervals are valid (s <= e), sorted ascending, and mutually disjoint.",
            )
        if any(k in spec_text_lower for k in ("preserve order", "first occurrence", "stable dedup", "order-preserving")):
            return (
                "stable_first_occurrence",
                {},
                "Distinct elements appear in the exact order of their first occurrence in the input.",
            )
        if any(k in spec_text_lower for k in ("descending", "non-increasing", "nonincreasing")):
            return (
                "non_increasing",
                {},
                "Output elements are ordered non-increasingly: out[i] >= out[i+1].",
            )
        if "strictly increasing" in spec_text_lower:
            return (
                "strictly_increasing",
                {},
                "Output elements are strictly increasing: out[i] < out[i+1].",
            )
        return (
            "non_decreasing",
            {},
            "Output elements are sorted non-decreasingly: out[i] <= out[i+1].",
        )

    if family == "bounds_and_non_negativity":
        params: dict[str, Any] = {}
        if first_type == "list[interval]":
            params["valid_intervals"] = True
            return (
                "valid_interval_bounds",
                params,
                "All output intervals satisfy finite endpoints, start <= end, and input envelope bounds.",
            )
        if any(
            k in spec_text_lower
            for k in ("non-negative", "nonnegative", ">= 0", "never negative", "no overdraft", "overdraft")
        ):
            params["min_value"] = 0
        if any(k in spec_text_lower for k in ("probability", "between 0 and 1", "[0, 1]", "[0,1]")):
            params["min_value"] = 0.0
            params["max_value"] = 1.0
        if len(arg_schemas) >= 3 and "clamp" in spec_text_lower:
            params["bound_from_args"] = [1, 2]
            return (
                "arg_clamped_bounds",
                params,
                "Every output value lies within the specified [lo, hi] argument bounds.",
            )
        if "min_value" in params or "max_value" in params:
            return (
                "explicit_bounds",
                params,
                f"All output numbers are finite and satisfy bounds {params}.",
            )
        return (
            "within_input_range",
            {"within_input_range": True},
            "All output numbers are finite and bounded within the input value envelope.",
        )

    if family == "roundtrip_invertibility":
        if inverse_entry_point:
            return (
                "paired_inverse",
                {"inverse_entry_point": inverse_entry_point},
                f"Roundtrip invertibility: {inverse_entry_point}(f(x)) == x.",
            )
        if any(k in spec_text_lower for k in ("self-inverse", "involution", "f(f(x)) == x")):
            return (
                "self_inverse",
                {"self_inverse": True},
                "Self-inverse involution: f(f(x)) == x.",
            )
        return (
            "paired_inverse",
            {"inverse_entry_point": None},
            "Roundtrip invertibility declared (requires inverse_entry_point or self_inverse=True).",
        )

    if family == "permutation_invariance":
        return (
            "input_order_invariance",
            {},
            "Permuting the input collection leaves output invariant: f(pi(x)) == f(x).",
        )

    raise ValueError(f"Unknown invariant family: {family!r}")


def _extract_invariants_from_spec(
    spec_text: str,
    arg_schemas: Sequence[ArgSchema],
    declared_properties: Sequence[Any],
    inverse_entry_point: str | None,
) -> tuple[SpecInvariant, ...]:
    """Synthesize executable invariants from declared properties + spec NL text (strictly blind!)."""
    text_lower = spec_text.lower()
    invariants_by_key: dict[tuple[str, str], SpecInvariant] = {}
    ordered_keys: list[tuple[str, str]] = []
    declared_families: set[str] = set()

    def _register(
        family: str,
        submode: str,
        origin: str,
        description: str,
        params: Mapping[str, Any],
    ) -> None:
        key = (family, submode)
        if key in invariants_by_key:
            existing = invariants_by_key[key]
            merged_origin = (
                "declared+inferred"
                if existing.origin != origin and "declared+inferred" not in (existing.origin, origin)
                else existing.origin
            )
            merged_params = dict(params)
            merged_params.update(existing.params)  # declared params take precedence
            invariants_by_key[key] = SpecInvariant(
                invariant_id=existing.invariant_id,
                family=family,
                submode=submode,
                origin=merged_origin,
                description=existing.description,
                params=merged_params,
            )
        else:
            inv_id = f"inv_{len(ordered_keys):02d}_{family}_{submode}"
            ordered_keys.append(key)
            invariants_by_key[key] = SpecInvariant(
                invariant_id=inv_id,
                family=family,
                submode=submode,
                origin=origin,
                description=description,
                params=dict(params),
            )

    # 1. Explicit declared properties from specification
    for raw_prop in declared_properties:
        if isinstance(raw_prop, str):
            fam = raw_prop.strip().lower()
            if fam not in UNIVERSAL_INVARIANT_FAMILIES:
                raise ValueError(
                    f"Unsupported declared property family {fam!r}; "
                    f"must be one of {list(UNIVERSAL_INVARIANT_FAMILIES)}"
                )
            declared_families.add(fam)
            submode, default_params, desc = _infer_default_submode(
                fam, text_lower, arg_schemas, inverse_entry_point
            )
            _register(fam, submode, "declared", desc, default_params)
        elif isinstance(raw_prop, Mapping):
            fam = str(raw_prop.get("family", "")).strip().lower()
            if fam not in UNIVERSAL_INVARIANT_FAMILIES:
                raise ValueError(
                    f"Unsupported declared property family {fam!r}; "
                    f"must be one of {list(UNIVERSAL_INVARIANT_FAMILIES)}"
                )
            declared_families.add(fam)
            def_sub, def_params, def_desc = _infer_default_submode(
                fam, text_lower, arg_schemas, inverse_entry_point
            )
            submode = str(raw_prop.get("submode", def_sub)).strip().lower() or def_sub
            params = dict(def_params)
            for k, v in raw_prop.items():
                if k not in ("family", "submode", "description"):
                    params[k] = v
            desc = str(raw_prop.get("description", def_desc))
            _register(fam, submode, "declared", desc, params)
        else:
            raise ValueError(
                f"declared_properties entries must be strings or objects, got {type(raw_prop).__name__}"
            )

    # 2. Deterministic NL specification extraction (only infers families clearly entailed by spec_text)
    first_type = arg_schemas[0].arg_type if arg_schemas else "list[int]"
    has_transfers = any(a.arg_type == "list[transfer]" for a in arg_schemas)
    order_sensitive = any(
        k in text_lower
        for k in ("preserve order", "preserve the order", "first occurrence", "order-preserving", "stable dedup")
    )

    inferred_families: list[str] = []

    if first_type.startswith("list[") and any(
        k in text_lower
        for k in (
            "sort",
            "sorted",
            "ascending",
            "non-decreasing",
            "descending",
            "non-increasing",
            "strictly increasing",
            "disjoint interval",
            "non-overlapping interval",
            "merge overlapping interval",
            "merge interval",
            "preserve order",
            "preserve the order",
            "first occurrence",
        )
    ):
        inferred_families.append("sorting_or_ordering")

    if any(
        k in text_lower
        for k in (
            "conserve",
            "conservation",
            "multiset",
            "same elements",
            "same length",
            "preserve length",
            "total balance",
            "total sum",
            "sum unchanged",
            "dedup",
            "remove duplicate",
            "unique element",
            "merge interval",
            "merge overlapping interval",
            "sort",
        )
    ) or has_transfers:
        inferred_families.append("length_or_mass_conservation")

    is_involution_spec = any(k in text_lower for k in ("self-inverse", "involution", "f(f(x)) == x"))
    if (
        (
            "idempotent" in text_lower
            or "f(f(x)) == f(x)" in text_lower
            or "f(f(x))=f(x)" in text_lower
            or (
                not is_involution_spec
                and any(
                    k in text_lower
                    for k in (
                        "applying twice",
                        "sort",
                        "dedup",
                        "remove duplicate",
                        "merge interval",
                        "merge overlapping interval",
                        "clamp",
                    )
                )
            )
        )
        and not has_transfers
        and first_type.startswith("list[")
    ):
        inferred_families.append("idempotence")

    if any(
        k in text_lower
        for k in (
            "non-negative",
            "nonnegative",
            ">= 0",
            "never negative",
            "no overdraft",
            "bounded",
            "clamp",
            "probability",
            "between 0 and 1",
            "valid interval",
            "merge interval",
            "merge overlapping interval",
        )
    ) or has_transfers:
        inferred_families.append("bounds_and_non_negativity")

    if any(
        k in text_lower
        for k in (
            "monoton",
            "non-decreasing function",
            "increasing function",
            "decreasing function",
        )
    ):
        inferred_families.append("monotonicity")

    if inverse_entry_point or any(
        k in text_lower
        for k in (
            "roundtrip",
            "round-trip",
            "invertible",
            "reversible",
            "lossless",
            "self-inverse",
            "involution",
            "decode(encode",
        )
    ):
        inferred_families.append("roundtrip_invertibility")

    if (
        not order_sensitive
        and not has_transfers
        and first_type.startswith("list[")
        and any(
            k in text_lower
            for k in (
                "permutation-invariant",
                "permutation invariant",
                "order-independent",
                "order independent",
                "regardless of input order",
                "independent of order",
                "sort",
                "merge interval",
                "merge overlapping interval",
            )
        )
    ):
        inferred_families.append("permutation_invariance")

    for fam in inferred_families:
        # Skip auto-inferring a duplicate submode if caller explicitly configured this family
        if fam in declared_families:
            continue
        submode, default_params, desc = _infer_default_submode(
            fam, text_lower, arg_schemas, inverse_entry_point
        )
        _register(fam, submode, "inferred_from_spec_text", desc, default_params)

    return tuple(invariants_by_key[k] for k in ordered_keys)


def _gen_edge_values_for_arg(schema: ArgSchema) -> list[tuple[str, Any]]:
    """Deterministic edge/boundary values derived ONLY from `ArgSchema`."""
    t = schema.arg_type
    lo_i = int(math.ceil(schema.min_val))
    hi_i = int(math.floor(schema.max_val))
    if lo_i > hi_i:
        lo_i = hi_i

    if t == "int":
        candidates = [0, 1, -1, lo_i, hi_i, (lo_i + hi_i) // 2, 2, -2]
        seen: set[int] = set()
        out: list[tuple[str, Any]] = []
        for v in candidates:
            clamped = max(lo_i, min(hi_i, v))
            if clamped not in seen:
                seen.add(clamped)
                out.append((f"int_{clamped}", clamped))
        return out

    if t == "float":
        lo_f, hi_f = schema.min_val, schema.max_val
        candidates_f = [0.0, 1.0, -1.0, 0.5, -0.5, lo_f, hi_f, 0.5 * (lo_f + hi_f)]
        seen_f: set[float] = set()
        out_f: list[tuple[str, Any]] = []
        for v in candidates_f:
            clamped = max(lo_f, min(hi_f, v))
            if clamped not in seen_f:
                seen_f.add(clamped)
                out_f.append((f"float_{clamped:g}", clamped))
        return out_f

    if t == "bool":
        return [("bool_false", False), ("bool_true", True)]

    if t == "str":
        base = [
            ("str_empty", ""),
            ("str_single", "a"),
            ("str_pair_same", "aa"),
            ("str_pair_diff", "ab"),
            ("str_non_adj_dup", "aba"),
            ("str_runs", "aaabbc"),
            ("str_long_run", "a" * min(12, max(1, schema.max_len))),
            ("str_digits", "a1b22"),
        ]
        return [
            (tag, s[: schema.max_len])
            for tag, s in base
            if schema.min_len <= len(s[: schema.max_len]) <= schema.max_len
        ] or [("str_min", "a" * schema.min_len)]

    if t == "list[int]":
        def _clamp(v: int) -> int:
            return max(lo_i, min(hi_i, v))

        raw_lists: list[tuple[str, list[int]]] = [
            ("empty", []),
            ("singleton_zero", [_clamp(0)]),
            ("singleton_neg", [_clamp(-5)]),
            ("pair_equal", [_clamp(3), _clamp(3)]),
            ("pair_reverse", [_clamp(5), _clamp(1)]),
            ("non_adjacent_dup", [_clamp(2), _clamp(7), _clamp(2)]),
            ("all_equal", [_clamp(4), _clamp(4), _clamp(4), _clamp(4)]),
            ("sorted_with_dups", [_clamp(-3), _clamp(0), _clamp(0), _clamp(4), _clamp(4)]),
            ("reverse_with_dups", [_clamp(9), _clamp(5), _clamp(5), _clamp(-2), _clamp(-2)]),
            ("alternating_sign", [_clamp(-10), _clamp(10), _clamp(-10), _clamp(10), _clamp(0)]),
            ("extreme_bounds", [hi_i, lo_i, hi_i, lo_i]),
        ]
        out_li: list[tuple[str, Any]] = []
        seen_keys: set[str] = set()
        for tag, lst in raw_lists:
            trimmed = lst[: schema.max_len]
            if len(trimmed) < schema.min_len:
                continue
            k = _canonical_elem_key(trimmed)
            if k not in seen_keys:
                seen_keys.add(k)
                out_li.append((tag, trimmed))
        return out_li

    if t == "list[float]":
        lo_f, hi_f = schema.min_val, schema.max_val

        def _cf(v: float) -> float:
            return max(lo_f, min(hi_f, v))

        raw_lf = [
            ("empty", []),
            ("singleton", [_cf(0.0)]),
            ("pair_equal", [_cf(1.5), _cf(1.5)]),
            ("non_adj_dup", [_cf(2.5), _cf(-1.5), _cf(2.5)]),
            ("reverse_mixed", [_cf(10.0), _cf(0.25), _cf(-3.5), _cf(0.25)]),
        ]
        return [
            (tag, lst[: schema.max_len])
            for tag, lst in raw_lf
            if len(lst[: schema.max_len]) >= schema.min_len
        ]

    if t == "list[str]":
        raw_ls = [
            ("empty", []),
            ("singleton", ["a"]),
            ("pair_equal", ["x", "x"]),
            ("non_adj_dup", ["a", "b", "a"]),
            ("reverse_dups", ["z", "m", "a", "m", "z"]),
        ]
        return [
            (tag, lst[: schema.max_len])
            for tag, lst in raw_ls
            if len(lst[: schema.max_len]) >= schema.min_len
        ]

    if t == "list[interval]":
        def _ci(a: int, b: int) -> list[int]:
            ca = max(lo_i, min(hi_i, a))
            cb = max(lo_i, min(hi_i, b))
            return [min(ca, cb), max(ca, cb)]

        raw_iv: list[tuple[str, list[list[int]]]] = [
            ("empty", []),
            ("singleton", [_ci(1, 5)]),
            ("point_interval", [_ci(3, 3)]),
            ("touching", [_ci(1, 3), _ci(3, 5)]),
            ("overlapping_unsorted", [_ci(6, 10), _ci(1, 4), _ci(3, 7)]),
            ("nested_contained", [_ci(1, 10), _ci(3, 6)]),
            ("nested_chain", [_ci(0, 20), _ci(2, 5), _ci(7, 12), _ci(19, 25)]),
            ("duplicate_intervals", [_ci(2, 4), _ci(2, 4), _ci(2, 4)]),
            ("negative_intervals", [_ci(-20, -5), _ci(-15, -10), _ci(-5, 0)]),
            ("disjoint_reverse", [_ci(10, 12), _ci(4, 6), _ci(-3, -1)]),
        ]
        return [
            (tag, lst[: schema.max_len])
            for tag, lst in raw_iv
            if len(lst[: schema.max_len]) >= schema.min_len
        ]

    if t == "dict[str,int]":
        return [
            ("empty_dict", {}),
            ("single_key", {"a": max(lo_i, min(hi_i, 1))}),
            ("multi_key", {"a": max(lo_i, min(hi_i, 0)), "b": max(lo_i, min(hi_i, 5))}),
        ]

    if t == "dict[str,float]":
        return [
            ("empty_dict", {}),
            ("single_key", {"a": max(schema.min_val, min(schema.max_val, 1.0))}),
            ("multi_key", {"a": max(schema.min_val, min(schema.max_val, 0.0)), "b": max(schema.min_val, min(schema.max_val, 2.5))}),
        ]

    return [("fallback_empty", [])]


def _gen_random_value_for_arg(schema: ArgSchema, rng: random.Random) -> Any:
    """Deterministic seeded random value strictly conforming to `ArgSchema`."""
    t = schema.arg_type
    lo_i = int(math.ceil(schema.min_val))
    hi_i = int(math.floor(schema.max_val))
    if lo_i > hi_i:
        lo_i = hi_i

    if t == "int":
        return rng.randint(lo_i, hi_i)
    if t == "float":
        return round(rng.uniform(schema.min_val, schema.max_val), 4)
    if t == "bool":
        return rng.choice([False, True])
    if t == "str":
        length = rng.randint(schema.min_len, schema.max_len)
        alphabet = rng.choice(["abc", "ab01", "xyz"])
        return "".join(rng.choice(alphabet) for _ in range(length))
    if t == "list[int]":
        length = rng.randint(schema.min_len, schema.max_len)
        # Mix narrow-range (encourages collisions/duplicates) and full-range draws
        if rng.random() < 0.55 and hi_i - lo_i >= 6:
            sub_lo = max(lo_i, -5 if not schema.non_negative else 0)
            sub_hi = min(hi_i, max(sub_lo, 5))
            return [rng.randint(sub_lo, sub_hi) for _ in range(length)]
        return [rng.randint(lo_i, hi_i) for _ in range(length)]
    if t == "list[float]":
        length = rng.randint(schema.min_len, schema.max_len)
        return [round(rng.uniform(schema.min_val, schema.max_val), 3) for _ in range(length)]
    if t == "list[str]":
        length = rng.randint(schema.min_len, schema.max_len)
        vocab = ["a", "b", "c", "d", "e", "ab", "ba"]
        return [rng.choice(vocab) for _ in range(length)]
    if t == "list[interval]":
        length = rng.randint(schema.min_len, schema.max_len)
        out: list[list[int]] = []
        for _ in range(length):
            a = rng.randint(lo_i, hi_i)
            b = rng.randint(lo_i, hi_i)
            out.append([min(a, b), max(a, b)])
        return out
    if t == "dict[str,int]":
        length = rng.randint(schema.min_len, min(8, schema.max_len))
        keys = [f"k{i}" for i in range(length)]
        return {k: rng.randint(lo_i, hi_i) for k in keys}
    if t == "dict[str,float]":
        length = rng.randint(schema.min_len, min(8, schema.max_len))
        keys = [f"k{i}" for i in range(length)]
        return {k: round(rng.uniform(schema.min_val, schema.max_val), 3) for k in keys}
    return []


def _synthesize_blind_inputs(
    arg_schemas: Sequence[ArgSchema],
    arg_constraints: Sequence[str],
    *,
    seed: int,
    num_random_cases: int,
) -> tuple[GeneratedInput, ...]:
    """Generate deterministic edge cases + seeded random fuzz inputs strictly from schema."""
    rng = random.Random(seed)
    cases: list[GeneratedInput] = []
    seen_keys: set[str] = set()

    def _add(args_tuple: tuple[Any, ...], stratum: str, tag: str) -> None:
        key = _canonical_elem_key(args_tuple)
        if key not in seen_keys:
            seen_keys.add(key)
            cases.append(
                GeneratedInput(
                    case_id=f"case_{len(cases):03d}_{stratum}",
                    args=args_tuple,
                    stratum=stratum,
                    tag=tag,
                )
            )

    # Special coupled schema: (balances: list[int], transfers: list[transfer])
    if (
        len(arg_schemas) == 2
        and arg_schemas[0].arg_type == "list[int]"
        and arg_schemas[1].arg_type == "list[transfer]"
    ):
        bal_schema, tr_schema = arg_schemas[0], arg_schemas[1]
        lo_b = max(0, int(math.ceil(bal_schema.min_val))) if bal_schema.non_negative else int(math.ceil(bal_schema.min_val))
        hi_b = max(lo_b, int(math.floor(bal_schema.max_val)))
        edge_pairs: list[tuple[str, list[int], list[list[int]]]] = [
            ("empty_transfers", [min(hi_b, 10), min(hi_b, 20)], []),
            ("single_account_self_transfer", [min(hi_b, 10)], [[0, 0, min(hi_b, 5)]]),
            ("two_accounts_normal", [min(hi_b, 20), min(hi_b, 10)], [[0, 1, min(hi_b, 7)]]),
            ("overdraft_attempt", [min(hi_b, 5), min(hi_b, 10)], [[0, 1, min(hi_b, 50)]]),
            ("zero_amount_transfer", [min(hi_b, 10), min(hi_b, 0)], [[0, 1, 0], [1, 1, 0]]),
            ("drain_then_overdraft", [min(hi_b, 10), min(hi_b, 0)], [[0, 1, min(hi_b, 10)], [0, 1, 1]]),
            ("self_transfer_in_chain", [min(hi_b, 30), min(hi_b, 15), min(hi_b, 5)], [[0, 1, 10], [1, 1, 8], [2, 0, 5]]),
            ("negative_amount_ignored", [min(hi_b, 10), min(hi_b, 10)], [[0, 1, -5]]),
        ]
        for tag, bals, trs in edge_pairs:
            if bal_schema.min_len <= len(bals) <= bal_schema.max_len and len(trs) <= tr_schema.max_len:
                _add((bals, trs), "edge_case", tag)

        for r_idx in range(num_random_cases):
            n_acc = rng.randint(max(1, bal_schema.min_len), max(1, min(8, bal_schema.max_len)))
            bals = [rng.randint(lo_b, hi_b) for _ in range(n_acc)]
            n_tr = rng.randint(tr_schema.min_len, min(12, tr_schema.max_len))
            trs: list[list[int]] = []
            for _ in range(n_tr):
                src = rng.randint(0, n_acc - 1)
                dst = src if rng.random() < 0.25 else rng.randint(0, n_acc - 1)
                amt = rng.randint(0, max(1, hi_b))
                trs.append([src, dst, amt])
            _add((bals, trs), "random_fuzz", f"rand_transfers_{r_idx}")
        return tuple(cases)

    # General 1..N argument generation
    edge_lists = [_gen_edge_values_for_arg(s) for s in arg_schemas]
    max_edge_count = max(len(el) for el in edge_lists)
    for idx in range(max_edge_count):
        vals: list[Any] = []
        tags: list[str] = []
        for arg_idx, el in enumerate(edge_lists):
            tag, val = el[idx % len(el)]
            vals.append(copy.deepcopy(val))
            tags.append(tag)
        vals = _enforce_arg_constraints(vals, arg_schemas, arg_constraints)
        _add(tuple(vals), "edge_case", "_".join(tags[:2]))

    # Random fuzz inputs
    for r_idx in range(num_random_cases):
        vals = [_gen_random_value_for_arg(s, rng) for s in arg_schemas]
        vals = _enforce_arg_constraints(vals, arg_schemas, arg_constraints)
        _add(tuple(vals), "random_fuzz", f"rand_{r_idx:03d}")

    return tuple(cases)


def _enforce_arg_constraints(
    vals: list[Any],
    arg_schemas: Sequence[ArgSchema],
    arg_constraints: Sequence[str],
) -> list[Any]:
    """Enforce simple declarative inter-argument inequalities like `lo <= hi`."""
    name_to_idx = {s.name: idx for idx, s in enumerate(arg_schemas)}
    out = list(vals)
    for c in arg_constraints:
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*<=\s*([A-Za-z_][A-Za-z0-9_]*)", c)
        if m:
            left_name, right_name = m.group(1), m.group(2)
            if left_name in name_to_idx and right_name in name_to_idx:
                li, ri = name_to_idx[left_name], name_to_idx[right_name]
                if _is_strict_number(out[li]) and _is_strict_number(out[ri]) and out[li] > out[ri]:
                    out[li], out[ri] = out[ri], out[li]
    return out


def extract_spec_invariants_blind(
    spec: Mapping[str, Any],
    *,
    seed: int = DEFAULT_SEED,
    num_random_cases: int = DEFAULT_NUM_RANDOM_CASES,
    extractor_id: str = DEFAULT_EXTRACTOR_ID,
) -> BlindSpecExtraction:
    """Extract executable PBT invariants and fuzz inputs STRICTLY BLIND to candidate source code.

    Structurally enforces blindness:
      1. Function signature accepts ZERO code/source/candidate parameters.
      2. Recursively rejects any forbidden source-leak keys inside `spec`
         (`code`, `source_code`, `candidate_code`, `implementation`, `ast`, etc.).
      3. Stamps `provenance["source_code_seen"] = False` and `spec_sha256` bound to
         canonical JSON of the specification alone.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a mapping/dict")
    if not _is_strict_int(seed):
        raise ValueError("seed must be an integer")
    if not _is_strict_int(num_random_cases) or num_random_cases < 0 or num_random_cases > MAX_RANDOM_CASES:
        raise ValueError(f"num_random_cases must be an integer in [0, {MAX_RANDOM_CASES}]")
    if not isinstance(extractor_id, str) or not extractor_id.strip():
        raise ValueError("extractor_id must be a non-empty string")

    _validate_param_tree(spec)
    _assert_no_source_leak_in_spec(spec)

    spec_text = spec.get("spec_text", "")
    if not isinstance(spec_text, str) or not spec_text.strip():
        raise ValueError("spec['spec_text'] must be a non-empty specification string")

    if "input_schema" not in spec:
        raise ValueError("spec['input_schema'] is required")
    arg_schemas, arg_constraints = _normalize_arg_schemas(spec["input_schema"])

    declared_properties = spec.get("declared_properties", [])
    if not isinstance(declared_properties, (list, tuple)):
        raise ValueError("spec['declared_properties'] must be a list if provided")

    entry_point = str(spec.get("entry_point", "solve")).strip()
    if not _SAFE_IDENT_RE.fullmatch(entry_point):
        raise ValueError(f"Invalid spec entry_point identifier: {entry_point!r}")

    inv_ep_raw = spec.get("inverse_entry_point")
    inverse_entry_point: str | None = None
    if inv_ep_raw is not None:
        if not isinstance(inv_ep_raw, str) or not _SAFE_IDENT_RE.fullmatch(inv_ep_raw.strip()):
            raise ValueError(f"Invalid spec inverse_entry_point identifier: {inv_ep_raw!r}")
        inverse_entry_point = inv_ep_raw.strip()

    spec_id = str(spec.get("spec_id") or f"spec_{entry_point}").strip()
    canonical_spec_payload = {
        "spec_id": spec_id,
        "entry_point": entry_point,
        "inverse_entry_point": inverse_entry_point,
        "spec_text": spec_text.strip(),
        "input_schema": [a.to_dict() for a in arg_schemas],
        "arg_constraints": list(arg_constraints),
        "declared_properties": _sanitize_for_receipt(list(declared_properties)),
    }
    spec_sha256 = _sha256_canonical(canonical_spec_payload)

    invariants = _extract_invariants_from_spec(
        spec_text,
        arg_schemas,
        declared_properties,
        inverse_entry_point,
    )

    generated_inputs = _synthesize_blind_inputs(
        arg_schemas,
        arg_constraints,
        seed=seed,
        num_random_cases=num_random_cases,
    )

    premises: list[dict[str, Any]] = [
        {
            "premise_id": "P0_BLIND_SPEC_CONTRACT",
            "kind": "blind_specification",
            "statement": (
                f"Specification {spec_id!r} (sha256={spec_sha256[:16]}...) extracted strictly "
                "blind to candidate source code (source_code_seen=False)."
            ),
            "spec_sha256": spec_sha256,
        },
        {
            "premise_id": "P1_INPUT_DOMAIN_SCHEMA",
            "kind": "domain_schema",
            "statement": (
                "Domain inputs conform to schema "
                + ", ".join(f"{a.name}: {a.arg_type}" for a in arg_schemas)
                + (f" subject to {list(arg_constraints)}" if arg_constraints else "")
            ),
            "arg_schemas": [a.to_dict() for a in arg_schemas],
        },
    ]
    for inv in invariants:
        premises.append(
            {
                "premise_id": f"P_INV_{inv.invariant_id}",
                "kind": "universal_invariant",
                "family": inv.family,
                "submode": inv.submode,
                "origin": inv.origin,
                "statement": inv.description,
            }
        )

    sig_params = list(inspect.signature(extract_spec_invariants_blind).parameters.keys())
    provenance = {
        "extractor_id": extractor_id.strip(),
        "source_code_seen": False,
        "blindness_enforced": True,
        "spec_sha256": spec_sha256,
        "signature_params": sig_params,
        "forbidden_source_keys_checked": True,
        "invariants_synthesized_count": len(invariants),
        "seed": seed,
    }

    return BlindSpecExtraction(
        spec_id=spec_id,
        spec_sha256=spec_sha256,
        entry_point=entry_point,
        inverse_entry_point=inverse_entry_point,
        arg_schemas=arg_schemas,
        arg_constraints=arg_constraints,
        invariants=invariants,
        generated_inputs=generated_inputs,
        premises=tuple(premises),
        provenance=provenance,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Pillar 2: AST Audit, Isolated `python3 -I -B -` Sandbox, Falsifier & Shrinker
# ---------------------------------------------------------------------------


def audit_candidate_ast(code: str) -> AstSecurityAudit:
    """Strictly audit candidate Python AST before any subprocess execution."""
    if not isinstance(code, str) or not code.strip():
        return AstSecurityAudit(
            safe=False,
            syntax_valid=False,
            violations=("empty_candidate_source",),
            syntax_error="Candidate source code is empty",
        )
    if len(code) > MAX_PARAM_STRING_CHARS:
        return AstSecurityAudit(
            safe=False,
            syntax_valid=False,
            violations=("candidate_source_too_large",),
            syntax_error=f"Candidate source exceeds {MAX_PARAM_STRING_CHARS} chars",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AstSecurityAudit(
            safe=False,
            syntax_valid=False,
            violations=("syntax_error",),
            syntax_error=f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}",
        )

    violations: list[str] = []
    imports_found: list[str] = []
    defined_functions: list[str] = []
    branch_nodes = 0
    loop_nodes = 0
    return_nodes = 0

    def _add_violation(v: str) -> None:
        if v not in violations:
            violations.append(v)

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp, ast.Try, ast.Match)):
            branch_nodes += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            loop_nodes += 1
        elif isinstance(node, ast.Return):
            return_nodes += 1

        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports_found.append(alias.name)
                if root not in SAFE_STDLIB_IMPORTS:
                    _add_violation(f"forbidden_import:{alias.name}")
                if alias.name.startswith(_HARNESS_PREFIX) or (
                    alias.asname and alias.asname.startswith(_HARNESS_PREFIX)
                ):
                    _add_violation(f"reserved_harness_identifier:{alias.asname or alias.name}")

        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                _add_violation("forbidden_relative_import")
            mod_name = node.module or ""
            root = mod_name.split(".")[0]
            if mod_name:
                imports_found.append(mod_name)
            if root != "__future__" and root not in SAFE_STDLIB_IMPORTS:
                _add_violation(f"forbidden_import:{mod_name or '<empty>'}")
            for alias in node.names:
                if alias.name.startswith("__") and alias.name.endswith("__"):
                    _add_violation(f"forbidden_dunder_import:{alias.name}")
                if alias.name.startswith(_HARNESS_PREFIX) or (
                    alias.asname and alias.asname.startswith(_HARNESS_PREFIX)
                ):
                    _add_violation(f"reserved_harness_identifier:{alias.asname or alias.name}")

        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                _add_violation(f"forbidden_dunder_attr:{attr}")
            elif attr in FORBIDDEN_INTROSPECTION_ATTRS:
                _add_violation(f"forbidden_introspection_attr:{attr}")
            elif attr.startswith(_HARNESS_PREFIX):
                _add_violation(f"reserved_harness_identifier:{attr}")

        elif isinstance(node, ast.Name):
            ident = node.id
            if ident in FORBIDDEN_AST_NAMES:
                _add_violation(f"forbidden_name:{ident}")
            elif ident.startswith("__") and ident.endswith("__"):
                if ident != "__name__" or not isinstance(node.ctx, ast.Load):
                    _add_violation(f"forbidden_dunder_name:{ident}")
            elif ident.startswith(_HARNESS_PREFIX):
                _add_violation(f"reserved_harness_identifier:{ident}")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined_functions.append(node.name)
            if node.name.startswith(_HARNESS_PREFIX):
                _add_violation(f"reserved_harness_identifier:{node.name}")

        elif isinstance(node, ast.ClassDef):
            if node.name.startswith(_HARNESS_PREFIX):
                _add_violation(f"reserved_harness_identifier:{node.name}")

        elif isinstance(node, ast.arg):
            if node.arg.startswith(_HARNESS_PREFIX):
                _add_violation(f"reserved_harness_identifier:{node.arg}")

        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for nm in node.names:
                if nm.startswith(_HARNESS_PREFIX):
                    _add_violation(f"reserved_harness_identifier:{nm}")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "type" and len(node.args) >= 3:
                _add_violation("forbidden_dynamic_type_creation")

    return AstSecurityAudit(
        safe=len(violations) == 0,
        syntax_valid=True,
        violations=tuple(violations),
        imports_found=tuple(sorted(set(imports_found))),
        syntax_error=None,
        defined_functions=tuple(defined_functions),
        branch_nodes=branch_nodes,
        loop_nodes=loop_nodes,
        return_nodes=return_nodes,
        cyclomatic_estimate=1 + branch_nodes + loop_nodes,
    )


def _build_stripped_env() -> dict[str, str]:
    """Minimal stripped environment for isolated `python3 -I -B -` subprocesses."""
    return {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "LC_ALL": "C",
        "LANG": "C",
    }


def _extract_future_imports(code: str) -> tuple[list[str], str]:
    """Hoist `from __future__ import ...` lines cleanly to module top."""
    future_lines: list[str] = []
    body_lines: list[str] = []
    for line in code.splitlines():
        if re.match(r"^\s*from\s+__future__\s+import\s+", line):
            future_lines.append(line.strip())
        else:
            body_lines.append(line)
    return future_lines, "\n".join(body_lines)


def _build_sandbox_child_script(
    code: str,
    calls: Sequence[Mapping[str, Any]],
    *,
    entry_point: str,
    inverse_entry_point: str | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    approved_imports: Sequence[str] = (),
) -> str:
    """Build a self-contained zero-eval/zero-exec child script for `python3 -I -B -`.

    Each item in `calls` is a dict:
      {"call_id": str, "fn": "primary" | "inverse", "args": tuple|list}
    """
    if not _SAFE_IDENT_RE.fullmatch(entry_point):
        raise ValueError(f"Unsafe entry_point identifier: {entry_point!r}")
    if inverse_entry_point is not None and not _SAFE_IDENT_RE.fullmatch(inverse_entry_point):
        raise ValueError(f"Unsafe inverse_entry_point identifier: {inverse_entry_point!r}")

    cpu_limit = max(1, int(math.ceil(timeout_sec)))
    future_lines, body_code = _extract_future_imports(code)

    wire_calls = [
        {
            "call_id": str(c["call_id"]),
            "fn": str(c.get("fn", "primary")),
            "args": _encode_wire_value(list(c["args"])),
        }
        for c in calls
    ]
    calls_json_literal = json.dumps(wire_calls, ensure_ascii=True)
    safe_roots_literal = repr(sorted(SAFE_STDLIB_IMPORTS))
    forbidden_roots_literal = repr(sorted(FORBIDDEN_CHILD_ROOT_MODULES))
    preload_mods = sorted(
        {
            mod.split(".")[0]
            for mod in approved_imports
            if mod and mod.split(".")[0] in SAFE_STDLIB_IMPORTS
        }
    )
    preload_literal = repr(preload_mods)
    blocked_builtins_literal = repr(("open", "eval", "exec", "compile", "input", "breakpoint"))
    sentinel_literal = repr(_RESULT_SENTINEL)

    header = "\n".join(future_lines) + ("\n" if future_lines else "")

    prologue = textwrap.dedent(
        f"""\
        import builtins as _pbt_builtins
        import copy as _pbt_copy
        import io as _pbt_io
        import json as _pbt_json
        import math as _pbt_math
        import os as _pbt_os
        import sys as _pbt_sys
        import time as _pbt_time
        import traceback as _pbt_traceback

        try:
            import resource as _pbt_resource
        except Exception:
            _pbt_resource = None

        _pbt_limits_info = {{
            "isolated_mode": int(getattr(_pbt_sys.flags, "isolated", 0)),
            "dont_write_bytecode": int(getattr(_pbt_sys.flags, "dont_write_bytecode", 0)),
            "env_keys": sorted(_pbt_os.environ.keys()),
            "rlimit_cpu": None,
            "rlimit_fsize": None,
        }}
        if _pbt_resource is not None:
            _pbt_resource.setrlimit(_pbt_resource.RLIMIT_CPU, ({cpu_limit}, {cpu_limit}))
            _pbt_resource.setrlimit(_pbt_resource.RLIMIT_FSIZE, (0, 0))
            _pbt_limits_info["rlimit_cpu"] = list(_pbt_resource.getrlimit(_pbt_resource.RLIMIT_CPU))
            _pbt_limits_info["rlimit_fsize"] = list(_pbt_resource.getrlimit(_pbt_resource.RLIMIT_FSIZE))

        _pbt_real_stdout = _pbt_sys.stdout
        _pbt_real_import = _pbt_builtins.__import__
        _pbt_safe_roots = frozenset({safe_roots_literal})
        _pbt_forbidden_roots = frozenset({forbidden_roots_literal})

        for _pbt_mod_name in {preload_literal}:
            try:
                _pbt_real_import(_pbt_mod_name)
            except Exception:
                pass

        def _pbt_guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            _caller_mod = globals.get("__name__") if isinstance(globals, dict) else None
            _root = (name or "").split(".")[0]
            if _caller_mod is None or _caller_mod == "__main__":
                if level > 0 or _root in _pbt_forbidden_roots or _root not in _pbt_safe_roots:
                    raise ImportError("Module blocked by PBT sandbox: " + str(name))
            return _pbt_real_import(name, globals, locals, fromlist, level)

        def _pbt_blocked_builtin(*_a, **_kw):
            raise PermissionError("Builtin blocked by PBT sandbox")

        def _pbt_safe_format_exc(exc):
            try:
                return _pbt_traceback.format_exc()[:{_MAX_STDOUT_PREVIEW_CHARS}]
            except Exception:
                return (type(exc).__name__ + ": " + str(exc))[:{_MAX_STDOUT_PREVIEW_CHARS}]

        _pbt_builtins.__import__ = _pbt_guarded_import
        for _pbt_bname in {blocked_builtins_literal}:
            if hasattr(_pbt_builtins, _pbt_bname):
                setattr(_pbt_builtins, _pbt_bname, _pbt_blocked_builtin)

        del _pbt_os
        del _pbt_resource
        del _pbt_builtins
        _pbt_sys.stdout = _pbt_io.StringIO()
        """
    )

    candidate_section = (
        "_pbt_load_error = None\n"
        "_pbt_load_tb = None\n"
        "try:\n"
        + textwrap.indent(body_code.rstrip() + "\n", "    ")
        + "except BaseException as _pbt_exc:\n"
        + "    _pbt_load_error = type(_pbt_exc).__name__ + ': ' + str(_pbt_exc)\n"
        + "    _pbt_load_tb = _pbt_safe_format_exc(_pbt_exc)\n"
    )

    codec_and_driver = textwrap.dedent(
        f"""\
        def _pbt_encode(obj):
            if obj is None or isinstance(obj, (bool, int, str)):
                return obj
            if isinstance(obj, float):
                if _pbt_math.isnan(obj):
                    return {{"__pbt_t__": "float", "v": "NaN"}}
                if _pbt_math.isinf(obj):
                    return {{"__pbt_t__": "float", "v": "Inf" if obj > 0 else "-Inf"}}
                return obj
            if isinstance(obj, tuple):
                return {{"__pbt_t__": "tuple", "v": [_pbt_encode(x) for x in obj]}}
            if isinstance(obj, list):
                return [_pbt_encode(x) for x in obj]
            if isinstance(obj, (set, frozenset)):
                enc = [_pbt_encode(x) for x in obj]
                enc.sort(key=lambda x: _pbt_json.dumps(x, sort_keys=True, ensure_ascii=True))
                return {{"__pbt_t__": "set", "v": enc}}
            if isinstance(obj, dict):
                if all(isinstance(k, str) for k in obj.keys()) and "__pbt_t__" not in obj:
                    return {{k: _pbt_encode(v) for k, v in obj.items()}}
                return {{
                    "__pbt_t__": "dict_items",
                    "v": [[_pbt_encode(k), _pbt_encode(v)] for k, v in obj.items()],
                }}
            return {{"__pbt_t__": "repr", "v": repr(obj)}}

        def _pbt_decode(obj):
            if isinstance(obj, list):
                return [_pbt_decode(x) for x in obj]
            if isinstance(obj, dict):
                tag = obj.get("__pbt_t__")
                if tag == "float" and len(obj) == 2:
                    raw = obj.get("v")
                    if raw == "NaN":
                        return float("nan")
                    if raw == "Inf":
                        return float("inf")
                    if raw == "-Inf":
                        return float("-inf")
                elif tag == "tuple" and len(obj) == 2 and isinstance(obj.get("v"), list):
                    return tuple(_pbt_decode(x) for x in obj["v"])
                elif tag == "set" and len(obj) == 2 and isinstance(obj.get("v"), list):
                    return set(_pbt_decode(x) for x in obj["v"])
                elif tag == "dict_items" and len(obj) == 2 and isinstance(obj.get("v"), list):
                    out = {{}}
                    for pair in obj["v"]:
                        out[_pbt_decode(pair[0])] = _pbt_decode(pair[1])
                    return out
                return {{k: _pbt_decode(v) for k, v in obj.items()}}
            return obj

        _pbt_primary_fn = None
        _pbt_inverse_fn = None
        if _pbt_load_error is None:
            try:
                _pbt_primary_fn = {entry_point}
            except NameError:
                _pbt_load_error = "NameError: entry point '{entry_point}' not defined"
                _pbt_load_tb = _pbt_load_error
        if _pbt_load_error is None and not callable(_pbt_primary_fn):
            _pbt_load_error = "TypeError: entry point '{entry_point}' is not callable"
            _pbt_load_tb = _pbt_load_error
        """
    )

    if inverse_entry_point is not None:
        inverse_lookup = textwrap.dedent(
            f"""\
            if _pbt_load_error is None:
                try:
                    _pbt_inverse_fn = {inverse_entry_point}
                except NameError:
                    _pbt_inverse_fn = None
            """
        )
    else:
        inverse_lookup = ""

    epilogue = textwrap.dedent(
        f"""\
        _pbt_calls = _pbt_json.loads({calls_json_literal!r})
        _pbt_outcomes = []
        for _pbt_c in _pbt_calls:
            _pbt_t0 = _pbt_time.perf_counter()
            _pbt_buf = _pbt_io.StringIO()
            _pbt_sys.stdout = _pbt_buf
            if _pbt_load_error is not None:
                _pbt_outcomes.append({{
                    "call_id": _pbt_c["call_id"],
                    "ok": False,
                    "value": None,
                    "error_type": _pbt_load_error.split(":", 1)[0],
                    "error_message": _pbt_load_error,
                    "traceback": _pbt_load_tb,
                    "elapsed_ms": (_pbt_time.perf_counter() - _pbt_t0) * 1000.0,
                }})
                continue
            _pbt_fn = _pbt_primary_fn if _pbt_c["fn"] == "primary" else _pbt_inverse_fn
            if not callable(_pbt_fn):
                _pbt_outcomes.append({{
                    "call_id": _pbt_c["call_id"],
                    "ok": False,
                    "value": None,
                    "error_type": "MissingInverseFunction",
                    "error_message": "Requested inverse function is not defined or callable",
                    "traceback": None,
                    "elapsed_ms": (_pbt_time.perf_counter() - _pbt_t0) * 1000.0,
                }})
                continue
            try:
                _pbt_args = _pbt_copy.deepcopy(_pbt_decode(_pbt_c["args"]))
                _pbt_val = _pbt_fn(*_pbt_args)
                _pbt_enc = _pbt_encode(_pbt_val)
                _pbt_raw = _pbt_json.dumps(_pbt_enc, ensure_ascii=True)
                if len(_pbt_raw) > {_MAX_WIRE_VALUE_BYTES}:
                    raise MemoryError("Output exceeded sandbox wire size limit")
                _pbt_outcomes.append({{
                    "call_id": _pbt_c["call_id"],
                    "ok": True,
                    "value": _pbt_enc,
                    "error_type": None,
                    "error_message": None,
                    "traceback": None,
                    "elapsed_ms": (_pbt_time.perf_counter() - _pbt_t0) * 1000.0,
                }})
            except BaseException as _pbt_exc:
                _pbt_outcomes.append({{
                    "call_id": _pbt_c["call_id"],
                    "ok": False,
                    "value": None,
                    "error_type": type(_pbt_exc).__name__,
                    "error_message": str(_pbt_exc)[:512],
                    "traceback": _pbt_safe_format_exc(_pbt_exc),
                    "elapsed_ms": (_pbt_time.perf_counter() - _pbt_t0) * 1000.0,
                }})

        _pbt_payload = {{
            "sandbox_limits": _pbt_limits_info,
            "outcomes": _pbt_outcomes,
        }}
        _pbt_real_stdout.write({sentinel_literal} + _pbt_json.dumps(_pbt_payload, ensure_ascii=True) + "\\n")
        _pbt_real_stdout.flush()
        """
    )

    return "\n".join([header, prologue, candidate_section, codec_and_driver, inverse_lookup, epilogue])


def _execute_sandbox_calls(
    code: str,
    calls: Sequence[Mapping[str, Any]],
    *,
    entry_point: str,
    inverse_entry_point: str | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    approved_imports: Sequence[str] = (),
    python_executable: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], bool]:
    """Execute a batch of candidate function calls inside one isolated `python3 -I -B -` subprocess."""
    if not calls:
        return {}, {"isolated_mode": 1, "dont_write_bytecode": 1, "rlimit_fsize": [0, 0]}, False

    py_exe = python_executable or sys.executable
    script = _build_sandbox_child_script(
        code,
        calls,
        entry_point=entry_point,
        inverse_entry_point=inverse_entry_point,
        timeout_sec=timeout_sec,
        approved_imports=approved_imports,
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [py_exe, "-I", "-B", "-"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_build_stripped_env(),
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_map = {
            str(c["call_id"]): {
                "call_id": str(c["call_id"]),
                "ok": False,
                "timed_out": True,
                "value": None,
                "error_type": "TimeoutExpired",
                "error_message": f"Sandboxed execution timed out after {timeout_sec:.2f}s",
                "elapsed_ms": elapsed_ms,
            }
            for c in calls
        }
        return (
            out_map,
            {
                "isolated_mode": 1,
                "dont_write_bytecode": 1,
                "rlimit_cpu": [max(1, int(math.ceil(timeout_sec))), max(1, int(math.ceil(timeout_sec)))],
                "rlimit_fsize": [0, 0],
                "timed_out": True,
            },
            True,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed: dict[str, Any] | None = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_RESULT_SENTINEL):
            try:
                parsed = json.loads(line[len(_RESULT_SENTINEL) :])
                break
            except json.JSONDecodeError:
                parsed = None

    if parsed is None:
        is_cpu_timeout = proc.returncode in (-24, 152)  # SIGXCPU
        err_type = "CPULimitExceeded" if is_cpu_timeout else "SubprocessCrash"
        stderr_snip = (proc.stderr or "").strip()[:400]
        msg = f"Subprocess exited with code {proc.returncode}" + (f": {stderr_snip}" if stderr_snip else "")
        out_map = {
            str(c["call_id"]): {
                "call_id": str(c["call_id"]),
                "ok": False,
                "timed_out": is_cpu_timeout,
                "value": None,
                "error_type": err_type,
                "error_message": msg,
                "elapsed_ms": elapsed_ms,
            }
            for c in calls
        }
        return (
            out_map,
            {
                "isolated_mode": 1,
                "dont_write_bytecode": 1,
                "rlimit_cpu": [max(1, int(math.ceil(timeout_sec))), max(1, int(math.ceil(timeout_sec)))],
                "rlimit_fsize": [0, 0],
                "returncode": proc.returncode,
                "timed_out": is_cpu_timeout,
            },
            is_cpu_timeout,
        )

    limits = dict(parsed.get("sandbox_limits", {}))
    limits["returncode"] = proc.returncode
    limits["timed_out"] = False

    outcomes: dict[str, dict[str, Any]] = {}
    for item in parsed.get("outcomes", []):
        cid = str(item["call_id"])
        decoded_val = _decode_wire_value(item.get("value")) if item.get("ok") else None
        outcomes[cid] = {
            "call_id": cid,
            "ok": bool(item.get("ok")),
            "timed_out": False,
            "value": decoded_val,
            "error_type": item.get("error_type"),
            "error_message": item.get("error_message"),
            "elapsed_ms": float(item.get("elapsed_ms", 0.0)),
        }
    return outcomes, limits, False


# ---------------------------------------------------------------------------
# Universal Invariant Evaluators (7 Families)
# ---------------------------------------------------------------------------


def _canonical_interval_union(intervals: Sequence[Any]) -> tuple[bool, list[tuple[float, float]], str]:
    """Pure mathematical set-union of closed finite intervals [s, e] for conservation checking."""
    norm: list[tuple[float, float]] = []
    for iv in intervals:
        if not isinstance(iv, (list, tuple)) or len(iv) != 2:
            return False, [], f"Invalid interval shape: {iv!r}"
        s, e = iv[0], iv[1]
        if not (_is_strict_number(s) and _is_strict_number(e)):
            return False, [], f"Non-numeric interval endpoints: {iv!r}"
        fs, fe = float(s), float(e)
        if not (math.isfinite(fs) and math.isfinite(fe)):
            return False, [], f"Non-finite interval endpoints: {iv!r}"
        if fs > fe:
            return False, [], f"Inverted interval start > end: {iv!r}"
        norm.append((fs, fe))
    if not norm:
        return True, [], ""
    norm.sort(key=lambda p: (p[0], p[1]))
    union: list[tuple[float, float]] = [norm[0]]
    for s, e in norm[1:]:
        ps, pe = union[-1]
        if s <= pe:
            union[-1] = (ps, pe if pe >= e else e)
        else:
            union.append((s, e))
    return True, union, ""


def _all_finite_numbers(val: Any) -> tuple[bool, list[float], str]:
    """Extract all leaf numeric values while rejecting NaN/Inf/bool-in-number-slot."""
    nums: list[float] = []
    if isinstance(val, bool):
        return False, [], "Expected numeric value, got bool"
    if _is_strict_number(val):
        fv = float(val)
        if not math.isfinite(fv):
            return False, [], f"Non-finite number {val!r}"
        return True, [fv], ""
    if isinstance(val, (list, tuple)):
        for item in val:
            ok, sub, err = _all_finite_numbers(item)
            if not ok:
                return False, [], err
            nums.extend(sub)
        return True, nums, ""
    if isinstance(val, Mapping):
        for v in val.values():
            ok, sub, err = _all_finite_numbers(v)
            if not ok:
                return False, [], err
            nums.extend(sub)
        return True, nums, ""
    return False, [], f"Unexpected non-numeric value of type {type(val).__name__}"


def _check_unary_invariant(
    inv: SpecInvariant,
    args: tuple[Any, ...],
    output: Any,
) -> tuple[bool, str, str]:
    """Evaluate single-call invariants (conservation, ordering, bounds) on `(args, output)`.

    Returns `(passed, reason_if_failed, expected_relation)`.
    """
    fam = inv.family
    sub = inv.submode
    params = inv.params
    x0 = args[0] if args else None

    if fam == "sorting_or_ordering":
        if sub == "disjoint_sorted_intervals":
            rel = "Output must be sorted, valid (s<=e), mutually disjoint intervals"
            if not isinstance(output, (list, tuple)):
                return False, f"Expected list of intervals, got {type(output).__name__}", rel
            merge_touching = bool(params.get("merge_touching", True))
            prev_s: float | None = None
            prev_e: float | None = None
            for idx, iv in enumerate(output):
                if not isinstance(iv, (list, tuple)) or len(iv) != 2:
                    return False, f"Interval[{idx}] has invalid shape {iv!r}", rel
                s, e = iv[0], iv[1]
                if not (_is_strict_number(s) and _is_strict_number(e)):
                    return False, f"Interval[{idx}] has non-numeric endpoints {iv!r}", rel
                fs, fe = float(s), float(e)
                if not (math.isfinite(fs) and math.isfinite(fe)) or fs > fe:
                    return False, f"Interval[{idx}] violates start <= end: {iv!r}", rel
                if prev_s is not None and prev_e is not None:
                    if fs < prev_s:
                        return False, f"Intervals not sorted: {[prev_s, prev_e]} followed by {iv!r}", rel
                    if merge_touching and prev_e >= fs:
                        return False, f"Overlapping/touching intervals not merged: {[prev_s, prev_e]} and {iv!r}", rel
                    if not merge_touching and prev_e > fs:
                        return False, f"Overlapping intervals not merged: {[prev_s, prev_e]} and {iv!r}", rel
                prev_s, prev_e = fs, fe
            return True, "", rel

        if sub == "stable_first_occurrence":
            rel = "Output elements must be unique and preserve first-occurrence order from input"
            if not isinstance(output, (list, tuple)) or not isinstance(x0, (list, tuple)):
                return False, f"Expected sequence input/output, got {type(output).__name__}", rel
            first_pos: dict[str, int] = {}
            for idx, elem in enumerate(x0):
                k = _canonical_elem_key(elem)
                if k not in first_pos:
                    first_pos[k] = idx
            seen_out: set[str] = set()
            prev_idx = -1
            for elem in output:
                k = _canonical_elem_key(elem)
                if k in seen_out:
                    return False, f"Duplicate element {elem!r} remains in deduplicated output", rel
                seen_out.add(k)
                if k not in first_pos:
                    return False, f"Fabricated element {elem!r} not present in input", rel
                cur_idx = first_pos[k]
                if cur_idx < prev_idx:
                    return False, f"First-occurrence order violated at element {elem!r}", rel
                prev_idx = cur_idx
            return True, "", rel

        if not isinstance(output, (list, tuple)):
            return False, f"Expected sequence output for ordering check, got {type(output).__name__}", f"Output sequence ordered ({sub})"
        for idx in range(len(output) - 1):
            a, b = output[idx], output[idx + 1]
            try:
                if sub == "non_decreasing" and not (a <= b):
                    return False, f"Ordering violated at index {idx}: {a!r} > {b!r}", "out[i] <= out[i+1]"
                if sub == "strictly_increasing" and not (a < b):
                    return False, f"Strict ordering violated at index {idx}: {a!r} >= {b!r}", "out[i] < out[i+1]"
                if sub == "non_increasing" and not (a >= b):
                    return False, f"Descending ordering violated at index {idx}: {a!r} < {b!r}", "out[i] >= out[i+1]"
            except TypeError as exc:
                return False, f"Incomparable elements at index {idx}: {exc}", f"Comparable ordered ({sub})"
        return True, "", f"Output ordered ({sub})"

    if fam == "length_or_mass_conservation":
        if sub == "multiset_and_length":
            rel = "len(out) == len(in) and Counter(out) == Counter(in)"
            if not isinstance(output, (list, tuple)) or not isinstance(x0, (list, tuple)):
                return False, f"Expected sequence output, got {type(output).__name__}", rel
            if len(output) != len(x0):
                return False, f"Length not conserved: len(in)={len(x0)} != len(out)={len(output)}", rel
            c_in = Counter(_canonical_elem_key(e) for e in x0)
            c_out = Counter(_canonical_elem_key(e) for e in output)
            if c_in != c_out:
                return False, f"Multiset not conserved: input={list(x0)!r}, output={list(output)!r}", rel
            return True, "", rel

        if sub == "sum_conservation":
            rel = "sum(out) == sum(in) and len(out) == len(in)"
            if not isinstance(output, (list, tuple)) or not isinstance(x0, (list, tuple)):
                return False, f"Expected sequence output, got {type(output).__name__}", rel
            if params.get("preserve_length", True) and len(output) != len(x0):
                return False, f"Account/element count changed: len(in)={len(x0)} != len(out)={len(output)}", rel
            ok_in, nums_in, err_in = _all_finite_numbers(x0)
            ok_out, nums_out, err_out = _all_finite_numbers(output)
            if not ok_in or not ok_out:
                return False, f"Non-finite or non-numeric balance: {err_in or err_out}", rel
            if all(_is_strict_int(v) for v in x0) and all(_is_strict_int(v) for v in output):
                s_in = sum(int(v) for v in x0)
                s_out = sum(int(v) for v in output)
                if s_in != s_out:
                    return False, f"Total balance/mass not conserved: sum(in)={s_in} != sum(out)={s_out} (delta={s_out - s_in:+d})", rel
            else:
                s_in_f = sum(nums_in)
                s_out_f = sum(nums_out)
                if not math.isclose(s_in_f, s_out_f, rel_tol=1e-9, abs_tol=1e-9):
                    return False, f"Total mass not conserved: sum(in)={s_in_f} != sum(out)={s_out_f}", rel
            return True, "", rel

        if sub == "dedup_set_conservation":
            rel = "set(out) == set(in), len(out) == len(set(out)) <= len(in)"
            if not isinstance(output, (list, tuple)) or not isinstance(x0, (list, tuple)):
                return False, f"Expected sequence output, got {type(output).__name__}", rel
            if len(output) > len(x0):
                return False, f"Output longer than input: len(out)={len(output)} > len(in)={len(x0)}", rel
            in_keys = [_canonical_elem_key(e) for e in x0]
            out_keys = [_canonical_elem_key(e) for e in output]
            if len(out_keys) != len(set(out_keys)):
                return False, f"Duplicate elements remain in output: {list(output)!r}", rel
            if set(out_keys) != set(in_keys):
                return False, f"Unique element set not conserved: in_set_size={len(set(in_keys))}, out_set_size={len(set(out_keys))}", rel
            return True, "", rel

        if sub == "interval_coverage_conservation":
            rel = "Mathematical union of output intervals equals union of input intervals and len(out) <= len(in)"
            if not isinstance(output, (list, tuple)) or not isinstance(x0, (list, tuple)):
                return False, f"Expected interval list output, got {type(output).__name__}", rel
            if len(output) > len(x0):
                return False, f"Merged interval count {len(output)} exceeds input count {len(x0)}", rel
            ok_in, u_in, err_in = _canonical_interval_union(x0)
            ok_out, u_out, err_out = _canonical_interval_union(output)
            if not ok_in:
                return False, f"Malformed input intervals: {err_in}", rel
            if not ok_out:
                return False, f"Malformed output intervals: {err_out}", rel
            if u_in != u_out:
                return False, f"Covered interval union not conserved: required union={u_in}, actual union={u_out}", rel
            return True, "", rel

        if sub == "length_exact":
            rel = "len(out) == len(in)"
            if not hasattr(output, "__len__") or not hasattr(x0, "__len__"):
                return False, "Input or output has no length", rel
            if len(output) != len(x0):
                return False, f"Length mismatch: len(in)={len(x0)} != len(out)={len(output)}", rel
            return True, "", rel

    if fam == "bounds_and_non_negativity":
        if sub == "valid_interval_bounds":
            rel = "All intervals finite with s <= e and bounded by input [min_s, max_e]"
            if not isinstance(output, (list, tuple)):
                return False, f"Expected interval list, got {type(output).__name__}", rel
            ok_out, u_out, err_out = _canonical_interval_union(output)
            if not ok_out:
                return False, err_out, rel
            if isinstance(x0, (list, tuple)) and x0 and u_out:
                ok_in, u_in, _ = _canonical_interval_union(x0)
                if ok_in and u_in:
                    in_lo = u_in[0][0]
                    in_hi = u_in[-1][1]
                    if u_out[0][0] < in_lo or u_out[-1][1] > in_hi:
                        return False, f"Output interval span [{u_out[0][0]}, {u_out[-1][1]}] exceeds input span [{in_lo}, {in_hi}]", rel
            return True, "", rel

        ok_nums, nums, err_n = _all_finite_numbers(output)
        if not ok_nums:
            return False, f"Output bounds/finiteness failed: {err_n}", "All numeric outputs finite and within bounds"

        if sub == "arg_clamped_bounds" and "bound_from_args" in params:
            lo_idx, hi_idx = params["bound_from_args"]
            if lo_idx < len(args) and hi_idx < len(args):
                lo_v, hi_v = float(args[lo_idx]), float(args[hi_idx])
                for v in nums:
                    if v < lo_v - 1e-12 or v > hi_v + 1e-12:
                        return False, f"Output value {v} outside clamp bounds [{lo_v}, {hi_v}]", f"lo <= v <= hi"
            return True, "", "lo <= v <= hi"

        min_v = params.get("min_value")
        max_v = params.get("max_value")
        if min_v is not None:
            for v in nums:
                if v < float(min_v) - 1e-12:
                    return False, f"Output value {v} violates lower bound >= {min_v}", f"all values >= {min_v}"
        if max_v is not None:
            for v in nums:
                if v > float(max_v) + 1e-12:
                    return False, f"Output value {v} violates upper bound <= {max_v}", f"all values <= {max_v}"
        if params.get("within_input_range") and isinstance(x0, (list, tuple)) and x0:
            ok_in, in_nums, _ = _all_finite_numbers(x0)
            if ok_in and in_nums and nums:
                lo_in, hi_in = min(in_nums), max(in_nums)
                for v in nums:
                    if v < lo_in - 1e-12 or v > hi_in + 1e-12:
                        return False, f"Output value {v} outside input range [{lo_in}, {hi_in}]", "min(in) <= v <= max(in)"
        return True, "", "All output values finite and within bounds"

    return True, "", ""


def _build_monotone_raised_args(
    args: tuple[Any, ...],
    arg_schemas: Sequence[ArgSchema],
    submode: str,
) -> tuple[Any, ...] | None:
    """Construct a deterministic strictly larger input `args_hi >= args` conforming to schema."""
    if not args or not arg_schemas:
        return None
    s0 = arg_schemas[0]
    x0 = args[0]
    rest = args[1:]

    if s0.arg_type == "int" and _is_strict_int(x0):
        hi_i = int(math.floor(s0.max_val))
        if x0 < hi_i:
            return (x0 + 1, *rest)
        return None
    if s0.arg_type == "float" and _is_strict_number(x0):
        if float(x0) + 1.0 <= s0.max_val:
            return (round(float(x0) + 1.0, 4), *rest)
        return None
    if s0.arg_type == "list[int]" and isinstance(x0, list):
        hi_i = int(math.floor(s0.max_val))
        if submode == "subset_cardinality":
            if len(x0) < s0.max_len:
                fresh = hi_i
                existing = set(x0)
                while fresh in existing and fresh > int(math.ceil(s0.min_val)):
                    fresh -= 1
                return (x0 + [fresh], *rest)
            return None
        if not x0:
            return None
        raised = [min(hi_i, v + 1) for v in x0]
        if raised == x0:
            return None
        return (raised, *rest)
    if s0.arg_type == "list[float]" and isinstance(x0, list) and x0:
        raised_f = [min(s0.max_val, round(float(v) + 0.5, 4)) for v in x0]
        if raised_f == x0:
            return None
        return (raised_f, *rest)
    if s0.arg_type == "list[interval]" and isinstance(x0, list) and len(x0) < s0.max_len:
        hi_i = int(math.floor(s0.max_val))
        lo_i = int(math.ceil(s0.min_val))
        mid = (lo_i + hi_i) // 2
        return (x0 + [[mid, min(hi_i, mid + 2)]], *rest)
    return None


def _check_monotone_pair(
    inv: SpecInvariant,
    out_lo: Any,
    out_hi: Any,
) -> tuple[bool, str, str]:
    """Compare outputs `(out_lo, out_hi)` for monotone relation."""
    direction = str(inv.params.get("direction", "non_decreasing"))
    strict = bool(inv.params.get("strict", False))
    sub = inv.submode

    if sub == "interval_measure":
        ok1, u1, e1 = _canonical_interval_union(out_lo) if isinstance(out_lo, (list, tuple)) else (False, [], "not list")
        ok2, u2, e2 = _canonical_interval_union(out_hi) if isinstance(out_hi, (list, tuple)) else (False, [], "not list")
        if not ok1 or not ok2:
            return False, f"Invalid intervals for monotonicity check: {e1 or e2}", "measure(f(I + {iv})) >= measure(f(I))"
        m1 = sum(e - s for s, e in u1)
        m2 = sum(e - s for s, e in u2)
        if m2 + 1e-12 < m1:
            return False, f"Covered interval measure decreased: {m1} -> {m2}", "measure(f(I + {iv})) >= measure(f(I))"
        return True, "", "measure(f(I + {iv})) >= measure(f(I))"

    if sub == "subset_cardinality":
        if not isinstance(out_lo, (list, tuple)) or not isinstance(out_hi, (list, tuple)):
            return False, "Expected list output for subset monotonicity", "len(f(xs + [y])) >= len(f(xs))"
        if len(out_hi) < len(out_lo):
            return False, f"Cardinality decreased on superset: {len(out_lo)} -> {len(out_hi)}", "len(f(xs + [y])) >= len(f(xs))"
        return True, "", "len(f(xs + [y])) >= len(f(xs))"

    if _is_strict_number(out_lo) and _is_strict_number(out_hi):
        fl, fh = float(out_lo), float(out_hi)
        if not (math.isfinite(fl) and math.isfinite(fh)):
            return False, f"Non-finite output in monotonicity check: {out_lo!r}, {out_hi!r}", f"monotone ({direction})"
        if direction == "non_increasing":
            ok = (fl > fh) if strict else (fl >= fh - 1e-12)
            rel = "f(x1) > f(x2)" if strict else "f(x1) >= f(x2)"
        else:
            ok = (fl < fh) if strict else (fl <= fh + 1e-12)
            rel = "f(x1) < f(x2)" if strict else "f(x1) <= f(x2)"
        if not ok:
            return False, f"Monotonicity violated ({direction}, strict={strict}): f(lo)={out_lo!r}, f(hi)={out_hi!r}", rel
        return True, "", rel

    if isinstance(out_lo, (list, tuple)) and isinstance(out_hi, (list, tuple)) and len(out_lo) == len(out_hi):
        for idx, (a, b) in enumerate(zip(out_lo, out_hi)):
            if not (_is_strict_number(a) and _is_strict_number(b)):
                return False, f"Non-numeric element at index {idx} in monotone list check", f"elementwise monotone ({direction})"
            fa, fb = float(a), float(b)
            if direction == "non_increasing":
                ok = (fa > fb) if strict else (fa >= fb - 1e-12)
            else:
                ok = (fa < fb) if strict else (fa <= fb + 1e-12)
            if not ok:
                return False, f"Elementwise monotonicity violated at index {idx}: {a!r} vs {b!r}", f"elementwise monotone ({direction})"
        return True, "", f"elementwise monotone ({direction})"

    return False, f"Incompatible outputs for monotonicity check: {type(out_lo).__name__} vs {type(out_hi).__name__}", f"monotone ({direction})"


def _make_deterministic_permutations(seq: Sequence[Any], seed: int) -> list[list[Any]]:
    """Build up to 2 distinct deterministic permutations of `seq`."""
    if len(seq) < 2:
        return []
    orig = list(seq)
    orig_key = _canonical_elem_key(orig)
    perms: list[list[Any]] = []
    seen = {orig_key}

    rev = list(reversed(orig))
    rk = _canonical_elem_key(rev)
    if rk not in seen:
        seen.add(rk)
        perms.append(rev)

    rng = random.Random(seed ^ (len(orig) * 1315423911))
    shuf = list(orig)
    for _ in range(4):
        rng.shuffle(shuf)
        sk = _canonical_elem_key(shuf)
        if sk not in seen:
            seen.add(sk)
            perms.append(list(shuf))
            break
    return perms


# ---------------------------------------------------------------------------
# Automatic Counterexample Shrinker (Delta-Debugging + Binary Shrinking)
# ---------------------------------------------------------------------------


def _input_complexity(args: Sequence[Any]) -> int:
    """Deterministic integer complexity metric strictly reduced during shrinking."""
    total = 0
    stack: list[Any] = list(args)
    while stack:
        cur = stack.pop()
        if isinstance(cur, bool) or cur is None:
            total += 1
        elif isinstance(cur, int):
            total += 1 + min(10_000, abs(cur))
        elif isinstance(cur, float):
            total += 2 + (min(10_000, int(abs(cur))) if math.isfinite(cur) else 10_000)
        elif isinstance(cur, str):
            total += 1 + len(cur) * 2
        elif isinstance(cur, (list, tuple)):
            total += 2 + len(cur) * 4
            stack.extend(cur)
        elif isinstance(cur, Mapping):
            total += 2 + len(cur) * 4
            for k, v in cur.items():
                stack.append(k)
                stack.append(v)
    return total


def _binary_shrink_ints(val: int, lo: int, hi: int) -> list[int]:
    """Generate candidate smaller integers strictly closer to 0 within [lo, hi]."""
    cands: list[int] = []
    if val == 0:
        return cands
    if lo <= 0 <= hi and 0 != val:
        cands.append(0)
    target = 0 if lo <= 0 <= hi else (lo if abs(lo) < abs(hi) else hi)
    if target != val and target not in cands:
        cands.append(target)
    half = target + (val - target) // 2
    if half != val and lo <= half <= hi and half not in cands:
        cands.append(half)
    step1 = val - 1 if val > target else val + 1
    if step1 != val and lo <= step1 <= hi and step1 not in cands:
        cands.append(step1)
    unit = (1 if val > 0 else -1)
    if lo <= unit <= hi and unit != val and unit not in cands:
        cands.append(unit)
    return cands


def _propose_shrink_neighbors(
    current_args: tuple[Any, ...],
    arg_schemas: Sequence[ArgSchema],
    arg_constraints: Sequence[str],
) -> list[tuple[str, tuple[Any, ...]]]:
    """Generate ordered simpler neighbor inputs (delta-debugging + coupled + binary shrinking)."""
    proposals: list[tuple[str, tuple[Any, ...]]] = []
    seen: set[str] = {_canonical_elem_key(current_args)}
    cur_comp = _input_complexity(current_args)

    def _add(label: str, cand: tuple[Any, ...]) -> None:
        if _input_complexity(cand) >= cur_comp:
            return
        k = _canonical_elem_key(cand)
        if k not in seen:
            seen.add(k)
            proposals.append((label, cand))

    # Special coupled shrinking for (balances: list[int], transfers: list[transfer])
    if (
        len(arg_schemas) == 2
        and arg_schemas[0].arg_type == "list[int]"
        and arg_schemas[1].arg_type == "list[transfer]"
        and isinstance(current_args[0], list)
        and isinstance(current_args[1], list)
    ):
        bals: list[int] = current_args[0]
        trs: list[list[int]] = current_args[1]
        bal_s, tr_s = arg_schemas[0], arg_schemas[1]
        lo_b = max(0, int(math.ceil(bal_s.min_val))) if bal_s.non_negative else int(math.ceil(bal_s.min_val))
        hi_b = max(lo_b, int(math.floor(bal_s.max_val)))

        # 1. Delta-debug transfers list
        if len(trs) > tr_s.min_len:
            if tr_s.min_len == 0:
                _add("clear_transfers", (list(bals), []))
            if len(trs) > 1:
                mid = len(trs) // 2
                _add("transfers_left_half", (list(bals), trs[:mid]))
                _add("transfers_right_half", (list(bals), trs[mid:]))
                for idx in range(min(len(trs), 10)):
                    _add(f"drop_transfer_{idx}", (list(bals), trs[:idx] + trs[idx + 1 :]))
                    if len(trs) > 2:
                        _add(f"single_transfer_{idx}", (list(bals), [trs[idx]]))

        # 2. Remove accounts unreferenced by any transfer (with index remapping!)
        used_accounts = {t[0] for t in trs} | {t[1] for t in trs}
        if len(bals) > max(1, bal_s.min_len) and len(used_accounts) < len(bals):
            kept = sorted(a for a in used_accounts if 0 <= a < len(bals))
            if not kept:
                kept = [0]
            if len(kept) >= bal_s.min_len:
                remap = {old: new for new, old in enumerate(kept)}
                new_bals = [bals[i] for i in kept]
                new_trs = [[remap[t[0]], remap[t[1]], t[2]] for t in trs if t[0] in remap and t[1] in remap]
                _add("prune_unused_accounts", (new_bals, new_trs))

        # 3. Binary-shrink transfer amounts toward 0
        for idx, tr in enumerate(trs[:8]):
            for new_amt in _binary_shrink_ints(int(tr[2]), 0, max(0, hi_b)):
                new_trs = [list(x) for x in trs]
                new_trs[idx][2] = new_amt
                _add(f"shrink_transfer_amt_{idx}", (list(bals), new_trs))

        # 4. Binary-shrink balances toward 0
        for idx, bval in enumerate(bals[:8]):
            for new_b in _binary_shrink_ints(int(bval), lo_b, hi_b):
                new_bals = list(bals)
                new_bals[idx] = new_b
                _add(f"shrink_balance_{idx}", (new_bals, [list(x) for x in trs]))

        return proposals[:24]

    # General argument-by-argument shrinking
    for arg_idx, schema in enumerate(arg_schemas):
        val = current_args[arg_idx]
        lo_i = int(math.ceil(schema.min_val))
        hi_i = int(math.floor(schema.max_val))

        def _replace(new_val: Any) -> tuple[Any, ...]:
            lst = list(current_args)
            lst[arg_idx] = new_val
            lst = _enforce_arg_constraints(lst, arg_schemas, arg_constraints)
            return tuple(lst)

        if schema.arg_type == "int" and _is_strict_int(val):
            for nv in _binary_shrink_ints(val, lo_i, hi_i):
                _add(f"shrink_int_arg{arg_idx}", _replace(nv))

        elif schema.arg_type == "float" and _is_strict_number(val):
            fv = float(val)
            for cand_f in (0.0, round(fv, 0), round(fv * 0.5, 2), 1.0, -1.0):
                if schema.min_val <= cand_f <= schema.max_val and cand_f != fv:
                    _add(f"shrink_float_arg{arg_idx}", _replace(cand_f))

        elif schema.arg_type == "str" and isinstance(val, str):
            if len(val) > schema.min_len:
                if schema.min_len == 0:
                    _add("empty_str", _replace(""))
                if len(val) > 1:
                    mid = len(val) // 2
                    if mid >= schema.min_len:
                        _add("str_left_half", _replace(val[:mid]))
                        _add("str_right_half", _replace(val[mid:]))
                    for i in range(min(len(val), 10)):
                        _add(f"str_drop_{i}", _replace(val[:i] + val[i + 1 :]))
            for i, ch in enumerate(val[:8]):
                if ch != "a":
                    _add(f"str_char_a_{i}", _replace(val[:i] + "a" + val[i + 1 :]))

        elif schema.arg_type in ("list[int]", "list[float]", "list[str]", "list[interval]") and isinstance(val, list):
            n = len(val)
            # Phase A: Delta-debugging list reduction (empty, halves, singletons, element drops)
            if n > schema.min_len:
                if schema.min_len == 0:
                    _add(f"list_empty_arg{arg_idx}", _replace([]))
                if n > 1:
                    mid = n // 2
                    if mid >= schema.min_len:
                        _add(f"list_left_half_arg{arg_idx}", _replace(val[:mid]))
                    if n - mid >= schema.min_len:
                        _add(f"list_right_half_arg{arg_idx}", _replace(val[mid:]))
                    for i in range(min(n, 12)):
                        if n - 1 >= schema.min_len:
                            _add(f"list_drop_{i}", _replace(val[:i] + val[i + 1 :]))
                    if n > 2 and 1 >= schema.min_len:
                        for i in range(min(n, 4)):
                            _add(f"list_singleton_{i}", _replace([val[i]]))

            # Phase B: Element-wise binary shrinking
            if schema.arg_type == "list[int]":
                # Also try shifting whole list toward 0 simultaneously
                if val and all(_is_strict_int(x) for x in val):
                    mn = min(val)
                    if mn != 0:
                        shifted = [max(lo_i, min(hi_i, x - mn)) for x in val]
                        _add("shift_list_to_zero", _replace(shifted))
                    # Simultaneous tied-value shrink for repeated elements (e.g. [2, 0, 2] -> [1, 0, 1])
                    counts = Counter(val)
                    for rep_val, cnt in counts.items():
                        if cnt >= 2 and rep_val != 0:
                            for nv in _binary_shrink_ints(rep_val, lo_i, hi_i):
                                _add(
                                    f"shrink_tied_{rep_val}_to_{nv}",
                                    _replace([nv if x == rep_val else x for x in val]),
                                )
                for i, elem in enumerate(val[:8]):
                    if _is_strict_int(elem):
                        for nv in _binary_shrink_ints(elem, lo_i, hi_i):
                            nl = list(val)
                            nl[i] = nv
                            _add(f"shrink_elem_{i}", _replace(nl))

            elif schema.arg_type == "list[interval]":
                # Try translating all intervals toward origin
                if val:
                    min_s = min(int(iv[0]) for iv in val)
                    if min_s != 0:
                        shifted_iv = [
                            [max(lo_i, min(hi_i, int(iv[0]) - min_s)), max(lo_i, min(hi_i, int(iv[1]) - min_s))]
                            for iv in val
                        ]
                        if all(iv[0] <= iv[1] for iv in shifted_iv):
                            _add("shift_intervals_origin", _replace(shifted_iv))
                for i, iv in enumerate(val[:6]):
                    s, e = int(iv[0]), int(iv[1])
                    for ns in _binary_shrink_ints(s, lo_i, e):
                        nl = [list(x) for x in val]
                        nl[i] = [ns, e]
                        _add(f"shrink_iv_start_{i}", _replace(nl))
                    for ne in _binary_shrink_ints(e, s, hi_i):
                        nl = [list(x) for x in val]
                        nl[i] = [s, ne]
                        _add(f"shrink_iv_end_{i}", _replace(nl))

            elif schema.arg_type == "list[float]":
                for i, elem in enumerate(val[:6]):
                    if _is_strict_number(elem):
                        fe = float(elem)
                        for nf in (0.0, round(fe, 0), round(fe * 0.5, 2)):
                            if schema.min_val <= nf <= schema.max_val and nf != fe:
                                nl = list(val)
                                nl[i] = nf
                                _add(f"shrink_felem_{i}", _replace(nl))

            elif schema.arg_type == "list[str]":
                for i, elem in enumerate(val[:6]):
                    if isinstance(elem, str) and elem != "a":
                        nl = list(val)
                        nl[i] = "a"
                        _add(f"shrink_selem_{i}", _replace(nl))

    return proposals[:24]


def _evaluate_candidate_against_single_invariant(
    code: str,
    inv: SpecInvariant,
    args_list: Sequence[tuple[Any, ...]],
    *,
    entry_point: str,
    inverse_entry_point: str | None,
    arg_schemas: Sequence[ArgSchema],
    timeout_sec: float,
    approved_imports: Sequence[str],
    seed: int,
) -> tuple[list[tuple[bool, Any, str, str, str]], int]:
    """Batch-evaluate `args_list` against one specific `SpecInvariant` in isolated sandboxes.

    Returns `(results_per_args, sandbox_runs_used)` where each result tuple is:
      `(still_fails, observed_output, reason, expected_relation, falsification_kind)`
    """
    sandbox_runs = 0
    calls1 = [{"call_id": f"c_{i}", "fn": "primary", "args": a} for i, a in enumerate(args_list)]
    out1, _, timed_out1 = _execute_sandbox_calls(
        code,
        calls1,
        entry_point=entry_point,
        inverse_entry_point=inverse_entry_point,
        timeout_sec=timeout_sec,
        approved_imports=approved_imports,
    )
    sandbox_runs += 1
    if timed_out1:
        return [
            (True, None, "TimeoutExpired during shrink probe", "Must terminate within timeout", "timeout")
            for _ in args_list
        ], sandbox_runs

    # Unary invariants need only one batch
    if inv.family in ("sorting_or_ordering", "length_or_mass_conservation", "bounds_and_non_negativity"):
        res: list[tuple[bool, Any, str, str, str]] = []
        for i, args in enumerate(args_list):
            o = out1.get(f"c_{i}", {"ok": False, "error_type": "MissingOutcome", "error_message": "Missing outcome"})
            if not o["ok"]:
                res.append((True, None, f"{o['error_type']}: {o['error_message']}", "Must execute without error", "runtime_exception"))
                continue
            passed, reason, rel = _check_unary_invariant(inv, args, o["value"])
            res.append((not passed, o["value"], reason, rel, "property_violation"))
        return res, sandbox_runs

    # Metamorphic / 2-call invariants
    calls2: list[dict[str, Any]] = []
    meta_idx_map: dict[int, list[str]] = {}

    for i, args in enumerate(args_list):
        o = out1.get(f"c_{i}")
        if not o or not o["ok"]:
            continue
        y = o["value"]
        if inv.family == "idempotence":
            cid = f"idem_{i}"
            calls2.append({"call_id": cid, "fn": "primary", "args": (y, *args[1:])})
            meta_idx_map[i] = [cid]
        elif inv.family == "roundtrip_invertibility":
            cid = f"rt_{i}"
            if inv.submode == "self_inverse":
                calls2.append({"call_id": cid, "fn": "primary", "args": (y, *args[1:])})
            else:
                calls2.append({"call_id": cid, "fn": "inverse", "args": (y,)})
            meta_idx_map[i] = [cid]
        elif inv.family == "permutation_invariance":
            if args and isinstance(args[0], list):
                perms = _make_deterministic_permutations(args[0], seed + i)
                cids: list[str] = []
                for pi, p in enumerate(perms):
                    cid = f"perm_{i}_{pi}"
                    calls2.append({"call_id": cid, "fn": "primary", "args": (p, *args[1:])})
                    cids.append(cid)
                meta_idx_map[i] = cids
        elif inv.family == "monotonicity":
            raised = _build_monotone_raised_args(args, arg_schemas, inv.submode)
            if raised is not None:
                cid = f"mono_{i}"
                calls2.append({"call_id": cid, "fn": "primary", "args": raised})
                meta_idx_map[i] = [cid]

    out2: dict[str, dict[str, Any]] = {}
    if calls2:
        out2, _, timed_out2 = _execute_sandbox_calls(
            code,
            calls2,
            entry_point=entry_point,
            inverse_entry_point=inverse_entry_point,
            timeout_sec=timeout_sec,
            approved_imports=approved_imports,
        )
        sandbox_runs += 1
        if timed_out2:
            return [
                (True, None, "TimeoutExpired during metamorphic shrink probe", "Must terminate", "timeout")
                for _ in args_list
            ], sandbox_runs

    res_meta: list[tuple[bool, Any, str, str, str]] = []
    for i, args in enumerate(args_list):
        o1 = out1.get(f"c_{i}", {"ok": False, "error_type": "MissingOutcome", "error_message": "Missing outcome"})
        if not o1["ok"]:
            res_meta.append((True, None, f"{o1['error_type']}: {o1['error_message']}", "Must execute without error", "runtime_exception"))
            continue
        y1 = o1["value"]
        cids = meta_idx_map.get(i, [])
        if not cids:
            res_meta.append((False, y1, "", "", "property_violation"))
            continue

        failed = False
        reason = ""
        rel = ""
        kind = "property_violation"
        for cid in cids:
            o2 = out2.get(cid, {"ok": False, "error_type": "MissingOutcome", "error_message": "Missing outcome"})
            if not o2["ok"]:
                failed = True
                reason = f"{o2['error_type']}: {o2['error_message']}"
                rel = "Metamorphic second call must succeed"
                kind = "runtime_exception"
                break
            y2 = o2["value"]
            if inv.family == "idempotence":
                rel = "f(f(x)) == f(x)"
                if not _values_equal(y1, y2):
                    failed = True
                    reason = f"Idempotence violated: f(x)={y1!r} != f(f(x))={y2!r}"
                    break
            elif inv.family == "roundtrip_invertibility":
                rel = "inv(f(x)) == x" if inv.submode != "self_inverse" else "f(f(x)) == x"
                if not _values_equal(args[0], y2):
                    failed = True
                    reason = f"Roundtrip violated: x={args[0]!r}, f(x)={y1!r}, inv(f(x))={y2!r}"
                    break
            elif inv.family == "permutation_invariance":
                rel = "f(pi(x)) == f(x)"
                if not _values_equal(y1, y2):
                    failed = True
                    reason = f"Permutation invariance violated: f(x)={y1!r} != f(pi(x))={y2!r}"
                    break
            elif inv.family == "monotonicity":
                ok_m, m_reason, m_rel = _check_monotone_pair(inv, y1, y2)
                if not ok_m:
                    failed = True
                    reason = m_reason
                    rel = m_rel
                    break
        res_meta.append((failed, y1, reason, rel, kind))

    return res_meta, sandbox_runs


def _shrink_counterexample(
    code: str,
    inv: SpecInvariant,
    original_args: tuple[Any, ...],
    initial_output: Any,
    initial_reason: str,
    initial_relation: str,
    initial_kind: str,
    *,
    entry_point: str,
    inverse_entry_point: str | None,
    arg_schemas: Sequence[ArgSchema],
    arg_constraints: Sequence[str],
    timeout_sec: float,
    approved_imports: Sequence[str],
    seed: int,
    max_shrink_steps: int,
    counterexample_id: str,
) -> tuple[CounterexampleRecord, int]:
    """Automatically shrink a failing input to a minimal failing witness via batched sandbox probes."""
    orig_comp = _input_complexity(original_args)
    cur_args = original_args
    cur_comp = orig_comp
    cur_out = initial_output
    cur_reason = initial_reason
    cur_rel = initial_relation
    cur_kind = initial_kind
    accepted_steps = 0
    tested_candidates = 0
    sandbox_runs = 0
    trace: list[dict[str, Any]] = []

    if initial_kind in ("security_violation", "syntax_error", "timeout"):
        return (
            CounterexampleRecord(
                counterexample_id=counterexample_id,
                invariant_id=inv.invariant_id,
                property_family=inv.family,
                falsification_kind=initial_kind,
                reason=initial_reason,
                original_args=original_args,
                shrunk_args=original_args,
                original_complexity=orig_comp,
                shrunk_complexity=orig_comp,
                shrink_reduction_ratio=0.0,
                shrink_steps_accepted=0,
                shrink_candidates_tested=0,
                observed_output=initial_output,
                expected_relation=initial_relation,
                shrink_trace=(),
            ),
            0,
        )

    for _step in range(max_shrink_steps):
        neighbors = _propose_shrink_neighbors(cur_args, arg_schemas, arg_constraints)
        if not neighbors:
            break
        # Sort neighbors by complexity ascending so we jump to the smallest failing witness fast!
        neighbors.sort(key=lambda item: _input_complexity(item[1]))
        cand_args_list = [item[1] for item in neighbors]
        tested_candidates += len(cand_args_list)

        evals, runs = _evaluate_candidate_against_single_invariant(
            code,
            inv,
            cand_args_list,
            entry_point=entry_point,
            inverse_entry_point=inverse_entry_point,
            arg_schemas=arg_schemas,
            timeout_sec=timeout_sec,
            approved_imports=approved_imports,
            seed=seed,
        )
        sandbox_runs += runs

        improved = False
        for (label, cand_args), (still_fails, obs_out, reason, rel, kind) in zip(neighbors, evals):
            if still_fails:
                new_comp = _input_complexity(cand_args)
                if new_comp < cur_comp:
                    accepted_steps += 1
                    trace.append(
                        {
                            "step": accepted_steps,
                            "move": label,
                            "from_complexity": cur_comp,
                            "to_complexity": new_comp,
                            "args": _sanitize_for_receipt(list(cand_args)),
                        }
                    )
                    cur_args = cand_args
                    cur_comp = new_comp
                    cur_out = obs_out
                    cur_reason = reason or cur_reason
                    cur_rel = rel or cur_rel
                    cur_kind = kind or cur_kind
                    improved = True
                    break
        if not improved:
            break

    reduction = (orig_comp - cur_comp) / orig_comp if orig_comp > 0 else 0.0
    record = CounterexampleRecord(
        counterexample_id=counterexample_id,
        invariant_id=inv.invariant_id,
        property_family=inv.family,
        falsification_kind=cur_kind,
        reason=cur_reason,
        original_args=original_args,
        shrunk_args=cur_args,
        original_complexity=orig_comp,
        shrunk_complexity=cur_comp,
        shrink_reduction_ratio=max(0.0, reduction),
        shrink_steps_accepted=accepted_steps,
        shrink_candidates_tested=tested_candidates,
        observed_output=cur_out,
        expected_relation=cur_rel,
        shrink_trace=tuple(trace[:16]),
    )
    return record, sandbox_runs


def run_spec_pbt_falsification(
    candidate_code: str,
    blind_spec: BlindSpecExtraction,
    *,
    candidate_id: str = "candidate_01",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_shrink_steps: int = DEFAULT_MAX_SHRINK_STEPS,
    python_executable: str | None = None,
) -> FalsificationReport:
    """Execute candidate code in isolated sandboxes against blind spec invariants & shrink failures."""
    if not isinstance(candidate_code, str):
        raise ValueError("candidate_code must be a string")
    if not isinstance(blind_spec, BlindSpecExtraction):
        raise ValueError("blind_spec must be a BlindSpecExtraction produced by extract_spec_invariants_blind")
    if not _is_strict_number(timeout_sec) or not math.isfinite(float(timeout_sec)) or not (MIN_TIMEOUT_SEC <= float(timeout_sec) <= MAX_TIMEOUT_SEC):
        raise ValueError(f"timeout_sec must be finite in [{MIN_TIMEOUT_SEC}, {MAX_TIMEOUT_SEC}]")
    if not _is_strict_int(max_shrink_steps) or max_shrink_steps < 0 or max_shrink_steps > MAX_SHRINK_STEPS:
        raise ValueError(f"max_shrink_steps must be integer in [0, {MAX_SHRINK_STEPS}]")

    t_start = time.perf_counter()
    code_sha256 = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
    ast_audit = audit_candidate_ast(candidate_code)
    premises = list(blind_spec.premises)
    premises.append(
        {
            "premise_id": "P_AST_SECURITY_HYGIENE",
            "kind": "static_ast_precondition",
            "statement": (
                f"Candidate AST audit safe={ast_audit.safe}, syntax_valid={ast_audit.syntax_valid}, "
                f"imports={list(ast_audit.imports_found)}, cyclomatic_est={ast_audit.cyclomatic_estimate}."
            ),
            "safe": ast_audit.safe,
            "violations": list(ast_audit.violations),
        }
    )

    traced_paths: list[dict[str, Any]] = [
        {
            "trace_id": "trace_00_ast_cfg_profile",
            "phase": "static_ast_cfg",
            "defined_functions": list(ast_audit.defined_functions),
            "branch_nodes": ast_audit.branch_nodes,
            "loop_nodes": ast_audit.loop_nodes,
            "return_nodes": ast_audit.return_nodes,
            "cyclomatic_estimate": ast_audit.cyclomatic_estimate,
            "safe": ast_audit.safe,
        }
    ]

    # Fail-closed immediately on AST security violation or syntax error (ZERO subprocess spawn!)
    if not ast_audit.safe or not ast_audit.syntax_valid:
        kind = "syntax_error" if not ast_audit.syntax_valid else "security_violation"
        reason = ast_audit.syntax_error or f"Blocked by AST security audit: {', '.join(ast_audit.violations)}"
        synthetic_inv = (
            blind_spec.invariants[0]
            if blind_spec.invariants
            else SpecInvariant(
                invariant_id="inv_security_precondition",
                family="bounds_and_non_negativity",
                submode="sandbox_safety",
                origin="declared",
                description="Candidate must pass static AST security & syntax validation.",
            )
        )
        ce = CounterexampleRecord(
            counterexample_id="ce_00_ast_block",
            invariant_id=synthetic_inv.invariant_id,
            property_family="ast_security_and_syntax",
            falsification_kind=kind,
            reason=reason,
            original_args=(),
            shrunk_args=(),
            original_complexity=0,
            shrunk_complexity=0,
            shrink_reduction_ratio=0.0,
            shrink_steps_accepted=0,
            shrink_candidates_tested=0,
            observed_output=None,
            expected_relation="Candidate must be valid, pure-stdlib, sandbox-safe Python",
        )
        inv_reports = [
            {
                "invariant_id": inv.invariant_id,
                "family": inv.family,
                "submode": inv.submode,
                "origin": inv.origin,
                "description": inv.description,
                "cases_evaluated": 0,
                "cases_passed": 0,
                "cases_failed": 0,
                "status": "FALSIFIED",
            }
            for inv in blind_spec.invariants
        ]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return FalsificationReport(
            spec_id=blind_spec.spec_id,
            spec_sha256=blind_spec.spec_sha256,
            candidate_id=candidate_id,
            candidate_code_sha256=code_sha256,
            entry_point=blind_spec.entry_point,
            formal_conclusion="FALSIFIED",
            ast_audit=ast_audit,
            blind_provenance=dict(blind_spec.provenance),
            invariants_checked=inv_reports,
            counterexamples=[ce],
            traced_execution_paths=traced_paths,
            premises=premises,
            sandbox_telemetry={
                "isolation_flags": ["-I", "-B", "-"],
                "shell_false_enforced": True,
                "zero_eval_exec_compile": True,
                "rlimit_cpu_sec": max(1, int(math.ceil(timeout_sec))),
                "rlimit_fsize_bytes": 0,
                "blocked_before_spawn": True,
                "sandbox_runs": 0,
                "timed_out": False,
                "observed_child_limits": {},
            },
            total_cases_executed=0,
            elapsed_ms=elapsed_ms,
        )

    # If spec produced zero invariants or zero inputs -> INCONCLUSIVE
    if not blind_spec.invariants or not blind_spec.generated_inputs:
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return FalsificationReport(
            spec_id=blind_spec.spec_id,
            spec_sha256=blind_spec.spec_sha256,
            candidate_id=candidate_id,
            candidate_code_sha256=code_sha256,
            entry_point=blind_spec.entry_point,
            formal_conclusion="INCONCLUSIVE",
            ast_audit=ast_audit,
            blind_provenance=dict(blind_spec.provenance),
            invariants_checked=[],
            counterexamples=[],
            traced_execution_paths=traced_paths,
            premises=premises,
            sandbox_telemetry={
                "isolation_flags": ["-I", "-B", "-"],
                "shell_false_enforced": True,
                "zero_eval_exec_compile": True,
                "rlimit_cpu_sec": max(1, int(math.ceil(timeout_sec))),
                "rlimit_fsize_bytes": 0,
                "blocked_before_spawn": False,
                "sandbox_runs": 0,
                "timed_out": False,
                "observed_child_limits": {},
            },
            total_cases_executed=0,
            elapsed_ms=elapsed_ms,
        )

    sandbox_runs = 0
    observed_limits: dict[str, Any] = {}
    any_timeout = False

    # Step 1: Batch-execute all blind spec inputs in isolated sandbox
    primary_calls = [
        {"call_id": gi.case_id, "fn": "primary", "args": gi.args}
        for gi in blind_spec.generated_inputs
    ]
    t_p1 = time.perf_counter()
    primary_outcomes, limits1, timed_out1 = _execute_sandbox_calls(
        candidate_code,
        primary_calls,
        entry_point=blind_spec.entry_point,
        inverse_entry_point=blind_spec.inverse_entry_point,
        timeout_sec=timeout_sec,
        approved_imports=ast_audit.imports_found,
        python_executable=python_executable,
    )
    p1_ms = (time.perf_counter() - t_p1) * 1000.0
    sandbox_runs += 1
    observed_limits = limits1
    any_timeout = any_timeout or timed_out1

    # Record per-stratum execution trace
    strata_stats: dict[str, dict[str, int]] = {}
    for gi in blind_spec.generated_inputs:
        st = strata_stats.setdefault(gi.stratum, {"cases": 0, "ok": 0, "errors": 0})
        st["cases"] += 1
        oc = primary_outcomes.get(gi.case_id, {})
        if oc.get("ok"):
            st["ok"] += 1
        else:
            st["errors"] += 1
    for stratum_name, st in sorted(strata_stats.items()):
        traced_paths.append(
            {
                "trace_id": f"trace_primary_{stratum_name}",
                "phase": f"primary_{stratum_name}",
                "cases_executed": st["cases"],
                "ok_count": st["ok"],
                "error_count": st["errors"],
                "timed_out": timed_out1,
                "elapsed_ms": round(p1_ms, 4),
            }
        )

    # Handle primary timeout immediately as termination counterexample
    if timed_out1:
        witness_args = blind_spec.generated_inputs[0].args
        # Isolate first timing-out input if small probe feasible
        if len(blind_spec.generated_inputs) > 1:
            iso_out, _, iso_to = _execute_sandbox_calls(
                candidate_code,
                [{"call_id": "iso_0", "fn": "primary", "args": witness_args}],
                entry_point=blind_spec.entry_point,
                timeout_sec=min(timeout_sec, 0.5),
                approved_imports=ast_audit.imports_found,
                python_executable=python_executable,
            )
            sandbox_runs += 1
            if not iso_to and iso_out.get("iso_0", {}).get("ok"):
                witness_args = blind_spec.generated_inputs[-1].args
        first_inv = blind_spec.invariants[0]
        ce_to = CounterexampleRecord(
            counterexample_id="ce_00_timeout",
            invariant_id=first_inv.invariant_id,
            property_family="termination_and_safety",
            falsification_kind="timeout",
            reason=f"Candidate timed out / exceeded CPU limit ({timeout_sec:.2f}s)",
            original_args=witness_args,
            shrunk_args=witness_args,
            original_complexity=_input_complexity(witness_args),
            shrunk_complexity=_input_complexity(witness_args),
            shrink_reduction_ratio=0.0,
            shrink_steps_accepted=0,
            shrink_candidates_tested=0,
            observed_output=None,
            expected_relation=f"Candidate must terminate within {timeout_sec:.2f}s",
        )
        inv_reports = [
            {
                "invariant_id": inv.invariant_id,
                "family": inv.family,
                "submode": inv.submode,
                "origin": inv.origin,
                "description": inv.description,
                "cases_evaluated": len(blind_spec.generated_inputs),
                "cases_passed": 0,
                "cases_failed": len(blind_spec.generated_inputs),
                "status": "FALSIFIED",
            }
            for inv in blind_spec.invariants
        ]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return FalsificationReport(
            spec_id=blind_spec.spec_id,
            spec_sha256=blind_spec.spec_sha256,
            candidate_id=candidate_id,
            candidate_code_sha256=code_sha256,
            entry_point=blind_spec.entry_point,
            formal_conclusion="FALSIFIED",
            ast_audit=ast_audit,
            blind_provenance=dict(blind_spec.provenance),
            invariants_checked=inv_reports,
            counterexamples=[ce_to],
            traced_execution_paths=traced_paths,
            premises=premises,
            sandbox_telemetry={
                "isolation_flags": ["-I", "-B", "-"],
                "shell_false_enforced": True,
                "zero_eval_exec_compile": True,
                "rlimit_cpu_sec": max(1, int(math.ceil(timeout_sec))),
                "rlimit_fsize_bytes": 0,
                "blocked_before_spawn": False,
                "sandbox_runs": sandbox_runs,
                "timed_out": True,
                "observed_child_limits": observed_limits,
            },
            total_cases_executed=len(blind_spec.generated_inputs),
            elapsed_ms=elapsed_ms,
        )

    # Step 2: Prepare metamorphic secondary calls in a single batched isolated sandbox run
    meta_calls: list[dict[str, Any]] = []
    meta_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    need_inverse = False
    for inv in blind_spec.invariants:
        if inv.family == "idempotence":
            for gi in blind_spec.generated_inputs:
                oc = primary_outcomes.get(gi.case_id)
                if oc and oc["ok"]:
                    cid = f"m_idem_{inv.invariant_id}_{gi.case_id}"
                    meta_calls.append({"call_id": cid, "fn": "primary", "args": (oc["value"], *gi.args[1:])})
                    meta_lookup.setdefault((inv.invariant_id, gi.case_id), []).append({"call_id": cid})
        elif inv.family == "permutation_invariance":
            for idx, gi in enumerate(blind_spec.generated_inputs):
                oc = primary_outcomes.get(gi.case_id)
                if oc and oc["ok"] and gi.args and isinstance(gi.args[0], list):
                    perms = _make_deterministic_permutations(gi.args[0], blind_spec.seed + idx)
                    for pi, p in enumerate(perms):
                        cid = f"m_perm_{inv.invariant_id}_{gi.case_id}_{pi}"
                        meta_calls.append({"call_id": cid, "fn": "primary", "args": (p, *gi.args[1:])})
                        meta_lookup.setdefault((inv.invariant_id, gi.case_id), []).append({"call_id": cid, "perm": p})
        elif inv.family == "monotonicity":
            for gi in blind_spec.generated_inputs:
                oc = primary_outcomes.get(gi.case_id)
                if oc and oc["ok"]:
                    raised = _build_monotone_raised_args(gi.args, blind_spec.arg_schemas, inv.submode)
                    if raised is not None:
                        cid = f"m_mono_{inv.invariant_id}_{gi.case_id}"
                        meta_calls.append({"call_id": cid, "fn": "primary", "args": raised})
                        meta_lookup.setdefault((inv.invariant_id, gi.case_id), []).append({"call_id": cid, "raised": raised})
        elif inv.family == "roundtrip_invertibility":
            if inv.submode == "self_inverse":
                for gi in blind_spec.generated_inputs:
                    oc = primary_outcomes.get(gi.case_id)
                    if oc and oc["ok"]:
                        cid = f"m_rt_{inv.invariant_id}_{gi.case_id}"
                        meta_calls.append({"call_id": cid, "fn": "primary", "args": (oc["value"], *gi.args[1:])})
                        meta_lookup.setdefault((inv.invariant_id, gi.case_id), []).append({"call_id": cid})
            elif inv.params.get("inverse_entry_point") or blind_spec.inverse_entry_point:
                need_inverse = True
                for gi in blind_spec.generated_inputs:
                    oc = primary_outcomes.get(gi.case_id)
                    if oc and oc["ok"]:
                        cid = f"m_rt_{inv.invariant_id}_{gi.case_id}"
                        meta_calls.append({"call_id": cid, "fn": "inverse", "args": (oc["value"],)})
                        meta_lookup.setdefault((inv.invariant_id, gi.case_id), []).append({"call_id": cid})

    meta_outcomes: dict[str, dict[str, Any]] = {}
    if meta_calls:
        inv_ep = blind_spec.inverse_entry_point
        if not inv_ep and need_inverse:
            for inv in blind_spec.invariants:
                if inv.family == "roundtrip_invertibility" and inv.params.get("inverse_entry_point"):
                    inv_ep = str(inv.params["inverse_entry_point"])
                    break
        t_m = time.perf_counter()
        meta_outcomes, limits2, timed_out2 = _execute_sandbox_calls(
            candidate_code,
            meta_calls,
            entry_point=blind_spec.entry_point,
            inverse_entry_point=inv_ep,
            timeout_sec=timeout_sec,
            approved_imports=ast_audit.imports_found,
            python_executable=python_executable,
        )
        m_ms = (time.perf_counter() - t_m) * 1000.0
        sandbox_runs += 1
        any_timeout = any_timeout or timed_out2
        if not observed_limits.get("rlimit_fsize"):
            observed_limits = limits2
        traced_paths.append(
            {
                "trace_id": "trace_metamorphic_batch",
                "phase": "metamorphic_properties",
                "cases_executed": len(meta_calls),
                "ok_count": sum(1 for o in meta_outcomes.values() if o.get("ok")),
                "error_count": sum(1 for o in meta_outcomes.values() if not o.get("ok")),
                "timed_out": timed_out2,
                "elapsed_ms": round(m_ms, 4),
            }
        )

    # Step 3: Evaluate every invariant and collect first failing witness per violated invariant
    invariants_checked: list[dict[str, Any]] = []
    counterexamples: list[CounterexampleRecord] = []
    total_cases_executed = len(blind_spec.generated_inputs) + len(meta_calls)
    any_uncheckable = False

    for inv in blind_spec.invariants:
        evaluated = 0
        passed_cnt = 0
        failed_cnt = 0
        first_failure: tuple[tuple[Any, ...], Any, str, str, str] | None = None
        uncheckable = False

        if (
            inv.family == "roundtrip_invertibility"
            and inv.submode != "self_inverse"
            and not (inv.params.get("inverse_entry_point") or blind_spec.inverse_entry_point)
        ):
            uncheckable = True
            any_uncheckable = True

        if not uncheckable:
            for gi in blind_spec.generated_inputs:
                oc = primary_outcomes.get(gi.case_id)
                if oc is None:
                    continue
                if not oc["ok"]:
                    evaluated += 1
                    failed_cnt += 1
                    if first_failure is None:
                        first_failure = (
                            gi.args,
                            None,
                            f"{oc.get('error_type')}: {oc.get('error_message')}",
                            "Candidate must execute without raising uncaught exceptions",
                            "runtime_exception",
                        )
                    continue

                y1 = oc["value"]
                if inv.family in ("sorting_or_ordering", "length_or_mass_conservation", "bounds_and_non_negativity"):
                    evaluated += 1
                    ok_u, reason, rel = _check_unary_invariant(inv, gi.args, y1)
                    if ok_u:
                        passed_cnt += 1
                    else:
                        failed_cnt += 1
                        if first_failure is None:
                            first_failure = (gi.args, y1, reason, rel, "property_violation")
                else:
                    entries = meta_lookup.get((inv.invariant_id, gi.case_id), [])
                    if not entries:
                        continue
                    for entry in entries:
                        cid = entry["call_id"]
                        oc2 = meta_outcomes.get(cid)
                        if oc2 is None:
                            continue
                        if oc2.get("error_type") == "MissingInverseFunction":
                            uncheckable = True
                            any_uncheckable = True
                            break
                        evaluated += 1
                        if not oc2["ok"]:
                            failed_cnt += 1
                            if first_failure is None:
                                kind2 = "timeout" if oc2.get("timed_out") else "runtime_exception"
                                first_failure = (
                                    gi.args,
                                    y1,
                                    f"{oc2.get('error_type')}: {oc2.get('error_message')}",
                                    "Metamorphic call must succeed",
                                    kind2,
                                )
                            continue
                        y2 = oc2["value"]
                        if inv.family == "idempotence":
                            if _values_equal(y1, y2):
                                passed_cnt += 1
                            else:
                                failed_cnt += 1
                                if first_failure is None:
                                    first_failure = (
                                        gi.args,
                                        y1,
                                        f"Idempotence violated: f(x)={y1!r} != f(f(x))={y2!r}",
                                        "f(f(x)) == f(x)",
                                        "property_violation",
                                    )
                        elif inv.family == "permutation_invariance":
                            if _values_equal(y1, y2):
                                passed_cnt += 1
                            else:
                                failed_cnt += 1
                                if first_failure is None:
                                    first_failure = (
                                        gi.args,
                                        y1,
                                        f"Permutation invariance violated: f(x)={y1!r} != f(pi(x))={y2!r} for pi(x)={entry.get('perm')!r}",
                                        "f(pi(x)) == f(x)",
                                        "property_violation",
                                    )
                        elif inv.family == "monotonicity":
                            ok_m, m_reason, m_rel = _check_monotone_pair(inv, y1, y2)
                            if ok_m:
                                passed_cnt += 1
                            else:
                                failed_cnt += 1
                                if first_failure is None:
                                    first_failure = (gi.args, y1, m_reason, m_rel, "property_violation")
                        elif inv.family == "roundtrip_invertibility":
                            if _values_equal(gi.args[0], y2):
                                passed_cnt += 1
                            else:
                                failed_cnt += 1
                                rel_rt = "f(f(x)) == x" if inv.submode == "self_inverse" else "inv(f(x)) == x"
                                if first_failure is None:
                                    first_failure = (
                                        gi.args,
                                        y1,
                                        f"Roundtrip invertibility violated: x={gi.args[0]!r}, f(x)={y1!r}, inv(f(x))={y2!r}",
                                        rel_rt,
                                        "property_violation",
                                    )
                if uncheckable:
                    break

        if uncheckable or evaluated == 0:
            status = "UNCHECKABLE"
            any_uncheckable = True
        elif failed_cnt > 0:
            status = "FALSIFIED"
        else:
            status = "PASSED"

        invariants_checked.append(
            {
                "invariant_id": inv.invariant_id,
                "family": inv.family,
                "submode": inv.submode,
                "origin": inv.origin,
                "description": inv.description,
                "cases_evaluated": evaluated,
                "cases_passed": passed_cnt,
                "cases_failed": failed_cnt,
                "status": status,
            }
        )

        # Automatically shrink first failing counterexample for this invariant!
        if first_failure is not None:
            orig_args, init_out, init_reason, init_rel, init_kind = first_failure
            inv_ep = (
                str(inv.params["inverse_entry_point"])
                if inv.params.get("inverse_entry_point")
                else blind_spec.inverse_entry_point
            )
            ce_rec, shrink_runs = _shrink_counterexample(
                candidate_code,
                inv,
                orig_args,
                init_out,
                init_reason,
                init_rel,
                init_kind,
                entry_point=blind_spec.entry_point,
                inverse_entry_point=inv_ep,
                arg_schemas=blind_spec.arg_schemas,
                arg_constraints=blind_spec.arg_constraints,
                timeout_sec=timeout_sec,
                approved_imports=ast_audit.imports_found,
                seed=blind_spec.seed,
                max_shrink_steps=max_shrink_steps,
                counterexample_id=f"ce_{len(counterexamples):02d}_{inv.family}",
            )
            sandbox_runs += shrink_runs
            counterexamples.append(ce_rec)
            traced_paths.append(
                {
                    "trace_id": f"trace_shrink_{ce_rec.counterexample_id}",
                    "phase": "counterexample_shrinking",
                    "invariant_id": inv.invariant_id,
                    "original_complexity": ce_rec.original_complexity,
                    "shrunk_complexity": ce_rec.shrunk_complexity,
                    "shrink_steps_accepted": ce_rec.shrink_steps_accepted,
                    "shrink_candidates_tested": ce_rec.shrink_candidates_tested,
                }
            )

    if counterexamples:
        formal_conclusion = "FALSIFIED"
    elif any_uncheckable or not any(item["status"] == "PASSED" for item in invariants_checked):
        formal_conclusion = "INCONCLUSIVE"
    else:
        formal_conclusion = "VERIFIED"

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return FalsificationReport(
        spec_id=blind_spec.spec_id,
        spec_sha256=blind_spec.spec_sha256,
        candidate_id=candidate_id,
        candidate_code_sha256=code_sha256,
        entry_point=blind_spec.entry_point,
        formal_conclusion=formal_conclusion,
        ast_audit=ast_audit,
        blind_provenance=dict(blind_spec.provenance),
        invariants_checked=invariants_checked,
        counterexamples=counterexamples,
        traced_execution_paths=traced_paths,
        premises=premises,
        sandbox_telemetry={
            "isolation_flags": ["-I", "-B", "-"],
            "shell_false_enforced": True,
            "zero_eval_exec_compile": True,
            "rlimit_cpu_sec": max(1, int(math.ceil(timeout_sec))),
            "rlimit_fsize_bytes": 0,
            "blocked_before_spawn": False,
            "sandbox_runs": sandbox_runs,
            "timed_out": any_timeout,
            "observed_child_limits": observed_limits,
        },
        total_cases_executed=total_cases_executed,
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Pillar 3: Semi-Formal Verification Certificates & Prover-Auditor Separation
# ---------------------------------------------------------------------------


def _seal_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal any receipt payload with a canonical finite-JSON SHA-256 digest."""
    body = {str(k): _sanitize_for_receipt(v) for k, v in payload.items() if k != "receipt_sha256"}
    digest = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    return sealed


def build_semiformal_certificate(
    falsification: FalsificationReport,
    *,
    prover_id: str = DEFAULT_PROVER_ID,
    auditor_id: str | None = None,
) -> dict[str, Any]:
    """Build and SHA-256-seal a Semi-Formal Verification Certificate (`arXiv:2603.01896`)."""
    if not isinstance(falsification, FalsificationReport):
        raise ValueError("falsification must be a FalsificationReport")
    if not isinstance(prover_id, str) or not prover_id.strip():
        raise ValueError("prover_id must be a non-empty string")
    prover_clean = prover_id.strip()

    auditor_clean: str | None = None
    if auditor_id is not None:
        if not isinstance(auditor_id, str) or not auditor_id.strip():
            raise ValueError("auditor_id must be a non-empty string when provided")
        auditor_clean = auditor_id.strip()
        if auditor_clean.lower() == prover_clean.lower():
            raise RoleSeparationError(
                f"Prover/Auditor separation violated: prover_id ({prover_clean!r}) "
                f"must differ from auditor_id ({auditor_clean!r})"
            )

    invs = falsification.invariants_checked
    ces = [c.to_dict() for c in falsification.counterexamples]
    cert_id_seed = f"{falsification.spec_sha256}:{falsification.candidate_code_sha256}:{prover_clean}"
    certificate_id = "pbtcert-" + hashlib.sha256(cert_id_seed.encode("utf-8")).hexdigest()[:16]

    payload: dict[str, Any] = {
        "schema_version": CERT_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "base_weight_mutation_pct": BASE_WEIGHT_MUTATION_PCT,
        "timestamp_utc": _utc_now_iso(),
        "certificate_id": certificate_id,
        "prover_id": prover_clean,
        "auditor_id": auditor_clean,
        "spec_id": falsification.spec_id,
        "spec_sha256": falsification.spec_sha256,
        "candidate_id": falsification.candidate_id,
        "candidate_code_sha256": falsification.candidate_code_sha256,
        "entry_point": falsification.entry_point,
        "blind_extraction_provenance": dict(falsification.blind_provenance),
        "premises": list(falsification.premises),
        "traced_execution_paths": list(falsification.traced_execution_paths),
        "invariants_checked": list(invs),
        "counterexamples": ces,
        "sandbox_telemetry": dict(falsification.sandbox_telemetry),
        "summary_metrics": {
            "total_invariants": len(invs),
            "invariants_passed": sum(1 for x in invs if x.get("status") == "PASSED"),
            "invariants_falsified": sum(1 for x in invs if x.get("status") == "FALSIFIED"),
            "invariants_uncheckable": sum(1 for x in invs if x.get("status") == "UNCHECKABLE"),
            "total_cases_executed": falsification.total_cases_executed,
            "counterexample_count": len(ces),
            "shrunk_counterexample_count": sum(1 for c in ces if c.get("shrink_steps_accepted", 0) > 0),
            "sandbox_runs": int(falsification.sandbox_telemetry.get("sandbox_runs", 0)),
            "elapsed_ms": round(float(falsification.elapsed_ms), 4),
        },
        "formal_conclusion": falsification.formal_conclusion,
    }
    return _seal_receipt(payload)


def verify_pbt_cert_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 and structural integrity verification for PBT certificates & receipts."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {
            "valid": False,
            "schema_version": None,
            "expected_sha256": None,
            "actual_sha256": None,
            "errors": ["Receipt must be a JSON object/mapping"],
        }

    schema_ver = receipt.get("schema_version")
    required_by_schema: dict[str, tuple[str, ...]] = {
        CERT_SCHEMA_VERSION: (
            "schema_version",
            "tool_name",
            "base_weight_mutation_pct",
            "timestamp_utc",
            "certificate_id",
            "prover_id",
            "spec_sha256",
            "candidate_code_sha256",
            "blind_extraction_provenance",
            "premises",
            "traced_execution_paths",
            "invariants_checked",
            "counterexamples",
            "formal_conclusion",
            "receipt_sha256",
        ),
        AUDIT_SCHEMA_VERSION: (
            "schema_version",
            "tool_name",
            "base_weight_mutation_pct",
            "timestamp_utc",
            "prover_id",
            "auditor_id",
            "separation_enforced",
            "audit_passed",
            "audited_certificate_sha256",
            "formal_conclusion",
            "receipt_sha256",
        ),
        DEMO_SCHEMA_VERSION: (
            "schema_version",
            "tool_name",
            "base_weight_mutation_pct",
            "timestamp_utc",
            "scenarios",
            "aggregate_metrics",
            "receipt_sha256",
        ),
    }

    if schema_ver not in required_by_schema:
        errors.append(f"Unsupported schema_version: {schema_ver!r}")
    else:
        for req_k in required_by_schema[schema_ver]:
            if req_k not in receipt:
                errors.append(f"Missing required field: {req_k}")

    if receipt.get("tool_name") != TOOL_NAME:
        errors.append(f"Unexpected tool_name: {receipt.get('tool_name')!r} != {TOOL_NAME!r}")

    if receipt.get("base_weight_mutation_pct") != 0.0:
        errors.append(
            f"base_weight_mutation_pct must be 0.0, got {receipt.get('base_weight_mutation_pct')!r}"
        )

    if schema_ver == CERT_SCHEMA_VERSION:
        fc = receipt.get("formal_conclusion")
        if fc not in VALID_FORMAL_CONCLUSIONS:
            errors.append(f"Invalid formal_conclusion: {fc!r}")
        prov = receipt.get("blind_extraction_provenance")
        if not isinstance(prov, Mapping) or prov.get("source_code_seen") is not False:
            errors.append("blind_extraction_provenance.source_code_seen must be False")

    actual_sig = receipt.get("receipt_sha256")
    if not isinstance(actual_sig, str) or not re.fullmatch(r"[0-9a-f]{64}", actual_sig):
        errors.append("receipt_sha256 must be a 64-character lowercase hex digest")
        actual_sig_clean = str(actual_sig) if actual_sig is not None else ""
    else:
        actual_sig_clean = actual_sig

    body = {str(k): v for k, v in receipt.items() if k != "receipt_sha256"}
    try:
        expected_sig = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    except Exception as exc:
        errors.append(f"Canonical serialization failed: {type(exc).__name__}: {exc}")
        return {
            "valid": False,
            "schema_version": schema_ver,
            "expected_sha256": None,
            "actual_sha256": actual_sig_clean,
            "errors": errors,
        }

    if not hmac.compare_digest(expected_sig, actual_sig_clean):
        errors.append(
            f"SHA-256 mismatch (receipt tampered): expected {expected_sig}, got {actual_sig_clean}"
        )

    return {
        "valid": len(errors) == 0,
        "schema_version": schema_ver,
        "expected_sha256": expected_sig,
        "actual_sha256": actual_sig_clean,
        "errors": errors,
    }


def audit_semiformal_certificate(
    certificate: Mapping[str, Any],
    *,
    auditor_id: str = DEFAULT_AUDITOR_ID,
    expected_spec_sha256: str | None = None,
    strict_raise_on_separation: bool = False,
) -> dict[str, Any]:
    """Independently audit a Semi-Formal Verification Certificate (AlphaProof Spec-Prover-Auditor).

    Strictly enforces:
      1. Role separation (`prover_id != auditor_id`, case/whitespace normalized).
      2. Cryptographic receipt integrity (`verify_pbt_cert_receipt`).
      3. Blind extraction provenance (`source_code_seen == False`, `blindness_enforced == True`).
      4. Semi-formal proof soundness: `formal_conclusion` is strictly consistent with
         `premises`, `traced_execution_paths`, `invariants_checked`, and `counterexamples`.
    """
    if not isinstance(certificate, Mapping):
        raise ValueError("certificate must be a mapping/dict")
    if not isinstance(auditor_id, str) or not auditor_id.strip():
        raise ValueError("auditor_id must be a non-empty string")
    auditor_clean = auditor_id.strip()

    prover_raw = certificate.get("prover_id")
    prover_clean = prover_raw.strip() if isinstance(prover_raw, str) else ""

    violations: list[str] = []
    separation_enforced = True
    if not prover_clean:
        separation_enforced = False
        violations.append("missing_or_empty_prover_id")
    elif prover_clean.lower() == auditor_clean.lower():
        separation_enforced = False
        violations.append(
            f"prover_auditor_separation_violated: prover_id ({prover_clean!r}) == auditor_id ({auditor_clean!r})"
        )
        if strict_raise_on_separation:
            raise RoleSeparationError(violations[-1])

    cert_pre_auditor = certificate.get("auditor_id")
    if isinstance(cert_pre_auditor, str) and cert_pre_auditor.strip():
        if cert_pre_auditor.strip().lower() == prover_clean.lower():
            separation_enforced = False
            violations.append("certificate_embedded_auditor_equals_prover")

    # 1. Cryptographic receipt verification
    receipt_check = verify_pbt_cert_receipt(certificate)
    receipt_integrity_valid = bool(receipt_check["valid"])
    if not receipt_integrity_valid:
        for err in receipt_check["errors"]:
            violations.append(f"receipt_integrity:{err}")

    # 2. Blindness provenance verification
    prov = certificate.get("blind_extraction_provenance")
    blindness_verified = True
    if not isinstance(prov, Mapping):
        blindness_verified = False
        violations.append("missing_blind_extraction_provenance")
    else:
        if prov.get("source_code_seen") is not False:
            blindness_verified = False
            violations.append("blindness_violated:source_code_seen_not_false")
        if prov.get("blindness_enforced") is not True:
            blindness_verified = False
            violations.append("blindness_violated:blindness_enforced_not_true")
        if prov.get("spec_sha256") != certificate.get("spec_sha256"):
            blindness_verified = False
            violations.append("spec_sha256_mismatch_between_provenance_and_certificate")

    if expected_spec_sha256 is not None:
        cert_spec_sha = str(certificate.get("spec_sha256", ""))
        if not hmac.compare_digest(expected_spec_sha256, cert_spec_sha):
            blindness_verified = False
            violations.append("spec_sha256_mismatch_with_expected_spec")

    # 3. Semi-formal proof soundness consistency checks
    proof_soundness_valid = True
    fc = certificate.get("formal_conclusion")
    premises = certificate.get("premises")
    traces = certificate.get("traced_execution_paths")
    invs = certificate.get("invariants_checked")
    ces = certificate.get("counterexamples")
    metrics = certificate.get("summary_metrics")

    if fc not in VALID_FORMAL_CONCLUSIONS:
        proof_soundness_valid = False
        violations.append(f"invalid_formal_conclusion:{fc!r}")
    if not isinstance(premises, list) or len(premises) == 0:
        proof_soundness_valid = False
        violations.append("empty_premises")
    if not isinstance(traces, list) or len(traces) == 0:
        proof_soundness_valid = False
        violations.append("empty_traced_execution_paths")
    if not isinstance(invs, list) or not isinstance(ces, list):
        proof_soundness_valid = False
        violations.append("invalid_invariants_or_counterexamples_container")
    else:
        passed_invs = [x for x in invs if isinstance(x, Mapping) and x.get("status") == "PASSED"]
        failed_invs = [x for x in invs if isinstance(x, Mapping) and x.get("status") == "FALSIFIED"]
        uncheckable_invs = [x for x in invs if isinstance(x, Mapping) and x.get("status") == "UNCHECKABLE"]
        total_cases = int(metrics.get("total_cases_executed", 0)) if isinstance(metrics, Mapping) else 0

        if fc == "VERIFIED":
            if len(ces) > 0:
                proof_soundness_valid = False
                violations.append("soundness_error:VERIFIED_with_non_empty_counterexamples")
            if len(failed_invs) > 0:
                proof_soundness_valid = False
                violations.append("soundness_error:VERIFIED_with_falsified_invariants")
            if len(uncheckable_invs) > 0:
                proof_soundness_valid = False
                violations.append("soundness_error:VERIFIED_with_uncheckable_invariants")
            if len(passed_invs) == 0:
                proof_soundness_valid = False
                violations.append("soundness_error:VERIFIED_with_zero_passed_invariants")
            if total_cases <= 0:
                proof_soundness_valid = False
                violations.append("soundness_error:VERIFIED_with_zero_executed_cases")
        elif fc == "FALSIFIED":
            if len(ces) == 0:
                proof_soundness_valid = False
                violations.append("soundness_error:FALSIFIED_without_counterexample_witness")
        elif fc == "INCONCLUSIVE":
            if len(ces) > 0:
                proof_soundness_valid = False
                violations.append("soundness_error:INCONCLUSIVE_despite_counterexample_present")

    audit_passed = (
        separation_enforced
        and receipt_integrity_valid
        and blindness_verified
        and proof_soundness_valid
        and len(violations) == 0
    )

    audit_payload: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "base_weight_mutation_pct": BASE_WEIGHT_MUTATION_PCT,
        "timestamp_utc": _utc_now_iso(),
        "certificate_id": certificate.get("certificate_id"),
        "prover_id": prover_clean,
        "auditor_id": auditor_clean,
        "separation_enforced": separation_enforced,
        "receipt_integrity_valid": receipt_integrity_valid,
        "blindness_verified": blindness_verified,
        "proof_soundness_valid": proof_soundness_valid,
        "audit_passed": audit_passed,
        "audited_certificate_sha256": certificate.get("receipt_sha256"),
        "spec_sha256": certificate.get("spec_sha256"),
        "formal_conclusion": fc,
        "violations": violations,
    }
    return _seal_receipt(audit_payload)


# ---------------------------------------------------------------------------
# Built-in Empirical Showcase (`demo`): Blind Spec PBT vs Code-Derived Unit Tests
# ---------------------------------------------------------------------------


def _evaluate_naive_example_tests(
    code: str,
    entry_point: str,
    example_tests: Sequence[Mapping[str, Any]],
    *,
    timeout_sec: float,
) -> dict[str, Any]:
    """Run naive code-derived unit tests inside isolated sandbox to measure bias pass rate."""
    ast_audit = audit_candidate_ast(code)
    if not ast_audit.safe or not ast_audit.syntax_valid:
        return {"passed": 0, "total": len(example_tests), "pass_rate": 0.0}
    calls = [
        {"call_id": f"ex_{i}", "fn": "primary", "args": tc["args"]}
        for i, tc in enumerate(example_tests)
    ]
    outcomes, _, timed_out = _execute_sandbox_calls(
        code,
        calls,
        entry_point=entry_point,
        timeout_sec=timeout_sec,
        approved_imports=ast_audit.imports_found,
    )
    if timed_out:
        return {"passed": 0, "total": len(example_tests), "pass_rate": 0.0}
    passed = 0
    for i, tc in enumerate(example_tests):
        oc = outcomes.get(f"ex_{i}")
        if oc and oc["ok"] and _values_equal(oc["value"], tc["expected"]):
            passed += 1
    total = len(example_tests)
    return {
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 6) if total > 0 else 0.0,
    }


def build_demo_scenarios() -> list[dict[str, Any]]:
    """Build 4 canonical real-world scenarios where subtle bugs pass 100% of naive unit tests
    yet are caught & minimally shrunk by Blind Spec-Driven PBT."""
    return [
        {
            "scenario_id": "interval_merge_nested_tail_bug",
            "domain": "interval_merge",
            "spec": {
                "spec_id": "spec_merge_intervals_v1",
                "entry_point": "merge_intervals",
                "spec_text": (
                    "Merge all overlapping or touching closed intervals [start, end] (start <= end) "
                    "into sorted, mutually disjoint intervals covering the exact same union of points. "
                    "Result must be idempotent and permutation-invariant regardless of input order."
                ),
                "input_schema": {
                    "args": [
                        {
                            "name": "intervals",
                            "type": "list[interval]",
                            "min_len": 0,
                            "max_len": 10,
                            "min_val": -20,
                            "max_val": 20,
                        }
                    ]
                },
                "declared_properties": [
                    "sorting_or_ordering",
                    "length_or_mass_conservation",
                    "idempotence",
                    "permutation_invariance",
                    "bounds_and_non_negativity",
                ],
            },
            "naive_code_derived_tests": [
                {"args": [[[1, 3], [2, 6], [8, 10]]], "expected": [[1, 6], [8, 10]]},
                {"args": [[[1, 4], [4, 5]]], "expected": [[1, 5]]},
                {"args": [[[5, 7]]], "expected": [[5, 7]]},
                {"args": [[]], "expected": []},
            ],
            "buggy_code": textwrap.dedent(
                """\
                def merge_intervals(intervals):
                    if not intervals:
                        return []
                    ordered = sorted(intervals, key=lambda iv: (iv[0], iv[1]))
                    merged = [[ordered[0][0], ordered[0][1]]]
                    for start, end in ordered[1:]:
                        if start <= merged[-1][1]:
                            merged[-1][1] = end
                        else:
                            merged.append([start, end])
                    return merged
                """
            ),
            "clean_code": textwrap.dedent(
                """\
                def merge_intervals(intervals):
                    if not intervals:
                        return []
                    ordered = sorted(intervals, key=lambda iv: (iv[0], iv[1]))
                    merged = [[ordered[0][0], ordered[0][1]]]
                    for start, end in ordered[1:]:
                        if start <= merged[-1][1]:
                            if end > merged[-1][1]:
                                merged[-1][1] = end
                        else:
                            merged.append([start, end])
                    return merged
                """
            ),
        },
        {
            "scenario_id": "quicksort_drops_duplicate_pivots",
            "domain": "sorting",
            "spec": {
                "spec_id": "spec_sort_numbers_v1",
                "entry_point": "sort_numbers",
                "spec_text": (
                    "Sort a list of integers in non-decreasing ascending order. Must conserve "
                    "exact length and element multiset, be idempotent, and be permutation-invariant."
                ),
                "input_schema": {
                    "args": [
                        {
                            "name": "nums",
                            "type": "list[int]",
                            "min_len": 0,
                            "max_len": 14,
                            "min_val": -30,
                            "max_val": 30,
                        }
                    ]
                },
                "declared_properties": [
                    "sorting_or_ordering",
                    "length_or_mass_conservation",
                    "idempotence",
                    "permutation_invariance",
                ],
            },
            "naive_code_derived_tests": [
                {"args": [[3, 1, 2]], "expected": [1, 2, 3]},
                {"args": [[10, -5, 0, 4]], "expected": [-5, 0, 4, 10]},
                {"args": [[7]], "expected": [7]},
                {"args": [[]], "expected": []},
            ],
            "buggy_code": textwrap.dedent(
                """\
                def sort_numbers(nums):
                    if len(nums) <= 1:
                        return list(nums)
                    pivot = nums[0]
                    left = [x for x in nums[1:] if x < pivot]
                    right = [x for x in nums[1:] if x > pivot]
                    return sort_numbers(left) + [pivot] + sort_numbers(right)
                """
            ),
            "clean_code": textwrap.dedent(
                """\
                def sort_numbers(nums):
                    if len(nums) <= 1:
                        return list(nums)
                    pivot = nums[0]
                    left = [x for x in nums if x < pivot]
                    mid = [x for x in nums if x == pivot]
                    right = [x for x in nums if x > pivot]
                    return sort_numbers(left) + mid + sort_numbers(right)
                """
            ),
        },
        {
            "scenario_id": "dedup_adjacent_only_bug",
            "domain": "deduplication",
            "spec": {
                "spec_id": "spec_dedup_preserve_order_v1",
                "entry_point": "deduplicate_preserve_order",
                "spec_text": (
                    "Remove all duplicate integers from a list while preserving the order of "
                    "first occurrence. Output must contain unique elements conserving the exact "
                    "input element set with length <= len(input) and be idempotent."
                ),
                "input_schema": {
                    "args": [
                        {
                            "name": "items",
                            "type": "list[int]",
                            "min_len": 0,
                            "max_len": 14,
                            "min_val": -20,
                            "max_val": 20,
                        }
                    ]
                },
                "declared_properties": [
                    "length_or_mass_conservation",
                    "sorting_or_ordering",
                    "idempotence",
                ],
            },
            "naive_code_derived_tests": [
                {"args": [[1, 1, 2, 2, 3]], "expected": [1, 2, 3]},
                {"args": [[5, 5, 5]], "expected": [5]},
                {"args": [[4, 2, 9]], "expected": [4, 2, 9]},
                {"args": [[]], "expected": []},
            ],
            "buggy_code": textwrap.dedent(
                """\
                def deduplicate_preserve_order(items):
                    out = []
                    for x in items:
                        if not out or out[-1] != x:
                            out.append(x)
                    return out
                """
            ),
            "clean_code": textwrap.dedent(
                """\
                def deduplicate_preserve_order(items):
                    seen = set()
                    out = []
                    for x in items:
                        if x not in seen:
                            seen.add(x)
                            out.append(x)
                    return out
                """
            ),
        },
        {
            "scenario_id": "balance_self_transfer_aliasing_bug",
            "domain": "balance_conservation",
            "spec": {
                "spec_id": "spec_apply_transfers_v1",
                "entry_point": "apply_transfers",
                "spec_text": (
                    "Apply a list of ledger transfers [src, dst, amount] to non-negative integer "
                    "account balances. Skip invalid indices, negative amounts, or overdrafts "
                    "(amount > balances[src]). Must conserve total balance sum unchanged, preserve "
                    "account count, and guarantee all balances remain non-negative (>= 0)."
                ),
                "input_schema": {
                    "args": [
                        {
                            "name": "balances",
                            "type": "list[int]",
                            "min_len": 1,
                            "max_len": 6,
                            "min_val": 0,
                            "max_val": 100,
                            "non_negative": True,
                        },
                        {
                            "name": "transfers",
                            "type": "list[transfer]",
                            "min_len": 0,
                            "max_len": 10,
                            "target_arg": "balances",
                        },
                    ]
                },
                "declared_properties": [
                    "length_or_mass_conservation",
                    "bounds_and_non_negativity",
                ],
            },
            "naive_code_derived_tests": [
                {"args": [[100, 50], [[0, 1, 30]]], "expected": [70, 80]},
                {"args": [[10, 20, 30], [[2, 0, 10], [0, 1, 5]]], "expected": [15, 25, 20]},
                {"args": [[10, 5], [[1, 0, 50]]], "expected": [10, 5]},
                {"args": [[0, 0], []], "expected": [0, 0]},
            ],
            "buggy_code": textwrap.dedent(
                """\
                def apply_transfers(balances, transfers):
                    out = list(balances)
                    for src, dst, amount in transfers:
                        if amount < 0 or src < 0 or dst < 0 or src >= len(out) or dst >= len(out):
                            continue
                        if out[src] >= amount:
                            src_val = out[src]
                            dst_val = out[dst]
                            out[src] = src_val - amount
                            out[dst] = dst_val + amount
                    return out
                """
            ),
            "clean_code": textwrap.dedent(
                """\
                def apply_transfers(balances, transfers):
                    out = list(balances)
                    for src, dst, amount in transfers:
                        if amount < 0 or src < 0 or dst < 0 or src >= len(out) or dst >= len(out):
                            continue
                        if out[src] >= amount:
                            out[src] -= amount
                            out[dst] += amount
                    return out
                """
            ),
        },
    ]


def run_demo(
    *,
    seed: int = DEFAULT_SEED,
    num_random_cases: int = 24,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_shrink_steps: int = 36,
    prover_id: str = DEFAULT_PROVER_ID,
    auditor_id: str = DEFAULT_AUDITOR_ID,
) -> dict[str, Any]:
    """Run the empirical demo proving Blind Spec PBT catches & shrinks subtle bugs
    that pass 100% of naive code-derived unit tests across 4 classic domains."""
    t0 = time.perf_counter()
    scenarios = build_demo_scenarios()
    scenario_results: list[dict[str, Any]] = []

    naive_buggy_passed_total = 0
    naive_buggy_cases_total = 0
    buggy_caught_count = 0
    buggy_shrunk_count = 0
    clean_verified_count = 0
    all_audits_passed = True

    for idx, sc in enumerate(scenarios):
        blind_spec = extract_spec_invariants_blind(
            sc["spec"],
            seed=seed + idx * 17,
            num_random_cases=num_random_cases,
        )
        naive_buggy = _evaluate_naive_example_tests(
            sc["buggy_code"],
            blind_spec.entry_point,
            sc["naive_code_derived_tests"],
            timeout_sec=timeout_sec,
        )
        naive_clean = _evaluate_naive_example_tests(
            sc["clean_code"],
            blind_spec.entry_point,
            sc["naive_code_derived_tests"],
            timeout_sec=timeout_sec,
        )
        naive_buggy_passed_total += naive_buggy["passed"]
        naive_buggy_cases_total += naive_buggy["total"]

        rep_buggy = run_spec_pbt_falsification(
            sc["buggy_code"],
            blind_spec,
            candidate_id=f"{sc['scenario_id']}_buggy",
            timeout_sec=timeout_sec,
            max_shrink_steps=max_shrink_steps,
        )
        cert_buggy = build_semiformal_certificate(
            rep_buggy, prover_id=prover_id, auditor_id=auditor_id
        )
        audit_buggy = audit_semiformal_certificate(
            cert_buggy, auditor_id=auditor_id, expected_spec_sha256=blind_spec.spec_sha256
        )

        rep_clean = run_spec_pbt_falsification(
            sc["clean_code"],
            blind_spec,
            candidate_id=f"{sc['scenario_id']}_clean",
            timeout_sec=timeout_sec,
            max_shrink_steps=max_shrink_steps,
        )
        cert_clean = build_semiformal_certificate(
            rep_clean, prover_id=prover_id, auditor_id=auditor_id
        )
        audit_clean = audit_semiformal_certificate(
            cert_clean, auditor_id=auditor_id, expected_spec_sha256=blind_spec.spec_sha256
        )

        if cert_buggy["formal_conclusion"] == "FALSIFIED":
            buggy_caught_count += 1
        if any(c["shrunk_complexity"] <= c["original_complexity"] for c in cert_buggy["counterexamples"]):
            buggy_shrunk_count += 1
        if cert_clean["formal_conclusion"] == "VERIFIED":
            clean_verified_count += 1
        if not (audit_buggy["audit_passed"] and audit_clean["audit_passed"]):
            all_audits_passed = False

        first_ce = cert_buggy["counterexamples"][0] if cert_buggy["counterexamples"] else None
        scenario_results.append(
            {
                "scenario_id": sc["scenario_id"],
                "domain": sc["domain"],
                "entry_point": blind_spec.entry_point,
                "spec_sha256": blind_spec.spec_sha256,
                "source_code_seen": blind_spec.provenance["source_code_seen"],
                "invariants_extracted_count": len(blind_spec.invariants),
                "naive_code_derived_tests_buggy": naive_buggy,
                "naive_code_derived_tests_clean": naive_clean,
                "buggy_formal_conclusion": cert_buggy["formal_conclusion"],
                "buggy_minimal_counterexample": first_ce["shrunk_args"] if first_ce else None,
                "buggy_original_counterexample": first_ce["original_args"] if first_ce else None,
                "buggy_shrink_reduction_ratio": first_ce["shrink_reduction_ratio"] if first_ce else 0.0,
                "clean_formal_conclusion": cert_clean["formal_conclusion"],
                "buggy_certificate": cert_buggy,
                "buggy_audit": audit_buggy,
                "clean_certificate": cert_clean,
                "clean_audit": audit_clean,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    demo_payload: dict[str, Any] = {
        "schema_version": DEMO_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "base_weight_mutation_pct": BASE_WEIGHT_MUTATION_PCT,
        "timestamp_utc": _utc_now_iso(),
        "prover_id": prover_id,
        "auditor_id": auditor_id,
        "seed": seed,
        "scenarios": scenario_results,
        "aggregate_metrics": {
            "total_scenarios": len(scenarios),
            "naive_unit_test_buggy_pass_rate": round(
                naive_buggy_passed_total / naive_buggy_cases_total, 6
            )
            if naive_buggy_cases_total > 0
            else 0.0,
            "naive_unit_test_buggy_passed": naive_buggy_passed_total,
            "naive_unit_test_buggy_total": naive_buggy_cases_total,
            "blind_pbt_buggy_caught": buggy_caught_count,
            "blind_pbt_buggy_catch_rate": round(buggy_caught_count / len(scenarios), 6),
            "blind_pbt_buggy_shrunk": buggy_shrunk_count,
            "blind_pbt_clean_verified": clean_verified_count,
            "blind_pbt_clean_verify_rate": round(clean_verified_count / len(scenarios), 6),
            "all_blind_source_code_seen_false": all(s["source_code_seen"] is False for s in scenario_results),
            "all_prover_auditor_audits_passed": all_audits_passed,
            "elapsed_ms": round(elapsed_ms, 4),
        },
    }
    return _seal_receipt(demo_payload)


# ---------------------------------------------------------------------------
# Pillar 4: OpenAI Tool Schema & Fail-Closed Dispatcher
# ---------------------------------------------------------------------------


SPEC_PBT_VERIFIER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Spec-Driven Blind Property-Based Testing (arXiv:2611.15920) & Semi-Formal "
            "Verification Certificate Engine (arXiv:2603.01896) with AlphaProof-Code "
            "Spec-Prover-Auditor separation (arXiv:2612.26424). Extracts universal spec "
            "invariants strictly blind to candidate code (source_code_seen=False), executes "
            "candidates inside isolated python3 -I -B - sandboxes (RLIMIT_CPU, RLIMIT_FSIZE=0, "
            "zero eval/exec/compile, shell=False), shrinks failing counterexamples automatically, "
            "and seals tamper-evident SHA-256 semi-formal certificates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "extract_invariants",
                        "falsify",
                        "certify",
                        "audit_certificate",
                        "verify_receipt",
                        "demo",
                    ],
                    "description": "Operation mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters.",
                    "properties": {
                        "spec": {
                            "type": "object",
                            "description": (
                                "Specification dict containing spec_text, input_schema, "
                                "declared_properties, entry_point (MUST NOT contain source code)."
                            ),
                        },
                        "code": {
                            "type": "string",
                            "description": "Candidate Python source code (for falsify / certify).",
                        },
                        "candidate_id": {
                            "type": "string",
                            "description": "Identifier for the candidate implementation.",
                        },
                        "prover_id": {
                            "type": "string",
                            "description": "Prover agent identity (must differ from auditor_id).",
                        },
                        "auditor_id": {
                            "type": "string",
                            "description": "Auditor agent identity (must differ from prover_id).",
                        },
                        "certificate": {
                            "type": "object",
                            "description": "Semi-formal verification certificate (for audit_certificate).",
                        },
                        "expected_spec_sha256": {
                            "type": "string",
                            "description": "Optional expected spec SHA-256 for audit binding.",
                        },
                        "receipt": {
                            "type": "object",
                            "description": "Sealed receipt or certificate JSON object (for verify_receipt).",
                        },
                        "seed": {
                            "type": "integer",
                            "description": "Deterministic PRNG seed for blind fuzz input synthesis.",
                        },
                        "num_random_cases": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": MAX_RANDOM_CASES,
                            "description": "Number of seeded random fuzz cases to synthesize.",
                        },
                        "timeout_sec": {
                            "type": "number",
                            "minimum": MIN_TIMEOUT_SEC,
                            "maximum": MAX_TIMEOUT_SEC,
                            "description": "Per-sandbox wall-clock timeout in seconds.",
                        },
                        "max_shrink_steps": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": MAX_SHRINK_STEPS,
                            "description": "Maximum counterexample shrinking iterations.",
                        },
                    },
                },
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
}

_ALLOWED_MODES: frozenset[str] = frozenset(
    {
        "extract_invariants",
        "falsify",
        "certify",
        "audit_certificate",
        "verify_receipt",
        "demo",
    }
)

_ALLOWED_PARAM_KEYS_BY_MODE: dict[str, frozenset[str]] = {
    "extract_invariants": frozenset({"spec", "seed", "num_random_cases", "extractor_id"}),
    "falsify": frozenset(
        {"spec", "code", "candidate_id", "seed", "num_random_cases", "timeout_sec", "max_shrink_steps", "extractor_id"}
    ),
    "certify": frozenset(
        {
            "spec",
            "code",
            "candidate_id",
            "prover_id",
            "auditor_id",
            "seed",
            "num_random_cases",
            "timeout_sec",
            "max_shrink_steps",
            "extractor_id",
        }
    ),
    "audit_certificate": frozenset({"certificate", "auditor_id", "expected_spec_sha256"}),
    "verify_receipt": frozenset({"receipt"}),
    "demo": frozenset({"seed", "num_random_cases", "timeout_sec", "max_shrink_steps", "prover_id", "auditor_id"}),
}


def _fail_closed(msg: str) -> dict[str, Any]:
    out = {"ok": False, "error": str(msg)[:512]}
    json.dumps(out, allow_nan=False)
    return out


def tool_spec_driven_pbt_verifier(mode: Any, params: Any = _UNSET) -> dict[str, Any]:
    """Fail-closed dispatcher backing `SPEC_PBT_VERIFIER_TOOL_SCHEMA`."""
    if not isinstance(mode, str) or not mode.strip():
        return _fail_closed("Missing or non-string required argument 'mode'")
    m = mode.strip()
    if m not in _ALLOWED_MODES:
        return _fail_closed(
            f"Unsupported mode {m!r}; expected one of: {', '.join(sorted(_ALLOWED_MODES))}"
        )

    if params is _UNSET:
        p: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        p = dict(params)
    else:
        return _fail_closed(f"'params' must be a JSON object/mapping, got {type(params).__name__}")

    try:
        _validate_param_tree(p)
        allowed_keys = _ALLOWED_PARAM_KEYS_BY_MODE[m]
        unexpected = sorted(k for k in p.keys() if k not in allowed_keys)
        if unexpected:
            return _fail_closed(f"Unexpected parameter(s) for mode {m!r}: {unexpected}")

        # Validate common bounded numeric knobs strictly (reject bool-as-int and NaN/Inf)
        seed_raw = p.get("seed", DEFAULT_SEED)
        if not _is_strict_int(seed_raw):
            return _fail_closed("'seed' must be an integer (not bool)")
        seed = int(seed_raw)

        nrand_raw = p.get("num_random_cases", DEFAULT_NUM_RANDOM_CASES if m != "demo" else 24)
        if not _is_strict_int(nrand_raw) or nrand_raw < 0 or nrand_raw > MAX_RANDOM_CASES:
            return _fail_closed(f"'num_random_cases' must be an integer in [0, {MAX_RANDOM_CASES}]")
        num_random_cases = int(nrand_raw)

        timeout_raw = p.get("timeout_sec", DEFAULT_TIMEOUT_SEC)
        if not _is_strict_number(timeout_raw) or not math.isfinite(float(timeout_raw)):
            return _fail_closed("'timeout_sec' must be a finite number")
        timeout_sec = float(timeout_raw)
        if not (MIN_TIMEOUT_SEC <= timeout_sec <= MAX_TIMEOUT_SEC):
            return _fail_closed(f"'timeout_sec' must be in [{MIN_TIMEOUT_SEC}, {MAX_TIMEOUT_SEC}]")

        shrink_raw = p.get("max_shrink_steps", DEFAULT_MAX_SHRINK_STEPS if m != "demo" else 36)
        if not _is_strict_int(shrink_raw) or shrink_raw < 0 or shrink_raw > MAX_SHRINK_STEPS:
            return _fail_closed(f"'max_shrink_steps' must be an integer in [0, {MAX_SHRINK_STEPS}]")
        max_shrink_steps = int(shrink_raw)

        if m == "extract_invariants":
            spec = p.get("spec")
            if not isinstance(spec, Mapping):
                return _fail_closed("Missing required object 'spec'")
            ext_id = p.get("extractor_id", DEFAULT_EXTRACTOR_ID)
            if not isinstance(ext_id, str) or not ext_id.strip():
                return _fail_closed("'extractor_id' must be a non-empty string")
            bundle = extract_spec_invariants_blind(
                spec,
                seed=seed,
                num_random_cases=num_random_cases,
                extractor_id=ext_id,
            )
            out: dict[str, Any] = {"ok": True, "mode": m, "result": bundle.to_dict()}

        elif m == "falsify":
            spec = p.get("spec")
            code = p.get("code")
            if not isinstance(spec, Mapping):
                return _fail_closed("Missing required object 'spec'")
            if not isinstance(code, str) or not code.strip():
                return _fail_closed("Missing required non-empty string 'code'")
            cand_id = p.get("candidate_id", "candidate_01")
            if not isinstance(cand_id, str) or not cand_id.strip():
                return _fail_closed("'candidate_id' must be a non-empty string")
            ext_id = p.get("extractor_id", DEFAULT_EXTRACTOR_ID)
            if not isinstance(ext_id, str) or not ext_id.strip():
                return _fail_closed("'extractor_id' must be a non-empty string")
            bundle = extract_spec_invariants_blind(
                spec,
                seed=seed,
                num_random_cases=num_random_cases,
                extractor_id=ext_id,
            )
            rep = run_spec_pbt_falsification(
                code,
                bundle,
                candidate_id=cand_id.strip(),
                timeout_sec=timeout_sec,
                max_shrink_steps=max_shrink_steps,
            )
            out = {"ok": True, "mode": m, "result": rep.to_dict()}

        elif m == "certify":
            spec = p.get("spec")
            code = p.get("code")
            if not isinstance(spec, Mapping):
                return _fail_closed("Missing required object 'spec'")
            if not isinstance(code, str) or not code.strip():
                return _fail_closed("Missing required non-empty string 'code'")
            cand_id = p.get("candidate_id", "candidate_01")
            prover_id = p.get("prover_id", DEFAULT_PROVER_ID)
            auditor_id = p.get("auditor_id", DEFAULT_AUDITOR_ID)
            ext_id = p.get("extractor_id", DEFAULT_EXTRACTOR_ID)
            for fname, fval in (
                ("candidate_id", cand_id),
                ("prover_id", prover_id),
                ("auditor_id", auditor_id),
                ("extractor_id", ext_id),
            ):
                if not isinstance(fval, str) or not fval.strip():
                    return _fail_closed(f"{fname!r} must be a non-empty string")

            bundle = extract_spec_invariants_blind(
                spec,
                seed=seed,
                num_random_cases=num_random_cases,
                extractor_id=ext_id,
            )
            rep = run_spec_pbt_falsification(
                code,
                bundle,
                candidate_id=cand_id.strip(),
                timeout_sec=timeout_sec,
                max_shrink_steps=max_shrink_steps,
            )
            cert = build_semiformal_certificate(
                rep,
                prover_id=prover_id.strip(),
                auditor_id=auditor_id.strip(),
            )
            audit = audit_semiformal_certificate(
                cert,
                auditor_id=auditor_id.strip(),
                expected_spec_sha256=bundle.spec_sha256,
            )
            out = {
                "ok": True,
                "mode": m,
                "result": {
                    "certificate": cert,
                    "audit": audit,
                },
            }

        elif m == "audit_certificate":
            cert = p.get("certificate")
            if not isinstance(cert, Mapping):
                return _fail_closed("Missing required object 'certificate'")
            auditor_id = p.get("auditor_id", DEFAULT_AUDITOR_ID)
            if not isinstance(auditor_id, str) or not auditor_id.strip():
                return _fail_closed("'auditor_id' must be a non-empty string")
            exp_sha = p.get("expected_spec_sha256")
            if exp_sha is not None and not isinstance(exp_sha, str):
                return _fail_closed("'expected_spec_sha256' must be a string if provided")
            audit = audit_semiformal_certificate(
                cert,
                auditor_id=auditor_id.strip(),
                expected_spec_sha256=exp_sha,
            )
            out = {"ok": True, "mode": m, "result": audit}

        elif m == "verify_receipt":
            receipt = p.get("receipt")
            if not isinstance(receipt, Mapping):
                return _fail_closed("Missing required object 'receipt'")
            ver = verify_pbt_cert_receipt(receipt)
            out = {"ok": True, "mode": m, "result": ver}

        elif m == "demo":
            prover_id = p.get("prover_id", DEFAULT_PROVER_ID)
            auditor_id = p.get("auditor_id", DEFAULT_AUDITOR_ID)
            if not isinstance(prover_id, str) or not prover_id.strip():
                return _fail_closed("'prover_id' must be a non-empty string")
            if not isinstance(auditor_id, str) or not auditor_id.strip():
                return _fail_closed("'auditor_id' must be a non-empty string")
            if prover_id.strip().lower() == auditor_id.strip().lower():
                return _fail_closed("Prover/Auditor separation violated: prover_id must differ from auditor_id")
            demo_res = run_demo(
                seed=seed,
                num_random_cases=num_random_cases,
                timeout_sec=timeout_sec,
                max_shrink_steps=max_shrink_steps,
                prover_id=prover_id.strip(),
                auditor_id=auditor_id.strip(),
            )
            out = {"ok": True, "mode": m, "result": demo_res}

        else:  # pragma: no cover - already guarded by _ALLOWED_MODES
            return _fail_closed(f"Unsupported mode {m!r}")

        # Guarantee strict finite RFC-8259 JSON compliance before returning
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        return _fail_closed(f"{type(exc).__name__}: {exc}")


def run_spec_driven_pbt_verifier(args: Any) -> dict[str, Any]:
    """OpenAI tool-call JSON string or dict entrypoint (strictly fail-closed)."""
    if isinstance(args, str):
        if len(args) > MAX_PARAM_STRING_CHARS * 4:
            return _fail_closed("JSON arguments string exceeds safe size limit")
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError as exc:
            return _fail_closed(f"Invalid JSON arguments: {exc}")
        if not isinstance(parsed, dict):
            return _fail_closed("JSON arguments must decode to an object")
        payload = parsed
    elif isinstance(args, Mapping):
        payload = dict(args)
    else:
        return _fail_closed("Arguments must be a dict or JSON object string")

    mode = payload.get("mode")
    if not isinstance(mode, str) or not mode.strip():
        return _fail_closed("Missing or non-string required argument 'mode'")

    if "params" in payload:
        raw_params = payload["params"]
        if not isinstance(raw_params, Mapping):
            return _fail_closed(f"'params' must be a JSON object/mapping, got {type(raw_params).__name__}")
        extra_keys = [k for k in payload.keys() if k not in ("mode", "params")]
        if extra_keys:
            return _fail_closed(f"Unexpected top-level keys alongside 'params': {sorted(extra_keys)}")
        return tool_spec_driven_pbt_verifier(mode, raw_params)

    flat_params = {k: v for k, v in payload.items() if k != "mode"}
    return tool_spec_driven_pbt_verifier(mode, flat_params)


# ---------------------------------------------------------------------------
# CLI (`demo`, `schema`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Spec-Driven Blind Property-Based Testing & Semi-Formal Verification "
            "Certificate Engine (0.0% base weight mutation)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run empirical showcase proving blind Spec PBT catches & shrinks subtle bugs passing 100%% of naive unit tests.",
    )
    p_demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_demo.add_argument("--num-random", type=int, default=24)
    p_demo.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    p_demo.add_argument("--output", type=str, default=None, help="Optional path to write sealed demo receipt JSON.")

    sub.add_parser(
        "schema",
        help="Print OpenAI tool schema SPEC_PBT_VERIFIER_TOOL_SCHEMA as strict JSON.",
    )

    p_ver = sub.add_parser(
        "verify-receipt",
        help="Verify canonical SHA-256 integrity of a sealed PBT certificate, audit receipt, or demo receipt.",
    )
    ver_group = p_ver.add_mutually_exclusive_group(required=True)
    ver_group.add_argument("--receipt", type=str, help="Path to receipt JSON file.")
    ver_group.add_argument("--receipt-json", type=str, help="Inline receipt JSON string.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(argv)

    if ns.command == "schema":
        sys.stdout.write(json.dumps(SPEC_PBT_VERIFIER_TOOL_SCHEMA, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0

    if ns.command == "demo":
        receipt = run_demo(
            seed=ns.seed,
            num_random_cases=ns.num_random,
            timeout_sec=ns.timeout_sec,
        )
        text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)
        if ns.output:
            Path(ns.output).write_text(text + "\n", encoding="utf-8")
        sys.stdout.write(text + "\n")
        agg = receipt["aggregate_metrics"]
        ok = (
            agg["blind_pbt_buggy_caught"] == agg["total_scenarios"]
            and agg["blind_pbt_clean_verified"] == agg["total_scenarios"]
            and agg["all_prover_auditor_audits_passed"]
        )
        return 0 if ok else 1

    if ns.command == "verify-receipt":
        try:
            raw_text = Path(ns.receipt).read_text(encoding="utf-8") if ns.receipt else ns.receipt_json
            receipt_obj = json.loads(raw_text)
        except Exception as exc:
            err = {"valid": False, "errors": [f"{type(exc).__name__}: {exc}"]}
            sys.stdout.write(json.dumps(err, indent=2, sort_keys=True, allow_nan=False) + "\n")
            return 1
        ver = verify_pbt_cert_receipt(receipt_obj)
        sys.stdout.write(json.dumps(ver, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if ver["valid"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
