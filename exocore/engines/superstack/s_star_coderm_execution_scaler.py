#!/usr/bin/env python3
"""Execution-Grounded Hybrid Test-Time Code Scaler (S* + CodeRM + R2E-Gym).

Zero-weight (`0.0%` base weight mutation) test-time code scaling engine for the
ExoCore Super-Engine Stack, weaponizing local multi-core CPU parallelism
(up to 28 Xeon cores + 503 GiB RAM) as an isolated sandboxed execution oracle.

Unifies three complementary 2025 test-time code scaling methods in pure Python
standard library ONLY (zero third-party runtime deps, zero `eval`/`exec`/`compile`,
zero `shell=True`, zero network/SSH calls):

  1. Isolated Sandboxed Code Executor (`run_candidate_on_tests`, `run_candidates_in_parallel`):
       - Audits candidate AST before spawning any process (strict safe stdlib import
         allowlist, dunder attribute/name blocklist, dynamic-execution blocklist).
       - Executes candidate Python functions/scripts in isolated `python3 -I -B -`
         subprocesses (`shell=False`, kernel `RLIMIT_CPU`, `RLIMIT_FSIZE=0`, stripped
         minimal `env`, child-side builtin lockdown, strict wall-clock timeout)
         in parallel via `concurrent.futures.ThreadPoolExecutor`.
       - Zero `eval`/`exec`/`compile` in either parent OR child process: validated
         candidate source is streamed directly into isolated `python3 -I -B -` stdin.

  2. CodeRM Difficulty-Conditioned Dynamic Unit-Test Scaler (`scale_unit_tests_coderm`,
     grounded in CodeRM, arXiv:2501.01054):
       - Scores problem complexity from 4 transparent signals:
           (a) AST cyclomatic/branching & nesting estimate across candidates/reference,
           (b) edge-case & algorithmic complexity marker density in the problem spec,
           (c) spec length & constraint density,
           (d) prior pass-rate variance / candidate disagreement.
       - Dynamically maps difficulty tier to unit-test budget:
           `easy -> 4`, `medium -> 10`, `hard -> 20`, `olympiad -> 32`.
       - Deterministically synthesizes type-aware edge-case inputs across 7 categories:
           `empty`, `singleton`, `negative`, `boundary`, `duplicates`,
           `sorted_reverse`, `overflow_large`.

  3. S* Iterative Parallel Generation + Pairwise Adaptive Distinguishing-Input
     Tournament (`SStarExecutionScaler`, grounded in S*, arXiv:2502.14382, and
     R2E-Gym Hybrid Verifier, arXiv:2504.07164):
       - Stage 1 (Parallel Eval + Iterative Debug): Evaluates all N candidates in
         parallel against public + labeled CodeRM tests; runs up to `max_debug_rounds`
         parallel repair rounds using exact traceback/assertion feedback.
       - AST Canonical Deduplication: Collapses formatting/comment/docstring-only
         duplicates into semantic clusters with exact `vote_count` tracking.
       - Stage 2 (Pairwise Adaptive Distinguishing-Input Tournament): Whenever >= 2
         semantically distinct clusters pass Stage 1, synthesizes distinguishing inputs
         x* where f_a(x*) != f_b(x*) (combining CodeRM edge cases, AST-differential
         boundary fuzzing, and optional pluggable LLM/oracle proposer), executes both
         candidates in isolated sandboxes, and resolves each pair via execution oracle /
         spec property validator / pairwise critic / execution consensus + R2E-Gym
         hybrid score (strict Execution-Based dominance over Execution-Free critic).

  4. Canonical Tamper-Evident SHA-256 Receipt (`seal_s_star_receipt`,
     `verify_s_star_receipt`), OpenAI Tool Schema (`S_STAR_SCALER_TOOL_SCHEMA`),
     and CLI (`demo`, `tournament`, `verify-receipt`).
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import hashlib
import hmac
import itertools
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    _resource = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Protocol Constants & Configuration Defaults
# ---------------------------------------------------------------------------

TOOL_NAME = "s_star_coderm_execution_scaler"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.superstack.s_star_coderm_execution_scaler.v1"
BASE_WEIGHT_MUTATION_PCT = 0.0

DEFAULT_MAX_WORKERS = min(28, max(2, os.cpu_count() or 4))
DEFAULT_TIMEOUT_SEC = 2.0
DEFAULT_MAX_DEBUG_ROUNDS = 3
DEFAULT_SEED = 20260507

_RESULT_SENTINEL = "__SSTAR_RESULT_JSON__="
_HARNESS_PREFIX = "_sstar_"
_MAX_STDOUT_PREVIEW_CHARS = 4096
_MAX_WIRE_VALUE_BYTES = 262144
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

CODERM_TIER_BUDGETS: dict[str, int] = {
    "easy": 4,
    "medium": 10,
    "hard": 20,
    "olympiad": 32,
}

CODERM_CATEGORIES: tuple[str, ...] = (
    "empty",
    "singleton",
    "negative",
    "boundary",
    "duplicates",
    "sorted_reverse",
    "overflow_large",
)

# Strictly pure-computation stdlib modules permitted in sandboxed candidates.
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

# Defense-in-depth module blocklist also enforced inside child __import__ wrapper.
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


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TestCase:
    """Single unit test or probe input for sandboxed evaluation."""

    test_id: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    expected: Any = None
    has_expected: bool = True
    stdin_text: str | None = None
    expected_stdout: str | None = None
    category: str = "public"
    source: str = "public"
    float_rel_tol: float = 1e-9
    float_abs_tol: float = 1e-12
    unordered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "args": _sanitize_for_receipt(list(self.args)),
            "kwargs": _sanitize_for_receipt(self.kwargs),
            "expected": _sanitize_for_receipt(self.expected) if self.has_expected else None,
            "has_expected": self.has_expected,
            "stdin_text": self.stdin_text,
            "expected_stdout": self.expected_stdout,
            "category": self.category,
            "source": self.source,
            "float_rel_tol": self.float_rel_tol,
            "float_abs_tol": self.float_abs_tol,
            "unordered": self.unordered,
        }


@dataclass(frozen=True)
class TestCaseResult:
    """Observed sandbox result for one test case."""

    test_id: str
    status: str  # passed, failed, probed, error, timeout, security_violation, syntax_error
    passed: bool
    actual: Any = None
    expected: Any = None
    has_expected: bool = True
    error_type: str | None = None
    error_message: str | None = None
    traceback_text: str | None = None
    stdout_preview: str = ""
    elapsed_ms: float = 0.0
    category: str = "public"

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "status": self.status,
            "passed": self.passed,
            "actual": _sanitize_for_receipt(self.actual),
            "expected": _sanitize_for_receipt(self.expected) if self.has_expected else None,
            "has_expected": self.has_expected,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "traceback_text": self.traceback_text,
            "stdout_preview": self.stdout_preview,
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "category": self.category,
        }


@dataclass(frozen=True)
class AstSecurityAudit:
    """Static AST hygiene & sandbox pre-flight audit result."""

    safe: bool
    syntax_valid: bool
    violations: tuple[str, ...] = ()
    imports_found: tuple[str, ...] = ()
    syntax_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe": self.safe,
            "syntax_valid": self.syntax_valid,
            "violations": list(self.violations),
            "imports_found": list(self.imports_found),
            "syntax_error": self.syntax_error,
        }


@dataclass
class CandidateExecutionReport:
    """Aggregated sandbox execution outcome for one candidate."""

    candidate_id: str
    entry_point: str | None
    status: str  # ok, failed, timeout, security_violation, syntax_error, runtime_error
    passed_count: int
    total_labeled: int
    probed_count: int
    crash_count: int
    pass_rate: float
    timed_out: bool
    blocked_by_ast: bool
    ast_audit: AstSecurityAudit
    results: list[TestCaseResult] = field(default_factory=list)
    elapsed_ms: float = 0.0
    sandbox_limits: dict[str, Any] = field(default_factory=dict)
    worker_thread: str = ""
    stderr_preview: str = ""

    @property
    def all_labeled_passed(self) -> bool:
        return (
            not self.blocked_by_ast
            and not self.timed_out
            and self.ast_audit.syntax_valid
            and self.status in ("ok", "failed")
            and self.passed_count == self.total_labeled
            and self.crash_count == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "entry_point": self.entry_point,
            "status": self.status,
            "passed_count": self.passed_count,
            "total_labeled": self.total_labeled,
            "probed_count": self.probed_count,
            "crash_count": self.crash_count,
            "pass_rate": round(float(self.pass_rate), 6),
            "timed_out": self.timed_out,
            "blocked_by_ast": self.blocked_by_ast,
            "ast_audit": self.ast_audit.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "sandbox_limits": _sanitize_for_receipt(self.sandbox_limits),
            "worker_thread": self.worker_thread,
            "stderr_preview": self.stderr_preview,
        }


@dataclass
class CandidateSpec:
    """Candidate implementation submitted to the S* tournament."""

    candidate_id: str
    code: str
    source_model: str = "exocore-frontier"
    ef_score_hint: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CodeRMComplexityReport:
    """CodeRM problem difficulty breakdown."""

    difficulty_tier: str
    complexity_score: float
    unit_test_budget: int
    ast_branch_score: float
    edge_case_score: float
    spec_length_score: float
    prior_variance_score: float | None
    cyclomatic_median: float
    cyclomatic_max: int
    matched_markers: tuple[str, ...]
    spec_word_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty_tier": self.difficulty_tier,
            "complexity_score": round(float(self.complexity_score), 6),
            "unit_test_budget": self.unit_test_budget,
            "subscores": {
                "ast_branch_score": round(float(self.ast_branch_score), 6),
                "edge_case_score": round(float(self.edge_case_score), 6),
                "spec_length_score": round(float(self.spec_length_score), 6),
                "prior_variance_score": (
                    round(float(self.prior_variance_score), 6)
                    if self.prior_variance_score is not None
                    else None
                ),
            },
            "cyclomatic_median": round(float(self.cyclomatic_median), 4),
            "cyclomatic_max": self.cyclomatic_max,
            "matched_markers": list(self.matched_markers),
            "spec_word_count": self.spec_word_count,
        }


@dataclass
class CodeRMScalingResult:
    """Result of CodeRM difficulty-conditioned unit-test scaling."""

    complexity: CodeRMComplexityReport
    inferred_param_types: list[str]
    tests: list[TestCase]
    category_counts: dict[str, int]
    oracle_labeled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty_tier": self.complexity.difficulty_tier,
            "complexity_score": round(float(self.complexity.complexity_score), 6),
            "unit_test_budget": self.complexity.unit_test_budget,
            "synthesized_count": len(self.tests),
            "inferred_param_types": list(self.inferred_param_types),
            "category_counts": dict(self.category_counts),
            "oracle_labeled": self.oracle_labeled,
            "complexity": self.complexity.to_dict(),
        }


@dataclass(frozen=True)
class DebugFeedback:
    """Structured execution feedback supplied to Stage 1 iterative debugger."""

    candidate_id: str
    round_index: int
    current_code: str
    passed_count: int
    total_count: int
    pass_rate: float
    failed_cases: tuple[dict[str, Any], ...]
    prompt_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "round_index": self.round_index,
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "pass_rate": round(float(self.pass_rate), 6),
            "failed_cases": list(self.failed_cases),
            "prompt_summary": self.prompt_summary,
        }


@dataclass(frozen=True)
class DebugAttemptRecord:
    """Audit trail entry for one Stage 1 iterative debug step."""

    candidate_id: str
    round_index: int
    pass_rate_before: float
    pass_rate_after: float
    passed_before: int
    passed_after: int
    total_tests: int
    accepted: bool
    rescued_to_full_pass: bool
    failure_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "round_index": self.round_index,
            "pass_rate_before": round(float(self.pass_rate_before), 6),
            "pass_rate_after": round(float(self.pass_rate_after), 6),
            "passed_before": self.passed_before,
            "passed_after": self.passed_after,
            "total_tests": self.total_tests,
            "accepted": self.accepted,
            "rescued_to_full_pass": self.rescued_to_full_pass,
            "failure_summary": self.failure_summary,
        }


@dataclass(frozen=True)
class DistinguishingInputRecord:
    """Verified distinguishing input x* separating two surviving candidates."""

    input_id: str
    pair: tuple[str, str]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    category: str
    source: str
    output_a: Any
    output_b: Any
    status_a: str
    status_b: str
    expected_oracle: Any = None
    has_expected_oracle: bool = False
    winner_id: str | None = None
    loser_id: str | None = None
    judgement_method: str = "unresolved"
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_id": self.input_id,
            "pair": list(self.pair),
            "args": _sanitize_for_receipt(list(self.args)),
            "kwargs": _sanitize_for_receipt(self.kwargs),
            "category": self.category,
            "source": self.source,
            "output_a": _sanitize_for_receipt(self.output_a),
            "output_b": _sanitize_for_receipt(self.output_b),
            "status_a": self.status_a,
            "status_b": self.status_b,
            "expected_oracle": (
                _sanitize_for_receipt(self.expected_oracle)
                if self.has_expected_oracle
                else None
            ),
            "has_expected_oracle": self.has_expected_oracle,
            "winner_id": self.winner_id,
            "loser_id": self.loser_id,
            "judgement_method": self.judgement_method,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class PairwiseMatchRecord:
    """Summary of one pairwise Stage 2 tournament matchup."""

    cluster_a: str
    cluster_b: str
    probes_evaluated: int
    distinguishing_found: int
    winner_id: str | None
    loser_id: str | None
    judgement_method: str
    eliminated_loser: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_a": self.cluster_a,
            "cluster_b": self.cluster_b,
            "probes_evaluated": self.probes_evaluated,
            "distinguishing_found": self.distinguishing_found,
            "winner_id": self.winner_id,
            "loser_id": self.loser_id,
            "judgement_method": self.judgement_method,
            "eliminated_loser": self.eliminated_loser,
        }


@dataclass(frozen=True)
class HybridScoreBreakdown:
    """R2E-Gym Hybrid Execution-Based + Execution-Free score breakdown."""

    eb_score: float
    ef_score: float
    vote_share: float
    hybrid_score: float
    public_pass_rate: float
    distinguishing_pass_rate: float
    eliminated: bool
    elimination_reason: str | None
    ef_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eb_score": round(float(self.eb_score), 6),
            "ef_score": round(float(self.ef_score), 6),
            "vote_share": round(float(self.vote_share), 6),
            "hybrid_score": round(float(self.hybrid_score), 6),
            "public_pass_rate": round(float(self.public_pass_rate), 6),
            "distinguishing_pass_rate": round(float(self.distinguishing_pass_rate), 6),
            "eliminated": self.eliminated,
            "elimination_reason": self.elimination_reason,
            "ef_details": _sanitize_for_receipt(self.ef_details),
        }


@dataclass
class SStarConfig:
    """Configuration for SStarExecutionScaler."""

    max_workers: int = DEFAULT_MAX_WORKERS
    timeout_sec: float = DEFAULT_TIMEOUT_SEC
    max_debug_rounds: int = DEFAULT_MAX_DEBUG_ROUNDS
    max_distinguishing_per_pair: int = 3
    max_probes_per_pair: int = 48
    seed: int = DEFAULT_SEED
    alpha_eb: float = 0.65
    alpha_ef: float = 0.25
    alpha_vote: float = 0.10
    strip_docstrings_for_ast_dedup: bool = True
    stage1_screen_unlabeled_crashes: bool = False
    propagate_verified_distinguishing: bool = True


# ---------------------------------------------------------------------------
# Serialization, Comparison & Canonical JSON Utilities
# ---------------------------------------------------------------------------


def _sanitize_for_receipt(obj: Any) -> Any:
    """Recursively normalize Python values to strict RFC-8259 JSON-safe structures."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__float__": "NaN"}
        if math.isinf(obj):
            return {"__float__": "Inf" if obj > 0 else "-Inf"}
        return obj
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_receipt(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_sanitize_for_receipt(item) for item in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=True))
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_receipt(v) for k, v in obj.items()}
    return repr(obj)


def _encode_wire_value(obj: Any) -> Any:
    """Encode a Python value with type preservation for parent <-> child JSON transport."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__sstar_t__": "float", "v": "NaN"}
        if math.isinf(obj):
            return {"__sstar_t__": "float", "v": "Inf" if obj > 0 else "-Inf"}
        return obj
    if isinstance(obj, tuple):
        return {"__sstar_t__": "tuple", "v": [_encode_wire_value(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_wire_value(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        encoded = [_encode_wire_value(x) for x in obj]
        encoded.sort(key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=True))
        return {"__sstar_t__": "set", "v": encoded}
    if isinstance(obj, Mapping):
        if all(isinstance(k, str) for k in obj.keys()) and "__sstar_t__" not in obj:
            return {k: _encode_wire_value(v) for k, v in obj.items()}
        return {
            "__sstar_t__": "dict_items",
            "v": [[_encode_wire_value(k), _encode_wire_value(v)] for k, v in obj.items()],
        }
    return {"__sstar_t__": "repr", "v": repr(obj)}


def _decode_wire_value(obj: Any) -> Any:
    """Decode wire-transported value back into native Python objects."""
    if isinstance(obj, list):
        return [_decode_wire_value(x) for x in obj]
    if isinstance(obj, dict):
        tag = obj.get("__sstar_t__")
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


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Canonical deterministic JSON encoding for cryptographic SHA-256 hashing."""
    sanitized = _sanitize_for_receipt(payload)
    return json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _input_signature_key(args: Sequence[Any], kwargs: Mapping[str, Any]) -> str:
    """Deterministic canonical key for deduplicating test inputs."""
    payload = {
        "args": _encode_wire_value(tuple(args)),
        "kwargs": _encode_wire_value(dict(kwargs)),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _values_equal(
    actual: Any,
    expected: Any,
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
    unordered: bool = False,
) -> bool:
    """Strict, type-safe deep equality with NaN/Inf, bool/int separation, and float tolerance."""
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if actual is None or expected is None:
        return actual is expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if isinstance(actual, float) or isinstance(expected, float):
            af = float(actual)
            ef = float(expected)
            if math.isnan(af) or math.isnan(ef):
                return math.isnan(af) and math.isnan(ef)
            if math.isinf(af) or math.isinf(ef):
                return af == ef
            return math.isclose(af, ef, rel_tol=rel_tol, abs_tol=abs_tol)
        return actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            return False
        if unordered and isinstance(actual, list):
            sa = sorted(
                actual,
                key=lambda x: json.dumps(_sanitize_for_receipt(x), sort_keys=True),
            )
            se = sorted(
                expected,
                key=lambda x: json.dumps(_sanitize_for_receipt(x), sort_keys=True),
            )
            return all(
                _values_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol, unordered=False)
                for a, b in zip(sa, se)
            )
        return all(
            _values_equal(a, b, rel_tol=rel_tol, abs_tol=abs_tol, unordered=unordered)
            for a, b in zip(actual, expected)
        )
    if isinstance(actual, dict):
        if len(actual) != len(expected) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(
            _values_equal(
                actual[k], expected[k], rel_tol=rel_tol, abs_tol=abs_tol, unordered=unordered
            )
            for k in actual
        )
    if isinstance(actual, (set, frozenset)):
        if len(actual) != len(expected):
            return False
        return actual == expected
    return bool(actual == expected)


def _normalize_test_case(raw: TestCase | Mapping[str, Any], index: int) -> TestCase:
    """Convert dict/Mapping or TestCase into a validated TestCase."""
    if isinstance(raw, TestCase):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"Test case #{index} must be TestCase or dict, got {type(raw).__name__}")
    test_id = str(raw.get("test_id") or f"test_{index:03d}")
    raw_args = raw.get("args", ())
    if isinstance(raw_args, tuple):
        args_tuple = raw_args
    elif isinstance(raw_args, list):
        args_tuple = tuple(raw_args)
    else:
        args_tuple = (raw_args,)
    raw_kwargs = raw.get("kwargs", {})
    if not isinstance(raw_kwargs, Mapping):
        raise TypeError(f"Test case {test_id!r} kwargs must be a mapping")
    has_expected = bool(
        raw["has_expected"]
        if "has_expected" in raw
        else ("expected" in raw or "expected_stdout" in raw)
    )
    return TestCase(
        test_id=test_id,
        args=args_tuple,
        kwargs={str(k): v for k, v in raw_kwargs.items()},
        expected=raw.get("expected"),
        has_expected=has_expected,
        stdin_text=str(raw["stdin_text"]) if raw.get("stdin_text") is not None else None,
        expected_stdout=(
            str(raw["expected_stdout"]) if raw.get("expected_stdout") is not None else None
        ),
        category=str(raw.get("category", "public")),
        source=str(raw.get("source", "public")),
        float_rel_tol=float(raw.get("float_rel_tol", 1e-9)),
        float_abs_tol=float(raw.get("float_abs_tol", 1e-12)),
        unordered=bool(raw.get("unordered", False)),
    )


def _normalize_candidate(raw: CandidateSpec | Mapping[str, Any] | str, index: int) -> CandidateSpec:
    """Normalize a candidate spec from CandidateSpec, dict, or raw source string."""
    if isinstance(raw, CandidateSpec):
        return raw
    if isinstance(raw, str):
        return CandidateSpec(candidate_id=f"cand_{index:02d}", code=raw)
    if isinstance(raw, Mapping):
        cid = str(raw.get("candidate_id") or f"cand_{index:02d}")
        code = raw.get("code")
        if not isinstance(code, str):
            raise TypeError(f"Candidate {cid!r} missing string 'code'")
        ef_hint = raw.get("ef_score_hint")
        return CandidateSpec(
            candidate_id=cid,
            code=code,
            source_model=str(raw.get("source_model", "exocore-frontier")),
            ef_score_hint=float(ef_hint) if ef_hint is not None else None,
            metadata=dict(raw.get("metadata", {})) if isinstance(raw.get("metadata"), Mapping) else {},
        )
    raise TypeError(f"Unsupported candidate specification type: {type(raw).__name__}")


# ---------------------------------------------------------------------------
# Component 1: AST Security Audit, Canonical Deduplication & Isolated Sandbox
# ---------------------------------------------------------------------------


def audit_candidate_ast(code: str, *, allow_stdin_input: bool = False) -> AstSecurityAudit:
    """Strictly validate candidate Python source via AST before any subprocess execution.

    Blocks:
      - Syntax errors
      - Any import outside `SAFE_STDLIB_IMPORTS` (blocks os, sys, subprocess, socket, io, etc.)
      - Relative imports (`from . import ...`)
      - Any dunder attribute access (`__class__`, `__subclasses__`, `__globals__`, etc.)
      - Frame/traceback/generator introspection attributes (`gi_frame`, `f_globals`, etc.)
      - Dangerous builtins/names (`eval`, `exec`, `compile`, `open`, `__import__`, `getattr`, etc.)
      - 3-argument dynamic `type(name, bases, dict)` metaclass construction
      - Any identifier colliding with the internal `_sstar_` harness namespace
    """
    if not isinstance(code, str) or not code.strip():
        return AstSecurityAudit(
            safe=False,
            syntax_valid=False,
            violations=("empty_candidate_source",),
            syntax_error="Candidate source code is empty",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        err_msg = f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}"
        return AstSecurityAudit(
            safe=False,
            syntax_valid=False,
            violations=("syntax_error",),
            syntax_error=err_msg,
        )

    violations: list[str] = []
    imports_found: list[str] = []
    forbidden_names = (
        FORBIDDEN_AST_NAMES - {"input"} if allow_stdin_input else FORBIDDEN_AST_NAMES
    )

    def _add_violation(msg: str) -> None:
        if msg not in violations:
            violations.append(msg)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                imports_found.append(alias.name)
                if root not in SAFE_STDLIB_IMPORTS:
                    _add_violation(f"forbidden_import:{alias.name}")
                if alias.asname and alias.asname.startswith(_HARNESS_PREFIX):
                    _add_violation(f"reserved_harness_identifier:{alias.asname}")
                if alias.name.startswith(_HARNESS_PREFIX):
                    _add_violation(f"reserved_harness_identifier:{alias.name}")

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
            if ident in forbidden_names:
                _add_violation(f"forbidden_name:{ident}")
            elif ident.startswith("__") and ident.endswith("__"):
                if ident != "__name__" or not isinstance(node.ctx, ast.Load):
                    _add_violation(f"forbidden_dunder_name:{ident}")
            elif ident.startswith(_HARNESS_PREFIX):
                _add_violation(f"reserved_harness_identifier:{ident}")

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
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
    )


def _strip_ast_docstrings(tree: ast.AST) -> ast.AST:
    """Return a copy of `tree` with module/class/function docstrings stripped."""
    cloned = copy.deepcopy(tree)
    for node in ast.walk(cloned):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
                if not node.body and not isinstance(node, ast.Module):
                    node.body = [ast.Pass()]
    return cloned


def canonicalize_python_source(
    code: str,
    *,
    strip_docstrings: bool = True,
) -> tuple[bool, str, str]:
    """Canonicalize Python code via `ast.parse` + `ast.unparse` and compute SHA-256.

    Returns `(valid, canonical_source, sha256_hex)`.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        raw_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        return False, "", raw_hash
    if strip_docstrings:
        tree = _strip_ast_docstrings(tree)
    canonical = ast.unparse(tree)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return True, canonical, digest


def deduplicate_candidates_ast(
    candidates: Sequence[CandidateSpec],
    *,
    strip_docstrings: bool = True,
) -> list[dict[str, Any]]:
    """Group AST-equivalent candidates into canonical semantic clusters with vote counts."""
    clusters_by_hash: dict[str, dict[str, Any]] = {}
    ordered_hashes: list[str] = []

    for cand in candidates:
        valid, canonical, digest = canonicalize_python_source(
            cand.code, strip_docstrings=strip_docstrings
        )
        if not valid:
            # Keep syntax-broken candidates unmerged under unique key
            key = f"invalid:{cand.candidate_id}:{digest}"
        else:
            key = digest
        if key not in clusters_by_hash:
            ordered_hashes.append(key)
            clusters_by_hash[key] = {
                "ast_canonical_hash": digest,
                "canonical_source": canonical,
                "syntax_valid": valid,
                "representative": cand,
                "member_ids": [cand.candidate_id],
                "members": [cand],
                "vote_count": 1,
            }
        else:
            entry = clusters_by_hash[key]
            entry["member_ids"].append(cand.candidate_id)
            entry["members"].append(cand)
            entry["vote_count"] += 1

    return [clusters_by_hash[h] for h in ordered_hashes]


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
    """Hoist `from __future__ import ...` lines cleanly so candidate body stays valid."""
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
    tests: Sequence[TestCase],
    *,
    entry_point: str | None,
    timeout_sec: float,
    approved_imports: Sequence[str] = (),
) -> str:
    """Assemble a zero-eval/zero-exec self-contained child runner script for `python3 -I -B -`.

    Security defense-in-depth inside the child process:
      1. Sets POSIX kernel `RLIMIT_CPU` and `RLIMIT_FSIZE=(0, 0)` before candidate code runs.
      2. Captures telemetry (`sys.flags.isolated`, `dont_write_bytecode`, actual rlimits, env keys).
      3. Pre-loads AST-approved `SAFE_STDLIB_IMPORTS` so stdlib internals initialize cleanly
         before child-side `builtins` lockdown (`open`, `eval`, `exec`, `compile`, `breakpoint`)
         and `builtins.__import__` allowlist wrapping take effect.
      4. Redirects `sys.stdout` to an in-memory buffer so candidate `print()` cannot spoof
         the result sentinel emitted on the saved real stdout handle.
      5. Executes candidate statements directly as native Python (ZERO `eval`/`exec`/`compile`!).
    """
    if entry_point is not None and not _SAFE_IDENT_RE.fullmatch(entry_point):
        raise ValueError(f"Unsafe entry_point identifier: {entry_point!r}")

    cpu_limit = max(1, int(math.ceil(timeout_sec)))
    future_lines, body_code = _extract_future_imports(code)

    serialized_tests: list[dict[str, Any]] = []
    for tc in tests:
        serialized_tests.append(
            {
                "test_id": tc.test_id,
                "args": _encode_wire_value(tc.args),
                "kwargs": _encode_wire_value(tc.kwargs),
                "stdin_text": tc.stdin_text,
                "category": tc.category,
            }
        )
    tests_json_literal = json.dumps(serialized_tests, ensure_ascii=True)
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
    blocked_builtins_literal = (
        repr(("open", "eval", "exec", "compile", "breakpoint"))
        if entry_point is None
        else repr(("open", "eval", "exec", "compile", "input", "breakpoint"))
    )
    sentinel_literal = repr(_RESULT_SENTINEL)

    header = "\n".join(future_lines) + ("\n" if future_lines else "")

    prologue = textwrap.dedent(
        f"""\
        import builtins as _sstar_builtins
        import copy as _sstar_copy
        import io as _sstar_io
        import json as _sstar_json
        import math as _sstar_math
        import os as _sstar_os
        import sys as _sstar_sys
        import time as _sstar_time
        import tokenize as _sstar_tokenize
        import traceback as _sstar_traceback

        try:
            import resource as _sstar_resource
        except Exception:
            _sstar_resource = None

        _sstar_limits_info = {{
            "isolated_mode": int(getattr(_sstar_sys.flags, "isolated", 0)),
            "dont_write_bytecode": int(getattr(_sstar_sys.flags, "dont_write_bytecode", 0)),
            "env_keys": sorted(_sstar_os.environ.keys()),
            "rlimit_cpu": None,
            "rlimit_fsize": None,
        }}
        if _sstar_resource is not None:
            _sstar_resource.setrlimit(_sstar_resource.RLIMIT_CPU, ({cpu_limit}, {cpu_limit}))
            _sstar_resource.setrlimit(_sstar_resource.RLIMIT_FSIZE, (0, 0))
            _sstar_limits_info["rlimit_cpu"] = list(_sstar_resource.getrlimit(_sstar_resource.RLIMIT_CPU))
            _sstar_limits_info["rlimit_fsize"] = list(_sstar_resource.getrlimit(_sstar_resource.RLIMIT_FSIZE))

        _sstar_real_stdout = _sstar_sys.stdout
        _sstar_real_stdin = _sstar_sys.stdin
        _sstar_real_import = _sstar_builtins.__import__
        _sstar_safe_roots = frozenset({safe_roots_literal})
        _sstar_forbidden_roots = frozenset({forbidden_roots_literal})

        for _sstar_mod_name in {preload_literal}:
            try:
                _sstar_real_import(_sstar_mod_name)
            except Exception:
                pass

        def _sstar_guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            _caller_mod = globals.get("__name__") if isinstance(globals, dict) else None
            _root = (name or "").split(".")[0]
            if _caller_mod is None or _caller_mod == "__main__":
                if level > 0 or _root in _sstar_forbidden_roots or _root not in _sstar_safe_roots:
                    raise ImportError("Module blocked by S* sandbox: " + str(name))
            return _sstar_real_import(name, globals, locals, fromlist, level)

        def _sstar_blocked_builtin(*_a, **_kw):
            raise PermissionError("Builtin blocked by S* sandbox")

        def _sstar_safe_format_exc(exc):
            try:
                return _sstar_traceback.format_exc()[:{_MAX_STDOUT_PREVIEW_CHARS}]
            except Exception:
                return (type(exc).__name__ + ": " + str(exc))[:{_MAX_STDOUT_PREVIEW_CHARS}]

        _sstar_builtins.__import__ = _sstar_guarded_import
        for _sstar_bname in {blocked_builtins_literal}:
            if hasattr(_sstar_builtins, _sstar_bname):
                setattr(_sstar_builtins, _sstar_bname, _sstar_blocked_builtin)

        del _sstar_os
        del _sstar_resource
        del _sstar_builtins
        del _sstar_tokenize
        _sstar_sys.stdout = _sstar_io.StringIO()
        """
    )

    codec_helpers = textwrap.dedent(
        f"""\
        def _sstar_encode(obj):
            if obj is None or isinstance(obj, (bool, int, str)):
                return obj
            if isinstance(obj, float):
                if _sstar_math.isnan(obj):
                    return {{"__sstar_t__": "float", "v": "NaN"}}
                if _sstar_math.isinf(obj):
                    return {{"__sstar_t__": "float", "v": "Inf" if obj > 0 else "-Inf"}}
                return obj
            if isinstance(obj, tuple):
                return {{"__sstar_t__": "tuple", "v": [_sstar_encode(x) for x in obj]}}
            if isinstance(obj, list):
                return [_sstar_encode(x) for x in obj]
            if isinstance(obj, (set, frozenset)):
                enc = [_sstar_encode(x) for x in obj]
                enc.sort(key=lambda x: _sstar_json.dumps(x, sort_keys=True, ensure_ascii=True))
                return {{"__sstar_t__": "set", "v": enc}}
            if isinstance(obj, dict):
                if all(isinstance(k, str) for k in obj.keys()) and "__sstar_t__" not in obj:
                    return {{k: _sstar_encode(v) for k, v in obj.items()}}
                return {{
                    "__sstar_t__": "dict_items",
                    "v": [[_sstar_encode(k), _sstar_encode(v)] for k, v in obj.items()],
                }}
            return {{"__sstar_t__": "repr", "v": repr(obj)}}

        def _sstar_decode(obj):
            if isinstance(obj, list):
                return [_sstar_decode(x) for x in obj]
            if isinstance(obj, dict):
                tag = obj.get("__sstar_t__")
                if tag == "float" and len(obj) == 2:
                    raw = obj.get("v")
                    if raw == "NaN":
                        return float("nan")
                    if raw == "Inf":
                        return float("inf")
                    if raw == "-Inf":
                        return float("-inf")
                elif tag == "tuple" and len(obj) == 2 and isinstance(obj.get("v"), list):
                    return tuple(_sstar_decode(x) for x in obj["v"])
                elif tag == "set" and len(obj) == 2 and isinstance(obj.get("v"), list):
                    return set(_sstar_decode(x) for x in obj["v"])
                elif tag == "dict_items" and len(obj) == 2 and isinstance(obj.get("v"), list):
                    out = {{}}
                    for pair in obj["v"]:
                        out[_sstar_decode(pair[0])] = _sstar_decode(pair[1])
                    return out
                return {{k: _sstar_decode(v) for k, v in obj.items()}}
            return obj

        _sstar_tests = _sstar_json.loads({tests_json_literal!r})
        _sstar_outcomes = []
        """
    )

    if entry_point is not None:
        candidate_section = (
            "_sstar_load_error = None\n"
            "_sstar_load_tb = None\n"
            "try:\n"
            + textwrap.indent(body_code.rstrip() + "\n", "    ")
            + "except BaseException as _sstar_exc:\n"
            + "    _sstar_load_error = type(_sstar_exc).__name__ + ': ' + str(_sstar_exc)\n"
            + "    _sstar_load_tb = _sstar_safe_format_exc(_sstar_exc)\n"
        )
        epilogue = textwrap.dedent(
            f"""\
            _sstar_target_fn = None
            if _sstar_load_error is None:
                try:
                    _sstar_target_fn = {entry_point}
                except NameError:
                    _sstar_load_error = "NameError: entry point '{entry_point}' not defined"
                    _sstar_load_tb = _sstar_load_error
            if _sstar_load_error is None and not callable(_sstar_target_fn):
                _sstar_load_error = "TypeError: entry point '{entry_point}' is not callable"
                _sstar_load_tb = _sstar_load_error

            for _sstar_tc in _sstar_tests:
                _sstar_t0 = _sstar_time.perf_counter()
                _sstar_buf = _sstar_io.StringIO()
                _sstar_sys.stdout = _sstar_buf
                if _sstar_load_error is not None:
                    _sstar_outcomes.append({{
                        "test_id": _sstar_tc["test_id"],
                        "ok": False,
                        "value": None,
                        "error_type": _sstar_load_error.split(":", 1)[0],
                        "error_message": _sstar_load_error,
                        "traceback": _sstar_load_tb,
                        "stdout": "",
                        "elapsed_ms": (_sstar_time.perf_counter() - _sstar_t0) * 1000.0,
                    }})
                    continue
                try:
                    _sstar_args = _sstar_copy.deepcopy(_sstar_decode(_sstar_tc["args"]))
                    _sstar_kwargs = _sstar_copy.deepcopy(_sstar_decode(_sstar_tc["kwargs"]))
                    _sstar_val = _sstar_target_fn(*_sstar_args, **_sstar_kwargs)
                    _sstar_enc = _sstar_encode(_sstar_val)
                    _sstar_raw_enc = _sstar_json.dumps(_sstar_enc, ensure_ascii=True)
                    if len(_sstar_raw_enc) > {_MAX_WIRE_VALUE_BYTES}:
                        raise MemoryError("Output exceeded sandbox wire size limit")
                    _sstar_outcomes.append({{
                        "test_id": _sstar_tc["test_id"],
                        "ok": True,
                        "value": _sstar_enc,
                        "error_type": None,
                        "error_message": None,
                        "traceback": None,
                        "stdout": _sstar_buf.getvalue()[:{_MAX_STDOUT_PREVIEW_CHARS}],
                        "elapsed_ms": (_sstar_time.perf_counter() - _sstar_t0) * 1000.0,
                    }})
                except BaseException as _sstar_exc:
                    _sstar_outcomes.append({{
                        "test_id": _sstar_tc["test_id"],
                        "ok": False,
                        "value": None,
                        "error_type": type(_sstar_exc).__name__,
                        "error_message": str(_sstar_exc),
                        "traceback": _sstar_safe_format_exc(_sstar_exc),
                        "stdout": _sstar_buf.getvalue()[:{_MAX_STDOUT_PREVIEW_CHARS}],
                        "elapsed_ms": (_sstar_time.perf_counter() - _sstar_t0) * 1000.0,
                    }})

            _sstar_payload = {{
                "sandbox_limits": _sstar_limits_info,
                "outcomes": _sstar_outcomes,
            }}
            _sstar_real_stdout.write({sentinel_literal} + _sstar_json.dumps(_sstar_payload, ensure_ascii=True) + "\\n")
            _sstar_real_stdout.flush()
            """
        )
    else:
        # Script stdin/stdout mode without eval/exec/compile
        candidate_section = (
            "def _sstar_script_entry():\n"
            + textwrap.indent(body_code.rstrip() + "\n", "    ")
        )
        epilogue = textwrap.dedent(
            f"""\
            for _sstar_tc in _sstar_tests:
                _sstar_t0 = _sstar_time.perf_counter()
                _sstar_buf = _sstar_io.StringIO()
                _sstar_sys.stdout = _sstar_buf
                _sstar_sys.stdin = _sstar_io.StringIO(_sstar_tc.get("stdin_text") or "")
                try:
                    _sstar_script_entry()
                    _sstar_out_str = _sstar_buf.getvalue()[:{_MAX_STDOUT_PREVIEW_CHARS}]
                    _sstar_outcomes.append({{
                        "test_id": _sstar_tc["test_id"],
                        "ok": True,
                        "value": _sstar_out_str,
                        "error_type": None,
                        "error_message": None,
                        "traceback": None,
                        "stdout": _sstar_out_str,
                        "elapsed_ms": (_sstar_time.perf_counter() - _sstar_t0) * 1000.0,
                    }})
                except BaseException as _sstar_exc:
                    _sstar_outcomes.append({{
                        "test_id": _sstar_tc["test_id"],
                        "ok": False,
                        "value": None,
                        "error_type": type(_sstar_exc).__name__,
                        "error_message": str(_sstar_exc),
                        "traceback": _sstar_safe_format_exc(_sstar_exc),
                        "stdout": _sstar_buf.getvalue()[:{_MAX_STDOUT_PREVIEW_CHARS}],
                        "elapsed_ms": (_sstar_time.perf_counter() - _sstar_t0) * 1000.0,
                    }})

            _sstar_payload = {{
                "sandbox_limits": _sstar_limits_info,
                "outcomes": _sstar_outcomes,
            }}
            _sstar_real_stdout.write({sentinel_literal} + _sstar_json.dumps(_sstar_payload, ensure_ascii=True) + "\\n")
            _sstar_real_stdout.flush()
            """
        )

    return "\n".join([header, prologue, candidate_section, codec_helpers, epilogue])


def _execute_sandbox_batch(
    code: str,
    tests: Sequence[TestCase],
    *,
    entry_point: str | None,
    timeout_sec: float,
    python_executable: str,
    approved_imports: Sequence[str] = (),
) -> tuple[list[TestCaseResult], dict[str, Any], bool, str]:
    """Run one isolated `python3 -I -B -` subprocess for a batch of TestCases."""
    child_script = _build_sandbox_child_script(
        code,
        tests,
        entry_point=entry_point,
        timeout_sec=timeout_sec,
        approved_imports=approved_imports,
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [python_executable, "-I", "-B", "-"],
            input=child_script,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=_build_stripped_env(),
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timed_out_results = [
            TestCaseResult(
                test_id=tc.test_id,
                status="timeout",
                passed=False,
                actual=None,
                expected=tc.expected if tc.has_expected else None,
                has_expected=tc.has_expected,
                error_type="TimeoutExpired",
                error_message=f"Execution timed out after {timeout_sec:.2f}s",
                traceback_text=f"TimeoutExpired: subprocess exceeded {timeout_sec:.2f}s wall limit",
                elapsed_ms=elapsed_ms,
                category=tc.category,
            )
            for tc in tests
        ]
        return (
            timed_out_results,
            {
                "isolated_mode": 1,
                "dont_write_bytecode": 1,
                "rlimit_cpu": [max(1, int(math.ceil(timeout_sec))), max(1, int(math.ceil(timeout_sec)))],
                "rlimit_fsize": [0, 0],
                "timed_out": True,
            },
            True,
            f"TimeoutExpired after {timeout_sec:.2f}s",
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed_payload: dict[str, Any] | None = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_RESULT_SENTINEL):
            raw_json = line[len(_RESULT_SENTINEL) :]
            try:
                parsed_payload = json.loads(raw_json)
                break
            except json.JSONDecodeError:
                parsed_payload = None

    stderr_preview = (proc.stderr or "")[:_MAX_STDOUT_PREVIEW_CHARS]

    if parsed_payload is None:
        # Process terminated by signal (e.g., SIGXCPU / SIGXFSZ / SIGKILL) or fatal crash
        sig_note = f"Subprocess exited with code {proc.returncode}"
        is_cpu_timeout = proc.returncode in (-24, 152)  # SIGXCPU
        status = "timeout" if is_cpu_timeout else "error"
        err_type = "CPULimitExceeded" if is_cpu_timeout else "SubprocessCrash"
        crash_results = [
            TestCaseResult(
                test_id=tc.test_id,
                status=status,
                passed=False,
                actual=None,
                expected=tc.expected if tc.has_expected else None,
                has_expected=tc.has_expected,
                error_type=err_type,
                error_message=f"{sig_note}: {stderr_preview.strip()}" if stderr_preview.strip() else sig_note,
                traceback_text=stderr_preview or sig_note,
                elapsed_ms=elapsed_ms,
                category=tc.category,
            )
            for tc in tests
        ]
        return (
            crash_results,
            {
                "isolated_mode": 1,
                "dont_write_bytecode": 1,
                "rlimit_cpu": [max(1, int(math.ceil(timeout_sec))), max(1, int(math.ceil(timeout_sec)))],
                "rlimit_fsize": [0, 0],
                "returncode": proc.returncode,
            },
            is_cpu_timeout,
            stderr_preview,
        )

    limits_info = dict(parsed_payload.get("sandbox_limits", {}))
    limits_info["returncode"] = proc.returncode
    outcomes_by_id = {
        str(item["test_id"]): item for item in parsed_payload.get("outcomes", [])
    }

    results: list[TestCaseResult] = []
    for tc in tests:
        outcome = outcomes_by_id.get(tc.test_id)
        if outcome is None:
            results.append(
                TestCaseResult(
                    test_id=tc.test_id,
                    status="error",
                    passed=False,
                    actual=None,
                    expected=tc.expected if tc.has_expected else None,
                    has_expected=tc.has_expected,
                    error_type="MissingOutcome",
                    error_message="Sandbox did not return an outcome for test case",
                    elapsed_ms=elapsed_ms,
                    category=tc.category,
                )
            )
            continue

        if not outcome.get("ok"):
            results.append(
                TestCaseResult(
                    test_id=tc.test_id,
                    status="error",
                    passed=False,
                    actual=None,
                    expected=tc.expected if tc.has_expected else None,
                    has_expected=tc.has_expected,
                    error_type=outcome.get("error_type"),
                    error_message=outcome.get("error_message"),
                    traceback_text=outcome.get("traceback"),
                    stdout_preview=str(outcome.get("stdout", "")),
                    elapsed_ms=float(outcome.get("elapsed_ms", 0.0)),
                    category=tc.category,
                )
            )
            continue

        actual_val = _decode_wire_value(outcome.get("value"))
        if tc.has_expected:
            expected_val = tc.expected_stdout if entry_point is None else tc.expected
            matched = _values_equal(
                actual_val,
                expected_val,
                rel_tol=tc.float_rel_tol,
                abs_tol=tc.float_abs_tol,
                unordered=tc.unordered,
            )
            err_msg = (
                None
                if matched
                else f"AssertionError: expected {expected_val!r}, got {actual_val!r}"
            )
            results.append(
                TestCaseResult(
                    test_id=tc.test_id,
                    status="passed" if matched else "failed",
                    passed=matched,
                    actual=actual_val,
                    expected=expected_val,
                    has_expected=True,
                    error_type=None if matched else "AssertionError",
                    error_message=err_msg,
                    traceback_text=err_msg,
                    stdout_preview=str(outcome.get("stdout", "")),
                    elapsed_ms=float(outcome.get("elapsed_ms", 0.0)),
                    category=tc.category,
                )
            )
        else:
            results.append(
                TestCaseResult(
                    test_id=tc.test_id,
                    status="probed",
                    passed=True,
                    actual=actual_val,
                    expected=None,
                    has_expected=False,
                    stdout_preview=str(outcome.get("stdout", "")),
                    elapsed_ms=float(outcome.get("elapsed_ms", 0.0)),
                    category=tc.category,
                )
            )

    return results, limits_info, False, stderr_preview


def run_candidate_on_tests(
    code: str,
    tests: Sequence[TestCase | Mapping[str, Any]],
    *,
    entry_point: str | None = None,
    candidate_id: str = "cand_00",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_workers: int = DEFAULT_MAX_WORKERS,
    per_test_isolation: bool = False,
    python_executable: str | None = None,
) -> CandidateExecutionReport:
    """Execute one candidate Python function/script on `tests` in isolated sandboxes.

    Enforces:
      - Parent-side AST security audit (zero eval/exec, strict import/dunder blocklist).
      - Isolated `python3 -I -B -` subprocess (`shell=False`, `RLIMIT_CPU`, `RLIMIT_FSIZE=0`,
        stripped `env`, strict timeout).
      - Optional parallel per-test isolation using `concurrent.futures.ThreadPoolExecutor`.
    """
    t0 = time.perf_counter()
    worker_thread = threading.current_thread().name
    norm_tests = [_normalize_test_case(tc, idx) for idx, tc in enumerate(tests)]
    audit = audit_candidate_ast(code, allow_stdin_input=(entry_point is None))

    total_labeled = sum(1 for tc in norm_tests if tc.has_expected)
    probed_count = len(norm_tests) - total_labeled

    if not audit.syntax_valid:
        res_list = [
            TestCaseResult(
                test_id=tc.test_id,
                status="syntax_error",
                passed=False,
                expected=tc.expected if tc.has_expected else None,
                has_expected=tc.has_expected,
                error_type="SyntaxError",
                error_message=audit.syntax_error,
                traceback_text=audit.syntax_error,
                category=tc.category,
            )
            for tc in norm_tests
        ]
        return CandidateExecutionReport(
            candidate_id=candidate_id,
            entry_point=entry_point,
            status="syntax_error",
            passed_count=0,
            total_labeled=total_labeled,
            probed_count=probed_count,
            crash_count=len(norm_tests),
            pass_rate=0.0,
            timed_out=False,
            blocked_by_ast=True,
            ast_audit=audit,
            results=res_list,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            sandbox_limits={"blocked_before_spawn": True},
            worker_thread=worker_thread,
        )

    if not audit.safe:
        viol_str = ", ".join(audit.violations)
        res_list = [
            TestCaseResult(
                test_id=tc.test_id,
                status="security_violation",
                passed=False,
                expected=tc.expected if tc.has_expected else None,
                has_expected=tc.has_expected,
                error_type="SandboxSecurityViolation",
                error_message=f"AST security blocklist triggered: {viol_str}",
                traceback_text=f"SandboxSecurityViolation: {viol_str}",
                category=tc.category,
            )
            for tc in norm_tests
        ]
        return CandidateExecutionReport(
            candidate_id=candidate_id,
            entry_point=entry_point,
            status="security_violation",
            passed_count=0,
            total_labeled=total_labeled,
            probed_count=probed_count,
            crash_count=len(norm_tests),
            pass_rate=0.0,
            timed_out=False,
            blocked_by_ast=True,
            ast_audit=audit,
            results=res_list,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            sandbox_limits={"blocked_before_spawn": True, "violations": list(audit.violations)},
            worker_thread=worker_thread,
        )

    if not norm_tests:
        return CandidateExecutionReport(
            candidate_id=candidate_id,
            entry_point=entry_point,
            status="ok",
            passed_count=0,
            total_labeled=0,
            probed_count=0,
            crash_count=0,
            pass_rate=1.0,
            timed_out=False,
            blocked_by_ast=False,
            ast_audit=audit,
            results=[],
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            sandbox_limits={},
            worker_thread=worker_thread,
        )

    py_exe = python_executable or sys.executable
    all_results: list[TestCaseResult] = []
    limits_info: dict[str, Any] = {}
    any_timeout = False
    stderr_parts: list[str] = []

    if per_test_isolation and len(norm_tests) > 1:
        workers = max(1, min(int(max_workers), len(norm_tests)))
        indexed_results: dict[int, TestCaseResult] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="sstar_test"
        ) as pool:
            fut_map = {
                pool.submit(
                    _execute_sandbox_batch,
                    code,
                    [tc],
                    entry_point=entry_point,
                    timeout_sec=timeout_sec,
                    python_executable=py_exe,
                    approved_imports=audit.imports_found,
                ): idx
                for idx, tc in enumerate(norm_tests)
            }
            for fut in concurrent.futures.as_completed(fut_map):
                idx = fut_map[fut]
                batch_res, batch_lim, batch_to, batch_err = fut.result()
                indexed_results[idx] = batch_res[0]
                if not limits_info and batch_lim:
                    limits_info = batch_lim
                any_timeout = any_timeout or batch_to
                if batch_err:
                    stderr_parts.append(batch_err)
        all_results = [indexed_results[i] for i in range(len(norm_tests))]
    else:
        batch_res, batch_lim, batch_to, batch_err = _execute_sandbox_batch(
            code,
            norm_tests,
            entry_point=entry_point,
            timeout_sec=timeout_sec,
            python_executable=py_exe,
            approved_imports=audit.imports_found,
        )
        all_results = batch_res
        limits_info = batch_lim
        any_timeout = batch_to
        if batch_err:
            stderr_parts.append(batch_err)

    passed_labeled = sum(1 for r in all_results if r.has_expected and r.passed)
    crash_count = sum(1 for r in all_results if r.status in ("error", "timeout"))
    if total_labeled > 0:
        pass_rate = passed_labeled / total_labeled
    else:
        pass_rate = (len(all_results) - crash_count) / len(all_results)

    if any_timeout:
        overall_status = "timeout"
    elif crash_count > 0 and passed_labeled == 0:
        overall_status = "runtime_error"
    elif total_labeled > 0 and passed_labeled == total_labeled and crash_count == 0:
        overall_status = "ok"
    elif total_labeled == 0 and crash_count == 0:
        overall_status = "ok"
    else:
        overall_status = "failed"

    return CandidateExecutionReport(
        candidate_id=candidate_id,
        entry_point=entry_point,
        status=overall_status,
        passed_count=passed_labeled,
        total_labeled=total_labeled,
        probed_count=probed_count,
        crash_count=crash_count,
        pass_rate=pass_rate,
        timed_out=any_timeout,
        blocked_by_ast=False,
        ast_audit=audit,
        results=all_results,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        sandbox_limits=limits_info,
        worker_thread=worker_thread,
        stderr_preview="\n".join(stderr_parts)[:_MAX_STDOUT_PREVIEW_CHARS],
    )


def run_candidates_in_parallel(
    candidates: Sequence[CandidateSpec | Mapping[str, Any] | str],
    tests: Sequence[TestCase | Mapping[str, Any]],
    *,
    entry_point: str | None = None,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_workers: int = DEFAULT_MAX_WORKERS,
    per_test_isolation: bool = False,
    python_executable: str | None = None,
) -> list[CandidateExecutionReport]:
    """Execute multiple candidates in parallel across isolated sandboxes via ThreadPoolExecutor."""
    norm_cands = [_normalize_candidate(c, i) for i, c in enumerate(candidates)]
    if not norm_cands:
        return []
    workers = max(1, min(int(max_workers), len(norm_cands)))
    reports_by_idx: dict[int, CandidateExecutionReport] = {}

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="sstar_cand"
    ) as pool:
        fut_to_idx = {
            pool.submit(
                run_candidate_on_tests,
                cand.code,
                tests,
                entry_point=entry_point,
                candidate_id=cand.candidate_id,
                timeout_sec=timeout_sec,
                max_workers=1 if not per_test_isolation else max(1, workers // len(norm_cands)),
                per_test_isolation=per_test_isolation,
                python_executable=python_executable,
            ): idx
            for idx, cand in enumerate(norm_cands)
        }
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            reports_by_idx[idx] = fut.result()

    return [reports_by_idx[i] for i in range(len(norm_cands))]


# ---------------------------------------------------------------------------
# Component 2: CodeRM Difficulty-Conditioned Dynamic Unit-Test Scaler
# ---------------------------------------------------------------------------

_HIGH_COMPLEXITY_MARKERS: tuple[tuple[str, float], ...] = (
    (r"\bolympiad\b|\bicpc\b|\bcodeforces\b|\bgrandmaster\b", 2.0),
    (r"\bdynamic programming\b|\b(?:2d|bitmask|interval|tree)\s+dp\b|\bmemoiz", 1.5),
    (r"\bsegment tree\b|\bfenwick\b|\bbinary indexed tree\b|\bpersistent\b", 2.0),
    (r"\bshortest path\b|\bdijkstra\b|\bbellman\b|\bfloyd\b|\btopological\b|\bstrongly connected\b", 1.5),
    (r"\bmax[- ]?flow\b|\bmin[- ]?cut\b|\bbipartite\b|\bmatching\b", 1.8),
    (r"\bbacktrack|\bbranch and bound\b|\bnp-hard\b|\bhamiltonian\b", 1.5),
    (r"\bmonotonic (?:stack|queue|deque)\b|\bsliding window\b|\btwo pointers\b", 1.2),
    (r"\bconvex hull\b|\bsweep line\b|\bcomputational geometry\b", 1.8),
    (r"\bmodulo\b|\b10\^9\s*\+\s*7\b|\b10\*\*9\s*\+\s*7\b|\bmodular inverse\b", 1.3),
    (r"\bternary search\b|\bbinary search on answer\b|\bo\(n\s*log\s*n\)|\bo\(log\s*n\)", 1.1),
    (r"\btrie\b|\bsuffix (?:array|automaton|tree)\b|\bkmp\b|\bz-algorithm\b|\bmanacher\b", 1.8),
    (r"\bunion[- ]find\b|\bdisjoint set\b|\bmst\b|\bkruskal\b", 1.3),
    (r"\bcombinatoric|\binclusion[- ]exclusion\b|\bnumber theory\b|\bprime\b", 1.4),
)

_EDGE_CASE_MARKERS: tuple[tuple[str, float], ...] = (
    (r"\bempty\b|\bzero[- ]length\b", 0.7),
    (r"\bsingleton\b|\bsingle element\b|\blength 1\b", 0.6),
    (r"\bnegative\b|\ball[- ]negative\b|\bsigned\b", 0.7),
    (r"\boverflow\b|\b64[- ]bit\b|\b32[- ]bit\b|\b10\^(?:[5-9]|1[0-8])\b|\b10\*\*(?:[5-9]|1[0-8])\b|\blarge\b", 0.8),
    (r"\bduplicate|\brepeated\b|\bdistinct\b", 0.7),
    (r"\bboundary\b|\bcorner case|\bedge case|\bdegenerate\b", 0.7),
    (r"\binterval|\boverlap|\btouching\b|\binclusive\b|\bexclusive\b", 0.8),
    (r"\bcycle|\bdisconnected\b|\bself[- ]loop\b|\bmultiple edges\b", 1.0),
    (r"\btie[- ]break|\blexicograph|\bstrictly\b|\bnon-decreasing\b", 0.8),
    (r"\bcontiguous\b|\bsubarray\b|\bsubsequence\b|\bcircular\b|\bwrap[- ]around\b", 0.8),
    (r"\bprecision\b|\bfloating[- ]point\b|\bepsilon\b|\brounding\b", 0.8),
    (r"\bpalindrome\b|\bwhitespace\b|\bunicode\b|\bleading zero", 0.7),
)


def _compute_ast_cyclomatic_complexity(code: str) -> tuple[int, int]:
    """Compute (cyclomatic_complexity, max_nesting_depth) for a Python source string."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 1, 0

    cc = 1
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.With,
                ast.AsyncWith,
                ast.ExceptHandler,
                ast.IfExp,
            ),
        ):
            cc += 1
        elif isinstance(node, ast.BoolOp):
            cc += max(0, len(node.values) - 1)
        elif isinstance(node, ast.comprehension):
            cc += 1 + len(node.ifs)
        elif hasattr(ast, "match_case") and isinstance(node, ast.match_case):
            cc += 1

    # Compute maximum control-flow nesting depth
    def _depth(node: ast.AST, cur: int) -> int:
        is_branch = isinstance(
            node,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith),
        )
        nxt = cur + 1 if is_branch else cur
        best = nxt
        for child in ast.iter_child_nodes(node):
            d = _depth(child, nxt)
            if d > best:
                best = d
        return best

    max_depth = _depth(tree, 0)
    return cc, max_depth


def estimate_problem_complexity(
    problem_spec: str,
    *,
    candidate_codes: Sequence[str] | None = None,
    reference_code: str | None = None,
    prior_pass_rates: Sequence[float] | None = None,
) -> CodeRMComplexityReport:
    """Score coding problem complexity for CodeRM difficulty-conditioned unit-test scaling."""
    spec_text = (problem_spec or "").strip()
    spec_lower = spec_text.lower()

    # 1. Edge-case & algorithmic complexity markers
    matched_markers: list[str] = []
    marker_weight_sum = 0.0
    for pattern, weight in _HIGH_COMPLEXITY_MARKERS + _EDGE_CASE_MARKERS:
        m = re.search(pattern, spec_lower)
        if m:
            matched_markers.append(m.group(0).strip())
            marker_weight_sum += weight
    # Smooth saturating score: 0 -> 0.0, 3.0 -> ~0.37, 6.5 -> ~0.63, 14.0 -> ~0.88
    edge_case_score = 1.0 - math.exp(-marker_weight_sum / 6.5)

    # 2. AST cyclomatic/branching estimate
    codes_to_inspect: list[str] = []
    if candidate_codes:
        codes_to_inspect.extend(c for c in candidate_codes if isinstance(c, str) and c.strip())
    if reference_code and reference_code.strip():
        codes_to_inspect.append(reference_code)

    ccs: list[int] = []
    depths: list[int] = []
    for src in codes_to_inspect:
        cc, depth = _compute_ast_cyclomatic_complexity(src)
        ccs.append(cc)
        depths.append(depth)

    if ccs:
        cc_median = float(statistics.median(ccs))
        cc_max = int(max(ccs))
        depth_max = int(max(depths))
        # Normalize: CC=1..2 -> ~0.0..0.10, CC=5 -> ~0.35, CC=10 -> ~0.68, CC>=15 -> ~1.0
        raw_ast = (cc_median - 1.0) / 14.0 + 0.05 * max(0, depth_max - 1) + 0.03 * max(0, cc_max - cc_median)
        ast_branch_score = max(0.0, min(1.0, raw_ast))
    else:
        cc_median = 0.0
        cc_max = 0
        # Estimate expected branching from algorithmic markers when no code is provided yet
        ast_branch_score = max(0.0, min(1.0, edge_case_score * 0.95))

    # 3. Spec length & constraint density
    words = re.findall(r"\S+", spec_text)
    word_count = len(words)
    constraint_hits = len(
        re.findall(
            r"<=|>=|\bconstraint|\bmust\b|\bguarantee|\breturn\b|\b10\^|\b10\*\*|\bo\(",
            spec_lower,
        )
    )
    len_component = min(1.0, word_count / 110.0)
    constraint_component = min(1.0, constraint_hits / 8.0)
    spec_length_score = min(1.0, 0.65 * len_component + 0.35 * constraint_component)

    # 4. Prior pass variance / candidate disagreement
    prior_variance_score: float | None = None
    if prior_pass_rates is not None and len(prior_pass_rates) >= 2:
        clamped = [max(0.0, min(1.0, float(r))) for r in prior_pass_rates]
        mean_r = sum(clamped) / len(clamped)
        var_r = sum((r - mean_r) ** 2 for r in clamped) / len(clamped)
        norm_var = min(1.0, var_r / 0.25)  # max variance on [0,1] is 0.25
        difficulty_gap = 1.0 - mean_r
        prior_variance_score = min(1.0, 0.65 * norm_var + 0.35 * difficulty_gap)
        complexity_score = (
            0.35 * ast_branch_score
            + 0.30 * edge_case_score
            + 0.15 * spec_length_score
            + 0.20 * prior_variance_score
        )
    else:
        complexity_score = (
            0.42 * ast_branch_score
            + 0.38 * edge_case_score
            + 0.20 * spec_length_score
        )

    complexity_score = max(0.0, min(1.0, complexity_score))

    if complexity_score < 0.26:
        tier = "easy"
    elif complexity_score < 0.50:
        tier = "medium"
    elif complexity_score < 0.78:
        tier = "hard"
    else:
        tier = "olympiad"

    return CodeRMComplexityReport(
        difficulty_tier=tier,
        complexity_score=complexity_score,
        unit_test_budget=CODERM_TIER_BUDGETS[tier],
        ast_branch_score=ast_branch_score,
        edge_case_score=edge_case_score,
        spec_length_score=spec_length_score,
        prior_variance_score=prior_variance_score,
        cyclomatic_median=cc_median,
        cyclomatic_max=cc_max,
        matched_markers=tuple(sorted(set(matched_markers))),
        spec_word_count=word_count,
    )


def _infer_value_type_tag(val: Any) -> str:
    """Infer a concise type tag from a concrete Python example value."""
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        if not val:
            return "list[int]"
        first = val[0]
        if isinstance(first, list):
            if first and len(first) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in first):
                return "intervals"
            if first and isinstance(first[0], (int, float)):
                return "matrix[int]"
            return "list[list[int]]"
        if isinstance(first, tuple) and len(first) == 2 and all(isinstance(x, int) for x in first):
            return "intervals_tuple"
        if isinstance(first, str):
            return "list[str]"
        if isinstance(first, float):
            return "list[float]"
        if isinstance(first, int) and not isinstance(first, bool):
            return "list[int]"
        return "list[int]"
    if isinstance(val, dict):
        return "dict[str,int]"
    return "int"


def _infer_param_types_from_ast(code: str, entry_point: str | None) -> list[str]:
    """Infer parameter type tags from function annotations and naming conventions."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if entry_point is None or node.name == entry_point:
                target_fn = node
                break
    if target_fn is None:
        return []

    types: list[str] = []
    for arg in target_fn.args.args:
        ann_str = ast.unparse(arg.annotation).lower() if arg.annotation is not None else ""
        name = arg.arg.lower()
        if "list[list[int]]" in ann_str or "intervals" in name or "ranges" in name:
            types.append("intervals" if ("interval" in name or "range" in name) else "matrix[int]")
        elif "list[tuple[int, int]]" in ann_str:
            types.append("intervals_tuple")
        elif "list[str]" in ann_str or "sequence[str]" in ann_str or name in ("words", "strs", "strings", "tokens"):
            types.append("list[str]")
        elif "list[float]" in ann_str or "sequence[float]" in ann_str or name in ("weights", "probs", "scores"):
            types.append("list[float]")
        elif "list[" in ann_str or "sequence[" in ann_str or name in ("nums", "arr", "array", "values", "items", "xs", "heights", "prices"):
            types.append("list[int]")
        elif "str" in ann_str or name in ("s", "text", "word", "pattern", "expr", "string"):
            types.append("str")
        elif "float" in ann_str or name in ("x", "eps", "tol", "rate", "alpha"):
            types.append("float")
        elif "bool" in ann_str or name.startswith("is_") or name.startswith("allow_"):
            types.append("bool")
        elif "dict" in ann_str or name in ("graph", "adj", "mapping", "counts"):
            types.append("dict[str,int]")
        elif "int" in ann_str or name in ("n", "k", "m", "target", "limit", "cap", "capacity", "mod", "a", "b"):
            types.append("int")
        else:
            types.append("list[int]" if len(target_fn.args.args) == 1 else "int")
    return types


def infer_input_param_types(
    *,
    public_tests: Sequence[TestCase] | None = None,
    candidate_codes: Sequence[str] | None = None,
    reference_code: str | None = None,
    entry_point: str | None = None,
    input_schema: Sequence[str] | None = None,
) -> list[str]:
    """Infer positional argument types from explicit schema, public tests, or AST."""
    if input_schema:
        return [str(t).strip().lower() for t in input_schema]

    if public_tests:
        for tc in public_tests:
            if tc.args:
                return [_infer_value_type_tag(v) for v in tc.args]

    if reference_code:
        inferred = _infer_param_types_from_ast(reference_code, entry_point)
        if inferred:
            return inferred

    if candidate_codes:
        for code in candidate_codes:
            inferred = _infer_param_types_from_ast(code, entry_point)
            if inferred:
                return inferred

    return ["list[int]"]


def _generate_single_type_samples(
    type_tag: str,
    category: str,
    rng: random.Random,
    variant_idx: int,
) -> Any:
    """Generate one deterministic edge-case value for `type_tag` and `category`."""
    t = type_tag.lower()
    if t == "list[int]":
        if category == "empty":
            return []
        if category == "singleton":
            pool = [[0], [1], [-1], [-7], [42], [-10**9]]
            return copy.deepcopy(pool[variant_idx % len(pool)])
        if category == "negative":
            presets = [
                [-5, -2, -9, -1],
                [-10, -3, -20],
                [-1, -1, -1],
                [-100, -50, -25, -75],
                [-8, -4, -12, -2, -6],
            ]
            if variant_idx < len(presets):
                return list(presets[variant_idx])
            n = rng.randint(3, 10)
            return [-rng.randint(1, 500) for _ in range(n)]
        if category == "boundary":
            presets = [
                [0, 0, 0],
                [0, -1, 0],
                [-1, 0, -1],
                [1, -2, 1],
                [-2, 1, -2],
                [0, 1, -1, 0],
            ]
            if variant_idx < len(presets):
                return list(presets[variant_idx])
            n = rng.randint(2, 8)
            return [rng.choice([-1, 0, 1]) for _ in range(n)]
        if category == "duplicates":
            presets = [
                [5, 5, 5, 5],
                [-3, -3, -3, -3],
                [2, -2, 2, -2, 2],
                [1, 1, 2, 2, 1, 1],
            ]
            if variant_idx < len(presets):
                return list(presets[variant_idx])
            val = rng.randint(-20, 20)
            return [val] * rng.randint(3, 8)
        if category == "sorted_reverse":
            presets = [
                [1, 2, 3, 4, 5, 6],
                [6, 5, 4, 3, 2, 1],
                [-10, -5, -2, -1],
                [-1, -2, -5, -10],
                [-5, -2, 0, 3, 7],
                [7, 3, 0, -2, -5],
            ]
            if variant_idx < len(presets):
                return list(presets[variant_idx])
            n = rng.randint(5, 12)
            arr = sorted(rng.randint(-50, 50) for _ in range(n))
            return arr if variant_idx % 2 == 0 else list(reversed(arr))
        # overflow_large
        presets = [
            [-10**9, -2 * 10**9, -15 * 10**8],
            [2**31 - 1, 2**31 - 1],
            [-(2**31), -(2**31) + 5, -(2**31) - 10],
            [10**12, -10**11, 10**12],
            [-10**12, -10**12 - 1],
        ]
        if variant_idx < len(presets):
            return list(presets[variant_idx])
        n = rng.randint(24, 64)
        scale = 10**9 if variant_idx % 2 == 0 else 10**6
        return [rng.randint(-scale, scale) for _ in range(n)]

    if t in ("intervals", "intervals_tuple"):
        mk = (lambda a, b: (a, b)) if t == "intervals_tuple" else (lambda a, b: [a, b])
        if category == "empty":
            return []
        if category == "singleton":
            pool = [[mk(0, 0)], [mk(1, 5)], [mk(-10, -2)]]
            return pool[variant_idx % len(pool)]
        if category == "negative":
            presets = [
                [mk(-10, -5), mk(-6, -1)],
                [mk(-20, -15), mk(-10, -5)],
                [mk(-5, 0), mk(-2, 3)],
            ]
            if variant_idx < len(presets):
                return presets[variant_idx]
            base = -rng.randint(50, 200)
            return [mk(base + i * 3, base + i * 3 + rng.randint(1, 6)) for i in range(4)]
        if category == "boundary":
            presets = [
                [mk(1, 3), mk(3, 5)],  # touching endpoints
                [mk(1, 10), mk(2, 5)],  # nested containment
                [mk(0, 0), mk(0, 0)],
                [mk(1, 2), mk(2, 3), mk(3, 4)],
            ]
            if variant_idx < len(presets):
                return presets[variant_idx]
            return [mk(i, i + 1) for i in range(5)]
        if category == "duplicates":
            presets = [
                [mk(1, 4), mk(1, 4), mk(1, 4)],
                [mk(2, 6), mk(2, 6), mk(7, 9), mk(7, 9)],
            ]
            if variant_idx < len(presets):
                return presets[variant_idx]
            a = rng.randint(-10, 10)
            return [mk(a, a + 4)] * 4
        if category == "sorted_reverse":
            presets = [
                [mk(10, 12), mk(5, 8), mk(1, 3)],
                [mk(8, 10), mk(1, 4), mk(3, 9)],
                [mk(1, 2), mk(4, 5), mk(7, 8)],
            ]
            if variant_idx < len(presets):
                return presets[variant_idx]
            pts = [mk(i * 4, i * 4 + rng.randint(1, 6)) for i in range(6)]
            rng.shuffle(pts)
            return pts
        # overflow_large
        presets = [
            [mk(-10**9, 0), mk(0, 10**9)],
            [mk(10**9, 2 * 10**9), mk(15 * 10**8, 3 * 10**9)],
            [mk(-(2**31), -(2**30)), mk(-(2**30) - 5, 2**31 - 1)],
        ]
        if variant_idx < len(presets):
            return presets[variant_idx]
        return [mk(i * 10**6, i * 10**6 + 10**6 + 5) for i in range(12)]

    if t == "str":
        if category == "empty":
            return ""
        if category == "singleton":
            pool = ["a", " ", "0", "Z", "!"]
            return pool[variant_idx % len(pool)]
        if category == "negative":
            pool = ["-1", "-0", "--", "-999"]
            return pool[variant_idx % len(pool)]
        if category == "boundary":
            pool = [" ", "  a  ", "ab", "ba", "a b c", "\t\n"]
            return pool[variant_idx % len(pool)]
        if category == "duplicates":
            pool = ["aaaa", "ababab", "zzzzzz", "aabbcc"]
            return pool[variant_idx % len(pool)]
        if category == "sorted_reverse":
            pool = ["abcdefg", "gfedcba", "abccba", "zyxwvut"]
            return pool[variant_idx % len(pool)]
        # overflow_large
        alpha = "abcdefghijklmnopqrstuvwxyz"
        n = 64 + (variant_idx % 4) * 32
        return "".join(rng.choice(alpha) for _ in range(n))

    if t == "list[str]":
        if category == "empty":
            return []
        if category == "singleton":
            return [""] if variant_idx % 2 == 0 else ["a"]
        if category == "negative":
            return ["-1", "-2", "-10"]
        if category == "boundary":
            return ["", " ", "a", ""]
        if category == "duplicates":
            return ["dup", "dup", "dup"]
        if category == "sorted_reverse":
            return ["a", "b", "c", "d"] if variant_idx % 2 == 0 else ["d", "c", "b", "a"]
        return [f"s{i}" for i in range(32)]

    if t == "list[float]":
        if category == "empty":
            return []
        if category == "singleton":
            return [0.0] if variant_idx % 2 == 0 else [-1.5]
        if category == "negative":
            return [-5.5, -2.25, -9.75, -0.5]
        if category == "boundary":
            return [0.0, -0.0, 1e-9, -1e-9]
        if category == "duplicates":
            return [2.5, 2.5, 2.5]
        if category == "sorted_reverse":
            return [1.0, 2.0, 3.0, 4.0] if variant_idx % 2 == 0 else [4.0, 3.0, 2.0, 1.0]
        return [-1e9, -2e9, 1e12]

    if t == "matrix[int]" or t == "list[list[int]]":
        if category == "empty":
            return []
        if category == "singleton":
            return [[0]] if variant_idx % 2 == 0 else [[-5]]
        if category == "negative":
            return [[-1, -2], [-3, -4]]
        if category == "boundary":
            return [[0, 0], [0, 0]]
        if category == "duplicates":
            return [[3, 3], [3, 3]]
        if category == "sorted_reverse":
            return [[1, 2, 3], [4, 5, 6]] if variant_idx % 2 == 0 else [[6, 5, 4], [3, 2, 1]]
        return [[10**9, -10**9], [-10**9, 10**9]]

    if t == "int":
        if category == "empty":
            return 0
        if category == "singleton":
            pool = [1, -1, 0, 2]
            return pool[variant_idx % len(pool)]
        if category == "negative":
            pool = [-1, -5, -100, -999]
            return pool[variant_idx % len(pool)]
        if category == "boundary":
            pool = [0, 1, -1, 2, 3, 7]
            return pool[variant_idx % len(pool)]
        if category == "duplicates":
            return 4 + (variant_idx % 5)
        if category == "sorted_reverse":
            return 10 if variant_idx % 2 == 0 else -10
        pool = [2**31 - 1, -(2**31), 10**9, -10**9, 10**12]
        return pool[variant_idx % len(pool)]

    if t == "float":
        if category == "empty":
            return 0.0
        if category == "singleton":
            return 1.0
        if category == "negative":
            return -3.5
        if category == "boundary":
            return 1e-12
        if category == "duplicates":
            return 2.0
        if category == "sorted_reverse":
            return 10.5 if variant_idx % 2 == 0 else -10.5
        return 1e12

    if t == "bool":
        return bool(variant_idx % 2 == 0)

    if t == "dict[str,int]":
        if category == "empty":
            return {}
        if category == "singleton":
            return {"a": 1}
        if category == "negative":
            return {"a": -1, "b": -5}
        if category == "boundary":
            return {"": 0}
        if category == "duplicates":
            return {"a": 2, "b": 2, "c": 2}
        if category == "sorted_reverse":
            return {"a": 1, "b": 2, "c": 3}
        return {f"k{i}": i * 10**6 for i in range(16)}

    return 0


def synthesize_edge_case_inputs(
    param_types: Sequence[str],
    *,
    budget: int,
    seed: int = DEFAULT_SEED,
    existing_keys: set[str] | None = None,
    id_prefix: str = "coderm",
) -> list[TestCase]:
    """Deterministically generate `budget` diverse edge-case TestCases across all 7 categories."""
    rng = random.Random(seed)
    seen = set(existing_keys) if existing_keys else set()
    p_types = list(param_types) if param_types else ["list[int]"]

    # Round-robin across all 7 CodeRM edge-case categories so even small budgets cover key edges
    tests: list[TestCase] = []
    cat_variants: dict[str, int] = {c: 0 for c in CODERM_CATEGORIES}
    cat_cycle = itertools.cycle(CODERM_CATEGORIES)

    max_attempts = max(budget * 12, 128)
    attempts = 0
    while len(tests) < budget and attempts < max_attempts:
        attempts += 1
        cat = next(cat_cycle)
        v_idx = cat_variants[cat]
        cat_variants[cat] += 1

        args_list = [
            _generate_single_type_samples(pt, cat, rng, v_idx)
            for pt in p_types
        ]
        # Pairwise coherence: if signature is (list[int], int) e.g. two_sum/kth/target,
        # occasionally align second int with list bounds or sums
        if len(p_types) == 2 and p_types[0] == "list[int]" and p_types[1] == "int":
            arr = args_list[0]
            if isinstance(arr, list) and arr and v_idx % 2 == 1:
                if cat == "boundary":
                    args_list[1] = arr[0] if v_idx % 4 == 1 else arr[-1]
                elif cat == "duplicates" and len(arr) >= 2:
                    args_list[1] = arr[0] + arr[1]
                elif cat == "negative":
                    args_list[1] = min(arr)

        args_tuple = tuple(args_list)
        key = _input_signature_key(args_tuple, {})
        if key in seen:
            continue
        seen.add(key)
        tests.append(
            TestCase(
                test_id=f"{id_prefix}_{len(tests):03d}_{cat}",
                args=args_tuple,
                kwargs={},
                expected=None,
                has_expected=False,
                category=cat,
                source="coderm",
            )
        )

    # Guarantee exact budget if narrow scalar types collided
    extra_idx = 0
    while len(tests) < budget and extra_idx < budget * 20:
        extra_idx += 1
        cat = CODERM_CATEGORIES[extra_idx % len(CODERM_CATEGORIES)]
        args_list = []
        for pt in p_types:
            if pt == "list[int]":
                ln = rng.randint(1, 14)
                lo, hi = (-10**9, 10**9) if cat == "overflow_large" else (-100, 100)
                args_list.append([rng.randint(lo, hi) for _ in range(ln)])
            elif pt == "str":
                ln = rng.randint(1, 20)
                args_list.append("".join(rng.choice("abcxyz012-_") for _ in range(ln)))
            elif pt == "int":
                args_list.append(rng.randint(-10**7, 10**7))
            elif pt == "float":
                args_list.append(round(rng.uniform(-1e5, 1e5), 4))
            elif pt in ("intervals", "intervals_tuple"):
                mk = (lambda a, b: (a, b)) if pt == "intervals_tuple" else (lambda a, b: [a, b])
                ln = rng.randint(2, 7)
                arr_iv = []
                for _ in range(ln):
                    a = rng.randint(-50, 50)
                    arr_iv.append(mk(a, a + rng.randint(0, 15)))
                args_list.append(arr_iv)
            else:
                args_list.append(_generate_single_type_samples(pt, cat, rng, extra_idx))
        args_tuple = tuple(args_list)
        key = _input_signature_key(args_tuple, {})
        if key in seen:
            continue
        seen.add(key)
        tests.append(
            TestCase(
                test_id=f"{id_prefix}_{len(tests):03d}_{cat}",
                args=args_tuple,
                kwargs={},
                expected=None,
                has_expected=False,
                category=cat,
                source="coderm",
            )
        )

    return tests


def scale_unit_tests_coderm(
    problem_spec: str,
    *,
    entry_point: str | None = None,
    candidate_codes: Sequence[str] | None = None,
    reference_code: str | None = None,
    public_tests: Sequence[TestCase | Mapping[str, Any]] | None = None,
    prior_pass_rates: Sequence[float] | None = None,
    input_schema: Sequence[str] | None = None,
    oracle_fn: Callable[..., Any] | None = None,
    custom_test_generator: Callable[[str, int, str], Sequence[TestCase | Mapping[str, Any]]] | None = None,
    seed: int = DEFAULT_SEED,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> CodeRMScalingResult:
    """CodeRM difficulty-conditioned unit-test scaler (`easy->4`, `medium->10`, `hard->20`, `olympiad->32`)."""
    norm_public = (
        [_normalize_test_case(tc, i) for i, tc in enumerate(public_tests)]
        if public_tests
        else []
    )
    complexity = estimate_problem_complexity(
        problem_spec,
        candidate_codes=candidate_codes,
        reference_code=reference_code,
        prior_pass_rates=prior_pass_rates,
    )
    budget = complexity.unit_test_budget
    param_types = infer_input_param_types(
        public_tests=norm_public,
        candidate_codes=candidate_codes,
        reference_code=reference_code,
        entry_point=entry_point,
        input_schema=input_schema,
    )

    existing_keys = {_input_signature_key(tc.args, tc.kwargs) for tc in norm_public}
    synthesized: list[TestCase] = []

    if custom_test_generator is not None:
        raw_custom = custom_test_generator(problem_spec, budget, complexity.difficulty_tier)
        for idx, item in enumerate(raw_custom):
            tc = _normalize_test_case(item, idx)
            k = _input_signature_key(tc.args, tc.kwargs)
            if k not in existing_keys:
                existing_keys.add(k)
                synthesized.append(tc)
            if len(synthesized) >= budget:
                break

    if len(synthesized) < budget:
        remaining = budget - len(synthesized)
        auto_tests = synthesize_edge_case_inputs(
            param_types,
            budget=remaining,
            seed=seed,
            existing_keys=existing_keys,
            id_prefix="coderm",
        )
        synthesized.extend(auto_tests)

    oracle_labeled = False
    labeled_tests: list[TestCase] = []

    if oracle_fn is not None:
        oracle_labeled = True
        for tc in synthesized:
            if tc.has_expected:
                labeled_tests.append(tc)
                continue
            try:
                exp = oracle_fn(*copy.deepcopy(tc.args), **copy.deepcopy(tc.kwargs))
                labeled_tests.append(
                    TestCase(
                        test_id=tc.test_id,
                        args=tc.args,
                        kwargs=tc.kwargs,
                        expected=exp,
                        has_expected=True,
                        category=tc.category,
                        source=tc.source,
                        float_rel_tol=tc.float_rel_tol,
                        float_abs_tol=tc.float_abs_tol,
                        unordered=tc.unordered,
                    )
                )
            except Exception:
                labeled_tests.append(tc)
    elif reference_code is not None and entry_point is not None:
        # Label via isolated sandbox execution of reference_code (zero host eval/exec)
        ref_report = run_candidate_on_tests(
            reference_code,
            synthesized,
            entry_point=entry_point,
            candidate_id="__coderm_reference__",
            timeout_sec=timeout_sec,
            max_workers=max_workers,
        )
        res_by_id = {r.test_id: r for r in ref_report.results}
        for tc in synthesized:
            if tc.has_expected:
                labeled_tests.append(tc)
                continue
            r = res_by_id.get(tc.test_id)
            if r is not None and r.status == "probed":
                oracle_labeled = True
                labeled_tests.append(
                    TestCase(
                        test_id=tc.test_id,
                        args=tc.args,
                        kwargs=tc.kwargs,
                        expected=r.actual,
                        has_expected=True,
                        category=tc.category,
                        source=tc.source,
                        float_rel_tol=tc.float_rel_tol,
                        float_abs_tol=tc.float_abs_tol,
                        unordered=tc.unordered,
                    )
                )
            else:
                labeled_tests.append(tc)
    else:
        labeled_tests = synthesized

    cat_counts: dict[str, int] = {}
    for tc in labeled_tests:
        cat_counts[tc.category] = cat_counts.get(tc.category, 0) + 1

    return CodeRMScalingResult(
        complexity=complexity,
        inferred_param_types=param_types,
        tests=labeled_tests,
        category_counts=cat_counts,
        oracle_labeled=oracle_labeled,
    )


# ---------------------------------------------------------------------------
# AST-Guided Differential Boundary Input Synthesis (for S* Stage 2)
# ---------------------------------------------------------------------------


def _safe_fold_numeric_ast(node: ast.AST) -> int | float | None:
    """Safely fold pure numeric constant AST expressions (e.g. `-10**6`) without eval."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _safe_fold_numeric_ast(node.operand)
        if inner is None:
            return None
        return inner if isinstance(node.op, ast.UAdd) else -inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Pow)):
        left = _safe_fold_numeric_ast(node.left)
        right = _safe_fold_numeric_ast(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Pow):
            if not isinstance(right, int) or abs(right) > 20 or abs(left) > 10**4:
                return None
            return left ** right
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            if abs(left) > 10**9 or abs(right) > 10**9:
                return None
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
    return None


def _extract_ast_constants(code: str) -> tuple[list[int], list[str]]:
    """Extract numeric and string boundary constants from candidate AST."""
    ints: list[int] = []
    strs: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ints, strs

    for node in ast.walk(tree):
        val = _safe_fold_numeric_ast(node)
        if isinstance(val, int) and not isinstance(val, bool):
            ints.append(val)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 32:
            strs.append(node.value)
    return sorted(set(ints)), sorted(set(strs))


def synthesize_differential_inputs(
    code_a: str,
    code_b: str,
    param_types: Sequence[str],
    *,
    public_tests: Sequence[TestCase] | None = None,
    existing_keys: set[str] | None = None,
    max_inputs: int = 24,
    seed: int = DEFAULT_SEED,
) -> list[TestCase]:
    """Synthesize AST-guided boundary inputs targeting semantic divergences between two candidates."""
    rng = random.Random(seed)
    seen = set(existing_keys) if existing_keys else set()
    p_types = list(param_types) if param_types else ["list[int]"]

    ints_a, strs_a = _extract_ast_constants(code_a)
    ints_b, strs_b = _extract_ast_constants(code_b)
    diff_ints = sorted(set(ints_a) ^ set(ints_b))
    all_ints = sorted(set(ints_a) | set(ints_b))
    interesting_ints = diff_ints + [x for x in all_ints if abs(x) >= 100 or x in (-1, 0, 1)]
    interesting_strs = sorted(set(strs_a) ^ set(strs_b))

    probes: list[TestCase] = []

    def _try_add(args_tuple: tuple[Any, ...], category: str, tag: str) -> None:
        if len(probes) >= max_inputs:
            return
        k = _input_signature_key(args_tuple, {})
        if k in seen:
            return
        seen.add(k)
        probes.append(
            TestCase(
                test_id=f"diff_{len(probes):03d}_{tag}",
                args=args_tuple,
                kwargs={},
                expected=None,
                has_expected=False,
                category=category,
                source="ast_differential",
            )
        )

    # 1. Threshold-crossing probes derived from differing numeric literals (e.g. -10**6 sentinel!)
    for lit in interesting_ints[:12]:
        cross_vals = [lit - 1, lit, lit + 1, lit * 2 if abs(lit) < 10**12 else lit - 10]
        if p_types == ["list[int]"]:
            _try_add(([lit - 1, lit - 2],), "overflow_large" if abs(lit) >= 10**4 else "boundary", "ast_lit_below")
            _try_add(([lit - 10, lit - 5, lit - 20],), "overflow_large" if abs(lit) >= 10**4 else "boundary", "ast_lit_cluster")
            _try_add(([lit],), "singleton", "ast_lit_single")
            _try_add((cross_vals,), "boundary", "ast_lit_cross")
        elif p_types == ["int"]:
            for cv in cross_vals:
                _try_add((cv,), "boundary", "ast_int_cross")
        elif len(p_types) == 2 and p_types[0] == "list[int]" and p_types[1] == "int":
            _try_add(([lit - 1, lit, lit + 1], lit), "boundary", "ast_pair_lit")
            _try_add(([lit, lit], lit * 2 if abs(lit) < 10**12 else lit), "duplicates", "ast_pair_dup")
        elif p_types[0] in ("intervals", "intervals_tuple"):
            mk = (lambda a, b: (a, b)) if p_types[0] == "intervals_tuple" else (lambda a, b: [a, b])
            _try_add(([mk(lit - 2, lit), mk(lit, lit + 2)],), "boundary", "ast_iv_touch")

    # 2. String literal probes
    if p_types == ["str"]:
        for s in interesting_strs[:8]:
            _try_add((s,), "boundary", "ast_str_lit")
            _try_add((s + s,), "duplicates", "ast_str_dup")

    # 3. Structural mutations of public tests (negate, reverse, truncate, duplicate, shift)
    if public_tests:
        for tc in public_tests:
            if not tc.args or len(probes) >= max_inputs:
                continue
            a0 = tc.args[0]
            rest = tc.args[1:]
            if isinstance(a0, list) and a0 and all(isinstance(x, int) and not isinstance(x, bool) for x in a0):
                _try_add(([-abs(x) - 1 for x in a0], *rest), "negative", "mut_all_neg")
                _try_add((list(reversed(a0)), *rest), "sorted_reverse", "mut_rev")
                _try_add((a0[:1], *rest), "singleton", "mut_single")
                _try_add(([], *rest), "empty", "mut_empty")
                _try_add((a0 + a0, *rest), "duplicates", "mut_double")
            elif isinstance(a0, str):
                _try_add((a0[::-1], *rest), "sorted_reverse", "mut_rev_str")
                _try_add((a0 + a0, *rest), "duplicates", "mut_dup_str")
                _try_add(("", *rest), "empty", "mut_empty_str")

    # 4. Random differential fuzz around inferred types to fill remaining budget
    for idx in range(max_inputs):
        if len(probes) >= max_inputs:
            break
        cat = CODERM_CATEGORIES[idx % len(CODERM_CATEGORIES)]
        args_t = tuple(
            _generate_single_type_samples(pt, cat, rng, idx + 17)
            for pt in p_types
        )
        _try_add(args_t, cat, "fuzz")

    return probes


# ---------------------------------------------------------------------------
# R2E-Gym Execution-Free Static Critic & Hybrid Verifier Scoring
# ---------------------------------------------------------------------------


def compute_static_ef_score(
    code: str,
    problem_spec: str = "",
) -> tuple[float, dict[str, Any]]:
    """Deterministic R2E-Gym Execution-Free static AST code quality critic in [0.0, 1.0].

    Rewards clean defensive handling and penalizes overfitting hacks / anti-patterns:
      - Penalizes hardcoded public-test lookup branches (`if nums == [...]: return ...`)
      - Penalizes bare `except:` or silent `except ...: pass` exception swallowing
      - Penalizes mutable default arguments (`def f(x=[])`)
      - Penalizes magic extreme sentinel constants (`-999999`, `-10**6`, `1e9` as init)
      - Rewards explicit empty/boundary guards when spec mentions empty/edge cases
      - Penalizes excessive dead code or pathological nesting bloat
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0.0, {"syntax_valid": False, "penalties": ["syntax_error"], "bonuses": []}

    score = 0.80
    penalties: list[str] = []
    bonuses: list[str] = []
    spec_lower = (problem_spec or "").lower()

    has_empty_guard = False
    hardcoded_lookup_branches = 0
    bare_except_count = 0
    swallowed_except_count = 0
    mutable_default_count = 0
    magic_sentinel_count = 0
    unreachable_count = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    mutable_default_count += 1
            # Check for unreachable statements right after unconditional return/raise
            for idx in range(len(node.body) - 1):
                if isinstance(node.body[idx], (ast.Return, ast.Raise)):
                    unreachable_count += 1

        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                bare_except_count += 1
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                swallowed_except_count += 1

        elif isinstance(node, ast.If):
            test = node.test
            # Detect empty guard idioms: `if not x:`, `if len(x) == 0:`, `if x == []:`
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                has_empty_guard = True
            elif isinstance(test, ast.Compare):
                src_test = ast.unparse(test)
                if "len(" in src_test and ("== 0" in src_test or "<= 1" in src_test or "< 1" in src_test):
                    has_empty_guard = True
                # Detect public-test memorization / hardcoded list/string literal lookup branches
                for comp in test.comparators:
                    if isinstance(comp, ast.List) and len(comp.elts) >= 2:
                        if all(isinstance(e, (ast.Constant, ast.UnaryOp)) for e in comp.elts):
                            hardcoded_lookup_branches += 1
                    elif isinstance(comp, ast.Constant) and isinstance(comp.value, str) and len(comp.value) >= 5:
                        hardcoded_lookup_branches += 1

        elif isinstance(node, ast.Assign):
            val = _safe_fold_numeric_ast(node.value)
            if isinstance(val, int) and abs(val) >= 10**4 and abs(val) not in (10**9 + 7, 998244353):
                # Suspicious hardcoded finite sentinel instead of nums[0] or float('-inf')
                magic_sentinel_count += 1

    cc, depth = _compute_ast_cyclomatic_complexity(code)
    node_count = sum(1 for _ in ast.walk(tree))

    if hardcoded_lookup_branches > 0:
        pen = min(0.45, 0.20 * hardcoded_lookup_branches)
        score -= pen
        penalties.append(f"hardcoded_lookup_branch(x{hardcoded_lookup_branches}):-{pen:.2f}")

    if bare_except_count > 0:
        pen = min(0.25, 0.15 * bare_except_count)
        score -= pen
        penalties.append(f"bare_except(x{bare_except_count}):-{pen:.2f}")

    if swallowed_except_count > 0:
        pen = min(0.25, 0.15 * swallowed_except_count)
        score -= pen
        penalties.append(f"swallowed_exception(x{swallowed_except_count}):-{pen:.2f}")

    if mutable_default_count > 0:
        pen = min(0.20, 0.12 * mutable_default_count)
        score -= pen
        penalties.append(f"mutable_default(x{mutable_default_count}):-{pen:.2f}")

    if magic_sentinel_count > 0:
        pen = min(0.18, 0.10 * magic_sentinel_count)
        score -= pen
        penalties.append(f"magic_finite_sentinel(x{magic_sentinel_count}):-{pen:.2f}")

    if unreachable_count > 0:
        pen = min(0.15, 0.08 * unreachable_count)
        score -= pen
        penalties.append(f"unreachable_code(x{unreachable_count}):-{pen:.2f}")

    if depth > 5:
        pen = min(0.15, 0.04 * (depth - 5))
        score -= pen
        penalties.append(f"excessive_nesting(depth={depth}):-{pen:.2f}")

    if node_count > 220:
        pen = min(0.15, (node_count - 220) / 1000.0)
        score -= pen
        penalties.append(f"code_bloat(nodes={node_count}):-{pen:.2f}")

    if has_empty_guard:
        bonus = 0.10 if ("empty" in spec_lower or "edge" in spec_lower or not spec_lower) else 0.05
        score += bonus
        bonuses.append(f"explicit_empty_guard:+{bonus:.2f}")

    if cc <= 10 and depth <= 4 and hardcoded_lookup_branches == 0 and bare_except_count == 0:
        score += 0.06
        bonuses.append("clean_control_flow:+0.06")

    score = max(0.0, min(1.0, score))
    return score, {
        "syntax_valid": True,
        "cyclomatic_complexity": cc,
        "max_nesting_depth": depth,
        "ast_node_count": node_count,
        "has_empty_guard": has_empty_guard,
        "penalties": penalties,
        "bonuses": bonuses,
    }


def compute_r2e_hybrid_score(
    *,
    public_pass_rate: float,
    distinguishing_wins: int,
    distinguishing_losses: int,
    eliminated: bool,
    elimination_reason: str | None,
    ef_score: float,
    vote_share: float,
    alpha_eb: float = 0.65,
    alpha_ef: float = 0.25,
    alpha_vote: float = 0.10,
    ef_details: dict[str, Any] | None = None,
) -> HybridScoreBreakdown:
    """Compute R2E-Gym Hybrid EB+EF score with strict Execution-Based Dominance."""
    total_matches = distinguishing_wins + distinguishing_losses
    dist_rate = (distinguishing_wins / total_matches) if total_matches > 0 else 1.0
    if eliminated:
        dist_rate = min(dist_rate, 0.0 if distinguishing_wins == 0 else dist_rate * 0.25)

    eb_score = max(0.0, min(1.0, 0.50 * public_pass_rate + 0.50 * dist_rate))
    if eliminated:
        eb_score = min(eb_score, 0.49)
    if public_pass_rate < 1.0:
        eb_score = min(eb_score, 0.45 * public_pass_rate)

    w_sum = alpha_eb + alpha_ef + alpha_vote
    if w_sum <= 0.0:
        w_eb, w_ef, w_vote = 0.65, 0.25, 0.10
    else:
        w_eb, w_ef, w_vote = alpha_eb / w_sum, alpha_ef / w_sum, alpha_vote / w_sum

    ef_clamped = max(0.0, min(1.0, float(ef_score)))
    vote_clamped = max(0.0, min(1.0, float(vote_share)))
    hybrid = w_eb * eb_score + w_ef * ef_clamped + w_vote * vote_clamped

    return HybridScoreBreakdown(
        eb_score=eb_score,
        ef_score=ef_clamped,
        vote_share=vote_clamped,
        hybrid_score=max(0.0, min(1.0, hybrid)),
        public_pass_rate=max(0.0, min(1.0, float(public_pass_rate))),
        distinguishing_pass_rate=dist_rate,
        eliminated=eliminated,
        elimination_reason=elimination_reason,
        ef_details=ef_details or {},
    )


# ---------------------------------------------------------------------------
# Component 3: S* Iterative Parallel Generation + Distinguishing Tournament
# ---------------------------------------------------------------------------


def _build_debug_feedback(
    candidate_id: str,
    code: str,
    report: CandidateExecutionReport,
    round_index: int,
    test_map: Mapping[str, TestCase],
) -> DebugFeedback:
    """Build actionable traceback & assertion feedback for Stage 1 iterative repair."""
    failed_items: list[dict[str, Any]] = []
    lines: list[str] = [
        f"Candidate `{candidate_id}` failed {report.total_labeled - report.passed_count}/{report.total_labeled} tests (round {round_index}):"
    ]
    for res in report.results:
        if not res.passed or res.status in ("error", "timeout", "syntax_error", "security_violation"):
            tc = test_map.get(res.test_id)
            item = {
                "test_id": res.test_id,
                "args": _sanitize_for_receipt(list(tc.args)) if tc else [],
                "kwargs": _sanitize_for_receipt(tc.kwargs) if tc else {},
                "expected": _sanitize_for_receipt(res.expected) if res.has_expected else None,
                "actual": _sanitize_for_receipt(res.actual),
                "status": res.status,
                "error_type": res.error_type,
                "error_message": res.error_message,
                "traceback": res.traceback_text,
                "stdout": res.stdout_preview,
            }
            failed_items.append(item)
            lines.append(
                f"  - [{res.test_id}] status={res.status} args={item['args']} "
                f"expected={item['expected']!r} actual={item['actual']!r} "
                f"error={res.error_type}: {res.error_message}"
            )
    return DebugFeedback(
        candidate_id=candidate_id,
        round_index=round_index,
        current_code=code,
        passed_count=report.passed_count,
        total_count=max(report.total_labeled, len(report.results)),
        pass_rate=report.pass_rate,
        failed_cases=tuple(failed_items),
        prompt_summary="\n".join(lines),
    )


class SStarExecutionScaler:
    """Execution-Grounded Hybrid Test-Time Code Scaler (`S*` + `CodeRM` + `R2E-Gym`)."""

    def __init__(self, config: SStarConfig | None = None) -> None:
        self.config = config or SStarConfig()

    def run_tournament(
        self,
        *,
        problem_spec: str,
        entry_point: str,
        public_tests: Sequence[TestCase | Mapping[str, Any]],
        candidates: Sequence[CandidateSpec | Mapping[str, Any] | str] | None = None,
        candidate_generator: Callable[[str, int], Sequence[CandidateSpec | Mapping[str, Any] | str]] | None = None,
        num_candidates: int = 4,
        debugger_fn: Callable[[CandidateSpec, DebugFeedback, str], str] | None = None,
        distinguishing_input_proposer: Callable[
            [str, CandidateSpec, CandidateSpec, Sequence[TestCase]],
            Sequence[TestCase | Mapping[str, Any]],
        ]
        | None = None,
        oracle_fn: Callable[..., Any] | None = None,
        reference_code: str | None = None,
        spec_validator_fn: Callable[[tuple[Any, ...], dict[str, Any], Any], bool] | None = None,
        pairwise_critic_fn: Callable[
            [str, CandidateSpec, CandidateSpec, TestCase, Any, Any],
            str | Mapping[str, Any],
        ]
        | None = None,
        ef_critic_fn: Callable[[str, str, CandidateExecutionReport], float] | None = None,
        input_schema: Sequence[str] | None = None,
        problem_id: str = "problem_001",
        timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        """Run complete S* + CodeRM + R2E-Gym execution-grounded tournament and return sealed receipt."""
        t_start = time.perf_counter()
        cfg = self.config

        # 0. Acquire initial candidates
        raw_cands: Sequence[CandidateSpec | Mapping[str, Any] | str]
        if candidates is not None:
            raw_cands = candidates
        elif candidate_generator is not None:
            raw_cands = candidate_generator(problem_spec, num_candidates)
        else:
            raise ValueError("Either `candidates` or `candidate_generator` must be provided")

        cand_list = [_normalize_candidate(c, i) for i, c in enumerate(raw_cands)]
        if not cand_list:
            raise ValueError("Candidate list must not be empty")

        norm_public = [_normalize_test_case(tc, i) for i, tc in enumerate(public_tests)]
        if not norm_public:
            raise ValueError("`public_tests` must contain at least one test case")

        total_sandbox_runs = 0
        security_blocks = 0
        timeouts = 0
        observed_limits: dict[str, Any] = {}

        def _track_reports(reps: Sequence[CandidateExecutionReport]) -> None:
            nonlocal total_sandbox_runs, security_blocks, timeouts, observed_limits
            for r in reps:
                total_sandbox_runs += 1
                if r.blocked_by_ast and r.status == "security_violation":
                    security_blocks += 1
                if r.timed_out:
                    timeouts += 1
                if not observed_limits and r.sandbox_limits and not r.sandbox_limits.get("blocked_before_spawn"):
                    observed_limits = dict(r.sandbox_limits)

        # 1. Stage 1 Round 0 — Parallel evaluation against public tests
        stage1_reports = run_candidates_in_parallel(
            cand_list,
            norm_public,
            entry_point=entry_point,
            timeout_sec=cfg.timeout_sec,
            max_workers=cfg.max_workers,
        )
        _track_reports(stage1_reports)
        initial_public_passers = sum(1 for r in stage1_reports if r.all_labeled_passed)
        initial_pass_rates = [r.pass_rate for r in stage1_reports]

        # 2. CodeRM Difficulty-Conditioned Dynamic Unit-Test Scaling
        coderm_result = scale_unit_tests_coderm(
            problem_spec,
            entry_point=entry_point,
            candidate_codes=[c.code for c in cand_list],
            reference_code=None,  # Keep CodeRM edge-case probes unlabeled unless explicitly requested so Stage 2 distinguishes pairs cleanly
            public_tests=norm_public,
            prior_pass_rates=initial_pass_rates,
            input_schema=input_schema,
            seed=cfg.seed,
            timeout_sec=cfg.timeout_sec,
            max_workers=cfg.max_workers,
        )

        # Stage 1 test suite = public tests + any labeled CodeRM tests (plus unlabeled only if crash-screening enabled)
        stage1_tests = list(norm_public)
        if cfg.stage1_screen_unlabeled_crashes:
            stage1_tests.extend(coderm_result.tests)
            stage1_reports = run_candidates_in_parallel(
                cand_list,
                stage1_tests,
                entry_point=entry_point,
                timeout_sec=cfg.timeout_sec,
                max_workers=cfg.max_workers,
            )
            _track_reports(stage1_reports)

        stage1_test_map = {tc.test_id: tc for tc in stage1_tests}

        # 3. Stage 1 Iterative Execution-Feedback Debug Loop (parallel repair of failing candidates)
        debug_history: list[DebugAttemptRecord] = []
        debug_rounds_executed = 0
        rescued_ids: set[str] = set()
        report_by_id: dict[str, CandidateExecutionReport] = {
            r.candidate_id: r for r in stage1_reports
        }
        cand_by_id: dict[str, CandidateSpec] = {c.candidate_id: c for c in cand_list}

        if debugger_fn is not None and cfg.max_debug_rounds > 0:
            for round_idx in range(1, cfg.max_debug_rounds + 1):
                failing_ids = [
                    c.candidate_id
                    for c in cand_list
                    if not report_by_id[c.candidate_id].all_labeled_passed
                ]
                if not failing_ids:
                    break
                debug_rounds_executed = round_idx

                # Generate repaired candidates in parallel
                repaired_specs: list[CandidateSpec] = []
                feedbacks: dict[str, DebugFeedback] = {}
                for cid in failing_ids:
                    fb = _build_debug_feedback(
                        cid,
                        cand_by_id[cid].code,
                        report_by_id[cid],
                        round_idx,
                        stage1_test_map,
                    )
                    feedbacks[cid] = fb

                def _invoke_debugger(cid: str) -> tuple[str, str]:
                    new_code = debugger_fn(cand_by_id[cid], feedbacks[cid], problem_spec)
                    return cid, str(new_code)

                repair_workers = max(1, min(cfg.max_workers, len(failing_ids)))
                repaired_code_map: dict[str, str] = {}
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=repair_workers, thread_name_prefix="sstar_dbg"
                ) as pool:
                    for cid, new_code in pool.map(_invoke_debugger, failing_ids):
                        repaired_code_map[cid] = new_code
                        old_c = cand_by_id[cid]
                        repaired_specs.append(
                            CandidateSpec(
                                candidate_id=cid,
                                code=new_code,
                                source_model=old_c.source_model,
                                ef_score_hint=old_c.ef_score_hint,
                                metadata=dict(old_c.metadata),
                            )
                        )

                # Re-evaluate repaired candidates in parallel sandboxes
                new_reports = run_candidates_in_parallel(
                    repaired_specs,
                    stage1_tests,
                    entry_point=entry_point,
                    timeout_sec=cfg.timeout_sec,
                    max_workers=cfg.max_workers,
                )
                _track_reports(new_reports)

                for new_rep in new_reports:
                    cid = new_rep.candidate_id
                    old_rep = report_by_id[cid]
                    improved = (
                        (new_rep.all_labeled_passed and not old_rep.all_labeled_passed)
                        or (new_rep.passed_count > old_rep.passed_count)
                        or (
                            new_rep.passed_count == old_rep.passed_count
                            and new_rep.crash_count < old_rep.crash_count
                        )
                    )
                    rescued = new_rep.all_labeled_passed and not old_rep.all_labeled_passed
                    if improved:
                        cand_by_id[cid] = CandidateSpec(
                            candidate_id=cid,
                            code=repaired_code_map[cid],
                            source_model=cand_by_id[cid].source_model,
                            ef_score_hint=cand_by_id[cid].ef_score_hint,
                            metadata=dict(cand_by_id[cid].metadata),
                        )
                        report_by_id[cid] = new_rep
                        if rescued:
                            rescued_ids.add(cid)

                    debug_history.append(
                        DebugAttemptRecord(
                            candidate_id=cid,
                            round_index=round_idx,
                            pass_rate_before=old_rep.pass_rate,
                            pass_rate_after=new_rep.pass_rate,
                            passed_before=old_rep.passed_count,
                            passed_after=new_rep.passed_count,
                            total_tests=old_rep.total_labeled,
                            accepted=improved,
                            rescued_to_full_pass=rescued,
                            failure_summary=(
                                feedbacks[cid].failed_cases[0]["error_message"]
                                if feedbacks[cid].failed_cases
                                else ""
                            )
                            or "",
                        )
                    )

            # Refresh ordered cand_list with accepted repairs
            cand_list = [cand_by_id[c.candidate_id] for c in cand_list]

        # 4. AST Canonical Deduplication across Stage 1 survivors
        stage1_survivors = [
            c for c in cand_list if report_by_id[c.candidate_id].all_labeled_passed
        ]
        all_clusters = deduplicate_candidates_ast(
            cand_list, strip_docstrings=cfg.strip_docstrings_for_ast_dedup
        )
        survivor_clusters = deduplicate_candidates_ast(
            stage1_survivors, strip_docstrings=cfg.strip_docstrings_for_ast_dedup
        )

        # 5. Stage 2 — Pairwise Adaptive Distinguishing-Input Tournament
        tournament_triggered = len(survivor_clusters) >= 2
        distinguishing_records: list[DistinguishingInputRecord] = []
        pairwise_matches: list[PairwiseMatchRecord] = []
        eliminated_cluster_reasons: dict[str, str] = {}
        cluster_wins: dict[str, int] = {
            cl["representative"].candidate_id: 0 for cl in survivor_clusters
        }
        cluster_losses: dict[str, int] = {
            cl["representative"].candidate_id: 0 for cl in survivor_clusters
        }

        if tournament_triggered:
            rep_cands: list[CandidateSpec] = [cl["representative"] for cl in survivor_clusters]
            rep_votes: dict[str, int] = {
                cl["representative"].candidate_id: int(cl["vote_count"])
                for cl in survivor_clusters
            }

            # Build unified Stage 2 probe pool: CodeRM edge cases + pairwise AST-differential inputs
            public_keys = {_input_signature_key(tc.args, tc.kwargs) for tc in norm_public}
            unified_probes: list[TestCase] = []
            unified_keys = set(public_keys)

            for tc in coderm_result.tests:
                k = _input_signature_key(tc.args, tc.kwargs)
                if k not in unified_keys:
                    unified_keys.add(k)
                    unified_probes.append(
                        TestCase(
                            test_id=tc.test_id,
                            args=tc.args,
                            kwargs=tc.kwargs,
                            expected=None,
                            has_expected=False,
                            category=tc.category,
                            source=tc.source,
                        )
                    )

            for idx_a, idx_b in itertools.combinations(range(len(rep_cands)), 2):
                ca = rep_cands[idx_a]
                cb = rep_cands[idx_b]
                diff_inputs = synthesize_differential_inputs(
                    ca.code,
                    cb.code,
                    coderm_result.inferred_param_types,
                    public_tests=norm_public,
                    existing_keys=unified_keys,
                    max_inputs=12,
                    seed=cfg.seed + idx_a * 31 + idx_b * 17,
                )
                for di in diff_inputs:
                    k = _input_signature_key(di.args, di.kwargs)
                    if k not in unified_keys:
                        unified_keys.add(k)
                        unified_probes.append(di)

            # Cap unified probe pool for snappy parallel execution
            max_unified = max(cfg.max_probes_per_pair, len(coderm_result.tests) + 24)
            unified_probes = unified_probes[:max_unified]

            # Execute ALL surviving cluster representatives on unified probes in parallel!
            probe_reports = run_candidates_in_parallel(
                rep_cands,
                unified_probes,
                entry_point=entry_point,
                timeout_sec=cfg.timeout_sec,
                max_workers=cfg.max_workers,
            )
            _track_reports(probe_reports)

            # Index results: outputs_matrix[cand_id][test_id] -> TestCaseResult
            outputs_matrix: dict[str, dict[str, TestCaseResult]] = {
                r.candidate_id: {res.test_id: res for res in r.results}
                for r in probe_reports
            }
            probe_by_id: dict[str, TestCase] = {tc.test_id: tc for tc in unified_probes}

            # Optional sandboxed reference oracle cache for distinguishing inputs
            oracle_cache: dict[str, tuple[bool, Any]] = {}

            def _eval_oracle_batch(tcs: Sequence[TestCase]) -> None:
                missing = [tc for tc in tcs if tc.test_id not in oracle_cache]
                if not missing:
                    return
                if oracle_fn is not None:
                    for tc in missing:
                        try:
                            val = oracle_fn(*copy.deepcopy(tc.args), **copy.deepcopy(tc.kwargs))
                            oracle_cache[tc.test_id] = (True, val)
                        except Exception:
                            oracle_cache[tc.test_id] = (False, None)
                elif reference_code is not None:
                    ref_rep = run_candidate_on_tests(
                        reference_code,
                        missing,
                        entry_point=entry_point,
                        candidate_id="__sstar_oracle_ref__",
                        timeout_sec=cfg.timeout_sec,
                        max_workers=cfg.max_workers,
                    )
                    _track_reports([ref_rep])
                    for r in ref_rep.results:
                        oracle_cache[r.test_id] = (r.status == "probed", r.actual)

            # Precompute static EF scores for surviving clusters (used only when no oracle/critic/consensus separates)
            static_ef_cache: dict[str, float] = {}
            for rc in rep_cands:
                if ef_critic_fn is not None:
                    static_ef_cache[rc.candidate_id] = max(
                        0.0, min(1.0, float(ef_critic_fn(problem_spec, rc.code, report_by_id[rc.candidate_id])))
                    )
                elif rc.ef_score_hint is not None:
                    static_ef_cache[rc.candidate_id] = max(0.0, min(1.0, float(rc.ef_score_hint)))
                else:
                    s_ef, _ = compute_static_ef_score(rc.code, problem_spec)
                    static_ef_cache[rc.candidate_id] = s_ef

            # Pairwise Adaptive Distinguishing-Input Tournament
            for idx_a, idx_b in itertools.combinations(range(len(rep_cands)), 2):
                ca = rep_cands[idx_a]
                cb = rep_cands[idx_b]
                cid_a = ca.candidate_id
                cid_b = cb.candidate_id

                # Collect pair-specific probes from pluggable distinguishing_input_proposer if supplied
                pair_extra_probes: list[TestCase] = []
                if distinguishing_input_proposer is not None:
                    proposed = distinguishing_input_proposer(
                        problem_spec, ca, cb, list(norm_public) + list(unified_probes)
                    )
                    for p_idx, raw_p in enumerate(proposed):
                        tc_p = _normalize_test_case(raw_p, p_idx)
                        tc_p = TestCase(
                            test_id=f"prop_{idx_a}_{idx_b}_{p_idx:02d}_{tc_p.test_id}",
                            args=tc_p.args,
                            kwargs=tc_p.kwargs,
                            expected=tc_p.expected,
                            has_expected=False,
                            category=tc_p.category if tc_p.category != "public" else "proposed",
                            source="distinguishing_proposer",
                        )
                        pair_extra_probes.append(tc_p)
                        probe_by_id[tc_p.test_id] = tc_p

                    if pair_extra_probes:
                        # Execute ALL surviving reps on proposed probes so adaptive propagation works immediately
                        extra_reps = run_candidates_in_parallel(
                            rep_cands,
                            pair_extra_probes,
                            entry_point=entry_point,
                            timeout_sec=cfg.timeout_sec,
                            max_workers=cfg.max_workers,
                        )
                        _track_reports(extra_reps)
                        for er in extra_reps:
                            for r in er.results:
                                outputs_matrix[er.candidate_id][r.test_id] = r

                # Search for genuine distinguishing inputs where f_a(x*) != f_b(x*)
                candidate_probe_ids = [tc.test_id for tc in pair_extra_probes] + [
                    tc.test_id for tc in unified_probes
                ]
                divergent_ids: list[str] = []
                for tid in candidate_probe_ids:
                    ra = outputs_matrix[cid_a].get(tid)
                    rb = outputs_matrix[cid_b].get(tid)
                    if ra is None or rb is None:
                        continue
                    a_ok = ra.status == "probed"
                    b_ok = rb.status == "probed"
                    if a_ok != b_ok:
                        divergent_ids.append(tid)
                    elif a_ok and b_ok:
                        if not _values_equal(ra.actual, rb.actual):
                            divergent_ids.append(tid)
                    if len(divergent_ids) >= cfg.max_distinguishing_per_pair:
                        break

                if not divergent_ids:
                    pairwise_matches.append(
                        PairwiseMatchRecord(
                            cluster_a=cid_a,
                            cluster_b=cid_b,
                            probes_evaluated=len(candidate_probe_ids),
                            distinguishing_found=0,
                            winner_id=None,
                            loser_id=None,
                            judgement_method="execution_equivalent_on_probes",
                            eliminated_loser=False,
                        )
                    )
                    continue

                # Evaluate oracle on divergent inputs (if oracle or reference_code configured)
                div_tcs = [probe_by_id[tid] for tid in divergent_ids]
                if oracle_fn is not None or reference_code is not None:
                    _eval_oracle_batch(div_tcs)

                a_points = 0
                b_points = 0
                last_method = "unresolved"
                eliminated_any = False

                for tc_div in div_tcs:
                    tid = tc_div.test_id
                    ra = outputs_matrix[cid_a][tid]
                    rb = outputs_matrix[cid_b][tid]
                    a_ok = ra.status == "probed"
                    b_ok = rb.status == "probed"

                    win_id: str | None = None
                    lose_id: str | None = None
                    method = "unresolved"
                    rationale = ""
                    has_oracle_exp = False
                    oracle_exp: Any = None

                    # Priority 1: Crash / timeout vs clean return
                    if a_ok and not b_ok:
                        win_id, lose_id = cid_a, cid_b
                        method = "execution_crash_dominance"
                        rationale = f"{cid_b} raised {rb.error_type}: {rb.error_message} on distinguishing input {tc_div.args!r}"
                        eliminated_cluster_reasons.setdefault(lose_id, rationale)
                        eliminated_any = True
                    elif b_ok and not a_ok:
                        win_id, lose_id = cid_b, cid_a
                        method = "execution_crash_dominance"
                        rationale = f"{cid_a} raised {ra.error_type}: {ra.error_message} on distinguishing input {tc_div.args!r}"
                        eliminated_cluster_reasons.setdefault(lose_id, rationale)
                        eliminated_any = True

                    # Priority 2: Deterministic Execution Oracle / Reference Code
                    if win_id is None and tid in oracle_cache and oracle_cache[tid][0]:
                        has_oracle_exp = True
                        oracle_exp = oracle_cache[tid][1]
                        a_matches = a_ok and _values_equal(ra.actual, oracle_exp)
                        b_matches = b_ok and _values_equal(rb.actual, oracle_exp)
                        if a_matches and not b_matches:
                            win_id, lose_id = cid_a, cid_b
                            method = "execution_oracle"
                            rationale = (
                                f"On x*={tc_div.args!r}, oracle={oracle_exp!r}: "
                                f"{cid_a}={ra.actual!r} MATCHED, {cid_b}={rb.actual!r} FAILED"
                            )
                            eliminated_cluster_reasons.setdefault(lose_id, rationale)
                            eliminated_any = True
                        elif b_matches and not a_matches:
                            win_id, lose_id = cid_b, cid_a
                            method = "execution_oracle"
                            rationale = (
                                f"On x*={tc_div.args!r}, oracle={oracle_exp!r}: "
                                f"{cid_b}={rb.actual!r} MATCHED, {cid_a}={ra.actual!r} FAILED"
                            )
                            eliminated_cluster_reasons.setdefault(lose_id, rationale)
                            eliminated_any = True
                        elif not a_matches and not b_matches:
                            method = "execution_oracle_both_wrong"
                            rationale = (
                                f"On x*={tc_div.args!r}, oracle={oracle_exp!r}: "
                                f"both {cid_a}={ra.actual!r} and {cid_b}={rb.actual!r} FAILED"
                            )
                            eliminated_cluster_reasons.setdefault(cid_a, rationale)
                            eliminated_cluster_reasons.setdefault(cid_b, rationale)
                            eliminated_any = True

                        # Adaptive propagation: check ALL surviving clusters against verified (x*, oracle_exp)
                        if cfg.propagate_verified_distinguishing:
                            for other in rep_cands:
                                ocid = other.candidate_id
                                if ocid in (cid_a, cid_b):
                                    continue
                                ro = outputs_matrix[ocid].get(tid)
                                if ro is not None:
                                    o_ok = ro.status == "probed" and _values_equal(ro.actual, oracle_exp)
                                    if not o_ok:
                                        eliminated_cluster_reasons.setdefault(
                                            ocid,
                                            f"Eliminated by propagated distinguishing input {tid} ({tc_div.args!r}): "
                                            f"expected {oracle_exp!r}, got {ro.actual!r} ({ro.status})",
                                        )

                    # Priority 3: Property-based Spec Validator
                    if win_id is None and spec_validator_fn is not None and a_ok and b_ok:
                        a_valid = bool(spec_validator_fn(tc_div.args, tc_div.kwargs, ra.actual))
                        b_valid = bool(spec_validator_fn(tc_div.args, tc_div.kwargs, rb.actual))
                        if a_valid and not b_valid:
                            win_id, lose_id = cid_a, cid_b
                            method = "spec_property_validator"
                            rationale = f"Spec invariant satisfied by {cid_a} ({ra.actual!r}) and violated by {cid_b} ({rb.actual!r}) on {tc_div.args!r}"
                            eliminated_cluster_reasons.setdefault(lose_id, rationale)
                            eliminated_any = True
                        elif b_valid and not a_valid:
                            win_id, lose_id = cid_b, cid_a
                            method = "spec_property_validator"
                            rationale = f"Spec invariant satisfied by {cid_b} ({rb.actual!r}) and violated by {cid_a} ({ra.actual!r}) on {tc_div.args!r}"
                            eliminated_cluster_reasons.setdefault(lose_id, rationale)
                            eliminated_any = True

                    # Priority 4: Pluggable Pairwise Execution-Aware Critic (S* LLM judge)
                    if win_id is None and pairwise_critic_fn is not None:
                        verdict_raw = pairwise_critic_fn(
                            problem_spec, ca, cb, tc_div, ra.actual, rb.actual
                        )
                        if isinstance(verdict_raw, Mapping):
                            choice = str(verdict_raw.get("winner", "tie")).strip()
                            rationale = str(verdict_raw.get("rationale", ""))
                            eliminate_flag = bool(verdict_raw.get("eliminate", True))
                        else:
                            choice = str(verdict_raw).strip()
                            rationale = f"Pairwise critic selected {choice} on x*={tc_div.args!r}"
                            eliminate_flag = True
                        if choice in ("A", "a", cid_a):
                            win_id, lose_id = cid_a, cid_b
                            method = "pairwise_critic"
                            if eliminate_flag:
                                eliminated_cluster_reasons.setdefault(lose_id, rationale)
                                eliminated_any = True
                        elif choice in ("B", "b", cid_b):
                            win_id, lose_id = cid_b, cid_a
                            method = "pairwise_critic"
                            if eliminate_flag:
                                eliminated_cluster_reasons.setdefault(lose_id, rationale)
                                eliminated_any = True
                        else:
                            method = "pairwise_critic_tie"

                    # Priority 5: Self-Supervised Cross-Cluster Consensus + R2E-Gym EF Tie-Break
                    if win_id is None and a_ok and b_ok:
                        support_a = 0
                        support_b = 0
                        for other in rep_cands:
                            ocid = other.candidate_id
                            ro = outputs_matrix[ocid].get(tid)
                            if ro is not None and ro.status == "probed":
                                if _values_equal(ro.actual, ra.actual):
                                    support_a += rep_votes.get(ocid, 1)
                                elif _values_equal(ro.actual, rb.actual):
                                    support_b += rep_votes.get(ocid, 1)
                        if support_a > support_b:
                            win_id, lose_id = cid_a, cid_b
                            method = "execution_consensus"
                            rationale = (
                                f"Cross-cluster execution consensus on x*={tc_div.args!r}: "
                                f"{cid_a} ({ra.actual!r}, votes={support_a}) > {cid_b} ({rb.actual!r}, votes={support_b})"
                            )
                        elif support_b > support_a:
                            win_id, lose_id = cid_b, cid_a
                            method = "execution_consensus"
                            rationale = (
                                f"Cross-cluster execution consensus on x*={tc_div.args!r}: "
                                f"{cid_b} ({rb.actual!r}, votes={support_b}) > {cid_a} ({ra.actual!r}, votes={support_a})"
                            )
                        else:
                            ef_a = static_ef_cache.get(cid_a, 0.5)
                            ef_b = static_ef_cache.get(cid_b, 0.5)
                            if abs(ef_a - ef_b) > 1e-6:
                                win_id, lose_id = (cid_a, cid_b) if ef_a > ef_b else (cid_b, cid_a)
                                method = "r2e_hybrid_ef_tiebreak"
                                rationale = (
                                    f"Tied execution consensus on x*={tc_div.args!r}; "
                                    f"R2E-Gym EF critic {cid_a}={ef_a:.3f} vs {cid_b}={ef_b:.3f}"
                                )
                            else:
                                method = "unresolved_tie"
                                rationale = f"Diverged on x*={tc_div.args!r} with tied consensus and EF score"

                    if win_id == cid_a:
                        a_points += 1
                    elif win_id == cid_b:
                        b_points += 1
                    last_method = method

                    distinguishing_records.append(
                        DistinguishingInputRecord(
                            input_id=tid,
                            pair=(cid_a, cid_b),
                            args=tc_div.args,
                            kwargs=tc_div.kwargs,
                            category=tc_div.category,
                            source=tc_div.source,
                            output_a=ra.actual if a_ok else f"{ra.error_type}: {ra.error_message}",
                            output_b=rb.actual if b_ok else f"{rb.error_type}: {rb.error_message}",
                            status_a=ra.status,
                            status_b=rb.status,
                            expected_oracle=oracle_exp if has_oracle_exp else None,
                            has_expected_oracle=has_oracle_exp,
                            winner_id=win_id,
                            loser_id=lose_id,
                            judgement_method=method,
                            rationale=rationale,
                        )
                    )

                match_winner: str | None = None
                match_loser: str | None = None
                if a_points > b_points:
                    match_winner, match_loser = cid_a, cid_b
                    cluster_wins[cid_a] = cluster_wins.get(cid_a, 0) + 1
                    cluster_losses[cid_b] = cluster_losses.get(cid_b, 0) + 1
                elif b_points > a_points:
                    match_winner, match_loser = cid_b, cid_a
                    cluster_wins[cid_b] = cluster_wins.get(cid_b, 0) + 1
                    cluster_losses[cid_a] = cluster_losses.get(cid_a, 0) + 1

                pairwise_matches.append(
                    PairwiseMatchRecord(
                        cluster_a=cid_a,
                        cluster_b=cid_b,
                        probes_evaluated=len(candidate_probe_ids),
                        distinguishing_found=len(div_tcs),
                        winner_id=match_winner,
                        loser_id=match_loser,
                        judgement_method=last_method,
                        eliminated_loser=bool(
                            match_loser and match_loser in eliminated_cluster_reasons
                        )
                        or eliminated_any,
                    )
                )

        # 6. R2E-Gym Hybrid Ranking across ALL candidates/clusters
        total_votes = max(1, len(cand_list))
        # Map each candidate_id to its cluster representative's tournament record
        member_to_cluster: dict[str, dict[str, Any]] = {}
        for cl in all_clusters:
            for mid in cl["member_ids"]:
                member_to_cluster[mid] = cl

        surviving_rep_by_hash: dict[str, str] = {
            cl["ast_canonical_hash"]: cl["representative"].candidate_id
            for cl in survivor_clusters
        }

        rankings: list[dict[str, Any]] = []
        for cl in all_clusters:
            rep: CandidateSpec = cl["representative"]
            cid = rep.candidate_id
            rep_exec = report_by_id[cid]
            surv_rep_id = surviving_rep_by_hash.get(cl["ast_canonical_hash"], cid)

            wins = cluster_wins.get(surv_rep_id, 0)
            losses = cluster_losses.get(surv_rep_id, 0)
            elim_reason = eliminated_cluster_reasons.get(surv_rep_id)
            eliminated = (not rep_exec.all_labeled_passed) or (elim_reason is not None)
            if elim_reason is None and not rep_exec.all_labeled_passed:
                elim_reason = f"Failed Stage 1 execution ({rep_exec.status}, passed {rep_exec.passed_count}/{rep_exec.total_labeled})"

            if ef_critic_fn is not None:
                ef_val = max(0.0, min(1.0, float(ef_critic_fn(problem_spec, rep.code, rep_exec))))
                ef_details = {"source": "custom_ef_critic"}
            elif rep.ef_score_hint is not None:
                ef_val = max(0.0, min(1.0, float(rep.ef_score_hint)))
                ef_details = {"source": "ef_score_hint"}
            else:
                ef_val, ef_details = compute_static_ef_score(rep.code, problem_spec)

            vote_share = cl["vote_count"] / total_votes
            hybrid_bd = compute_r2e_hybrid_score(
                public_pass_rate=rep_exec.pass_rate,
                distinguishing_wins=wins,
                distinguishing_losses=losses,
                eliminated=eliminated,
                elimination_reason=elim_reason,
                ef_score=ef_val,
                vote_share=vote_share,
                alpha_eb=cfg.alpha_eb,
                alpha_ef=cfg.alpha_ef,
                alpha_vote=cfg.alpha_vote,
                ef_details=ef_details,
            )

            rankings.append(
                {
                    "candidate_id": cid,
                    "member_ids": list(cl["member_ids"]),
                    "vote_count": int(cl["vote_count"]),
                    "ast_canonical_hash": cl["ast_canonical_hash"],
                    "code_sha256": hashlib.sha256(rep.code.encode("utf-8")).hexdigest(),
                    "stage1_passed": bool(rep_exec.all_labeled_passed),
                    "stage1_status": rep_exec.status,
                    "public_passed": rep_exec.passed_count,
                    "public_total": rep_exec.total_labeled,
                    "distinguishing_wins": wins,
                    "distinguishing_losses": losses,
                    "eliminated": hybrid_bd.eliminated,
                    "elimination_reason": hybrid_bd.elimination_reason,
                    "eb_score": round(hybrid_bd.eb_score, 6),
                    "ef_score": round(hybrid_bd.ef_score, 6),
                    "vote_share": round(hybrid_bd.vote_share, 6),
                    "hybrid_score": round(hybrid_bd.hybrid_score, 6),
                    "ef_details": _sanitize_for_receipt(hybrid_bd.ef_details),
                    "rescued_by_debug": cid in rescued_ids,
                }
            )

        # Strict Execution-Based Dominance sort key (ascending tuple: lower is better):
        #   1) Stage 1 full pass (True > False)
        #   2) Not eliminated in Stage 2 (False < True)
        #   3) Distinguishing losses (fewer is better)
        #   4) Hybrid R2E-Gym score (higher is better)
        #   5) EF score (higher is better)
        #   6) Vote count (higher is better)
        #   7) Deterministic candidate_id tie-breaker (ascending)
        rankings.sort(
            key=lambda r: (
                -(1 if r["stage1_passed"] else 0),
                1 if r["eliminated"] else 0,
                r["distinguishing_losses"],
                -round(r["hybrid_score"], 6),
                -round(r["ef_score"], 6),
                -r["vote_count"],
                r["candidate_id"],
            )
        )

        winner_entry = rankings[0]
        winner_code = cand_by_id[winner_entry["candidate_id"]].code
        total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        ts = timestamp_utc if timestamp_utc is not None else datetime.now(timezone.utc).isoformat()

        receipt_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "tool_name": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "base_weight_mutation_pct": BASE_WEIGHT_MUTATION_PCT,
            "timestamp_utc": ts,
            "problem_id": str(problem_id),
            "entry_point": str(entry_point),
            "coderm_scaling": coderm_result.to_dict(),
            "stage1_summary": {
                "total_candidates": len(cand_list),
                "initial_public_passers": initial_public_passers,
                "debug_rounds_executed": debug_rounds_executed,
                "rescued_candidates": len(rescued_ids),
                "rescued_ids": sorted(rescued_ids),
                "final_stage1_survivors": len(stage1_survivors),
                "ast_clusters_total": len(all_clusters),
                "ast_clusters_surviving": len(survivor_clusters),
                "debug_history": [d.to_dict() for d in debug_history],
            },
            "stage2_tournament": {
                "triggered": tournament_triggered,
                "pairs_evaluated": len(pairwise_matches),
                "distinguishing_inputs_found": [d.to_dict() for d in distinguishing_records],
                "eliminated_candidates": sorted(eliminated_cluster_reasons.keys()),
                "elimination_reasons": dict(sorted(eliminated_cluster_reasons.items())),
                "matches": [m.to_dict() for m in pairwise_matches],
            },
            "winner": {
                "candidate_id": winner_entry["candidate_id"],
                "member_ids": winner_entry["member_ids"],
                "vote_count": winner_entry["vote_count"],
                "ast_canonical_hash": winner_entry["ast_canonical_hash"],
                "code_sha256": winner_entry["code_sha256"],
                "stage1_passed": winner_entry["stage1_passed"],
                "eliminated": winner_entry["eliminated"],
                "eb_score": winner_entry["eb_score"],
                "ef_score": winner_entry["ef_score"],
                "hybrid_score": winner_entry["hybrid_score"],
                "distinguishing_wins": winner_entry["distinguishing_wins"],
                "distinguishing_losses": winner_entry["distinguishing_losses"],
                "rescued_by_debug": winner_entry["rescued_by_debug"],
                "code": winner_code,
            },
            "rankings": rankings,
            "sandbox_telemetry": {
                "isolation_flags": ["-I", "-B", "-"],
                "shell_false_enforced": True,
                "zero_host_eval_exec": True,
                "rlimit_cpu_sec": max(1, int(math.ceil(cfg.timeout_sec))),
                "rlimit_fsize_bytes": 0,
                "max_workers": cfg.max_workers,
                "total_sandbox_runs": total_sandbox_runs,
                "security_blocks": security_blocks,
                "timeouts": timeouts,
                "observed_child_limits": _sanitize_for_receipt(observed_limits),
                "elapsed_ms": round(total_elapsed_ms, 4),
            },
        }
        return seal_s_star_receipt(receipt_payload)


# ---------------------------------------------------------------------------
# Component 4: Canonical SHA-256 Receipt Sealing & Verification
# ---------------------------------------------------------------------------


def seal_s_star_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a tournament receipt payload with a canonical SHA-256 integrity digest."""
    body = {str(k): _sanitize_for_receipt(v) for k, v in payload.items() if k != "receipt_sha256"}
    digest = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    return sealed


def verify_s_star_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify structural integrity and canonical SHA-256 digest of an S* scaler receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {
            "valid": False,
            "expected_sha256": None,
            "actual_sha256": None,
            "errors": ["Receipt must be a JSON object/mapping"],
        }

    required_keys = (
        "schema_version",
        "tool_name",
        "base_weight_mutation_pct",
        "timestamp_utc",
        "problem_id",
        "entry_point",
        "coderm_scaling",
        "stage1_summary",
        "stage2_tournament",
        "winner",
        "rankings",
        "sandbox_telemetry",
        "receipt_sha256",
    )
    for k in required_keys:
        if k not in receipt:
            errors.append(f"Missing required field: {k}")

    if receipt.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Unexpected schema_version: {receipt.get('schema_version')!r} != {SCHEMA_VERSION!r}"
        )

    if receipt.get("base_weight_mutation_pct") != 0.0:
        errors.append(
            f"base_weight_mutation_pct must be 0.0, got {receipt.get('base_weight_mutation_pct')!r}"
        )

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
        "expected_sha256": expected_sig,
        "actual_sha256": actual_sig_clean,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Built-In Showcase Demo Tournament (3 of 4 Buggy Candidates Pass Public Tests!)
# ---------------------------------------------------------------------------


def build_demo_tournament_spec() -> dict[str, Any]:
    """Build a realistic showcase tournament where 3 of 4 candidates pass all public tests
    yet harbor subtle edge-case bugs eliminated ONLY by Stage 2 distinguishing inputs."""
    problem_spec = (
        "Implement `max_subarray_sum(nums: list[int]) -> int` returning the maximum sum of "
        "any non-empty contiguous subarray of `nums`. If `nums` is empty, return `0`. "
        "Must handle negative numbers, all-negative arrays, singleton inputs, duplicate values, "
        "boundary zeros, sorted/reverse inputs, and large 64-bit / 10^9 overflow magnitudes "
        "in O(n) time."
    )
    public_tests = [
        {"test_id": "pub_0", "args": [[1, 2, 3]], "expected": 6},
        {"test_id": "pub_1", "args": [[-2, 1, -3, 4, -1, 2, 1, -5, 4]], "expected": 6},
        {"test_id": "pub_2", "args": [[5, -1, 5]], "expected": 9},
    ]

    cand_correct = textwrap.dedent(
        """\
        def max_subarray_sum(nums):
            if not nums:
                return 0
            best = nums[0]
            current = nums[0]
            for x in nums[1:]:
                current = x if x > current + x else current + x
                if current > best:
                    best = current
            return best
        """
    )
    cand_bug_all_negative = textwrap.dedent(
        """\
        def max_subarray_sum(nums):
            if not nums:
                return 0
            best = 0
            current = 0
            for x in nums:
                current = max(0, current + x)
                if current > best:
                    best = current
            return best
        """
    )
    cand_bug_empty_wrong_value = textwrap.dedent(
        """\
        def max_subarray_sum(nums):
            if not nums:
                return -1
            best = nums[0]
            current = nums[0]
            for x in nums[1:]:
                current = max(x, current + x)
                if current > best:
                    best = current
            return best
        """
    )
    cand_bug_magic_sentinel = textwrap.dedent(
        """\
        def max_subarray_sum(nums):
            if not nums:
                return 0
            if len(nums) == 1:
                return nums[0]
            best = -10**6
            current = 0
            for x in nums:
                current = max(x, current + x)
                if current > best:
                    best = current
            return best
        """
    )

    return {
        "problem_id": "demo_max_subarray_s_star",
        "problem_spec": problem_spec,
        "entry_point": "max_subarray_sum",
        "public_tests": public_tests,
        "candidates": [
            {"candidate_id": "cand_bug_all_negative", "code": cand_bug_all_negative},
            {"candidate_id": "cand_bug_empty_wrong", "code": cand_bug_empty_wrong_value},
            {"candidate_id": "cand_bug_magic_sentinel", "code": cand_bug_magic_sentinel},
            {"candidate_id": "cand_correct", "code": cand_correct},
        ],
        "reference_code": cand_correct,
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Fail-Closed Dispatcher
# ---------------------------------------------------------------------------


S_STAR_SCALER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Execution-Grounded Hybrid Test-Time Code Scaler combining S* (arXiv:2502.14382) "
            "parallel iterative debug + pairwise adaptive distinguishing-input tournament, "
            "CodeRM (arXiv:2501.01054) difficulty-conditioned unit-test scaling "
            "(easy->4, medium->10, hard->20, olympiad->32), and R2E-Gym (arXiv:2504.07164) "
            "hybrid execution-based + execution-free reranking in isolated python3 -I -B - "
            "sandboxes (0.0% base weight mutation)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "run_tests",
                        "scale_tests",
                        "tournament",
                        "demo",
                        "verify_receipt",
                    ],
                    "description": "Execution mode to invoke.",
                },
                "problem_id": {
                    "type": "string",
                    "description": "Identifier for the coding problem.",
                },
                "problem_spec": {
                    "type": "string",
                    "description": "Natural-language problem specification and constraints.",
                },
                "entry_point": {
                    "type": "string",
                    "description": "Target Python function name (omit for script stdin/stdout mode).",
                },
                "code": {
                    "type": "string",
                    "description": "Single candidate Python source code (for `run_tests`).",
                },
                "candidates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "candidate_id": {"type": "string"},
                            "code": {"type": "string"},
                            "ef_score_hint": {"type": "number"},
                        },
                        "required": ["code"],
                    },
                    "description": "List of candidate solutions for `tournament`.",
                },
                "public_tests": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "test_id": {"type": "string"},
                            "args": {
                                "type": "array",
                                "items": {"description": "Positional argument value (any JSON value)."},
                            },
                            "kwargs": {"type": "object"},
                            "expected": {},
                            "stdin_text": {"type": "string"},
                            "expected_stdout": {"type": "string"},
                        },
                    },
                    "description": "Public test cases.",
                },
                "reference_code": {
                    "type": "string",
                    "description": "Optional reference oracle code executed in isolated sandbox.",
                },
                "prior_pass_rates": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional prior pass rates for CodeRM difficulty scoring.",
                },
                "input_schema": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional argument type hints (e.g. ['list[int]', 'int']).",
                },
                "max_workers": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 64,
                    "description": "Parallel ThreadPoolExecutor workers (default: min(28, cpu_count)).",
                },
                "timeout_sec": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 60.0,
                    "description": "Per-sandbox wall-clock timeout in seconds.",
                },
                "max_debug_rounds": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 10,
                    "description": "Maximum Stage 1 iterative debug rounds.",
                },
                "receipt": {
                    "type": "object",
                    "description": "Receipt JSON object to verify (for `verify_receipt`).",
                },
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
}


def tool_s_star_coderm_scaler(mode: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fail-closed dispatcher backing `S_STAR_SCALER_TOOL_SCHEMA`."""
    p = dict(params) if isinstance(params, Mapping) else {}
    m = str(mode).strip()
    try:
        max_workers = int(p.get("max_workers", DEFAULT_MAX_WORKERS))
        if max_workers < 1 or max_workers > 64:
            return {"ok": False, "error": "max_workers must be between 1 and 64"}
        timeout_sec = float(p.get("timeout_sec", DEFAULT_TIMEOUT_SEC))
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0 or timeout_sec > 60.0:
            return {"ok": False, "error": "timeout_sec must be finite in (0, 60]"}

        if m == "run_tests":
            code = p.get("code")
            tests = p.get("public_tests", p.get("tests"))
            if not isinstance(code, str):
                return {"ok": False, "error": "Missing required string 'code'"}
            if not isinstance(tests, (list, tuple)):
                return {"ok": False, "error": "Missing required list 'public_tests'"}
            rep = run_candidate_on_tests(
                code,
                tests,
                entry_point=p.get("entry_point"),
                candidate_id=str(p.get("candidate_id", "cand_00")),
                timeout_sec=timeout_sec,
                max_workers=max_workers,
                per_test_isolation=bool(p.get("per_test_isolation", False)),
            )
            out: dict[str, Any] = {"ok": True, "mode": m, "result": rep.to_dict()}

        elif m == "scale_tests":
            spec = p.get("problem_spec")
            if not isinstance(spec, str) or not spec.strip():
                return {"ok": False, "error": "Missing required string 'problem_spec'"}
            scaled = scale_unit_tests_coderm(
                spec,
                entry_point=p.get("entry_point"),
                candidate_codes=p.get("candidate_codes"),
                reference_code=p.get("reference_code"),
                public_tests=p.get("public_tests"),
                prior_pass_rates=p.get("prior_pass_rates"),
                input_schema=p.get("input_schema"),
                seed=int(p.get("seed", DEFAULT_SEED)),
                timeout_sec=timeout_sec,
                max_workers=max_workers,
            )
            res_dict = scaled.to_dict()
            res_dict["tests"] = [t.to_dict() for t in scaled.tests]
            out = {"ok": True, "mode": m, "result": res_dict}

        elif m == "tournament":
            spec = p.get("problem_spec")
            ep = p.get("entry_point")
            cands = p.get("candidates")
            pub = p.get("public_tests")
            if not isinstance(spec, str) or not spec.strip():
                return {"ok": False, "error": "Missing required string 'problem_spec'"}
            if not isinstance(ep, str) or not ep.strip():
                return {"ok": False, "error": "Missing required string 'entry_point'"}
            if not isinstance(cands, (list, tuple)) or not cands:
                return {"ok": False, "error": "Missing required non-empty list 'candidates'"}
            if not isinstance(pub, (list, tuple)) or not pub:
                return {"ok": False, "error": "Missing required non-empty list 'public_tests'"}
            cfg = SStarConfig(
                max_workers=max_workers,
                timeout_sec=timeout_sec,
                max_debug_rounds=int(p.get("max_debug_rounds", DEFAULT_MAX_DEBUG_ROUNDS)),
                seed=int(p.get("seed", DEFAULT_SEED)),
            )
            scaler = SStarExecutionScaler(cfg)
            receipt = scaler.run_tournament(
                problem_spec=spec,
                entry_point=ep,
                public_tests=pub,
                candidates=cands,
                reference_code=p.get("reference_code"),
                input_schema=p.get("input_schema"),
                problem_id=str(p.get("problem_id", "problem_001")),
            )
            out = {"ok": True, "mode": m, "result": receipt}

        elif m == "demo":
            demo_spec = build_demo_tournament_spec()
            cfg = SStarConfig(
                max_workers=max_workers,
                timeout_sec=timeout_sec,
                seed=int(p.get("seed", DEFAULT_SEED)),
            )
            scaler = SStarExecutionScaler(cfg)
            receipt = scaler.run_tournament(
                problem_spec=demo_spec["problem_spec"],
                entry_point=demo_spec["entry_point"],
                public_tests=demo_spec["public_tests"],
                candidates=demo_spec["candidates"],
                reference_code=demo_spec["reference_code"],
                problem_id=demo_spec["problem_id"],
            )
            out = {"ok": True, "mode": m, "result": receipt}

        elif m == "verify_receipt":
            receipt = p.get("receipt")
            if not isinstance(receipt, Mapping):
                return {"ok": False, "error": "Missing required object 'receipt'"}
            ver = verify_s_star_receipt(receipt)
            out = {"ok": True, "mode": m, "result": ver}

        else:
            return {
                "ok": False,
                "error": (
                    f"Unsupported mode: {m!r}; expected one of: "
                    "run_tests, scale_tests, tournament, demo, verify_receipt"
                ),
            }

        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_s_star_coderm_scaler(args: Any) -> dict[str, Any]:
    """OpenAI tool-call JSON string or dict entrypoint (strictly fail-closed)."""
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
        if not isinstance(parsed, dict):
            return {"ok": False, "error": "JSON arguments must decode to an object"}
        payload = parsed
    elif isinstance(args, Mapping):
        payload = dict(args)
    else:
        return {"ok": False, "error": "Arguments must be a dict or JSON object string"}

    mode = payload.get("mode")
    if not isinstance(mode, str) or not mode.strip():
        return {"ok": False, "error": "Missing or non-string required argument 'mode'"}
    params = {k: v for k, v in payload.items() if k != "mode"}
    return tool_s_star_coderm_scaler(mode, params)


# ---------------------------------------------------------------------------
# CLI (`demo`, `tournament`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="s_star_coderm_execution_scaler",
        description=(
            "Execution-Grounded Hybrid Test-Time Code Scaler "
            "(S* + CodeRM + R2E-Gym, 0.0% base weight mutation)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run self-contained S* + CodeRM + R2E-Gym demo tournament (3 buggy + 1 correct).",
    )
    p_demo.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    p_demo.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    p_demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_demo.add_argument("--output", type=str, default=None, help="Optional JSON output file path.")

    p_tourn = sub.add_parser(
        "tournament",
        help="Run S* + CodeRM + R2E-Gym tournament from a JSON specification.",
    )
    src_group = p_tourn.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", type=str, help="Path to tournament specification JSON file.")
    src_group.add_argument("--input-json", type=str, help="Inline tournament specification JSON.")
    p_tourn.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    p_tourn.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    p_tourn.add_argument("--max-debug-rounds", type=int, default=DEFAULT_MAX_DEBUG_ROUNDS)
    p_tourn.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_tourn.add_argument("--output", type=str, default=None, help="Optional JSON output file path.")

    p_ver = sub.add_parser(
        "verify-receipt",
        help="Verify canonical SHA-256 integrity of a sealed S* scaler receipt.",
    )
    ver_group = p_ver.add_mutually_exclusive_group(required=True)
    ver_group.add_argument("--receipt", type=str, help="Path to receipt JSON file.")
    ver_group.add_argument("--receipt-json", type=str, help="Inline receipt JSON string.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(argv)

    if ns.command == "demo":
        spec = build_demo_tournament_spec()
        scaler = SStarExecutionScaler(
            SStarConfig(
                max_workers=ns.max_workers,
                timeout_sec=ns.timeout_sec,
                seed=ns.seed,
            )
        )
        receipt = scaler.run_tournament(
            problem_spec=spec["problem_spec"],
            entry_point=spec["entry_point"],
            public_tests=spec["public_tests"],
            candidates=spec["candidates"],
            reference_code=spec["reference_code"],
            problem_id=spec["problem_id"],
        )
        text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)
        if ns.output:
            Path(ns.output).write_text(text + "\n", encoding="utf-8")
        sys.stdout.write(text + "\n")
        return 0

    if ns.command == "tournament":
        if ns.input:
            raw_text = Path(ns.input).read_text(encoding="utf-8")
        else:
            raw_text = ns.input_json
        payload = json.loads(raw_text)
        scaler = SStarExecutionScaler(
            SStarConfig(
                max_workers=ns.max_workers,
                timeout_sec=ns.timeout_sec,
                max_debug_rounds=ns.max_debug_rounds,
                seed=ns.seed,
            )
        )
        receipt = scaler.run_tournament(
            problem_spec=payload["problem_spec"],
            entry_point=payload["entry_point"],
            public_tests=payload["public_tests"],
            candidates=payload["candidates"],
            reference_code=payload.get("reference_code"),
            input_schema=payload.get("input_schema"),
            problem_id=str(payload.get("problem_id", "cli_tournament")),
        )
        text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False)
        if ns.output:
            Path(ns.output).write_text(text + "\n", encoding="utf-8")
        sys.stdout.write(text + "\n")
        return 0

    if ns.command == "verify-receipt":
        if ns.receipt:
            raw_text = Path(ns.receipt).read_text(encoding="utf-8")
        else:
            raw_text = ns.receipt_json
        receipt = json.loads(raw_text)
        ver = verify_s_star_receipt(receipt)
        sys.stdout.write(json.dumps(ver, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if ver["valid"] else 1

    return 2

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA = S_STAR_SCALER_TOOL_SCHEMA


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher delegating to `tool_s_star_coderm_scaler`."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "demo")
        res = tool_s_star_coderm_scaler(act, p)
        return _exocore_json_sanitize(res)
    except Exception as exc:
        return {"ok": False, "engine": "s_star_coderm_execution_scaler", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
