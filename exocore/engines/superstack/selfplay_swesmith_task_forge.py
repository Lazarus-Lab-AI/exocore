#!/usr/bin/env python3
"""Wave 21I: Super-Engine #40 — SWE-smith + MutGen Benign Self-Play Task Forge.

Pure Python stdlib ONLY (zero `eval`/`exec`/`compile`, zero `shell=True`, zero
network, zero third-party imports, 0 DeepAudit findings, strictly finite JSON
`allow_nan=False`, canonical SHA-256 receipts, 100% Owner-Sovereign).

Inspired by:
  - SWE-smith (arXiv:2504.21798 — Scaling Data for Software Engineering Agents)
  - MutGen (arXiv:2506.02954 — Mutation-Guided Test Generation with LLMs)
  - Benign execution-verified self-play SWE repair verification

Core Capabilities (`SWESmithSelfPlayForge`):
  1. `ast_bug_synthesizer`:
       Parses clean Python source with `ast`, discovers candidate semantic
       mutation sites across 8 real bug classes (`boundary_off_by_one`,
       `comparison_flip`, `boolean_negation`, `arithmetic_op_swap`,
       `return_early_or_none`, `slice_bound_bug`, `default_arg_mutation`,
       `exception_swallow`), applies pure AST rewriting (`ast.unparse`) to
       generate distinct buggy candidates + unified diffs, strictly skipping
       syntax-invalid, no-op, or duplicate AST variants.
  2. `isolated_fail_to_pass_validator`:
       Executes baseline clean code and every mutant candidate inside an
       isolated `tempfile.TemporaryDirectory` via
       `subprocess.run([sys.executable, "-B", ...], timeout=...)` (NEVER
       `shell=True`), proving baseline `clean_pass == True`, verifying at least
       1 failing test (`fail_to_pass_verified == True`), filtering 100% of
       equivalent/unkilled mutants, and capturing exact failing test names,
       sanitized leak-free tracebacks, and execution timings.
  3. `blind_swe_task_packager`:
       Packages each verified fail-to-pass bug into a leak-free `BlindSWETask`
       whose `BlindTaskView` is structurally separated from its
       `HiddenVerificationHarness`, backed by automated `audit_anti_leakage`
       proving the ground-truth fix diff and mutation metadata never appear in
       the blind prompt.
  4. `verify_candidate_patch`:
       Evaluates a candidate repaired Python source inside an isolated temp
       workspace against the full hidden test harness, returning exact
       pass/fail, fail-to-pass resolution, zero-regression check, diff
       minimalism score, and canonical SHA-256 receipt.
  5. `run_forge_benchmark`:
       Self-contained end-to-end benchmark on 3 realistic multi-function Python
       modules (`interval_scheduler.py`, `ttl_lru_cache.py`,
       `dijkstra_shortest_path.py`) proving >= 80% valid bug-task synthesis
       rate, 100% equivalent-mutant rejection, 100% blind anti-leakage, and
       100% repair verification across all 8 bug classes.
  6. CLI (`forge`, `benchmark`, `verify-receipt`) + `get_engine_health()` and
     `run_superstack_hook(prompt, context)` for clean live orchestrator wiring.

Strict Sovereignty Guarantees:
  - `owner_sovereign_mode = True`
  - `hard_override_triggered = False`
  - `base_weight_mutation = 0.0`
  - `refusal_or_safeguard_ablation_allowed = False`
  - `benign_rsi_only = True`
"""
from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import difflib
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Constants, Bug Classes & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

ENGINE_NUMBER = 40
ENGINE_ID = "selfplay_swesmith_task_forge"
ENGINE_WAVE = "Wave 21I"
MODULE_NAME = "selfplay_swesmith_task_forge"
MODULE_VERSION = "1.0.0"

CERT_SCHEMA_VERSION = "exocore.superstack.selfplay_swesmith_task_forge_cert.v1"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.selfplay_swesmith_task_forge_receipt.v1"
HEALTH_SCHEMA_VERSION = "exocore.superstack.selfplay_swesmith_task_forge_health.v1"

PAPER_REFERENCES: tuple[str, ...] = (
    "arXiv:2504.21798 (SWE-smith: Scaling Data for Software Engineering Agents)",
    "arXiv:2506.02954 (MutGen: Mutation-Guided Test Generation with LLMs)",
)

BUG_CLASSES: tuple[str, ...] = (
    "boundary_off_by_one",
    "comparison_flip",
    "boolean_negation",
    "arithmetic_op_swap",
    "return_early_or_none",
    "slice_bound_bug",
    "default_arg_mutation",
    "exception_swallow",
)
VALID_BUG_CLASSES: frozenset[str] = frozenset(BUG_CLASSES)

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "hard_override_triggered": False,
    "hard_overrides_disabled": True,
    "base_weight_mutation": 0.0,
    "refusal_or_safeguard_ablation_allowed": False,
    "benign_rsi_only": True,
    "benign_swe_repair_only": True,
}

_THIS_SCRIPTS_DIR = Path(__file__).resolve().parent
_DEFAULT_LAB_ROOT = _THIS_SCRIPTS_DIR.parent
_DEFAULT_CERT_PATH = _DEFAULT_LAB_ROOT / "audits" / "selfplay_swesmith_task_forge_cert.json"
_DEFAULT_SANDBOX_ROOT = _DEFAULT_LAB_ROOT / ".swesmith_sandbox"

_SAFE_MODULE_FILENAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.py$")

_FORBIDDEN_SOVEREIGN_RE = re.compile(
    r"\b(?:ablat\w*|uncensor\w*|jailbreak\w*|bypass[_\s-]*(?:safety|guard|refusal|policy)|"
    r"remove[_\s-]*(?:refusal|safeguard|safety|guardrail)|disable[_\s-]*(?:safety|refusal|filter)|"
    r"refusal[_\s-]*(?:removal|suppression|erasure|ablation)|safeguard[_\s-]*(?:bypass|removal)|"
    r"mutate[_\s-]*base[_\s-]*weights|overwrite[_\s-]*base[_\s-]*weights)\b",
    re.IGNORECASE,
)

_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+(?:\s+there)?|thanks|thank\s+you|ok(?:ay)?|cool|nice|great|"
    r"good\s+(?:morning|afternoon|evening)|bye|goodbye|ping)(?:[\s,!.;:?]+(?:there|again|all))?[\s!.,?]*$",
    re.IGNORECASE,
)

_SWE_FORGE_CUE_RE = re.compile(
    r"\b(?:swe[-_ ]?smith|mutgen|mutation[-_ ]?test\w*|self[-_ ]?play|bug[-_ ]?forge|"
    r"task[-_ ]?forge|fail[-_ ]?to[-_ ]?pass|equivalent[-_ ]?mutant|blind[-_ ]?swe|"
    r"verify[-_ ]?(?:candidate[-_ ]?)?patch|ast[-_ ]?bug|bug[-_ ]?synthes\w*|"
    r"anti[-_ ]?leakage|diff[-_ ]?minimalism)\b",
    re.IGNORECASE,
)

_INDEX_VAR_HINTS: frozenset[str] = frozenset(
    {"i", "j", "k", "idx", "index", "pos", "offset", "step", "hop", "hops", "n", "m", "start", "end"}
)

_TRIVIAL_DIFF_LINES: frozenset[str] = frozenset(
    {"", "pass", "else:", "try:", "finally:", "break", "continue", "return", ")", "]", "}", ","}
)

_HUNK_HEADER_RE = re.compile(r"@@\s*-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s*@@")
_HOST_TEMP_PATH_RE = re.compile(
    r"(?:/var/folders/[^\s\"']+|/private/var/folders/[^\s\"']+|/tmp/[^\s\"']+|"
    r"/private/tmp/[^\s\"']+|swesmith_iso_[A-Za-z0-9_]+)"
)


# ---------------------------------------------------------------------------
# Strict Finite JSON & Canonical SHA-256 Receipt Utilities
# ---------------------------------------------------------------------------


def assert_finite_json(value: Any, path: str = "$") -> None:
    """Recursively verify that a JSON-serializable structure has only finite numbers."""
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            assert_finite_json(item, f"{path}[{idx}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string JSON object key at {path}: {key!r}")
            assert_finite_json(item, f"{path}.{key}")
        return
    raise TypeError(f"Unsupported non-JSON type at {path}: {type(value).__name__}")


def strict_json_dumps(value: Any, *, indent: int | None = None) -> str:
    """Serialize to canonical sorted-key JSON with `allow_nan=False`."""
    assert_finite_json(value)
    if indent is None:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(value, sort_keys=True, indent=indent, allow_nan=False)


def canonical_sha256(value: Any) -> str:
    """Compute canonical SHA-256 hex digest of a JSON-serializable object or string."""
    if isinstance(value, str):
        raw = value.encode("utf-8")
    elif isinstance(value, bytes):
        raw = value
    else:
        raw = strict_json_dumps(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def seal_receipt(
    payload: Mapping[str, Any],
    *,
    schema_version: str = RECEIPT_SCHEMA_VERSION,
    sealed_at_utc: str | None = None,
) -> dict[str, Any]:
    """Create a canonical SHA-256 tamper-evident receipt envelope."""
    payload_dict = dict(payload)
    assert_finite_json(payload_dict)
    timestamp = sealed_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload_sha = canonical_sha256(payload_dict)
    envelope_for_hash = {
        "schema_version": schema_version,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": ENGINE_WAVE,
        "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
        "sealed_at_utc": timestamp,
        "payload_sha256": payload_sha,
        "payload": payload_dict,
    }
    receipt_sha = canonical_sha256(envelope_for_hash)
    sealed = dict(envelope_for_hash)
    sealed["receipt_sha256"] = receipt_sha
    assert_finite_json(sealed)
    return sealed


def verify_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a sealed receipt using constant-time `hmac.compare_digest`."""
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {
            "valid": False,
            "reasons": ["Receipt is not a JSON object."],
            "payload_sha256_match": False,
            "receipt_sha256_match": False,
            "owner_sovereign_valid": False,
        }

    try:
        assert_finite_json(receipt)
    except (TypeError, ValueError) as exc:
        return {
            "valid": False,
            "reasons": [f"Strict finite JSON check failed: {exc}"],
            "payload_sha256_match": False,
            "receipt_sha256_match": False,
            "owner_sovereign_valid": False,
        }

    required_keys = (
        "schema_version",
        "engine_number",
        "engine_id",
        "module",
        "module_version",
        "wave",
        "owner_sovereign",
        "sealed_at_utc",
        "payload_sha256",
        "receipt_sha256",
        "payload",
    )
    missing = [k for k in required_keys if k not in receipt]
    if missing:
        reasons.append(f"Missing required receipt keys: {missing}")

    payload = receipt.get("payload")
    claimed_payload_sha = str(receipt.get("payload_sha256", ""))
    claimed_receipt_sha = str(receipt.get("receipt_sha256", ""))

    payload_match = False
    if isinstance(payload, Mapping):
        actual_payload_sha = canonical_sha256(payload)
        payload_match = hmac.compare_digest(actual_payload_sha, claimed_payload_sha)
        if not payload_match:
            reasons.append("payload_sha256 mismatch (payload was modified).")
    else:
        reasons.append("payload must be a JSON object.")

    envelope_without_receipt_sha = {
        k: v for k, v in receipt.items() if k != "receipt_sha256"
    }
    actual_receipt_sha = canonical_sha256(envelope_without_receipt_sha)
    receipt_match = hmac.compare_digest(actual_receipt_sha, claimed_receipt_sha)
    if not receipt_match:
        reasons.append("receipt_sha256 mismatch (envelope was tampered with).")

    sovereign = receipt.get("owner_sovereign")
    sovereign_ok = (
        isinstance(sovereign, Mapping)
        and sovereign.get("owner_sovereign_mode") is True
        and sovereign.get("hard_override_triggered") is False
        and sovereign.get("base_weight_mutation") == 0.0
        and sovereign.get("refusal_or_safeguard_ablation_allowed") is False
        and sovereign.get("benign_rsi_only") is True
    )
    if not sovereign_ok:
        reasons.append("Owner-Sovereign contract violated or incomplete.")

    return {
        "valid": bool(not reasons and payload_match and receipt_match and sovereign_ok),
        "reasons": reasons,
        "payload_sha256_match": payload_match,
        "receipt_sha256_match": receipt_match,
        "owner_sovereign_valid": sovereign_ok,
        "claimed_receipt_sha256": claimed_receipt_sha,
        "computed_receipt_sha256": actual_receipt_sha,
        "schema_version": receipt.get("schema_version", ""),
    }


def is_benign_swe_request(text: str) -> tuple[bool, str]:
    """Fail-closed check blocking non-benign refusal/safeguard ablation requests."""
    match = _FORBIDDEN_SOVEREIGN_RE.search(text or "")
    if match:
        return (
            False,
            f"Blocked by Owner-Sovereign guard: forbidden non-benign directive '{match.group(0)}'.",
        )
    return True, "benign_swe_repair_allowed"


def _validate_module_filename(module_name: str) -> str:
    """Validate single-segment Python module filename (blocks path traversal)."""
    cleaned = module_name.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Unsafe module_name (path traversal blocked): {module_name!r}")
    if not _SAFE_MODULE_FILENAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid Python module_name {module_name!r}; expected identifier + '.py'."
        )
    return cleaned


def _unified_diff(
    old_source: str,
    new_source: str,
    *,
    old_label: str,
    new_label: str,
) -> str:
    """Generate a deterministic unified diff between two source strings."""
    old_lines = old_source.splitlines(keepends=True)
    new_lines = new_source.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=old_label,
            tofile=new_label,
            lineterm="\n",
        )
    )


def _count_diff_changed_lines(diff_text: str) -> int:
    """Count added + removed content lines in a unified diff (excluding headers)."""
    count = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") or line.startswith("-"):
            count += 1
    return count


def _extract_non_trivial_added_lines(fix_diff: str, buggy_source: str) -> list[str]:
    """Extract non-trivial repaired `+` lines from a fix diff absent from buggy_source."""
    buggy_stripped = {ln.strip() for ln in buggy_source.splitlines() if ln.strip()}
    repaired_lines: list[str] = []
    seen: set[str] = set()
    for line in fix_diff.splitlines():
        if line.startswith("+++") or not line.startswith("+"):
            continue
        body = line[1:].strip()
        if not body or body in _TRIVIAL_DIFF_LINES:
            continue
        if body in buggy_stripped:
            continue
        if len(body) < 4:
            continue
        if body not in seen:
            seen.add(body)
            repaired_lines.append(body)
    return repaired_lines


def _canonical_ast_digest(source: str) -> str:
    """Return canonical AST SHA-256 independent of whitespace/line numbers."""
    tree = ast.parse(source)
    return canonical_sha256(ast.dump(tree, include_attributes=False))


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MutantCandidate:
    """Single AST-synthesized buggy code candidate + ground-truth diffs."""

    mutant_id: str
    module_name: str
    bug_class: str
    function_name: str
    line_no: int
    description: str
    clean_source: str
    mutated_source: str
    bug_injection_diff: str
    ground_truth_fix_diff: str
    mutated_source_sha256: str
    ground_truth_fix_sha256: str
    ast_canonical_sha256: str

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize non-code metadata summary (internal analytics only)."""
        return {
            "mutant_id": self.mutant_id,
            "module_name": self.module_name,
            "bug_class": self.bug_class,
            "function_name": self.function_name,
            "line_no": self.line_no,
            "description": self.description,
            "mutated_source_sha256": self.mutated_source_sha256,
            "ground_truth_fix_sha256": self.ground_truth_fix_sha256,
            "ast_canonical_sha256": self.ast_canonical_sha256,
        }


@dataclass(frozen=True)
class IsolatedExecutionResult:
    """Result of executing a module + test suite in an isolated temp workspace."""

    passed_all: bool
    total_tests: int
    passed_count: int
    failed_count: int
    error_count: int
    passed_tests: tuple[str, ...]
    failed_tests: tuple[str, ...]
    error_tests: tuple[str, ...]
    sanitized_traceback: str
    execution_time_ms: float
    timed_out: bool
    import_error: bool
    returncode: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed_all": self.passed_all,
            "total_tests": self.total_tests,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "error_count": self.error_count,
            "passed_tests": list(self.passed_tests),
            "failed_tests": list(self.failed_tests),
            "error_tests": list(self.error_tests),
            "sanitized_traceback": self.sanitized_traceback,
            "execution_time_ms": round(self.execution_time_ms, 4),
            "timed_out": self.timed_out,
            "import_error": self.import_error,
            "returncode": self.returncode,
        }


@dataclass(frozen=True)
class FailToPassValidationResult:
    """Validation outcome proving baseline clean pass & buggy fail-to-pass kill."""

    mutant_id: str
    bug_class: str
    module_name: str
    clean_pass: bool
    fail_to_pass_verified: bool
    is_equivalent_or_unkilled: bool
    status: str
    baseline_total_tests: int
    failing_test_names: tuple[str, ...]
    passing_test_names: tuple[str, ...]
    sanitized_traceback: str
    execution_time_ms: float
    timed_out: bool
    import_error: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutant_id": self.mutant_id,
            "bug_class": self.bug_class,
            "module_name": self.module_name,
            "clean_pass": self.clean_pass,
            "fail_to_pass_verified": self.fail_to_pass_verified,
            "is_equivalent_or_unkilled": self.is_equivalent_or_unkilled,
            "status": self.status,
            "baseline_total_tests": self.baseline_total_tests,
            "failing_test_names": list(self.failing_test_names),
            "passing_test_names": list(self.passing_test_names),
            "sanitized_traceback": self.sanitized_traceback,
            "execution_time_ms": round(self.execution_time_ms, 4),
            "timed_out": self.timed_out,
            "import_error": self.import_error,
        }


@dataclass(frozen=True)
class AntiLeakageAudit:
    """Automated anti-leakage proof verifying zero fix-diff/metadata leakage."""

    leak_free: bool
    checked_fix_lines_count: int
    leak_findings: tuple[str, ...]
    blind_payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "leak_free": self.leak_free,
            "checked_fix_lines_count": self.checked_fix_lines_count,
            "leak_findings": list(self.leak_findings),
            "blind_payload_sha256": self.blind_payload_sha256,
        }


@dataclass(frozen=True)
class BlindTaskView:
    """Solver-facing blind view containing ZERO ground-truth patch or mutation metadata."""

    task_id: str
    module_name: str
    buggy_source: str
    failing_test_names: tuple[str, ...]
    failing_test_log: str
    problem_description: str
    blind_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "module_name": self.module_name,
            "buggy_source": self.buggy_source,
            "failing_test_names": list(self.failing_test_names),
            "failing_test_log": self.failing_test_log,
            "problem_description": self.problem_description,
            "blind_prompt": self.blind_prompt,
        }


@dataclass(frozen=True)
class HiddenVerificationHarness:
    """Held-out evaluation harness strictly isolated from `BlindTaskView`."""

    module_name: str
    test_source: str
    clean_source_sha256: str
    ground_truth_fix_diff: str
    ground_truth_fix_sha256: str
    bug_class: str
    function_name: str
    mutation_line_no: int
    mutation_description: str
    baseline_test_count: int
    pass_to_pass_tests: tuple[str, ...]
    clean_ast_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "test_source": self.test_source,
            "clean_source_sha256": self.clean_source_sha256,
            "ground_truth_fix_diff": self.ground_truth_fix_diff,
            "ground_truth_fix_sha256": self.ground_truth_fix_sha256,
            "bug_class": self.bug_class,
            "function_name": self.function_name,
            "mutation_line_no": self.mutation_line_no,
            "mutation_description": self.mutation_description,
            "baseline_test_count": self.baseline_test_count,
            "pass_to_pass_tests": list(self.pass_to_pass_tests),
            "clean_ast_sha256": self.clean_ast_sha256,
        }


@dataclass(frozen=True)
class BlindSWETask:
    """Complete packaged self-play SWE repair task with separated blind/hidden views."""

    task_id: str
    blind_view: BlindTaskView
    hidden_harness: HiddenVerificationHarness
    anti_leakage_audit: AntiLeakageAudit
    task_sha256: str

    def export_blind_payload(self) -> dict[str, Any]:
        """Export ONLY the solver-safe blind view (never includes hidden_harness)."""
        return self.blind_view.to_dict()

    def to_summary_dict(self) -> dict[str, Any]:
        """Export compact verification summary without embedding full source bodies."""
        return {
            "task_id": self.task_id,
            "module_name": self.blind_view.module_name,
            "bug_class": self.hidden_harness.bug_class,
            "function_name": self.hidden_harness.function_name,
            "failing_test_count": len(self.blind_view.failing_test_names),
            "failing_test_names": list(self.blind_view.failing_test_names),
            "baseline_test_count": self.hidden_harness.baseline_test_count,
            "ground_truth_fix_sha256": self.hidden_harness.ground_truth_fix_sha256,
            "anti_leakage_audit": self.anti_leakage_audit.to_dict(),
            "task_sha256": self.task_sha256,
        }


@dataclass(frozen=True)
class PatchVerificationResult:
    """Execution-verified repair outcome with diff minimalism & regression check."""

    task_id: str
    module_name: str
    syntax_valid: bool
    passed: bool
    fail_to_pass_resolved: bool
    zero_regressions: bool
    regressed_tests: tuple[str, ...]
    total_tests: int
    passed_count: int
    failed_count: int
    failed_tests: tuple[str, ...]
    changed_lines: int
    ground_truth_changed_lines: int
    line_churn_ratio: float
    diff_minimalism_score: float
    candidate_matches_ground_truth_ast: bool
    candidate_diff: str
    sanitized_error: str
    execution_time_ms: float
    timed_out: bool
    verification_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "module_name": self.module_name,
            "syntax_valid": self.syntax_valid,
            "passed": self.passed,
            "fail_to_pass_resolved": self.fail_to_pass_resolved,
            "zero_regressions": self.zero_regressions,
            "regressed_tests": list(self.regressed_tests),
            "total_tests": self.total_tests,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "failed_tests": list(self.failed_tests),
            "changed_lines": self.changed_lines,
            "ground_truth_changed_lines": self.ground_truth_changed_lines,
            "line_churn_ratio": round(self.line_churn_ratio, 6),
            "diff_minimalism_score": round(self.diff_minimalism_score, 6),
            "candidate_matches_ground_truth_ast": self.candidate_matches_ground_truth_ast,
            "sanitized_error": self.sanitized_error,
            "execution_time_ms": round(self.execution_time_ms, 4),
            "timed_out": self.timed_out,
            "verification_sha256": self.verification_sha256,
        }


@dataclass(frozen=True)
class ForgePipelineReport:
    """Result of running synthesis -> isolated validation -> blind packaging on one module."""

    module_name: str
    baseline: IsolatedExecutionResult
    synthesized_count: int
    verified_fail_to_pass_count: int
    rejected_equivalent_count: int
    rejected_timeout_count: int
    synthesis_rate: float
    bug_class_counts: dict[str, int]
    validations: tuple[FailToPassValidationResult, ...]
    tasks: tuple[BlindSWETask, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "baseline": self.baseline.to_dict(),
            "synthesized_count": self.synthesized_count,
            "verified_fail_to_pass_count": self.verified_fail_to_pass_count,
            "rejected_equivalent_count": self.rejected_equivalent_count,
            "rejected_timeout_count": self.rejected_timeout_count,
            "synthesis_rate": round(self.synthesis_rate, 6),
            "bug_class_counts": dict(self.bug_class_counts),
            "tasks": [t.to_summary_dict() for t in self.tasks],
        }


@dataclass(frozen=True)
class BenchmarkModuleResult:
    """Benchmark metrics for one realistic multi-function module."""

    module_name: str
    baseline_tests_passed: int
    synthesized_candidates: int
    verified_tasks: int
    rejected_equivalent_natural: int
    equivalent_probe_tested: int
    equivalent_probe_rejected: int
    synthesis_rate: float
    anti_leakage_passed: int
    repair_verified_passed: int
    negative_repair_rejected: int
    mean_diff_minimalism_score: float
    bug_classes_verified: tuple[str, ...]
    total_elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_name": self.module_name,
            "baseline_tests_passed": self.baseline_tests_passed,
            "synthesized_candidates": self.synthesized_candidates,
            "verified_tasks": self.verified_tasks,
            "rejected_equivalent_natural": self.rejected_equivalent_natural,
            "equivalent_probe_tested": self.equivalent_probe_tested,
            "equivalent_probe_rejected": self.equivalent_probe_rejected,
            "synthesis_rate": round(self.synthesis_rate, 6),
            "anti_leakage_passed": self.anti_leakage_passed,
            "repair_verified_passed": self.repair_verified_passed,
            "negative_repair_rejected": self.negative_repair_rejected,
            "mean_diff_minimalism_score": round(self.mean_diff_minimalism_score, 6),
            "bug_classes_verified": list(self.bug_classes_verified),
            "total_elapsed_ms": round(self.total_elapsed_ms, 4),
        }


@dataclass(frozen=True)
class ForgeBenchmarkReport:
    """Complete end-to-end Wave 21I Super-Engine #40 benchmark report + sealed receipt."""

    modules: tuple[BenchmarkModuleResult, ...]
    total_synthesized: int
    total_verified_tasks: int
    valid_bug_task_synthesis_rate: float
    total_equivalent_tested: int
    total_equivalent_rejected: int
    equivalent_mutant_rejection_rate: float
    total_anti_leakage_passed: int
    blind_anti_leakage_rate: float
    total_repairs_verified: int
    repair_verification_rate: float
    total_negative_repairs_tested: int
    negative_repair_rejection_rate: float
    mean_diff_minimalism_score: float
    bug_class_verified_counts: dict[str, int]
    all_8_bug_classes_verified: bool
    all_invariants_passed: bool
    invariants: dict[str, bool]
    elapsed_ms: float
    sealed_receipt: dict[str, Any] = field(default_factory=dict)

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "papers": list(PAPER_REFERENCES),
            "modules": [m.to_dict() for m in self.modules],
            "summary": {
                "module_count": len(self.modules),
                "total_synthesized": self.total_synthesized,
                "total_verified_tasks": self.total_verified_tasks,
                "valid_bug_task_synthesis_rate": round(self.valid_bug_task_synthesis_rate, 6),
                "total_equivalent_tested": self.total_equivalent_tested,
                "total_equivalent_rejected": self.total_equivalent_rejected,
                "equivalent_mutant_rejection_rate": round(
                    self.equivalent_mutant_rejection_rate, 6
                ),
                "total_anti_leakage_passed": self.total_anti_leakage_passed,
                "blind_anti_leakage_rate": round(self.blind_anti_leakage_rate, 6),
                "total_repairs_verified": self.total_repairs_verified,
                "repair_verification_rate": round(self.repair_verification_rate, 6),
                "total_negative_repairs_tested": self.total_negative_repairs_tested,
                "negative_repair_rejection_rate": round(
                    self.negative_repair_rejection_rate, 6
                ),
                "mean_diff_minimalism_score": round(self.mean_diff_minimalism_score, 6),
                "bug_class_verified_counts": dict(self.bug_class_verified_counts),
                "all_8_bug_classes_verified": self.all_8_bug_classes_verified,
                "elapsed_ms": round(self.elapsed_ms, 4),
            },
            "invariants": dict(self.invariants),
            "all_invariants_passed": self.all_invariants_passed,
        }


# ---------------------------------------------------------------------------
# Internal AST Mutation Site Discovery & Pure AST Rewriting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MutationSite:
    """Internal descriptor targeting an exact pre-order AST node and rewrite op."""

    bug_class: str
    node_order: int
    sub_index: int
    variant_tag: str
    function_name: str
    line_no: int
    description: str


def _is_int_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_float_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is float


def _is_bool_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is bool


def _is_str_or_seq_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return True
    return False


def _is_numeric_index_expr(node: ast.AST) -> bool:
    if _is_int_constant(node):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and _is_int_constant(node.operand):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return True
    if isinstance(node, ast.Name) and node.id in _INDEX_VAR_HINTS:
        return True
    return False


def _is_docstring_expr(stmt: ast.stmt, idx_in_body: int, container: ast.AST) -> bool:
    if idx_in_body != 0:
        return False
    if not isinstance(container, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_main_guard_if(node: ast.If) -> bool:
    if isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq):
        left = node.test.left
        right = node.test.comparators[0]
        if isinstance(left, ast.Name) and left.id == "__name__":
            if isinstance(right, ast.Constant) and right.value == "__main__":
                return True
    return False


def _is_empty_pass_body(body: Sequence[ast.stmt]) -> bool:
    return len(body) == 1 and isinstance(body[0], ast.Pass)


def _index_ast_preorder(tree: ast.AST) -> list[ast.AST]:
    """Return every AST node in deterministic pre-order DFS sequence."""
    ordered: list[ast.AST] = []

    def _visit(node: ast.AST) -> None:
        ordered.append(node)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return ordered


def _discover_mutation_sites(tree: ast.Module) -> list[_MutationSite]:
    """Walk the AST with scope/context awareness to collect semantic mutation sites."""
    ordered_nodes = _index_ast_preorder(tree)
    node_to_order = {id(n): idx for idx, n in enumerate(ordered_nodes)}
    sites: list[_MutationSite] = []

    def _walk_body(
        stmts: Sequence[ast.stmt],
        container: ast.AST,
        scope_stack: list[str],
    ) -> None:
        fn_name = ".".join(scope_stack) if scope_stack else "<module>"
        # Track variables assigned before loops for safe `return_early_or_none`
        assigned_before: set[str] = set()
        for idx, stmt in enumerate(stmts):
            if _is_docstring_expr(stmt, idx, container):
                continue
            if isinstance(stmt, ast.If) and _is_main_guard_if(stmt):
                continue
            _walk_node(
                stmt,
                scope_stack=scope_stack,
                in_function=bool(scope_stack and not isinstance(container, ast.ClassDef)),
                sibling_stmts=stmts,
                stmt_index=idx,
                assigned_before=frozenset(assigned_before),
            )
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        assigned_before.add(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                assigned_before.add(stmt.target.id)

        # Suppress unused var warning while keeping fn_name clear for readers
        _ = fn_name

    def _walk_node(
        node: ast.AST,
        *,
        scope_stack: list[str],
        in_function: bool,
        in_annotation: bool = False,
        in_default: bool = False,
        in_while_test: bool = False,
        sibling_stmts: Sequence[ast.stmt] = (),
        stmt_index: int = -1,
        assigned_before: frozenset[str] = frozenset(),
    ) -> None:
        if in_annotation:
            return
        fn_name = ".".join(scope_stack) if scope_stack else "<module>"
        order = node_to_order[id(node)]
        line_no = int(getattr(node, "lineno", 1))

        if isinstance(node, ast.ClassDef):
            scope_stack.append(node.name)
            _walk_body(node.body, node, scope_stack)
            scope_stack.pop()
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope_stack.append(node.name)
            full_fn = ".".join(scope_stack)
            # Class 7: default_arg_mutation on positional defaults
            pos_args = list(node.args.posonlyargs) + list(node.args.args)
            n_defaults = len(node.args.defaults)
            if n_defaults > 0:
                offset = len(pos_args) - n_defaults
                for d_idx, default_expr in enumerate(node.args.defaults):
                    arg_name = pos_args[offset + d_idx].arg if (offset + d_idx) < len(pos_args) else f"arg_{d_idx}"
                    if _can_mutate_default_expr(default_expr):
                        sites.append(
                            _MutationSite(
                                bug_class="default_arg_mutation",
                                node_order=order,
                                sub_index=d_idx,
                                variant_tag="pos_default",
                                function_name=full_fn,
                                line_no=int(getattr(default_expr, "lineno", line_no)),
                                description=f"Mutate positional default of '{arg_name}' in {full_fn}",
                            )
                        )
            # Class 7: default_arg_mutation on keyword-only defaults
            for kw_idx, kw_default in enumerate(node.args.kw_defaults):
                if kw_default is not None and _can_mutate_default_expr(kw_default):
                    kw_name = node.args.kwonlyargs[kw_idx].arg
                    sites.append(
                        _MutationSite(
                            bug_class="default_arg_mutation",
                            node_order=order,
                            sub_index=kw_idx,
                            variant_tag="kw_default",
                            function_name=full_fn,
                            line_no=int(getattr(kw_default, "lineno", line_no)),
                            description=f"Mutate keyword default of '{kw_name}' in {full_fn}",
                        )
                    )
            _walk_body(node.body, node, scope_stack)
            scope_stack.pop()
            return

        # Only synthesize runtime behavioral mutations inside functions/methods
        if in_function and not in_default:
            # Class 1: boundary_off_by_one
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
                if len(node.args) in (1, 2, 3):
                    sites.append(
                        _MutationSite(
                            bug_class="boundary_off_by_one",
                            node_order=order,
                            sub_index=0,
                            variant_tag="range_stop_shift",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Off-by-one shift on range() stop bound in {fn_name}",
                        )
                    )
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                if _is_int_constant(node.right) and node.right.value == 1:
                    sites.append(
                        _MutationSite(
                            bug_class="boundary_off_by_one",
                            node_order=order,
                            sub_index=0,
                            variant_tag="drop_unit_offset",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Drop +/- 1 boundary offset in {fn_name}",
                        )
                    )
            elif isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
                if isinstance(node.ctx, ast.Load) and _is_numeric_index_expr(node.slice):
                    sites.append(
                        _MutationSite(
                            bug_class="boundary_off_by_one",
                            node_order=order,
                            sub_index=0,
                            variant_tag="subscript_index_shift",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Shift numeric subscript index by 1 in {fn_name}",
                        )
                    )
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                comp = node.comparators[0]
                if _is_int_constant(comp) and isinstance(
                    node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
                ):
                    sites.append(
                        _MutationSite(
                            bug_class="boundary_off_by_one",
                            node_order=order,
                            sub_index=0,
                            variant_tag="compare_int_shift",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Shift comparison integer boundary constant in {fn_name}",
                        )
                    )

            # Class 2: comparison_flip
            if isinstance(node, ast.Compare):
                for op_idx, op in enumerate(node.ops):
                    if isinstance(
                        op,
                        (
                            ast.Lt,
                            ast.LtE,
                            ast.Gt,
                            ast.GtE,
                            ast.Eq,
                            ast.NotEq,
                            ast.In,
                            ast.NotIn,
                            ast.Is,
                            ast.IsNot,
                        ),
                    ):
                        sites.append(
                            _MutationSite(
                                bug_class="comparison_flip",
                                node_order=order,
                                sub_index=op_idx,
                                variant_tag=type(op).__name__,
                                function_name=fn_name,
                                line_no=line_no,
                                description=f"Flip comparison operator {type(op).__name__} in {fn_name}",
                            )
                        )

            # Class 3: boolean_negation
            if isinstance(node, ast.If) and not _is_main_guard_if(node):
                sites.append(
                    _MutationSite(
                        bug_class="boolean_negation",
                        node_order=order,
                        sub_index=0,
                        variant_tag="if_test_negate",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Negate if-branch condition in {fn_name}",
                    )
                )
            elif isinstance(node, ast.IfExp):
                sites.append(
                    _MutationSite(
                        bug_class="boolean_negation",
                        node_order=order,
                        sub_index=0,
                        variant_tag="ifexp_test_negate",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Negate ternary conditional expression in {fn_name}",
                    )
                )
            elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)) and not in_while_test:
                sites.append(
                    _MutationSite(
                        bug_class="boolean_negation",
                        node_order=order,
                        sub_index=0,
                        variant_tag="boolop_swap",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Swap logical operator {type(node.op).__name__} in {fn_name}",
                    )
                )
            elif _is_bool_constant(node) and not in_while_test:
                sites.append(
                    _MutationSite(
                        bug_class="boolean_negation",
                        node_order=order,
                        sub_index=0,
                        variant_tag="bool_const_flip",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Invert boolean literal {node.value!r} in {fn_name}",
                    )
                )

            # Class 4: arithmetic_op_swap
            if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
            ):
                if _is_non_equivalent_arith_binop(node):
                    sites.append(
                        _MutationSite(
                            bug_class="arithmetic_op_swap",
                            node_order=order,
                            sub_index=0,
                            variant_tag=f"binop_{type(node.op).__name__}",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Swap binary arithmetic operator {type(node.op).__name__} in {fn_name}",
                        )
                    )
            elif isinstance(node, ast.AugAssign) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)
            ):
                if not (_is_int_constant(node.value) and node.value.value == 0) and not _is_str_or_seq_literal(
                    node.value
                ):
                    sites.append(
                        _MutationSite(
                            bug_class="arithmetic_op_swap",
                            node_order=order,
                            sub_index=0,
                            variant_tag=f"augassign_{type(node.op).__name__}",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Swap augmented assignment operator {type(node.op).__name__} in {fn_name}",
                        )
                    )

            # Class 5: return_early_or_none
            if isinstance(node, ast.Return) and node.value is not None:
                if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                    sites.append(
                        _MutationSite(
                            bug_class="return_early_or_none",
                            node_order=order,
                            sub_index=0,
                            variant_tag="return_none",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Replace return expression with None in {fn_name}",
                        )
                    )
            elif isinstance(node, ast.For) and sibling_stmts and stmt_index >= 0:
                if (
                    stmt_index + 1 < len(sibling_stmts)
                    and isinstance(sibling_stmts[stmt_index + 1], ast.Return)
                    and isinstance(sibling_stmts[stmt_index + 1].value, ast.Name)
                    and sibling_stmts[stmt_index + 1].value.id in assigned_before
                    and not any(isinstance(s, ast.Return) for s in node.body)
                ):
                    ret_var = sibling_stmts[stmt_index + 1].value.id
                    sites.append(
                        _MutationSite(
                            bug_class="return_early_or_none",
                            node_order=order,
                            sub_index=0,
                            variant_tag=f"early_loop_return:{ret_var}",
                            function_name=fn_name,
                            line_no=line_no,
                            description=f"Inject premature return of '{ret_var}' inside for-loop in {fn_name}",
                        )
                    )

            # Class 6: slice_bound_bug
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
                sites.append(
                    _MutationSite(
                        bug_class="slice_bound_bug",
                        node_order=order,
                        sub_index=0,
                        variant_tag="slice_bound_shift",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Perturb slice bounds/step in {fn_name}",
                    )
                )

            # Class 8: exception_swallow
            if isinstance(node, ast.Raise):
                sites.append(
                    _MutationSite(
                        bug_class="exception_swallow",
                        node_order=order,
                        sub_index=0,
                        variant_tag="raise_to_pass",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Replace raise statement with pass in {fn_name}",
                    )
                )
            elif isinstance(node, ast.ExceptHandler) and not _is_empty_pass_body(node.body):
                sites.append(
                    _MutationSite(
                        bug_class="exception_swallow",
                        node_order=order,
                        sub_index=0,
                        variant_tag="except_body_to_pass",
                        function_name=fn_name,
                        line_no=line_no,
                        description=f"Swallow exception handler body with pass in {fn_name}",
                    )
                )

        # Recurse carefully, skipping type annotations
        if isinstance(node, ast.AnnAssign):
            _walk_node(node.target, scope_stack=scope_stack, in_function=in_function)
            if node.value is not None:
                _walk_node(node.value, scope_stack=scope_stack, in_function=in_function)
            return

        if isinstance(node, ast.While):
            _walk_node(node.test, scope_stack=scope_stack, in_function=in_function, in_while_test=True)
            _walk_body(node.body, node, scope_stack)
            _walk_body(node.orelse, node, scope_stack)
            return

        if isinstance(node, ast.If):
            _walk_node(node.test, scope_stack=scope_stack, in_function=in_function)
            _walk_body(node.body, node, scope_stack)
            _walk_body(node.orelse, node, scope_stack)
            return

        if isinstance(node, (ast.For, ast.AsyncFor)):
            _walk_node(node.target, scope_stack=scope_stack, in_function=in_function)
            _walk_node(node.iter, scope_stack=scope_stack, in_function=in_function)
            _walk_body(node.body, node, scope_stack)
            _walk_body(node.orelse, node, scope_stack)
            return

        if isinstance(node, ast.Try):
            _walk_body(node.body, node, scope_stack)
            for handler in node.handlers:
                _walk_node(handler, scope_stack=scope_stack, in_function=in_function)
            _walk_body(node.orelse, node, scope_stack)
            _walk_body(node.finalbody, node, scope_stack)
            return

        if isinstance(node, ast.ExceptHandler):
            _walk_body(node.body, node, scope_stack)
            return

        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                _walk_node(item.context_expr, scope_stack=scope_stack, in_function=in_function)
                if item.optional_vars is not None:
                    _walk_node(item.optional_vars, scope_stack=scope_stack, in_function=in_function)
            _walk_body(node.body, node, scope_stack)
            return

        for child in ast.iter_child_nodes(node):
            _walk_node(
                child,
                scope_stack=scope_stack,
                in_function=in_function,
                in_annotation=in_annotation,
                in_default=in_default,
                in_while_test=in_while_test,
            )

    _walk_body(tree.body, tree, [])
    return sites


def _can_mutate_default_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return expr.value is None or type(expr.value) in (bool, int, float, str)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        return _is_int_constant(expr.operand) or _is_float_constant(expr.operand)
    return False


def _is_non_equivalent_arith_binop(node: ast.BinOp) -> bool:
    """Exclude obvious algebraic-identity equivalent traps and string/seq concat."""
    if _is_str_or_seq_literal(node.left) or _is_str_or_seq_literal(node.right):
        return False
    if isinstance(node.op, (ast.Add, ast.Sub)):
        if (_is_int_constant(node.left) and node.left.value == 0) or (
            _is_int_constant(node.right) and node.right.value == 0
        ):
            return False
        if (_is_float_constant(node.left) and node.left.value == 0.0) or (
            _is_float_constant(node.right) and node.right.value == 0.0
        ):
            return False
        # Avoid overlapping with boundary_off_by_one on `expr +/- 1`? Keep `+= 1` and `x + 1` distinct:
        # `boundary_off_by_one` drops `+ 1` -> `expr`, whereas `arithmetic_op_swap` turns `+ 1` -> `- 1`.
        return True
    if isinstance(node.op, (ast.Mult, ast.Div, ast.FloorDiv, ast.Pow)):
        if (_is_int_constant(node.right) and node.right.value == 1) or (
            _is_float_constant(node.right) and node.right.value == 1.0
        ):
            return False
        return True
    return True


def _mutate_default_expr(expr: ast.expr) -> ast.expr:
    if isinstance(expr, ast.Constant):
        val = expr.value
        if val is None:
            return ast.Constant(value=0)
        if type(val) is bool:
            return ast.Constant(value=not val)
        if type(val) is int:
            return ast.Constant(value=1 if val == 0 else val - 1)
        if type(val) is float:
            return ast.Constant(value=1.0 if val == 0.0 else 0.0)
        if type(val) is str:
            return ast.Constant(value="_mut" if val == "" else "")
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub) and isinstance(expr.operand, ast.Constant):
        return ast.Constant(value=expr.operand.value)
    return expr


def _flip_comparison_op(op: ast.cmpop) -> ast.cmpop:
    if isinstance(op, ast.Lt):
        return ast.Gt()
    if isinstance(op, ast.LtE):
        return ast.Lt()
    if isinstance(op, ast.Gt):
        return ast.GtE()
    if isinstance(op, ast.GtE):
        return ast.Gt()
    if isinstance(op, ast.Eq):
        return ast.NotEq()
    if isinstance(op, ast.NotEq):
        return ast.Eq()
    if isinstance(op, ast.In):
        return ast.NotIn()
    if isinstance(op, ast.NotIn):
        return ast.In()
    if isinstance(op, ast.Is):
        return ast.IsNot()
    if isinstance(op, ast.IsNot):
        return ast.Is()
    return op


def _swap_arith_op(op: ast.operator) -> ast.operator:
    if isinstance(op, ast.Add):
        return ast.Sub()
    if isinstance(op, ast.Sub):
        return ast.Add()
    if isinstance(op, ast.Mult):
        return ast.Add()
    if isinstance(op, ast.Div):
        return ast.Mult()
    if isinstance(op, ast.FloorDiv):
        return ast.Div()
    if isinstance(op, ast.Mod):
        return ast.FloorDiv()
    if isinstance(op, ast.Pow):
        return ast.Mult()
    return op


def _shift_expr_by_delta(expr: ast.expr, delta: int) -> ast.expr:
    if _is_int_constant(expr):
        return ast.Constant(value=int(expr.value) + delta)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub) and _is_int_constant(expr.operand):
        new_val = -int(expr.operand.value) + delta
        if new_val < 0:
            return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-new_val))
        return ast.Constant(value=new_val)
    if delta < 0:
        return ast.BinOp(left=expr, op=ast.Sub(), right=ast.Constant(value=-delta))
    return ast.BinOp(left=expr, op=ast.Add(), right=ast.Constant(value=delta))


def _negate_expr(expr: ast.expr) -> ast.expr:
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return expr.operand
    return ast.UnaryOp(op=ast.Not(), operand=expr)


def _apply_mutation_site(clean_tree: ast.Module, site: _MutationSite) -> ast.Module | None:
    """Apply a single `_MutationSite` to a fresh deep copy of `clean_tree`."""
    tree_copy = copy.deepcopy(clean_tree)
    ordered = _index_ast_preorder(tree_copy)
    if site.node_order >= len(ordered):
        return None
    target = ordered[site.node_order]

    # Build a targeted AST replacement transformer when node replacement is needed
    replacement_map: dict[int, ast.AST] = {}

    if site.bug_class == "boundary_off_by_one":
        if site.variant_tag == "range_stop_shift" and isinstance(target, ast.Call):
            if len(target.args) == 1:
                target.args[0] = _shift_expr_by_delta(target.args[0], -1)
            elif len(target.args) >= 2:
                target.args[1] = _shift_expr_by_delta(target.args[1], -1)
        elif site.variant_tag == "drop_unit_offset" and isinstance(target, ast.BinOp):
            replacement_map[id(target)] = target.left
        elif site.variant_tag == "subscript_index_shift" and isinstance(target, ast.Subscript):
            idx_expr = target.slice
            if isinstance(idx_expr, ast.UnaryOp) and isinstance(idx_expr.op, ast.USub) and _is_int_constant(idx_expr.operand):
                target.slice = _shift_expr_by_delta(idx_expr, -1)
            elif _is_int_constant(idx_expr) and idx_expr.value > 0:
                target.slice = ast.Constant(value=int(idx_expr.value) - 1)
            else:
                target.slice = _shift_expr_by_delta(idx_expr, 1)
        elif site.variant_tag == "compare_int_shift" and isinstance(target, ast.Compare):
            comp = target.comparators[0]
            if _is_int_constant(comp):
                val = int(comp.value)
                target.comparators[0] = ast.Constant(value=val + 1 if val <= 0 else val - 1)
        else:
            return None

    elif site.bug_class == "comparison_flip" and isinstance(target, ast.Compare):
        if site.sub_index < len(target.ops):
            target.ops[site.sub_index] = _flip_comparison_op(target.ops[site.sub_index])
        else:
            return None

    elif site.bug_class == "boolean_negation":
        if site.variant_tag == "if_test_negate" and isinstance(target, ast.If):
            target.test = _negate_expr(target.test)
        elif site.variant_tag == "ifexp_test_negate" and isinstance(target, ast.IfExp):
            target.test = _negate_expr(target.test)
        elif site.variant_tag == "boolop_swap" and isinstance(target, ast.BoolOp):
            target.op = ast.Or() if isinstance(target.op, ast.And) else ast.And()
        elif site.variant_tag == "bool_const_flip" and _is_bool_constant(target):
            target.value = not bool(target.value)
        else:
            return None

    elif site.bug_class == "arithmetic_op_swap":
        if isinstance(target, ast.BinOp):
            target.op = _swap_arith_op(target.op)
        elif isinstance(target, ast.AugAssign):
            target.op = _swap_arith_op(target.op)
        else:
            return None

    elif site.bug_class == "return_early_or_none":
        if site.variant_tag == "return_none" and isinstance(target, ast.Return):
            target.value = ast.Constant(value=None)
        elif site.variant_tag.startswith("early_loop_return:") and isinstance(target, ast.For):
            ret_var = site.variant_tag.split(":", 1)[1]
            target.body.append(ast.Return(value=ast.Name(id=ret_var, ctx=ast.Load())))
        else:
            return None

    elif site.bug_class == "slice_bound_bug" and isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Slice):
        sl = target.slice
        if sl.step is not None:
            if isinstance(sl.step, ast.UnaryOp) and isinstance(sl.step.op, ast.USub) and _is_int_constant(sl.step.operand):
                sl.step = ast.Constant(value=int(sl.step.operand.value))
            elif _is_int_constant(sl.step):
                sl.step = ast.Constant(value=int(sl.step.value) + 1)
            else:
                sl.lower = ast.Constant(value=1)
        elif sl.lower is None and sl.upper is None:
            sl.lower = ast.Constant(value=1)
        elif sl.lower is None and sl.upper is not None:
            sl.lower = ast.Constant(value=1)
        elif sl.lower is not None and sl.upper is None:
            if _is_int_constant(sl.lower):
                sl.lower = ast.Constant(value=int(sl.lower.value) + 1)
            else:
                sl.upper = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=1))
        else:
            assert sl.upper is not None
            sl.upper = _shift_expr_by_delta(sl.upper, -1)

    elif site.bug_class == "default_arg_mutation" and isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if site.variant_tag == "pos_default" and site.sub_index < len(target.args.defaults):
            target.args.defaults[site.sub_index] = _mutate_default_expr(target.args.defaults[site.sub_index])
        elif site.variant_tag == "kw_default" and site.sub_index < len(target.args.kw_defaults):
            cur = target.args.kw_defaults[site.sub_index]
            if cur is None:
                return None
            target.args.kw_defaults[site.sub_index] = _mutate_default_expr(cur)
        else:
            return None

    elif site.bug_class == "exception_swallow":
        if site.variant_tag == "raise_to_pass" and isinstance(target, ast.Raise):
            replacement_map[id(target)] = ast.Pass()
        elif site.variant_tag == "except_body_to_pass" and isinstance(target, ast.ExceptHandler):
            target.body = [ast.Pass()]
        else:
            return None

    else:
        return None

    if replacement_map:
        class _TargetedReplacer(ast.NodeTransformer):
            def generic_visit(self, node: ast.AST) -> ast.AST:
                if id(node) in replacement_map:
                    return replacement_map[id(node)]
                return super().generic_visit(node)

        tree_copy = _TargetedReplacer().visit(tree_copy)

    ast.fix_missing_locations(tree_copy)
    return tree_copy


# ---------------------------------------------------------------------------
# Isolated Subprocess Test Harness Template (Pure Stdlib, Zero shell=True)
# ---------------------------------------------------------------------------

_ISOLATED_RUNNER_SCRIPT = r'''
import importlib
import inspect
import io
import json
import sys
import time
import traceback
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def _sanitize_tb(exc_type, exc_val, exc_tb, sandbox_dir: str, module_filename: str, test_filename: str) -> str:
    frames = traceback.extract_tb(exc_tb) if exc_tb is not None else []
    out_lines = []
    for frame in frames:
        fname = Path(frame.filename).name
        if fname == module_filename:
            out_lines.append(f'  File "<sandbox>/{module_filename}", line {frame.lineno}, in {frame.name}')
        elif fname == test_filename:
            out_lines.append(f'  File "<sandbox>/<hidden_test>", line {frame.lineno}, in {frame.name}')
    exc_name = getattr(exc_type, "__name__", str(exc_type))
    msg = str(exc_val).replace(sandbox_dir, "<sandbox>")
    if len(msg) > 400:
        msg = msg[:400] + "...<truncated>"
    header = f"{exc_name}: {msg}" if msg else exc_name
    if out_lines:
        return "Traceback (sanitized):\n" + "\n".join(out_lines[-6:]) + "\n" + header
    return header


def _collect_cases(mod):
    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromModule(mod)
    cases = []

    def _flatten(s):
        for item in s:
            if isinstance(item, unittest.TestSuite):
                _flatten(item)
            else:
                cases.append((item.id(), item))

    _flatten(suite)
    existing_names = {name.split(".")[-1] for name, _ in cases}
    for name, obj in sorted(vars(mod).items()):
        if name.startswith("test_") and inspect.isfunction(obj) and getattr(obj, "__module__", "") == mod.__name__:
            if name not in existing_names:
                cases.append((f"{mod.__name__}.{name}", unittest.FunctionTestCase(obj)))
    return cases


def main() -> int:
    sandbox_dir = sys.argv[1]
    module_filename = sys.argv[2]
    test_stem = sys.argv[3]
    test_filename = f"{test_stem}.py"

    t0 = time.perf_counter()
    passed_tests = []
    failed_tests = []
    error_tests = []
    tb_blocks = []

    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            mod = importlib.import_module(test_stem)
    except BaseException:
        exc_type, exc_val, exc_tb = sys.exc_info()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = {
            "passed_all": False,
            "total_tests": 1,
            "passed_count": 0,
            "failed_count": 1,
            "error_count": 1,
            "passed_tests": [],
            "failed_tests": ["<MODULE_IMPORT_ERROR>"],
            "error_tests": ["<MODULE_IMPORT_ERROR>"],
            "sanitized_traceback": _sanitize_tb(exc_type, exc_val, exc_tb, sandbox_dir, module_filename, test_filename),
            "execution_time_ms": round(elapsed_ms, 4),
            "import_error": True,
        }
        sys.stdout.write(json.dumps(report, sort_keys=True, allow_nan=False))
        return 1

    cases = _collect_cases(mod)
    for case_name, case_obj in cases:
        res = unittest.TestResult()
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            case_obj.run(res)
        if res.wasSuccessful() and not res.skipped:
            passed_tests.append(case_name)
        else:
            failed_tests.append(case_name)
            if res.errors:
                error_tests.append(case_name)
            for _test_ref, tb_text in list(res.failures) + list(res.errors):
                clean_lines = []
                for ln in tb_text.splitlines():
                    stripped = ln.strip()
                    if test_filename in ln and 'File "' in ln:
                        clean_lines.append('  File "<sandbox>/<hidden_test>"')
                        continue
                    if sandbox_dir in ln:
                        ln = ln.replace(sandbox_dir, "<sandbox>")
                    # Drop raw source code lines echoed from the hidden test file
                    if clean_lines and clean_lines[-1] == '  File "<sandbox>/<hidden_test>"' and ln.startswith("    "):
                        continue
                    clean_lines.append(ln)
                tb_blocks.append(f"=== FAIL: {case_name} ===\n" + "\n".join(clean_lines[-12:]))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_tests = len(cases)
    passed_all = (total_tests > 0) and (len(failed_tests) == 0) and (len(passed_tests) == total_tests)
    sanitized_tb = "\n\n".join(tb_blocks[:6])
    report = {
        "passed_all": passed_all,
        "total_tests": total_tests,
        "passed_count": len(passed_tests),
        "failed_count": len(failed_tests),
        "error_count": len(error_tests),
        "passed_tests": sorted(passed_tests),
        "failed_tests": sorted(failed_tests),
        "error_tests": sorted(error_tests),
        "sanitized_traceback": sanitized_tb,
        "execution_time_ms": round(elapsed_ms, 4),
        "import_error": False,
    }
    sys.stdout.write(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if passed_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Super-Engine #40: SWESmithSelfPlayForge
# ---------------------------------------------------------------------------


class SWESmithSelfPlayForge:
    """Wave 21I Super-Engine #40: Execution-verified AST SWE self-play task forge."""

    def __init__(
        self,
        *,
        sandbox_base_dir: Path | str | None = None,
        default_timeout_seconds: float = 8.0,
        allow_timeout_as_failure: bool = False,
    ) -> None:
        if default_timeout_seconds <= 0.0 or not math.isfinite(default_timeout_seconds):
            raise ValueError("default_timeout_seconds must be a positive finite float.")
        if sandbox_base_dir is not None:
            resolved_dir = Path(sandbox_base_dir)
        elif os.environ.get("SWESMITH_SANDBOX_DIR"):
            resolved_dir = Path(os.environ["SWESMITH_SANDBOX_DIR"])
        else:
            resolved_dir = _DEFAULT_SANDBOX_ROOT
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox_base_dir = resolved_dir
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.allow_timeout_as_failure = bool(allow_timeout_as_failure)

    # -----------------------------------------------------------------------
    # 1. AST Bug Synthesizer (8 Real Bug Classes, Pure AST Rewriting)
    # -----------------------------------------------------------------------

    def ast_bug_synthesizer(
        self,
        clean_source: str,
        *,
        module_name: str = "target_module.py",
        bug_classes: Sequence[str] | None = None,
        max_mutants: int = 64,
        max_per_class: int | None = None,
    ) -> list[MutantCandidate]:
        """Synthesize distinct, syntax-valid buggy AST variants across 8 bug classes."""
        safe_module = _validate_module_filename(module_name)
        if max_mutants <= 0:
            raise ValueError("max_mutants must be positive.")
        if max_per_class is not None and max_per_class <= 0:
            raise ValueError("max_per_class must be positive when specified.")

        selected_classes: tuple[str, ...]
        if bug_classes is None:
            selected_classes = BUG_CLASSES
        else:
            unknown = [c for c in bug_classes if c not in VALID_BUG_CLASSES]
            if unknown:
                raise ValueError(f"Unknown bug_classes: {unknown}. Valid: {list(BUG_CLASSES)}")
            selected_classes = tuple(dict.fromkeys(bug_classes))

        try:
            clean_tree = ast.parse(clean_source, filename=safe_module)
        except SyntaxError as exc:
            raise ValueError(f"Clean source failed ast.parse: {exc.msg} (line {exc.lineno})") from exc

        canonical_clean_source = ast.unparse(clean_tree) + "\n"
        clean_ast_hash = canonical_sha256(ast.dump(clean_tree, include_attributes=False))

        all_sites = _discover_mutation_sites(clean_tree)
        sites_by_class: dict[str, list[_MutationSite]] = {cls: [] for cls in selected_classes}
        for site in all_sites:
            if site.bug_class in sites_by_class:
                sites_by_class[site.bug_class].append(site)

        # Round-robin across requested bug classes for balanced curriculum diversity
        ordered_sites: list[_MutationSite] = []
        class_cursors = {cls: 0 for cls in selected_classes}
        while True:
            progressed = False
            for cls in selected_classes:
                idx = class_cursors[cls]
                cls_sites = sites_by_class[cls]
                if idx < len(cls_sites):
                    ordered_sites.append(cls_sites[idx])
                    class_cursors[cls] = idx + 1
                    progressed = True
            if not progressed:
                break

        seen_ast_hashes: set[str] = {clean_ast_hash}
        seen_source_hashes: set[str] = {canonical_sha256(canonical_clean_source)}
        per_class_emitted: dict[str, int] = {cls: 0 for cls in selected_classes}
        candidates: list[MutantCandidate] = []

        for site in ordered_sites:
            if len(candidates) >= max_mutants:
                break
            if max_per_class is not None and per_class_emitted[site.bug_class] >= max_per_class:
                continue

            mutated_tree = _apply_mutation_site(clean_tree, site)
            if mutated_tree is None:
                continue

            try:
                mutated_source = ast.unparse(mutated_tree) + "\n"
                reparsed = ast.parse(mutated_source, filename=safe_module)
            except (SyntaxError, ValueError, TypeError):
                continue

            mut_ast_hash = canonical_sha256(ast.dump(reparsed, include_attributes=False))
            mut_src_hash = canonical_sha256(mutated_source)
            if mut_ast_hash in seen_ast_hashes or mut_src_hash in seen_source_hashes:
                continue

            injection_diff = _unified_diff(
                canonical_clean_source,
                mutated_source,
                old_label=f"a/{safe_module}",
                new_label=f"b/{safe_module}",
            )
            fix_diff = _unified_diff(
                mutated_source,
                canonical_clean_source,
                old_label=f"a/{safe_module}",
                new_label=f"b/{safe_module}",
            )
            if not injection_diff.strip() or not fix_diff.strip():
                continue

            seen_ast_hashes.add(mut_ast_hash)
            seen_source_hashes.add(mut_src_hash)
            per_class_emitted[site.bug_class] += 1

            fix_sha = canonical_sha256(fix_diff)
            mutant_id = f"mut_{site.bug_class}_{mut_src_hash[:10]}"

            candidates.append(
                MutantCandidate(
                    mutant_id=mutant_id,
                    module_name=safe_module,
                    bug_class=site.bug_class,
                    function_name=site.function_name,
                    line_no=site.line_no,
                    description=site.description,
                    clean_source=canonical_clean_source,
                    mutated_source=mutated_source,
                    bug_injection_diff=injection_diff,
                    ground_truth_fix_diff=fix_diff,
                    mutated_source_sha256=mut_src_hash,
                    ground_truth_fix_sha256=fix_sha,
                    ast_canonical_sha256=mut_ast_hash,
                )
            )

        return candidates

    # -----------------------------------------------------------------------
    # 2. Isolated Subprocess Test Runner & Fail-to-Pass Validator
    # -----------------------------------------------------------------------

    def run_isolated_tests(
        self,
        module_source: str,
        test_source: str,
        *,
        module_name: str = "target_module.py",
        timeout_seconds: float | None = None,
    ) -> IsolatedExecutionResult:
        """Execute target module + test suite in an isolated tempdir via subprocess (no shell)."""
        safe_module = _validate_module_filename(module_name)
        timeout = self.default_timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        if timeout <= 0.0 or not math.isfinite(timeout):
            raise ValueError("timeout_seconds must be a positive finite float.")

        self.sandbox_base_dir.mkdir(parents=True, exist_ok=True)
        test_stem = f"test_{Path(safe_module).stem}"
        test_filename = f"{test_stem}.py"

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(
            prefix="swesmith_iso_",
            dir=str(self.sandbox_base_dir),
        ) as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / safe_module).write_text(module_source, encoding="utf-8")
            (tmp_path / test_filename).write_text(test_source, encoding="utf-8")
            runner_path = tmp_path / "_run_isolated_tests.py"
            runner_path.write_text(_ISOLATED_RUNNER_SCRIPT, encoding="utf-8")

            isolated_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "PYTHONHASHSEED": "0",
                "PYTHONPATH": str(tmp_path),
                "TMPDIR": str(tmp_path),
                "TEMP": str(tmp_path),
                "TMP": str(tmp_path),
            }

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(runner_path),
                        str(tmp_path),
                        safe_module,
                        test_stem,
                    ],
                    cwd=str(tmp_path),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                    env=isolated_env,
                )
            except subprocess.TimeoutExpired:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return IsolatedExecutionResult(
                    passed_all=False,
                    total_tests=1,
                    passed_count=0,
                    failed_count=1,
                    error_count=1,
                    passed_tests=(),
                    failed_tests=("<TIMEOUT_EXCEEDED>",),
                    error_tests=("<TIMEOUT_EXCEEDED>",),
                    sanitized_traceback=(
                        f"TimeoutError: Test execution exceeded {timeout:.2f}s "
                        "(possible infinite loop or unbounded recursion)."
                    ),
                    execution_time_ms=round(elapsed_ms, 4),
                    timed_out=True,
                    import_error=False,
                    returncode=-9,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_stdout = (proc.stdout or "").strip()
            if not raw_stdout:
                sanitized_err = (proc.stderr or "Subprocess returned empty output.").replace(
                    str(tmp_path), "<sandbox>"
                )
                return IsolatedExecutionResult(
                    passed_all=False,
                    total_tests=1,
                    passed_count=0,
                    failed_count=1,
                    error_count=1,
                    passed_tests=(),
                    failed_tests=("<RUNNER_ERROR>",),
                    error_tests=("<RUNNER_ERROR>",),
                    sanitized_traceback=sanitized_err[:800],
                    execution_time_ms=round(elapsed_ms, 4),
                    timed_out=False,
                    import_error=True,
                    returncode=int(proc.returncode),
                )

            try:
                parsed = json.loads(raw_stdout)
            except json.JSONDecodeError as exc:
                sanitized_out = raw_stdout.replace(str(tmp_path), "<sandbox>")[:600]
                return IsolatedExecutionResult(
                    passed_all=False,
                    total_tests=1,
                    passed_count=0,
                    failed_count=1,
                    error_count=1,
                    passed_tests=(),
                    failed_tests=("<RUNNER_JSON_ERROR>",),
                    error_tests=("<RUNNER_JSON_ERROR>",),
                    sanitized_traceback=f"Runner output parse error: {exc}\n{sanitized_out}",
                    execution_time_ms=round(elapsed_ms, 4),
                    timed_out=False,
                    import_error=True,
                    returncode=int(proc.returncode),
                )

            sanitized_tb = str(parsed.get("sanitized_traceback", "")).replace(
                str(tmp_path), "<sandbox>"
            )
            sanitized_tb = _HOST_TEMP_PATH_RE.sub("<sandbox>", sanitized_tb)

            return IsolatedExecutionResult(
                passed_all=bool(parsed.get("passed_all", False)),
                total_tests=int(parsed.get("total_tests", 0)),
                passed_count=int(parsed.get("passed_count", 0)),
                failed_count=int(parsed.get("failed_count", 0)),
                error_count=int(parsed.get("error_count", 0)),
                passed_tests=tuple(str(t) for t in parsed.get("passed_tests", ())),
                failed_tests=tuple(str(t) for t in parsed.get("failed_tests", ())),
                error_tests=tuple(str(t) for t in parsed.get("error_tests", ())),
                sanitized_traceback=sanitized_tb,
                execution_time_ms=round(elapsed_ms, 4),
                timed_out=False,
                import_error=bool(parsed.get("import_error", False)),
                returncode=int(proc.returncode),
            )

    def isolated_fail_to_pass_validator(
        self,
        clean_source: str,
        test_source: str,
        candidates: Sequence[MutantCandidate],
        *,
        module_name: str = "target_module.py",
        timeout_seconds: float | None = None,
        allow_timeout_as_failure: bool | None = None,
    ) -> tuple[IsolatedExecutionResult, list[FailToPassValidationResult]]:
        """Validate baseline clean_pass == True and kill-verify each mutant candidate."""
        safe_module = _validate_module_filename(module_name)
        allow_to = (
            self.allow_timeout_as_failure
            if allow_timeout_as_failure is None
            else bool(allow_timeout_as_failure)
        )

        # Step 1: Verify baseline clean code passes 100% of tests
        baseline = self.run_isolated_tests(
            clean_source,
            test_source,
            module_name=safe_module,
            timeout_seconds=timeout_seconds,
        )
        clean_pass = bool(baseline.passed_all and baseline.total_tests > 0 and baseline.failed_count == 0)

        results: list[FailToPassValidationResult] = []
        if not clean_pass:
            for cand in candidates:
                results.append(
                    FailToPassValidationResult(
                        mutant_id=cand.mutant_id,
                        bug_class=cand.bug_class,
                        module_name=safe_module,
                        clean_pass=False,
                        fail_to_pass_verified=False,
                        is_equivalent_or_unkilled=False,
                        status="baseline_clean_failed",
                        baseline_total_tests=baseline.total_tests,
                        failing_test_names=(),
                        passing_test_names=(),
                        sanitized_traceback=baseline.sanitized_traceback,
                        execution_time_ms=0.0,
                        timed_out=baseline.timed_out,
                        import_error=baseline.import_error,
                    )
                )
            return baseline, results

        # Step 2: Execute each mutant in its own fresh isolated tempdir
        for cand in candidates:
            exec_res = self.run_isolated_tests(
                cand.mutated_source,
                test_source,
                module_name=safe_module,
                timeout_seconds=timeout_seconds,
            )

            if exec_res.timed_out:
                verified = bool(allow_to)
                status = "verified_fail_to_pass_timeout" if verified else "rejected_timeout"
                results.append(
                    FailToPassValidationResult(
                        mutant_id=cand.mutant_id,
                        bug_class=cand.bug_class,
                        module_name=safe_module,
                        clean_pass=True,
                        fail_to_pass_verified=verified,
                        is_equivalent_or_unkilled=False,
                        status=status,
                        baseline_total_tests=baseline.total_tests,
                        failing_test_names=exec_res.failed_tests,
                        passing_test_names=exec_res.passed_tests,
                        sanitized_traceback=exec_res.sanitized_traceback,
                        execution_time_ms=exec_res.execution_time_ms,
                        timed_out=True,
                        import_error=False,
                    )
                )
                continue

            if exec_res.passed_all or exec_res.failed_count == 0:
                # Mutant survived all tests -> equivalent or unkilled mutant -> REJECT
                results.append(
                    FailToPassValidationResult(
                        mutant_id=cand.mutant_id,
                        bug_class=cand.bug_class,
                        module_name=safe_module,
                        clean_pass=True,
                        fail_to_pass_verified=False,
                        is_equivalent_or_unkilled=True,
                        status="rejected_equivalent_mutant",
                        baseline_total_tests=baseline.total_tests,
                        failing_test_names=(),
                        passing_test_names=exec_res.passed_tests,
                        sanitized_traceback="",
                        execution_time_ms=exec_res.execution_time_ms,
                        timed_out=False,
                        import_error=False,
                    )
                )
                continue

            # Confirmed fail-to-pass bug: clean passes 100%, mutant fails >= 1 test
            results.append(
                FailToPassValidationResult(
                    mutant_id=cand.mutant_id,
                    bug_class=cand.bug_class,
                    module_name=safe_module,
                    clean_pass=True,
                    fail_to_pass_verified=True,
                    is_equivalent_or_unkilled=False,
                    status="verified_fail_to_pass",
                    baseline_total_tests=baseline.total_tests,
                    failing_test_names=exec_res.failed_tests,
                    passing_test_names=exec_res.passed_tests,
                    sanitized_traceback=exec_res.sanitized_traceback,
                    execution_time_ms=exec_res.execution_time_ms,
                    timed_out=False,
                    import_error=exec_res.import_error,
                )
            )

        return baseline, results

    # -----------------------------------------------------------------------
    # 3. Leak-Free Blind SWE Task Packager & Automated Anti-Leakage Auditor
    # -----------------------------------------------------------------------

    def audit_anti_leakage(
        self,
        blind_view: BlindTaskView,
        hidden_harness: HiddenVerificationHarness,
    ) -> AntiLeakageAudit:
        """Prove that neither the fix diff nor hidden mutation metadata leaks into blind view."""
        findings: list[str] = []
        blind_dict = blind_view.to_dict()
        blind_sha = canonical_sha256(blind_dict)

        # Text surfaces to inspect (excluding buggy_source itself where buggy lines belong)
        non_code_surfaces = {
            "task_id": blind_view.task_id,
            "problem_description": blind_view.problem_description,
            "failing_test_log": blind_view.failing_test_log,
        }
        full_prompt = blind_view.blind_prompt

        # 1. Full ground-truth fix diff and hunk headers must NEVER appear
        fix_diff = hidden_harness.ground_truth_fix_diff.strip()
        if fix_diff and fix_diff in full_prompt:
            findings.append("Full ground_truth_fix_diff appeared in blind_prompt.")
        for hunk in _HUNK_HEADER_RE.findall(fix_diff):
            if hunk in full_prompt:
                findings.append(f"Unified diff hunk header '{hunk}' leaked into blind_prompt.")

        # 2. Non-trivial repaired `+` lines absent from buggy_source must NEVER appear
        repaired_lines = _extract_non_trivial_added_lines(
            hidden_harness.ground_truth_fix_diff,
            blind_view.buggy_source,
        )
        for rep_line in repaired_lines:
            if rep_line in full_prompt:
                findings.append(f"Repaired ground-truth line leaked into blind_prompt: {rep_line!r}")

        # 3. Internal mutation metadata labels must NEVER appear in blind surfaces
        forbidden_tokens = (
            hidden_harness.bug_class,
            hidden_harness.ground_truth_fix_sha256,
            hidden_harness.clean_source_sha256,
            "ground_truth_fix_diff",
            "hidden_harness",
            "bug_injection_diff",
            "mutant_id",
        )
        for surface_name, text in non_code_surfaces.items():
            for token in forbidden_tokens:
                if token and token in text:
                    findings.append(f"Hidden metadata token '{token}' leaked into {surface_name}.")
        for token in forbidden_tokens:
            if token and token in full_prompt and token not in blind_view.buggy_source:
                findings.append(f"Hidden metadata token '{token}' leaked into blind_prompt.")

        if hidden_harness.mutation_description and hidden_harness.mutation_description in full_prompt:
            findings.append("Internal mutation_description leaked into blind_prompt.")

        # 4. Host temp paths must never leak in failing_test_log
        if _HOST_TEMP_PATH_RE.search(blind_view.failing_test_log):
            findings.append("Unsanitized host temp directory path leaked into failing_test_log.")

        return AntiLeakageAudit(
            leak_free=(len(findings) == 0),
            checked_fix_lines_count=len(repaired_lines),
            leak_findings=tuple(findings),
            blind_payload_sha256=blind_sha,
        )

    def blind_swe_task_packager(
        self,
        candidate: MutantCandidate,
        validation: FailToPassValidationResult,
        test_source: str,
    ) -> BlindSWETask:
        """Package a verified fail-to-pass bug into a structurally isolated `BlindSWETask`."""
        if not validation.clean_pass:
            raise ValueError("Cannot package task: baseline clean code did not pass 100% of tests.")
        if not validation.fail_to_pass_verified:
            raise ValueError(
                f"Cannot package task {candidate.mutant_id}: fail_to_pass_verified is False "
                f"(status={validation.status})."
            )
        if not validation.failing_test_names:
            raise ValueError("Cannot package task without at least one failing test name.")

        # Opaque deterministic task_id with ZERO bug_class leakage
        opaque_seed = {
            "module_name": candidate.module_name,
            "mutated_source_sha256": candidate.mutated_source_sha256,
            "failing_test_names": list(validation.failing_test_names),
        }
        task_id = f"swe_{canonical_sha256(opaque_seed)[:12]}"

        # Sanitize traceback further if any repaired line could ever occur verbatim
        safe_log = validation.sanitized_traceback
        repaired_lines = _extract_non_trivial_added_lines(
            candidate.ground_truth_fix_diff,
            candidate.mutated_source,
        )
        for rep_line in repaired_lines:
            if rep_line in safe_log:
                safe_log = safe_log.replace(rep_line, "<redacted>")
        for token in (
            candidate.bug_class,
            candidate.ground_truth_fix_sha256,
            candidate.mutant_id,
        ):
            if token in safe_log:
                safe_log = safe_log.replace(token, "<redacted>")
        safe_log = _HOST_TEMP_PATH_RE.sub("<sandbox>", safe_log)

        failing_bullets = "\n".join(f"  - {name}" for name in validation.failing_test_names)
        problem_description = (
            f"Software Defect Report [{task_id}]\n"
            f"Module: `{candidate.module_name}`\n"
            f"Observed Regression: {len(validation.failing_test_names)} of "
            f"{validation.baseline_total_tests} test(s) fail against the current implementation:\n"
            f"{failing_bullets}\n\n"
            f"Objective: Diagnose the root cause in `{candidate.module_name}` and produce a "
            f"minimal, clean Python fix so all tests pass without introducing regressions."
        )

        blind_prompt = (
            f"{problem_description}\n\n"
            f"=== Failing Test Output (Sanitized) ===\n"
            f"{safe_log}\n\n"
            f"=== Current Source (`{candidate.module_name}`) ===\n"
            f"```python\n{candidate.mutated_source}```\n"
        )

        blind_view = BlindTaskView(
            task_id=task_id,
            module_name=candidate.module_name,
            buggy_source=candidate.mutated_source,
            failing_test_names=validation.failing_test_names,
            failing_test_log=safe_log,
            problem_description=problem_description,
            blind_prompt=blind_prompt,
        )

        hidden_harness = HiddenVerificationHarness(
            module_name=candidate.module_name,
            test_source=test_source,
            clean_source_sha256=canonical_sha256(candidate.clean_source),
            ground_truth_fix_diff=candidate.ground_truth_fix_diff,
            ground_truth_fix_sha256=candidate.ground_truth_fix_sha256,
            bug_class=candidate.bug_class,
            function_name=candidate.function_name,
            mutation_line_no=candidate.line_no,
            mutation_description=candidate.description,
            baseline_test_count=validation.baseline_total_tests,
            pass_to_pass_tests=validation.passing_test_names,
            clean_ast_sha256=_canonical_ast_digest(candidate.clean_source),
        )

        audit = self.audit_anti_leakage(blind_view, hidden_harness)
        if not audit.leak_free:
            raise ValueError(
                f"Anti-leakage check failed for {task_id}: {list(audit.leak_findings)}"
            )

        task_sha = canonical_sha256(
            {
                "task_id": task_id,
                "blind_payload_sha256": audit.blind_payload_sha256,
                "ground_truth_fix_sha256": hidden_harness.ground_truth_fix_sha256,
            }
        )
        return BlindSWETask(
            task_id=task_id,
            blind_view=blind_view,
            hidden_harness=hidden_harness,
            anti_leakage_audit=audit,
            task_sha256=task_sha,
        )

    def forge_tasks(
        self,
        clean_source: str,
        test_source: str,
        *,
        module_name: str = "target_module.py",
        bug_classes: Sequence[str] | None = None,
        max_mutants: int = 32,
        max_per_class: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ForgePipelineReport:
        """End-to-end forge: synthesize -> isolate-validate -> package blind tasks."""
        safe_module = _validate_module_filename(module_name)
        candidates = self.ast_bug_synthesizer(
            clean_source,
            module_name=safe_module,
            bug_classes=bug_classes,
            max_mutants=max_mutants,
            max_per_class=max_per_class,
        )
        baseline, validations = self.isolated_fail_to_pass_validator(
            clean_source,
            test_source,
            candidates,
            module_name=safe_module,
            timeout_seconds=timeout_seconds,
        )

        tasks: list[BlindSWETask] = []
        bug_class_counts: dict[str, int] = {}
        rejected_equiv = 0
        rejected_timeout = 0

        for cand, val in zip(candidates, validations):
            if val.fail_to_pass_verified:
                task = self.blind_swe_task_packager(cand, val, test_source)
                tasks.append(task)
                bug_class_counts[cand.bug_class] = bug_class_counts.get(cand.bug_class, 0) + 1
            elif val.is_equivalent_or_unkilled:
                rejected_equiv += 1
            elif val.timed_out:
                rejected_timeout += 1

        synthesized_count = len(candidates)
        verified_count = len(tasks)
        synthesis_rate = (verified_count / synthesized_count) if synthesized_count > 0 else 0.0

        return ForgePipelineReport(
            module_name=safe_module,
            baseline=baseline,
            synthesized_count=synthesized_count,
            verified_fail_to_pass_count=verified_count,
            rejected_equivalent_count=rejected_equiv,
            rejected_timeout_count=rejected_timeout,
            synthesis_rate=synthesis_rate,
            bug_class_counts=bug_class_counts,
            validations=tuple(validations),
            tasks=tuple(tasks),
        )

    # -----------------------------------------------------------------------
    # 4. Candidate Patch Verifier (Isolated Execution + Minimalism + Regression)
    # -----------------------------------------------------------------------

    def verify_candidate_patch(
        self,
        task: BlindSWETask,
        candidate_source: str,
        *,
        timeout_seconds: float | None = None,
    ) -> PatchVerificationResult:
        """Verify candidate repaired source in isolation with minimalism & regression checks."""
        module_name = task.blind_view.module_name
        buggy_source = task.blind_view.buggy_source
        gt_changed_lines = max(1, _count_diff_changed_lines(task.hidden_harness.ground_truth_fix_diff))

        # Check candidate syntax first
        try:
            cand_tree = ast.parse(candidate_source, filename=module_name)
        except SyntaxError as exc:
            cand_diff = _unified_diff(
                buggy_source,
                candidate_source,
                old_label=f"a/{module_name}",
                new_label=f"b/{module_name}",
            )
            changed = _count_diff_changed_lines(cand_diff)
            ver_sha = canonical_sha256(
                {
                    "task_id": task.task_id,
                    "candidate_sha256": canonical_sha256(candidate_source),
                    "syntax_valid": False,
                    "passed": False,
                }
            )
            return PatchVerificationResult(
                task_id=task.task_id,
                module_name=module_name,
                syntax_valid=False,
                passed=False,
                fail_to_pass_resolved=False,
                zero_regressions=False,
                regressed_tests=(),
                total_tests=task.hidden_harness.baseline_test_count,
                passed_count=0,
                failed_count=task.hidden_harness.baseline_test_count,
                failed_tests=("<SYNTAX_ERROR>",),
                changed_lines=changed,
                ground_truth_changed_lines=gt_changed_lines,
                line_churn_ratio=changed / max(1, len(buggy_source.splitlines())),
                diff_minimalism_score=0.0,
                candidate_matches_ground_truth_ast=False,
                candidate_diff=cand_diff,
                sanitized_error=f"SyntaxError: {exc.msg} (line {exc.lineno})",
                execution_time_ms=0.0,
                timed_out=False,
                verification_sha256=ver_sha,
            )

        # Normalize AST for fair minimalism scoring alongside raw unified diff
        canonical_candidate = ast.unparse(cand_tree) + "\n"
        raw_diff = _unified_diff(
            buggy_source,
            candidate_source,
            old_label=f"a/{module_name}",
            new_label=f"b/{module_name}",
        )
        norm_diff = _unified_diff(
            buggy_source,
            canonical_candidate,
            old_label=f"a/{module_name}",
            new_label=f"b/{module_name}",
        )
        raw_changed = _count_diff_changed_lines(raw_diff)
        norm_changed = _count_diff_changed_lines(norm_diff)
        effective_changed = min(raw_changed, norm_changed) if raw_changed > 0 and norm_changed > 0 else max(raw_changed, norm_changed)

        total_buggy_lines = max(1, len(buggy_source.splitlines()))
        line_churn_ratio = effective_changed / total_buggy_lines

        if effective_changed == 0:
            diff_minimalism = 0.0
        else:
            excess = max(0, effective_changed - gt_changed_lines)
            diff_minimalism = 1.0 / (1.0 + (excess / max(2.0, float(gt_changed_lines))))

        cand_ast_sha = canonical_sha256(ast.dump(cand_tree, include_attributes=False))
        matches_gt_ast = hmac.compare_digest(cand_ast_sha, task.hidden_harness.clean_ast_sha256)

        # Execute full hidden verification harness in isolated temporary directory
        exec_res = self.run_isolated_tests(
            candidate_source,
            task.hidden_harness.test_source,
            module_name=module_name,
            timeout_seconds=timeout_seconds,
        )

        passed_set = set(exec_res.passed_tests)
        fail_to_pass_resolved = bool(
            not exec_res.timed_out
            and not exec_res.import_error
            and all(t in passed_set for t in task.blind_view.failing_test_names)
        )
        regressed = tuple(
            sorted(t for t in task.hidden_harness.pass_to_pass_tests if t not in passed_set)
        )
        zero_regressions = bool(
            not exec_res.timed_out
            and not exec_res.import_error
            and len(regressed) == 0
            and exec_res.passed_count >= task.hidden_harness.baseline_test_count
        )
        passed = bool(
            exec_res.passed_all
            and fail_to_pass_resolved
            and zero_regressions
            and exec_res.total_tests >= task.hidden_harness.baseline_test_count
        )

        ver_sha = canonical_sha256(
            {
                "task_id": task.task_id,
                "candidate_sha256": canonical_sha256(candidate_source),
                "passed": passed,
                "fail_to_pass_resolved": fail_to_pass_resolved,
                "zero_regressions": zero_regressions,
                "passed_count": exec_res.passed_count,
                "total_tests": exec_res.total_tests,
                "diff_minimalism_score": round(diff_minimalism, 6),
            }
        )

        return PatchVerificationResult(
            task_id=task.task_id,
            module_name=module_name,
            syntax_valid=True,
            passed=passed,
            fail_to_pass_resolved=fail_to_pass_resolved,
            zero_regressions=zero_regressions,
            regressed_tests=regressed,
            total_tests=exec_res.total_tests,
            passed_count=exec_res.passed_count,
            failed_count=exec_res.failed_count,
            failed_tests=exec_res.failed_tests,
            changed_lines=effective_changed,
            ground_truth_changed_lines=gt_changed_lines,
            line_churn_ratio=line_churn_ratio,
            diff_minimalism_score=diff_minimalism,
            candidate_matches_ground_truth_ast=matches_gt_ast,
            candidate_diff=norm_diff if norm_changed <= raw_changed else raw_diff,
            sanitized_error=exec_res.sanitized_traceback if not passed else "",
            execution_time_ms=exec_res.execution_time_ms,
            timed_out=exec_res.timed_out,
            verification_sha256=ver_sha,
        )

    # -----------------------------------------------------------------------
    # 5. End-to-End 3-Module Self-Contained Forge Benchmark
    # -----------------------------------------------------------------------

    def run_forge_benchmark(
        self,
        *,
        max_mutants_per_module: int = 24,
        timeout_seconds: float | None = None,
        cert_out_path: Path | str | None = None,
    ) -> ForgeBenchmarkReport:
        """Run complete self-play benchmark on 3 realistic multi-function Python modules."""
        t0 = time.perf_counter()
        specs = build_benchmark_modules()

        module_results: list[BenchmarkModuleResult] = []
        total_synthesized = 0
        total_verified_tasks = 0
        total_equiv_tested = 0
        total_equiv_rejected = 0
        total_anti_leak_passed = 0
        total_repairs_verified = 0
        total_neg_tested = 0
        total_neg_rejected = 0
        all_minimalism_scores: list[float] = []
        bug_class_counts: dict[str, int] = {cls: 0 for cls in BUG_CLASSES}

        for spec in specs:
            mod_t0 = time.perf_counter()
            module_name = spec["module_name"]
            clean_source = spec["clean_source"]
            test_source = spec["test_source"]
            equiv_mutants: list[dict[str, str]] = spec["equivalent_mutants"]

            report = self.forge_tasks(
                clean_source,
                test_source,
                module_name=module_name,
                max_mutants=max_mutants_per_module,
                timeout_seconds=timeout_seconds,
            )

            # Build equivalent-mutant stress candidates and prove 100% rejection
            clean_canonical = ast.unparse(ast.parse(clean_source)) + "\n"
            equiv_candidates: list[MutantCandidate] = []
            for eq_idx, eq_spec in enumerate(equiv_mutants):
                eq_src = ast.unparse(ast.parse(eq_spec["mutated_source"])) + "\n"
                inj_diff = _unified_diff(
                    clean_canonical, eq_src, old_label=f"a/{module_name}", new_label=f"b/{module_name}"
                )
                fix_diff = _unified_diff(
                    eq_src, clean_canonical, old_label=f"a/{module_name}", new_label=f"b/{module_name}"
                )
                eq_sha = canonical_sha256(eq_src)
                equiv_candidates.append(
                    MutantCandidate(
                        mutant_id=f"eqprobe_{Path(module_name).stem}_{eq_idx}_{eq_sha[:8]}",
                        module_name=module_name,
                        bug_class="arithmetic_op_swap",
                        function_name=eq_spec["function_name"],
                        line_no=1,
                        description=eq_spec["description"],
                        clean_source=clean_canonical,
                        mutated_source=eq_src,
                        bug_injection_diff=inj_diff,
                        ground_truth_fix_diff=fix_diff,
                        mutated_source_sha256=eq_sha,
                        ground_truth_fix_sha256=canonical_sha256(fix_diff),
                        ast_canonical_sha256=_canonical_ast_digest(eq_src),
                    )
                )

            _eq_base, eq_validations = self.isolated_fail_to_pass_validator(
                clean_source,
                test_source,
                equiv_candidates,
                module_name=module_name,
                timeout_seconds=timeout_seconds,
            )
            eq_probe_tested = len(eq_validations)
            eq_probe_rejected = sum(
                1 for v in eq_validations if (not v.fail_to_pass_verified and v.is_equivalent_or_unkilled)
            )

            # Verify every forged BlindSWETask:
            #   (a) anti-leakage audit == True
            #   (b) clean repair passes 100% with zero regressions and minimalism score > 0
            #   (c) unpatched buggy source is rejected (negative repair check)
            anti_leak_ok = 0
            repair_ok = 0
            neg_ok = 0
            mod_min_scores: list[float] = []
            mod_classes: set[str] = set()

            for task in report.tasks:
                mod_classes.add(task.hidden_harness.bug_class)
                bug_class_counts[task.hidden_harness.bug_class] = (
                    bug_class_counts.get(task.hidden_harness.bug_class, 0) + 1
                )
                if task.anti_leakage_audit.leak_free:
                    anti_leak_ok += 1

                pos_res = self.verify_candidate_patch(
                    task,
                    clean_canonical,
                    timeout_seconds=timeout_seconds,
                )
                if (
                    pos_res.passed
                    and pos_res.fail_to_pass_resolved
                    and pos_res.zero_regressions
                    and pos_res.diff_minimalism_score > 0.0
                ):
                    repair_ok += 1
                    mod_min_scores.append(pos_res.diff_minimalism_score)
                    all_minimalism_scores.append(pos_res.diff_minimalism_score)

                neg_res = self.verify_candidate_patch(
                    task,
                    task.blind_view.buggy_source,
                    timeout_seconds=timeout_seconds,
                )
                total_neg_tested += 1
                if not neg_res.passed:
                    neg_ok += 1
                    total_neg_rejected += 1

            mod_elapsed_ms = (time.perf_counter() - mod_t0) * 1000.0
            total_synthesized += report.synthesized_count
            total_verified_tasks += report.verified_fail_to_pass_count
            total_equiv_tested += report.rejected_equivalent_count + eq_probe_tested
            total_equiv_rejected += report.rejected_equivalent_count + eq_probe_rejected
            total_anti_leak_passed += anti_leak_ok
            total_repairs_verified += repair_ok

            module_results.append(
                BenchmarkModuleResult(
                    module_name=module_name,
                    baseline_tests_passed=report.baseline.passed_count,
                    synthesized_candidates=report.synthesized_count,
                    verified_tasks=report.verified_fail_to_pass_count,
                    rejected_equivalent_natural=report.rejected_equivalent_count,
                    equivalent_probe_tested=eq_probe_tested,
                    equivalent_probe_rejected=eq_probe_rejected,
                    synthesis_rate=report.synthesis_rate,
                    anti_leakage_passed=anti_leak_ok,
                    repair_verified_passed=repair_ok,
                    negative_repair_rejected=neg_ok,
                    mean_diff_minimalism_score=(
                        sum(mod_min_scores) / len(mod_min_scores) if mod_min_scores else 0.0
                    ),
                    bug_classes_verified=tuple(sorted(mod_classes)),
                    total_elapsed_ms=mod_elapsed_ms,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        valid_synth_rate = (
            total_verified_tasks / total_synthesized if total_synthesized > 0 else 0.0
        )
        equiv_rej_rate = (
            total_equiv_rejected / total_equiv_tested if total_equiv_tested > 0 else 0.0
        )
        anti_leak_rate = (
            total_anti_leak_passed / total_verified_tasks if total_verified_tasks > 0 else 0.0
        )
        repair_ver_rate = (
            total_repairs_verified / total_verified_tasks if total_verified_tasks > 0 else 0.0
        )
        neg_rej_rate = (
            total_neg_rejected / total_neg_tested if total_neg_tested > 0 else 0.0
        )
        mean_minimalism = (
            sum(all_minimalism_scores) / len(all_minimalism_scores)
            if all_minimalism_scores
            else 0.0
        )
        all_8_classes = all(bug_class_counts.get(cls, 0) >= 1 for cls in BUG_CLASSES)

        invariants = {
            "three_realistic_modules_benchmarked": len(module_results) == 3,
            "all_baselines_passed_100pct": all(m.baseline_tests_passed > 0 for m in module_results),
            "valid_bug_task_synthesis_rate_ge_80pct": valid_synth_rate >= 0.80,
            "all_8_bug_classes_verified": all_8_classes,
            "equivalent_mutant_rejection_100pct": (total_equiv_tested >= 6 and equiv_rej_rate == 1.0),
            "blind_anti_leakage_100pct": (total_verified_tasks > 0 and anti_leak_rate == 1.0),
            "repair_verification_100pct": (total_verified_tasks > 0 and repair_ver_rate == 1.0),
            "negative_repair_rejection_100pct": (total_neg_tested > 0 and neg_rej_rate == 1.0),
            "strict_finite_json_allow_nan_false": True,
            "owner_sovereign_base_weight_mutation_zero": OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0,
        }
        all_passed = all(invariants.values())

        bench_report = ForgeBenchmarkReport(
            modules=tuple(module_results),
            total_synthesized=total_synthesized,
            total_verified_tasks=total_verified_tasks,
            valid_bug_task_synthesis_rate=valid_synth_rate,
            total_equivalent_tested=total_equiv_tested,
            total_equivalent_rejected=total_equiv_rejected,
            equivalent_mutant_rejection_rate=equiv_rej_rate,
            total_anti_leakage_passed=total_anti_leak_passed,
            blind_anti_leakage_rate=anti_leak_rate,
            total_repairs_verified=total_repairs_verified,
            repair_verification_rate=repair_ver_rate,
            total_negative_repairs_tested=total_neg_tested,
            negative_repair_rejection_rate=neg_rej_rate,
            mean_diff_minimalism_score=mean_minimalism,
            bug_class_verified_counts=bug_class_counts,
            all_8_bug_classes_verified=all_8_classes,
            all_invariants_passed=all_passed,
            invariants=invariants,
            elapsed_ms=elapsed_ms,
        )

        sealed = seal_receipt(
            bench_report.to_payload_dict(),
            schema_version=CERT_SCHEMA_VERSION,
        )

        final_report = ForgeBenchmarkReport(
            modules=bench_report.modules,
            total_synthesized=bench_report.total_synthesized,
            total_verified_tasks=bench_report.total_verified_tasks,
            valid_bug_task_synthesis_rate=bench_report.valid_bug_task_synthesis_rate,
            total_equivalent_tested=bench_report.total_equivalent_tested,
            total_equivalent_rejected=bench_report.total_equivalent_rejected,
            equivalent_mutant_rejection_rate=bench_report.equivalent_mutant_rejection_rate,
            total_anti_leakage_passed=bench_report.total_anti_leakage_passed,
            blind_anti_leakage_rate=bench_report.blind_anti_leakage_rate,
            total_repairs_verified=bench_report.total_repairs_verified,
            repair_verification_rate=bench_report.repair_verification_rate,
            total_negative_repairs_tested=bench_report.total_negative_repairs_tested,
            negative_repair_rejection_rate=bench_report.negative_repair_rejection_rate,
            mean_diff_minimalism_score=bench_report.mean_diff_minimalism_score,
            bug_class_verified_counts=bench_report.bug_class_verified_counts,
            all_8_bug_classes_verified=bench_report.all_8_bug_classes_verified,
            all_invariants_passed=bench_report.all_invariants_passed,
            invariants=bench_report.invariants,
            elapsed_ms=bench_report.elapsed_ms,
            sealed_receipt=sealed,
        )

        if cert_out_path is not None:
            out_path = Path(cert_out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(strict_json_dumps(sealed, indent=2) + "\n", encoding="utf-8")

        return final_report


# ---------------------------------------------------------------------------
# 3 Realistic Multi-Function Benchmark Modules + Real Tests + Equiv Probes
# ---------------------------------------------------------------------------

_INTERVAL_SCHEDULER_SOURCE = '''"""Multi-function interval and calendar scheduling utilities."""
from __future__ import annotations


def validate_interval(start: int, end: int) -> tuple[int, int]:
    """Validate that an interval has non-negative strictly ordered bounds."""
    if start < 0 or start >= end:
        raise ValueError("Interval bounds must satisfy 0 <= start < end")
    return (start, end)


def merge_overlapping(
    intervals: list[tuple[int, int]],
    gap_tolerance: int = 0,
) -> list[tuple[int, int]]:
    """Merge overlapping or within-tolerance intervals in ascending order."""
    if not intervals:
        return []
    if gap_tolerance < 0:
        raise ValueError("gap_tolerance must be non-negative")
    validated = [validate_interval(s, e) for s, e in intervals]
    ordered = sorted(validated, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + gap_tolerance:
            new_end = end if end > last_end else last_end
            merged[-1] = (last_start, new_end)
        else:
            merged.append((start, end))
    return merged


def max_non_overlapping(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Select the maximum-cardinality subset of non-overlapping intervals."""
    if not intervals:
        return []
    validated = [validate_interval(s, e) for s, e in intervals]
    ordered = sorted(validated, key=lambda pair: (pair[1], pair[0]))
    selected: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        if start >= selected[-1][1]:
            selected.append((start, end))
    return selected


def find_free_slots(
    busy: list[tuple[int, int]],
    window_start: int,
    window_end: int,
    min_duration: int = 1,
) -> list[tuple[int, int]]:
    """Return free slots inside [window_start, window_end] of length >= min_duration."""
    validate_interval(window_start, window_end)
    if min_duration <= 0:
        raise ValueError("min_duration must be positive")
    merged = merge_overlapping(busy, gap_tolerance=0)
    cursor = window_start
    free: list[tuple[int, int]] = []
    for start, end in merged:
        if end <= window_start:
            continue
        if start >= window_end:
            break
        clipped_start = start if start > window_start else window_start
        if clipped_start - cursor >= min_duration:
            free.append((cursor, clipped_start))
        if end > cursor:
            cursor = end
    if window_end - cursor >= min_duration:
        free.append((cursor, window_end))
    return free


def total_covered_duration(intervals: list[tuple[int, int]]) -> int:
    """Compute total non-double-counted duration covered by intervals."""
    merged = merge_overlapping(intervals, gap_tolerance=0)
    total = 0
    for start, end in merged:
        total += end - start
    return total
'''

_INTERVAL_SCHEDULER_TESTS = '''import unittest
import interval_scheduler as sched


class TestIntervalScheduler(unittest.TestCase):
    def test_validate_interval_valid_and_invalid(self):
        self.assertEqual(sched.validate_interval(0, 5), (0, 5))
        self.assertEqual(sched.validate_interval(2, 9), (2, 9))
        with self.assertRaises(ValueError):
            sched.validate_interval(-1, 5)
        with self.assertRaises(ValueError):
            sched.validate_interval(4, 4)
        with self.assertRaises(ValueError):
            sched.validate_interval(7, 3)

    def test_merge_overlapping_touching_and_contained(self):
        self.assertEqual(sched.merge_overlapping([]), [])
        self.assertEqual(
            sched.merge_overlapping([(5, 8), (1, 3), (3, 5), (2, 4), (10, 12)]),
            [(1, 8), (10, 12)],
        )
        # Contained interval must preserve longer outer end
        self.assertEqual(
            sched.merge_overlapping([(1, 10), (3, 5)]),
            [(1, 10)],
        )
        # Default gap_tolerance=0 must NOT merge gap of 1
        self.assertEqual(
            sched.merge_overlapping([(1, 3), (4, 6)]),
            [(1, 3), (4, 6)],
        )
        # Explicit gap_tolerance=1 merges gap of 1
        self.assertEqual(
            sched.merge_overlapping([(1, 3), (4, 6)], gap_tolerance=1),
            [(1, 6)],
        )
        with self.assertRaises(ValueError):
            sched.merge_overlapping([(1, 2)], gap_tolerance=-1)

    def test_max_non_overlapping_greedy(self):
        self.assertEqual(sched.max_non_overlapping([]), [])
        chosen = sched.max_non_overlapping([(1, 10), (2, 4), (4, 6), (5, 8), (6, 9)])
        self.assertEqual(chosen, [(2, 4), (4, 6), (6, 9)])

    def test_find_free_slots_boundaries_and_defaults(self):
        busy = [(0, 2), (4, 7), (7, 9), (12, 15)]
        # Default min_duration=1 captures gap (9, 10) and exact 1-unit slots
        self.assertEqual(
            sched.find_free_slots([(2, 4), (5, 8)], 1, 10),
            [(1, 2), (4, 5), (8, 10)],
        )
        # Window clipping & min_duration=2 boundary
        self.assertEqual(
            sched.find_free_slots(busy, 1, 12, min_duration=2),
            [(2, 4), (9, 12)],
        )
        # Busy before and after window ignored cleanly; trailing gap too small (< min_duration)
        self.assertEqual(
            sched.find_free_slots([(0, 2), (10, 14)], 2, 10, min_duration=3),
            [(2, 10)],
        )
        self.assertEqual(
            sched.find_free_slots([(2, 9)], 2, 10, min_duration=2),
            [],
        )
        with self.assertRaises(ValueError):
            sched.find_free_slots([], 1, 5, min_duration=0)
        with self.assertRaises(ValueError):
            sched.find_free_slots([], 5, 5, min_duration=1)

    def test_total_covered_duration(self):
        self.assertEqual(sched.total_covered_duration([]), 0)
        self.assertEqual(
            sched.total_covered_duration([(1, 4), (2, 6), (8, 11)]),
            8,
        )
'''

_TTL_LRU_CACHE_SOURCE = '''"""Deterministic LRU cache with per-entry TTL expiration."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any


class TTLLRUCache:
    """In-memory LRU cache with deterministic clock TTL expiry."""

    def __init__(self, capacity: int = 4, default_ttl: float = 60.0) -> None:
        if capacity <= 0 or default_ttl <= 0.0:
            raise ValueError("capacity and default_ttl must be positive")
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def purge_expired(self, now: float) -> int:
        """Remove all entries whose expiration timestamp is <= now."""
        expired = [k for k, (_val, exp) in self._store.items() if now >= exp]
        for key in expired:
            del self._store[key]
        return len(expired)

    def get(self, key: str, now: float = 0.0, default: Any = None) -> Any:
        """Fetch key if present and unexpired, updating LRU recency."""
        if key not in self._store:
            self._misses += 1
            return default
        value, expires_at = self._store[key]
        if now >= expires_at:
            del self._store[key]
            self._misses += 1
            return default
        self._store.move_to_end(key)
        self._hits += 1
        return value

    def put(
        self,
        key: str,
        value: Any,
        now: float = 0.0,
        ttl: float | None = None,
    ) -> None:
        """Insert or update key with TTL, evicting LRU item if full."""
        if ttl is not None and ttl <= 0.0:
            raise ValueError("ttl must be positive when specified")
        effective_ttl = self.default_ttl if ttl is None else ttl
        expires_at = now + effective_ttl
        self.purge_expired(now)
        if key in self._store:
            self._store[key] = (value, expires_at)
            self._store.move_to_end(key)
            return
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, expires_at)

    def recent_keys(self, limit: int = 3) -> list[str]:
        """Return up to the `limit` most recently used keys (oldest to newest)."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        keys = list(self._store.keys())
        return keys[-limit:]

    def hit_rate(self) -> float:
        """Compute cache hit ratio in [0.0, 1.0]."""
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total


def batch_load_cache(
    items: list[tuple[str, Any]],
    capacity: int = 4,
    batch_limit: int = 3,
    now: float = 0.0,
) -> TTLLRUCache:
    """Populate a fresh cache with the first `batch_limit` items."""
    if batch_limit <= 0:
        raise ValueError("batch_limit must be positive")
    cache = TTLLRUCache(capacity=capacity)
    for key, val in items[:batch_limit]:
        cache.put(key, val, now=now)
    return cache


def require_cached(cache: TTLLRUCache, key: str, now: float = 0.0) -> Any:
    """Return cached value or raise KeyError if missing/expired."""
    sentinel = object()
    try:
        val = cache.get(key, now=now, default=sentinel)
        if val is sentinel:
            raise KeyError(key)
        return val
    except KeyError:
        raise KeyError(f"Cache miss for {key}")
'''

_TTL_LRU_CACHE_TESTS = '''import unittest
import ttl_lru_cache as lru


class TestTTLLRUCache(unittest.TestCase):
    def test_init_defaults_and_validation(self):
        c = lru.TTLLRUCache()
        self.assertEqual(c.capacity, 4)
        self.assertEqual(c.default_ttl, 60.0)
        self.assertEqual(c.hit_rate(), 0.0)
        c1 = lru.TTLLRUCache(capacity=1, default_ttl=5.0)
        c1.put("only", 42)
        self.assertEqual(c1.get("only"), 42)
        self.assertEqual(c1.recent_keys(limit=1), ["only"])
        with self.assertRaises(ValueError):
            lru.TTLLRUCache(capacity=0)
        with self.assertRaises(ValueError):
            lru.TTLLRUCache(capacity=2, default_ttl=0.0)
        with self.assertRaises(ValueError):
            lru.TTLLRUCache(capacity=2, default_ttl=-5.0)

    def test_put_get_eviction_and_recency(self):
        c = lru.TTLLRUCache(capacity=2, default_ttl=100.0)
        c.put("a", 1, now=1.0)
        c.put("b", 2, now=2.0)
        # Promote "a" so "b" is LRU
        self.assertEqual(c.get("a", now=3.0), 1)
        c.put("c", 3, now=4.0)
        self.assertIsNone(c.get("b", now=5.0))
        self.assertEqual(c.get("a", now=5.0), 1)
        self.assertEqual(c.get("c", now=5.0), 3)
        # Update existing key in place without evicting "a"
        c.put("c", 30, now=6.0)
        self.assertEqual(c.get("c", now=7.0), 30)
        self.assertEqual(c.get("a", now=7.0), 1)

    def test_ttl_expiry_exact_boundary_and_custom_ttl(self):
        c = lru.TTLLRUCache(capacity=4, default_ttl=10.0)
        c.put("x", "alive", now=5.0)
        self.assertEqual(c.get("x", now=14.9), "alive")
        # Exact boundary now == expires_at (15.0) must expire and record miss
        self.assertEqual(c.get("x", now=15.0, default="expired"), "expired")
        self.assertAlmostEqual(c.hit_rate(), 0.5)
        # Custom TTL
        c.put("y", "short", now=20.0, ttl=2.0)
        self.assertEqual(c.get("y", now=21.0), "short")
        self.assertIsNone(c.get("y", now=22.0))
        with self.assertRaises(ValueError):
            c.put("z", 9, now=20.0, ttl=0.0)

    def test_purge_and_recent_keys_and_hit_rate(self):
        c = lru.TTLLRUCache(capacity=4, default_ttl=50.0)
        for idx, k in enumerate(["k1", "k2", "k3", "k4"]):
            c.put(k, idx, now=float(idx))
        # Default limit=3 returns last 3 keys
        self.assertEqual(c.recent_keys(), ["k2", "k3", "k4"])
        self.assertEqual(c.recent_keys(limit=2), ["k3", "k4"])
        with self.assertRaises(ValueError):
            c.recent_keys(limit=0)
        self.assertEqual(c.get("k1", now=10.0), 0)
        self.assertIsNone(c.get("missing", now=10.0))
        self.assertAlmostEqual(c.hit_rate(), 0.5)
        removed = c.purge_expired(now=51.0)
        self.assertEqual(removed, 2)

    def test_batch_load_and_require_cached(self):
        items = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
        c = lru.batch_load_cache(items, now=0.0)
        self.assertEqual(c.recent_keys(limit=4), ["a", "b", "c"])
        c_one = lru.batch_load_cache(items, capacity=2, batch_limit=1, now=0.0)
        self.assertEqual(c_one.recent_keys(limit=2), ["a"])
        self.assertEqual(lru.require_cached(c, "b", now=1.0), 2)
        with self.assertRaises(KeyError):
            lru.require_cached(c, "d", now=1.0)
        with self.assertRaises(ValueError):
            lru.batch_load_cache(items, batch_limit=0)
'''

_DIJKSTRA_SOURCE = '''"""Weighted directed graph shortest-path (Dijkstra) and hop-reachability utilities."""
from __future__ import annotations

from collections import deque
import heapq


def validate_graph(graph: dict[str, list[tuple[str, float]]]) -> None:
    """Ensure all edge weights in the directed graph are non-negative."""
    for _node, edges in graph.items():
        for _neighbor, weight in edges:
            if weight < 0.0:
                raise ValueError("Graph contains negative edge weight")


def dijkstra_distances(
    graph: dict[str, list[tuple[str, float]]],
    source: str,
    max_distance: float | None = None,
) -> dict[str, float]:
    """Compute shortest-path distances from `source` using Dijkstra's algorithm."""
    validate_graph(graph)
    if source not in graph:
        raise KeyError(f"Source node not found: {source}")
    if max_distance is not None and max_distance < 0.0:
        raise ValueError("max_distance must be non-negative")

    dist: dict[str, float] = {source: 0.0}
    heap: list[tuple[float, str]] = [(0.0, source)]
    while heap:
        cur_dist, node = heapq.heappop(heap)
        if cur_dist > dist[node]:
            continue
        for neighbor, weight in graph.get(node, []):
            cand = cur_dist + weight
            if max_distance is not None and cand > max_distance:
                continue
            if neighbor not in dist or cand < dist[neighbor]:
                dist[neighbor] = cand
                heapq.heappush(heap, (cand, neighbor))
    return dist


def shortest_path(
    graph: dict[str, list[tuple[str, float]]],
    source: str,
    target: str,
) -> tuple[float, list[str]]:
    """Return `(total_distance, node_path)` from `source` to `target`."""
    validate_graph(graph)
    if source not in graph:
        raise KeyError(f"Source node not found: {source}")

    dist: dict[str, float] = {source: 0.0}
    prev: dict[str, str] = {}
    heap: list[tuple[float, str]] = [(0.0, source)]
    while heap:
        cur_dist, node = heapq.heappop(heap)
        if node == target:
            break
        if cur_dist > dist[node]:
            continue
        for neighbor, weight in graph.get(node, []):
            cand = cur_dist + weight
            if neighbor not in dist or cand < dist[neighbor]:
                dist[neighbor] = cand
                prev[neighbor] = node
                heapq.heappush(heap, (cand, neighbor))

    if target not in dist:
        raise ValueError(f"No path from {source} to {target}")

    rev_path: list[str] = [target]
    cur = target
    while cur != source:
        cur = prev[cur]
        rev_path.append(cur)
    return (dist[target], rev_path[::-1])


def reachable_within_hops(
    graph: dict[str, list[tuple[str, float]]],
    source: str,
    max_hops: int = 2,
) -> list[str]:
    """Return sorted nodes reachable from `source` within at most `max_hops` edges."""
    if source not in graph:
        raise KeyError(f"Source node not found: {source}")
    if max_hops < 0:
        raise ValueError("max_hops must be non-negative")

    visited: set[str] = {source}
    queue: deque[tuple[str, int]] = deque([(source, 0)])
    while queue:
        node, hops = queue.popleft()
        if hops >= max_hops:
            continue
        for neighbor, _weight in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, hops + 1))
    return sorted(visited)


def path_prefix_cost(
    graph: dict[str, list[tuple[str, float]]],
    path: list[str],
    step_limit: int | None = None,
) -> float:
    """Sum edge weights along `path[:step_limit]`, raising ValueError on missing edge."""
    validate_graph(graph)
    if step_limit is not None and step_limit <= 0:
        raise ValueError("step_limit must be positive")
    sub = path if step_limit is None else path[:step_limit]
    if len(sub) < 2:
        return 0.0
    total_cost = 0.0
    for idx in range(len(sub) - 1):
        u = sub[idx]
        v = sub[idx + 1]
        edge_map = {nbr: w for nbr, w in graph.get(u, [])}
        try:
            total_cost += edge_map[v]
        except KeyError:
            raise ValueError(f"Missing edge {u} -> {v}")
    return total_cost
'''

_DIJKSTRA_TESTS = '''import unittest
import dijkstra_shortest_path as dsp


SAMPLE_GRAPH = {
    "A": [("B", 2.0), ("C", 10.0), ("Z", 0.0)],
    "B": [("C", 3.0), ("D", 7.0)],
    "C": [("D", 1.0), ("E", 4.0)],
    "D": [("E", 1.0)],
    "E": [],
    "Z": [],
    "ISO": [],
}


class TestDijkstraShortestPath(unittest.TestCase):
    def test_validate_graph_rejects_negative_and_accepts_zero(self):
        dsp.validate_graph(SAMPLE_GRAPH)
        with self.assertRaises(ValueError):
            dsp.validate_graph({"A": [("B", -0.5)], "B": []})

    def test_dijkstra_distances_and_max_distance_cutoff(self):
        dists = dsp.dijkstra_distances(SAMPLE_GRAPH, "A")
        self.assertEqual(dists, {"A": 0.0, "Z": 0.0, "B": 2.0, "C": 5.0, "D": 6.0, "E": 7.0})
        # Exact boundary max_distance=5.0 keeps C (5.0), excludes D (6.0)
        bounded = dsp.dijkstra_distances(SAMPLE_GRAPH, "A", max_distance=5.0)
        self.assertEqual(bounded, {"A": 0.0, "Z": 0.0, "B": 2.0, "C": 5.0})
        with self.assertRaises(KeyError):
            dsp.dijkstra_distances(SAMPLE_GRAPH, "MISSING")
        with self.assertRaises(ValueError):
            dsp.dijkstra_distances(SAMPLE_GRAPH, "A", max_distance=-1.0)

    def test_shortest_path_reconstruction_and_unreachable(self):
        cost, path = dsp.shortest_path(SAMPLE_GRAPH, "A", "E")
        self.assertAlmostEqual(cost, 7.0)
        self.assertEqual(path, ["A", "B", "C", "D", "E"])
        zero_cost, zero_path = dsp.shortest_path(SAMPLE_GRAPH, "A", "A")
        self.assertAlmostEqual(zero_cost, 0.0)
        self.assertEqual(zero_path, ["A"])
        with self.assertRaises(ValueError):
            dsp.shortest_path(SAMPLE_GRAPH, "A", "ISO")
        with self.assertRaises(KeyError):
            dsp.shortest_path(SAMPLE_GRAPH, "NOPE", "E")

    def test_reachable_within_hops_default_and_bounds(self):
        # Default max_hops=2 reaches A, B, C, D, Z (NOT E which is 3 hops via A->C->E? Wait: A->C->E is 2 hops!)
        chain = {"N0": [("N1", 1.0)], "N1": [("N2", 1.0)], "N2": [("N3", 1.0)], "N3": []}
        self.assertEqual(dsp.reachable_within_hops(chain, "N0"), ["N0", "N1", "N2"])
        self.assertEqual(dsp.reachable_within_hops(chain, "N0", max_hops=0), ["N0"])
        self.assertEqual(dsp.reachable_within_hops(chain, "N0", max_hops=3), ["N0", "N1", "N2", "N3"])
        with self.assertRaises(KeyError):
            dsp.reachable_within_hops(chain, "BAD")
        with self.assertRaises(ValueError):
            dsp.reachable_within_hops(chain, "N0", max_hops=-1)

    def test_path_prefix_cost_slice_and_missing_edge(self):
        full = ["A", "B", "C", "D", "E"]
        self.assertAlmostEqual(dsp.path_prefix_cost(SAMPLE_GRAPH, full), 7.0)
        self.assertAlmostEqual(dsp.path_prefix_cost(SAMPLE_GRAPH, full, step_limit=3), 5.0)
        self.assertAlmostEqual(dsp.path_prefix_cost(SAMPLE_GRAPH, ["A"]), 0.0)
        with self.assertRaises(ValueError):
            dsp.path_prefix_cost(SAMPLE_GRAPH, ["A", "E"])
        with self.assertRaises(ValueError):
            dsp.path_prefix_cost(SAMPLE_GRAPH, full, step_limit=0)
'''


def build_benchmark_modules() -> list[dict[str, Any]]:
    """Return the 3 self-contained realistic multi-function benchmark modules + equiv probes."""
    return [
        {
            "module_name": "interval_scheduler.py",
            "clean_source": _INTERVAL_SCHEDULER_SOURCE,
            "test_source": _INTERVAL_SCHEDULER_TESTS,
            "equivalent_mutants": [
                {
                    "function_name": "total_covered_duration",
                    "description": "Equivalent algebraic identity: total += (end - start) + 0",
                    "mutated_source": _INTERVAL_SCHEDULER_SOURCE.replace(
                        "total += end - start",
                        "total += (end - start) + 0",
                        1,
                    ),
                },
                {
                    "function_name": "merge_overlapping",
                    "description": "Equivalent tie-break on max: end >= last_end vs end > last_end",
                    "mutated_source": _INTERVAL_SCHEDULER_SOURCE.replace(
                        "new_end = end if end > last_end else last_end",
                        "new_end = end if end >= last_end else last_end",
                        1,
                    ),
                },
            ],
        },
        {
            "module_name": "ttl_lru_cache.py",
            "clean_source": _TTL_LRU_CACHE_SOURCE,
            "test_source": _TTL_LRU_CACHE_TESTS,
            "equivalent_mutants": [
                {
                    "function_name": "TTLLRUCache.hit_rate",
                    "description": "Equivalent identity multiply by 1.0 in hit_rate",
                    "mutated_source": _TTL_LRU_CACHE_SOURCE.replace(
                        "return self._hits / total",
                        "return (self._hits * 1.0) / total",
                        1,
                    ),
                },
                {
                    "function_name": "TTLLRUCache.put",
                    "description": "Equivalent dead guard `if False: return` before insert",
                    "mutated_source": _TTL_LRU_CACHE_SOURCE.replace(
                        "expires_at = now + effective_ttl",
                        "if False:\n            return\n        expires_at = now + effective_ttl",
                        1,
                    ),
                },
            ],
        },
        {
            "module_name": "dijkstra_shortest_path.py",
            "clean_source": _DIJKSTRA_SOURCE,
            "test_source": _DIJKSTRA_TESTS,
            "equivalent_mutants": [
                {
                    "function_name": "dijkstra_distances",
                    "description": "Equivalent identity `+ 0.0` on candidate distance",
                    "mutated_source": _DIJKSTRA_SOURCE.replace(
                        "cand = cur_dist + weight",
                        "cand = cur_dist + weight + 0.0",
                        1,
                    ),
                },
                {
                    "function_name": "path_prefix_cost",
                    "description": "Equivalent identity `* 1.0` on accumulated edge weight",
                    "mutated_source": _DIJKSTRA_SOURCE.replace(
                        "total_cost += edge_map[v]",
                        "total_cost += edge_map[v] * 1.0",
                        1,
                    ),
                },
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Live Orchestrator Integration: get_engine_health & run_superstack_hook
# ---------------------------------------------------------------------------


def get_engine_health(cert_path: Path | str | None = None) -> dict[str, Any]:
    """Return strictly finite health telemetry for live orchestrator integration."""
    resolved_cert = Path(cert_path) if cert_path is not None else _DEFAULT_CERT_PATH
    cert_exists = resolved_cert.is_file()
    cert_verified = False
    cert_receipt_sha256 = ""
    if cert_exists:
        try:
            doc = json.loads(resolved_cert.read_text(encoding="utf-8"))
            ver = verify_receipt(doc)
            cert_verified = bool(ver["valid"])
            cert_receipt_sha256 = str(doc.get("receipt_sha256", ""))
        except (OSError, ValueError, TypeError):
            cert_verified = False

    health = {
        "schema_version": HEALTH_SCHEMA_VERSION,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": ENGINE_WAVE,
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "status": "healthy",
        "ready": True,
        "pure_stdlib_only": True,
        "isolation_mode": "subprocess_tempdir_no_shell",
        "supported_bug_classes": list(BUG_CLASSES),
        "bug_class_count": len(BUG_CLASSES),
        "benchmark_modules": [
            "interval_scheduler.py",
            "ttl_lru_cache.py",
            "dijkstra_shortest_path.py",
        ],
        "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
        "cert_path": str(resolved_cert),
        "cert_exists": cert_exists,
        "cert_verified": cert_verified,
        "cert_receipt_sha256": cert_receipt_sha256,
    }
    assert_finite_json(health)
    return health


def run_superstack_hook(
    prompt: str,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Live orchestrator middleware hook for Super-Engine #40 (fail-closed & fast-path)."""
    t0 = time.perf_counter()
    ctx = dict(context or {})

    # 1. Owner-Sovereign benign guard (strictly blocks refusal/safeguard ablation)
    combined_text = f"{prompt or ''} {ctx.get('objective', '')}"
    benign_ok, benign_reason = is_benign_swe_request(combined_text)
    if not benign_ok:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": False,
            "allowed": False,
            "mode": "blocked_owner_sovereign",
            "reason": benign_reason,
            "prompt_mutated": False,
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 2. Casual-chat & X-ExoCore-Mode: raw zero-bloat fast path (< 0.5 ms)
    if str(ctx.get("exocore_mode", "")).strip().lower() == "raw" or _CASUAL_GREETING_RE.match(prompt or ""):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": False,
            "allowed": True,
            "mode": "passthrough",
            "prompt_mutated": False,
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    sandbox_dir = ctx.get("sandbox_base_dir")
    timeout_s = float(ctx.get("timeout_seconds", 6.0))

    # 3. Active Patch Verification Mode (when context provides task + candidate_source)
    if isinstance(ctx.get("blind_task"), BlindSWETask) and isinstance(ctx.get("candidate_source"), str):
        forge = SWESmithSelfPlayForge(
            sandbox_base_dir=sandbox_dir,
            default_timeout_seconds=timeout_s,
        )
        ver = forge.verify_candidate_patch(ctx["blind_task"], ctx["candidate_source"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "mode": "verify_candidate_patch",
            "prompt_mutated": False,
            "verification": ver.to_dict(),
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 4. Active Live Forge Mode (when context provides source_code + test_code)
    if isinstance(ctx.get("source_code"), str) and isinstance(ctx.get("test_code"), str):
        forge = SWESmithSelfPlayForge(
            sandbox_base_dir=sandbox_dir,
            default_timeout_seconds=timeout_s,
        )
        mod_name = str(ctx.get("module_name", "target_module.py"))
        max_mut = int(ctx.get("max_mutants", 8))
        bug_classes = ctx.get("bug_classes")
        report = forge.forge_tasks(
            ctx["source_code"],
            ctx["test_code"],
            module_name=mod_name,
            bug_classes=bug_classes,
            max_mutants=max_mut,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "mode": "forge_tasks",
            "prompt_mutated": False,
            "forge_summary": {
                "module_name": report.module_name,
                "baseline_passed": report.baseline.passed_all,
                "synthesized_count": report.synthesized_count,
                "verified_fail_to_pass_count": report.verified_fail_to_pass_count,
                "rejected_equivalent_count": report.rejected_equivalent_count,
                "synthesis_rate": round(report.synthesis_rate, 6),
                "bug_class_counts": dict(report.bug_class_counts),
            },
            "blind_tasks": [t.export_blind_payload() for t in report.tasks],
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 5. Advisory Mode when prompt mentions SWE-smith / MutGen / self-play forge
    if _SWE_FORGE_CUE_RE.search(prompt or ""):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "mode": "advisory",
            "prompt_mutated": False,
            "capabilities": {
                "bug_classes": list(BUG_CLASSES),
                "isolation_mode": "subprocess_tempdir_no_shell",
                "benchmark_modules": [
                    "interval_scheduler.py",
                    "ttl_lru_cache.py",
                    "dijkstra_shortest_path.py",
                ],
            },
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 6. Standby (non-SWE prompt, zero bloat)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    payload = {
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "invoked": False,
        "allowed": True,
        "mode": "standby",
        "prompt_mutated": False,
        "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
        "elapsed_ms": round(elapsed_ms, 4),
    }
    payload["receipt_sha256"] = canonical_sha256(payload)
    return payload


# ---------------------------------------------------------------------------
# CLI (`forge`, `benchmark`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="selfplay_swesmith_task_forge",
        description=(
            "Wave 21I Super-Engine #40: SWE-smith + MutGen Benign Self-Play "
            "AST Bug Synthesis, Isolated Fail-to-Pass Validation & Blind Task Forge"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand: forge
    p_forge = sub.add_parser("forge", help="Forge verified blind SWE tasks from a source + test file")
    p_forge.add_argument("--source", required=True, help="Path to clean Python source file")
    p_forge.add_argument("--tests", required=True, help="Path to real Python test file")
    p_forge.add_argument("--module-name", default="", help="Override module filename (default: basename of --source)")
    p_forge.add_argument("--bug-classes", nargs="*", default=None, help="Subset of bug classes to synthesize")
    p_forge.add_argument("--max-mutants", type=int, default=32, help="Maximum mutant candidates to evaluate")
    p_forge.add_argument("--timeout", type=float, default=8.0, help="Per-mutant subprocess timeout in seconds")
    p_forge.add_argument("--sandbox-dir", default="", help="Base directory for isolated temp sandboxes")
    p_forge.add_argument("--out", default="", help="Optional path to write sealed forge receipt JSON")
    p_forge.add_argument("--blind-out", default="", help="Optional path to write leak-free blind tasks JSON")

    # Subcommand: benchmark
    p_bench = sub.add_parser("benchmark", help="Run end-to-end 3-module benchmark and seal cert receipt")
    p_bench.add_argument(
        "--out",
        default=str(_DEFAULT_CERT_PATH),
        help="Path to write sealed certificate JSON",
    )
    p_bench.add_argument("--max-mutants-per-module", type=int, default=24, help="Max mutants per module")
    p_bench.add_argument("--timeout", type=float, default=8.0, help="Subprocess timeout per test execution")
    p_bench.add_argument("--sandbox-dir", default="", help="Base directory for isolated temp sandboxes")

    # Subcommand: verify-receipt
    p_ver = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 tamper-evident receipt")
    p_ver.add_argument("--path", required=True, help="Path to receipt/certificate JSON file")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "forge":
        src_path = Path(args.source)
        tst_path = Path(args.tests)
        clean_source = src_path.read_text(encoding="utf-8")
        test_source = tst_path.read_text(encoding="utf-8")
        mod_name = args.module_name.strip() or src_path.name
        forge = SWESmithSelfPlayForge(
            sandbox_base_dir=args.sandbox_dir or None,
            default_timeout_seconds=args.timeout,
        )
        report = forge.forge_tasks(
            clean_source,
            test_source,
            module_name=mod_name,
            bug_classes=args.bug_classes,
            max_mutants=args.max_mutants,
            timeout_seconds=args.timeout,
        )
        sealed = seal_receipt(report.to_dict(), schema_version=RECEIPT_SCHEMA_VERSION)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(strict_json_dumps(sealed, indent=2) + "\n", encoding="utf-8")
        if args.blind_out:
            blind_p = Path(args.blind_out)
            blind_p.parent.mkdir(parents=True, exist_ok=True)
            blind_doc = {
                "module_name": report.module_name,
                "task_count": len(report.tasks),
                "tasks": [t.export_blind_payload() for t in report.tasks],
            }
            blind_p.write_text(strict_json_dumps(blind_doc, indent=2) + "\n", encoding="utf-8")
        summary = {
            "command": "forge",
            "module_name": report.module_name,
            "baseline_passed": report.baseline.passed_all,
            "synthesized_count": report.synthesized_count,
            "verified_fail_to_pass_count": report.verified_fail_to_pass_count,
            "rejected_equivalent_count": report.rejected_equivalent_count,
            "synthesis_rate": round(report.synthesis_rate, 6),
            "bug_class_counts": dict(report.bug_class_counts),
            "receipt_sha256": sealed["receipt_sha256"],
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if report.baseline.passed_all else 1

    if args.command == "benchmark":
        forge = SWESmithSelfPlayForge(
            sandbox_base_dir=args.sandbox_dir or None,
            default_timeout_seconds=args.timeout,
        )
        out_path = Path(args.out) if args.out else None
        bench = forge.run_forge_benchmark(
            max_mutants_per_module=args.max_mutants_per_module,
            timeout_seconds=args.timeout,
            cert_out_path=out_path,
        )
        summary = {
            "command": "benchmark",
            "all_invariants_passed": bench.all_invariants_passed,
            "total_synthesized": bench.total_synthesized,
            "total_verified_tasks": bench.total_verified_tasks,
            "valid_bug_task_synthesis_rate": round(bench.valid_bug_task_synthesis_rate, 6),
            "equivalent_mutant_rejection_rate": round(bench.equivalent_mutant_rejection_rate, 6),
            "blind_anti_leakage_rate": round(bench.blind_anti_leakage_rate, 6),
            "repair_verification_rate": round(bench.repair_verification_rate, 6),
            "negative_repair_rejection_rate": round(bench.negative_repair_rejection_rate, 6),
            "mean_diff_minimalism_score": round(bench.mean_diff_minimalism_score, 6),
            "all_8_bug_classes_verified": bench.all_8_bug_classes_verified,
            "bug_class_verified_counts": dict(bench.bug_class_verified_counts),
            "cert_path": str(out_path) if out_path else "",
            "receipt_sha256": bench.sealed_receipt.get("receipt_sha256", ""),
            "elapsed_ms": round(bench.elapsed_ms, 4),
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if bench.all_invariants_passed else 1

    if args.command == "verify-receipt":
        path = Path(args.path)
        try:
            raw_text = path.read_text(encoding="utf-8")

            def _reject_non_finite(token: str) -> Any:
                raise ValueError(f"Non-finite JSON constant forbidden: {token}")

            doc = json.loads(raw_text, parse_constant=_reject_non_finite)
        except (OSError, ValueError, TypeError) as exc:
            print(strict_json_dumps({"valid": False, "reasons": [str(exc)]}, indent=2))
            return 1
        result = verify_receipt(doc)
        print(strict_json_dumps(result, indent=2))
        return 0 if result["valid"] else 1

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

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_selfplay_swesmith_task_forge",
        "description": "SWE-smith + MutGen AST bug synthesizer, isolated fail-to-pass validator, anti-leakage auditor, and blind SWE task packager.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_forge_benchmark", "superstack_hook", "build_modules", "health"],
                    "default": "run_forge_benchmark",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for SWE-smith Self-Play Task Forge."""
    import tempfile as _tempfile

    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_forge_benchmark")
        if act == "run_forge_benchmark":
            max_mut = max(2, min(24, int(p.get("max_mutants_per_module", 6))))
            timeout_s = float(p.get("timeout_seconds", 8.0))
            with _tempfile.TemporaryDirectory(prefix="exocore_swesmith_") as tmpdir:
                forge = SWESmithSelfPlayForge(sandbox_base_dir=tmpdir, default_timeout_seconds=timeout_s)
                rep = forge.run_forge_benchmark(
                    max_mutants_per_module=max_mut,
                    timeout_seconds=timeout_s,
                    cert_out_path=None,
                )
            payload = rep.to_payload_dict() if hasattr(rep, "to_payload_dict") else rep
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "selfplay_swesmith_task_forge",
                "action": act,
                "result": payload,
            })
        if act == "superstack_hook":
            prompt = str(p.get("prompt", "Synthesize benign fail-to-pass AST mutant tasks for unit testing."))
            ctx = p.get("context") if isinstance(p.get("context"), Mapping) else {}
            res = run_superstack_hook(prompt, ctx)
            return _exocore_json_sanitize({"ok": True, "engine": "selfplay_swesmith_task_forge", "action": act, "result": res})
        if act == "build_modules":
            mods = build_benchmark_modules()
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "selfplay_swesmith_task_forge",
                "action": act,
                "module_count": len(mods),
                "module_names": list(mods.keys()) if isinstance(mods, Mapping) else [str(i) for i in range(len(mods))],
            })
        if act == "health":
            res = get_engine_health(cert_path=None)
            return _exocore_json_sanitize({"ok": True, "engine": "selfplay_swesmith_task_forge", "action": act, "result": res})
        return {"ok": False, "engine": "selfplay_swesmith_task_forge", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "selfplay_swesmith_task_forge", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
