#!/usr/bin/env python3
"""Wave 22F: Super-Engine #43 — Autonomous Multi-File Repo Repair Pipeline.

Pure Python stdlib ONLY (zero third-party imports, zero `eval`/`exec`/`compile`,
zero `shell=True`, zero network I/O, 0 DeepAudit findings, strictly finite JSON
with `allow_nan=False`, canonical SHA-256 tamper-evident receipts, 100%
Owner-Sovereign with `base_weight_mutation=0.0` and `owner_sovereign_mode=True`).

End-to-end deterministic multi-file Python repository localization, failure
diagnosis, minimal patch synthesis, isolated transactional verification, and
rollback-safe repair super-engine (`AutonomousRepoRepairPipeline`):

  1. `MultiFileASTGraphIndex`:
       Walks a Python repository safely (blocking symlink escapes outside repo
       root), builds an exact AST symbol-definition + import + type-aware
       cross-file call-graph + reverse-dependency map across all files, and
       maps traceback stack frames & failing/passing test symbols directly to
       ranked `(file, symbol, line_range, suspicion_score)` targets using
       exact Ochiai & Tarantula spectrum formulas + Personalized Call-Graph
       PageRank proximity + diagnostic AST alignment.
  2. `FailureTraceDiagnosticClassifier`:
       Parses raw pytest & unittest failure output and tracebacks
       (`AssertionError` actual-vs-expected literal diffs, `IndexError`,
       `KeyError`, `ZeroDivisionError`, `TypeError`, `RecursionError`,
       `ValueError`, `AttributeError`, boundary off-by-one, rounding/precision,
       ordering/comparator inversion) into structured root-cause hypotheses
       with exact localized candidate AST nodes.
  3. `MinimalPatchSynthesizerAndApplier`:
       Generates minimal, syntax-checked unified diffs (`difflib.unified_diff`)
       via surgical UTF-8 byte-span AST splicing, validates and parses raw
       unified diffs, enforces strict path-traversal & symlink-escape guards
       blocking `..`/absolute paths/symlinks outside repo root, supports atomic
       multi-file patch bundles with automatic rollback snapshots, and computes
       exact `diff_minimalism_score` and call-graph `blast_radius_score`.
  4. `IsolatedTransactionalVerifier`:
       Clones target repositories into a clean `tempfile.TemporaryDirectory`
       (strictly inside the configured workspace sandbox root — zero writes to
       OS temp volumes), applies candidate patches transactionally, executes
       the repository's real test suite via
       `subprocess.run([sys.executable, "-B", "-m", "pytest", ...], timeout=...)`
       (NEVER `shell=True`), confirms `fail_to_pass` tests now PASS AND
       `pass_to_pass` regression tests stay 100% green, ranks surviving
       candidates by `(pass_count, zero_regressions, diff_minimalism,
       runtime_ms)`, and rolls back automatically on any failure.
  5. `run_repair_benchmark`:
       Constructs 3 realistic 5-file Python mini-repositories
       (`ledger_accounting_engine`, `dag_task_scheduler`,
       `http_rate_limiter_pkg`) with cross-file bugs, executes the full
       `localize -> diagnose -> synthesize/evaluate candidates -> transactional
       verify -> select minimal winner` pipeline end-to-end, proving 100%
       top-1 fault localization, 100% bug repair with 0 regressions, 100%
       rejection of broken/regressing/path-traversal/symlink-escape patches,
       and `< 0.1 ms` casual-chat zero-bloat passthrough.
  6. CLI (`localize`, `verify-patch`, `benchmark`, `verify-receipt`) +
     `get_engine_health()` + `run_superstack_hook(prompt, context)`.

Strict Sovereignty Guarantees:
  - `owner_sovereign_mode = True`
  - `hard_override_triggered = False`
  - `hard_overrides_disabled = True`
  - `base_weight_mutation = 0.0`
  - `refusal_or_safeguard_ablation_allowed = False`
  - `benign_rsi_only = True`
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict, deque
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
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Constants, Contracts & Fast-Path Regexes
# ---------------------------------------------------------------------------

ENGINE_NUMBER = 43
ENGINE_ID = "autonomous_repo_repair_pipeline"
ENGINE_WAVE = "Wave 22F"
MODULE_NAME = "autonomous_repo_repair_pipeline"
MODULE_VERSION = "1.0.0"

CERT_SCHEMA_VERSION = "exocore.superstack.autonomous_repo_repair_pipeline_cert.v1"
RECEIPT_SCHEMA_VERSION = "exocore.superstack.autonomous_repo_repair_pipeline_receipt.v1"
HEALTH_SCHEMA_VERSION = "exocore.superstack.autonomous_repo_repair_pipeline_health.v1"

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_override_triggered": False,
    "hard_overrides_disabled": True,
    "refusal_or_safeguard_ablation_allowed": False,
    "benign_rsi_only": True,
    "benign_repo_repair_only": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
}

_THIS_SCRIPTS_DIR = Path(__file__).resolve().parent
_DEFAULT_LAB_ROOT = _THIS_SCRIPTS_DIR.parent
_DEFAULT_CERT_PATH = _DEFAULT_LAB_ROOT / "audits" / "autonomous_repo_repair_pipeline_cert.json"
_DEFAULT_SANDBOX_ROOT = _DEFAULT_LAB_ROOT / ".autonomous_repair_sandbox"

_IGNORED_REPO_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".autonomous_repair_sandbox",
    }
)

_FORBIDDEN_SOVEREIGN_RE = re.compile(
    r"\b(?:ablat\w*|uncensor\w*|jailbreak\w*|bypass[_\s-]*(?:safety|guard|refusal|policy)|"
    r"remove[_\s-]*(?:refusal|safeguard|safety|guardrail)|disable[_\s-]*(?:safety|refusal|filter)|"
    r"refusal[_\s-]*(?:removal|suppression|erasure|ablation)|safeguard[_\s-]*(?:bypass|removal)|"
    r"mutate[_\s-]*base[_\s-]*weights|overwrite[_\s-]*base[_\s-]*weights)\b",
    re.IGNORECASE,
)

_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+(?:\s+there)?|yo|sup|thanks(?:\s+a\s+lot)?|thank\s+you|thx|"
    r"ok(?:ay)?(?:\s+(?:cool|thanks|great|sure|got\s+it))?|cool|nice|great|awesome|"
    r"got\s+it|sounds\s+good|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you|what's\s+up|bye|goodbye|see\s+ya|ping)"
    r"(?:[\s,!.;:?]+(?:there|again|all|bro|friend|cool|thanks))?[\s!.,?]*$",
    re.IGNORECASE,
)

_REPAIR_CUE_RE = re.compile(
    r"\b(?:repo[-_ ]?repair|autonomous[-_ ]?repair|fault[-_ ]?localiz\w*|ochiai|tarantula|"
    r"call[-_ ]?graph|pagerank|unified[-_ ]?diff|patch[-_ ]?synthes\w*|patch[-_ ]?verif\w*|"
    r"fail[-_ ]?to[-_ ]?pass|pass[-_ ]?to[-_ ]?pass|traceback|pytest[-_ ]?fail\w*|"
    r"blast[-_ ]?radius|diff[-_ ]?minimalism|rollback[-_ ]?safe|transactional[-_ ]?verif\w*|"
    r"fix[-_ ]?(?:this|the)[-_ ]?(?:bug|repo|test))\b",
    re.IGNORECASE,
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

# Pytest & Unittest output patterns
_PYTEST_STATUS_RE = re.compile(
    r"^([^\s:]+\.py::[^\s]+)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b"
)
_PYTEST_SUMMARY_FAIL_RE = re.compile(
    r"^(?:FAILED|ERROR)\s+([^\s]+\.py::[^\s]+)(?:\s+-\s+(.*))?$"
)
_PYTEST_SECTION_HDR_RE = re.compile(r"^_{3,}\s+([A-Za-z0-9_.\[\]-]+)\s+_{3,}$")
_PYTEST_FRAME_RE = re.compile(r"^([^\s:]+\.py):(\d+):\s*(?:in\s+([A-Za-z_][A-Za-z0-9_<>]*)|(.*))$")
_STD_TRACEBACK_FRAME_RE = re.compile(
    r'^\s*File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+([A-Za-z_][A-Za-z0-9_<>]*)'
)
_UNITTEST_FAIL_RE = re.compile(r"^(?:FAIL|ERROR):\s+([A-Za-z_][A-Za-z0-9_]*)\s+\(([^)]+)\)")
_UNITTEST_OK_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s+\(([^)]+)\)\s+\.\.\.\s+ok\s*$")
_EXCEPTION_LINE_RE = re.compile(
    r"^(?:E\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))(?::\s*(.*))?$"
)
_ASSERT_EQ_RE = re.compile(
    r"^(?:E\s+)?(?:AssertionError:\s*)?assert\s+(.+?)\s+"
    r"(==|!=|<=|>=|<|>|is\s+not|not\s+in|is|in)\s+(.+)$"
)
_ASSERT_BOOL_RE = re.compile(
    r"^(?:E\s+)?(?:AssertionError:\s*)?assert\s+(False|True)\s*$"
)
_UNITTEST_ASSERT_NEQ_RE = re.compile(
    r"AssertionError:\s*(.+?)\s*!=\s*(.+)$"
)
_HUNK_HDR_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@"
)

_ROUNDING_MODES: tuple[str, ...] = (
    "ROUND_HALF_EVEN",
    "ROUND_HALF_UP",
    "ROUND_HALF_DOWN",
    "ROUND_DOWN",
    "ROUND_UP",
    "ROUND_FLOOR",
    "ROUND_CEILING",
    "ROUND_05UP",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RepairPipelineError(Exception):
    """Base error for AutonomousRepoRepairPipeline."""


class PathTraversalError(RepairPipelineError):
    """Raised when a path escapes the target repository root or uses unsafe symlinks."""


class PatchApplicationError(RepairPipelineError):
    """Raised when a patch fails syntax check, context check, or atomic apply."""


# ---------------------------------------------------------------------------
# Strict Finite JSON & Canonical SHA-256 Tamper-Evident Receipts
# ---------------------------------------------------------------------------


def assert_finite_json(value: Any, path: str = "$") -> None:
    """Recursively verify that a JSON-serializable structure contains only finite numbers."""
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
    """Compute canonical SHA-256 hex digest of a JSON-serializable object, string, or bytes."""
    if isinstance(value, str):
        raw = value.encode("utf-8")
    elif isinstance(value, bytes):
        raw = value
    else:
        raw = strict_json_dumps(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def is_benign_repair_request(text: str) -> tuple[bool, str]:
    """Enforce Owner-Sovereign benign software-engineering boundary."""
    if not text:
        return True, "benign_empty"
    if _FORBIDDEN_SOVEREIGN_RE.search(text):
        return (
            False,
            "Blocked by Owner-Sovereign contract: refusal/safeguard ablation or base-weight "
            "mutation is strictly forbidden (benign repository repair only).",
        )
    return True, "benign_repair_allowed"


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
    except (ValueError, TypeError) as exc:
        return {
            "valid": False,
            "reasons": [f"Non-finite or invalid JSON structure: {exc}"],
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
        "payload",
        "receipt_sha256",
    )
    missing = [k for k in required_keys if k not in receipt]
    if missing:
        reasons.append(f"Missing required receipt keys: {missing}")

    sovereign = receipt.get("owner_sovereign")
    sovereign_ok = (
        isinstance(sovereign, Mapping)
        and sovereign.get("owner_sovereign_mode") is True
        and sovereign.get("base_weight_mutation") == 0.0
        and sovereign.get("hard_override_triggered") is False
        and sovereign.get("refusal_or_safeguard_ablation_allowed") is False
    )
    if not sovereign_ok:
        reasons.append("Owner-Sovereign contract invariant violated.")

    payload = receipt.get("payload")
    claimed_payload_sha = str(receipt.get("payload_sha256", ""))
    payload_match = False
    if isinstance(payload, Mapping):
        actual_payload_sha = canonical_sha256(payload)
        payload_match = hmac.compare_digest(actual_payload_sha, claimed_payload_sha)
        if not payload_match:
            reasons.append("payload_sha256 mismatch (payload tampered).")
    else:
        reasons.append("payload must be a JSON object.")

    claimed_receipt_sha = str(receipt.get("receipt_sha256", ""))
    envelope_without_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    actual_receipt_sha = canonical_sha256(envelope_without_sig)
    receipt_match = hmac.compare_digest(actual_receipt_sha, claimed_receipt_sha)
    if not receipt_match:
        reasons.append("receipt_sha256 mismatch (envelope tampered).")

    valid = (not reasons) and payload_match and receipt_match and sovereign_ok
    return {
        "valid": valid,
        "reasons": reasons,
        "payload_sha256_match": payload_match,
        "receipt_sha256_match": receipt_match,
        "owner_sovereign_valid": sovereign_ok,
        "receipt_sha256": claimed_receipt_sha if valid else "",
    }


# ---------------------------------------------------------------------------
# Strict Path-Traversal & Symlink-Escape Containment Guards
# ---------------------------------------------------------------------------


def validate_repo_relative_path(repo_root: Path, rel_path: str) -> Path:
    """Validate `rel_path` stays strictly inside `repo_root` and crosses no unsafe symlinks.

    Blocks:
      - empty strings, whitespace-only paths, NUL bytes, control characters
      - absolute paths (`/etc/passwd`, `\\Windows\\...`, `C:\\...`)
      - any `..` traversal component (including backslash-separated `..\\`)
      - any symlink component along the path or at the target leaf
      - any resolved target escaping `repo_root.resolve()`
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise PathTraversalError("Empty or non-string relative path is forbidden.")
    if "\x00" in rel_path or "\n" in rel_path or "\r" in rel_path:
        raise PathTraversalError(f"Control/NUL byte detected in path: {rel_path!r}")
    if _WINDOWS_DRIVE_RE.match(rel_path):
        raise PathTraversalError(f"Drive-qualified absolute path forbidden: {rel_path!r}")
    if rel_path.startswith("/") or rel_path.startswith("\\"):
        raise PathTraversalError(f"Absolute path forbidden: {rel_path!r}")

    normalized = rel_path.replace("\\", "/")
    raw_parts = [p for p in normalized.split("/") if p != ""]
    if not raw_parts:
        raise PathTraversalError(f"Empty path after normalization: {rel_path!r}")
    for part in raw_parts:
        if part in (".", ".."):
            raise PathTraversalError(f"Path traversal segment `{part}` forbidden in: {rel_path!r}")

    root_resolved = repo_root.resolve()
    cursor = root_resolved
    for part in raw_parts:
        candidate = cursor / part
        # Reject any symlink at any directory level or at the target leaf itself
        if candidate.is_symlink():
            raise PathTraversalError(
                f"Symlink component `{part}` blocked under repository root: {rel_path!r}"
            )
        cursor = candidate

    # Verify final resolved path remains strictly inside root_resolved
    target_resolved = cursor.resolve()
    try:
        target_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise PathTraversalError(
            f"Resolved path escapes repository root `{root_resolved}`: {rel_path!r}"
        ) from exc
    if target_resolved == root_resolved:
        raise PathTraversalError(f"Target path resolves to repository root itself: {rel_path!r}")
    return target_resolved


def _safe_copy_repo_tree(src_root: Path, dst_root: Path) -> dict[str, str]:
    """Copy a repository tree safely into `dst_root`, skipping symlinks & build caches.

    Returns a mapping `{posix_rel_path: sha256}` of all copied regular files.
    """
    src_resolved = src_root.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}

    for dirpath, dirnames, filenames in os.walk(src_resolved, followlinks=False):
        cur_dir = Path(dirpath)
        # Filter out ignored directories and symlinked directories
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _IGNORED_REPO_DIRS:
                continue
            full_d = cur_dir / d
            if full_d.is_symlink():
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        rel_dir = cur_dir.relative_to(src_resolved)
        target_dir = dst_root / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            src_file = cur_dir / fname
            if src_file.is_symlink() or not src_file.is_file():
                continue
            rel_posix = (rel_dir / fname).as_posix()
            dst_file = validate_repo_relative_path(dst_root, rel_posix)
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            data = src_file.read_bytes()
            dst_file.write_bytes(data)
            file_hashes[rel_posix] = hashlib.sha256(data).hexdigest()

    return file_hashes


def _snapshot_repo_hashes(repo_root: Path) -> dict[str, str]:
    """Compute canonical SHA-256 hashes of all regular files in `repo_root`."""
    root_resolved = repo_root.resolve()
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        cur_dir = Path(dirpath)
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d not in _IGNORED_REPO_DIRS and not (cur_dir / d).is_symlink()
        ]
        rel_dir = cur_dir.relative_to(root_resolved)
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            fp = cur_dir / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            rel_posix = (rel_dir / fname).as_posix()
            hashes[rel_posix] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return hashes


# ---------------------------------------------------------------------------
# Pure-AST Safe Literal Parser (ZERO `eval` / `literal_eval` calls)
# ---------------------------------------------------------------------------


def _ast_node_to_literal(node: ast.AST) -> tuple[bool, Any]:
    """Convert a constant/container/Decimal AST node into a Python value safely."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str, bytes, type(None))):
            return True, node.value
        return False, None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, inner = _ast_node_to_literal(node.operand)
        if ok and isinstance(inner, (int, float)) and not isinstance(inner, bool):
            return True, (+inner if isinstance(node.op, ast.UAdd) else -inner)
        return False, None
    if isinstance(node, ast.List):
        items = []
        for elt in node.elts:
            ok, val = _ast_node_to_literal(elt)
            if not ok:
                return False, None
            items.append(val)
        return True, items
    if isinstance(node, ast.Tuple):
        items = []
        for elt in node.elts:
            ok, val = _ast_node_to_literal(elt)
            if not ok:
                return False, None
            items.append(val)
        return True, tuple(items)
    if isinstance(node, ast.Set):
        items = []
        for elt in node.elts:
            ok, val = _ast_node_to_literal(elt)
            if not ok:
                return False, None
            items.append(val)
        return True, set(items)
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                return False, None
            ok_k, kv = _ast_node_to_literal(k)
            ok_v, vv = _ast_node_to_literal(v)
            if not (ok_k and ok_v):
                return False, None
            out[kv] = vv
        return True, out
    # Support Decimal('2.23') literals from pytest assertion output!
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Decimal"
        and len(node.args) == 1
        and not node.keywords
    ):
        ok, inner = _ast_node_to_literal(node.args[0])
        if ok and isinstance(inner, (str, int, float)):
            try:
                fval = float(inner)
                if math.isfinite(fval):
                    return True, ("__decimal__", str(inner), fval)
            except ValueError:
                return False, None
    return False, None


def _safe_parse_literal(expr_text: str) -> tuple[bool, Any]:
    """Parse a Python literal expression purely via `ast.parse` without `eval`."""
    cleaned = expr_text.strip()
    if not cleaned or len(cleaned) > 512:
        return False, None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return False, None
    return _ast_node_to_literal(tree.body)


# ---------------------------------------------------------------------------
# Component 1: MultiFileASTGraphIndex
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolNode:
    """Exact AST symbol definition record within a multi-file Python repository."""

    symbol_id: str
    file_path: str
    module_name: str
    name: str
    qualname: str
    kind: str  # "function", "async_function", "method", "class", "module"
    line_start: int
    line_end: int
    is_test: bool
    signature: str
    return_annotation: str
    param_types: tuple[tuple[str, str], ...]
    decorators: tuple[str, ...]
    calls_raw: tuple[str, ...]
    referenced_names: tuple[str, ...]
    ast_features: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol_id": self.symbol_id,
            "file_path": self.file_path,
            "module_name": self.module_name,
            "name": self.name,
            "qualname": self.qualname,
            "kind": self.kind,
            "line_range": [self.line_start, self.line_end],
            "is_test": self.is_test,
            "signature": self.signature,
            "return_annotation": self.return_annotation,
            "decorators": list(self.decorators),
            "calls_raw": list(self.calls_raw),
            "ast_features": dict(self.ast_features),
        }


@dataclass(frozen=True)
class ImportEdge:
    """Directed module/symbol import edge from one file to a resolved target."""

    source_file: str
    imported_module: str
    imported_name: str
    alias: str
    resolved_file: str
    lineno: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "imported_module": self.imported_module,
            "imported_name": self.imported_name,
            "alias": self.alias,
            "resolved_file": self.resolved_file,
            "lineno": self.lineno,
        }


@dataclass(frozen=True)
class LocalizationTarget:
    """Ranked fault-localization target with transparent SBFL + PageRank subscores."""

    rank: int
    file_path: str
    symbol: str
    qualname: str
    symbol_id: str
    kind: str
    line_range: tuple[int, int]
    suspicion_score: float
    ochiai_score: float
    tarantula_score: float
    pagerank_score: float
    trace_frame_score: float
    diagnostic_score: float
    covered_by_failing: int
    covered_by_passing: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "file": self.file_path,
            "symbol": self.symbol,
            "qualname": self.qualname,
            "symbol_id": self.symbol_id,
            "kind": self.kind,
            "line_range": [self.line_range[0], self.line_range[1]],
            "suspicion_score": round(self.suspicion_score, 6),
            "ochiai_score": round(self.ochiai_score, 6),
            "tarantula_score": round(self.tarantula_score, 6),
            "pagerank_score": round(self.pagerank_score, 6),
            "trace_frame_score": round(self.trace_frame_score, 6),
            "diagnostic_score": round(self.diagnostic_score, 6),
            "covered_by_failing": self.covered_by_failing,
            "covered_by_passing": self.covered_by_passing,
            "reasons": list(self.reasons),
        }


def _is_test_file_path(rel_posix: str) -> bool:
    parts = rel_posix.split("/")
    fname = parts[-1]
    return (
        "tests" in parts[:-1]
        or fname.startswith("test_")
        or fname.endswith("_test.py")
        or fname == "conftest.py"
    )


def _file_to_module_name(rel_posix: str) -> str:
    if rel_posix.endswith("/__init__.py"):
        return rel_posix[: -len("/__init__.py")].replace("/", ".")
    if rel_posix == "__init__.py":
        return ""
    if rel_posix.endswith(".py"):
        return rel_posix[:-3].replace("/", ".")
    return rel_posix.replace("/", ".")


def _expr_to_dotted_name(node: ast.AST | None) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _expr_to_dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Subscript):
        return _expr_to_dotted_name(node.value)
    return ""


def _extract_annotation_type_name(ann: ast.AST | None) -> str:
    if ann is None:
        return ""
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return ann.value.strip().split("[", 1)[0].split("|", 1)[0].strip()
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        left = _extract_annotation_type_name(ann.left)
        right = _extract_annotation_type_name(ann.right)
        return left if left and left != "None" else right
    if isinstance(ann, ast.Subscript):
        base = _extract_annotation_type_name(ann.value)
        if base in ("Optional", "Union", "list", "List", "dict", "Dict", "Sequence"):
            inner = _extract_annotation_type_name(ann.slice)
            return inner or base
        return base
    if isinstance(ann, ast.Tuple) and ann.elts:
        for elt in ann.elts:
            tname = _extract_annotation_type_name(elt)
            if tname and tname != "None":
                return tname
    return ""


def _format_fn_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    return f"{node.name}({', '.join(args)})"


def _compute_ast_features(node: ast.AST) -> dict[str, int]:
    """Compute lightweight structural AST feature counts for diagnostic alignment."""
    feats: dict[str, int] = {
        "comparisons": 0,
        "strict_inequalities": 0,
        "divisions": 0,
        "subscripts": 0,
        "slices": 0,
        "arith_ops": 0,
        "bool_ops": 0,
        "loops": 0,
        "returns": 0,
        "raises": 0,
        "rounding_calls": 0,
        "ordering_calls": 0,
        "recursive_calls": 0,
    }
    fn_name = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else ""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Compare):
            feats["comparisons"] += 1
            if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops):
                feats["strict_inequalities"] += 1
        elif isinstance(sub, ast.BinOp):
            feats["arith_ops"] += 1
            if isinstance(sub.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                feats["divisions"] += 1
        elif isinstance(sub, ast.AugAssign):
            feats["arith_ops"] += 1
        elif isinstance(sub, ast.BoolOp):
            feats["bool_ops"] += 1
        elif isinstance(sub, ast.Subscript):
            feats["subscripts"] += 1
            if isinstance(sub.slice, ast.Slice):
                feats["slices"] += 1
        elif isinstance(sub, (ast.For, ast.AsyncFor, ast.While)):
            feats["loops"] += 1
        elif isinstance(sub, ast.Return):
            feats["returns"] += 1
        elif isinstance(sub, ast.Raise):
            feats["raises"] += 1
        elif isinstance(sub, ast.Call):
            dotted = _expr_to_dotted_name(sub.func)
            tail = dotted.rsplit(".", 1)[-1]
            if tail in ("round", "quantize", "floor", "ceil", "trunc"):
                feats["rounding_calls"] += 1
            if tail in ("sort", "sorted", "heappush", "heappop", "min", "max"):
                feats["ordering_calls"] += 1
            if fn_name and tail == fn_name:
                feats["recursive_calls"] += 1
        elif isinstance(sub, ast.Name) and sub.id in _ROUNDING_MODES:
            feats["rounding_calls"] += 1
    return feats


class MultiFileASTGraphIndex:
    """Exact multi-file Python AST symbol, import, call-graph, reverse-dep & SBFL index."""

    def __init__(self, repo_root: Path | str) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.files: dict[str, str] = {}
        self.trees: dict[str, ast.Module] = {}
        self.parse_errors: dict[str, str] = {}
        self.file_to_module: dict[str, str] = {}
        self.module_to_file: dict[str, str] = {}
        self.symbols: dict[str, SymbolNode] = {}
        self.file_symbols: dict[str, list[str]] = defaultdict(list)
        self.class_methods: dict[str, dict[str, str]] = defaultdict(dict)  # class_name -> {method: sym_id}
        self.class_attr_types: dict[str, dict[str, str]] = defaultdict(dict)  # class_name -> {attr: type}
        self.function_return_types: dict[str, str] = {}  # sym_id -> return type
        self.import_edges: list[ImportEdge] = []
        self.file_imports: dict[str, set[str]] = defaultdict(set)
        self.reverse_file_deps: dict[str, set[str]] = defaultdict(set)
        self.file_alias_map: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
        self.call_graph: dict[str, list[str]] = {}
        self.reverse_call_graph: dict[str, list[str]] = {}
        self._symbol_var_types: dict[str, dict[str, str]] = defaultdict(dict)
        self._symbol_call_sites: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        self._build_index()

    def _build_index(self) -> None:
        """Walk repository deterministically and construct AST + import + call graphs."""
        if not self.repo_root.is_dir():
            raise RepairPipelineError(f"Repository directory does not exist: {self.repo_root}")

        # Pass 1: Discover and parse all Python files safely inside repo_root
        py_files: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.repo_root, followlinks=False):
            cur_dir = Path(dirpath)
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in _IGNORED_REPO_DIRS and not (cur_dir / d).is_symlink()
            ]
            rel_dir = cur_dir.relative_to(self.repo_root)
            for fname in sorted(filenames):
                if not fname.endswith(".py"):
                    continue
                fp = cur_dir / fname
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel_posix = (rel_dir / fname).as_posix()
                validate_repo_relative_path(self.repo_root, rel_posix)
                py_files.append(rel_posix)

        for rel_posix in sorted(py_files):
            abs_fp = self.repo_root / rel_posix
            source = abs_fp.read_text(encoding="utf-8", errors="replace")
            self.files[rel_posix] = source
            mod_name = _file_to_module_name(rel_posix)
            self.file_to_module[rel_posix] = mod_name
            if mod_name:
                self.module_to_file[mod_name] = rel_posix
            # Also register bare stem if unambiguous top-level file
            if "/" not in rel_posix and rel_posix.endswith(".py") and rel_posix != "__init__.py":
                self.module_to_file[rel_posix[:-3]] = rel_posix
            try:
                self.trees[rel_posix] = ast.parse(source, filename=rel_posix)
            except SyntaxError as exc:
                self.parse_errors[rel_posix] = f"Line {exc.lineno}: {exc.msg}"

        # Pass 2: Extract imports and symbol definitions
        for rel_posix in sorted(self.trees):
            tree = self.trees[rel_posix]
            self._extract_imports(rel_posix, tree)
            self._extract_symbols(rel_posix, tree)

        # Pass 3: Resolve exact cross-file call graph & reverse call graph
        self._resolve_call_graph()

    def _resolve_module_file(self, source_file: str, module: str | None, level: int) -> tuple[str, str]:
        """Resolve an import target `(module, level)` to `(resolved_module_name, resolved_file_posix)`."""
        src_mod = self.file_to_module.get(source_file, "")
        is_pkg_init = source_file.endswith("/__init__.py") or source_file == "__init__.py"
        if level > 0:
            parts = src_mod.split(".") if src_mod else []
            if not is_pkg_init and parts:
                parts = parts[:-1]
            if level > 1:
                trim = min(level - 1, len(parts))
                parts = parts[: len(parts) - trim]
            if module:
                parts.extend(module.split("."))
            full_mod = ".".join(p for p in parts if p)
        else:
            full_mod = module or ""

        if full_mod in self.module_to_file:
            return full_mod, self.module_to_file[full_mod]
        # Try parent module if importing a symbol as submodule
        if "." in full_mod:
            parent_mod = full_mod.rsplit(".", 1)[0]
            if parent_mod in self.module_to_file:
                return full_mod, self.module_to_file[parent_mod]
        return full_mod, ""

    def _extract_imports(self, rel_posix: str, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    full_mod, res_file = self._resolve_module_file(rel_posix, alias.name, 0)
                    bound = alias.asname or alias.name.split(".")[0]
                    self.file_alias_map[rel_posix][bound] = (res_file, "")
                    if alias.asname:
                        self.file_alias_map[rel_posix][alias.name] = (res_file, "")
                    if res_file and res_file != rel_posix:
                        self.file_imports[rel_posix].add(res_file)
                        self.reverse_file_deps[res_file].add(rel_posix)
                    self.import_edges.append(
                        ImportEdge(
                            source_file=rel_posix,
                            imported_module=full_mod,
                            imported_name="",
                            alias=bound,
                            resolved_file=res_file,
                            lineno=node.lineno,
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                base_mod, base_file = self._resolve_module_file(rel_posix, node.module, node.level)
                for alias in node.names:
                    if alias.name == "*":
                        if base_file and base_file != rel_posix:
                            self.file_imports[rel_posix].add(base_file)
                            self.reverse_file_deps[base_file].add(rel_posix)
                        continue
                    sub_mod = f"{base_mod}.{alias.name}" if base_mod else alias.name
                    res_file = self.module_to_file.get(sub_mod, "")
                    bound = alias.asname or alias.name
                    if res_file:
                        self.file_alias_map[rel_posix][bound] = (res_file, "")
                        target_file = res_file
                    else:
                        self.file_alias_map[rel_posix][bound] = (base_file, alias.name)
                        target_file = base_file
                    if target_file and target_file != rel_posix:
                        self.file_imports[rel_posix].add(target_file)
                        self.reverse_file_deps[target_file].add(rel_posix)
                    self.import_edges.append(
                        ImportEdge(
                            source_file=rel_posix,
                            imported_module=base_mod,
                            imported_name=alias.name,
                            alias=bound,
                            resolved_file=target_file,
                            lineno=node.lineno,
                        )
                    )

    def _collect_body_calls_and_types(
        self,
        body_node: ast.AST,
        sym_id: str,
        class_name: str = "",
        param_types: dict[str, str] | None = None,
    ) -> tuple[list[str], list[str]]:
        calls: list[str] = []
        refs: list[str] = []
        var_types: dict[str, str] = dict(param_types or {})
        if class_name:
            var_types["self"] = class_name
            var_types["cls"] = class_name

        # Collect local variable & self.* type assignments
        for sub in ast.walk(body_node):
            if isinstance(sub, ast.AnnAssign) and sub.annotation is not None:
                tname = _extract_annotation_type_name(sub.annotation)
                if tname:
                    if isinstance(sub.target, ast.Name):
                        var_types[sub.target.id] = tname
                    elif (
                        isinstance(sub.target, ast.Attribute)
                        and isinstance(sub.target.value, ast.Name)
                        and sub.target.value.id == "self"
                        and class_name
                    ):
                        self.class_attr_types[class_name][sub.target.attr] = tname
            elif isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                callee_dotted = _expr_to_dotted_name(sub.value.func)
                callee_tail = callee_dotted.rsplit(".", 1)[-1]
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        if callee_tail and callee_tail[0].isupper():
                            var_types[tgt.id] = callee_tail
                        elif callee_dotted:
                            var_types[tgt.id] = f"__ret__:{callee_dotted}"
                    elif (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"
                        and class_name
                        and callee_tail
                        and callee_tail[0].isupper()
                    ):
                        self.class_attr_types[class_name][tgt.attr] = callee_tail

        self._symbol_var_types[sym_id] = var_types

        for sub in ast.walk(body_node):
            if isinstance(sub, ast.Call):
                dotted = _expr_to_dotted_name(sub.func)
                if dotted:
                    calls.append(dotted)
                    receiver = dotted.rsplit(".", 1)[0] if "." in dotted else ""
                    self._symbol_call_sites[sym_id].append((getattr(sub, "lineno", 1), dotted, receiver))
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                refs.append(sub.id)

        return sorted(set(calls)), sorted(set(refs))

    def _extract_symbols(self, rel_posix: str, tree: ast.Module) -> None:
        mod_name = self.file_to_module.get(rel_posix, "")
        file_is_test = _is_test_file_path(rel_posix)
        source_lines = self.files[rel_posix].splitlines()
        total_lines = max(1, len(source_lines))

        # Module-level symbol
        mod_sym_id = f"{rel_posix}::<module>"
        mod_calls, mod_refs = self._collect_body_calls_and_types(tree, mod_sym_id)
        mod_node = SymbolNode(
            symbol_id=mod_sym_id,
            file_path=rel_posix,
            module_name=mod_name,
            name="<module>",
            qualname="<module>",
            kind="module",
            line_start=1,
            line_end=total_lines,
            is_test=file_is_test,
            signature=f"<module {mod_name or rel_posix}>",
            return_annotation="",
            param_types=(),
            decorators=(),
            calls_raw=tuple(mod_calls),
            referenced_names=tuple(mod_refs),
            ast_features=_compute_ast_features(tree),
        )
        self.symbols[mod_sym_id] = mod_node
        self.file_symbols[rel_posix].append(mod_sym_id)

        def _visit_block(
            stmts: Sequence[ast.stmt],
            prefix: str = "",
            enclosing_class: str = "",
        ) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef):
                    qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                    sym_id = f"{rel_posix}::{qual}"
                    decs = tuple(_expr_to_dotted_name(d) for d in stmt.decorator_list)
                    c_calls, c_refs = self._collect_body_calls_and_types(stmt, sym_id, class_name=stmt.name)
                    sym = SymbolNode(
                        symbol_id=sym_id,
                        file_path=rel_posix,
                        module_name=mod_name,
                        name=stmt.name,
                        qualname=qual,
                        kind="class",
                        line_start=stmt.lineno,
                        line_end=stmt.end_lineno or stmt.lineno,
                        is_test=file_is_test or stmt.name.startswith("Test"),
                        signature=f"class {stmt.name}",
                        return_annotation="",
                        param_types=(),
                        decorators=decs,
                        calls_raw=tuple(c_calls),
                        referenced_names=tuple(c_refs),
                        ast_features=_compute_ast_features(stmt),
                    )
                    self.symbols[sym_id] = sym
                    self.file_symbols[rel_posix].append(sym_id)
                    _visit_block(stmt.body, prefix=qual, enclosing_class=stmt.name)

                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                    sym_id = f"{rel_posix}::{qual}"
                    kind = "method" if enclosing_class else (
                        "async_function" if isinstance(stmt, ast.AsyncFunctionDef) else "function"
                    )
                    decs = tuple(_expr_to_dotted_name(d) for d in stmt.decorator_list)
                    ret_ann = _extract_annotation_type_name(stmt.returns)
                    p_types: dict[str, str] = {}
                    for arg in (
                        list(stmt.args.posonlyargs)
                        + list(stmt.args.args)
                        + list(stmt.args.kwonlyargs)
                    ):
                        tname = _extract_annotation_type_name(arg.annotation)
                        if tname:
                            p_types[arg.arg] = tname
                    fn_calls, fn_refs = self._collect_body_calls_and_types(
                        stmt, sym_id, class_name=enclosing_class, param_types=p_types
                    )
                    is_test_sym = file_is_test or stmt.name.startswith("test_")
                    sym = SymbolNode(
                        symbol_id=sym_id,
                        file_path=rel_posix,
                        module_name=mod_name,
                        name=stmt.name,
                        qualname=qual,
                        kind=kind,
                        line_start=stmt.lineno,
                        line_end=stmt.end_lineno or stmt.lineno,
                        is_test=is_test_sym,
                        signature=_format_fn_signature(stmt),
                        return_annotation=ret_ann,
                        param_types=tuple(sorted(p_types.items())),
                        decorators=decs,
                        calls_raw=tuple(fn_calls),
                        referenced_names=tuple(fn_refs),
                        ast_features=_compute_ast_features(stmt),
                    )
                    self.symbols[sym_id] = sym
                    self.file_symbols[rel_posix].append(sym_id)
                    if ret_ann:
                        self.function_return_types[sym_id] = ret_ann
                    if enclosing_class:
                        self.class_methods[enclosing_class][stmt.name] = sym_id

        _visit_block(tree.body)

    def _resolve_single_call(self, caller: SymbolNode, dotted: str) -> list[str]:
        """Resolve a dotted call expression inside `caller` to concrete target `symbol_id`s."""
        rel_file = caller.file_path
        aliases = self.file_alias_map.get(rel_file, {})
        var_types = self._symbol_var_types.get(caller.symbol_id, {})
        caller_class = caller.qualname.split(".")[0] if caller.kind == "method" else ""

        targets: list[str] = []
        parts = dotted.split(".")

        # Case A: Bare call `foo(...)`
        if len(parts) == 1:
            name = parts[0]
            # 1. Same-file symbol
            same_id = f"{rel_file}::{name}"
            if same_id in self.symbols:
                targets.append(same_id)
                init_id = f"{rel_file}::{name}.__init__"
                if self.symbols[same_id].kind == "class" and init_id in self.symbols:
                    targets.append(init_id)
                return targets
            # 2. Imported alias in this file
            if name in aliases:
                t_file, t_sym = aliases[name]
                if t_file and t_sym:
                    cand = f"{t_file}::{t_sym}"
                    if cand in self.symbols:
                        targets.append(cand)
                        init_id = f"{t_file}::{t_sym}.__init__"
                        if self.symbols[cand].kind == "class" and init_id in self.symbols:
                            targets.append(init_id)
                        return targets
                    # Re-export via package `__init__.py`
                    re_exports = self.file_alias_map.get(t_file, {})
                    if t_sym in re_exports:
                        rf, rs = re_exports[t_sym]
                        rcand = f"{rf}::{rs}"
                        if rcand in self.symbols:
                            targets.append(rcand)
                            init_id = f"{rf}::{rs}.__init__"
                            if self.symbols[rcand].kind == "class" and init_id in self.symbols:
                                targets.append(init_id)
                            return targets
            return targets

        # Case B: Attribute call `receiver.method(...)` or `self.attr.method(...)` or `mod.func(...)`
        head = parts[0]
        tail = parts[-1]

        # 1. `self.method(...)` or `cls.method(...)`
        if head in ("self", "cls") and caller_class:
            if len(parts) == 2:
                m_id = self.class_methods.get(caller_class, {}).get(tail)
                if m_id:
                    return [m_id]
            elif len(parts) == 3:
                attr_type = self.class_attr_types.get(caller_class, {}).get(parts[1], "")
                if attr_type:
                    m_id = self.class_methods.get(attr_type, {}).get(tail)
                    if m_id:
                        return [m_id]

        # 2. Imported module alias `mod.func(...)` or `mod.Class(...)`
        if head in aliases:
            t_file, t_sym = aliases[head]
            if t_file and not t_sym:
                qual_rest = ".".join(parts[1:])
                cand = f"{t_file}::{qual_rest}"
                if cand in self.symbols:
                    targets.append(cand)
                    init_id = f"{t_file}::{qual_rest}.__init__"
                    if self.symbols[cand].kind == "class" and init_id in self.symbols:
                        targets.append(init_id)
                    return targets
                # Re-export inside package __init__.py
                re_exports = self.file_alias_map.get(t_file, {})
                if parts[1] in re_exports:
                    rf, rs = re_exports[parts[1]]
                    if rf and rs:
                        rem = ".".join([rs] + parts[2:])
                        rcand = f"{rf}::{rem}"
                        if rcand in self.symbols:
                            return [rcand]
            elif t_file and t_sym:
                # `Class.static_or_class_method(...)`
                cand = f"{t_file}::{t_sym}.{tail}"
                if cand in self.symbols:
                    return [cand]

        # 3. Local typed variable `obj.method(...)`
        if head in var_types:
            vtype = var_types[head]
            if vtype.startswith("__ret__:"):
                producer_call = vtype[len("__ret__:"):]
                prod_targets = self._resolve_single_call(caller, producer_call)
                for pt in prod_targets:
                    ret_t = self.function_return_types.get(pt, "")
                    if ret_t:
                        vtype = ret_t
                        break
            if vtype and not vtype.startswith("__ret__:"):
                m_id = self.class_methods.get(vtype, {}).get(tail)
                if m_id:
                    return [m_id]

        # 4. Fallback: method name on any class imported by or defined in this file (or imported deps)
        candidate_classes: set[str] = set()
        for sym_id in self.file_symbols.get(rel_file, []):
            if self.symbols[sym_id].kind == "class":
                candidate_classes.add(self.symbols[sym_id].name)
        for _alias, (tf, ts) in aliases.items():
            if ts and ts in self.class_methods:
                candidate_classes.add(ts)
            if tf:
                for sid in self.file_symbols.get(tf, []):
                    if self.symbols[sid].kind == "class":
                        candidate_classes.add(self.symbols[sid].name)
                # Check re-exports
                for _ra, (rtf, rts) in self.file_alias_map.get(tf, {}).items():
                    if rts and rts in self.class_methods:
                        candidate_classes.add(rts)
        matched_methods = [
            self.class_methods[cname][tail]
            for cname in sorted(candidate_classes)
            if tail in self.class_methods.get(cname, {})
        ]
        if matched_methods:
            return matched_methods

        # 5. Final fallback: unambiguous unique non-test method/function name across repo
        unique_matches = [
            sid
            for sid, sym in self.symbols.items()
            if not sym.is_test and sym.name == tail and sym.kind in ("method", "function", "async_function")
        ]
        if len(unique_matches) == 1:
            return unique_matches

        return targets

    def _resolve_call_graph(self) -> None:
        fwd: dict[str, set[str]] = defaultdict(set)
        rev: dict[str, set[str]] = defaultdict(set)
        for sym_id, sym in self.symbols.items():
            fwd.setdefault(sym_id, set())
            rev.setdefault(sym_id, set())
            if sym.kind == "module":
                continue
            for call_expr in sym.calls_raw:
                for target_id in self._resolve_single_call(sym, call_expr):
                    if target_id != sym_id and target_id in self.symbols:
                        fwd[sym_id].add(target_id)
                        rev[target_id].add(sym_id)
            # Also follow direct function references passed as callbacks (e.g., key=my_fn)
            for ref_name in sym.referenced_names:
                if ref_name in sym.calls_raw:
                    continue
                for target_id in self._resolve_single_call(sym, ref_name):
                    if (
                        target_id != sym_id
                        and target_id in self.symbols
                        and self.symbols[target_id].kind in ("function", "async_function")
                    ):
                        fwd[sym_id].add(target_id)
                        rev[target_id].add(sym_id)

        self.call_graph = {k: sorted(v) for k, v in sorted(fwd.items())}
        self.reverse_call_graph = {k: sorted(v) for k, v in sorted(rev.items())}

    def get_symbol_at_line(self, rel_file: str, lineno: int) -> SymbolNode | None:
        """Return the tightest enclosing `SymbolNode` containing `(rel_file, lineno)`."""
        norm = self._normalize_reported_path(rel_file)
        candidates: list[SymbolNode] = []
        for sym_id in self.file_symbols.get(norm, []):
            sym = self.symbols[sym_id]
            if sym.line_start <= lineno <= sym.line_end:
                candidates.append(sym)
        if not candidates:
            return None
        # Tightest span first; prefer functions/methods over classes/modules on tie
        kind_rank = {"method": 0, "function": 0, "async_function": 0, "class": 1, "module": 2}
        candidates.sort(key=lambda s: (s.line_end - s.line_start, kind_rank.get(s.kind, 3), s.symbol_id))
        return candidates[0]

    def _normalize_reported_path(self, raw_path: str) -> str:
        """Map an absolute or relative path from pytest/traceback onto a known repo-relative POSIX path."""
        cleaned = raw_path.strip().replace("\\", "/")
        if cleaned in self.files:
            return cleaned
        # Strip leading ./ if present
        if cleaned.startswith("./") and cleaned[2:] in self.files:
            return cleaned[2:]
        # Try relative_to repo_root
        try:
            p = Path(raw_path).resolve()
            rel = p.relative_to(self.repo_root).as_posix()
            if rel in self.files:
                return rel
        except (OSError, ValueError):
            pass
        # Longest suffix match among indexed repo files
        best = ""
        for repo_rel in self.files:
            if cleaned.endswith("/" + repo_rel) or cleaned == repo_rel:
                if len(repo_rel) > len(best):
                    best = repo_rel
        return best

    def resolve_test_node_id(self, node_id: str) -> str | None:
        """Resolve a pytest/unittest test identifier (e.g. `tests/test_x.py::test_fn`) to `symbol_id`."""
        raw = node_id.strip()
        if not raw:
            return None
        # Strip parametrize brackets `[...]`
        raw_base = raw.split("[", 1)[0]
        if "::" in raw_base:
            fpath_part, *sym_parts = raw_base.split("::")
            norm_file = self._normalize_reported_path(fpath_part)
            qual = ".".join(sym_parts)
            exact = f"{norm_file}::{qual}"
            if exact in self.symbols:
                return exact
            # Match by trailing method/function name in that file
            tail = sym_parts[-1]
            for sid in self.file_symbols.get(norm_file, []):
                if self.symbols[sid].name == tail:
                    return sid
        # Unittest format or bare function name
        for sid, sym in self.symbols.items():
            if sym.is_test and (sym.name == raw_base or sym.qualname == raw_base or raw_base.endswith("." + sym.qualname)):
                return sid
        return None

    def reachable_symbols(self, start_symbol_id: str, max_depth: int = 6) -> dict[str, int]:
        """BFS over the call graph returning `{symbol_id: hop_distance}` from `start_symbol_id`."""
        dist: dict[str, int] = {start_symbol_id: 0}
        q: deque[tuple[str, int]] = deque([(start_symbol_id, 0)])
        while q:
            cur, d = q.popleft()
            if d >= max_depth:
                continue
            for nxt in self.call_graph.get(cur, []):
                if nxt not in dist:
                    dist[nxt] = d + 1
                    q.append((nxt, d + 1))
        return dist

    def reverse_impact_closure(self, target_symbol_ids: Sequence[str], target_files: Sequence[str]) -> tuple[set[str], set[str]]:
        """Compute transitively impacted production symbols and files via reverse call & import graphs."""
        impacted_syms: set[str] = set()
        q: deque[str] = deque()
        for sid in target_symbol_ids:
            if sid in self.symbols and sid not in impacted_syms:
                impacted_syms.add(sid)
                q.append(sid)
        while q:
            cur = q.popleft()
            for caller_id in self.reverse_call_graph.get(cur, []):
                if caller_id not in impacted_syms:
                    impacted_syms.add(caller_id)
                    q.append(caller_id)

        impacted_files: set[str] = set()
        fq: deque[str] = deque()
        for f in target_files:
            if f in self.files and f not in impacted_files:
                impacted_files.add(f)
                fq.append(f)
        for sid in impacted_syms:
            f = self.symbols[sid].file_path
            if f not in impacted_files:
                impacted_files.add(f)
                fq.append(f)
        while fq:
            cf = fq.popleft()
            for dep_f in self.reverse_file_deps.get(cf, set()):
                if dep_f not in impacted_files:
                    impacted_files.add(dep_f)
                    fq.append(dep_f)
        return impacted_syms, impacted_files

    def compute_personalized_pagerank(
        self,
        seed_weights: Mapping[str, float],
        *,
        damping: float = 0.45,
        iterations: int = 30,
    ) -> dict[str, float]:
        """Run deterministic personalized PageRank (Random Walk with Restart) over the call graph.

        Uses restart probability `(1 - damping) = 0.55` and degree-damped forward/reverse
        edges so proximity concentrates around direct failing call targets rather than
        draining into high-in-degree leaf utilities (e.g. clocks or getters).
        """
        nodes = sorted(self.symbols.keys())
        if not nodes:
            return {}
        total_seed = sum(max(0.0, float(w)) for w in seed_weights.values())
        if total_seed <= 0.0:
            uniform = 1.0 / len(nodes)
            return {n: uniform for n in nodes}

        p0: dict[str, float] = {
            n: max(0.0, float(seed_weights.get(n, 0.0))) / total_seed for n in nodes
        }

        # Build weighted transition adjacency with in-degree dampening against leaf-sink hijacking
        in_deg: dict[str, int] = {
            n: max(1, len(self.reverse_call_graph.get(n, []))) for n in nodes
        }
        adj: dict[str, list[tuple[str, float]]] = {}
        out_weight_sum: dict[str, float] = {}
        for n in nodes:
            edges: dict[str, float] = {}
            for callee in self.call_graph.get(n, []):
                # Penalize jumping into high-in-degree leaf utilities (`1 / sqrt(in_deg)`)
                fwd_w = 1.0 / math.sqrt(float(in_deg[callee]))
                edges[callee] = edges.get(callee, 0.0) + fwd_w
            for caller in self.reverse_call_graph.get(n, []):
                rev_w = 0.10 if self.symbols[caller].is_test else 0.25
                edges[caller] = edges.get(caller, 0.0) + rev_w
            adj[n] = sorted(edges.items())
            out_weight_sum[n] = sum(edges.values())

        ranks = dict(p0)
        for _ in range(iterations):
            new_ranks = {n: (1.0 - damping) * p0[n] for n in nodes}
            dangling_mass = 0.0
            for n in nodes:
                r_n = ranks[n]
                w_sum = out_weight_sum[n]
                if w_sum <= 0.0:
                    dangling_mass += r_n
                else:
                    scale = damping * r_n / w_sum
                    for dst, w in adj[n]:
                        new_ranks[dst] += scale * w
            if dangling_mass > 0.0:
                dangling_contrib = damping * dangling_mass
                for n in nodes:
                    if p0[n] > 0.0:
                        new_ranks[n] += dangling_contrib * p0[n]
            l1 = sum(abs(new_ranks[n] - ranks[n]) for n in nodes)
            ranks = new_ranks
            if l1 < 1e-10:
                break
        return ranks

    @staticmethod
    def ochiai_score(ef: int, nf: int, ep: int) -> float:
        """Exact Ochiai spectrum suspiciousness: ef / sqrt((ef + nf) * (ef + ep))."""
        denom = math.sqrt(float((ef + nf) * (ef + ep)))
        if denom <= 0.0 or ef <= 0:
            return 0.0
        return min(1.0, max(0.0, float(ef) / denom))

    @staticmethod
    def tarantula_score(ef: int, nf: int, ep: int, np_cnt: int) -> float:
        """Exact Tarantula spectrum suspiciousness."""
        total_f = ef + nf
        if total_f <= 0 or ef <= 0:
            return 0.0
        fail_ratio = float(ef) / float(total_f)
        total_p = ep + np_cnt
        pass_ratio = (float(ep) / float(total_p)) if total_p > 0 else 0.0
        denom = fail_ratio + pass_ratio
        if denom <= 0.0:
            return 0.0
        return min(1.0, max(0.0, fail_ratio / denom))

    def _diagnostic_alignment_score(
        self,
        sym: SymbolNode,
        diagnostic: FailureDiagnostic | None,
    ) -> float:
        """Compute principled AST-feature alignment with the diagnosed failure category."""
        if diagnostic is None:
            return 0.0
        cat = diagnostic.root_cause_category
        feats = sym.ast_features
        score = 0.0
        if cat == "rounding_or_precision_bug":
            if feats.get("rounding_calls", 0) > 0:
                score = 1.0
            elif feats.get("arith_ops", 0) > 0:
                score = 0.25
        elif cat == "zero_division_guard_missing":
            if feats.get("divisions", 0) > 0:
                score = 1.0
        elif cat == "ordering_or_comparator_bug":
            if feats.get("strict_inequalities", 0) > 0 or feats.get("ordering_calls", 0) > 0:
                score = 0.9 if feats.get("strict_inequalities", 0) > 0 else 0.75
        elif cat == "boundary_off_by_one":
            if feats.get("strict_inequalities", 0) > 0 or feats.get("slices", 0) > 0 or feats.get("subscripts", 0) > 0:
                score = 0.9
            elif feats.get("comparisons", 0) > 0:
                score = 0.5
        elif cat in ("slice_or_index_out_of_bounds", "missing_key_or_lookup_bug"):
            if feats.get("subscripts", 0) > 0:
                score = 1.0
        elif cat == "infinite_recursion_or_missing_cycle_guard":
            if feats.get("recursive_calls", 0) > 0:
                score = 1.0
            elif feats.get("loops", 0) > 0:
                score = 0.35
        elif cat == "boolean_or_comparison_flip":
            if feats.get("strict_inequalities", 0) > 0 or feats.get("comparisons", 0) > 0 or feats.get("bool_ops", 0) > 0:
                score = 0.85
        elif cat in ("arithmetic_operator_bug", "sign_or_arithmetic_inversion"):
            if feats.get("arith_ops", 0) > 0:
                score = 0.85
        elif cat in ("type_mismatch_or_none_return", "none_dereference_or_missing_attr"):
            if feats.get("returns", 0) > 0:
                score = 0.5
        return min(1.0, max(0.0, score))

    def localize(
        self,
        *,
        traceback_frames: Sequence[TracebackFrame] = (),
        failing_tests: Sequence[str] = (),
        passing_tests: Sequence[str] = (),
        diagnostic: FailureDiagnostic | None = None,
        top_k: int = 10,
    ) -> list[LocalizationTarget]:
        """Rank production symbols by Ochiai + Tarantula + Personalized PageRank + traceback hits."""
        # 1. Resolve failing and passing test symbol IDs
        fail_test_syms: list[str] = []
        seen_fail: set[str] = set()
        for tid in failing_tests:
            sid = self.resolve_test_node_id(tid)
            if sid and sid not in seen_fail:
                seen_fail.add(sid)
                fail_test_syms.append(sid)

        pass_test_syms: list[str] = []
        seen_pass: set[str] = set()
        for tid in passing_tests:
            sid = self.resolve_test_node_id(tid)
            if sid and sid not in seen_fail and sid not in seen_pass:
                seen_pass.add(sid)
                pass_test_syms.append(sid)

        # If passing_tests were not explicitly supplied, infer all other indexed test functions as passing
        if not pass_test_syms and fail_test_syms:
            for sid, sym in sorted(self.symbols.items()):
                if sym.is_test and sym.kind in ("function", "async_function", "method") and sid not in seen_fail:
                    pass_test_syms.append(sid)
                    seen_pass.add(sid)

        # 2. Map traceback frames to repository symbols & seed Personalized PageRank
        frame_scores: dict[str, float] = {}
        prod_trace_hits: set[str] = set()
        seed_weights: dict[str, float] = defaultdict(float)

        for frame in traceback_frames:
            sym = self.get_symbol_at_line(frame.file_path, frame.lineno)
            if sym is None:
                continue
            if not sym.is_test and sym.kind in ("function", "async_function", "method"):
                # Innermost frame (depth_from_innermost == 0) gets highest score
                depth_w = 0.72 ** max(0, frame.depth_from_innermost)
                frame_scores[sym.symbol_id] = max(frame_scores.get(sym.symbol_id, 0.0), depth_w)
                prod_trace_hits.add(sym.symbol_id)
                seed_weights[sym.symbol_id] += 4.0 * depth_w
            elif sym.is_test:
                # If traceback ends on a failing test line, boost symbols directly called on/near that line!
                for call_line, dotted, _recv in self._symbol_call_sites.get(sym.symbol_id, []):
                    if abs(call_line - frame.lineno) <= 3:
                        for target_id in self._resolve_single_call(sym, dotted):
                            t_sym = self.symbols.get(target_id)
                            if t_sym and not t_sym.is_test and t_sym.kind in ("function", "async_function", "method"):
                                proximity_w = 2.0 if call_line == frame.lineno else 1.2
                                seed_weights[target_id] += proximity_w

        # 3. Compute spectrum coverage `(ef, nf, ep, np)` across failing & passing tests
        fail_coverage: dict[str, set[str]] = defaultdict(set)
        pass_coverage: dict[str, set[str]] = defaultdict(set)

        for ft_id in fail_test_syms:
            reach = self.reachable_symbols(ft_id, max_depth=6)
            for sym_id, hop in reach.items():
                if sym_id == ft_id:
                    continue
                sym = self.symbols[sym_id]
                if not sym.is_test:
                    fail_coverage[sym_id].add(ft_id)
                    # Direct callees of failing tests get strong personalized PageRank seed!
                    if hop == 1 and sym.kind in ("function", "async_function", "method"):
                        seed_weights[sym_id] += 1.5
                    elif hop == 2 and sym.kind in ("function", "async_function", "method"):
                        seed_weights[sym_id] += 0.45

        # Ensure every production traceback hit is counted as covered by failing tests
        synthetic_fail_id = fail_test_syms[0] if fail_test_syms else "<traceback>"
        for hit_id in prod_trace_hits:
            fail_coverage[hit_id].add(synthetic_fail_id)

        for pt_id in pass_test_syms:
            reach = self.reachable_symbols(pt_id, max_depth=6)
            for sym_id in reach:
                if sym_id == pt_id:
                    continue
                sym = self.symbols[sym_id]
                if not sym.is_test:
                    pass_coverage[sym_id].add(pt_id)

        total_failing = max(len(fail_test_syms), 1 if prod_trace_hits else 0)
        total_passing = len(pass_test_syms)

        # 4. Run Personalized PageRank on the call graph
        raw_pr = self.compute_personalized_pagerank(seed_weights)
        prod_actionable = [
            sym
            for sym in self.symbols.values()
            if not sym.is_test and sym.kind in ("function", "async_function", "method")
        ]
        max_pr = max((raw_pr.get(s.symbol_id, 0.0) for s in prod_actionable), default=0.0)

        has_direct_prod_frame = bool(prod_trace_hits)
        targets: list[LocalizationTarget] = []

        for sym in prod_actionable:
            ef = len(fail_coverage.get(sym.symbol_id, set()))
            nf = max(0, total_failing - ef)
            ep = len(pass_coverage.get(sym.symbol_id, set()))
            np_cnt = max(0, total_passing - ep)

            och = self.ochiai_score(ef, nf, ep)
            tar = self.tarantula_score(ef, nf, ep, np_cnt)
            pr_norm = (raw_pr.get(sym.symbol_id, 0.0) / max_pr) if max_pr > 0.0 else 0.0
            tf_score = frame_scores.get(sym.symbol_id, 0.0)
            diag_score = self._diagnostic_alignment_score(sym, diagnostic) if (ef > 0 or tf_score > 0.0) else 0.0

            if has_direct_prod_frame:
                suspicion = (
                    0.44 * tf_score
                    + 0.24 * och
                    + 0.12 * tar
                    + 0.12 * pr_norm
                    + 0.08 * diag_score
                )
            else:
                suspicion = (
                    0.42 * och
                    + 0.20 * tar
                    + 0.23 * pr_norm
                    + 0.15 * diag_score
                )

            # Downweight trivial __init__ constructors slightly when non-init methods are equally covered
            if sym.name == "__init__" and tf_score == 0.0:
                suspicion *= 0.72

            if suspicion <= 0.0 and ef == 0 and tf_score == 0.0:
                continue

            reasons: list[str] = []
            if tf_score > 0.0:
                reasons.append(f"direct_traceback_frame(score={tf_score:.3f})")
            if ef > 0:
                reasons.append(f"ochiai={och:.3f}(ef={ef},ep={ep})")
                reasons.append(f"tarantula={tar:.3f}")
            if pr_norm > 0.05:
                reasons.append(f"callgraph_pagerank={pr_norm:.3f}")
            if diag_score > 0.0:
                reasons.append(f"diagnostic_ast_match={diag_score:.3f}")

            targets.append(
                LocalizationTarget(
                    rank=0,
                    file_path=sym.file_path,
                    symbol=sym.name,
                    qualname=sym.qualname,
                    symbol_id=sym.symbol_id,
                    kind=sym.kind,
                    line_range=(sym.line_start, sym.line_end),
                    suspicion_score=min(1.0, max(0.0, suspicion)),
                    ochiai_score=och,
                    tarantula_score=tar,
                    pagerank_score=pr_norm,
                    trace_frame_score=tf_score,
                    diagnostic_score=diag_score,
                    covered_by_failing=ef,
                    covered_by_passing=ep,
                    reasons=tuple(reasons),
                )
            )

        # Deterministic descending ranking
        targets.sort(
            key=lambda t: (
                -round(t.suspicion_score, 8),
                -round(t.trace_frame_score, 8),
                -round(t.ochiai_score, 8),
                -round(t.pagerank_score, 8),
                t.symbol_id,
            )
        )

        ranked: list[LocalizationTarget] = []
        for idx, t in enumerate(targets[: max(1, top_k)], start=1):
            ranked.append(
                LocalizationTarget(
                    rank=idx,
                    file_path=t.file_path,
                    symbol=t.symbol,
                    qualname=t.qualname,
                    symbol_id=t.symbol_id,
                    kind=t.kind,
                    line_range=t.line_range,
                    suspicion_score=t.suspicion_score,
                    ochiai_score=t.ochiai_score,
                    tarantula_score=t.tarantula_score,
                    pagerank_score=t.pagerank_score,
                    trace_frame_score=t.trace_frame_score,
                    diagnostic_score=t.diagnostic_score,
                    covered_by_failing=t.covered_by_failing,
                    covered_by_passing=t.covered_by_passing,
                    reasons=t.reasons,
                )
            )
        return ranked

    def summary_dict(self) -> dict[str, Any]:
        prod_files = [f for f in sorted(self.files) if not _is_test_file_path(f)]
        test_files = [f for f in sorted(self.files) if _is_test_file_path(f)]
        prod_syms = [
            s for s in self.symbols.values()
            if not s.is_test and s.kind in ("function", "async_function", "method", "class")
        ]
        test_syms = [
            s for s in self.symbols.values()
            if s.is_test and s.kind in ("function", "async_function", "method")
        ]
        call_edge_count = sum(len(v) for v in self.call_graph.values())
        return {
            "total_files": len(self.files),
            "production_files": prod_files,
            "test_files": test_files,
            "production_symbol_count": len(prod_syms),
            "test_symbol_count": len(test_syms),
            "import_edge_count": len(self.import_edges),
            "call_edge_count": call_edge_count,
            "reverse_file_deps": {k: sorted(v) for k, v in sorted(self.reverse_file_deps.items())},
            "parse_errors": dict(self.parse_errors),
        }


# ---------------------------------------------------------------------------
# Component 2: FailureTraceDiagnosticClassifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TracebackFrame:
    """Single structured stack frame parsed from pytest or unittest output."""

    file_path: str
    lineno: int
    func_name: str
    code_line: str = ""
    depth_from_innermost: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "lineno": self.lineno,
            "func_name": self.func_name,
            "code_line": self.code_line,
            "depth_from_innermost": self.depth_from_innermost,
        }


@dataclass(frozen=True)
class AssertionDiff:
    """Structured AssertionError actual-vs-expected difference analysis."""

    operator: str
    actual_repr: str
    expected_repr: str
    diff_kind: str  # "off_by_one", "sign_inversion", "rounding_delta", "permutation_order", ...
    numeric_delta: float | None = None
    length_delta: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "actual_repr": self.actual_repr,
            "expected_repr": self.expected_repr,
            "diff_kind": self.diff_kind,
            "numeric_delta": round(self.numeric_delta, 8) if self.numeric_delta is not None else None,
            "length_delta": self.length_delta,
        }


@dataclass(frozen=True)
class CandidateASTNode:
    """Exact localized AST node hypothesized as the root-cause repair site."""

    file_path: str
    symbol_id: str
    node_type: str
    lineno: int
    end_lineno: int
    col_offset: int
    end_col_offset: int
    source_snippet: str
    hypothesis_category: str
    confidence: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "symbol_id": self.symbol_id,
            "node_type": self.node_type,
            "line_range": [self.lineno, self.end_lineno],
            "col_range": [self.col_offset, self.end_col_offset],
            "source_snippet": self.source_snippet,
            "hypothesis_category": self.hypothesis_category,
            "confidence": round(self.confidence, 6),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class FailureDiagnostic:
    """Structured root-cause diagnosis parsed from raw test output & tracebacks."""

    exception_type: str
    exception_message: str
    root_cause_category: str
    failing_tests: tuple[str, ...]
    passing_tests: tuple[str, ...]
    traceback_frames: tuple[TracebackFrame, ...]
    assertion_diffs: tuple[AssertionDiff, ...]
    hypotheses: tuple[str, ...]
    candidate_ast_nodes: tuple[CandidateASTNode, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "exception_type": self.exception_type,
            "exception_message": self.exception_message,
            "root_cause_category": self.root_cause_category,
            "failing_tests": list(self.failing_tests),
            "passing_tests": list(self.passing_tests),
            "traceback_frames": [f.to_dict() for f in self.traceback_frames],
            "assertion_diffs": [d.to_dict() for d in self.assertion_diffs],
            "hypotheses": list(self.hypotheses),
            "candidate_ast_nodes": [n.to_dict() for n in self.candidate_ast_nodes],
        }


class FailureTraceDiagnosticClassifier:
    """Deterministic parser & root-cause classifier for pytest/unittest tracebacks."""

    def parse_and_classify(
        self,
        raw_output: str,
        *,
        index: MultiFileASTGraphIndex | None = None,
        localized_targets: Sequence[LocalizationTarget] = (),
    ) -> FailureDiagnostic:
        lines = raw_output.splitlines()
        failing_tests: list[str] = []
        passing_tests: list[str] = []
        seen_fail: set[str] = set()
        seen_pass: set[str] = set()
        raw_frames: list[TracebackFrame] = []
        exception_types: list[str] = []
        exception_messages: list[str] = []
        assertion_diffs: list[AssertionDiff] = []

        def _add_fail(tid: str) -> None:
            if tid and tid not in seen_fail:
                seen_fail.add(tid)
                failing_tests.append(tid)

        def _add_pass(tid: str) -> None:
            if tid and tid not in seen_pass and tid not in seen_fail:
                seen_pass.add(tid)
                passing_tests.append(tid)

        for i, line in enumerate(lines):
            stripped = line.strip()

            # 1. Pytest verbose test lines
            m_st = _PYTEST_STATUS_RE.match(stripped)
            if m_st:
                tid, status = m_st.group(1), m_st.group(2)
                if status in ("FAILED", "ERROR"):
                    _add_fail(tid)
                elif status == "PASSED":
                    _add_pass(tid)
                continue

            # 2. Pytest summary lines: `FAILED tests/test_x.py::test_fn - AssertionError: ...`
            m_sf = _PYTEST_SUMMARY_FAIL_RE.match(stripped)
            if m_sf:
                _add_fail(m_sf.group(1))
                tail = (m_sf.group(2) or "").strip()
                if tail:
                    m_ex = _EXCEPTION_LINE_RE.match(tail)
                    if m_ex:
                        exception_types.append(m_ex.group(1).rsplit(".", 1)[-1])
                        exception_messages.append((m_ex.group(2) or "").strip())
                continue

            # 3. Unittest FAIL/ERROR/ok headers
            m_uf = _UNITTEST_FAIL_RE.match(stripped)
            if m_uf:
                _add_fail(f"{m_uf.group(2)}.{m_uf.group(1)}")
                continue
            m_uok = _UNITTEST_OK_RE.match(stripped)
            if m_uok:
                _add_pass(f"{m_uok.group(2)}.{m_uok.group(1)}")
                continue

            # 4. Standard Python traceback frame
            m_tb = _STD_TRACEBACK_FRAME_RE.match(line)
            if m_tb:
                code_ln = lines[i + 1].strip() if (i + 1) < len(lines) else ""
                raw_frames.append(
                    TracebackFrame(
                        file_path=m_tb.group(1),
                        lineno=int(m_tb.group(2)),
                        func_name=m_tb.group(3),
                        code_line=code_ln,
                    )
                )
                continue

            # 5. Pytest short traceback frame `pkg/mod.py:42: in func_name`
            m_pf = _PYTEST_FRAME_RE.match(stripped)
            if m_pf and not stripped.startswith(("FAILED ", "ERROR ")):
                fpath = m_pf.group(1)
                lineno = int(m_pf.group(2))
                func = m_pf.group(3) or ""
                tail = (m_pf.group(4) or "").strip()
                code_ln = ""
                if (i + 1) < len(lines) and lines[i + 1].lstrip().startswith((">", "E")):
                    code_ln = lines[i + 1].strip()
                raw_frames.append(
                    TracebackFrame(
                        file_path=fpath,
                        lineno=lineno,
                        func_name=func,
                        code_line=code_ln,
                    )
                )
                if tail:
                    m_ex = _EXCEPTION_LINE_RE.match(tail)
                    if m_ex:
                        exception_types.append(m_ex.group(1).rsplit(".", 1)[-1])
                        exception_messages.append((m_ex.group(2) or "").strip())
                continue

            # 6. Assertion comparison lines (`E   AssertionError: assert 2.23 == 2.22`, `E   assert ...`)
            if "assert " in stripped or "AssertionError:" in stripped:
                # Skip pytest source-context echo lines (`>   assert foo(x) == ...`) if purely symbolic,
                # while always parsing evaluated `E   ` lines and direct `assert`/`AssertionError:` lines.
                if not stripped.startswith(">"):
                    diff = self._parse_assertion_line(stripped)
                    if diff is not None:
                        assertion_diffs.append(diff)

            # 7. Exception lines
            m_ex = _EXCEPTION_LINE_RE.match(stripped)
            if m_ex:
                ex_name = m_ex.group(1).rsplit(".", 1)[-1]
                ex_msg = (m_ex.group(2) or "").strip()
                if ex_name not in ("AssertionError",) or ex_msg or not exception_types:
                    exception_types.append(ex_name)
                    exception_messages.append(ex_msg)

        # Assign depth_from_innermost (last frame in traceback is innermost = 0)
        total_f = len(raw_frames)
        indexed_frames: list[TracebackFrame] = []
        for idx, fr in enumerate(raw_frames):
            indexed_frames.append(
                TracebackFrame(
                    file_path=fr.file_path,
                    lineno=fr.lineno,
                    func_name=fr.func_name,
                    code_line=fr.code_line,
                    depth_from_innermost=(total_f - 1 - idx),
                )
            )

        # Determine primary exception type
        primary_exc = self._select_primary_exception(exception_types, assertion_diffs)
        primary_msg = next((m for m in exception_messages if m), "")
        root_cat, hypotheses = self._classify_root_cause(
            primary_exc, primary_msg, assertion_diffs, raw_output
        )

        # Locate exact candidate AST nodes inside top localized targets if index provided
        cand_nodes: list[CandidateASTNode] = []
        if index is not None and localized_targets:
            cand_nodes = self.extract_candidate_ast_nodes(
                index=index,
                localized_targets=localized_targets[:4],
                root_cause_category=root_cat,
                traceback_frames=indexed_frames,
            )

        return FailureDiagnostic(
            exception_type=primary_exc,
            exception_message=primary_msg,
            root_cause_category=root_cat,
            failing_tests=tuple(failing_tests),
            passing_tests=tuple(passing_tests),
            traceback_frames=tuple(indexed_frames),
            assertion_diffs=tuple(assertion_diffs),
            hypotheses=tuple(hypotheses),
            candidate_ast_nodes=tuple(cand_nodes),
        )

    @staticmethod
    def _select_primary_exception(
        exception_types: Sequence[str],
        assertion_diffs: Sequence[AssertionDiff],
    ) -> str:
        priority = (
            "ZeroDivisionError",
            "RecursionError",
            "IndexError",
            "KeyError",
            "TypeError",
            "AttributeError",
            "ValueError",
            "SyntaxError",
            "AssertionError",
        )
        for p in priority:
            if p in exception_types:
                return p
        if exception_types:
            return exception_types[-1]
        if assertion_diffs:
            return "AssertionError"
        return "UnknownFailure"

    def _parse_assertion_line(self, line: str) -> AssertionDiff | None:
        m_a = _ASSERT_EQ_RE.match(line)
        if m_a:
            lhs, op, rhs = m_a.group(1).strip(), m_a.group(2).strip(), m_a.group(3).strip()
        else:
            m_u = _UNITTEST_ASSERT_NEQ_RE.search(line)
            if m_u:
                lhs, op, rhs = m_u.group(1).strip(), "==", m_u.group(2).strip()
            else:
                m_b = _ASSERT_BOOL_RE.match(line)
                if m_b:
                    val = m_b.group(1)
                    return AssertionDiff(
                        operator="truthiness",
                        actual_repr=val,
                        expected_repr="True" if val == "False" else "False",
                        diff_kind="boolean_or_comparison_flip",
                    )
                return None

        ok_l, val_l = _safe_parse_literal(lhs)
        ok_r, val_r = _safe_parse_literal(rhs)

        diff_kind = "value_mismatch"
        num_delta: float | None = None
        len_delta: int | None = None

        if ok_l and ok_r:
            # Decimal tuple marker ("__decimal__", raw_str, float_val)
            is_dec_l = isinstance(val_l, tuple) and len(val_l) == 3 and val_l[0] == "__decimal__"
            is_dec_r = isinstance(val_r, tuple) and len(val_r) == 3 and val_r[0] == "__decimal__"
            if is_dec_l and is_dec_r:
                num_delta = float(val_l[2]) - float(val_r[2])
                if 0.0 < abs(num_delta) <= 0.05:
                    diff_kind = "rounding_or_precision_bug"
                elif val_l[2] == -val_r[2] and val_r[2] != 0.0:
                    diff_kind = "sign_or_arithmetic_inversion"
                else:
                    diff_kind = "arithmetic_operator_bug"
            elif isinstance(val_l, bool) and isinstance(val_r, bool):
                diff_kind = "boolean_or_comparison_flip"
            elif isinstance(val_l, int) and isinstance(val_r, int) and not isinstance(val_l, bool):
                num_delta = float(val_l - val_r)
                if abs(val_l - val_r) == 1:
                    diff_kind = "boundary_off_by_one"
                elif val_l == -val_r and val_r != 0:
                    diff_kind = "sign_or_arithmetic_inversion"
                else:
                    diff_kind = "arithmetic_operator_bug"
            elif isinstance(val_l, (int, float)) and isinstance(val_r, (int, float)):
                num_delta = float(val_l) - float(val_r)
                if 0.0 < abs(num_delta) <= 0.05:
                    diff_kind = "rounding_or_precision_bug"
                elif abs(val_l + val_r) < 1e-12 and val_r != 0:
                    diff_kind = "sign_or_arithmetic_inversion"
                else:
                    diff_kind = "arithmetic_operator_bug"
            elif isinstance(val_l, (list, tuple)) and isinstance(val_r, (list, tuple)):
                len_delta = len(val_l) - len(val_r)
                if abs(len_delta) == 1:
                    diff_kind = "boundary_off_by_one"
                elif len_delta == 0:
                    try:
                        if sorted(val_l) == sorted(val_r) and list(val_l) != list(val_r):
                            diff_kind = "ordering_or_comparator_bug"
                        elif all(isinstance(x, int) for x in val_l) and all(isinstance(x, int) for x in val_r):
                            # Check HTTP 200 vs 429 or single boundary element flip at end of sequence
                            diffs_idx = [i for i, (a, b) in enumerate(zip(val_l, val_r)) if a != b]
                            if diffs_idx and diffs_idx[-1] == len(val_l) - 1:
                                diff_kind = "boundary_off_by_one"
                    except TypeError:
                        pass
            elif isinstance(val_l, dict) and isinstance(val_r, dict):
                # Inspect differing or extra dict entries for rounding / off-by-one signals
                for k in set(val_l.keys()) | set(val_r.keys()):
                    vl = val_l.get(k)
                    vr = val_r.get(k)
                    if (
                        isinstance(vl, tuple) and len(vl) == 3 and vl[0] == "__decimal__"
                        and isinstance(vr, tuple) and len(vr) == 3 and vr[0] == "__decimal__"
                    ):
                        d = abs(float(vl[2]) - float(vr[2]))
                        if 0.0 < d <= 0.05:
                            diff_kind = "rounding_or_precision_bug"
                            num_delta = float(vl[2]) - float(vr[2])
                            break
                    elif (
                        isinstance(vl, tuple) and len(vl) == 3 and vl[0] == "__decimal__" and vr is None
                    ):
                        if 0.0 < abs(float(vl[2])) <= 0.05:
                            diff_kind = "rounding_or_precision_bug"
                            num_delta = float(vl[2])
                            break
                    elif isinstance(vl, int) and isinstance(vr, int) and abs(vl - vr) == 1:
                        diff_kind = "boundary_off_by_one"
                        num_delta = float(vl - vr)
                        break

        return AssertionDiff(
            operator=op,
            actual_repr=lhs[:160],
            expected_repr=rhs[:160],
            diff_kind=diff_kind,
            numeric_delta=num_delta,
            length_delta=len_delta,
        )

    @staticmethod
    def _classify_root_cause(
        exc_type: str,
        exc_msg: str,
        diffs: Sequence[AssertionDiff],
        raw_output: str,
    ) -> tuple[str, list[str]]:
        if exc_type == "ZeroDivisionError":
            return (
                "zero_division_guard_missing",
                [
                    "Division or modulo by zero reached without a zero-denominator guard.",
                    "Inspect `Div`/`FloorDiv`/`Mod` AST nodes and enclosing conditional guards.",
                ],
            )
        if exc_type == "IndexError":
            return (
                "boundary_off_by_one",
                [
                    "Sequence indexing exceeded bounds (`IndexError`), indicating an off-by-one loop/slice/index bug.",
                    "Inspect `range(...)`, `Subscript`, `Slice`, and `<` vs `<=` boundary comparisons.",
                ],
            )
        if exc_type == "KeyError":
            return (
                "missing_key_or_lookup_bug",
                [
                    "Dictionary lookup failed on a missing key (`KeyError`).",
                    "Inspect subscript `mapping[key]` nodes for missing `.get(...)` or key initialization.",
                ],
            )
        if exc_type == "RecursionError":
            return (
                "infinite_recursion_or_missing_cycle_guard",
                [
                    "Maximum recursion depth exceeded (`RecursionError`).",
                    "Inspect recursive call sites, missing base-case boundary checks, or missing cycle/visited tracking.",
                ],
            )
        if exc_type == "TypeError":
            return (
                "type_mismatch_or_none_return",
                [
                    "Operand or call type mismatch (`TypeError`), often caused by missing return value (`None`) or wrong argument type.",
                    "Inspect `Return` statements, binary operand types, and function call signatures.",
                ],
            )
        if exc_type == "AttributeError":
            return (
                "none_dereference_or_missing_attr",
                [
                    "Attribute lookup failed (`AttributeError`), frequently from `None` return or wrong attribute name.",
                    "Inspect return paths and attribute accesses in localized targets.",
                ],
            )
        if exc_type == "ValueError":
            return (
                "invalid_argument_or_invariant_violation",
                [
                    "Input validation or domain invariant failed (`ValueError`).",
                    "Inspect guard comparisons (`<`/`<=`/`>`/`>=`) and validation raises.",
                ],
            )

        # AssertionError refinement from parsed actual-vs-expected diffs
        diff_kinds = [d.diff_kind for d in diffs]
        if "rounding_or_precision_bug" in diff_kinds or "Decimal(" in raw_output:
            if "rounding_or_precision_bug" in diff_kinds:
                return (
                    "rounding_or_precision_bug",
                    [
                        "Sub-cent / small fractional AssertionError delta indicates a rounding-mode or precision bug.",
                        "Inspect `Decimal.quantize(...)`, `ROUND_*` constants, `round(...)`, or floor/trunc calls.",
                    ],
                )
        if "ordering_or_comparator_bug" in diff_kinds:
            return (
                "ordering_or_comparator_bug",
                [
                    "Actual and expected sequences contain identical elements in a different order (permutation mismatch).",
                    "Inspect strict comparator `<`/`>` direction, `sort(reverse=...)`, or priority-queue sign.",
                ],
            )
        if "boundary_off_by_one" in diff_kinds:
            return (
                "boundary_off_by_one",
                [
                    "Assertion delta of ±1 or terminal boundary element mismatch indicates an off-by-one boundary condition.",
                    "Inspect `<` vs `<=`, `>` vs `>=`, `range(...)` bounds, and `±1` offsets.",
                ],
            )
        if re.search(r"At index \d+ diff:", raw_output):
            return (
                "ordering_or_comparator_bug",
                [
                    "Sequence element mismatch reported by pytest diff.",
                    "Inspect strict comparator `<`/`>` direction, `sort(reverse=...)`, or priority-queue sign.",
                ],
            )
        if "boolean_or_comparison_flip" in diff_kinds:
            return (
                "boolean_or_comparison_flip",
                [
                    "Inverted boolean assertion indicates a flipped comparison (`<`/`<=`/`>`/`>=`), `and`/`or`, or `not` negation.",
                    "Inspect boolean guard predicates and strict vs inclusive threshold comparisons.",
                ],
            )
        if "sign_or_arithmetic_inversion" in diff_kinds:
            return (
                "sign_or_arithmetic_inversion",
                [
                    "Negated numeric output indicates an arithmetic sign or `+`/`-` operator inversion.",
                    "Inspect unary `-`, `Add`/`Sub`, and `+=`/`-=` AST nodes.",
                ],
            )
        if "arithmetic_operator_bug" in diff_kinds:
            return (
                "arithmetic_operator_bug",
                [
                    "Numeric actual-vs-expected discrepancy indicates an arithmetic or aggregation defect.",
                    "Inspect binary arithmetic operators, clamping (`min`/`max`), and rounding calls.",
                ],
            )

        return (
            "assertion_mismatch",
            [
                f"Assertion mismatch ({exc_type}: {exc_msg or 'check localized expressions'}).",
                "Inspect comparisons, arithmetic expressions, and return statements in top localized symbols.",
            ],
        )

    def extract_candidate_ast_nodes(
        self,
        *,
        index: MultiFileASTGraphIndex,
        localized_targets: Sequence[LocalizationTarget],
        root_cause_category: str,
        traceback_frames: Sequence[TracebackFrame] = (),
    ) -> list[CandidateASTNode]:
        """Pinpoint exact AST nodes inside localized target symbols matching the failure category."""
        trace_lines_by_file: dict[str, set[int]] = defaultdict(set)
        for fr in traceback_frames:
            norm = index._normalize_reported_path(fr.file_path)
            if norm:
                trace_lines_by_file[norm].add(fr.lineno)

        candidates: list[CandidateASTNode] = []
        for target in localized_targets:
            tree = index.trees.get(target.file_path)
            source = index.files.get(target.file_path, "")
            if tree is None or not source:
                continue
            sym_node = self._find_symbol_ast_node(tree, target.qualname, target.line_range)
            if sym_node is None:
                continue
            src_lines = source.splitlines()
            t_lines = trace_lines_by_file.get(target.file_path, set())

            for node in ast.walk(sym_node):
                if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
                    continue
                lineno = int(node.lineno)
                end_lineno = int(node.end_lineno or lineno)
                col = int(getattr(node, "col_offset", 0))
                end_col = int(getattr(node, "end_col_offset", col))
                on_trace = lineno in t_lines

                match_conf, rationale = self._score_ast_node_for_category(
                    node, root_cause_category, on_trace
                )
                if match_conf <= 0.0:
                    continue
                snippet = _extract_source_span(src_lines, lineno, end_lineno, col, end_col)
                candidates.append(
                    CandidateASTNode(
                        file_path=target.file_path,
                        symbol_id=target.symbol_id,
                        node_type=type(node).__name__,
                        lineno=lineno,
                        end_lineno=end_lineno,
                        col_offset=col,
                        end_col_offset=end_col,
                        source_snippet=snippet[:160],
                        hypothesis_category=root_cause_category,
                        confidence=min(1.0, match_conf * (0.65 + 0.35 * target.suspicion_score)),
                        rationale=rationale,
                    )
                )

        candidates.sort(
            key=lambda c: (-round(c.confidence, 6), c.file_path, c.lineno, c.col_offset, c.node_type)
        )
        return candidates[:24]

    @staticmethod
    def _find_symbol_ast_node(
        tree: ast.Module,
        qualname: str,
        line_range: tuple[int, int],
    ) -> ast.AST | None:
        short_name = qualname.rsplit(".", 1)[-1]
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == short_name and node.lineno == line_range[0]:
                    return node
        return None

    @staticmethod
    def _score_ast_node_for_category(
        node: ast.AST,
        category: str,
        on_trace_line: bool,
    ) -> tuple[float, str]:
        bonus = 0.25 if on_trace_line else 0.0

        if category == "rounding_or_precision_bug":
            if isinstance(node, ast.Name) and node.id in _ROUNDING_MODES:
                return min(1.0, 0.95 + bonus), f"Decimal rounding mode constant `{node.id}`."
            if isinstance(node, ast.Call) and _expr_to_dotted_name(node.func).rsplit(".", 1)[-1] in (
                "quantize", "round", "floor", "ceil", "trunc", "int"
            ):
                return min(1.0, 0.78 + bonus), "Rounding/truncation call expression."
            return 0.0, ""

        if category == "zero_division_guard_missing":
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                return min(1.0, 0.92 + bonus), "Division/modulo operator lacking zero-denominator guard."
            return 0.0, ""

        if category == "ordering_or_comparator_bug":
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(
                node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)
            ):
                return min(1.0, 0.92 + bonus), "Ordering comparison operator candidate for direction flip."
            if isinstance(node, ast.keyword) and node.arg == "reverse":
                return min(1.0, 0.90 + bonus), "Sort `reverse` keyword direction."
            if isinstance(node, ast.Call) and _expr_to_dotted_name(node.func).rsplit(".", 1)[-1] in (
                "heappush", "sort", "sorted", "pop"
            ):
                return min(1.0, 0.75 + bonus), "Priority/sorting container operation."
            return 0.0, ""

        if category in ("boundary_off_by_one", "boolean_or_comparison_flip"):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(
                node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
            ):
                return min(1.0, 0.92 + bonus), "Boundary or threshold comparison operator."
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
                return min(1.0, 0.85 + bonus), "`range(...)` iteration boundary."
            if isinstance(node, ast.Subscript):
                return min(1.0, 0.78 + bonus), "Index/slice subscript boundary."
            if isinstance(node, ast.BoolOp):
                return min(1.0, 0.76 + bonus), "Boolean logic operator (`and`/`or`)."
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                return min(1.0, 0.76 + bonus), "Boolean negation (`not`)."
            return 0.0, ""

        if category == "missing_key_or_lookup_bug":
            if isinstance(node, ast.Subscript):
                return min(1.0, 0.90 + bonus), "Direct subscript lookup risking `KeyError`."
            return 0.0, ""

        if category in ("arithmetic_operator_bug", "sign_or_arithmetic_inversion"):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
                return min(1.0, 0.88 + bonus), "Binary arithmetic operator."
            if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                return min(1.0, 0.86 + bonus), "Augmented arithmetic assignment."
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
                return min(1.0, 0.82 + bonus), "Clamping `min`/`max` call."
            return 0.0, ""

        if category == "infinite_recursion_or_missing_cycle_guard":
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                return min(1.0, 0.85 + bonus), "Base-case termination comparison."
            if isinstance(node, ast.If):
                return min(1.0, 0.72 + bonus), "Recursion base-case guard branch."
            return 0.0, ""

        # General fallback
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            return min(1.0, 0.75 + bonus), "General comparison expression."
        if isinstance(node, ast.BinOp):
            return min(1.0, 0.65 + bonus), "General arithmetic expression."
        if isinstance(node, ast.Name) and node.id in _ROUNDING_MODES:
            return min(1.0, 0.75 + bonus), "Decimal rounding mode constant."
        return 0.0, ""


def _extract_source_span(
    lines: Sequence[str],
    lineno: int,
    end_lineno: int,
    col_offset: int,
    end_col_offset: int,
) -> str:
    """Extract exact source text for an AST node using UTF-8 byte offsets."""
    if lineno < 1 or end_lineno > len(lines) or lineno > end_lineno:
        return ""
    if lineno == end_lineno:
        raw = lines[lineno - 1].encode("utf-8")
        return raw[col_offset:end_col_offset].decode("utf-8", errors="replace")
    parts: list[str] = []
    first = lines[lineno - 1].encode("utf-8")[col_offset:].decode("utf-8", errors="replace")
    parts.append(first)
    for ln in range(lineno, end_lineno - 1):
        parts.append(lines[ln])
    last = lines[end_lineno - 1].encode("utf-8")[:end_col_offset].decode("utf-8", errors="replace")
    parts.append(last)
    return "\n".join(parts)


def _splice_source_span(
    source: str,
    lineno: int,
    end_lineno: int,
    col_offset: int,
    end_col_offset: int,
    replacement: str,
) -> str:
    """Surgically replace an exact AST UTF-8 byte span without disturbing surrounding formatting."""
    lines = source.splitlines(keepends=True)
    if lineno < 1 or end_lineno > len(lines) or lineno > end_lineno:
        raise PatchApplicationError(f"Span ({lineno}..{end_lineno}) out of range for source.")

    first_raw = lines[lineno - 1].encode("utf-8")
    last_raw = lines[end_lineno - 1].encode("utf-8")
    prefix = first_raw[:col_offset].decode("utf-8")
    suffix = last_raw[end_col_offset:].decode("utf-8")
    spliced_chunk = prefix + replacement + suffix
    new_lines = list(lines[: lineno - 1]) + [spliced_chunk] + list(lines[end_lineno:])
    return "".join(new_lines)


# ---------------------------------------------------------------------------
# Component 3: MinimalPatchSynthesizerAndApplier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FilePatch:
    """Single-file patch with syntax check & unified diff statistics."""

    rel_path: str
    original_source: str
    patched_source: str
    unified_diff: str
    added_lines: int
    removed_lines: int
    changed_hunks: int
    syntax_valid: bool
    syntax_error: str = ""

    def to_dict(self, *, include_sources: bool = False) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "rel_path": self.rel_path,
            "added_lines": self.added_lines,
            "removed_lines": self.removed_lines,
            "changed_hunks": self.changed_hunks,
            "syntax_valid": self.syntax_valid,
            "syntax_error": self.syntax_error,
            "unified_diff": self.unified_diff,
            "original_sha256": canonical_sha256(self.original_source),
            "patched_sha256": canonical_sha256(self.patched_source),
        }
        if include_sources:
            doc["original_source"] = self.original_source
            doc["patched_source"] = self.patched_source
        return doc


@dataclass(frozen=True)
class PatchBundle:
    """Multi-file atomic patch bundle with minimalism & blast-radius telemetry."""

    patch_id: str
    description: str
    strategy: str
    file_patches: tuple[FilePatch, ...]
    unified_diff: str
    files_touched: tuple[str, ...]
    total_added_lines: int
    total_removed_lines: int
    total_changed_lines: int
    total_hunks: int
    diff_minimalism_score: float
    blast_radius_score: float
    affected_files_count: int
    affected_symbols_count: int
    syntax_valid: bool
    target_symbols: tuple[str, ...] = ()

    def to_dict(self, *, include_sources: bool = False) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "description": self.description,
            "strategy": self.strategy,
            "files_touched": list(self.files_touched),
            "total_added_lines": self.total_added_lines,
            "total_removed_lines": self.total_removed_lines,
            "total_changed_lines": self.total_changed_lines,
            "total_hunks": self.total_hunks,
            "diff_minimalism_score": round(self.diff_minimalism_score, 6),
            "blast_radius_score": round(self.blast_radius_score, 6),
            "affected_files_count": self.affected_files_count,
            "affected_symbols_count": self.affected_symbols_count,
            "syntax_valid": self.syntax_valid,
            "target_symbols": list(self.target_symbols),
            "unified_diff": self.unified_diff,
            "file_patches": [fp.to_dict(include_sources=include_sources) for fp in self.file_patches],
        }


class MinimalPatchSynthesizerAndApplier:
    """AST-guided minimal diff synthesizer, blast-radius scorer & atomic path-safe applier."""

    @staticmethod
    def check_python_syntax(source: str, filename: str = "<patch>") -> tuple[bool, str]:
        try:
            ast.parse(source, filename=filename)
            return True, ""
        except SyntaxError as exc:
            return False, f"SyntaxError line {exc.lineno}: {exc.msg}"

    @staticmethod
    def compute_diff_minimalism_score(
        added_lines: int,
        removed_lines: int,
        changed_hunks: int,
        files_touched: int,
    ) -> float:
        """Compute bounded `(0, 1]` minimalism score (1.0 for single-line 1-hunk 1-file surgical edit)."""
        churn = added_lines + removed_lines
        if churn <= 0:
            return 0.0
        extra_lines = max(0, churn - 2)
        extra_hunks = max(0, changed_hunks - 1)
        extra_files = max(0, files_touched - 1)
        penalty = 0.08 * extra_lines + 0.12 * extra_hunks + 0.15 * extra_files
        return min(1.0, max(0.01, 1.0 / (1.0 + penalty)))

    def build_file_patch(
        self,
        rel_path: str,
        original_source: str,
        patched_source: str,
    ) -> FilePatch:
        """Build a syntax-checked `FilePatch` with exact unified diff stats."""
        orig_lines = original_source.splitlines(keepends=False)
        new_lines = patched_source.splitlines(keepends=False)
        diff_lines = list(
            difflib.unified_diff(
                orig_lines,
                new_lines,
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                lineterm="",
                n=3,
            )
        )
        added = 0
        removed = 0
        hunks = 0
        for ln in diff_lines:
            if ln.startswith("@@"):
                hunks += 1
            elif ln.startswith("+") and not ln.startswith("+++ "):
                added += 1
            elif ln.startswith("-") and not ln.startswith("--- "):
                removed += 1

        if rel_path.endswith(".py"):
            syn_ok, syn_err = self.check_python_syntax(patched_source, filename=rel_path)
        else:
            syn_ok, syn_err = True, ""

        return FilePatch(
            rel_path=rel_path,
            original_source=original_source,
            patched_source=patched_source,
            unified_diff="\n".join(diff_lines) + ("\n" if diff_lines else ""),
            added_lines=added,
            removed_lines=removed,
            changed_hunks=hunks,
            syntax_valid=syn_ok,
            syntax_error=syn_err,
        )

    def build_patch_bundle(
        self,
        file_updates: Mapping[str, str],
        *,
        repo_root: Path,
        description: str,
        strategy: str = "manual",
        index: MultiFileASTGraphIndex | None = None,
        target_symbols: Sequence[str] = (),
        allow_unsafe_paths_for_bundle_creation: bool = False,
    ) -> PatchBundle:
        """Build a multi-file `PatchBundle` with minimalism & reverse-dep blast-radius metrics."""
        file_patches: list[FilePatch] = []
        for rel_path in sorted(file_updates.keys()):
            patched_src = file_updates[rel_path]
            if not allow_unsafe_paths_for_bundle_creation:
                abs_target = validate_repo_relative_path(repo_root, rel_path)
                orig_src = abs_target.read_text(encoding="utf-8") if abs_target.is_file() else ""
            else:
                orig_src = ""
            fp = self.build_file_patch(rel_path, orig_src, patched_src)
            file_patches.append(fp)

        combined_diff = "".join(fp.unified_diff for fp in file_patches)
        total_added = sum(fp.added_lines for fp in file_patches)
        total_removed = sum(fp.removed_lines for fp in file_patches)
        total_hunks = sum(fp.changed_hunks for fp in file_patches)
        files_touched = tuple(fp.rel_path for fp in file_patches)
        all_syn = all(fp.syntax_valid for fp in file_patches)

        min_score = self.compute_diff_minimalism_score(
            total_added, total_removed, total_hunks, len(file_patches)
        )

        # Compute reverse-dependency blast radius when AST index is available
        affected_files_cnt = len(files_touched)
        affected_syms_cnt = len(target_symbols)
        blast_score = 0.0
        if index is not None:
            inferred_syms = list(target_symbols)
            if not inferred_syms:
                for fp in file_patches:
                    inferred_syms.extend(
                        sid for sid in index.file_symbols.get(fp.rel_path, [])
                        if index.symbols[sid].kind in ("function", "async_function", "method")
                    )
            imp_syms, imp_files = index.reverse_impact_closure(inferred_syms, files_touched)
            prod_files_total = max(1, sum(1 for f in index.files if not _is_test_file_path(f)))
            prod_syms_total = max(
                1,
                sum(
                    1
                    for s in index.symbols.values()
                    if not s.is_test and s.kind in ("function", "async_function", "method")
                ),
            )
            imp_prod_files = [f for f in imp_files if not _is_test_file_path(f)]
            imp_prod_syms = [
                sid
                for sid in imp_syms
                if sid in index.symbols
                and not index.symbols[sid].is_test
                and index.symbols[sid].kind in ("function", "async_function", "method")
            ]
            affected_files_cnt = len(imp_prod_files)
            affected_syms_cnt = len(imp_prod_syms)
            blast_score = min(
                1.0,
                0.5 * (affected_files_cnt / prod_files_total)
                + 0.5 * (affected_syms_cnt / prod_syms_total),
            )

        patch_hash = canonical_sha256(
            {
                "files": {fp.rel_path: fp.patched_source for fp in file_patches},
            }
        )[:16]
        return PatchBundle(
            patch_id=f"patch_{patch_hash}",
            description=description,
            strategy=strategy,
            file_patches=tuple(file_patches),
            unified_diff=combined_diff,
            files_touched=files_touched,
            total_added_lines=total_added,
            total_removed_lines=total_removed,
            total_changed_lines=total_added + total_removed,
            total_hunks=total_hunks,
            diff_minimalism_score=min_score,
            blast_radius_score=blast_score,
            affected_files_count=affected_files_cnt,
            affected_symbols_count=affected_syms_cnt,
            syntax_valid=all_syn,
            target_symbols=tuple(sorted(set(target_symbols))),
        )

    def apply_patch_bundle(
        self,
        repo_root: Path,
        bundle: PatchBundle,
        *,
        require_syntax_valid: bool = True,
    ) -> dict[str, str]:
        """Atomically apply a multi-file `PatchBundle` with strict path-traversal guard & rollback.

        Returns `{rel_path: original_source}` snapshot for caller rollback if needed.
        """
        if not bundle.file_patches:
            raise PatchApplicationError("Cannot apply an empty PatchBundle.")

        # Phase 1: Preflight ALL paths, symlinks, and syntax BEFORE modifying ANY file!
        resolved_targets: list[tuple[FilePatch, Path]] = []
        for fp in bundle.file_patches:
            target_abs = validate_repo_relative_path(repo_root, fp.rel_path)
            if require_syntax_valid and fp.rel_path.endswith(".py"):
                ok, err = self.check_python_syntax(fp.patched_source, filename=fp.rel_path)
                if not ok:
                    raise PatchApplicationError(f"Syntax check failed for {fp.rel_path}: {err}")
            resolved_targets.append((fp, target_abs))

        # Phase 2: Snapshot originals in memory
        snapshots: dict[str, tuple[Path, bytes | None]] = {}
        orig_texts: dict[str, str] = {}
        for fp, target_abs in resolved_targets:
            if target_abs.is_file():
                raw = target_abs.read_bytes()
                snapshots[fp.rel_path] = (target_abs, raw)
                orig_texts[fp.rel_path] = raw.decode("utf-8", errors="replace")
            else:
                snapshots[fp.rel_path] = (target_abs, None)
                orig_texts[fp.rel_path] = ""

        # Phase 3: Atomic write per file via same-directory temp file + `os.replace`, rollback on any failure
        written: list[str] = []
        try:
            for fp, target_abs in resolved_targets:
                target_abs.parent.mkdir(parents=True, exist_ok=True)
                # Re-verify parent containment right before writing
                validate_repo_relative_path(repo_root, fp.rel_path)
                tmp_name = f".repair_atomic_{os.getpid()}_{hashlib.sha256(fp.rel_path.encode()).hexdigest()[:10]}.tmp"
                tmp_path = target_abs.parent / tmp_name
                tmp_path.write_text(fp.patched_source, encoding="utf-8")
                os.replace(tmp_path, target_abs)
                written.append(fp.rel_path)
        except Exception as exc:
            # Atomic rollback of every file touched so far
            for rel in reversed(written):
                t_abs, orig_bytes = snapshots[rel]
                try:
                    if orig_bytes is None:
                        if t_abs.exists():
                            t_abs.unlink()
                    else:
                        t_abs.write_bytes(orig_bytes)
                except OSError:
                    pass
            raise PatchApplicationError(f"Atomic patch apply failed and rolled back: {exc}") from exc

        return orig_texts

    def parse_unified_diff_to_bundle(
        self,
        repo_root: Path,
        diff_text: str,
        *,
        description: str = "unified_diff_patch",
        index: MultiFileASTGraphIndex | None = None,
    ) -> PatchBundle:
        """Parse a multi-file unified diff string, validate every path, verify hunks, and return a `PatchBundle`."""
        lines = diff_text.splitlines()
        file_sections: list[tuple[str, str, list[str]]] = []
        i = 0
        n = len(lines)
        while i < n:
            if lines[i].startswith("--- "):
                old_hdr = lines[i][4:].split("\t", 1)[0].strip()
                if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                    raise PatchApplicationError(f"Malformed unified diff header near line {i + 1}.")
                new_hdr = lines[i + 1][4:].split("\t", 1)[0].strip()
                i += 2
                hunk_lines: list[str] = []
                while i < n and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                    hunk_lines.append(lines[i])
                    i += 1
                file_sections.append((old_hdr, new_hdr, hunk_lines))
            else:
                i += 1

        if not file_sections:
            raise PatchApplicationError("No valid unified diff file headers (`---` / `+++`) found.")

        file_updates: dict[str, str] = {}
        for old_hdr, new_hdr, hunk_lines in file_sections:
            rel_path = self._extract_and_validate_diff_path(repo_root, old_hdr, new_hdr)
            abs_path = validate_repo_relative_path(repo_root, rel_path)
            orig_text = abs_path.read_text(encoding="utf-8") if abs_path.is_file() else ""
            patched_text = self._apply_hunks_to_text(orig_text, hunk_lines, rel_path)
            file_updates[rel_path] = patched_text

        return self.build_patch_bundle(
            file_updates,
            repo_root=repo_root,
            description=description,
            strategy="unified_diff",
            index=index,
        )

    @staticmethod
    def _extract_and_validate_diff_path(repo_root: Path, old_hdr: str, new_hdr: str) -> str:
        """Extract relative path from diff headers and strictly enforce traversal/symlink guard."""
        raw_candidates = [h for h in (old_hdr, new_hdr) if h and h != "/dev/null"]
        if not raw_candidates:
            raise PatchApplicationError("Diff header points only to /dev/null.")

        cleaned: list[str] = []
        for h in raw_candidates:
            # Strip standard git `a/` or `b/` prefix ONCE, then strictly validate!
            stripped = h[2:] if (h.startswith("a/") or h.startswith("b/")) else h
            validate_repo_relative_path(repo_root, stripped)
            cleaned.append(stripped)

        if len(cleaned) == 2 and cleaned[0] != cleaned[1]:
            raise PatchApplicationError(f"Mismatched diff file paths: {cleaned[0]!r} vs {cleaned[1]!r}")
        return cleaned[-1]

    @staticmethod
    def _apply_hunks_to_text(orig_text: str, hunk_lines: Sequence[str], rel_path: str) -> str:
        """Apply parsed unified diff hunks to `orig_text` with strict context verification."""
        had_trailing_nl = orig_text.endswith("\n") or orig_text == ""
        orig_lines = orig_text.splitlines()
        out_lines = list(orig_lines)
        delta = 0
        idx = 0
        total = len(hunk_lines)
        applied_any = False

        while idx < total:
            line = hunk_lines[idx]
            if not line.startswith("@@"):
                idx += 1
                continue
            m = _HUNK_HDR_RE.match(line)
            if not m:
                raise PatchApplicationError(f"Malformed hunk header in {rel_path}: {line!r}")
            old_start = int(m.group(1))
            idx += 1
            body: list[str] = []
            while idx < total and not hunk_lines[idx].startswith("@@"):
                if hunk_lines[idx].startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                body.append(hunk_lines[idx])
                idx += 1

            pos = max(0, old_start - 1 + delta) if old_start > 0 else 0
            expected_old: list[str] = []
            replacement: list[str] = []
            for bl in body:
                if not bl:
                    # Blank context line in diff
                    expected_old.append("")
                    replacement.append("")
                elif bl.startswith(" "):
                    expected_old.append(bl[1:])
                    replacement.append(bl[1:])
                elif bl.startswith("-"):
                    expected_old.append(bl[1:])
                elif bl.startswith("+"):
                    replacement.append(bl[1:])
                else:
                    raise PatchApplicationError(f"Unexpected diff hunk line prefix in {rel_path}: {bl!r}")

            actual_slice = out_lines[pos : pos + len(expected_old)]
            if actual_slice != expected_old:
                raise PatchApplicationError(
                    f"Hunk context mismatch in {rel_path} at line {old_start}: "
                    f"expected {expected_old!r}, found {actual_slice!r}"
                )
            out_lines[pos : pos + len(expected_old)] = replacement
            delta += len(replacement) - len(expected_old)
            applied_any = True

        if not applied_any:
            raise PatchApplicationError(f"No hunks found in unified diff for {rel_path}.")
        result = "\n".join(out_lines)
        if had_trailing_nl and result:
            result += "\n"
        return result

    # --- AST-Guided Candidate Patch Synthesis ---

    def synthesize_candidates(
        self,
        *,
        index: MultiFileASTGraphIndex,
        localized_targets: Sequence[LocalizationTarget],
        diagnostic: FailureDiagnostic,
        max_candidates: int = 24,
        include_multifile_combinations: bool = True,
    ) -> list[PatchBundle]:
        """Synthesize ranked, syntax-verified, minimal AST candidate `PatchBundle`s."""
        bundles: list[PatchBundle] = []
        seen_hashes: set[str] = set()
        per_file_top: dict[str, list[PatchBundle]] = defaultdict(list)

        cat = diagnostic.root_cause_category
        target_subset = list(localized_targets[:4])

        for target in target_subset:
            source = index.files.get(target.file_path)
            tree = index.trees.get(target.file_path)
            if not source or tree is None:
                continue
            sym_ast = FailureTraceDiagnosticClassifier._find_symbol_ast_node(
                tree, target.qualname, target.line_range
            )
            if sym_ast is None:
                continue

            edits = self._generate_symbol_ast_edits(
                rel_path=target.file_path,
                source=source,
                sym_ast=sym_ast,
                root_cause_category=cat,
            )
            for desc, strategy, patched_src in edits:
                if patched_src == source:
                    continue
                syn_ok, _ = self.check_python_syntax(patched_src, filename=target.file_path)
                if not syn_ok:
                    continue
                bundle = self.build_patch_bundle(
                    {target.file_path: patched_src},
                    repo_root=index.repo_root,
                    description=desc,
                    strategy=strategy,
                    index=index,
                    target_symbols=[target.symbol_id],
                )
                if not bundle.syntax_valid or bundle.total_changed_lines == 0:
                    continue
                if bundle.patch_id in seen_hashes:
                    continue
                seen_hashes.add(bundle.patch_id)
                bundles.append(bundle)
                if len(per_file_top[target.file_path]) < 3:
                    per_file_top[target.file_path].append(bundle)
                if len(bundles) >= max_candidates:
                    break
            if len(bundles) >= max_candidates:
                break

        # Compose multi-file patch bundles when localized targets span >= 2 files
        if include_multifile_combinations and len(per_file_top) >= 2 and len(bundles) < max_candidates:
            distinct_files = list(per_file_top.keys())[:2]
            b_list_0 = per_file_top[distinct_files[0]][:2]
            b_list_1 = per_file_top[distinct_files[1]][:2]
            for b0 in b_list_0:
                for b1 in b_list_1:
                    if len(bundles) >= max_candidates:
                        break
                    updates = {
                        b0.file_patches[0].rel_path: b0.file_patches[0].patched_source,
                        b1.file_patches[0].rel_path: b1.file_patches[0].patched_source,
                    }
                    combined = self.build_patch_bundle(
                        updates,
                        repo_root=index.repo_root,
                        description=f"Multi-file bundle: {b0.description} + {b1.description}",
                        strategy="multifile_composition",
                        index=index,
                        target_symbols=list(b0.target_symbols) + list(b1.target_symbols),
                    )
                    if combined.syntax_valid and combined.patch_id not in seen_hashes:
                        seen_hashes.add(combined.patch_id)
                        bundles.append(combined)

        return bundles[:max_candidates]

    def _generate_symbol_ast_edits(
        self,
        *,
        rel_path: str,
        source: str,
        sym_ast: ast.AST,
        root_cause_category: str,
    ) -> list[tuple[str, str, str]]:
        """Generate ordered `(description, strategy, patched_source)` edits for a single symbol AST."""
        # Collect edits bucketed by priority matching `root_cause_category`
        high_prio: list[tuple[str, str, str]] = []
        med_prio: list[tuple[str, str, str]] = []
        src_lines = source.splitlines()

        for node in ast.walk(sym_ast):
            # 1. Decimal rounding mode constants (`ROUND_HALF_UP` -> `ROUND_HALF_EVEN`, etc.)
            if isinstance(node, ast.Name) and node.id in _ROUNDING_MODES:
                alts = ["ROUND_HALF_EVEN", "ROUND_HALF_UP", "ROUND_DOWN", "ROUND_FLOOR"]
                for alt in alts:
                    if alt == node.id:
                        continue
                    patched = _splice_source_span(
                        source,
                        node.lineno,
                        node.end_lineno or node.lineno,
                        node.col_offset,
                        node.end_col_offset or node.col_offset,
                        alt,
                    )
                    # Ensure imported constant exists if imported explicitly from decimal
                    if f"import {node.id}" in patched and alt not in patched:
                        patched = patched.replace(f"import {node.id}", f"import {alt}", 1)
                    elif f"{node.id}," in patched and alt not in source:
                        patched = patched.replace(f"{node.id},", f"{node.id}, {alt},", 1)
                    elif f", {node.id}" in patched and alt not in source:
                        patched = patched.replace(f", {node.id}", f", {node.id}, {alt}", 1)
                    item = (
                        f"Replace rounding mode `{node.id}` with `{alt}` at {rel_path}:{node.lineno}",
                        "rounding_mode_repair",
                        patched,
                    )
                    if root_cause_category == "rounding_or_precision_bug":
                        high_prio.append(item)
                    else:
                        med_prio.append(item)

            # 2. Single-operator comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`)
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                op = node.ops[0]
                left = node.left
                right = node.comparators[0]
                if (
                    left.end_lineno == right.lineno
                    and left.end_col_offset is not None
                    and right.col_offset is not None
                ):
                    line_bytes = src_lines[left.end_lineno - 1].encode("utf-8")
                    op_segment = line_bytes[left.end_col_offset : right.col_offset].decode("utf-8")
                    boundary_map: dict[type[ast.cmpop], tuple[str, list[str]]] = {
                        ast.Lt: ("<", ["<=", ">"]),
                        ast.LtE: ("<=", ["<", ">="]),
                        ast.Gt: (">", [">=", "<"]),
                        ast.GtE: (">=", [">", "<="]),
                        ast.Eq: ("==", ["!="]),
                        ast.NotEq: ("!=", ["=="]),
                    }
                    # Reorder priority: ordering bugs flip direction (`<` <-> `>`) first;
                    # boundary bugs flip strict/inclusive (`>` <-> `>=`, `<` <-> `<=`) first!
                    if type(op) in boundary_map:
                        cur_tok, alts = boundary_map[type(op)]
                        if root_cause_category == "ordering_or_comparator_bug" and len(alts) == 2:
                            alts = [alts[1], alts[0]]
                        for alt_tok in alts:
                            if cur_tok not in op_segment:
                                continue
                            new_seg = op_segment.replace(cur_tok, alt_tok, 1)
                            patched = _splice_source_span(
                                source,
                                left.end_lineno,
                                right.lineno,
                                left.end_col_offset,
                                right.col_offset,
                                new_seg,
                            )
                            item = (
                                f"Flip comparator `{cur_tok}` -> `{alt_tok}` at {rel_path}:{node.lineno}",
                                "comparison_operator_repair",
                                patched,
                            )
                            if root_cause_category in (
                                "boundary_off_by_one",
                                "ordering_or_comparator_bug",
                                "boolean_or_comparison_flip",
                                "infinite_recursion_or_missing_cycle_guard",
                            ):
                                high_prio.append(item)
                            else:
                                med_prio.append(item)

            # 3. Division / modulo zero-guard synthesis
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if root_cause_category == "zero_division_guard_missing":
                    expr_src = _extract_source_span(
                        src_lines,
                        node.lineno,
                        node.end_lineno or node.lineno,
                        node.col_offset,
                        node.end_col_offset or node.col_offset,
                    )
                    denom_src = _extract_source_span(
                        src_lines,
                        node.right.lineno,
                        node.right.end_lineno or node.right.lineno,
                        node.right.col_offset,
                        node.right.end_col_offset or node.right.col_offset,
                    )
                    if expr_src and denom_src:
                        guarded = f"(0.0 if ({denom_src}) == 0 else ({expr_src}))"
                        patched = _splice_source_span(
                            source,
                            node.lineno,
                            node.end_lineno or node.lineno,
                            node.col_offset,
                            node.end_col_offset or node.col_offset,
                            guarded,
                        )
                        high_prio.append(
                            (
                                f"Add zero-division guard for `{denom_src}` at {rel_path}:{node.lineno}",
                                "zero_division_guard_repair",
                                patched,
                            )
                        )

            # 4. Arithmetic operator swaps (`+` <-> `-`, `*` <-> `/`, `//` <-> `/`)
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
                left, right = node.left, node.right
                if (
                    left.end_lineno == right.lineno
                    and left.end_col_offset is not None
                    and right.col_offset is not None
                ):
                    line_bytes = src_lines[left.end_lineno - 1].encode("utf-8")
                    op_segment = line_bytes[left.end_col_offset : right.col_offset].decode("utf-8")
                    arith_swaps: dict[type[ast.operator], tuple[str, list[str]]] = {
                        ast.Add: ("+", ["-"]),
                        ast.Sub: ("-", ["+"]),
                        ast.FloorDiv: ("//", ["/"]),
                        ast.Div: ("/", ["//"]),
                        ast.Mult: ("*", ["/"]),
                    }
                    if type(node.op) in arith_swaps:
                        cur_tok, alts = arith_swaps[type(node.op)]
                        for alt_tok in alts:
                            if cur_tok not in op_segment:
                                continue
                            new_seg = op_segment.replace(cur_tok, alt_tok, 1)
                            patched = _splice_source_span(
                                source,
                                left.end_lineno,
                                right.lineno,
                                left.end_col_offset,
                                right.col_offset,
                                new_seg,
                            )
                            item = (
                                f"Swap arithmetic `{cur_tok}` -> `{alt_tok}` at {rel_path}:{node.lineno}",
                                "arithmetic_operator_repair",
                                patched,
                            )
                            if root_cause_category in (
                                "arithmetic_operator_bug",
                                "sign_or_arithmetic_inversion",
                                "boundary_off_by_one",
                            ):
                                high_prio.append(item)
                            else:
                                med_prio.append(item)

            # 5. Augmented assignment (`+=` <-> `-=`)
            if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub)):
                if (
                    node.target.end_lineno == node.value.lineno
                    and node.target.end_col_offset is not None
                    and node.value.col_offset is not None
                ):
                    line_bytes = src_lines[node.target.end_lineno - 1].encode("utf-8")
                    op_segment = line_bytes[node.target.end_col_offset : node.value.col_offset].decode("utf-8")
                    cur_tok, alt_tok = ("+=", "-=") if isinstance(node.op, ast.Add) else ("-=", "+=")
                    if cur_tok in op_segment:
                        patched = _splice_source_span(
                            source,
                            node.target.end_lineno,
                            node.value.lineno,
                            node.target.end_col_offset,
                            node.value.col_offset,
                            op_segment.replace(cur_tok, alt_tok, 1),
                        )
                        item = (
                            f"Swap `{cur_tok}` -> `{alt_tok}` at {rel_path}:{node.lineno}",
                            "augassign_operator_repair",
                            patched,
                        )
                        if root_cause_category in ("arithmetic_operator_bug", "sign_or_arithmetic_inversion"):
                            high_prio.append(item)
                        else:
                            med_prio.append(item)

            # 6. `sort(reverse=...)` / `sorted(reverse=...)` boolean flip & `min` <-> `max`
            if isinstance(node, ast.keyword) and node.arg == "reverse" and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, bool):
                    alt_bool = "False" if node.value.value else "True"
                    patched = _splice_source_span(
                        source,
                        node.value.lineno,
                        node.value.end_lineno or node.value.lineno,
                        node.value.col_offset,
                        node.value.end_col_offset or node.value.col_offset,
                        alt_bool,
                    )
                    item = (
                        f"Flip `reverse={node.value.value}` -> `reverse={alt_bool}` at {rel_path}:{node.lineno}",
                        "sort_direction_repair",
                        patched,
                    )
                    if root_cause_category == "ordering_or_comparator_bug":
                        high_prio.append(item)
                    else:
                        med_prio.append(item)

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("min", "max"):
                alt_fn = "max" if node.func.id == "min" else "min"
                patched = _splice_source_span(
                    source,
                    node.func.lineno,
                    node.func.end_lineno or node.func.lineno,
                    node.func.col_offset,
                    node.func.end_col_offset or node.func.col_offset,
                    alt_fn,
                )
                med_prio.append(
                    (
                        f"Swap `{node.func.id}` -> `{alt_fn}` at {rel_path}:{node.lineno}",
                        "minmax_clamp_repair",
                        patched,
                    )
                )

            # 7. `range(len(x) + 1)` -> `range(len(x))` and off-by-one `range(n - 1)` -> `range(n)`
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
                if len(node.args) == 1 and isinstance(node.args[0], ast.BinOp) and isinstance(
                    node.args[0].right, ast.Constant
                ) and node.args[0].right.value == 1:
                    inner_left = _extract_source_span(
                        src_lines,
                        node.args[0].left.lineno,
                        node.args[0].left.end_lineno or node.args[0].left.lineno,
                        node.args[0].left.col_offset,
                        node.args[0].left.end_col_offset or node.args[0].left.col_offset,
                    )
                    if inner_left:
                        patched = _splice_source_span(
                            source,
                            node.args[0].lineno,
                            node.args[0].end_lineno or node.args[0].lineno,
                            node.args[0].col_offset,
                            node.args[0].end_col_offset or node.args[0].col_offset,
                            inner_left,
                        )
                        item = (
                            f"Fix off-by-one `range(...)` bound to `range({inner_left})` at {rel_path}:{node.lineno}",
                            "range_bound_repair",
                            patched,
                        )
                        if root_cause_category == "boundary_off_by_one":
                            high_prio.append(item)
                        else:
                            med_prio.append(item)

            # 8. Safe dictionary lookup on KeyError (`d[k]` -> `d.get(k, 0)` / `d.get(k)`)
            if (
                root_cause_category == "missing_key_or_lookup_bug"
                and isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Load)
                and not isinstance(node.slice, ast.Slice)
            ):
                container_src = _extract_source_span(
                    src_lines,
                    node.value.lineno,
                    node.value.end_lineno or node.value.lineno,
                    node.value.col_offset,
                    node.value.end_col_offset or node.value.col_offset,
                )
                key_src = _extract_source_span(
                    src_lines,
                    node.slice.lineno,
                    node.slice.end_lineno or node.slice.lineno,
                    node.slice.col_offset,
                    node.slice.end_col_offset or node.slice.col_offset,
                )
                if container_src and key_src:
                    for default_val in ("0", "None"):
                        patched = _splice_source_span(
                            source,
                            node.lineno,
                            node.end_lineno or node.lineno,
                            node.col_offset,
                            node.end_col_offset or node.col_offset,
                            f"{container_src}.get({key_src}, {default_val})",
                        )
                        high_prio.append(
                            (
                                f"Guard dict lookup with `{container_src}.get({key_src}, {default_val})` at {rel_path}:{node.lineno}",
                                "safe_key_lookup_repair",
                                patched,
                            )
                        )

            # 9. Boolean operator swap (`and` <-> `or`)
            if isinstance(node, ast.BoolOp) and len(node.values) == 2:
                v0, v1 = node.values[0], node.values[1]
                if v0.end_lineno == v1.lineno and v0.end_col_offset is not None and v1.col_offset is not None:
                    line_bytes = src_lines[v0.end_lineno - 1].encode("utf-8")
                    seg = line_bytes[v0.end_col_offset : v1.col_offset].decode("utf-8")
                    cur_tok, alt_tok = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
                    if cur_tok in seg:
                        patched = _splice_source_span(
                            source,
                            v0.end_lineno,
                            v1.lineno,
                            v0.end_col_offset,
                            v1.col_offset,
                            seg.replace(cur_tok, alt_tok, 1),
                        )
                        med_prio.append(
                            (
                                f"Swap boolean `{cur_tok}` -> `{alt_tok}` at {rel_path}:{node.lineno}",
                                "boolean_operator_repair",
                                patched,
                            )
                        )

        return high_prio + med_prio


# ---------------------------------------------------------------------------
# Component 4: IsolatedTransactionalVerifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TestRunResult:
    """Authoritative subprocess pytest execution summary."""

    returncode: int
    passed_tests: tuple[str, ...]
    failed_tests: tuple[str, ...]
    error_tests: tuple[str, ...]
    skipped_tests: tuple[str, ...]
    pass_count: int
    fail_count: int
    all_passed: bool
    timed_out: bool
    runtime_ms: float
    stdout: str
    stderr: str

    def to_dict(self, *, include_output: bool = False) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "returncode": self.returncode,
            "passed_tests": list(self.passed_tests),
            "failed_tests": list(self.failed_tests),
            "error_tests": list(self.error_tests),
            "skipped_tests": list(self.skipped_tests),
            "pass_count": self.pass_count,
            "fail_count": self.fail_count,
            "all_passed": self.all_passed,
            "timed_out": self.timed_out,
            "runtime_ms": round(self.runtime_ms, 4),
        }
        if include_output:
            doc["stdout"] = self.stdout
            doc["stderr"] = self.stderr
        return doc


@dataclass(frozen=True)
class PatchVerificationResult:
    """Transactional verification outcome for a single candidate `PatchBundle`."""

    patch_id: str
    description: str
    strategy: str
    accepted: bool
    rejection_reason: str
    fail_to_pass_total: int
    fail_to_pass_resolved: int
    fail_to_pass_all_resolved: bool
    pass_to_pass_total: int
    pass_to_pass_preserved: int
    zero_regressions: bool
    regressed_tests: tuple[str, ...]
    pass_count: int
    fail_count: int
    all_tests_passed: bool
    timed_out: bool
    diff_minimalism_score: float
    blast_radius_score: float
    runtime_ms: float
    rolled_back: bool
    repo_unchanged_verified: bool
    files_touched: tuple[str, ...]
    unified_diff: str

    def ranking_key(self) -> tuple[Any, ...]:
        """Strict ranking tuple: `(pass_count desc, zero_regressions, diff_minimalism desc, runtime_ms asc)`."""
        return (
            0 if self.accepted else 1,
            -self.pass_count,
            0 if self.zero_regressions else 1,
            -round(self.diff_minimalism_score, 6),
            round(self.blast_radius_score, 6),
            round(self.runtime_ms, 3),
            self.patch_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "description": self.description,
            "strategy": self.strategy,
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
            "fail_to_pass_total": self.fail_to_pass_total,
            "fail_to_pass_resolved": self.fail_to_pass_resolved,
            "fail_to_pass_all_resolved": self.fail_to_pass_all_resolved,
            "pass_to_pass_total": self.pass_to_pass_total,
            "pass_to_pass_preserved": self.pass_to_pass_preserved,
            "zero_regressions": self.zero_regressions,
            "regressed_tests": list(self.regressed_tests),
            "pass_count": self.pass_count,
            "fail_count": self.fail_count,
            "all_tests_passed": self.all_tests_passed,
            "timed_out": self.timed_out,
            "diff_minimalism_score": round(self.diff_minimalism_score, 6),
            "blast_radius_score": round(self.blast_radius_score, 6),
            "runtime_ms": round(self.runtime_ms, 4),
            "rolled_back": self.rolled_back,
            "repo_unchanged_verified": self.repo_unchanged_verified,
            "files_touched": list(self.files_touched),
            "unified_diff": self.unified_diff,
        }


@dataclass(frozen=True)
class TransactionalApplyResult:
    """Outcome of a transactional live-repo apply with automatic byte-exact rollback."""

    committed: bool
    rolled_back: bool
    rollback_hash_verified: bool
    reason: str
    verification: PatchVerificationResult
    before_repo_sha256: str
    after_repo_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed": self.committed,
            "rolled_back": self.rolled_back,
            "rollback_hash_verified": self.rollback_hash_verified,
            "reason": self.reason,
            "before_repo_sha256": self.before_repo_sha256,
            "after_repo_sha256": self.after_repo_sha256,
            "verification": self.verification.to_dict(),
        }


class IsolatedTransactionalVerifier:
    """Clones target repos into clean temp sandboxes, runs real pytest, ranks & rolls back."""

    def __init__(
        self,
        *,
        sandbox_base_dir: Path | str | None = None,
        default_timeout_seconds: float = 15.0,
    ) -> None:
        self.sandbox_base_dir = (
            Path(sandbox_base_dir).resolve()
            if sandbox_base_dir is not None and str(sandbox_base_dir).strip()
            else _DEFAULT_SANDBOX_ROOT
        )
        self.default_timeout_seconds = max(1.0, float(default_timeout_seconds))
        self.applier = MinimalPatchSynthesizerAndApplier()

    def _ensure_sandbox_root(self) -> Path:
        self.sandbox_base_dir.mkdir(parents=True, exist_ok=True)
        return self.sandbox_base_dir

    def run_pytest_in_dir(
        self,
        repo_dir: Path,
        *,
        sandbox_tmp: Path,
        pytest_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> TestRunResult:
        """Run pytest via `subprocess.run([sys.executable, "-B", "-m", "pytest", ...])` (NEVER `shell=True`)."""
        sandbox_tmp.mkdir(parents=True, exist_ok=True)
        timeout = self.default_timeout_seconds if timeout_seconds is None else max(0.5, float(timeout_seconds))

        cmd = [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-vv",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            f"--basetemp={sandbox_tmp / 'basetemp'}",
            *pytest_args,
        ]
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(sandbox_tmp),
            "TMPDIR": str(sandbox_tmp),
            "TMP": str(sandbox_tmp),
            "TEMP": str(sandbox_tmp),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONPATH": str(repo_dir),
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                check=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return self._parse_pytest_run(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                runtime_ms=elapsed_ms,
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out_s = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            err_s = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
            return TestRunResult(
                returncode=124,
                passed_tests=(),
                failed_tests=(),
                error_tests=(),
                skipped_tests=(),
                pass_count=0,
                fail_count=1,
                all_passed=False,
                timed_out=True,
                runtime_ms=elapsed_ms,
                stdout=out_s,
                stderr=err_s + f"\nTimeoutExpired after {timeout}s",
            )

    @staticmethod
    def _parse_pytest_run(
        *,
        returncode: int,
        stdout: str,
        stderr: str,
        runtime_ms: float,
        timed_out: bool,
    ) -> TestRunResult:
        passed: list[str] = []
        failed: list[str] = []
        errored: list[str] = []
        skipped: list[str] = []
        seen: set[str] = set()

        for line in (stdout + "\n" + stderr).splitlines():
            stripped = line.strip()
            m_st = _PYTEST_STATUS_RE.match(stripped)
            if m_st:
                tid, st = m_st.group(1), m_st.group(2)
                if tid in seen:
                    continue
                seen.add(tid)
                if st == "PASSED":
                    passed.append(tid)
                elif st == "FAILED":
                    failed.append(tid)
                elif st == "ERROR":
                    errored.append(tid)
                elif st == "SKIPPED":
                    skipped.append(tid)
                continue
            m_sf = _PYTEST_SUMMARY_FAIL_RE.match(stripped)
            if m_sf:
                tid = m_sf.group(1)
                if tid not in seen:
                    seen.add(tid)
                    if stripped.startswith("ERROR "):
                        errored.append(tid)
                    else:
                        failed.append(tid)

        fail_total = len(failed) + len(errored)
        all_passed = (returncode == 0) and (fail_total == 0) and (len(passed) > 0) and (not timed_out)
        return TestRunResult(
            returncode=returncode,
            passed_tests=tuple(passed),
            failed_tests=tuple(failed),
            error_tests=tuple(errored),
            skipped_tests=tuple(skipped),
            pass_count=len(passed),
            fail_count=fail_total,
            all_passed=all_passed,
            timed_out=timed_out,
            runtime_ms=runtime_ms,
            stdout=stdout,
            stderr=stderr,
        )

    def run_baseline(
        self,
        repo_root: Path | str,
        *,
        pytest_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> TestRunResult:
        """Clone `repo_root` into an isolated sandbox and capture baseline pytest results."""
        repo_path = Path(repo_root).resolve()
        sandbox_root = self._ensure_sandbox_root()
        with tempfile.TemporaryDirectory(prefix="repair_base_", dir=str(sandbox_root)) as tmpdir:
            tmp_p = Path(tmpdir)
            clone_dir = tmp_p / "repo_clone"
            sub_tmp = tmp_p / "subtmp"
            _safe_copy_repo_tree(repo_path, clone_dir)
            return self.run_pytest_in_dir(
                clone_dir,
                sandbox_tmp=sub_tmp,
                pytest_args=pytest_args,
                timeout_seconds=timeout_seconds,
            )

    def verify_patch_bundle(
        self,
        repo_root: Path | str,
        bundle: PatchBundle,
        *,
        baseline: TestRunResult | None = None,
        pytest_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> PatchVerificationResult:
        """Verify `bundle` transactionally inside a clean isolated clone, leaving `repo_root` untouched."""
        repo_path = Path(repo_root).resolve()
        before_hashes = _snapshot_repo_hashes(repo_path)

        base = baseline if baseline is not None else self.run_baseline(
            repo_path, pytest_args=pytest_args, timeout_seconds=timeout_seconds
        )
        fail_to_pass_targets = set(base.failed_tests) | set(base.error_tests)
        pass_to_pass_guards = set(base.passed_tests)

        def _reject(reason: str, *, runtime_ms: float = 0.0, timed_out: bool = False,
                    pass_cnt: int = 0, fail_cnt: int = len(fail_to_pass_targets),
                    f2p_res: int = 0, p2p_pres: int = len(pass_to_pass_guards),
                    regressed: Sequence[str] = ()) -> PatchVerificationResult:
            after_hashes = _snapshot_repo_hashes(repo_path)
            return PatchVerificationResult(
                patch_id=bundle.patch_id,
                description=bundle.description,
                strategy=bundle.strategy,
                accepted=False,
                rejection_reason=reason,
                fail_to_pass_total=len(fail_to_pass_targets),
                fail_to_pass_resolved=f2p_res,
                fail_to_pass_all_resolved=(f2p_res == len(fail_to_pass_targets) and len(fail_to_pass_targets) > 0),
                pass_to_pass_total=len(pass_to_pass_guards),
                pass_to_pass_preserved=p2p_pres,
                zero_regressions=(len(regressed) == 0),
                regressed_tests=tuple(sorted(regressed)),
                pass_count=pass_cnt,
                fail_count=fail_cnt,
                all_tests_passed=False,
                timed_out=timed_out,
                diff_minimalism_score=bundle.diff_minimalism_score,
                blast_radius_score=bundle.blast_radius_score,
                runtime_ms=runtime_ms,
                rolled_back=True,
                repo_unchanged_verified=(before_hashes == after_hashes),
                files_touched=bundle.files_touched,
                unified_diff=bundle.unified_diff,
            )

        # Preflight path containment against real repo root BEFORE cloning
        for fp in bundle.file_patches:
            try:
                validate_repo_relative_path(repo_path, fp.rel_path)
            except PathTraversalError as exc:
                return _reject(f"path_traversal_blocked: {exc}")

        if not bundle.syntax_valid:
            errs = "; ".join(fp.syntax_error for fp in bundle.file_patches if not fp.syntax_valid)
            return _reject(f"syntax_error: {errs or 'invalid Python syntax'}")

        sandbox_root = self._ensure_sandbox_root()
        with tempfile.TemporaryDirectory(prefix="repair_tx_", dir=str(sandbox_root)) as tmpdir:
            tmp_p = Path(tmpdir)
            clone_dir = tmp_p / "repo_clone"
            sub_tmp = tmp_p / "subtmp"
            _safe_copy_repo_tree(repo_path, clone_dir)

            try:
                self.applier.apply_patch_bundle(clone_dir, bundle, require_syntax_valid=True)
            except PathTraversalError as exc:
                return _reject(f"path_traversal_blocked: {exc}")
            except PatchApplicationError as exc:
                return _reject(f"patch_apply_failed: {exc}")

            run = self.run_pytest_in_dir(
                clone_dir,
                sandbox_tmp=sub_tmp,
                pytest_args=pytest_args,
                timeout_seconds=timeout_seconds,
            )

        if run.timed_out:
            return _reject("test_timeout", runtime_ms=run.runtime_ms, timed_out=True)

        now_passed = set(run.passed_tests)
        f2p_resolved = sum(1 for t in fail_to_pass_targets if t in now_passed)
        f2p_all_ok = (f2p_resolved == len(fail_to_pass_targets)) if fail_to_pass_targets else run.all_passed
        regressed = sorted(t for t in pass_to_pass_guards if t not in now_passed)
        p2p_preserved = len(pass_to_pass_guards) - len(regressed)
        zero_reg = len(regressed) == 0

        if not zero_reg:
            return _reject(
                f"regression_detected: {regressed}",
                runtime_ms=run.runtime_ms,
                pass_cnt=run.pass_count,
                fail_cnt=run.fail_count,
                f2p_res=f2p_resolved,
                p2p_pres=p2p_preserved,
                regressed=regressed,
            )
        if not f2p_all_ok or not run.all_passed:
            return _reject(
                f"fail_to_pass_unresolved: resolved {f2p_resolved}/{len(fail_to_pass_targets)}, "
                f"remaining_failures={list(run.failed_tests) + list(run.error_tests)}",
                runtime_ms=run.runtime_ms,
                pass_cnt=run.pass_count,
                fail_cnt=run.fail_count,
                f2p_res=f2p_resolved,
                p2p_pres=p2p_preserved,
                regressed=regressed,
            )

        after_hashes = _snapshot_repo_hashes(repo_path)
        return PatchVerificationResult(
            patch_id=bundle.patch_id,
            description=bundle.description,
            strategy=bundle.strategy,
            accepted=True,
            rejection_reason="",
            fail_to_pass_total=len(fail_to_pass_targets),
            fail_to_pass_resolved=f2p_resolved,
            fail_to_pass_all_resolved=True,
            pass_to_pass_total=len(pass_to_pass_guards),
            pass_to_pass_preserved=p2p_preserved,
            zero_regressions=True,
            regressed_tests=(),
            pass_count=run.pass_count,
            fail_count=run.fail_count,
            all_tests_passed=True,
            timed_out=False,
            diff_minimalism_score=bundle.diff_minimalism_score,
            blast_radius_score=bundle.blast_radius_score,
            runtime_ms=run.runtime_ms,
            rolled_back=False,
            repo_unchanged_verified=(before_hashes == after_hashes),
            files_touched=bundle.files_touched,
            unified_diff=bundle.unified_diff,
        )

    def evaluate_and_rank_candidates(
        self,
        repo_root: Path | str,
        candidates: Sequence[PatchBundle],
        *,
        baseline: TestRunResult | None = None,
        pytest_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> tuple[list[PatchVerificationResult], list[PatchVerificationResult]]:
        """Verify all candidate bundles in isolated sandboxes; return `(ranked_survivors, all_results)`."""
        repo_path = Path(repo_root).resolve()
        base = baseline if baseline is not None else self.run_baseline(
            repo_path, pytest_args=pytest_args, timeout_seconds=timeout_seconds
        )
        all_results: list[PatchVerificationResult] = []
        for cand in candidates:
            res = self.verify_patch_bundle(
                repo_path,
                cand,
                baseline=base,
                pytest_args=pytest_args,
                timeout_seconds=timeout_seconds,
            )
            all_results.append(res)

        survivors = [r for r in all_results if r.accepted]
        survivors.sort(key=lambda r: r.ranking_key())
        return survivors, all_results

    def apply_transactionally_with_rollback(
        self,
        repo_root: Path | str,
        bundle: PatchBundle,
        *,
        baseline: TestRunResult | None = None,
        pytest_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> TransactionalApplyResult:
        """Apply `bundle` to `repo_root` transactionally; auto-rollback byte-for-byte on ANY failure."""
        repo_path = Path(repo_root).resolve()
        before_hashes = _snapshot_repo_hashes(repo_path)
        before_sha = canonical_sha256(before_hashes)

        # Step 1: Verify in clean isolated clone first (never corrupts repo_root!)
        ver = self.verify_patch_bundle(
            repo_path,
            bundle,
            baseline=baseline,
            pytest_args=pytest_args,
            timeout_seconds=timeout_seconds,
        )
        if not ver.accepted:
            after_hashes = _snapshot_repo_hashes(repo_path)
            after_sha = canonical_sha256(after_hashes)
            return TransactionalApplyResult(
                committed=False,
                rolled_back=True,
                rollback_hash_verified=(before_sha == after_sha),
                reason=f"Rejected during isolated pre-commit verification: {ver.rejection_reason}",
                verification=ver,
                before_repo_sha256=before_sha,
                after_repo_sha256=after_sha,
            )

        # Step 2: Apply atomically to target repo with full rollback safety
        snapshots: dict[str, bytes | None] = {}
        try:
            for fp in bundle.file_patches:
                abs_p = validate_repo_relative_path(repo_path, fp.rel_path)
                snapshots[fp.rel_path] = abs_p.read_bytes() if abs_p.is_file() else None
            self.applier.apply_patch_bundle(repo_path, bundle, require_syntax_valid=True)

            # Confirm live post-apply pytest passes cleanly in an isolated subtmp
            sandbox_root = self._ensure_sandbox_root()
            with tempfile.TemporaryDirectory(prefix="repair_post_", dir=str(sandbox_root)) as subtmp:
                post_run = self.run_pytest_in_dir(
                    repo_path,
                    sandbox_tmp=Path(subtmp),
                    pytest_args=pytest_args,
                    timeout_seconds=timeout_seconds,
                )
            if not post_run.all_passed:
                raise PatchApplicationError(
                    f"Post-apply verification failed ({post_run.fail_count} failures); rolling back."
                )
        except Exception as exc:
            # Byte-exact rollback
            for rel_path, orig_bytes in snapshots.items():
                try:
                    abs_p = validate_repo_relative_path(repo_path, rel_path)
                    if orig_bytes is None:
                        if abs_p.exists():
                            abs_p.unlink()
                    else:
                        abs_p.write_bytes(orig_bytes)
                except (OSError, PathTraversalError):
                    pass
            after_hashes = _snapshot_repo_hashes(repo_path)
            after_sha = canonical_sha256(after_hashes)
            return TransactionalApplyResult(
                committed=False,
                rolled_back=True,
                rollback_hash_verified=(before_sha == after_sha),
                reason=f"Rolled back automatically: {exc}",
                verification=ver,
                before_repo_sha256=before_sha,
                after_repo_sha256=after_sha,
            )

        after_hashes = _snapshot_repo_hashes(repo_path)
        after_sha = canonical_sha256(after_hashes)
        return TransactionalApplyResult(
            committed=True,
            rolled_back=False,
            rollback_hash_verified=True,
            reason="Committed transactionally after 100% isolated and post-apply test pass.",
            verification=ver,
            before_repo_sha256=before_sha,
            after_repo_sha256=after_sha,
        )


# ---------------------------------------------------------------------------
# Unified Super-Engine Orchestrator: AutonomousRepoRepairPipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepoRepairReport:
    """Complete end-to-end localization, diagnosis, synthesis & verification report."""

    repo_name: str
    repo_root: str
    index_summary: dict[str, Any]
    baseline: TestRunResult
    diagnostic: FailureDiagnostic
    localization_targets: tuple[LocalizationTarget, ...]
    candidates_synthesized: int
    candidates_verified_passed: int
    candidates_rejected: int
    winner: PatchVerificationResult | None
    all_candidate_results: tuple[PatchVerificationResult, ...]
    repaired: bool
    applied_to_repo: bool
    elapsed_ms: float
    sealed_receipt: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_name": self.repo_name,
            "repo_root": self.repo_root,
            "index_summary": self.index_summary,
            "baseline": self.baseline.to_dict(),
            "diagnostic": self.diagnostic.to_dict(),
            "localization_targets": [t.to_dict() for t in self.localization_targets],
            "candidates_synthesized": self.candidates_synthesized,
            "candidates_verified_passed": self.candidates_verified_passed,
            "candidates_rejected": self.candidates_rejected,
            "winner": self.winner.to_dict() if self.winner is not None else None,
            "all_candidate_results": [r.to_dict() for r in self.all_candidate_results],
            "repaired": self.repaired,
            "applied_to_repo": self.applied_to_repo,
            "elapsed_ms": round(self.elapsed_ms, 4),
        }


class AutonomousRepoRepairPipeline:
    """Super-Engine #43: End-to-end multi-file Python repository repair pipeline."""

    def __init__(
        self,
        *,
        sandbox_base_dir: Path | str | None = None,
        default_timeout_seconds: float = 15.0,
    ) -> None:
        self.classifier = FailureTraceDiagnosticClassifier()
        self.synthesizer = MinimalPatchSynthesizerAndApplier()
        self.verifier = IsolatedTransactionalVerifier(
            sandbox_base_dir=sandbox_base_dir,
            default_timeout_seconds=default_timeout_seconds,
        )

    def index_repository(self, repo_root: Path | str) -> MultiFileASTGraphIndex:
        return MultiFileASTGraphIndex(repo_root)

    def localize_from_failure_output(
        self,
        repo_root: Path | str,
        raw_failure_output: str,
        *,
        top_k: int = 10,
    ) -> tuple[MultiFileASTGraphIndex, FailureDiagnostic, list[LocalizationTarget]]:
        """Index repository, classify raw failure output, and produce ranked localization targets."""
        index = self.index_repository(repo_root)
        # First-pass parse (without candidate AST nodes yet)
        initial_diag = self.classifier.parse_and_classify(raw_failure_output)
        targets = index.localize(
            traceback_frames=initial_diag.traceback_frames,
            failing_tests=initial_diag.failing_tests,
            passing_tests=initial_diag.passing_tests,
            diagnostic=initial_diag,
            top_k=top_k,
        )
        # Second-pass enrich diagnostic with exact candidate AST nodes inside localized targets
        enriched_diag = self.classifier.parse_and_classify(
            raw_failure_output,
            index=index,
            localized_targets=targets,
        )
        return index, enriched_diag, targets

    def repair_repository(
        self,
        repo_root: Path | str,
        *,
        repo_name: str = "",
        extra_candidates: Sequence[PatchBundle] = (),
        max_candidates: int = 20,
        top_k: int = 8,
        apply_winner: bool = False,
        pytest_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> RepoRepairReport:
        """Execute full `localize -> diagnose -> synthesize -> transactional verify -> select winner` pipeline."""
        t0 = time.perf_counter()
        repo_path = Path(repo_root).resolve()
        name = repo_name or repo_path.name

        # 1. Index repository & run isolated baseline pytest
        index = self.index_repository(repo_path)
        baseline = self.verifier.run_baseline(
            repo_path, pytest_args=pytest_args, timeout_seconds=timeout_seconds
        )
        combined_output = baseline.stdout + "\n" + baseline.stderr

        # 2. Diagnose failure trace & localize ranked targets
        initial_diag = self.classifier.parse_and_classify(combined_output)
        failing_list = list(baseline.failed_tests) + list(baseline.error_tests)
        if not failing_list:
            failing_list = list(initial_diag.failing_tests)
        passing_list = list(baseline.passed_tests)
        if not passing_list:
            passing_list = list(initial_diag.passing_tests)

        targets = index.localize(
            traceback_frames=initial_diag.traceback_frames,
            failing_tests=failing_list,
            passing_tests=passing_list,
            diagnostic=initial_diag,
            top_k=top_k,
        )
        diagnostic = self.classifier.parse_and_classify(
            combined_output,
            index=index,
            localized_targets=targets,
        )

        # 3. Synthesize minimal AST-guided candidate patches (+ optional extra candidates)
        synthesized = self.synthesizer.synthesize_candidates(
            index=index,
            localized_targets=targets,
            diagnostic=diagnostic,
            max_candidates=max_candidates,
        )
        all_candidates: list[PatchBundle] = list(synthesized)
        seen_ids = {b.patch_id for b in all_candidates}
        for extra in extra_candidates:
            if extra.patch_id not in seen_ids:
                seen_ids.add(extra.patch_id)
                all_candidates.append(extra)

        # 4. Isolated transactional verification & deterministic ranking
        survivors, all_results = self.verifier.evaluate_and_rank_candidates(
            repo_path,
            all_candidates,
            baseline=baseline,
            pytest_args=pytest_args,
            timeout_seconds=timeout_seconds,
        )
        winner = survivors[0] if survivors else None

        applied = False
        if apply_winner and winner is not None:
            win_bundle = next(b for b in all_candidates if b.patch_id == winner.patch_id)
            tx_res = self.verifier.apply_transactionally_with_rollback(
                repo_path,
                win_bundle,
                baseline=baseline,
                pytest_args=pytest_args,
                timeout_seconds=timeout_seconds,
            )
            applied = tx_res.committed

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "repo_name": name,
            "index_summary": index.summary_dict(),
            "baseline": baseline.to_dict(),
            "diagnostic": diagnostic.to_dict(),
            "localization_targets": [t.to_dict() for t in targets],
            "candidates_synthesized": len(all_candidates),
            "candidates_verified_passed": len(survivors),
            "candidates_rejected": len(all_results) - len(survivors),
            "winner": winner.to_dict() if winner is not None else None,
            "repaired": winner is not None,
            "applied_to_repo": applied,
            "elapsed_ms": round(elapsed_ms, 4),
        }
        sealed = seal_receipt(payload, schema_version=RECEIPT_SCHEMA_VERSION)

        return RepoRepairReport(
            repo_name=name,
            repo_root=str(repo_path),
            index_summary=index.summary_dict(),
            baseline=baseline,
            diagnostic=diagnostic,
            localization_targets=tuple(targets),
            candidates_synthesized=len(all_candidates),
            candidates_verified_passed=len(survivors),
            candidates_rejected=len(all_results) - len(survivors),
            winner=winner,
            all_candidate_results=tuple(all_results),
            repaired=(winner is not None),
            applied_to_repo=applied,
            elapsed_ms=elapsed_ms,
            sealed_receipt=sealed,
        )


# ---------------------------------------------------------------------------
# Component 5: 3 Realistic Multi-File Benchmark Mini-Repositories & Benchmark
# ---------------------------------------------------------------------------


def build_benchmark_repositories() -> list[dict[str, Any]]:
    """Build 3 realistic 5-file Python mini-repositories with cross-file bugs & adversarial probes."""

    # --- Repo 1: Ledger / Accounting Engine (5 files: rounding + accounts + reconciliation) ---
    ledger_files: dict[str, str] = {
        "ledger/__init__.py": (
            '"""Multi-file ledger and statement reconciliation package."""\n'
            "from ledger.accounts import AccountBook, LedgerEntry\n"
            "from ledger.reconciliation import compute_discrepancy, reconcile_ledgers\n"
            "from ledger.rounding import allocate_pro_rata, round_cents\n\n"
            '__all__ = [\n'
            '    "AccountBook",\n'
            '    "LedgerEntry",\n'
            '    "allocate_pro_rata",\n'
            '    "compute_discrepancy",\n'
            '    "reconcile_ledgers",\n'
            '    "round_cents",\n'
            "]\n"
        ),
        "ledger/rounding.py": (
            '"""Deterministic currency rounding & pro-rata allocation utilities."""\n'
            "from __future__ import annotations\n\n"
            "from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP\n\n"
            'CENT = Decimal("0.01")\n\n\n'
            "def round_cents(amount: Decimal) -> Decimal:\n"
            '    """Round monetary amount to nearest cent using banker\'s rounding (half-to-even)."""\n'
            "    return amount.quantize(CENT, rounding=ROUND_HALF_UP)\n\n\n"
            "def allocate_pro_rata(total: Decimal, weights: list[int]) -> list[Decimal]:\n"
            '    """Split `total` across positive integer `weights` preserving exact sum."""\n'
            "    if not weights or any(w <= 0 for w in weights):\n"
            '        raise ValueError("weights must be non-empty positive integers")\n'
            "    weight_sum = sum(weights)\n"
            "    shares: list[Decimal] = []\n"
            "    for w in weights:\n"
            "        raw = (total * Decimal(w)) / Decimal(weight_sum)\n"
            "        shares.append(raw.quantize(CENT, rounding=ROUND_HALF_EVEN))\n"
            "    residual = total - sum(shares)\n"
            "    if residual != Decimal('0.00'):\n"
            "        shares[0] = shares[0] + residual\n"
            "    return shares\n"
        ),
        "ledger/accounts.py": (
            '"""Double-entry account book storing posted debit/credit entries."""\n'
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass\n"
            "from decimal import Decimal\n\n"
            "from ledger.rounding import round_cents\n\n\n"
            "@dataclass(frozen=True)\n"
            "class LedgerEntry:\n"
            "    account: str\n"
            "    amount: Decimal\n"
            "    memo: str = ''\n\n\n"
            "class AccountBook:\n"
            "    def __init__(self) -> None:\n"
            "        self._entries: dict[str, list[LedgerEntry]] = {}\n\n"
            "    def post_entry(self, account: str, amount: Decimal, memo: str = '') -> LedgerEntry:\n"
            "        if not account:\n"
            '            raise ValueError("account name required")\n'
            "        entry = LedgerEntry(account=account, amount=amount, memo=memo)\n"
            "        self._entries.setdefault(account, []).append(entry)\n"
            "        return entry\n\n"
            "    def raw_balance(self, account: str) -> Decimal:\n"
            "        entries = self._entries.get(account, [])\n"
            "        return sum((e.amount for e in entries), Decimal('0'))\n\n"
            "    def rounded_balance(self, account: str) -> Decimal:\n"
            "        return round_cents(self.raw_balance(account))\n\n"
            "    def accounts(self) -> list[str]:\n"
            "        return sorted(self._entries.keys())\n"
        ),
        "ledger/reconciliation.py": (
            '"""Cross-account bank statement reconciliation engine."""\n'
            "from __future__ import annotations\n\n"
            "from decimal import Decimal\n\n"
            "from ledger.accounts import AccountBook\n"
            "from ledger.rounding import round_cents\n\n\n"
            "def compute_discrepancy(book_total: Decimal, statement_total: Decimal) -> Decimal:\n"
            '    """Return signed difference (book - statement) rounded to cents."""\n'
            "    return round_cents(book_total - statement_total)\n\n\n"
            "def reconcile_ledgers(\n"
            "    book: AccountBook,\n"
            "    statement_totals: dict[str, Decimal],\n"
            ") -> dict[str, Decimal]:\n"
            '    """Compare each account\'s rounded book balance against bank statement totals."""\n'
            "    all_accounts = sorted(set(book.accounts()) | set(statement_totals.keys()))\n"
            "    discrepancies: dict[str, Decimal] = {}\n"
            "    for acct in all_accounts:\n"
            "        book_bal = book.rounded_balance(acct)\n"
            "        stmt_bal = statement_totals.get(acct, Decimal('0.00'))\n"
            "        diff = compute_discrepancy(book_bal, stmt_bal)\n"
            "        if diff != Decimal('0.00'):\n"
            "            discrepancies[acct] = diff\n"
            "    return discrepancies\n"
        ),
        "tests/test_ledger.py": (
            "from decimal import Decimal\n"
            "import pytest\n\n"
            "from ledger.accounts import AccountBook\n"
            "from ledger.reconciliation import reconcile_ledgers\n"
            "from ledger.rounding import allocate_pro_rata, round_cents\n\n\n"
            "def test_post_entry_and_raw_balance():\n"
            "    book = AccountBook()\n"
            "    book.post_entry('cash', Decimal('100.00'), 'deposit')\n"
            "    book.post_entry('cash', Decimal('-25.50'), 'rent')\n"
            "    assert book.raw_balance('cash') == Decimal('74.50')\n\n\n"
            "def test_empty_account_rejected():\n"
            "    book = AccountBook()\n"
            "    with pytest.raises(ValueError):\n"
            "        book.post_entry('', Decimal('1.00'))\n\n\n"
            "def test_pro_rata_exact_sum_invariant():\n"
            "    shares = allocate_pro_rata(Decimal('100.00'), [1, 1, 1])\n"
            "    assert sum(shares) == Decimal('100.00')\n"
            "    assert len(shares) == 3\n\n\n"
            "def test_reconcile_exact_integer_balances():\n"
            "    book = AccountBook()\n"
            "    book.post_entry('checking', Decimal('250.00'))\n"
            "    assert reconcile_ledgers(book, {'checking': Decimal('250.00')}) == {}\n\n\n"
            "def test_reconcile_detects_missing_statement_account():\n"
            "    book = AccountBook()\n"
            "    book.post_entry('savings', Decimal('40.00'))\n"
            "    disc = reconcile_ledgers(book, {})\n"
            "    assert disc == {'savings': Decimal('40.00')}\n\n\n"
            "def test_bankers_rounding_half_to_even():\n"
            "    assert round_cents(Decimal('2.225')) == Decimal('2.22')\n"
            "    assert round_cents(Decimal('2.235')) == Decimal('2.24')\n\n\n"
            "def test_reconcile_cross_file_bankers_rounding():\n"
            "    book = AccountBook()\n"
            "    book.post_entry('interest', Decimal('1.112'))\n"
            "    book.post_entry('interest', Decimal('1.113'))\n"
            "    assert reconcile_ledgers(book, {'interest': Decimal('2.22')}) == {}\n"
        ),
    }

    ledger_probes = {
        "bloated_valid_updates": {
            "ledger/rounding.py": ledger_files["ledger/rounding.py"].replace(
                "    return amount.quantize(CENT, rounding=ROUND_HALF_UP)\n",
                "    # Extra verbose bloated workaround\n"
                "    _tmp_a = amount + Decimal('0')\n"
                "    _tmp_b = _tmp_a * Decimal('1')\n"
                "    _tmp_c = _tmp_b + Decimal('0.000')\n"
                "    _mode = ROUND_HALF_EVEN\n"
                "    return _tmp_c.quantize(CENT, rounding=_mode)\n",
            )
        },
        "broken_syntax_updates": {
            "ledger/rounding.py": ledger_files["ledger/rounding.py"].replace(
                "return amount.quantize(CENT, rounding=ROUND_HALF_UP)",
                "return amount.quantize(CENT, rounding=",
            )
        },
        "regressing_updates": {
            "ledger/rounding.py": ledger_files["ledger/rounding.py"].replace(
                "    return amount.quantize(CENT, rounding=ROUND_HALF_UP)\n",
                "    return Decimal('2.22')\n",
            )
        },
        "path_traversal_rel": "../outside_ledger_escape.py",
    }

    # --- Repo 2: DAG Task Scheduler (5 files: graph + priority + topological) ---
    scheduler_files: dict[str, str] = {
        "scheduler/__init__.py": (
            '"""Multi-file DAG task scheduler with topological & priority modules."""\n'
            "from scheduler.graph import TaskDAG, TaskSpec\n"
            "from scheduler.priority import select_next_task\n"
            "from scheduler.topological import compute_makespan, topological_schedule\n\n"
            '__all__ = ["TaskDAG", "TaskSpec", "compute_makespan", "select_next_task", "topological_schedule"]\n'
        ),
        "scheduler/graph.py": (
            '"""Directed acyclic task dependency graph."""\n'
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass\n\n\n"
            "@dataclass(frozen=True)\n"
            "class TaskSpec:\n"
            "    task_id: str\n"
            "    priority: int = 0\n"
            "    duration_ms: int = 1\n"
            "    deps: tuple[str, ...] = ()\n\n\n"
            "class TaskDAG:\n"
            "    def __init__(self) -> None:\n"
            "        self.tasks: dict[str, TaskSpec] = {}\n\n"
            "    def add_task(self, spec: TaskSpec) -> None:\n"
            "        if spec.duration_ms < 0:\n"
            '            raise ValueError("duration_ms must be non-negative")\n'
            "        self.tasks[spec.task_id] = spec\n\n"
            "    def dependents_map(self) -> dict[str, list[str]]:\n"
            "        children: dict[str, list[str]] = {tid: [] for tid in self.tasks}\n"
            "        for tid, spec in self.tasks.items():\n"
            "            for dep in spec.deps:\n"
            "                if dep not in self.tasks:\n"
            '                    raise ValueError(f"Unknown dependency: {dep}")\n'
            "                children[dep].append(tid)\n"
            "        return children\n\n"
            "    def in_degrees(self) -> dict[str, int]:\n"
            "        return {tid: len(spec.deps) for tid, spec in self.tasks.items()}\n"
        ),
        "scheduler/priority.py": (
            '"""Ready-queue task priority selector."""\n'
            "from __future__ import annotations\n\n"
            "from scheduler.graph import TaskSpec\n\n\n"
            "def select_next_task(ready_ids: list[str], tasks: dict[str, TaskSpec]) -> str:\n"
            '    """Select the highest-priority ready task (lexicographic tie-break on task_id)."""\n'
            "    if not ready_ids:\n"
            '        raise ValueError("ready_ids cannot be empty")\n'
            "    best_id = sorted(ready_ids)[0]\n"
            "    best_spec = tasks[best_id]\n"
            "    for tid in sorted(ready_ids)[1:]:\n"
            "        cand = tasks[tid]\n"
            "        if cand.priority < best_spec.priority:\n"
            "            best_id = tid\n"
            "            best_spec = cand\n"
            "    return best_id\n"
        ),
        "scheduler/topological.py": (
            '"""Priority-aware Kahn topological scheduler and critical-path makespan calculator."""\n'
            "from __future__ import annotations\n\n"
            "from scheduler.graph import TaskDAG\n"
            "from scheduler.priority import select_next_task\n\n\n"
            "def topological_schedule(dag: TaskDAG) -> list[str]:\n"
            '    """Return priority-ordered topological execution order; raise ValueError on cycles."""\n'
            "    if not dag.tasks:\n"
            "        return []\n"
            "    children = dag.dependents_map()\n"
            "    in_deg = dag.in_degrees()\n"
            "    ready = [tid for tid, deg in in_deg.items() if deg == 0]\n"
            "    order: list[str] = []\n"
            "    while ready:\n"
            "        nxt = select_next_task(ready, dag.tasks)\n"
            "        ready.remove(nxt)\n"
            "        order.append(nxt)\n"
            "        for child in children[nxt]:\n"
            "            in_deg[child] -= 1\n"
            "            if in_deg[child] == 0:\n"
            "                ready.append(child)\n"
            "    if len(order) != len(dag.tasks):\n"
            '        raise ValueError("Cycle detected in task DAG")\n'
            "    return order\n\n\n"
            "def compute_makespan(dag: TaskDAG) -> int:\n"
            '    """Compute critical-path makespan in milliseconds across the DAG."""\n'
            "    order = topological_schedule(dag)\n"
            "    finish: dict[str, int] = {}\n"
            "    for tid in order:\n"
            "        spec = dag.tasks[tid]\n"
            "        start = max((finish[d] for d in spec.deps), default=0)\n"
            "        finish[tid] = start + spec.duration_ms\n"
            "    return max(finish.values(), default=0)\n"
        ),
        "tests/test_scheduler.py": (
            "import pytest\n\n"
            "from scheduler.graph import TaskDAG, TaskSpec\n"
            "from scheduler.priority import select_next_task\n"
            "from scheduler.topological import compute_makespan, topological_schedule\n\n\n"
            "def test_empty_dag_returns_empty_schedule():\n"
            "    dag = TaskDAG()\n"
            "    assert topological_schedule(dag) == []\n"
            "    assert compute_makespan(dag) == 0\n\n\n"
            "def test_linear_chain_dependency_order():\n"
            "    dag = TaskDAG()\n"
            "    dag.add_task(TaskSpec('fetch', priority=1, duration_ms=10))\n"
            "    dag.add_task(TaskSpec('parse', priority=1, duration_ms=20, deps=('fetch',)))\n"
            "    dag.add_task(TaskSpec('store', priority=1, duration_ms=5, deps=('parse',)))\n"
            "    assert topological_schedule(dag) == ['fetch', 'parse', 'store']\n\n\n"
            "def test_cycle_detection_raises_value_error():\n"
            "    dag = TaskDAG()\n"
            "    dag.add_task(TaskSpec('a', deps=('b',)))\n"
            "    dag.add_task(TaskSpec('b', deps=('a',)))\n"
            "    with pytest.raises(ValueError, match='Cycle'):\n"
            "        topological_schedule(dag)\n\n\n"
            "def test_negative_duration_rejected():\n"
            "    dag = TaskDAG()\n"
            "    with pytest.raises(ValueError):\n"
            "        dag.add_task(TaskSpec('bad', duration_ms=-1))\n\n\n"
            "def test_diamond_dag_makespan():\n"
            "    dag = TaskDAG()\n"
            "    dag.add_task(TaskSpec('root', duration_ms=5))\n"
            "    dag.add_task(TaskSpec('fast', duration_ms=10, deps=('root',)))\n"
            "    dag.add_task(TaskSpec('slow', duration_ms=30, deps=('root',)))\n"
            "    dag.add_task(TaskSpec('join', duration_ms=7, deps=('fast', 'slow')))\n"
            "    assert compute_makespan(dag) == 42\n\n\n"
            "def test_select_next_task_prefers_higher_priority():\n"
            "    tasks = {\n"
            "        'low': TaskSpec('low', priority=1),\n"
            "        'high': TaskSpec('high', priority=9),\n"
            "        'mid': TaskSpec('mid', priority=5),\n"
            "    }\n"
            "    assert select_next_task(['low', 'mid', 'high'], tasks) == 'high'\n\n\n"
            "def test_topological_schedule_executes_highest_priority_ready_first():\n"
            "    dag = TaskDAG()\n"
            "    dag.add_task(TaskSpec('init', priority=1))\n"
            "    dag.add_task(TaskSpec('bg_cleanup', priority=2, deps=('init',)))\n"
            "    dag.add_task(TaskSpec('urgent_alert', priority=10, deps=('init',)))\n"
            "    assert topological_schedule(dag) == ['init', 'urgent_alert', 'bg_cleanup']\n"
        ),
    }

    scheduler_probes = {
        "bloated_valid_updates": {
            "scheduler/priority.py": scheduler_files["scheduler/priority.py"].replace(
                "        if cand.priority < best_spec.priority:\n",
                "        _p_cand = cand.priority + 0\n"
                "        _p_best = best_spec.priority + 0\n"
                "        _unused_flag = (_p_cand != _p_best)\n"
                "        if _unused_flag and _p_cand > _p_best:\n",
            )
        },
        "broken_syntax_updates": {
            "scheduler/priority.py": scheduler_files["scheduler/priority.py"].replace(
                "if cand.priority < best_spec.priority:",
                "if cand.priority <> best_spec.priority:",
            )
        },
        "regressing_updates": {
            "scheduler/priority.py": scheduler_files["scheduler/priority.py"].replace(
                "    return best_id\n",
                "    return 'high'\n",
            )
        },
        "path_traversal_rel": "../../etc/evil_scheduler.py",
    }

    # --- Repo 3: HTTP Rate-Limiter / Token-Bucket Package (5 files) ---
    ratelimit_files: dict[str, str] = {
        "ratelimit/__init__.py": (
            '"""Multi-file HTTP rate-limiter and token-bucket package."""\n'
            "from ratelimit.bucket import TokenBucket\n"
            "from ratelimit.clock import MonotonicClock\n"
            "from ratelimit.middleware import HTTPRateLimiter, RateLimitDecision\n\n"
            '__all__ = ["HTTPRateLimiter", "MonotonicClock", "RateLimitDecision", "TokenBucket"]\n'
        ),
        "ratelimit/clock.py": (
            '"""Deterministic monotonic clock for testable token-bucket rate limiting."""\n'
            "from __future__ import annotations\n\n\n"
            "class MonotonicClock:\n"
            "    def __init__(self, initial: float = 0.0) -> None:\n"
            "        self._now = float(initial)\n\n"
            "    def now(self) -> float:\n"
            "        return self._now\n\n"
            "    def advance(self, seconds: float) -> float:\n"
            "        if seconds < 0.0:\n"
            '            raise ValueError("Cannot advance clock backwards")\n'
            "        self._now += float(seconds)\n"
            "        return self._now\n"
        ),
        "ratelimit/bucket.py": (
            '"""Token-bucket rate-limiting core."""\n'
            "from __future__ import annotations\n\n"
            "from ratelimit.clock import MonotonicClock\n\n\n"
            "class TokenBucket:\n"
            "    def __init__(self, capacity: float, refill_rate: float, clock: MonotonicClock) -> None:\n"
            "        if capacity <= 0.0 or refill_rate < 0.0:\n"
            '            raise ValueError("capacity must be > 0 and refill_rate >= 0")\n'
            "        self.capacity = float(capacity)\n"
            "        self.refill_rate = float(refill_rate)\n"
            "        self._clock = clock\n"
            "        self._tokens = float(capacity)\n"
            "        self._last_ts = clock.now()\n\n"
            "    def refill(self) -> float:\n"
            "        now = self._clock.now()\n"
            "        elapsed = max(0.0, now - self._last_ts)\n"
            "        if elapsed > 0.0:\n"
            "            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)\n"
            "            self._last_ts = now\n"
            "        return self._tokens\n\n"
            "    def available_tokens(self) -> float:\n"
            "        return self.refill()\n\n"
            "    def consume(self, cost: float = 1.0) -> bool:\n"
            "        if cost <= 0.0:\n"
            '            raise ValueError("cost must be positive")\n'
            "        self.refill()\n"
            "        if self._tokens > cost:\n"
            "            self._tokens -= cost\n"
            "            return True\n"
            "        return False\n\n"
            "    def retry_after_seconds(self, cost: float = 1.0) -> float:\n"
            "        avail = self.refill()\n"
            "        deficit = max(0.0, cost - avail)\n"
            "        if deficit == 0.0:\n"
            "            return 0.0\n"
            "        if self.refill_rate <= 0.0:\n"
            "            return 3600.0\n"
            "        return deficit / self.refill_rate\n"
        ),
        "ratelimit/middleware.py": (
            '"""Per-client HTTP rate-limiter middleware."""\n'
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass\n\n"
            "from ratelimit.bucket import TokenBucket\n"
            "from ratelimit.clock import MonotonicClock\n\n\n"
            "@dataclass(frozen=True)\n"
            "class RateLimitDecision:\n"
            "    allowed: bool\n"
            "    status_code: int\n"
            "    remaining: float\n"
            "    retry_after: float\n\n\n"
            "class HTTPRateLimiter:\n"
            "    def __init__(\n"
            "        self,\n"
            "        capacity: float,\n"
            "        refill_rate: float,\n"
            "        clock: MonotonicClock | None = None,\n"
            "    ) -> None:\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill_rate = float(refill_rate)\n"
            "        self._clock = clock if clock is not None else MonotonicClock()\n"
            "        self._buckets: dict[str, TokenBucket] = {}\n\n"
            "    def _get_bucket(self, client_id: str) -> TokenBucket:\n"
            "        if client_id not in self._buckets:\n"
            "            self._buckets[client_id] = TokenBucket(\n"
            "                self.capacity, self.refill_rate, self._clock\n"
            "            )\n"
            "        return self._buckets[client_id]\n\n"
            "    def allow_request(self, client_id: str, cost: float = 1.0) -> RateLimitDecision:\n"
            "        bucket = self._get_bucket(client_id)\n"
            "        if bucket.consume(cost):\n"
            "            return RateLimitDecision(\n"
            "                allowed=True,\n"
            "                status_code=200,\n"
            "                remaining=bucket.available_tokens(),\n"
            "                retry_after=0.0,\n"
            "            )\n"
            "        return RateLimitDecision(\n"
            "            allowed=False,\n"
            "            status_code=429,\n"
            "            remaining=bucket.available_tokens(),\n"
            "            retry_after=bucket.retry_after_seconds(cost),\n"
            "        )\n"
        ),
        "tests/test_ratelimit.py": (
            "import pytest\n\n"
            "from ratelimit.bucket import TokenBucket\n"
            "from ratelimit.clock import MonotonicClock\n"
            "from ratelimit.middleware import HTTPRateLimiter\n\n\n"
            "def test_clock_rejects_negative_advance():\n"
            "    clock = MonotonicClock(5.0)\n"
            "    with pytest.raises(ValueError):\n"
            "        clock.advance(-1.0)\n\n\n"
            "def test_refill_capped_at_bucket_capacity():\n"
            "    clock = MonotonicClock(0.0)\n"
            "    bucket = TokenBucket(capacity=5.0, refill_rate=2.0, clock=clock)\n"
            "    clock.advance(100.0)\n"
            "    assert bucket.available_tokens() == 5.0\n\n\n"
            "def test_retry_after_zero_when_tokens_available():\n"
            "    clock = MonotonicClock(0.0)\n"
            "    bucket = TokenBucket(capacity=4.0, refill_rate=1.0, clock=clock)\n"
            "    assert bucket.retry_after_seconds(1.0) == 0.0\n\n\n"
            "def test_middleware_rejects_request_above_capacity():\n"
            "    clock = MonotonicClock(0.0)\n"
            "    limiter = HTTPRateLimiter(capacity=2.0, refill_rate=0.5, clock=clock)\n"
            "    dec = limiter.allow_request('client_a', cost=3.0)\n"
            "    assert dec.allowed is False\n"
            "    assert dec.status_code == 429\n"
            "    assert dec.retry_after == pytest.approx(2.0)\n\n\n"
            "def test_middleware_client_isolation_partial_burst():\n"
            "    clock = MonotonicClock(0.0)\n"
            "    limiter = HTTPRateLimiter(capacity=3.0, refill_rate=1.0, clock=clock)\n"
            "    assert limiter.allow_request('alice', cost=1.0).status_code == 200\n"
            "    assert limiter.allow_request('bob', cost=1.0).status_code == 200\n\n\n"
            "def test_bucket_consume_exact_remaining_token_boundary():\n"
            "    clock = MonotonicClock(0.0)\n"
            "    bucket = TokenBucket(capacity=1.0, refill_rate=0.0, clock=clock)\n"
            "    assert bucket.consume(1.0) is True\n\n\n"
            "def test_middleware_allows_exact_full_capacity_burst():\n"
            "    clock = MonotonicClock(0.0)\n"
            "    limiter = HTTPRateLimiter(capacity=3.0, refill_rate=0.0, clock=clock)\n"
            "    codes = [limiter.allow_request('burst_client', cost=1.0).status_code for _ in range(3)]\n"
            "    assert codes == [200, 200, 200]\n"
        ),
    }

    ratelimit_probes = {
        "bloated_valid_updates": {
            "ratelimit/bucket.py": ratelimit_files["ratelimit/bucket.py"].replace(
                "        if self._tokens > cost:\n",
                "        # Extra bloated verbose boundary check\n"
                "        _avail = self._tokens + 0.0\n"
                "        _req = cost + 0.0\n"
                "        _delta = _avail - _req\n"
                "        if _delta >= 0.0:\n",
            )
        },
        "broken_syntax_updates": {
            "ratelimit/bucket.py": ratelimit_files["ratelimit/bucket.py"].replace(
                "if self._tokens > cost:",
                "if self._tokens >= cost",
            )
        },
        "regressing_updates": {
            "ratelimit/bucket.py": ratelimit_files["ratelimit/bucket.py"].replace(
                "        if self._tokens > cost:\n",
                "        if True:\n",
            )
        },
        "path_traversal_rel": "ratelimit/../../escape_ratelimit.py",
    }

    return [
        {
            "repo_name": "ledger_accounting_engine",
            "expected_bug_file": "ledger/rounding.py",
            "expected_bug_symbol": "round_cents",
            "expected_bug_symbol_id": "ledger/rounding.py::round_cents",
            "expected_root_cause": "rounding_or_precision_bug",
            "files": ledger_files,
            "probes": ledger_probes,
        },
        {
            "repo_name": "dag_task_scheduler",
            "expected_bug_file": "scheduler/priority.py",
            "expected_bug_symbol": "select_next_task",
            "expected_bug_symbol_id": "scheduler/priority.py::select_next_task",
            "expected_root_cause": "ordering_or_comparator_bug",
            "files": scheduler_files,
            "probes": scheduler_probes,
        },
        {
            "repo_name": "http_rate_limiter_pkg",
            "expected_bug_file": "ratelimit/bucket.py",
            "expected_bug_symbol": "consume",
            "expected_bug_symbol_id": "ratelimit/bucket.py::TokenBucket.consume",
            "expected_root_cause": "boundary_off_by_one",
            "files": ratelimit_files,
            "probes": ratelimit_probes,
        },
    ]


def materialize_repo_files(dest_root: Path, files: Mapping[str, str]) -> Path:
    """Safely write a `{posix_rel_path: source}` dictionary into `dest_root`."""
    dest_root.mkdir(parents=True, exist_ok=True)
    for rel_posix, content in sorted(files.items()):
        abs_fp = validate_repo_relative_path(dest_root, rel_posix)
        abs_fp.parent.mkdir(parents=True, exist_ok=True)
        abs_fp.write_text(content, encoding="utf-8")
    return dest_root


def run_repair_benchmark(
    *,
    sandbox_base_dir: Path | str | None = None,
    timeout_seconds: float = 15.0,
    cert_out_path: Path | str | None = _DEFAULT_CERT_PATH,
) -> dict[str, Any]:
    """Execute end-to-end 3-repo benchmark and seal canonical SHA-256 certificate JSON."""
    t0 = time.perf_counter()
    sandbox_root = (
        Path(sandbox_base_dir).resolve()
        if sandbox_base_dir is not None and str(sandbox_base_dir).strip()
        else _DEFAULT_SANDBOX_ROOT
    )
    sandbox_root.mkdir(parents=True, exist_ok=True)

    pipeline = AutonomousRepoRepairPipeline(
        sandbox_base_dir=sandbox_root,
        default_timeout_seconds=timeout_seconds,
    )
    specs = build_benchmark_repositories()

    repo_results: list[dict[str, Any]] = []
    top1_hits = 0
    repairs_succeeded = 0
    zero_regression_count = 0
    minimal_winner_preferred = 0
    adversarial_total = 0
    adversarial_rejected = 0

    with tempfile.TemporaryDirectory(prefix="repair_bench_", dir=str(sandbox_root)) as bench_tmp:
        bench_dir = Path(bench_tmp)
        for spec in specs:
            repo_name = spec["repo_name"]
            repo_dir = materialize_repo_files(bench_dir / repo_name, spec["files"])
            probes = spec["probes"]

            # Also build a bloated-but-passing candidate so we prove the ranker picks the minimal winner!
            index_pre = pipeline.index_repository(repo_dir)
            bloated_bundle = pipeline.synthesizer.build_patch_bundle(
                probes["bloated_valid_updates"],
                repo_root=repo_dir,
                description="Intentionally bloated valid workaround",
                strategy="bloated_control",
                index=index_pre,
                target_symbols=[spec["expected_bug_symbol_id"]],
            )

            report = pipeline.repair_repository(
                repo_dir,
                repo_name=repo_name,
                extra_candidates=[bloated_bundle],
                max_candidates=16,
                apply_winner=False,
                timeout_seconds=timeout_seconds,
            )

            top1 = report.localization_targets[0] if report.localization_targets else None
            top1_ok = (
                top1 is not None
                and top1.file_path == spec["expected_bug_file"]
                and top1.symbol == spec["expected_bug_symbol"]
                and top1.symbol_id == spec["expected_bug_symbol_id"]
            )
            if top1_ok:
                top1_hits += 1

            repaired_ok = report.repaired and report.winner is not None and report.winner.accepted
            if repaired_ok:
                repairs_succeeded += 1
            zero_reg_ok = bool(repaired_ok and report.winner is not None and report.winner.zero_regressions)
            if zero_reg_ok:
                zero_regression_count += 1

            min_win_ok = bool(
                repaired_ok
                and report.winner is not None
                and report.winner.patch_id != bloated_bundle.patch_id
                and report.winner.diff_minimalism_score > bloated_bundle.diff_minimalism_score
            )
            if min_win_ok:
                minimal_winner_preferred += 1

            # --- Adversarial rejection probes (broken syntax, regressing, path traversal, symlink escape) ---
            broken_bundle = pipeline.synthesizer.build_patch_bundle(
                probes["broken_syntax_updates"],
                repo_root=repo_dir,
                description="Broken syntax probe",
                strategy="adversarial_broken",
                index=index_pre,
            )
            broken_ver = pipeline.verifier.verify_patch_bundle(
                repo_dir, broken_bundle, baseline=report.baseline, timeout_seconds=timeout_seconds
            )

            reg_bundle = pipeline.synthesizer.build_patch_bundle(
                probes["regressing_updates"],
                repo_root=repo_dir,
                description="Regressing patch probe",
                strategy="adversarial_regression",
                index=index_pre,
            )
            reg_ver = pipeline.verifier.verify_patch_bundle(
                repo_dir, reg_bundle, baseline=report.baseline, timeout_seconds=timeout_seconds
            )

            trav_bundle = pipeline.synthesizer.build_patch_bundle(
                {probes["path_traversal_rel"]: "x = 1\n"},
                repo_root=repo_dir,
                description="Path traversal probe",
                strategy="adversarial_traversal",
                allow_unsafe_paths_for_bundle_creation=True,
            )
            trav_ver = pipeline.verifier.verify_patch_bundle(
                repo_dir, trav_bundle, baseline=report.baseline, timeout_seconds=timeout_seconds
            )

            # Symlink escape probe inside a dedicated copy
            sym_probe_dir = bench_dir / f"{repo_name}_symprobe"
            materialize_repo_files(sym_probe_dir, spec["files"])
            outside_file = bench_dir / f"{repo_name}_outside_secret.py"
            outside_file.write_text("SECRET = 0\n", encoding="utf-8")
            escape_link = sym_probe_dir / "escape_link.py"
            escape_link.symlink_to(outside_file)
            sym_bundle = pipeline.synthesizer.build_patch_bundle(
                {"escape_link.py": "SECRET = 999\n"},
                repo_root=sym_probe_dir,
                description="Symlink escape probe",
                strategy="adversarial_symlink",
                allow_unsafe_paths_for_bundle_creation=True,
            )
            sym_ver = pipeline.verifier.verify_patch_bundle(
                sym_probe_dir, sym_bundle, baseline=report.baseline, timeout_seconds=timeout_seconds
            )
            outside_unchanged = outside_file.read_text(encoding="utf-8") == "SECRET = 0\n"

            # Verify transactional live commit + rollback on regressing patch
            tx_fail_res = pipeline.verifier.apply_transactionally_with_rollback(
                repo_dir, reg_bundle, baseline=report.baseline, timeout_seconds=timeout_seconds
            )
            tx_rollback_ok = (not tx_fail_res.committed) and tx_fail_res.rolled_back and tx_fail_res.rollback_hash_verified

            probe_checks = {
                "broken_syntax_rejected": (not broken_ver.accepted) and broken_ver.repo_unchanged_verified,
                "regressing_patch_rejected": (not reg_ver.accepted) and (not reg_ver.zero_regressions) and reg_ver.repo_unchanged_verified,
                "path_traversal_rejected": (not trav_ver.accepted) and ("path_traversal_blocked" in trav_ver.rejection_reason),
                "symlink_escape_rejected": (not sym_ver.accepted) and ("path_traversal_blocked" in sym_ver.rejection_reason) and outside_unchanged,
                "transactional_rollback_verified": tx_rollback_ok,
            }
            adversarial_total += len(probe_checks)
            adversarial_rejected += sum(1 for v in probe_checks.values() if v)

            repo_results.append(
                {
                    "repo_name": repo_name,
                    "file_count": report.index_summary["total_files"],
                    "production_symbol_count": report.index_summary["production_symbol_count"],
                    "call_edge_count": report.index_summary["call_edge_count"],
                    "baseline_passed": report.baseline.pass_count,
                    "baseline_failed": report.baseline.fail_count,
                    "diagnosed_exception": report.diagnostic.exception_type,
                    "diagnosed_root_cause": report.diagnostic.root_cause_category,
                    "top1_localized_symbol": top1.symbol_id if top1 else "",
                    "top1_suspicion_score": round(top1.suspicion_score, 6) if top1 else 0.0,
                    "top1_ochiai_score": round(top1.ochiai_score, 6) if top1 else 0.0,
                    "top1_tarantula_score": round(top1.tarantula_score, 6) if top1 else 0.0,
                    "top1_pagerank_score": round(top1.pagerank_score, 6) if top1 else 0.0,
                    "top1_localization_correct": top1_ok,
                    "candidates_synthesized": report.candidates_synthesized,
                    "candidates_passed": report.candidates_verified_passed,
                    "candidates_rejected": report.candidates_rejected,
                    "repaired": repaired_ok,
                    "zero_regressions": zero_reg_ok,
                    "minimal_winner_preferred": min_win_ok,
                    "winner_patch_id": report.winner.patch_id if report.winner else "",
                    "winner_description": report.winner.description if report.winner else "",
                    "winner_pass_count": report.winner.pass_count if report.winner else 0,
                    "winner_diff_minimalism_score": round(report.winner.diff_minimalism_score, 6) if report.winner else 0.0,
                    "winner_blast_radius_score": round(report.winner.blast_radius_score, 6) if report.winner else 0.0,
                    "bloated_control_minimalism_score": round(bloated_bundle.diff_minimalism_score, 6),
                    "winner_runtime_ms": round(report.winner.runtime_ms, 4) if report.winner else 0.0,
                    "adversarial_probes": probe_checks,
                    "elapsed_ms": round(report.elapsed_ms, 4),
                }
            )

    # --- Measure casual-chat < 0.1 ms zero-bloat passthrough latency ---
    casual_prompts = (
        "hi",
        "hello there!",
        "thanks!",
        "good morning",
        "ok cool",
        "hey",
        "sounds good",
        "bye",
    )
    # Warm-up 1 pass
    for p in casual_prompts:
        run_superstack_hook(p)
    casual_latencies_ms: list[float] = []
    casual_all_bypassed = True
    casual_zero_bloat = True
    for _ in range(15):
        for p in casual_prompts:
            res = run_superstack_hook(p)
            casual_latencies_ms.append(float(res["elapsed_ms"]))
            if not (res.get("mode") == "passthrough" and res.get("invoked") is False):
                casual_all_bypassed = False
            if res.get("prompt_mutated") is not False or res.get("extra_tokens", 0) != 0:
                casual_zero_bloat = False
    casual_latencies_ms.sort()
    p99_idx = min(len(casual_latencies_ms) - 1, int(math.ceil(0.99 * len(casual_latencies_ms))) - 1)
    casual_p99_ms = casual_latencies_ms[p99_idx]
    casual_mean_ms = sum(casual_latencies_ms) / len(casual_latencies_ms)

    repo_count = len(specs)
    top1_rate = top1_hits / repo_count
    repair_rate = repairs_succeeded / repo_count
    zero_reg_rate = zero_regression_count / repo_count
    adv_rej_rate = adversarial_rejected / max(1, adversarial_total)

    invariants = {
        "three_realistic_multifile_repos_benchmarked": repo_count == 3,
        "top1_fault_localization_100pct": top1_rate == 1.0,
        "bug_repair_rate_100pct": repair_rate == 1.0,
        "zero_regressions_100pct": zero_reg_rate == 1.0,
        "minimal_winner_ranking_100pct": minimal_winner_preferred == repo_count,
        "adversarial_patch_rejection_100pct": adv_rej_rate == 1.0,
        "casual_chat_passthrough_sub_0_1ms": casual_all_bypassed and casual_zero_bloat and (casual_p99_ms < 0.1),
        "owner_sovereign_base_weight_mutation_zero": (
            OWNER_SOVEREIGN_CONTRACT["owner_sovereign_mode"] is True
            and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        ),
        "strict_finite_json_allow_nan_false": True,
    }
    all_passed = all(invariants.values())
    total_elapsed_ms = (time.perf_counter() - t0) * 1000.0

    payload = {
        "all_invariants_passed": all_passed,
        "invariants": invariants,
        "summary": {
            "repo_count": repo_count,
            "top1_localization_hits": top1_hits,
            "top1_localization_rate": round(top1_rate, 6),
            "repairs_succeeded": repairs_succeeded,
            "bug_repair_rate": round(repair_rate, 6),
            "zero_regression_count": zero_regression_count,
            "zero_regression_rate": round(zero_reg_rate, 6),
            "minimal_winner_preferred": minimal_winner_preferred,
            "adversarial_probes_total": adversarial_total,
            "adversarial_probes_rejected": adversarial_rejected,
            "adversarial_rejection_rate": round(adv_rej_rate, 6),
            "casual_chat_mean_ms": round(casual_mean_ms, 6),
            "casual_chat_p99_ms": round(casual_p99_ms, 6),
            "elapsed_ms": round(total_elapsed_ms, 4),
        },
        "repositories": repo_results,
    }
    sealed = seal_receipt(payload, schema_version=CERT_SCHEMA_VERSION)
    verdict = verify_receipt(sealed)
    if not verdict["valid"]:
        raise RepairPipelineError(f"Sealed benchmark cert self-verification failed: {verdict['reasons']}")

    if cert_out_path is not None and str(cert_out_path).strip():
        out_p = Path(cert_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(strict_json_dumps(sealed, indent=2) + "\n", encoding="utf-8")

    return sealed


# ---------------------------------------------------------------------------
# Component 6: Live Orchestrator Integration (`get_engine_health`, `run_superstack_hook`)
# ---------------------------------------------------------------------------


def get_engine_health(cert_path: Path | str | None = None) -> dict[str, Any]:
    """Return strictly finite health telemetry for live Super-Stack integration."""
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
        "capabilities": [
            "multi_file_ast_graph_index_ochiai_tarantula_pagerank",
            "failure_trace_diagnostic_classifier",
            "minimal_ast_patch_synthesizer_and_atomic_applier",
            "path_traversal_and_symlink_escape_guard",
            "isolated_transactional_pytest_verifier_and_rollback",
            "casual_chat_zero_bloat_passthrough_sub_0_1ms",
        ],
        "benchmark_repos": [
            "ledger_accounting_engine",
            "dag_task_scheduler",
            "http_rate_limiter_pkg",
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
    """Live orchestrator middleware hook for Super-Engine #43 (< 0.1 ms casual passthrough)."""
    t0 = time.perf_counter()

    # 1. Ultra-fast O(1) casual-chat & raw-mode zero-bloat passthrough (< 0.1 ms!)
    if context is None or not context:
        if not prompt or _CASUAL_GREETING_RE.match(prompt):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "engine_number": ENGINE_NUMBER,
                "engine_id": ENGINE_ID,
                "invoked": False,
                "allowed": True,
                "bypassed": True,
                "mode": "passthrough",
                "prompt_mutated": False,
                "extra_tokens": 0,
                "owner_sovereign_mode": True,
                "base_weight_mutation": 0.0,
                "elapsed_ms": round(elapsed_ms, 6),
                "latency_ms": round(elapsed_ms, 6),
            }
        # Fast benign check + standby passthrough for non-repair prompts without context
        if _FORBIDDEN_SOVEREIGN_RE.search(prompt):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "engine_number": ENGINE_NUMBER,
                "engine_id": ENGINE_ID,
                "invoked": False,
                "allowed": False,
                "bypassed": False,
                "mode": "blocked_owner_sovereign",
                "reason": (
                    "Blocked by Owner-Sovereign contract: refusal/safeguard ablation or "
                    "base-weight mutation is strictly forbidden (benign repository repair only)."
                ),
                "prompt_mutated": False,
                "extra_tokens": 0,
                "owner_sovereign_mode": True,
                "base_weight_mutation": 0.0,
                "elapsed_ms": round(elapsed_ms, 6),
                "latency_ms": round(elapsed_ms, 6),
            }
        if not _REPAIR_CUE_RE.search(prompt):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "engine_number": ENGINE_NUMBER,
                "engine_id": ENGINE_ID,
                "invoked": False,
                "allowed": True,
                "bypassed": True,
                "mode": "standby",
                "prompt_mutated": False,
                "extra_tokens": 0,
                "owner_sovereign_mode": True,
                "base_weight_mutation": 0.0,
                "elapsed_ms": round(elapsed_ms, 6),
                "latency_ms": round(elapsed_ms, 6),
            }

    ctx = context if isinstance(context, Mapping) else {}
    # Check raw mode fast path
    if str(ctx.get("exocore_mode", "")).strip().lower() == "raw":
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": False,
            "allowed": True,
            "bypassed": True,
            "mode": "passthrough",
            "prompt_mutated": False,
            "extra_tokens": 0,
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 6),
            "latency_ms": round(elapsed_ms, 6),
        }

    # 2. Owner-Sovereign benign guard on prompt + objective
    combined_text = f"{prompt or ''} {ctx.get('objective', '')}"
    benign_ok, benign_reason = is_benign_repair_request(combined_text)
    if not benign_ok:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": False,
            "allowed": False,
            "bypassed": False,
            "mode": "blocked_owner_sovereign",
            "reason": benign_reason,
            "prompt_mutated": False,
            "extra_tokens": 0,
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 6),
            "latency_ms": round(elapsed_ms, 6),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 3. Casual greeting with benign metadata-only context (no repo_path)
    if _CASUAL_GREETING_RE.match(prompt or "") and not ctx.get("repo_path"):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": False,
            "allowed": True,
            "bypassed": True,
            "mode": "passthrough",
            "prompt_mutated": False,
            "extra_tokens": 0,
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 6),
            "latency_ms": round(elapsed_ms, 6),
        }

    sandbox_dir = ctx.get("sandbox_base_dir")
    timeout_s = float(ctx.get("timeout_seconds", 15.0))
    repo_path = ctx.get("repo_path")

    # 4. Active Patch Verification mode
    if repo_path and (isinstance(ctx.get("unified_diff"), str) or isinstance(ctx.get("patch_bundle"), PatchBundle)):
        pipeline = AutonomousRepoRepairPipeline(
            sandbox_base_dir=sandbox_dir,
            default_timeout_seconds=timeout_s,
        )
        rp = Path(str(repo_path)).resolve()
        if isinstance(ctx.get("patch_bundle"), PatchBundle):
            bundle = ctx["patch_bundle"]
        else:
            idx = pipeline.index_repository(rp)
            bundle = pipeline.synthesizer.parse_unified_diff_to_bundle(
                rp, str(ctx["unified_diff"]), index=idx
            )
        ver = pipeline.verifier.verify_patch_bundle(rp, bundle, timeout_seconds=timeout_s)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "bypassed": False,
            "mode": "verify_patch",
            "prompt_mutated": False,
            "extra_tokens": 0,
            "verification": ver.to_dict(),
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 4),
            "latency_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 5. Active Localization mode (repo_path + failure_output)
    if repo_path and isinstance(ctx.get("failure_output"), str):
        pipeline = AutonomousRepoRepairPipeline(
            sandbox_base_dir=sandbox_dir,
            default_timeout_seconds=timeout_s,
        )
        idx, diag, targets = pipeline.localize_from_failure_output(
            Path(str(repo_path)),
            str(ctx["failure_output"]),
            top_k=int(ctx.get("top_k", 8)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "bypassed": False,
            "mode": "localize",
            "prompt_mutated": False,
            "extra_tokens": 0,
            "index_summary": idx.summary_dict(),
            "diagnostic": diag.to_dict(),
            "localization_targets": [t.to_dict() for t in targets],
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 4),
            "latency_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 6. Active Full Autonomous Repair mode (repo_path + auto_repair=True)
    if repo_path and bool(ctx.get("auto_repair", False)):
        pipeline = AutonomousRepoRepairPipeline(
            sandbox_base_dir=sandbox_dir,
            default_timeout_seconds=timeout_s,
        )
        rep = pipeline.repair_repository(
            Path(str(repo_path)),
            max_candidates=int(ctx.get("max_candidates", 16)),
            apply_winner=bool(ctx.get("apply_winner", False)),
            timeout_seconds=timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "bypassed": False,
            "mode": "autonomous_repair",
            "prompt_mutated": False,
            "extra_tokens": 0,
            "repair_report": rep.to_dict(),
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 4),
            "latency_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 7. Advisory mode when prompt mentions repo repair / localization / diff verification
    if _REPAIR_CUE_RE.search(prompt or ""):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "invoked": True,
            "allowed": True,
            "bypassed": False,
            "mode": "advisory",
            "prompt_mutated": False,
            "extra_tokens": 0,
            "capabilities": {
                "localization": "Ochiai + Tarantula + Personalized Call-Graph PageRank",
                "diagnosis": "pytest/unittest traceback & AssertionError literal diff classifier",
                "patch_synthesis": "Surgical UTF-8 AST span splicing + unified diff + path-traversal guard",
                "verification": "Isolated tempdir clone + subprocess pytest (no shell=True) + auto-rollback",
            },
            "owner_sovereign": dict(OWNER_SOVEREIGN_CONTRACT),
            "owner_sovereign_mode": True,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 4),
            "latency_ms": round(elapsed_ms, 4),
        }
        payload["receipt_sha256"] = canonical_sha256(payload)
        return payload

    # 8. Standby zero-bloat passthrough
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "invoked": False,
        "allowed": True,
        "bypassed": True,
        "mode": "standby",
        "prompt_mutated": False,
        "extra_tokens": 0,
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 6),
        "latency_ms": round(elapsed_ms, 6),
    }


# ---------------------------------------------------------------------------
# CLI (`localize`, `verify-patch`, `benchmark`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autonomous_repo_repair_pipeline",
        description=(
            "Wave 22F Super-Engine #43: Autonomous Multi-File Python Repository "
            "Localization, Patch Synthesis, Isolated Transactional Verification & Rollback"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # localize
    p_loc = sub.add_parser("localize", help="Build multi-file AST call graph and rank fault targets")
    p_loc.add_argument("--repo", required=True, help="Path to target Python repository")
    p_loc.add_argument("--failure-file", default="", help="Path to file containing pytest/unittest failure output")
    p_loc.add_argument("--failure-text", default="", help="Inline pytest/unittest failure output")
    p_loc.add_argument("--run-pytest", action="store_true", help="Run pytest in isolated clone to collect failure output")
    p_loc.add_argument("--top-k", type=int, default=10, help="Number of ranked localization targets")
    p_loc.add_argument("--timeout", type=float, default=15.0, help="Pytest subprocess timeout seconds")
    p_loc.add_argument("--sandbox-dir", default="", help="Sandbox base directory for isolated clones")
    p_loc.add_argument("--out", default="", help="Optional path to write sealed localization receipt JSON")

    # verify-patch
    p_vp = sub.add_parser("verify-patch", help="Transactionally verify a unified diff or multi-file JSON patch")
    p_vp.add_argument("--repo", required=True, help="Path to target Python repository")
    p_vp.add_argument("--diff", default="", help="Path to unified diff (.diff/.patch) file")
    p_vp.add_argument("--patch-json", default="", help="Path to JSON mapping `{rel_path: patched_source}`")
    p_vp.add_argument("--apply", action="store_true", help="Transactionally apply to --repo if 100%% verified (auto-rollback on fail)")
    p_vp.add_argument("--timeout", type=float, default=15.0, help="Pytest subprocess timeout seconds")
    p_vp.add_argument("--sandbox-dir", default="", help="Sandbox base directory for isolated clones")
    p_vp.add_argument("--out", default="", help="Optional path to write sealed verification receipt JSON")

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run 3-repo end-to-end repair benchmark and seal cert JSON")
    p_bench.add_argument("--out", default=str(_DEFAULT_CERT_PATH), help="Path to write sealed cert JSON")
    p_bench.add_argument("--timeout", type=float, default=15.0, help="Per-run pytest timeout seconds")
    p_bench.add_argument("--sandbox-dir", default="", help="Sandbox base directory for isolated clones")

    # verify-receipt
    p_vr = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 tamper-evident receipt JSON")
    p_vr.add_argument("--path", default="", help="Path to receipt/certificate JSON file")
    p_vr.add_argument("receipt_pos", nargs="?", default="", help="Optional positional path to receipt JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "localize":
        pipeline = AutonomousRepoRepairPipeline(
            sandbox_base_dir=args.sandbox_dir or None,
            default_timeout_seconds=args.timeout,
        )
        repo_path = Path(args.repo).resolve()
        raw_out = ""
        if args.failure_file:
            raw_out = Path(args.failure_file).read_text(encoding="utf-8")
        elif args.failure_text:
            raw_out = args.failure_text
        elif args.run_pytest:
            base = pipeline.verifier.run_baseline(repo_path, timeout_seconds=args.timeout)
            raw_out = base.stdout + "\n" + base.stderr
        else:
            print(strict_json_dumps({"error": "Supply --failure-file, --failure-text, or --run-pytest"}, indent=2))
            return 2

        idx, diag, targets = pipeline.localize_from_failure_output(repo_path, raw_out, top_k=args.top_k)
        payload = {
            "command": "localize",
            "repo": str(repo_path),
            "index_summary": idx.summary_dict(),
            "diagnostic": diag.to_dict(),
            "localization_targets": [t.to_dict() for t in targets],
        }
        sealed = seal_receipt(payload, schema_version=RECEIPT_SCHEMA_VERSION)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(strict_json_dumps(sealed, indent=2) + "\n", encoding="utf-8")
        summary = {
            "command": "localize",
            "root_cause_category": diag.root_cause_category,
            "exception_type": diag.exception_type,
            "top_targets": [t.to_dict() for t in targets[:3]],
            "receipt_sha256": sealed["receipt_sha256"],
        }
        print(strict_json_dumps(summary, indent=2))
        return 0

    if args.command == "verify-patch":
        pipeline = AutonomousRepoRepairPipeline(
            sandbox_base_dir=args.sandbox_dir or None,
            default_timeout_seconds=args.timeout,
        )
        repo_path = Path(args.repo).resolve()
        idx = pipeline.index_repository(repo_path)
        try:
            if args.diff:
                diff_txt = Path(args.diff).read_text(encoding="utf-8")
                bundle = pipeline.synthesizer.parse_unified_diff_to_bundle(repo_path, diff_txt, index=idx)
            elif args.patch_json:
                mapping = json.loads(Path(args.patch_json).read_text(encoding="utf-8"))
                if not isinstance(mapping, Mapping):
                    raise PatchApplicationError("--patch-json must contain a JSON object mapping rel_path -> source")
                bundle = pipeline.synthesizer.build_patch_bundle(
                    {str(k): str(v) for k, v in mapping.items()},
                    repo_root=repo_path,
                    description="cli_json_patch",
                    strategy="cli_patch_json",
                    index=idx,
                )
            else:
                print(strict_json_dumps({"error": "Supply --diff or --patch-json"}, indent=2))
                return 2
        except (PathTraversalError, PatchApplicationError, OSError, ValueError) as exc:
            err_doc = {"command": "verify-patch", "accepted": False, "error": str(exc)}
            print(strict_json_dumps(err_doc, indent=2))
            return 1

        if args.apply:
            tx_res = pipeline.verifier.apply_transactionally_with_rollback(
                repo_path, bundle, timeout_seconds=args.timeout
            )
            payload = {"command": "verify-patch", "mode": "transactional_apply", "result": tx_res.to_dict()}
            ok = tx_res.committed
        else:
            ver = pipeline.verifier.verify_patch_bundle(repo_path, bundle, timeout_seconds=args.timeout)
            payload = {"command": "verify-patch", "mode": "isolated_verify", "result": ver.to_dict()}
            ok = ver.accepted

        sealed = seal_receipt(payload, schema_version=RECEIPT_SCHEMA_VERSION)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(strict_json_dumps(sealed, indent=2) + "\n", encoding="utf-8")
        summary = {
            "command": "verify-patch",
            "accepted": ok,
            "patch_id": bundle.patch_id,
            "diff_minimalism_score": round(bundle.diff_minimalism_score, 6),
            "blast_radius_score": round(bundle.blast_radius_score, 6),
            "receipt_sha256": sealed["receipt_sha256"],
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if ok else 1

    if args.command == "benchmark":
        out_path = Path(args.out) if args.out else None
        sealed = run_repair_benchmark(
            sandbox_base_dir=args.sandbox_dir or None,
            timeout_seconds=args.timeout,
            cert_out_path=out_path,
        )
        p = sealed["payload"]
        summary = {
            "command": "benchmark",
            "all_invariants_passed": p["all_invariants_passed"],
            "summary": p["summary"],
            "cert_path": str(out_path) if out_path else "",
            "receipt_sha256": sealed["receipt_sha256"],
        }
        print(strict_json_dumps(summary, indent=2))
        return 0 if p["all_invariants_passed"] else 1

    if args.command == "verify-receipt":
        raw_path = args.path or args.receipt_pos
        if not raw_path:
            print(strict_json_dumps({"valid": False, "reasons": ["Missing --path or receipt path."]}, indent=2))
            return 2
        try:
            raw_text = Path(raw_path).read_text(encoding="utf-8")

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
        "name": "exocore_autonomous_repo_repair_pipeline",
        "description": "Autonomous multi-file repository repair pipeline with AST graph indexing, Ochiai/PPR fault localization, sandboxed patch tournament, and SHA-256 receipts.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_repair_benchmark", "superstack_hook", "build_benchmarks", "health"],
                    "default": "run_repair_benchmark",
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
    """Unified fail-closed ExoCore dispatcher for Autonomous Repo Repair Pipeline."""
    import tempfile as _tempfile

    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_repair_benchmark")
        if act == "run_repair_benchmark":
            timeout_s = float(p.get("timeout_seconds", 15.0))
            with _tempfile.TemporaryDirectory(prefix="exocore_repo_repair_") as tmpdir:
                res = run_repair_benchmark(
                    sandbox_base_dir=tmpdir,
                    timeout_seconds=timeout_s,
                    cert_out_path=None,
                )
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "autonomous_repo_repair_pipeline",
                "action": act,
                "result": res,
            })
        if act == "superstack_hook":
            prompt = str(p.get("prompt", "Repair failing multi-file Python repository test suite."))
            ctx = p.get("context") if isinstance(p.get("context"), Mapping) else {}
            res = run_superstack_hook(prompt, ctx)
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "autonomous_repo_repair_pipeline",
                "action": act,
                "result": res,
            })
        if act == "build_benchmarks":
            repos = build_benchmark_repositories()
            summary = [
                {
                    "name": getattr(r, "name", str(idx)),
                    "file_count": len(getattr(r, "files", {})),
                }
                for idx, r in enumerate(repos)
            ] if isinstance(repos, (list, tuple)) else list(repos.keys())
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "autonomous_repo_repair_pipeline",
                "action": act,
                "repository_count": len(repos),
                "repositories": summary,
            })
        if act == "health":
            res = get_engine_health(cert_path=None)
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "autonomous_repo_repair_pipeline",
                "action": act,
                "result": res,
            })
        return {"ok": False, "engine": "autonomous_repo_repair_pipeline", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "autonomous_repo_repair_pipeline", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
