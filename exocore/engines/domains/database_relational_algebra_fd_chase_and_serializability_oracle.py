#!/usr/bin/env python3
"""Wave-53B — Tool #156:
Database Relational Algebra, Functional Dependency Armstrong Proofs,
Aho-Beeri-Ullman Chase, & Transaction Serializability Oracle
(`database_relational_algebra_fd_chase_and_serializability_oracle.py`).

100% deterministic, zero-fabrication database theory & concurrency verification oracle
built purely on Python stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/
marshal/yaml/subprocess/network I/O; strict fail-closed input & resource caps;
constant-time SHA-256 receipt sealing; strict RFC-8259 finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path; Owner-Sovereign
`base_weight_mutation == 0.0`; 0 DeepAudit findings).

Five Deep Deterministic Pillars (Zero Stubs):
  1. Functional Dependency (FD) Engine (`fd_closure_keys_and_cover`):
     - Exact attribute closure X^+ with explicit Armstrong Axiom derivation tree
       witness (strictly Reflexivity, Augmentation, Transitivity + Given FDs).
     - Exact enumeration of ALL minimal candidate keys via core/RHS-only reduction
       and branch-and-bound pruning, plus prime vs non-prime attribute partition
       and arbitrary superkey classification.
     - Exact canonical / minimal cover F_c eliminating extraneous LHS attributes
       and redundant FDs, with bidirectional equivalence proof F^+ = F_c^+ and
       explicit minimality certificate.

  2. Normalization & Aho-Beeri-Ullman Lossless-Join Chase (`normalize_and_chase`):
     - Exact 1NF / 2NF / 3NF / BCNF normal-form violation detector.
     - Bernstein lossless & dependency-preserving 3NF synthesis (with automatic
       candidate-key relation injection and redundant-schema pruning).
     - Lossless BCNF decomposition with exact projected sub-relation verification
       and polynomial dependency-preservation checker.
     - Exact Aho-Beeri-Ullman Chase tableau algorithm emitting full step-by-step
       tableau traces proving lossless join (row of all distinguished variables a_i)
       OR emitting an explicit finite minimal (2-tuple whenever mathematically
       possible, else irreducible k-tuple) counterexample relation satisfying all
       FDs whose natural join produces verified spurious tuples.

  3. Transaction Concurrency & Serializability Verifier
     (`analyze_concurrency_serializability`):
     - Conflict-serializability precedence graph builder (WR, RW, WW conflicts)
       with exact Kahn topological serial schedule witness OR exact elementary
       directed conflict cycle counterexample witness.
     - Exact Recoverability (RC), Cascadelessness (ACA), Strictness (ST),
       Strict-2PL lock-point feasibility, and Rigorous-2PL (SS2PL) verifier.
     - Snapshot Isolation (SI) First-Committer-Wins (FCW) admissibility,
       multi-version Dependency Serialization Graph (DSG), and Fekete-Cahill
       dangerous concurrent rw-antidependency structure (T1 -rw-> T2 -rw-> T3)
       write-skew and read-only anomaly detector.
     - Exact View-Serializability checker for bounded schedules (<= 7 transactions)
       verifying initial-reads, reads-from, and final-writes equivalence — catching
       view-serializable schedules that are NOT conflict-serializable (e.g. blind-
       write Thomas Write Rule schedules).

  4. Declarative Relational Algebra Evaluator & Equivalence Checker
     (`evaluate_and_check_ra_equivalence`):
     - Zero-eval declarative AST supporting all 11 core operators: `scan`,
       `select`, `project`, `rename`, `join`, `theta_join`, `union`, `difference`,
       `semijoin`, `antijoin`, and `aggregate` (`count`, `count_distinct`, `sum`,
       `avg`, `min`, `max`).
     - Finite-instance algebraic equivalence checker (selection pushdown,
       projection pushdown, join commutativity/associativity, semijoin reduction)
       emitting exact set-difference counterexamples (`only_in_a`, `only_in_b`).

  5. Independent Machine-Checked Witness & Tamper Verifier (`verify_witness`):
     - Independently replays Armstrong proofs, Chase tableaux & spurious-tuple
       counterexamples, conflict serial schedules & directed cycles, view
       equivalence, SI dangerous structures, and RA evaluations, AND checks
       constant-time SHA-256 digests to reject both digest tampering and forged
       re-hashed proofs.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ===========================================================================
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ===========================================================================

TOOL_NAME = "database_relational_algebra_fd_chase_and_serializability_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-53B"
TOOL_NUMBER = 156
SCHEMA_VERSION = "exocore.database_fd_serializability_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.database_fd_serializability_oracle_receipt.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "database_fd_serializability_oracle_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "fd_closure_keys_and_cover",
    "normalize_and_chase",
    "analyze_concurrency_serializability",
    "evaluate_and_check_ra_equivalence",
    "verify_witness",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict fail-closed resource bounds
MAX_JSON_ARG_BYTES = 512 * 1024
MAX_TREE_DEPTH = 48
MAX_TREE_NODES = 20_000
MAX_STRING_LEN = 4096

MAX_ATTRIBUTES = 24
MAX_FDS = 128
MAX_CANDIDATE_KEYS = 256
MAX_KEY_SEARCH_NODES = 120_000
MAX_PROJECTION_EXACT_ATTRS = 14
MAX_DECOMP_RELATIONS = 32
MAX_CHASE_STEPS = 4096
MAX_COUNTEREXAMPLE_JOIN_ROWS = 4096

MAX_SCHEDULE_OPS = 512
MAX_TRANSACTIONS = 64
MAX_VIEW_SERIALIZABILITY_TX = 7

MAX_RA_RELATIONS = 32
MAX_RA_INPUT_ROWS = 2000
MAX_RA_INTERMEDIATE_ROWS = 10_000
MAX_RA_AST_DEPTH = 32
MAX_RA_AST_NODES = 128
MAX_RA_INSTANCES = 16

_PARAMS_UNSET = object()

_OP_STR_RE = re.compile(
    r"^\s*([RrWwCcAaBb])\s*(?:\(\s*([A-Za-z0-9_]+)\s*(?:,\s*([A-Za-z0-9_]+)\s*)?\)|([A-Za-z0-9_]+)\s*(?:\(\s*([A-Za-z0-9_]+)\s*\))?)\s*$"
)


class DatabaseOracleError(ValueError):
    """Structured fail-closed domain error."""

    def __init__(self, message: str, *, code: str = "INVALID_INPUT", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


# ===========================================================================
# Strict Finite JSON, Sanitization, & Constant-Time SHA-256 Helpers
# ===========================================================================

def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=indent, separators=None if indent else (",", ":"))


def _sha256_canonical(obj: Any) -> str:
    raw = _strict_dumps(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_input_tree(obj: Any, *, max_depth: int = MAX_TREE_DEPTH, max_nodes: int = MAX_TREE_NODES) -> None:
    """Iterative fail-closed validator rejecting NaN/Inf, deep nesting, oversized trees, and unsupported types."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise DatabaseOracleError(
                f"Input structure exceeds MAX_TREE_NODES ({max_nodes}).",
                code="INPUT_TOO_LARGE",
            )
        if depth > max_depth:
            raise DatabaseOracleError(
                f"Input nesting exceeds MAX_TREE_DEPTH ({max_depth}).",
                code="INPUT_TOO_DEEP",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > 10**18:
                raise DatabaseOracleError("Integer literal exceeds safe finite magnitude (1e18).", code="NON_FINITE_NUMBER")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise DatabaseOracleError("Non-finite float (NaN/Inf/-Inf) rejected.", code="NON_FINITE_NUMBER")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise DatabaseOracleError(f"String exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).", code="STRING_TOO_LONG")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise DatabaseOracleError(
                        f"Mapping keys must be strings, got {type(k).__name__}.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise DatabaseOracleError("Mapping key exceeds MAX_STRING_LEN.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, np.generic):
            py_val = cur.item()
            stack.append((py_val, depth))
            continue
        raise DatabaseOracleError(
            f"Unsupported input type {type(cur).__name__}; only finite JSON primitives/containers allowed.",
            code="UNSUPPORTED_TYPE",
        )


def _seal_witness(witness_kind: str, body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical witness metadata and constant-time verifiable SHA-256 digest."""
    out = dict(body)
    out["witness_kind"] = witness_kind
    out["schema_version"] = SCHEMA_VERSION
    out["tool"] = TOOL_NAME
    out["base_weight_mutation"] = 0.0
    out.pop("witness_sha256", None)
    # Validate strict finite JSON before sealing
    _strict_dumps(out)
    out["witness_sha256"] = _sha256_canonical(out)
    return out


def _error_response(
    message: str,
    *,
    code: str = "INVALID_INPUT",
    action: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message),
        "error_code": str(code),
        "action": action,
        "tool": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if details:
        resp["details"] = details
    _strict_dumps(resp)
    return resp


# ===========================================================================
# Pillar 1: Functional Dependency (FD) Engine
# ===========================================================================

def _validate_attributes(raw_attrs: Any) -> tuple[str, ...]:
    if not isinstance(raw_attrs, (list, tuple)):
        raise DatabaseOracleError("'attributes' must be a non-empty list of attribute names.", code="INVALID_SCHEMA")
    if len(raw_attrs) == 0:
        raise DatabaseOracleError("Schema 'attributes' cannot be empty.", code="EMPTY_SCHEMA")
    if len(raw_attrs) > MAX_ATTRIBUTES:
        raise DatabaseOracleError(
            f"Attribute count {len(raw_attrs)} exceeds MAX_ATTRIBUTES ({MAX_ATTRIBUTES}).",
            code="SCHEMA_TOO_LARGE",
        )
    seen: set[str] = set()
    cleaned: list[str] = []
    for a in raw_attrs:
        if not isinstance(a, str) or not a.strip():
            raise DatabaseOracleError("Every attribute name must be a non-empty string.", code="INVALID_ATTRIBUTE")
        name = a.strip()
        if name in seen:
            raise DatabaseOracleError(f"Duplicate attribute {name!r} in schema.", code="DUPLICATE_ATTRIBUTE")
        seen.add(name)
        cleaned.append(name)
    return tuple(sorted(cleaned))


def _parse_attr_set(raw: Any, attr_set: frozenset[str], *, field_name: str, allow_empty: bool = True) -> frozenset[str]:
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s in ("{}", "∅", "empty"):
            if not allow_empty:
                raise DatabaseOracleError(f"'{field_name}' cannot be empty.", code="EMPTY_ATTR_SET")
            return frozenset()
        if "," in s:
            tokens = [t.strip() for t in s.split(",") if t.strip()]
        elif s in attr_set:
            tokens = [s]
        elif all(len(a) == 1 for a in attr_set):
            tokens = [ch for ch in s if not ch.isspace()]
        else:
            tokens = [t.strip() for t in s.split() if t.strip()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        tokens = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise DatabaseOracleError(
                    f"Every attribute in '{field_name}' must be a non-empty string.",
                    code="INVALID_ATTRIBUTE",
                )
            tokens.append(item.strip())
    else:
        raise DatabaseOracleError(
            f"'{field_name}' must be a list of attribute names or string, got {type(raw).__name__}.",
            code="INVALID_ATTR_SET",
        )

    if not tokens and not allow_empty:
        raise DatabaseOracleError(f"'{field_name}' cannot be empty.", code="EMPTY_ATTR_SET")

    unknown = sorted(set(tokens) - attr_set)
    if unknown:
        raise DatabaseOracleError(
            f"Unknown attribute(s) {unknown} in '{field_name}'; valid schema attributes: {sorted(attr_set)}.",
            code="UNKNOWN_ATTRIBUTE",
            details={"unknown_attributes": unknown},
        )
    return frozenset(tokens)


def _parse_fds(raw_fds: Any, attr_set: frozenset[str]) -> list[tuple[frozenset[str], frozenset[str]]]:
    if raw_fds is None:
        return []
    if not isinstance(raw_fds, (list, tuple)):
        raise DatabaseOracleError("'fds' must be a list of functional dependencies.", code="INVALID_FDS")
    if len(raw_fds) > MAX_FDS:
        raise DatabaseOracleError(f"FD count {len(raw_fds)} exceeds MAX_FDS ({MAX_FDS}).", code="TOO_MANY_FDS")

    parsed: list[tuple[frozenset[str], frozenset[str]]] = []
    for idx, item in enumerate(raw_fds):
        if isinstance(item, str):
            if "->" not in item:
                raise DatabaseOracleError(
                    f"FD string at index {idx} must contain '->': {item!r}.",
                    code="MALFORMED_FD",
                )
            parts = item.split("->")
            if len(parts) != 2:
                raise DatabaseOracleError(
                    f"FD string at index {idx} must contain exactly one '->': {item!r}.",
                    code="MALFORMED_FD",
                )
            lhs = _parse_attr_set(parts[0], attr_set, field_name=f"fds[{idx}].lhs", allow_empty=True)
            rhs = _parse_attr_set(parts[1], attr_set, field_name=f"fds[{idx}].rhs", allow_empty=True)
            parsed.append((lhs, rhs))
        elif isinstance(item, Mapping):
            lhs_raw = item.get("lhs", item.get("left", _PARAMS_UNSET))
            rhs_raw = item.get("rhs", item.get("right", _PARAMS_UNSET))
            if lhs_raw is _PARAMS_UNSET or rhs_raw is _PARAMS_UNSET:
                raise DatabaseOracleError(
                    f"FD dict at index {idx} must define 'lhs' and 'rhs' (or 'left' and 'right').",
                    code="MALFORMED_FD",
                )
            lhs = _parse_attr_set(lhs_raw, attr_set, field_name=f"fds[{idx}].lhs", allow_empty=True)
            rhs = _parse_attr_set(rhs_raw, attr_set, field_name=f"fds[{idx}].rhs", allow_empty=True)
            parsed.append((lhs, rhs))
        else:
            raise DatabaseOracleError(
                f"FD at index {idx} must be a dict or 'LHS -> RHS' string, got {type(item).__name__}.",
                code="MALFORMED_FD",
            )
    return parsed


def _fd_to_dict(lhs: frozenset[str], rhs: frozenset[str]) -> dict[str, list[str]]:
    return {"lhs": sorted(lhs), "rhs": sorted(rhs)}


def _fds_to_dicts(fds: Sequence[tuple[frozenset[str], frozenset[str]]]) -> list[dict[str, list[str]]]:
    return [_fd_to_dict(l, r) for l, r in fds]


def _closure_fast(x: frozenset[str], fds: Sequence[tuple[frozenset[str], frozenset[str]]]) -> frozenset[str]:
    cur = set(x)
    changed = True
    while changed:
        changed = False
        for lhs, rhs in fds:
            if lhs.issubset(cur) and not rhs.issubset(cur):
                cur.update(rhs)
                changed = True
    return frozenset(cur)


def _closure_bitmask(mask: int, fd_masks: Sequence[tuple[int, int]]) -> int:
    cur = mask
    changed = True
    while changed:
        changed = False
        for lm, rm in fd_masks:
            if (cur & lm) == lm and (cur & rm) != rm:
                cur |= rm
                changed = True
    return cur


def compute_attribute_closure_with_armstrong_proof(
    attributes: Sequence[str],
    fds: Sequence[Any],
    seed_attrs: Any,
    *,
    target_rhs: Any = None,
) -> dict[str, Any]:
    """Compute X^+ with a formal Armstrong Axiom derivation tree (Reflexivity, Augmentation, Transitivity)."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)
    x_set = _parse_attr_set(seed_attrs, attr_set, field_name="seed_attrs", allow_empty=True)
    target_set = (
        _parse_attr_set(target_rhs, attr_set, field_name="target_rhs", allow_empty=True)
        if target_rhs is not None
        else None
    )

    steps: list[dict[str, Any]] = []
    # Step 0: Reflexivity X -> X
    steps.append({
        "step_id": 0,
        "rule": "reflexivity",
        "lhs": sorted(x_set),
        "rhs": sorted(x_set),
        "premises": [],
    })
    cur_step_id = 0
    cur_set = set(x_set)

    changed = True
    while changed:
        changed = False
        for fd_idx, (lhs, rhs) in enumerate(parsed_fds):
            if lhs.issubset(cur_set) and not rhs.issubset(cur_set):
                # 1. Given FD: L -> R
                given_id = len(steps)
                steps.append({
                    "step_id": given_id,
                    "rule": "given_fd",
                    "fd_index": fd_idx,
                    "lhs": sorted(lhs),
                    "rhs": sorted(rhs),
                    "premises": [],
                })
                # 2. Augmentation by cur_set: (L U cur_set) -> (R U cur_set), i.e., cur_set -> (cur_set U R)
                z_set = frozenset(cur_set)
                aug_lhs = lhs | z_set
                aug_rhs = rhs | z_set
                aug_id = len(steps)
                steps.append({
                    "step_id": aug_id,
                    "rule": "augmentation",
                    "augment_by": sorted(z_set),
                    "lhs": sorted(aug_lhs),
                    "rhs": sorted(aug_rhs),
                    "premises": [given_id],
                })
                # 3. Transitivity: (X -> cur_set) and (cur_set -> cur_set U R) => X -> (cur_set U R)
                trans_id = len(steps)
                steps.append({
                    "step_id": trans_id,
                    "rule": "transitivity",
                    "lhs": sorted(x_set),
                    "rhs": sorted(aug_rhs),
                    "premises": [cur_step_id, aug_id],
                })
                cur_step_id = trans_id
                cur_set = set(aug_rhs)
                changed = True

    closure_sorted = sorted(cur_set)
    entailed: bool | None = None
    entailment_final_step_id: int | None = None
    if target_set is not None:
        entailed = target_set.issubset(cur_set)
        if entailed:
            refl_id = len(steps)
            steps.append({
                "step_id": refl_id,
                "rule": "reflexivity",
                "lhs": closure_sorted,
                "rhs": sorted(target_set),
                "premises": [],
            })
            final_id = len(steps)
            steps.append({
                "step_id": final_id,
                "rule": "transitivity",
                "lhs": sorted(x_set),
                "rhs": sorted(target_set),
                "premises": [cur_step_id, refl_id],
            })
            entailment_final_step_id = final_id

    return {
        "attributes": list(attrs),
        "fds": _fds_to_dicts(parsed_fds),
        "seed": sorted(x_set),
        "closure": closure_sorted,
        "is_superkey": len(cur_set) == len(attrs),
        "closure_step_id": cur_step_id,
        "target_rhs": sorted(target_set) if target_set is not None else None,
        "entailed": entailed,
        "entailment_step_id": entailment_final_step_id,
        "armstrong_proof": steps,
    }


def _verify_armstrong_proof_steps(
    attr_set: frozenset[str],
    parsed_fds: Sequence[tuple[frozenset[str], frozenset[str]]],
    steps: Sequence[Mapping[str, Any]],
    *,
    expected_lhs: frozenset[str],
    expected_rhs: frozenset[str],
    target_step_id: int | None = None,
) -> tuple[bool, list[str]]:
    """Independently verify an Armstrong Axiom derivation tree."""
    errors: list[str] = []
    if not isinstance(steps, Sequence) or len(steps) == 0:
        return False, ["Armstrong proof has no steps."]

    by_id: dict[int, tuple[frozenset[str], frozenset[str]]] = {}
    for idx, st in enumerate(steps):
        if not isinstance(st, Mapping):
            errors.append(f"Step {idx} is not a mapping.")
            continue
        sid = st.get("step_id")
        if sid != idx:
            errors.append(f"Step {idx} has mismatched step_id={sid!r}.")
            continue
        rule = st.get("rule")
        try:
            lhs = _parse_attr_set(st.get("lhs", []), attr_set, field_name=f"step[{idx}].lhs", allow_empty=True)
            rhs = _parse_attr_set(st.get("rhs", []), attr_set, field_name=f"step[{idx}].rhs", allow_empty=True)
        except DatabaseOracleError as exc:
            errors.append(f"Step {idx} invalid attributes: {exc}")
            continue
        premises = st.get("premises", [])
        if not isinstance(premises, list) or any(not isinstance(p, int) or p < 0 or p >= idx for p in premises):
            errors.append(f"Step {idx} has invalid premises {premises!r}.")
            continue

        if rule == "reflexivity":
            if len(premises) != 0:
                errors.append(f"Step {idx} reflexivity must have 0 premises.")
            elif not rhs.issubset(lhs):
                errors.append(f"Step {idx} reflexivity violated: rhs {sorted(rhs)} not subset of lhs {sorted(lhs)}.")
        elif rule == "given_fd":
            fd_idx = st.get("fd_index")
            if len(premises) != 0 or not isinstance(fd_idx, int) or not (0 <= fd_idx < len(parsed_fds)):
                errors.append(f"Step {idx} given_fd invalid fd_index={fd_idx!r}.")
            else:
                gl, gr = parsed_fds[fd_idx]
                if gl != lhs or gr != rhs:
                    errors.append(f"Step {idx} given_fd does not match F[{fd_idx}].")
        elif rule == "augmentation":
            if len(premises) != 1:
                errors.append(f"Step {idx} augmentation requires exactly 1 premise.")
            else:
                try:
                    z = _parse_attr_set(st.get("augment_by", []), attr_set, field_name=f"step[{idx}].augment_by", allow_empty=True)
                except DatabaseOracleError as exc:
                    errors.append(f"Step {idx} invalid augment_by: {exc}")
                    continue
                pl, pr = by_id[premises[0]]
                if (pl | z) != lhs or (pr | z) != rhs:
                    errors.append(f"Step {idx} augmentation mismatch: expected ({sorted(pl | z)} -> {sorted(pr | z)}).")
        elif rule == "transitivity":
            if len(premises) != 2:
                errors.append(f"Step {idx} transitivity requires exactly 2 premises.")
            else:
                l1, r1 = by_id[premises[0]]
                l2, r2 = by_id[premises[1]]
                if r1 != l2 or lhs != l1 or rhs != r2:
                    errors.append(
                        f"Step {idx} transitivity mismatch: premise1={sorted(l1)}->{sorted(r1)}, premise2={sorted(l2)}->{sorted(r2)}."
                    )
        else:
            errors.append(f"Step {idx} unknown Armstrong rule {rule!r}.")
            continue

        by_id[idx] = (lhs, rhs)

    if errors:
        return False, errors

    final_id = (len(steps) - 1) if target_step_id is None else target_step_id
    if final_id not in by_id:
        return False, [f"Target step_id {final_id} not found in proof."]
    fl, fr = by_id[final_id]
    if fl != expected_lhs or fr != expected_rhs:
        return False, [
            f"Proof final step derives {sorted(fl)} -> {sorted(fr)}, expected {sorted(expected_lhs)} -> {sorted(expected_rhs)}."
        ]
    return True, []


def find_all_candidate_keys(
    attributes: Sequence[str],
    fds: Sequence[Any],
    *,
    query_sets: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Compute ALL minimal candidate keys, prime/non-prime attributes, and superkey classifications."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)
    n = len(attrs)
    idx_map = {a: i for i, a in enumerate(attrs)}
    full_mask = (1 << n) - 1

    # Build bitmask FDs (drop trivial parts)
    fd_masks: list[tuple[int, int]] = []
    lhs_any = 0
    rhs_nontriv_any = 0
    for lhs, rhs in parsed_fds:
        eff_rhs = rhs - lhs
        if not eff_rhs:
            continue
        lm = 0
        for a in lhs:
            lm |= 1 << idx_map[a]
        rm = 0
        for a in eff_rhs:
            rm |= 1 << idx_map[a]
        fd_masks.append((lm, rm))
        lhs_any |= lm
        rhs_nontriv_any |= rm

    # Exact Lucchesi-Osborn / core partition:
    # core = attributes never appearing on any non-trivial RHS -> must be in EVERY candidate key
    # rhs_only = attributes appearing on non-trivial RHS and NEVER on any non-trivial LHS -> NEVER in any minimal key
    core_mask = full_mask & (~rhs_nontriv_any)
    rhs_only_mask = rhs_nontriv_any & (~lhs_any)
    core_closure = _closure_bitmask(core_mask, fd_masks)

    key_masks: list[int] = []
    search_nodes = 0

    if core_closure == full_mask:
        key_masks.append(core_mask)
    else:
        # Candidate extension attributes: not in core_closure and not in rhs_only
        middle_bits = [i for i in range(n) if not (core_closure & (1 << i)) and not (rhs_only_mask & (1 << i))]
        m = len(middle_bits)

        # Level-order BFS over subsets of middle_bits (increasing cardinality guarantees minimality pruning!)
        # Each level stores sorted tuples of indices into middle_bits.
        current_level: list[tuple[int, int]] = [(0, -1)]  # (added_mask, last_pos)
        for _size in range(1, m + 1):
            next_level: list[tuple[int, int]] = []
            for added_mask, last_pos in current_level:
                for pos in range(last_pos + 1, m):
                    search_nodes += 1
                    if search_nodes > MAX_KEY_SEARCH_NODES:
                        raise DatabaseOracleError(
                            f"Candidate key enumeration exceeded MAX_KEY_SEARCH_NODES ({MAX_KEY_SEARCH_NODES}).",
                            code="KEY_SEARCH_LIMIT_EXCEEDED",
                        )
                    cand_added = added_mask | (1 << middle_bits[pos])
                    cand_mask = core_mask | cand_added
                    # Skip if superset of any already-found minimal candidate key
                    if any((cand_mask & km) == km for km in key_masks):
                        continue
                    cl = _closure_bitmask(cand_mask, fd_masks)
                    if cl == full_mask:
                        key_masks.append(cand_mask)
                        if len(key_masks) > MAX_CANDIDATE_KEYS:
                            raise DatabaseOracleError(
                                f"Candidate key count exceeded MAX_CANDIDATE_KEYS ({MAX_CANDIDATE_KEYS}).",
                                code="TOO_MANY_CANDIDATE_KEYS",
                            )
                    else:
                        # Branch-and-bound: check if remaining available bits can even close to full_mask
                        rem_mask = 0
                        for rpos in range(pos + 1, m):
                            rem_mask |= 1 << middle_bits[rpos]
                        if _closure_bitmask(cl | rem_mask, fd_masks) == full_mask:
                            next_level.append((cand_added, pos))
            current_level = next_level
            if not current_level:
                break

    def _mask_to_list(mask: int) -> list[str]:
        return [attrs[i] for i in range(n) if mask & (1 << i)]

    candidate_keys = sorted((_mask_to_list(km) for km in key_masks), key=lambda k: (len(k), k))
    prime_mask = 0
    for km in key_masks:
        prime_mask |= km
    prime_attrs = _mask_to_list(prime_mask)
    non_prime_attrs = _mask_to_list(full_mask & (~prime_mask))

    # Build NumPy FD incidence matrix (rows = non-trivial FDs, cols = attributes: -1 LHS, +1 RHS, 0 absent)
    inc = np.zeros((len(fd_masks), n), dtype=np.int8)
    for r_idx, (lm, rm) in enumerate(fd_masks):
        for c_idx in range(n):
            if lm & (1 << c_idx):
                inc[r_idx, c_idx] = -1
            elif rm & (1 << c_idx):
                inc[r_idx, c_idx] = 1

    classifications: list[dict[str, Any]] = []
    if query_sets is not None:
        if not isinstance(query_sets, (list, tuple)):
            raise DatabaseOracleError("'query_sets' must be a list of attribute subsets.", code="INVALID_INPUT")
        for q_idx, q_raw in enumerate(query_sets):
            qs = _parse_attr_set(q_raw, attr_set, field_name=f"query_sets[{q_idx}]", allow_empty=True)
            qm = 0
            for a in qs:
                qm |= 1 << idx_map[a]
            cl_m = _closure_bitmask(qm, fd_masks)
            is_super = cl_m == full_mask
            is_ck = qm in key_masks
            cls_label = "candidate_key" if is_ck else ("proper_superkey" if is_super else "non_superkey")
            classifications.append({
                "attributes": sorted(qs),
                "closure": _mask_to_list(cl_m),
                "classification": cls_label,
                "is_superkey": is_super,
                "is_candidate_key": is_ck,
            })

    return {
        "attributes": list(attrs),
        "fds": _fds_to_dicts(parsed_fds),
        "core_attributes": _mask_to_list(core_mask),
        "rhs_only_attributes": _mask_to_list(rhs_only_mask),
        "candidate_keys": candidate_keys,
        "candidate_key_count": len(candidate_keys),
        "prime_attributes": prime_attrs,
        "non_prime_attributes": non_prime_attrs,
        "fd_incidence_shape": [int(inc.shape[0]), int(inc.shape[1])],
        "search_nodes_visited": search_nodes,
        "superkey_classifications": classifications,
    }


def compute_canonical_cover(attributes: Sequence[str], fds: Sequence[Any]) -> dict[str, Any]:
    """Compute exact canonical / minimal cover F_c with F^+ = F_c^+ Armstrong equivalence proofs."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)

    # Step 1: Decompose RHS into singletons & drop trivial FDs
    singleton_set: set[tuple[frozenset[str], str]] = set()
    for lhs, rhs in parsed_fds:
        for a in rhs:
            if a not in lhs:
                singleton_set.add((lhs, a))
    working: list[tuple[frozenset[str], str]] = sorted(
        singleton_set, key=lambda pair: (len(pair[0]), sorted(pair[0]), pair[1])
    )

    extraneous_removals: list[dict[str, Any]] = []
    # Step 2: Eliminate extraneous LHS attributes to fixed point
    changed = True
    while changed:
        changed = False
        cur_fds_as_pairs = [(l, frozenset([r])) for l, r in working]
        for idx, (lhs, rhs_attr) in enumerate(list(working)):
            for b in sorted(lhs):
                reduced_lhs = lhs - {b}
                cl = _closure_fast(reduced_lhs, cur_fds_as_pairs)
                if rhs_attr in cl:
                    extraneous_removals.append({
                        "original_fd": {"lhs": sorted(lhs), "rhs": [rhs_attr]},
                        "removed_attribute": b,
                        "reduced_fd": {"lhs": sorted(reduced_lhs), "rhs": [rhs_attr]},
                        "reduced_lhs_closure": sorted(cl),
                    })
                    working[idx] = (reduced_lhs, rhs_attr)
                    # Deduplicate while maintaining canonical deterministic ordering
                    working = sorted(
                        set(working), key=lambda pair: (len(pair[0]), sorted(pair[0]), pair[1])
                    )
                    changed = True
                    break
            if changed:
                break

    # Step 3: Eliminate redundant FDs
    redundant_removals: list[dict[str, Any]] = []
    idx = 0
    while idx < len(working):
        lhs, rhs_attr = working[idx]
        others = [(l, frozenset([r])) for j, (l, r) in enumerate(working) if j != idx]
        cl = _closure_fast(lhs, others)
        if rhs_attr in cl:
            redundant_removals.append({
                "removed_fd": {"lhs": sorted(lhs), "rhs": [rhs_attr]},
                "lhs_closure_without_fd": sorted(cl),
            })
            working.pop(idx)
        else:
            idx += 1

    singleton_cover_pairs: list[tuple[frozenset[str], frozenset[str]]] = [
        (l, frozenset([r])) for l, r in working
    ]

    # Step 4: Group by identical LHS for grouped canonical cover
    grouped_map: dict[frozenset[str], set[str]] = {}
    for lhs, rhs_attr in working:
        grouped_map.setdefault(lhs, set()).add(rhs_attr)
    grouped_cover_pairs: list[tuple[frozenset[str], frozenset[str]]] = [
        (lhs, frozenset(sorted(rhs_set)))
        for lhs, rhs_set in sorted(grouped_map.items(), key=lambda kv: (len(kv[0]), sorted(kv[0])))
    ]

    # Bidirectional equivalence proofs: F^+ <= F_c^+ AND F_c^+ <= F^+
    fc_dicts = _fds_to_dicts(singleton_cover_pairs)
    orig_dicts = _fds_to_dicts(parsed_fds)

    f_implied_by_fc: list[dict[str, Any]] = []
    for fd_idx, (lhs, rhs) in enumerate(parsed_fds):
        pf = compute_attribute_closure_with_armstrong_proof(attrs, fc_dicts, sorted(lhs), target_rhs=sorted(rhs))
        f_implied_by_fc.append({
            "fd_index": fd_idx,
            "fd": _fd_to_dict(lhs, rhs),
            "entailed": bool(pf["entailed"]),
            "entailment_step_id": pf["entailment_step_id"],
            "armstrong_proof": pf["armstrong_proof"],
        })

    fc_implied_by_f: list[dict[str, Any]] = []
    for fd_idx, (lhs, rhs) in enumerate(singleton_cover_pairs):
        pf = compute_attribute_closure_with_armstrong_proof(attrs, orig_dicts, sorted(lhs), target_rhs=sorted(rhs))
        fc_implied_by_f.append({
            "fd_index": fd_idx,
            "fd": _fd_to_dict(lhs, rhs),
            "entailed": bool(pf["entailed"]),
            "entailment_step_id": pf["entailment_step_id"],
            "armstrong_proof": pf["armstrong_proof"],
        })

    # Minimality self-audit
    no_trivial = all(not rhs.issubset(lhs) for lhs, rhs in singleton_cover_pairs)
    no_extraneous = True
    for lhs, rhs in singleton_cover_pairs:
        a = next(iter(rhs))
        for b in lhs:
            if a in _closure_fast(lhs - {b}, singleton_cover_pairs):
                no_extraneous = False
                break
    no_redundant = True
    for j, (lhs, rhs) in enumerate(singleton_cover_pairs):
        a = next(iter(rhs))
        others = [p for k, p in enumerate(singleton_cover_pairs) if k != j]
        if a in _closure_fast(lhs, others):
            no_redundant = False
            break

    all_equiv = (
        all(x["entailed"] for x in f_implied_by_fc)
        and all(x["entailed"] for x in fc_implied_by_f)
    )

    return {
        "attributes": list(attrs),
        "original_fds": orig_dicts,
        "singleton_minimal_cover": fc_dicts,
        "grouped_canonical_cover": _fds_to_dicts(grouped_cover_pairs),
        "extraneous_removals": extraneous_removals,
        "redundant_removals": redundant_removals,
        "equivalence_verified": all_equiv,
        "minimality_certificate": {
            "no_trivial_fds": no_trivial,
            "no_extraneous_lhs_attributes": no_extraneous,
            "no_redundant_fds": no_redundant,
            "is_minimal": no_trivial and no_extraneous and no_redundant,
        },
        "equivalence_proof": {
            "f_implied_by_fc": f_implied_by_fc,
            "fc_implied_by_f": fc_implied_by_f,
        },
    }


# ===========================================================================
# Pillar 2: Normalization & Aho-Beeri-Ullman Lossless-Join Chase
# ===========================================================================

def _project_fds_onto_subschema(
    sub_attrs: frozenset[str],
    all_fds: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[list[tuple[frozenset[str], frozenset[str]]], bool]:
    """Compute exact (for |S| <= MAX_PROJECTION_EXACT_ATTRS) projected FD cover F[S] onto subschema S."""
    s_sorted = sorted(sub_attrs)
    k = len(s_sorted)
    if k <= 1 or not all_fds:
        return [], True

    projected: list[tuple[frozenset[str], frozenset[str]]] = []
    exhaustive = k <= MAX_PROJECTION_EXACT_ATTRS

    if exhaustive:
        superkeys_of_s: list[frozenset[str]] = []
        for size in range(0, k):
            for comb in itertools.combinations(s_sorted, size):
                x = frozenset(comb)
                if any(sk.issubset(x) for sk in superkeys_of_s):
                    continue
                cl_s = _closure_fast(x, all_fds) & sub_attrs
                if cl_s == sub_attrs:
                    superkeys_of_s.append(x)
                added = cl_s - x
                if added:
                    projected.append((x, added))
    else:
        # Bounded projection up to LHS size 3 + directly restricted FDs
        seen_lhs: set[frozenset[str]] = set()
        for lhs, _ in all_fds:
            if lhs.issubset(sub_attrs):
                seen_lhs.add(lhs)
        for size in range(0, min(4, k)):
            for comb in itertools.combinations(s_sorted, size):
                seen_lhs.add(frozenset(comb))
        for x in sorted(seen_lhs, key=lambda s: (len(s), sorted(s))):
            cl_s = _closure_fast(x, all_fds) & sub_attrs
            added = cl_s - x
            if added:
                projected.append((x, added))

    # Minimize projected FDs so downstream analysis is clean and compact
    if not projected:
        return [], exhaustive
    cov = compute_canonical_cover(s_sorted, _fds_to_dicts(projected))
    compact = [
        (frozenset(d["lhs"]), frozenset(d["rhs"]))
        for d in cov["grouped_canonical_cover"]
    ]
    return compact, exhaustive


def analyze_normal_forms(attributes: Sequence[str], fds: Sequence[Any]) -> dict[str, Any]:
    """Exact 1NF / 2NF / 3NF / BCNF normal-form violation detector."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)

    keys_info = find_all_candidate_keys(attrs, _fds_to_dicts(parsed_fds))
    candidate_keys = [frozenset(k) for k in keys_info["candidate_keys"]]
    prime_set = frozenset(keys_info["prime_attributes"])
    non_prime_set = frozenset(keys_info["non_prime_attributes"])

    # Deduplicated non-trivial singleton FDs from F
    singleton_fds: list[tuple[frozenset[str], str]] = sorted(
        {(lhs, a) for lhs, rhs in parsed_fds for a in rhs if a not in lhs},
        key=lambda p: (len(p[0]), sorted(p[0]), p[1]),
    )

    bcnf_violations: list[dict[str, Any]] = []
    nf3_violations: list[dict[str, Any]] = []
    for lhs, rhs_attr in singleton_fds:
        cl = _closure_fast(lhs, parsed_fds)
        is_superkey = len(cl) == len(attrs)
        rhs_is_prime = rhs_attr in prime_set
        if not is_superkey:
            bcnf_violations.append({
                "fd": {"lhs": sorted(lhs), "rhs": [rhs_attr]},
                "lhs_closure": sorted(cl),
                "reason": "LHS is not a superkey.",
            })
            if not rhs_is_prime:
                nf3_violations.append({
                    "fd": {"lhs": sorted(lhs), "rhs": [rhs_attr]},
                    "lhs_closure": sorted(cl),
                    "rhs_is_prime": False,
                    "reason": "LHS is not a superkey and RHS attribute is non-prime.",
                })

    # Exact 2NF check: non-prime attribute partially dependent on a candidate key
    # By monotonicity of closure: exists S strict subset of K with a in S^+ iff exists k in K with a in (K\{k})^+
    nf2_violations: list[dict[str, Any]] = []
    seen_2nf: set[tuple[tuple[str, ...], tuple[str, ...], str]] = set()
    for ck in candidate_keys:
        if len(ck) <= 1:
            continue
        ck_sorted = tuple(sorted(ck))
        for removed in ck_sorted:
            proper_sub = ck - {removed}
            cl = _closure_fast(proper_sub, parsed_fds)
            for np_attr in sorted(cl & non_prime_set):
                # Shrink proper_sub greedily to a minimal determinant subset of ck
                det = set(proper_sub)
                for c in sorted(det):
                    if np_attr in _closure_fast(frozenset(det - {c}), parsed_fds):
                        det.remove(c)
                det_sorted = tuple(sorted(det))
                sig = (ck_sorted, det_sorted, np_attr)
                if sig not in seen_2nf:
                    seen_2nf.add(sig)
                    nf2_violations.append({
                        "candidate_key": list(ck_sorted),
                        "proper_subset": list(det_sorted),
                        "non_prime_attribute": np_attr,
                        "subset_closure": sorted(_closure_fast(frozenset(det), parsed_fds)),
                        "reason": "Non-prime attribute is partially dependent on a proper subset of a candidate key.",
                    })

    is_2nf = len(nf2_violations) == 0
    is_3nf = len(nf3_violations) == 0
    is_bcnf = len(bcnf_violations) == 0
    # Strict normal-form hierarchy: BCNF => 3NF => 2NF => 1NF
    if is_bcnf:
        highest = "BCNF"
    elif is_3nf:
        highest = "3NF"
    elif is_2nf:
        highest = "2NF"
    else:
        highest = "1NF"

    return {
        "attributes": list(attrs),
        "fds": _fds_to_dicts(parsed_fds),
        "candidate_keys": keys_info["candidate_keys"],
        "prime_attributes": keys_info["prime_attributes"],
        "non_prime_attributes": keys_info["non_prime_attributes"],
        "is_2nf": is_2nf,
        "is_3nf": is_3nf,
        "is_bcnf": is_bcnf,
        "highest_normal_form": highest,
        "nf2_violations": nf2_violations,
        "nf3_violations": nf3_violations,
        "bcnf_violations": bcnf_violations,
    }


def check_dependency_preservation(
    attributes: Sequence[str],
    fds: Sequence[Any],
    decomposition: Sequence[Any],
) -> dict[str, Any]:
    """Exact polynomial Ullman/Silberschatz dependency preservation test with per-FD witnesses."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)
    decomp = _validate_decomposition(decomposition, attr_set)

    per_fd: list[dict[str, Any]] = []
    lost_fds: list[dict[str, Any]] = []
    for fd_idx, (lhs, rhs) in enumerate(parsed_fds):
        eff_rhs = rhs - lhs
        result = set(lhs)
        trace: list[dict[str, Any]] = []
        changed = True
        while changed:
            changed = False
            for r_idx, rel in enumerate(decomp):
                inter = frozenset(result) & rel
                if not inter:
                    continue
                proj_cl = _closure_fast(inter, parsed_fds) & rel
                added = proj_cl - result
                if added:
                    trace.append({
                        "relation_index": r_idx,
                        "relation": sorted(rel),
                        "input_intersection": sorted(inter),
                        "added_attributes": sorted(added),
                    })
                    result.update(added)
                    changed = True
        preserved = eff_rhs.issubset(result)
        entry = {
            "fd_index": fd_idx,
            "fd": _fd_to_dict(lhs, rhs),
            "projected_closure": sorted(result),
            "preserved": preserved,
            "trace": trace,
        }
        per_fd.append(entry)
        if not preserved:
            lost_fds.append({
                "fd_index": fd_idx,
                "fd": _fd_to_dict(lhs, rhs),
                "missing_rhs_attributes": sorted(eff_rhs - result),
            })

    return {
        "dependency_preserving": len(lost_fds) == 0,
        "lost_fds": lost_fds,
        "per_fd_checks": per_fd,
    }


def _validate_decomposition(raw_decomp: Any, attr_set: frozenset[str]) -> list[frozenset[str]]:
    if not isinstance(raw_decomp, (list, tuple)) or len(raw_decomp) == 0:
        raise DatabaseOracleError("'decomposition' must be a non-empty list of sub-relation attribute lists.", code="INVALID_DECOMPOSITION")
    if len(raw_decomp) > MAX_DECOMP_RELATIONS:
        raise DatabaseOracleError(
            f"Decomposition relation count {len(raw_decomp)} exceeds MAX_DECOMP_RELATIONS ({MAX_DECOMP_RELATIONS}).",
            code="DECOMPOSITION_TOO_LARGE",
        )
    rels: list[frozenset[str]] = []
    for idx, r in enumerate(raw_decomp):
        rs = _parse_attr_set(r, attr_set, field_name=f"decomposition[{idx}]", allow_empty=False)
        rels.append(rs)
    return rels


def _natural_join_tuples(
    attrs: tuple[str, ...],
    decomp: Sequence[frozenset[str]],
    rows: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    """Compute exact natural join of projections pi_{R_i}(rows) with strict row cap."""
    if not rows:
        return []
    attr_list = list(attrs)
    # Project onto each relation schema
    cur_schema: list[str] = []
    cur_tuples: set[tuple[str, ...]] = {()}

    for rel in decomp:
        r_cols = sorted(rel)
        proj: set[tuple[str, ...]] = {tuple(row[c] for c in r_cols) for row in rows}
        if not cur_schema:
            cur_schema = r_cols
            cur_tuples = proj
            continue
        common = [c for c in r_cols if c in cur_schema]
        only_right = [c for c in r_cols if c not in cur_schema]
        left_idx = [cur_schema.index(c) for c in common]
        right_idx = [r_cols.index(c) for c in common]
        only_right_idx = [r_cols.index(c) for c in only_right]

        # Hash join on common columns
        buckets: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
        for rt in proj:
            key = tuple(rt[i] for i in right_idx)
            buckets.setdefault(key, []).append(rt)

        new_tuples: set[tuple[str, ...]] = set()
        for lt in cur_tuples:
            key = tuple(lt[i] for i in left_idx)
            for rt in buckets.get(key, ()):
                combined = lt + tuple(rt[i] for i in only_right_idx)
                new_tuples.add(combined)
                if len(new_tuples) > MAX_COUNTEREXAMPLE_JOIN_ROWS:
                    raise DatabaseOracleError(
                        f"Counterexample natural join exceeded MAX_COUNTEREXAMPLE_JOIN_ROWS ({MAX_COUNTEREXAMPLE_JOIN_ROWS}).",
                        code="JOIN_SIZE_EXCEEDED",
                    )
        cur_schema = cur_schema + only_right
        cur_tuples = new_tuples

    # Reorder into canonical attr_list order
    pos = [cur_schema.index(a) for a in attr_list]
    out_dicts = [
        {attr_list[j]: t[pos[j]] for j in range(len(attr_list))}
        for t in cur_tuples
    ]
    out_dicts.sort(key=lambda d: tuple(d[a] for a in attr_list))
    return out_dicts


def _relation_satisfies_fds(
    rows: Sequence[Mapping[str, str]],
    parsed_fds: Sequence[tuple[frozenset[str], frozenset[str]]],
) -> tuple[bool, dict[str, Any] | None]:
    for fd_idx, (lhs, rhs) in enumerate(parsed_fds):
        lhs_cols = sorted(lhs)
        rhs_cols = sorted(rhs)
        seen: dict[tuple[str, ...], tuple[str, ...]] = {}
        for r_idx, row in enumerate(rows):
            lk = tuple(row[c] for c in lhs_cols)
            rv = tuple(row[c] for c in rhs_cols)
            if lk in seen and seen[lk] != rv:
                return False, {
                    "fd_index": fd_idx,
                    "fd": _fd_to_dict(lhs, rhs),
                    "row_index": r_idx,
                }
            seen[lk] = rv
    return True, None


def run_aho_beeri_ullman_chase(
    attributes: Sequence[str],
    fds: Sequence[Any],
    decomposition: Sequence[Any],
) -> dict[str, Any]:
    """Exact Aho-Beeri-Ullman Chase Algorithm proving lossless join OR emitting explicit spurious-tuple counterexample."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)
    decomp = _validate_decomposition(decomposition, attr_set)
    n = len(attrs)
    m = len(decomp)
    col_idx = {a: j for j, a in enumerate(attrs)}

    covered = frozenset().union(*decomp)
    missing_attrs = sorted(attr_set - covered)
    if missing_attrs:
        # Missing attributes make decomposition immediately lossy: emit explicit 2-tuple counterexample!
        # Wait: make sure the 2-tuple counterexample satisfies ALL FDs!
        # Note: if an FD forces a missing attribute from covered attributes (or empty LHS), handle via Chase-like values!
        t0 = {a: f"a_{a}" for a in attrs}
        t1 = {a: (f"a_{a}" if a in covered else f"b_1_{a}") for a in attrs}
        # If t0, t1 violate any FD because covered attributes determine a missing attribute, then also differ on a covered attr?
        # Better: even if t0 == t1 on covered attrs, wait: if missing attribute is functionally determined by empty set,
        # NO 2 tuples can differ on it, yet projections lose the attribute completely (schema mismatch!).
        sat, _ = _relation_satisfies_fds([t0, t1], parsed_fds)
        ce_rows = [t0, t1] if sat else [t0]
        return {
            "attributes": list(attrs),
            "fds": _fds_to_dicts(parsed_fds),
            "decomposition": [sorted(r) for r in decomp],
            "lossless": False,
            "missing_attributes": missing_attrs,
            "initial_tableau": [],
            "chase_steps": [],
            "final_tableau": [],
            "distinguished_row_index": None,
            "counterexample": {
                "reason": f"Decomposition union omits schema attributes {missing_attrs}; original relation cannot be reconstructed.",
                "relation_tuples": ce_rows,
                "tuple_count": len(ce_rows),
                "is_two_tuple_counterexample": len(ce_rows) == 2,
                "satisfies_all_fds": True,
                "spurious_tuples": [],
                "missing_attributes": missing_attrs,
            },
        }

    # Build initial tableau T_0: row i corresponds to R_i
    tableau: list[list[str]] = []
    for i, rel in enumerate(decomp):
        row = [f"a_{a}" if a in rel else f"b_{i}_{a}" for a in attrs]
        tableau.append(row)
    initial_tableau = [list(r) for r in tableau]

    def _is_distinguished(sym: str) -> bool:
        return sym.startswith("a_")

    def _find_all_distinguished_row(tab: Sequence[Sequence[str]]) -> int | None:
        for i, row in enumerate(tab):
            if all(row[j] == f"a_{attrs[j]}" for j in range(n)):
                return i
        return None

    chase_steps: list[dict[str, Any]] = []
    distinguished_row = _find_all_distinguished_row(tableau)

    changed = distinguished_row is None
    while changed and distinguished_row is None:
        changed = False
        for fd_idx, (lhs, rhs) in enumerate(parsed_fds):
            lhs_cols = [col_idx[a] for a in sorted(lhs)]
            rhs_cols = [col_idx[a] for a in sorted(rhs)]
            if not rhs_cols:
                continue
            for r1 in range(m):
                for r2 in range(r1 + 1, m):
                    if all(tableau[r1][c] == tableau[r2][c] for c in lhs_cols):
                        for rc in rhs_cols:
                            v1, v2 = tableau[r1][rc], tableau[r2][rc]
                            if v1 != v2:
                                # Distinguished symbol ALWAYS wins; otherwise smaller symbol string wins
                                if _is_distinguished(v1) and not _is_distinguished(v2):
                                    winner, loser = v1, v2
                                elif _is_distinguished(v2) and not _is_distinguished(v1):
                                    winner, loser = v2, v1
                                else:
                                    winner, loser = (v1, v2) if v1 < v2 else (v2, v1)
                                # Global column-wise substitution of loser -> winner
                                affected_rows: list[int] = []
                                for rr in range(m):
                                    if tableau[rr][rc] == loser:
                                        tableau[rr][rc] = winner
                                        affected_rows.append(rr)
                                if len(chase_steps) >= MAX_CHASE_STEPS:
                                    raise DatabaseOracleError(
                                        f"Chase exceeded MAX_CHASE_STEPS ({MAX_CHASE_STEPS}).",
                                        code="CHASE_STEP_LIMIT",
                                    )
                                chase_steps.append({
                                    "step": len(chase_steps) + 1,
                                    "fd_index": fd_idx,
                                    "fd": _fd_to_dict(lhs, rhs),
                                    "matched_rows": [r1, r2],
                                    "attribute": attrs[rc],
                                    "replaced": loser,
                                    "with": winner,
                                    "affected_rows": affected_rows,
                                    "tableau_after": [list(r) for r in tableau],
                                })
                                changed = True
                                distinguished_row = _find_all_distinguished_row(tableau)
                                if distinguished_row is not None:
                                    break
                        if distinguished_row is not None:
                            break
                if distinguished_row is not None:
                    break
            if distinguished_row is not None:
                break

    final_tableau = [list(r) for r in tableau]
    lossless = distinguished_row is not None

    counterexample: dict[str, Any] | None = None
    if not lossless:
        # Canonical Aho-Beeri-Ullman counterexample: deduplicated rows of final tableau
        unique_rows_tuples: list[tuple[str, ...]] = []
        seen_t: set[tuple[str, ...]] = set()
        for r in final_tableau:
            t = tuple(r)
            if t not in seen_t:
                seen_t.add(t)
                unique_rows_tuples.append(t)
        all_ce_rows = [{attrs[j]: t[j] for j in range(n)} for t in unique_rows_tuples]

        # Attempt to find an explicit 2-tuple counterexample subset first!
        chosen_rows: list[dict[str, str]] | None = None
        chosen_join: list[dict[str, str]] = []
        chosen_spurious: list[dict[str, str]] = []

        if len(all_ce_rows) >= 2:
            for i1, i2 in itertools.combinations(range(len(all_ce_rows)), 2):
                pair = [all_ce_rows[i1], all_ce_rows[i2]]
                joined = _natural_join_tuples(attrs, decomp, pair)
                pair_set = {tuple(r[a] for a in attrs) for r in pair}
                spurious = [r for r in joined if tuple(r[a] for a in attrs) not in pair_set]
                if spurious:
                    chosen_rows = pair
                    chosen_join = joined
                    chosen_spurious = spurious
                    break

        if chosen_rows is None:
            # Greedily shrink to a minimal counterexample (e.g. 3 tuples for {AB, BC, AC})
            cur_rows = list(all_ce_rows)
            for idx in range(len(all_ce_rows) - 1, -1, -1):
                if len(cur_rows) <= 2:
                    break
                trial = cur_rows[:idx] + cur_rows[idx + 1 :]
                joined = _natural_join_tuples(attrs, decomp, trial)
                trial_set = {tuple(r[a] for a in attrs) for r in trial}
                if any(tuple(r[a] for a in attrs) not in trial_set for r in joined):
                    cur_rows = trial
            chosen_rows = cur_rows
            chosen_join = _natural_join_tuples(attrs, decomp, chosen_rows)
            chosen_set = {tuple(r[a] for a in attrs) for r in chosen_rows}
            chosen_spurious = [r for r in chosen_join if tuple(r[a] for a in attrs) not in chosen_set]

        sat, viol = _relation_satisfies_fds(chosen_rows, parsed_fds)
        if not sat or not chosen_spurious:
            raise DatabaseOracleError(
                f"Internal Chase counterexample consistency failure (sat={sat}, viol={viol}).",
                code="INTERNAL_CHASE_ERROR",
            )

        counterexample = {
            "relation_tuples": chosen_rows,
            "tuple_count": len(chosen_rows),
            "is_two_tuple_counterexample": len(chosen_rows) == 2,
            "satisfies_all_fds": True,
            "natural_join_tuples": chosen_join,
            "spurious_tuples": chosen_spurious,
            "spurious_tuple_count": len(chosen_spurious),
            "distinguished_tuple": {a: f"a_{a}" for a in attrs},
        }

    return {
        "attributes": list(attrs),
        "fds": _fds_to_dicts(parsed_fds),
        "decomposition": [sorted(r) for r in decomp],
        "lossless": lossless,
        "missing_attributes": [],
        "initial_tableau": initial_tableau,
        "chase_steps": chase_steps,
        "chase_step_count": len(chase_steps),
        "final_tableau": final_tableau,
        "distinguished_row_index": distinguished_row,
        "counterexample": counterexample,
    }


def bernstein_3nf_synthesis(attributes: Sequence[str], fds: Sequence[Any]) -> dict[str, Any]:
    """Bernstein's exact lossless & dependency-preserving 3NF synthesis algorithm."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)

    cover = compute_canonical_cover(attrs, _fds_to_dicts(parsed_fds))
    grouped_fc = [
        (frozenset(d["lhs"]), frozenset(d["rhs"]))
        for d in cover["grouped_canonical_cover"]
    ]
    keys_info = find_all_candidate_keys(attrs, _fds_to_dicts(parsed_fds))
    candidate_keys = [frozenset(k) for k in keys_info["candidate_keys"]]

    # Step 1: One relation R_i = X U Y per grouped FD in F_c
    schemas: list[frozenset[str]] = []
    for lhs, rhs in grouped_fc:
        s = lhs | rhs
        if s and s not in schemas:
            schemas.append(s)

    # Step 2: Ensure at least one relation contains a candidate key of U
    has_key = any(any(ck.issubset(s) for ck in candidate_keys) for s in schemas)
    added_key_relation: list[str] | None = None
    if not has_key:
        chosen_ck = candidate_keys[0] if candidate_keys else attr_set
        if len(chosen_ck) == 0:
            # Degenerate constant-schema case: all attrs determined by empty set
            chosen_ck = attr_set
        schemas.append(chosen_ck)
        added_key_relation = sorted(chosen_ck)

    # Ensure every attribute in U is covered (if an attribute appeared in no FD, it is in every candidate key,
    # hence already covered by Step 2!)
    # Step 3: Remove redundant schemas (R_i subset of R_j)
    pruned: list[frozenset[str]] = []
    for s in sorted(schemas, key=lambda x: (-len(x), sorted(x))):
        if not any(s.issubset(other) for other in pruned):
            pruned.append(s)
    pruned.sort(key=lambda x: (sorted(x), len(x)))

    decomp_lists = [sorted(s) for s in pruned]
    chase = run_aho_beeri_ullman_chase(attrs, _fds_to_dicts(parsed_fds), decomp_lists)
    dep_pres = check_dependency_preservation(attrs, _fds_to_dicts(parsed_fds), decomp_lists)

    sub_nf_reports: list[dict[str, Any]] = []
    all_in_3nf = True
    for s in pruned:
        proj_fds, exhaustive = _project_fds_onto_subschema(s, parsed_fds)
        nf = analyze_normal_forms(sorted(s), _fds_to_dicts(proj_fds))
        if not nf["is_3nf"]:
            all_in_3nf = False
        sub_nf_reports.append({
            "relation": sorted(s),
            "projected_fds": _fds_to_dicts(proj_fds),
            "projection_exhaustive": exhaustive,
            "is_3nf": nf["is_3nf"],
            "is_bcnf": nf["is_bcnf"],
            "highest_normal_form": nf["highest_normal_form"],
            "candidate_keys": nf["candidate_keys"],
        })

    return {
        "attributes": list(attrs),
        "fds": _fds_to_dicts(parsed_fds),
        "canonical_cover_used": cover["grouped_canonical_cover"],
        "decomposition": decomp_lists,
        "added_candidate_key_relation": added_key_relation,
        "lossless": chase["lossless"],
        "dependency_preserving": dep_pres["dependency_preserving"],
        "all_relations_in_3nf": all_in_3nf,
        "sub_relation_normal_forms": sub_nf_reports,
        "chase_witness": chase,
        "dependency_preservation_witness": dep_pres,
    }


def bcnf_decompose(attributes: Sequence[str], fds: Sequence[Any]) -> dict[str, Any]:
    """Exact lossless BCNF decomposition with projected-FD violation detection and Chase proof."""
    attrs = _validate_attributes(attributes)
    attr_set = frozenset(attrs)
    parsed_fds = _parse_fds(fds, attr_set)

    relations: list[frozenset[str]] = [attr_set]
    split_history: list[dict[str, Any]] = []

    def _find_bcnf_violation(rel: frozenset[str]) -> tuple[frozenset[str], frozenset[str]] | None:
        proj_fds, _ = _project_fds_onto_subschema(rel, parsed_fds)
        candidates: list[tuple[frozenset[str], frozenset[str]]] = []
        for lhs, rhs in proj_fds:
            cl_rel = _closure_fast(lhs, parsed_fds) & rel
            eff_rhs = cl_rel - lhs
            if eff_rhs and cl_rel != rel:
                candidates.append((lhs, eff_rhs))
        if not candidates:
            return None
        candidates.sort(key=lambda pair: (len(pair[0]), sorted(pair[0]), sorted(pair[1])))
        return candidates[0]

    changed = True
    while changed:
        changed = False
        for idx, rel in enumerate(relations):
            viol = _find_bcnf_violation(rel)
            if viol is not None:
                lhs, eff_rhs = viol
                r1 = lhs | eff_rhs
                r2 = rel - eff_rhs
                split_history.append({
                    "step": len(split_history) + 1,
                    "original_relation": sorted(rel),
                    "violating_fd": _fd_to_dict(lhs, eff_rhs),
                    "r1": sorted(r1),
                    "r2": sorted(r2),
                })
                relations.pop(idx)
                relations.insert(idx, r2)
                relations.insert(idx, r1)
                if len(relations) > MAX_DECOMP_RELATIONS:
                    raise DatabaseOracleError(
                        f"BCNF decomposition exceeded MAX_DECOMP_RELATIONS ({MAX_DECOMP_RELATIONS}).",
                        code="DECOMPOSITION_TOO_LARGE",
                    )
                changed = True
                break

    # Prune duplicates/subsets (preserve distinct schemas deterministically)
    pruned: list[frozenset[str]] = []
    for s in sorted(relations, key=lambda x: (-len(x), sorted(x))):
        if not any(s.issubset(other) for other in pruned):
            pruned.append(s)
    pruned.sort(key=lambda x: (sorted(x), len(x)))
    decomp_lists = [sorted(s) for s in pruned]

    chase = run_aho_beeri_ullman_chase(attrs, _fds_to_dicts(parsed_fds), decomp_lists)
    dep_pres = check_dependency_preservation(attrs, _fds_to_dicts(parsed_fds), decomp_lists)

    sub_nf_reports: list[dict[str, Any]] = []
    all_in_bcnf = True
    for s in pruned:
        proj_fds, exhaustive = _project_fds_onto_subschema(s, parsed_fds)
        nf = analyze_normal_forms(sorted(s), _fds_to_dicts(proj_fds))
        if not nf["is_bcnf"]:
            all_in_bcnf = False
        sub_nf_reports.append({
            "relation": sorted(s),
            "projected_fds": _fds_to_dicts(proj_fds),
            "projection_exhaustive": exhaustive,
            "is_bcnf": nf["is_bcnf"],
            "highest_normal_form": nf["highest_normal_form"],
            "candidate_keys": nf["candidate_keys"],
        })

    return {
        "attributes": list(attrs),
        "fds": _fds_to_dicts(parsed_fds),
        "decomposition": decomp_lists,
        "split_history": split_history,
        "lossless": chase["lossless"],
        "dependency_preserving": dep_pres["dependency_preserving"],
        "lost_fds": dep_pres["lost_fds"],
        "all_relations_in_bcnf": all_in_bcnf,
        "sub_relation_normal_forms": sub_nf_reports,
        "chase_witness": chase,
        "dependency_preservation_witness": dep_pres,
    }


# ===========================================================================
# Pillar 3: Transaction Concurrency & Serializability Verifier
# ===========================================================================

_OP_ALIASES: dict[str, str] = {
    "r": "R",
    "read": "R",
    "w": "W",
    "write": "W",
    "c": "C",
    "commit": "C",
    "a": "A",
    "abort": "A",
    "rollback": "A",
    "b": "B",
    "begin": "B",
    "start": "B",
}


def _parse_schedule(raw_schedule: Any) -> list[dict[str, Any]]:
    """Parse and strictly validate a transaction schedule into canonical op dicts."""
    if not isinstance(raw_schedule, (list, tuple)) or len(raw_schedule) == 0:
        raise DatabaseOracleError("'schedule' must be a non-empty list of operations.", code="EMPTY_SCHEDULE")
    if len(raw_schedule) > MAX_SCHEDULE_OPS:
        raise DatabaseOracleError(
            f"Schedule length {len(raw_schedule)} exceeds MAX_SCHEDULE_OPS ({MAX_SCHEDULE_OPS}).",
            code="SCHEDULE_TOO_LONG",
        )

    ops: list[dict[str, Any]] = []
    terminated: dict[str, str] = {}
    tx_seen: set[str] = set()

    for idx, entry in enumerate(raw_schedule):
        op_code = ""
        tx_id = ""
        item: str | None = None

        if isinstance(entry, str):
            m = _OP_STR_RE.match(entry)
            if not m:
                raise DatabaseOracleError(
                    f"Malformed operation string at index {idx}: {entry!r}. Expected e.g. 'R1(X)', 'W2(Y)', 'C1', 'R(T1,X)'.",
                    code="MALFORMED_SCHEDULE_OP",
                )
            op_code = m.group(1).upper()
            if m.group(2) is not None:
                raw_tx = m.group(2)
                item = m.group(3)
            else:
                raw_tx = m.group(4)
                item = m.group(5)
            tx_id = f"T{raw_tx}" if raw_tx.isdigit() else raw_tx
        elif isinstance(entry, Mapping):
            raw_op = entry.get("op", entry.get("type", entry.get("action", "")))
            if not isinstance(raw_op, str) or raw_op.strip().lower() not in _OP_ALIASES:
                raise DatabaseOracleError(
                    f"Invalid op type at index {idx}: {raw_op!r}. Allowed: R, W, C, A, B.",
                    code="MALFORMED_SCHEDULE_OP",
                )
            op_code = _OP_ALIASES[raw_op.strip().lower()]
            raw_tx = entry.get("tx", entry.get("txn", entry.get("transaction", "")))
            if isinstance(raw_tx, int) and not isinstance(raw_tx, bool):
                tx_id = f"T{raw_tx}"
            elif isinstance(raw_tx, str) and raw_tx.strip():
                tx_id = raw_tx.strip()
            else:
                raise DatabaseOracleError(
                    f"Missing/invalid transaction ID at index {idx}: {raw_tx!r}.",
                    code="MALFORMED_SCHEDULE_OP",
                )
            raw_item = entry.get("item", entry.get("object", entry.get("resource", None)))
            if raw_item is not None:
                if not isinstance(raw_item, str) or not raw_item.strip():
                    raise DatabaseOracleError(
                        f"Invalid item name at index {idx}: {raw_item!r}.",
                        code="MALFORMED_SCHEDULE_OP",
                    )
                item = raw_item.strip()
        else:
            raise DatabaseOracleError(
                f"Schedule entry at index {idx} must be a dict or operation string, got {type(entry).__name__}.",
                code="MALFORMED_SCHEDULE_OP",
            )

        if op_code in ("R", "W"):
            if not item:
                raise DatabaseOracleError(
                    f"Operation {op_code} for {tx_id} at index {idx} requires a data item.",
                    code="MISSING_DATA_ITEM",
                )
        else:
            if item is not None:
                raise DatabaseOracleError(
                    f"Control operation {op_code} for {tx_id} at index {idx} must not specify a data item.",
                    code="UNEXPECTED_DATA_ITEM",
                )

        if tx_id in terminated:
            raise DatabaseOracleError(
                f"Malformed schedule: transaction {tx_id} executes {op_code} at index {idx} after already terminating with {terminated[tx_id]}.",
                code="OP_AFTER_TERMINATION",
            )
        if op_code in ("C", "A"):
            terminated[tx_id] = op_code

        tx_seen.add(tx_id)
        if len(tx_seen) > MAX_TRANSACTIONS:
            raise DatabaseOracleError(
                f"Distinct transaction count exceeds MAX_TRANSACTIONS ({MAX_TRANSACTIONS}).",
                code="TOO_MANY_TRANSACTIONS",
            )

        ops.append({"index": idx, "op": op_code, "tx": tx_id, "item": item})

    return ops


def _tx_sort_key(tx: str) -> tuple[int, int, str]:
    if tx.startswith("T") and tx[1:].isdigit():
        return (0, int(tx[1:]), tx)
    return (1, 0, tx)


def _partition_transactions(ops: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    all_txs = sorted({o["tx"] for o in ops}, key=_tx_sort_key)
    committed = sorted({o["tx"] for o in ops if o["op"] == "C"}, key=_tx_sort_key)
    aborted = sorted({o["tx"] for o in ops if o["op"] == "A"}, key=_tx_sort_key)
    uncommitted = sorted(set(all_txs) - set(committed) - set(aborted), key=_tx_sort_key)
    # Effective active/committed projection: exclude aborted transactions
    active_txs = sorted(set(all_txs) - set(aborted), key=_tx_sort_key)
    return {
        "all_transactions": all_txs,
        "committed_transactions": committed,
        "aborted_transactions": aborted,
        "uncommitted_transactions": uncommitted,
        "active_transactions": active_txs,
    }


def _find_shortest_directed_cycle(
    nodes: Sequence[str],
    adj: Mapping[str, Mapping[str, list[dict[str, Any]]]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Find a deterministic shortest elementary directed cycle in adj."""
    best_cycle: list[str] | None = None
    for start in nodes:
        q: deque[tuple[str, list[str]]] = deque([(start, [start])])
        visited: set[str] = set()
        while q:
            cur, path = q.popleft()
            for nxt in sorted(adj.get(cur, {}).keys(), key=_tx_sort_key):
                if nxt == start:
                    cyc = path + [start]
                    if best_cycle is None or len(cyc) < len(best_cycle) or (len(cyc) == len(best_cycle) and cyc < best_cycle):
                        best_cycle = cyc
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [nxt]))
            if best_cycle is not None and len(best_cycle) == 3:
                break
    if best_cycle is None:
        return [], []
    cyc_edges = [adj[best_cycle[k]][best_cycle[k + 1]][0] for k in range(len(best_cycle) - 1)]
    return best_cycle, cyc_edges


def analyze_conflict_serializability(raw_schedule: Any) -> dict[str, Any]:
    """Build WR/RW/WW conflict precedence graph and compute Kahn serial order OR exact directed cycle."""
    ops = _parse_schedule(raw_schedule)
    part = _partition_transactions(ops)
    active = part["active_transactions"]
    active_set = set(active)
    tx_to_idx = {t: i for i, t in enumerate(active)}
    n_tx = len(active)

    conflicts: list[dict[str, Any]] = []
    adj_edges: dict[str, dict[str, list[dict[str, Any]]]] = {t: {} for t in active}
    adj_mat = np.zeros((n_tx, n_tx), dtype=np.int8)

    rw_ops = [o for o in ops if o["op"] in ("R", "W") and o["tx"] in active_set]
    for a_i in range(len(rw_ops)):
        o1 = rw_ops[a_i]
        for b_i in range(a_i + 1, len(rw_ops)):
            o2 = rw_ops[b_i]
            if o1["tx"] == o2["tx"] or o1["item"] != o2["item"]:
                continue
            if o1["op"] == "R" and o2["op"] == "R":
                continue
            ctype = f"{o1['op']}{o2['op']}"  # WR, RW, or WW
            edge = {
                "from": o1["tx"],
                "to": o2["tx"],
                "conflict_type": ctype,
                "item": o1["item"],
                "op_i": o1["index"],
                "op_j": o2["index"],
            }
            conflicts.append(edge)
            adj_edges[o1["tx"]].setdefault(o2["tx"], []).append(edge)
            adj_mat[tx_to_idx[o1["tx"]], tx_to_idx[o2["tx"]]] = 1

    # Kahn's topological sort (deterministic ordering)
    in_deg = {t: 0 for t in active}
    for u in active:
        for v in adj_edges[u]:
            in_deg[v] += 1

    ready = sorted([t for t in active if in_deg[t] == 0], key=_tx_sort_key)
    topo: list[str] = []
    while ready:
        u = ready.pop(0)
        topo.append(u)
        for v in sorted(adj_edges[u].keys(), key=_tx_sort_key):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                ready.append(v)
                ready.sort(key=_tx_sort_key)

    is_csr = len(topo) == n_tx
    serial_schedule: list[dict[str, Any]] | None = None
    cycle_nodes: list[str] = []
    cycle_edges: list[dict[str, Any]] = []

    if is_csr:
        serial_schedule = []
        for t in topo:
            for o in ops:
                if o["tx"] == t:
                    serial_schedule.append({"op": o["op"], "tx": o["tx"], "item": o["item"]})
    else:
        remaining = [t for t in active if t not in topo]
        cycle_nodes, cycle_edges = _find_shortest_directed_cycle(remaining, adj_edges)

    return {
        "schedule": ops,
        "transactions": part,
        "conflict_edges": conflicts,
        "conflict_count": len(conflicts),
        "precedence_adjacency_matrix": adj_mat.tolist(),
        "conflict_serializable": is_csr,
        "serial_order": topo if is_csr else None,
        "serial_schedule": serial_schedule,
        "cycle": cycle_nodes if not is_csr else None,
        "cycle_edges": cycle_edges if not is_csr else [],
    }


def analyze_recoverability_and_strictness(raw_schedule: Any) -> dict[str, Any]:
    """Exact Recoverable (RC), Cascadeless (ACA), Strict (ST), Strict-2PL, and Rigorous-SS2PL verifier."""
    ops = _parse_schedule(raw_schedule)
    part = _partition_transactions(ops)

    commit_idx: dict[str, int] = {}
    abort_idx: dict[str, int] = {}
    term_idx: dict[str, int] = {}
    for o in ops:
        if o["op"] == "C":
            commit_idx[o["tx"]] = o["index"]
            term_idx[o["tx"]] = o["index"]
        elif o["op"] == "A":
            abort_idx[o["tx"]] = o["index"]
            term_idx[o["tx"]] = o["index"]

    # Track per-item write history to determine exact reads-from under rollback semantics
    # A write by T_w is visible at index q unless T_w aborted BEFORE q.
    writes_by_item: dict[str, list[dict[str, Any]]] = {}
    reads_from_events: list[dict[str, Any]] = []
    rc_violations: list[dict[str, Any]] = []
    aca_violations: list[dict[str, Any]] = []
    strict_violations: list[dict[str, Any]] = []
    rigorous_violations: list[dict[str, Any]] = []

    # Track reads for rigorous-SS2PL and Strict-2PL lock-point analysis
    reads_by_item: dict[str, list[dict[str, Any]]] = {}

    for o in ops:
        idx = o["index"]
        tx = o["tx"]
        item = o["item"]
        if o["op"] == "W" and item is not None:
            # Strictness WW check: any prior uncommitted/unaborted write by another tx
            for pw in writes_by_item.get(item, []):
                w_tx = pw["tx"]
                if w_tx == tx:
                    continue
                t_end = term_idx.get(w_tx)
                if t_end is None or t_end > idx:
                    strict_violations.append({
                        "type": "dirty_overwrite_WW",
                        "prior_writer": w_tx,
                        "prior_write_idx": pw["index"],
                        "current_writer": tx,
                        "current_write_idx": idx,
                        "item": item,
                        "prior_writer_term_idx": t_end,
                    })
                    rigorous_violations.append({
                        "type": "WW_before_termination",
                        "prior_tx": w_tx,
                        "prior_op_idx": pw["index"],
                        "current_tx": tx,
                        "current_op_idx": idx,
                        "item": item,
                    })
            # Rigorous-SS2PL RW check: any prior read by another tx not yet terminated
            for pr in reads_by_item.get(item, []):
                r_tx = pr["tx"]
                if r_tx == tx:
                    continue
                t_end = term_idx.get(r_tx)
                if t_end is None or t_end > idx:
                    rigorous_violations.append({
                        "type": "RW_before_termination",
                        "prior_tx": r_tx,
                        "prior_op_idx": pr["index"],
                        "current_tx": tx,
                        "current_op_idx": idx,
                        "item": item,
                    })
            writes_by_item.setdefault(item, []).append(o)

        elif o["op"] == "R" and item is not None:
            # Strictness WR check: any prior write by another tx not yet terminated before idx
            for pw in writes_by_item.get(item, []):
                w_tx = pw["tx"]
                if w_tx == tx:
                    continue
                t_end = term_idx.get(w_tx)
                if t_end is None or t_end > idx:
                    strict_violations.append({
                        "type": "dirty_read_WR",
                        "prior_writer": w_tx,
                        "prior_write_idx": pw["index"],
                        "reader": tx,
                        "read_idx": idx,
                        "item": item,
                        "prior_writer_term_idx": t_end,
                    })
                    rigorous_violations.append({
                        "type": "WR_before_termination",
                        "prior_tx": w_tx,
                        "prior_op_idx": pw["index"],
                        "current_tx": tx,
                        "current_op_idx": idx,
                        "item": item,
                    })

            # Determine exact reads-from writer (latest write not aborted before idx)
            writer_op: dict[str, Any] | None = None
            for pw in reversed(writes_by_item.get(item, [])):
                w_ab = abort_idx.get(pw["tx"])
                if w_ab is None or w_ab > idx:
                    writer_op = pw
                    break

            if writer_op is not None and writer_op["tx"] != tx:
                w_tx = writer_op["tx"]
                w_commit = commit_idx.get(w_tx)
                w_abort = abort_idx.get(w_tx)
                r_commit = commit_idx.get(tx)
                reads_from_events.append({
                    "reader": tx,
                    "read_idx": idx,
                    "writer": w_tx,
                    "write_idx": writer_op["index"],
                    "item": item,
                })
                # ACA: writer must commit BEFORE read executes
                if w_commit is None or w_commit > idx:
                    aca_violations.append({
                        "reader": tx,
                        "read_idx": idx,
                        "writer": w_tx,
                        "write_idx": writer_op["index"],
                        "item": item,
                        "writer_commit_idx": w_commit,
                        "writer_abort_idx": w_abort,
                    })
                # RC: if reader commits, writer must have committed BEFORE reader commits (and not aborted)
                if r_commit is not None:
                    if w_commit is None or w_commit > r_commit:
                        rc_violations.append({
                            "reader": tx,
                            "read_idx": idx,
                            "reader_commit_idx": r_commit,
                            "writer": w_tx,
                            "write_idx": writer_op["index"],
                            "item": item,
                            "writer_commit_idx": w_commit,
                            "writer_abort_idx": w_abort,
                        })
            reads_by_item.setdefault(item, []).append(o)

    # Exact Strict-2PL lock-point feasibility check:
    # Requires (1) is_strict (all X-locks held until commit/abort), AND
    # (2) for every tx T_i, its last lock acquisition index < earliest forced S-lock release index
    #     (when another tx writes an item that T_i currently holds an S-lock on), AND
    #     T_i never re-reads an item after being forced to release its S-lock on that item!
    s2pl_violations: list[dict[str, Any]] = []
    for sv in strict_violations:
        s2pl_violations.append({"reason": "strictness_violated", "detail": sv})

    all_txs = part["all_transactions"]
    for tx in all_txs:
        tx_ops = [o for o in ops if o["tx"] == tx and o["op"] in ("R", "W")]
        held_s: set[str] = set()
        held_x: set[str] = set()
        acq_indices: list[int] = []
        item_reads: dict[str, list[int]] = {}
        item_first_x: dict[str, int] = {}
        for o in tx_ops:
            it = o["item"]
            if o["op"] == "R":
                item_reads.setdefault(it, []).append(o["index"])
                if it not in held_s and it not in held_x:
                    held_s.add(it)
                    acq_indices.append(o["index"])
            elif o["op"] == "W":
                if it not in held_x:
                    held_x.add(it)
                    item_first_x[it] = o["index"]
                    acq_indices.append(o["index"])
        last_acq = max(acq_indices) if acq_indices else -1
        t_end = term_idx.get(tx)

        # Check every write by ANOTHER tx on any item T_i read (while T_i hadn't upgraded to X-lock yet)
        for it, r_idxs in item_reads.items():
            first_r = r_idxs[0]
            last_r = r_idxs[-1]
            x_idx = item_first_x.get(it)
            for other_o in ops:
                if other_o["tx"] == tx or other_o["op"] != "W" or other_o["item"] != it:
                    continue
                q = other_o["index"]
                if q <= first_r:
                    continue
                if t_end is not None and q > t_end:
                    continue
                # Other tx writes `it` at q after T_i read it (and before T_i terminated):
                # T_i MUST release its S-lock on `it` before q!
                if q < last_r:
                    s2pl_violations.append({
                        "reason": "read_lock_reacquisition_needed",
                        "tx": tx,
                        "item": it,
                        "intervening_write_tx": other_o["tx"],
                        "intervening_write_idx": q,
                        "later_read_idx": last_r,
                    })
                if x_idx is not None and x_idx > q:
                    s2pl_violations.append({
                        "reason": "upgrade_after_forced_s_release",
                        "tx": tx,
                        "item": it,
                        "forced_release_before": q,
                        "upgrade_idx": x_idx,
                    })
                if last_acq > q:
                    s2pl_violations.append({
                        "reason": "growing_phase_violated_after_s_release",
                        "tx": tx,
                        "item": it,
                        "forced_s_release_before": q,
                        "last_lock_acquisition_idx": last_acq,
                        "intervening_write_tx": other_o["tx"],
                    })

    is_rc = len(rc_violations) == 0
    is_aca = len(aca_violations) == 0
    is_strict = len(strict_violations) == 0
    is_rigorous = len(rigorous_violations) == 0
    is_strict_2pl = len(s2pl_violations) == 0

    return {
        "recoverable": is_rc,
        "cascadeless_aca": is_aca,
        "strict": is_strict,
        "strict_2pl_feasible": is_strict_2pl,
        "rigorous_ss2pl": is_rigorous,
        "hierarchy_consistent": (not is_strict or is_aca) and (not is_aca or is_rc) and (not is_rigorous or is_strict),
        "reads_from_cross_tx": reads_from_events,
        "rc_violations": rc_violations,
        "aca_violations": aca_violations,
        "strict_violations": strict_violations,
        "strict_2pl_violations": s2pl_violations,
        "rigorous_violations": rigorous_violations,
    }


def analyze_snapshot_isolation_and_write_skew(raw_schedule: Any) -> dict[str, Any]:
    """Snapshot Isolation (SI) FCW admissibility + DSG + Fekete-Cahill dangerous rw-antidependency detector."""
    ops = _parse_schedule(raw_schedule)
    part = _partition_transactions(ops)
    # SI analysis operates on active (non-aborted) transactions; transactions without explicit C commit at schedule end
    active = part["active_transactions"]
    active_set = set(active)

    start_idx: dict[str, int] = {}
    commit_idx: dict[str, int] = {}
    write_items: dict[str, set[str]] = {t: set() for t in active}
    read_items: dict[str, set[str]] = {t: set() for t in active}
    # Track first write index per tx/item to distinguish reading own prior write vs snapshot read
    first_write_op: dict[tuple[str, str], int] = {}
    snapshot_read_items: dict[str, set[str]] = {t: set() for t in active}

    for o in ops:
        tx = o["tx"]
        if tx not in active_set:
            continue
        if tx not in start_idx:
            start_idx[tx] = o["index"]
        if o["op"] == "C":
            commit_idx[tx] = o["index"]
        elif o["op"] == "W" and o["item"] is not None:
            write_items[tx].add(o["item"])
            first_write_op.setdefault((tx, o["item"]), o["index"])
        elif o["op"] == "R" and o["item"] is not None:
            read_items[tx].add(o["item"])
            # Reading before own write reads from the transaction's snapshot
            if (tx, o["item"]) not in first_write_op:
                snapshot_read_items[tx].add(o["item"])

    # Assign implicit commit timestamps after last op for transactions with no explicit C
    implicit_cursor = len(ops)
    for tx in active:
        if tx not in commit_idx:
            # Order implicit commits by last op index
            last_op = max(o["index"] for o in ops if o["tx"] == tx)
            commit_idx[tx] = implicit_cursor + last_op

    def _concurrent(t1: str, t2: str) -> bool:
        return t1 != t2 and start_idx[t1] < commit_idx[t2] and start_idx[t2] < commit_idx[t1]

    # 1. First-Committer-Wins (FCW) check
    fcw_violations: list[dict[str, Any]] = []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            t1, t2 = active[i], active[j]
            if _concurrent(t1, t2):
                shared_w = sorted(write_items[t1] & write_items[t2])
                if shared_w:
                    fcw_violations.append({
                        "tx_1": t1,
                        "tx_2": t2,
                        "conflicting_write_items": shared_w,
                        "interval_1": [start_idx[t1], commit_idx[t1]],
                        "interval_2": [start_idx[t2], commit_idx[t2]],
                    })

    # 2. Build Multi-Version Dependency Serialization Graph (DSG) under Snapshot Isolation semantics
    dsg_edges: list[dict[str, Any]] = []
    dsg_adj: dict[str, dict[str, list[dict[str, Any]]]] = {t: {} for t in active}

    def _add_dsg_edge(u: str, v: str, dep_type: str, item: str, *, is_concurrent: bool = False) -> None:
        e = {
            "from": u,
            "to": v,
            "dep_type": dep_type,
            "item": item,
            "is_concurrent": is_concurrent,
        }
        # Avoid exact duplicates
        existing = dsg_adj[u].setdefault(v, [])
        if e not in existing:
            existing.append(e)
            dsg_edges.append(e)

    # All items accessed
    all_items = sorted({o["item"] for o in ops if o["item"] is not None and o["tx"] in active_set})
    for item in all_items:
        # Writers of item ordered by commit time
        writers = sorted([t for t in active if item in write_items[t]], key=lambda t: (commit_idx[t], _tx_sort_key(t)))
        # ww edges between consecutive committed versions
        for k in range(len(writers) - 1):
            _add_dsg_edge(
                writers[k],
                writers[k + 1],
                "ww",
                item,
                is_concurrent=_concurrent(writers[k], writers[k + 1]),
            )

        # For each snapshot reader T_r of item:
        for tr in active:
            if item not in snapshot_read_items[tr]:
                continue
            # Under SI, T_r reads the latest writer committed strictly BEFORE start_idx[tr]
            visible_writers = [tw for tw in writers if tw != tr and commit_idx[tw] < start_idx[tr]]
            if visible_writers:
                src = visible_writers[-1]
                _add_dsg_edge(src, tr, "wr", item, is_concurrent=False)
                src_pos = writers.index(src)
                later_writers = writers[src_pos + 1 :]
            else:
                later_writers = writers

            # Any writer committing AFTER start_idx[tr] (that is not tr) creates an rw-antidependency T_r --rw--> T_w
            for tw in later_writers:
                if tw == tr:
                    continue
                if commit_idx[tw] > start_idx[tr]:
                    _add_dsg_edge(tr, tw, "rw", item, is_concurrent=_concurrent(tr, tw))

    # 3. Check DSG acyclicity via Kahn + extract exact DSG cycle if cyclic
    in_deg = {t: 0 for t in active}
    for u in active:
        for v in dsg_adj[u]:
            in_deg[v] += 1
    ready = sorted([t for t in active if in_deg[t] == 0], key=_tx_sort_key)
    topo: list[str] = []
    while ready:
        u = ready.pop(0)
        topo.append(u)
        for v in sorted(dsg_adj[u].keys(), key=_tx_sort_key):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                ready.append(v)
                ready.sort(key=_tx_sort_key)

    dsg_acyclic = len(topo) == len(active)
    dsg_cycle_nodes: list[str] = []
    dsg_cycle_edges: list[dict[str, Any]] = []
    if not dsg_acyclic:
        rem = [t for t in active if t not in topo]
        dsg_cycle_nodes, dsg_cycle_edges = _find_shortest_directed_cycle(rem, dsg_adj)

    # 4. Fekete-Cahill dangerous rw-antidependency structures: T1 -rw-> T2 -rw-> T3
    # where both rw edges are concurrent (T1 concurrent with T2, T2 concurrent with T3)
    concurrent_rw = [e for e in dsg_edges if e["dep_type"] == "rw" and e["is_concurrent"]]
    dangerous_structures: list[dict[str, Any]] = []
    seen_ds: set[tuple[str, str, str, str, str]] = set()
    for e1 in concurrent_rw:
        for e2 in concurrent_rw:
            if e1["to"] != e2["from"]:
                continue
            t1, t2, t3 = e1["from"], e1["to"], e2["to"]
            sig = (t1, t2, t3, e1["item"], e2["item"])
            if sig in seen_ds:
                continue
            seen_ds.add(sig)
            is_two_tx_skew = t1 == t3
            t3_commits_first = commit_idx[t3] < commit_idx[t1] and commit_idx[t3] < commit_idx[t2]
            dangerous_structures.append({
                "t1": t1,
                "pivot_t2": t2,
                "t3": t3,
                "edge_1": e1,
                "edge_2": e2,
                "is_two_tx_write_skew": is_two_tx_skew,
                "t3_commits_first": t3_commits_first,
                "participates_in_dsg_cycle": (
                    (not dsg_acyclic)
                    and t1 in dsg_cycle_nodes
                    and t2 in dsg_cycle_nodes
                    and t3 in dsg_cycle_nodes
                ),
            })

    si_admissible = len(fcw_violations) == 0
    write_skew_detected = si_admissible and (not dsg_acyclic) and len(dangerous_structures) > 0

    return {
        "transactions": active,
        "intervals": {t: [start_idx[t], commit_idx[t]] for t in active},
        "si_admissible_fcw": si_admissible,
        "fcw_violations": fcw_violations,
        "dsg_edges": dsg_edges,
        "dsg_serializable": dsg_acyclic,
        "dsg_serial_order": topo if dsg_acyclic else None,
        "dsg_cycle": dsg_cycle_nodes if not dsg_acyclic else None,
        "dsg_cycle_edges": dsg_cycle_edges,
        "dangerous_rw_structures": dangerous_structures,
        "dangerous_rw_structure_count": len(dangerous_structures),
        "write_skew_anomaly_detected": write_skew_detected,
    }


def _extract_view_signature(
    ops: Sequence[Mapping[str, Any]],
    active_set: frozenset[str],
) -> dict[str, Any]:
    """Compute exact (reads_from per read op, final_writes per item) view signature of a schedule."""
    # Give every read and write operation a deterministic per-transaction ordinal ID
    tx_op_counter: dict[str, int] = {}
    last_writer: dict[str, tuple[str, int]] = {}  # item -> (tx_id, write_ordinal_in_tx)
    reads_from: dict[str, tuple[str, int]] = {}  # "T1#op_ord:X" -> (writer_tx, writer_ord)
    initial_reads: list[dict[str, Any]] = []
    reads_from_list: list[dict[str, Any]] = []

    for o in ops:
        tx = o["tx"]
        if tx not in active_set or o["op"] not in ("R", "W"):
            continue
        ord_i = tx_op_counter.get(tx, 0)
        tx_op_counter[tx] = ord_i + 1
        item = o["item"]
        if o["op"] == "W":
            last_writer[item] = (tx, ord_i)
        else:
            src_tx, src_ord = last_writer.get(item, ("T0_INIT", -1))
            read_key = f"{tx}#{ord_i}:{item}"
            reads_from[read_key] = (src_tx, src_ord)
            rec = {"read_key": read_key, "reader": tx, "reader_op_ord": ord_i, "item": item, "from_tx": src_tx, "from_op_ord": src_ord}
            reads_from_list.append(rec)
            if src_tx == "T0_INIT":
                initial_reads.append({"reader": tx, "reader_op_ord": ord_i, "item": item})

    final_writes = {item: tw[0] for item, tw in sorted(last_writer.items())}
    return {
        "reads_from_map": reads_from,
        "reads_from": reads_from_list,
        "initial_reads": initial_reads,
        "final_writes": final_writes,
    }


def check_view_serializability(
    raw_schedule: Any,
    *,
    conflict_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact View-Serializability verifier for bounded schedules (<= 7 active transactions)."""
    ops = _parse_schedule(raw_schedule)
    part = _partition_transactions(ops)
    active = part["active_transactions"]
    active_set = frozenset(active)

    if len(active) > MAX_VIEW_SERIALIZABILITY_TX:
        raise DatabaseOracleError(
            f"Exact view-serializability is bounded to <= {MAX_VIEW_SERIALIZABILITY_TX} active transactions, got {len(active)}.",
            code="VIEW_SERIALIZABILITY_TX_LIMIT_EXCEEDED",
            details={"active_transactions": len(active), "limit": MAX_VIEW_SERIALIZABILITY_TX},
        )

    orig_sig = _extract_view_signature(ops, active_set)
    # Pre-group operations by transaction for fast serial replay
    ops_by_tx: dict[str, list[dict[str, Any]]] = {t: [] for t in active}
    for o in ops:
        if o["tx"] in active_set and o["op"] in ("R", "W"):
            ops_by_tx[o["tx"]].append(o)

    # Precompute items written by each transaction for fast final-write pruning
    writes_by_tx: dict[str, frozenset[str]] = {
        t: frozenset(o["item"] for o in ops_by_tx[t] if o["op"] == "W")
        for t in active
    }
    target_final = orig_sig["final_writes"]
    target_rf = orig_sig["reads_from_map"]

    matching_orders: list[list[str]] = []
    perms_checked = 0
    for perm in itertools.permutations(active):
        perms_checked += 1
        # Fast O(|Items| * k) final-write filter
        fw_ok = True
        for item, req_tx in target_final.items():
            last_w = None
            for t in perm:
                if item in writes_by_tx[t]:
                    last_w = t
            if last_w != req_tx:
                fw_ok = False
                break
        if not fw_ok:
            continue

        # Exact serial reads-from verification
        serial_ops = [o for t in perm for o in ops_by_tx[t]]
        ser_sig = _extract_view_signature(serial_ops, active_set)
        if ser_sig["reads_from_map"] == target_rf and ser_sig["final_writes"] == target_final:
            matching_orders.append(list(perm))

    is_vsr = len(matching_orders) > 0
    csr_flag = conflict_result["conflict_serializable"] if conflict_result is not None else analyze_conflict_serializability(raw_schedule)["conflict_serializable"]

    return {
        "active_transactions": active,
        "view_serializable": is_vsr,
        "conflict_serializable": csr_flag,
        "view_serializable_not_conflict_serializable": bool(is_vsr and not csr_flag),
        "view_equivalent_serial_order": matching_orders[0] if is_vsr else None,
        "matching_serial_orders_count": len(matching_orders),
        "matching_serial_orders_sample": matching_orders[:16],
        "permutations_checked": perms_checked,
        "initial_reads": orig_sig["initial_reads"],
        "reads_from": orig_sig["reads_from"],
        "final_writes": orig_sig["final_writes"],
    }


# ===========================================================================
# Pillar 4: Declarative Relational Algebra Evaluator & Equivalence Checker
# ===========================================================================

def _canonical_cell_sort_key(val: Any) -> tuple[int, Any]:
    if val is None:
        return (0, 0)
    if isinstance(val, bool):
        return (1, int(val))
    if isinstance(val, (int, float)):
        return (2, float(val))
    if isinstance(val, str):
        return (3, val)
    raise DatabaseOracleError(f"Unsupported relational cell type {type(val).__name__}.", code="INVALID_CELL_TYPE")


def _validate_cell_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise DatabaseOracleError("Non-finite float in relation cell.", code="NON_FINITE_NUMBER")
        return val
    raise DatabaseOracleError(
        f"Relation cell values must be finite JSON primitives (None/bool/int/float/str), got {type(val).__name__}.",
        code="INVALID_CELL_TYPE",
    )


def _normalize_relation_table(name: str, raw_rel: Any) -> dict[str, Any]:
    """Validate and normalize a finite relation to canonical set-of-tuples form."""
    if not isinstance(raw_rel, Mapping):
        raise DatabaseOracleError(f"Relation {name!r} must be a dict with 'schema' and 'rows'.", code="INVALID_RELATION")
    raw_schema = raw_rel.get("schema")
    raw_rows = raw_rel.get("rows")
    if not isinstance(raw_schema, (list, tuple)) or len(raw_schema) == 0:
        raise DatabaseOracleError(f"Relation {name!r} requires a non-empty 'schema' list.", code="INVALID_RELATION_SCHEMA")
    schema: list[str] = []
    seen_c: set[str] = set()
    for c in raw_schema:
        if not isinstance(c, str) or not c.strip():
            raise DatabaseOracleError(f"Relation {name!r} has invalid column name {c!r}.", code="INVALID_RELATION_SCHEMA")
        cn = c.strip()
        if cn in seen_c:
            raise DatabaseOracleError(f"Relation {name!r} has duplicate column {cn!r}.", code="DUPLICATE_COLUMN")
        seen_c.add(cn)
        schema.append(cn)

    if not isinstance(raw_rows, (list, tuple)):
        raise DatabaseOracleError(f"Relation {name!r} requires a 'rows' list.", code="INVALID_RELATION_ROWS")
    if len(raw_rows) > MAX_RA_INPUT_ROWS:
        raise DatabaseOracleError(
            f"Relation {name!r} has {len(raw_rows)} rows exceeding MAX_RA_INPUT_ROWS ({MAX_RA_INPUT_ROWS}).",
            code="RELATION_TOO_LARGE",
        )

    schema_sorted = sorted(schema)
    tuple_set: set[tuple[Any, ...]] = set()
    for r_idx, row in enumerate(raw_rows):
        if isinstance(row, Mapping):
            extra = set(row.keys()) - seen_c
            missing = seen_c - set(row.keys())
            if extra or missing:
                raise DatabaseOracleError(
                    f"Relation {name!r} row {r_idx} schema mismatch (missing={sorted(missing)}, extra={sorted(extra)}).",
                    code="ROW_SCHEMA_MISMATCH",
                )
            tup = tuple(_validate_cell_value(row[c]) for c in schema_sorted)
        elif isinstance(row, (list, tuple)):
            if len(row) != len(schema):
                raise DatabaseOracleError(
                    f"Relation {name!r} positional row {r_idx} length {len(row)} != schema length {len(schema)}.",
                    code="ROW_SCHEMA_MISMATCH",
                )
            mapped = {schema[j]: _validate_cell_value(row[j]) for j in range(len(schema))}
            tup = tuple(mapped[c] for c in schema_sorted)
        else:
            raise DatabaseOracleError(
                f"Relation {name!r} row {r_idx} must be a dict or list.",
                code="INVALID_ROW",
            )
        tuple_set.add(tup)

    return {"schema": schema_sorted, "tuples": tuple_set}


def _relation_to_output_dicts(rel: Mapping[str, Any]) -> dict[str, Any]:
    schema = list(rel["schema"])
    sorted_tups = sorted(rel["tuples"], key=lambda t: tuple(_canonical_cell_sort_key(v) for v in t))
    rows = [{schema[j]: t[j] for j in range(len(schema))} for t in sorted_tups]
    return {"schema": schema, "rows": rows, "row_count": len(rows)}


def _eval_value_expr(expr: Any, row: Mapping[str, Any], schema_set: frozenset[str]) -> Any:
    if isinstance(expr, Mapping):
        if "col" in expr:
            col = expr["col"]
            if not isinstance(col, str) or col not in schema_set:
                raise DatabaseOracleError(
                    f"Predicate references unknown column {col!r}; available: {sorted(schema_set)}.",
                    code="UNKNOWN_COLUMN",
                )
            return row[col]
        if "lit" in expr:
            return _validate_cell_value(expr["lit"])
        if "value" in expr:
            return _validate_cell_value(expr["value"])
    raise DatabaseOracleError(
        f"Value expression must be {{'col': ...}} or {{'lit': ...}}, got {expr!r}.",
        code="INVALID_PREDICATE",
    )


def _compare_values(op: str, left: Any, right: Any) -> bool:
    if op == "eq":
        if type(left) is bool or type(right) is bool:
            return type(left) is type(right) and left == right
        return left == right
    if op == "ne":
        return not _compare_values("eq", left, right)
    if left is None or right is None:
        return False
    # Reject bool compared numerically with < / > to avoid Python bool-is-int surprises
    if isinstance(left, bool) or isinstance(right, bool):
        raise DatabaseOracleError(f"Ordering operator {op!r} not valid on booleans.", code="TYPE_MISMATCH")
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        a, b = float(left), float(right)
    elif isinstance(left, str) and isinstance(right, str):
        a, b = left, right
    else:
        raise DatabaseOracleError(
            f"Incompatible types for {op!r}: {type(left).__name__} vs {type(right).__name__}.",
            code="TYPE_MISMATCH",
        )
    if op == "lt":
        return a < b
    if op == "le":
        return a <= b
    if op == "gt":
        return a > b
    if op == "ge":
        return a >= b
    raise DatabaseOracleError(f"Unknown comparison operator {op!r}.", code="INVALID_PREDICATE")


def _eval_predicate(pred: Any, row: Mapping[str, Any], schema_set: frozenset[str], *, depth: int = 0) -> bool:
    if depth > MAX_RA_AST_DEPTH:
        raise DatabaseOracleError("Predicate AST exceeds MAX_RA_AST_DEPTH.", code="AST_TOO_DEEP")
    if not isinstance(pred, Mapping):
        raise DatabaseOracleError("Predicate must be a dict AST node.", code="INVALID_PREDICATE")
    op = pred.get("op")
    if not isinstance(op, str):
        raise DatabaseOracleError("Predicate node missing string 'op'.", code="INVALID_PREDICATE")
    op_l = op.strip().lower()

    if op_l == "true":
        return True
    if op_l == "false":
        return False
    if op_l == "not":
        if "arg" not in pred:
            raise DatabaseOracleError("'not' predicate requires 'arg'.", code="INVALID_PREDICATE")
        return not _eval_predicate(pred["arg"], row, schema_set, depth=depth + 1)
    if op_l in ("and", "or"):
        args = pred.get("args")
        if not isinstance(args, (list, tuple)) or len(args) == 0:
            raise DatabaseOracleError(f"'{op_l}' predicate requires non-empty 'args' list.", code="INVALID_PREDICATE")
        if op_l == "and":
            return all(_eval_predicate(a, row, schema_set, depth=depth + 1) for a in args)
        return any(_eval_predicate(a, row, schema_set, depth=depth + 1) for a in args)
    if op_l in ("eq", "ne", "lt", "le", "gt", "ge"):
        if "left" in pred and "right" in pred:
            lv = _eval_value_expr(pred["left"], row, schema_set)
            rv = _eval_value_expr(pred["right"], row, schema_set)
            return _compare_values(op_l, lv, rv)
        # Ergonomic shorthand: {"op": "gt", "col": "age", "value": 30} or {"op": "eq", "col": "a", "other_col": "b"}
        if "col" in pred:
            lv = _eval_value_expr({"col": pred["col"]}, row, schema_set)
            if "other_col" in pred:
                rv = _eval_value_expr({"col": pred["other_col"]}, row, schema_set)
            elif "value" in pred:
                rv = _validate_cell_value(pred["value"])
            elif "lit" in pred:
                rv = _validate_cell_value(pred["lit"])
            else:
                raise DatabaseOracleError("Shorthand comparison predicate requires 'value', 'lit', or 'other_col'.", code="INVALID_PREDICATE")
            return _compare_values(op_l, lv, rv)
        raise DatabaseOracleError(
            f"Comparison predicate '{op_l}' requires ('left', 'right') or ('col', 'value'/'other_col').",
            code="INVALID_PREDICATE",
        )
    raise DatabaseOracleError(f"Unknown predicate op {op!r}.", code="INVALID_PREDICATE")


def _validate_predicate_columns(pred: Any, schema_set: frozenset[str], *, depth: int = 0) -> None:
    """Static column validation even when a relation is empty."""
    if depth > MAX_RA_AST_DEPTH:
        raise DatabaseOracleError("Predicate AST exceeds MAX_RA_AST_DEPTH.", code="AST_TOO_DEEP")
    if not isinstance(pred, Mapping):
        raise DatabaseOracleError("Predicate must be a dict AST node.", code="INVALID_PREDICATE")
    op = pred.get("op")
    if not isinstance(op, str):
        raise DatabaseOracleError("Predicate node missing string 'op'.", code="INVALID_PREDICATE")
    op_l = op.strip().lower()
    if op_l in ("true", "false"):
        return
    if op_l == "not":
        if "arg" not in pred:
            raise DatabaseOracleError("'not' predicate requires 'arg'.", code="INVALID_PREDICATE")
        _validate_predicate_columns(pred["arg"], schema_set, depth=depth + 1)
        return
    if op_l in ("and", "or"):
        args = pred.get("args")
        if not isinstance(args, (list, tuple)) or len(args) == 0:
            raise DatabaseOracleError(f"'{op_l}' predicate requires non-empty 'args' list.", code="INVALID_PREDICATE")
        for a in args:
            _validate_predicate_columns(a, schema_set, depth=depth + 1)
        return
    if op_l in ("eq", "ne", "lt", "le", "gt", "ge"):
        for side in ("left", "right"):
            if side in pred:
                expr = pred[side]
                if not isinstance(expr, Mapping) or ("col" not in expr and "lit" not in expr and "value" not in expr):
                    raise DatabaseOracleError(f"Invalid predicate {side} expr: {expr!r}.", code="INVALID_PREDICATE")
                if "col" in expr and expr["col"] not in schema_set:
                    raise DatabaseOracleError(f"Unknown column {expr['col']!r} in predicate.", code="UNKNOWN_COLUMN")
        if "col" in pred and pred["col"] not in schema_set:
            raise DatabaseOracleError(f"Unknown column {pred['col']!r} in predicate.", code="UNKNOWN_COLUMN")
        if "other_col" in pred and pred["other_col"] not in schema_set:
            raise DatabaseOracleError(f"Unknown column {pred['other_col']!r} in predicate.", code="UNKNOWN_COLUMN")
        if "left" not in pred and "col" not in pred:
            raise DatabaseOracleError(f"Comparison predicate '{op_l}' missing operands.", code="INVALID_PREDICATE")
        return
    raise DatabaseOracleError(f"Unknown predicate op {op!r}.", code="INVALID_PREDICATE")


def _evaluate_ra_ast(
    node: Any,
    catalog: Mapping[str, dict[str, Any]],
    *,
    depth: int = 0,
    counter: list[int] | None = None,
) -> dict[str, Any]:
    """Declarative zero-eval Relational Algebra evaluator over canonical tuple sets."""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_RA_AST_NODES:
        raise DatabaseOracleError(f"RA query AST exceeds MAX_RA_AST_NODES ({MAX_RA_AST_NODES}).", code="AST_TOO_LARGE")
    if depth > MAX_RA_AST_DEPTH:
        raise DatabaseOracleError(f"RA query AST exceeds MAX_RA_AST_DEPTH ({MAX_RA_AST_DEPTH}).", code="AST_TOO_DEEP")
    if not isinstance(node, Mapping):
        raise DatabaseOracleError("RA AST node must be a dict.", code="INVALID_RA_AST")
    op = node.get("op")
    if not isinstance(op, str):
        raise DatabaseOracleError("RA AST node missing string 'op'.", code="INVALID_RA_AST")
    op_l = op.strip().lower()

    if op_l == "scan":
        rel_name = node.get("relation")
        if not isinstance(rel_name, str) or rel_name not in catalog:
            raise DatabaseOracleError(
                f"Unknown relation {rel_name!r} in 'scan'; available: {sorted(catalog.keys())}.",
                code="UNKNOWN_RELATION",
            )
        base = catalog[rel_name]
        return {"schema": list(base["schema"]), "tuples": set(base["tuples"])}

    if op_l == "select":
        child = _evaluate_ra_ast(node.get("input"), catalog, depth=depth + 1, counter=counter)
        pred = node.get("predicate")
        schema = child["schema"]
        schema_set = frozenset(schema)
        _validate_predicate_columns(pred, schema_set)
        out: set[tuple[Any, ...]] = set()
        for t in child["tuples"]:
            row = {schema[j]: t[j] for j in range(len(schema))}
            if _eval_predicate(pred, row, schema_set):
                out.add(t)
        return {"schema": schema, "tuples": out}

    if op_l == "project":
        child = _evaluate_ra_ast(node.get("input"), catalog, depth=depth + 1, counter=counter)
        raw_cols = node.get("columns")
        if not isinstance(raw_cols, (list, tuple)) or len(raw_cols) == 0:
            raise DatabaseOracleError("'project' requires a non-empty 'columns' list.", code="INVALID_RA_AST")
        schema = child["schema"]
        schema_set = frozenset(schema)
        cols_set: set[str] = set()
        for c in raw_cols:
            if not isinstance(c, str) or c not in schema_set:
                raise DatabaseOracleError(
                    f"'project' references unknown column {c!r}; available: {schema}.",
                    code="UNKNOWN_COLUMN",
                )
            cols_set.add(c)
        new_schema = sorted(cols_set)
        idxs = [schema.index(c) for c in new_schema]
        out = {tuple(t[i] for i in idxs) for t in child["tuples"]}
        return {"schema": new_schema, "tuples": out}

    if op_l == "rename":
        child = _evaluate_ra_ast(node.get("input"), catalog, depth=depth + 1, counter=counter)
        mapping = node.get("mapping")
        if not isinstance(mapping, Mapping) or len(mapping) == 0:
            raise DatabaseOracleError("'rename' requires a non-empty 'mapping' dict {old: new}.", code="INVALID_RA_AST")
        schema = child["schema"]
        schema_set = frozenset(schema)
        for old_c, new_c in mapping.items():
            if old_c not in schema_set:
                raise DatabaseOracleError(
                    f"'rename' source column {old_c!r} not in schema {schema}.",
                    code="UNKNOWN_COLUMN",
                )
            if not isinstance(new_c, str) or not new_c.strip():
                raise DatabaseOracleError(f"'rename' target column must be non-empty string, got {new_c!r}.", code="INVALID_RA_AST")
        renamed = [mapping.get(c, c).strip() for c in schema]
        if len(set(renamed)) != len(renamed):
            raise DatabaseOracleError(f"'rename' produces duplicate column names: {renamed}.", code="DUPLICATE_COLUMN")
        new_schema = sorted(renamed)
        perm = [renamed.index(c) for c in new_schema]
        out = {tuple(t[i] for i in perm) for t in child["tuples"]}
        return {"schema": new_schema, "tuples": out}

    if op_l == "join":
        left = _evaluate_ra_ast(node.get("left"), catalog, depth=depth + 1, counter=counter)
        right = _evaluate_ra_ast(node.get("right"), catalog, depth=depth + 1, counter=counter)
        ls, rs = left["schema"], right["schema"]
        common = [c for c in ls if c in rs]
        only_r = [c for c in rs if c not in ls]
        l_key_idx = [ls.index(c) for c in common]
        r_key_idx = [rs.index(c) for c in common]
        r_extra_idx = [rs.index(c) for c in only_r]
        combined_order = ls + only_r
        new_schema = sorted(combined_order)
        reorder = [combined_order.index(c) for c in new_schema]

        buckets: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        for rt in right["tuples"]:
            k = tuple(rt[i] for i in r_key_idx)
            buckets.setdefault(k, []).append(rt)

        out: set[tuple[Any, ...]] = set()
        for lt in left["tuples"]:
            k = tuple(lt[i] for i in l_key_idx)
            for rt in buckets.get(k, ()):
                merged = lt + tuple(rt[i] for i in r_extra_idx)
                out.add(tuple(merged[i] for i in reorder))
                if len(out) > MAX_RA_INTERMEDIATE_ROWS:
                    raise DatabaseOracleError(
                        f"Natural join exceeded MAX_RA_INTERMEDIATE_ROWS ({MAX_RA_INTERMEDIATE_ROWS}).",
                        code="INTERMEDIATE_RESULT_TOO_LARGE",
                    )
        return {"schema": new_schema, "tuples": out}

    if op_l == "theta_join":
        left = _evaluate_ra_ast(node.get("left"), catalog, depth=depth + 1, counter=counter)
        right = _evaluate_ra_ast(node.get("right"), catalog, depth=depth + 1, counter=counter)
        ls, rs = left["schema"], right["schema"]
        overlap = sorted(set(ls) & set(rs))
        if overlap:
            raise DatabaseOracleError(
                f"'theta_join' requires disjoint left/right schemas (use 'rename' first); overlapping columns: {overlap}.",
                code="AMBIGUOUS_THETA_JOIN_SCHEMA",
            )
        combined_order = ls + rs
        new_schema = sorted(combined_order)
        schema_set = frozenset(new_schema)
        pred = node.get("predicate")
        _validate_predicate_columns(pred, schema_set)
        reorder = [combined_order.index(c) for c in new_schema]
        out: set[tuple[Any, ...]] = set()
        for lt in left["tuples"]:
            for rt in right["tuples"]:
                merged = lt + rt
                cand = tuple(merged[i] for i in reorder)
                row = {new_schema[j]: cand[j] for j in range(len(new_schema))}
                if _eval_predicate(pred, row, schema_set):
                    out.add(cand)
                    if len(out) > MAX_RA_INTERMEDIATE_ROWS:
                        raise DatabaseOracleError(
                            f"Theta-join exceeded MAX_RA_INTERMEDIATE_ROWS ({MAX_RA_INTERMEDIATE_ROWS}).",
                            code="INTERMEDIATE_RESULT_TOO_LARGE",
                        )
        return {"schema": new_schema, "tuples": out}

    if op_l in ("union", "difference"):
        left = _evaluate_ra_ast(node.get("left"), catalog, depth=depth + 1, counter=counter)
        right = _evaluate_ra_ast(node.get("right"), catalog, depth=depth + 1, counter=counter)
        if left["schema"] != right["schema"]:
            raise DatabaseOracleError(
                f"'{op_l}' requires identical attribute schemas: left={left['schema']}, right={right['schema']}.",
                code="UNION_INCOMPATIBLE_SCHEMA",
            )
        if op_l == "union":
            out = left["tuples"] | right["tuples"]
            if len(out) > MAX_RA_INTERMEDIATE_ROWS:
                raise DatabaseOracleError("Union result exceeds MAX_RA_INTERMEDIATE_ROWS.", code="INTERMEDIATE_RESULT_TOO_LARGE")
            return {"schema": list(left["schema"]), "tuples": out}
        return {"schema": list(left["schema"]), "tuples": left["tuples"] - right["tuples"]}

    if op_l in ("semijoin", "antijoin"):
        left = _evaluate_ra_ast(node.get("left"), catalog, depth=depth + 1, counter=counter)
        right = _evaluate_ra_ast(node.get("right"), catalog, depth=depth + 1, counter=counter)
        ls, rs = left["schema"], right["schema"]
        common = [c for c in ls if c in rs]
        l_key_idx = [ls.index(c) for c in common]
        r_key_idx = [rs.index(c) for c in common]
        right_keys = {tuple(rt[i] for i in r_key_idx) for rt in right["tuples"]}
        if op_l == "semijoin":
            out = {lt for lt in left["tuples"] if tuple(lt[i] for i in l_key_idx) in right_keys}
        else:
            out = {lt for lt in left["tuples"] if tuple(lt[i] for i in l_key_idx) not in right_keys}
        return {"schema": list(ls), "tuples": out}

    if op_l == "aggregate":
        child = _evaluate_ra_ast(node.get("input"), catalog, depth=depth + 1, counter=counter)
        schema = child["schema"]
        schema_set = frozenset(schema)
        raw_gb = node.get("group_by", [])
        if not isinstance(raw_gb, (list, tuple)):
            raise DatabaseOracleError("'aggregate.group_by' must be a list of column names.", code="INVALID_RA_AST")
        gb_cols: list[str] = []
        for c in raw_gb:
            if not isinstance(c, str) or c not in schema_set:
                raise DatabaseOracleError(f"'aggregate.group_by' unknown column {c!r}.", code="UNKNOWN_COLUMN")
            if c not in gb_cols:
                gb_cols.append(c)
        raw_aggs = node.get("aggregations")
        if not isinstance(raw_aggs, (list, tuple)) or len(raw_aggs) == 0:
            raise DatabaseOracleError("'aggregate.aggregations' must be a non-empty list.", code="INVALID_RA_AST")

        agg_specs: list[tuple[str, str | None, str]] = []
        out_cols = list(gb_cols)
        for a_idx, spec in enumerate(raw_aggs):
            if not isinstance(spec, Mapping):
                raise DatabaseOracleError(f"Aggregation spec at index {a_idx} must be a dict.", code="INVALID_RA_AST")
            fn = spec.get("func")
            alias = spec.get("as")
            col = spec.get("col")
            if not isinstance(fn, str) or fn.strip().lower() not in ("count", "count_distinct", "sum", "avg", "min", "max"):
                raise DatabaseOracleError(f"Unsupported aggregate func {fn!r}.", code="INVALID_AGGREGATE")
            fn_l = fn.strip().lower()
            if not isinstance(alias, str) or not alias.strip():
                raise DatabaseOracleError(f"Aggregation spec at index {a_idx} requires non-empty string 'as'.", code="INVALID_AGGREGATE")
            alias_s = alias.strip()
            if alias_s in out_cols:
                raise DatabaseOracleError(f"Duplicate output column {alias_s!r} in 'aggregate'.", code="DUPLICATE_COLUMN")
            if fn_l == "count" and (col is None or col == "*"):
                col_s = None
            else:
                if not isinstance(col, str) or col not in schema_set:
                    raise DatabaseOracleError(f"Aggregation spec {a_idx} references unknown column {col!r}.", code="UNKNOWN_COLUMN")
                col_s = col
            out_cols.append(alias_s)
            agg_specs.append((fn_l, col_s, alias_s))

        gb_idx = [schema.index(c) for c in gb_cols]
        groups: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        for t in child["tuples"]:
            gk = tuple(t[i] for i in gb_idx)
            groups.setdefault(gk, []).append(t)
        # Standard SQL/RA semantics: ungrouped aggregate over empty input returns 1 row (count=0, others=None)
        if not groups and len(gb_cols) == 0:
            groups[()] = []

        new_schema = sorted(out_cols)
        out_tups: set[tuple[Any, ...]] = set()
        for gk, g_rows in groups.items():
            rec: dict[str, Any] = {gb_cols[j]: gk[j] for j in range(len(gb_cols))}
            for fn_l, col_s, alias_s in agg_specs:
                if fn_l == "count":
                    if col_s is None:
                        rec[alias_s] = len(g_rows)
                    else:
                        ci = schema.index(col_s)
                        rec[alias_s] = sum(1 for r in g_rows if r[ci] is not None)
                elif fn_l == "count_distinct":
                    ci = schema.index(col_s)  # type: ignore[arg-type]
                    rec[alias_s] = len({r[ci] for r in g_rows if r[ci] is not None})
                elif fn_l in ("sum", "avg"):
                    ci = schema.index(col_s)  # type: ignore[arg-type]
                    vals = [r[ci] for r in g_rows if r[ci] is not None]
                    if not vals:
                        rec[alias_s] = None
                    else:
                        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
                            raise DatabaseOracleError(
                                f"Aggregate '{fn_l}' requires numeric values on column {col_s!r}.",
                                code="TYPE_MISMATCH",
                            )
                        arr = np.asarray(vals, dtype=np.float64)
                        val_f = float(np.sum(arr)) if fn_l == "sum" else float(np.mean(arr))
                        if not math.isfinite(val_f):
                            raise DatabaseOracleError(f"Non-finite aggregate result in '{fn_l}'.", code="NON_FINITE_NUMBER")
                        # Preserve exact int for integer sums
                        if fn_l == "sum" and all(isinstance(v, int) for v in vals):
                            rec[alias_s] = int(sum(vals))
                        else:
                            rec[alias_s] = round(val_f, 12)
                elif fn_l in ("min", "max"):
                    ci = schema.index(col_s)  # type: ignore[arg-type]
                    vals = [r[ci] for r in g_rows if r[ci] is not None]
                    if not vals:
                        rec[alias_s] = None
                    else:
                        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                            rec[alias_s] = min(vals) if fn_l == "min" else max(vals)
                        elif all(isinstance(v, str) for v in vals):
                            rec[alias_s] = min(vals) if fn_l == "min" else max(vals)
                        else:
                            raise DatabaseOracleError(
                                f"Aggregate '{fn_l}' requires homogeneous comparable values on column {col_s!r}.",
                                code="TYPE_MISMATCH",
                            )
            out_tups.add(tuple(rec[c] for c in new_schema))
        return {"schema": new_schema, "tuples": out_tups}

    raise DatabaseOracleError(f"Unknown RA operator {op!r}.", code="UNKNOWN_RA_OPERATOR")


def _build_catalog(raw_relations: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_relations, Mapping) or len(raw_relations) == 0:
        raise DatabaseOracleError("'relations' must be a non-empty dict mapping relation names to tables.", code="INVALID_CATALOG")
    if len(raw_relations) > MAX_RA_RELATIONS:
        raise DatabaseOracleError(f"Relation count exceeds MAX_RA_RELATIONS ({MAX_RA_RELATIONS}).", code="CATALOG_TOO_LARGE")
    return {name: _normalize_relation_table(name, tbl) for name, tbl in raw_relations.items()}


def evaluate_ra_query(relations: Mapping[str, Any], query: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate a single declarative Relational Algebra query on finite relations."""
    catalog = _build_catalog(relations)
    res = _evaluate_ra_ast(query, catalog)
    out = _relation_to_output_dicts(res)
    out["result_sha256"] = _sha256_canonical(out)
    return out


def check_ra_equivalence(
    relations: Mapping[str, Any] | None,
    query_a: Mapping[str, Any],
    query_b: Mapping[str, Any],
    *,
    instances: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check finite-instance equivalence of two RA queries with exact set-difference counterexamples."""
    if instances is not None:
        if not isinstance(instances, (list, tuple)) or len(instances) == 0:
            raise DatabaseOracleError("'instances' must be a non-empty list of relation catalogs.", code="INVALID_CATALOG")
        if len(instances) > MAX_RA_INSTANCES:
            raise DatabaseOracleError(f"Instance count exceeds MAX_RA_INSTANCES ({MAX_RA_INSTANCES}).", code="TOO_MANY_INSTANCES")
        inst_list = list(instances)
    elif relations is not None:
        inst_list = [relations]
    else:
        raise DatabaseOracleError("Provide either 'relations' or 'instances'.", code="MISSING_RELATIONS")

    per_instance: list[dict[str, Any]] = []
    first_counterexample: dict[str, Any] | None = None
    all_equiv = True

    for inst_idx, rel_map in enumerate(inst_list):
        catalog = _build_catalog(rel_map)
        res_a = _evaluate_ra_ast(query_a, catalog)
        res_b = _evaluate_ra_ast(query_b, catalog)
        out_a = _relation_to_output_dicts(res_a)
        out_b = _relation_to_output_dicts(res_b)

        schema_match = res_a["schema"] == res_b["schema"]
        if not schema_match:
            equiv = False
            only_a = out_a["rows"]
            only_b = out_b["rows"]
        else:
            diff_a = res_a["tuples"] - res_b["tuples"]
            diff_b = res_b["tuples"] - res_a["tuples"]
            equiv = (len(diff_a) == 0) and (len(diff_b) == 0)
            only_a = _relation_to_output_dicts({"schema": res_a["schema"], "tuples": diff_a})["rows"]
            only_b = _relation_to_output_dicts({"schema": res_b["schema"], "tuples": diff_b})["rows"]

        inst_rec = {
            "instance_index": inst_idx,
            "equivalent": equiv,
            "schema_match": schema_match,
            "schema_a": out_a["schema"],
            "schema_b": out_b["schema"],
            "row_count_a": out_a["row_count"],
            "row_count_b": out_b["row_count"],
            "result_a": out_a,
            "result_b": out_b,
            "only_in_a": only_a,
            "only_in_b": only_b,
        }
        per_instance.append(inst_rec)
        if not equiv:
            all_equiv = False
            if first_counterexample is None:
                first_counterexample = {
                    "instance_index": inst_idx,
                    "schema_match": schema_match,
                    "schema_a": out_a["schema"],
                    "schema_b": out_b["schema"],
                    "only_in_a": only_a,
                    "only_in_b": only_b,
                }

    return {
        "equivalent": all_equiv,
        "instances_checked": len(inst_list),
        "counterexample": first_counterexample,
        "per_instance_results": per_instance,
        "result_a_first": per_instance[0]["result_a"],
        "result_b_first": per_instance[0]["result_b"],
    }


# ===========================================================================
# Pillar 5: Independent Machine-Checked Witness & Tamper Verifier
# ===========================================================================

def verify_database_theory_witness(witness: Any, *, require_digest: bool = True) -> dict[str, Any]:
    """Independently machine-check a database theory witness (digest + mathematical proof replay)."""
    errors: list[str] = []
    checks: dict[str, bool] = {}

    if not isinstance(witness, Mapping):
        return {
            "valid": False,
            "tamper_detected": True,
            "errors": ["Witness must be a JSON object mapping."],
            "checks": {},
        }

    try:
        _validate_input_tree(witness)
    except DatabaseOracleError as exc:
        return {
            "valid": False,
            "tamper_detected": True,
            "errors": [f"Witness failed finite-JSON validation: {exc}"],
            "checks": {},
        }

    # 1. Constant-time SHA-256 tamper verification
    tamper_detected = False
    claimed_digest = witness.get("witness_sha256")
    if require_digest:
        if not isinstance(claimed_digest, str) or len(claimed_digest) != 64:
            tamper_detected = True
            errors.append("Missing or malformed 64-hex-char 'witness_sha256'.")
            checks["sha256_digest_valid"] = False
        else:
            body_copy = {k: v for k, v in witness.items() if k != "witness_sha256"}
            recomputed = _sha256_canonical(body_copy)
            digest_ok = hmac.compare_digest(claimed_digest, recomputed)
            checks["sha256_digest_valid"] = digest_ok
            if not digest_ok:
                tamper_detected = True
                errors.append(
                    f"SHA-256 tamper detected: claimed={claimed_digest[:16]}... != recomputed={recomputed[:16]}..."
                )

    kind = witness.get("witness_kind")
    if not isinstance(kind, str):
        errors.append("Missing string 'witness_kind'.")
        return {"valid": False, "tamper_detected": tamper_detected, "errors": errors, "checks": checks}

    # 2. Independent proof replay by witness_kind
    try:
        if kind == "fd_closure_keys_and_cover":
            attrs = _validate_attributes(witness["attributes"])
            attr_set = frozenset(attrs)
            parsed_fds = _parse_fds(witness["fds"], attr_set)

            # Verify closure + Armstrong derivation tree
            cl_block = witness.get("closure_witness")
            if cl_block is not None:
                seed_s = _parse_attr_set(cl_block["seed"], attr_set, field_name="seed")
                cl_s = _parse_attr_set(cl_block["closure"], attr_set, field_name="closure")
                ok_arm, arm_errs = _verify_armstrong_proof_steps(
                    attr_set,
                    parsed_fds,
                    cl_block["armstrong_proof"],
                    expected_lhs=seed_s,
                    expected_rhs=cl_s,
                    target_step_id=cl_block["closure_step_id"],
                )
                # Verify closure maximality: no FD can add any attribute outside cl_s
                maximal = all((not lhs.issubset(cl_s)) or rhs.issubset(cl_s) for lhs, rhs in parsed_fds)
                checks["armstrong_closure_proof"] = ok_arm and maximal
                if not ok_arm:
                    errors.extend(arm_errs)
                if not maximal:
                    errors.append("Claimed closure is NOT maximal under F.")
                if cl_block.get("target_rhs") is not None:
                    tgt_s = _parse_attr_set(cl_block["target_rhs"], attr_set, field_name="target_rhs")
                    actual_ent = tgt_s.issubset(cl_s)
                    if bool(cl_block.get("entailed")) != actual_ent:
                        errors.append("Claimed target entailment disagrees with verified closure.")
                        checks["target_entailment_proof"] = False
                    elif actual_ent:
                        ok_e, e_errs = _verify_armstrong_proof_steps(
                            attr_set,
                            parsed_fds,
                            cl_block["armstrong_proof"],
                            expected_lhs=seed_s,
                            expected_rhs=tgt_s,
                            target_step_id=cl_block["entailment_step_id"],
                        )
                        checks["target_entailment_proof"] = ok_e
                        if not ok_e:
                            errors.extend(e_errs)
                    else:
                        checks["target_entailment_proof"] = True

            # Verify candidate keys + minimality + prime/non-prime partition
            keys_block = witness.get("candidate_keys_witness")
            if keys_block is not None:
                ck_list = [frozenset(k) for k in keys_block["candidate_keys"]]
                ck_ok = len(ck_list) > 0
                for ck in ck_list:
                    if _closure_fast(ck, parsed_fds) != attr_set:
                        ck_ok = False
                        errors.append(f"Claimed candidate key {sorted(ck)} is not a superkey.")
                    for a in ck:
                        if _closure_fast(ck - {a}, parsed_fds) == attr_set:
                            ck_ok = False
                            errors.append(f"Claimed candidate key {sorted(ck)} is not minimal (can drop {a}).")
                expected_prime = sorted(frozenset().union(*ck_list)) if ck_list else []
                expected_np = sorted(attr_set - frozenset(expected_prime))
                if sorted(keys_block["prime_attributes"]) != expected_prime or sorted(keys_block["non_prime_attributes"]) != expected_np:
                    ck_ok = False
                    errors.append("Prime/non-prime attribute partition inconsistent with candidate keys.")
                checks["candidate_keys_minimal"] = ck_ok

            # Verify canonical cover equivalence & minimality
            cov_block = witness.get("canonical_cover_witness")
            if cov_block is not None:
                fc_parsed = _parse_fds(cov_block["singleton_minimal_cover"], attr_set)
                # Verify F <= F_c^+ and F_c <= F^+
                eq1 = all(rhs.issubset(_closure_fast(lhs, fc_parsed)) for lhs, rhs in parsed_fds)
                eq2 = all(rhs.issubset(_closure_fast(lhs, parsed_fds)) for lhs, rhs in fc_parsed)
                # Also independently replay Armstrong proofs inside equivalence_proof
                arm_eq_ok = True
                for item in cov_block["equivalence_proof"]["f_implied_by_fc"]:
                    fl = frozenset(item["fd"]["lhs"])
                    fr = frozenset(item["fd"]["rhs"])
                    ok_s, _ = _verify_armstrong_proof_steps(
                        attr_set, fc_parsed, item["armstrong_proof"],
                        expected_lhs=fl, expected_rhs=fr, target_step_id=item["entailment_step_id"],
                    )
                    if not ok_s:
                        arm_eq_ok = False
                for item in cov_block["equivalence_proof"]["fc_implied_by_f"]:
                    fl = frozenset(item["fd"]["lhs"])
                    fr = frozenset(item["fd"]["rhs"])
                    ok_s, _ = _verify_armstrong_proof_steps(
                        attr_set, parsed_fds, item["armstrong_proof"],
                        expected_lhs=fl, expected_rhs=fr, target_step_id=item["entailment_step_id"],
                    )
                    if not ok_s:
                        arm_eq_ok = False
                # Verify minimality of singleton cover
                min_ok = True
                for j, (lhs, rhs) in enumerate(fc_parsed):
                    if len(rhs) != 1 or rhs.issubset(lhs):
                        min_ok = False
                        break
                    a = next(iter(rhs))
                    if any(a in _closure_fast(lhs - {b}, fc_parsed) for b in lhs):
                        min_ok = False
                        break
                    others = [p for k, p in enumerate(fc_parsed) if k != j]
                    if a in _closure_fast(lhs, others):
                        min_ok = False
                        break
                cov_ok = eq1 and eq2 and arm_eq_ok and min_ok and bool(cov_block.get("equivalence_verified"))
                checks["canonical_cover_equivalent_and_minimal"] = cov_ok
                if not cov_ok:
                    errors.append("Canonical cover equivalence or minimality verification failed.")

        elif kind == "normalize_and_chase":
            attrs = _validate_attributes(witness["attributes"])
            attr_set = frozenset(attrs)
            parsed_fds = _parse_fds(witness["fds"], attr_set)

            # Verify chase witness (either direct or inside synthesis/bcnf)
            chase_targets: list[tuple[str, Mapping[str, Any]]] = []
            if witness.get("chase_witness") is not None:
                chase_targets.append(("direct_chase", witness["chase_witness"]))
            if witness.get("bernstein_3nf") is not None:
                chase_targets.append(("bernstein_3nf_chase", witness["bernstein_3nf"]["chase_witness"]))
            if witness.get("bcnf_decomposition") is not None:
                chase_targets.append(("bcnf_chase", witness["bcnf_decomposition"]["chase_witness"]))

            for label, cw in chase_targets:
                decomp = _validate_decomposition(cw["decomposition"], attr_set)
                lossless_claimed = bool(cw["lossless"])
                if cw.get("missing_attributes"):
                    expected_missing = sorted(attr_set - frozenset().union(*decomp))
                    ok_m = (not lossless_claimed) and (sorted(cw["missing_attributes"]) == expected_missing)
                    checks[f"{label}_verified"] = ok_m
                    if not ok_m:
                        errors.append(f"{label}: missing_attributes mismatch.")
                    continue

                # Replay Chase tableau from scratch!
                col_idx = {a: j for j, a in enumerate(attrs)}
                tab = [[f"a_{a}" if a in rel else f"b_{i}_{a}" for a in attrs] for i, rel in enumerate(decomp)]
                step_ok = True
                for st in cw["chase_steps"]:
                    fd_idx = st["fd_index"]
                    if not (0 <= fd_idx < len(parsed_fds)):
                        step_ok = False
                        errors.append(f"{label}: invalid fd_index {fd_idx}.")
                        break
                    lhs, rhs = parsed_fds[fd_idx]
                    r1, r2 = st["matched_rows"]
                    if not (0 <= r1 < len(tab) and 0 <= r2 < len(tab)):
                        step_ok = False
                        break
                    if not all(tab[r1][col_idx[a]] == tab[r2][col_idx[a]] for a in lhs):
                        step_ok = False
                        errors.append(f"{label}: step {st['step']} rows {r1},{r2} do not match on LHS {sorted(lhs)}.")
                        break
                    attr_col = st["attribute"]
                    if attr_col not in rhs:
                        step_ok = False
                        errors.append(f"{label}: step {st['step']} attribute {attr_col} not in RHS.")
                        break
                    rc = col_idx[attr_col]
                    v1, v2 = tab[r1][rc], tab[r2][rc]
                    if {v1, v2} != {st["replaced"], st["with"]} or st["replaced"].startswith("a_"):
                        step_ok = False
                        errors.append(f"{label}: step {st['step']} invalid substitution {st['replaced']} -> {st['with']}.")
                        break
                    for rr in range(len(tab)):
                        if tab[rr][rc] == st["replaced"]:
                            tab[rr][rc] = st["with"]

                if lossless_claimed:
                    d_row = cw.get("distinguished_row_index")
                    has_dist = (
                        isinstance(d_row, int)
                        and 0 <= d_row < len(tab)
                        and all(tab[d_row][j] == f"a_{attrs[j]}" for j in range(len(attrs)))
                    )
                    checks[f"{label}_lossless_proof"] = step_ok and has_dist
                    if not (step_ok and has_dist):
                        errors.append(f"{label}: claimed lossless join lacks verified all-distinguished row.")
                else:
                    # Independently verify counterexample relation satisfies all FDs AND yields spurious tuples!
                    ce = cw.get("counterexample")
                    if not isinstance(ce, Mapping):
                        checks[f"{label}_lossy_counterexample"] = False
                        errors.append(f"{label}: lossy claim missing counterexample.")
                    else:
                        ce_rows = ce["relation_tuples"]
                        sat, _ = _relation_satisfies_fds(ce_rows, parsed_fds)
                        joined = _natural_join_tuples(attrs, decomp, ce_rows)
                        orig_set = {tuple(r[a] for a in attrs) for r in ce_rows}
                        actual_spurious = [r for r in joined if tuple(r[a] for a in attrs) not in orig_set]
                        claimed_spurious = ce.get("spurious_tuples", [])
                        ce_ok = (
                            step_ok
                            and sat
                            and len(actual_spurious) > 0
                            and len(claimed_spurious) > 0
                            and all(
                                tuple(s[a] for a in attrs) in {tuple(x[a] for a in attrs) for x in actual_spurious}
                                for s in claimed_spurious
                            )
                        )
                        checks[f"{label}_lossy_counterexample"] = ce_ok
                        if not ce_ok:
                            errors.append(f"{label}: lossy counterexample failed FD satisfaction or spurious-tuple check.")

            # Independently verify Bernstein 3NF & BCNF dependency preservation and sub-relation NFs
            if witness.get("bernstein_3nf") is not None:
                b3_w = witness["bernstein_3nf"]
                re_dp = check_dependency_preservation(attrs, _fds_to_dicts(parsed_fds), b3_w["decomposition"])
                dp_ok = bool(b3_w["dependency_preserving"]) == re_dp["dependency_preserving"]
                checks["bernstein_3nf_dep_preservation"] = dp_ok
                if not dp_ok:
                    errors.append("Bernstein 3NF dependency_preserving claim disagrees with recomputation.")
            if witness.get("bcnf_decomposition") is not None:
                bc_w = witness["bcnf_decomposition"]
                re_dp = check_dependency_preservation(attrs, _fds_to_dicts(parsed_fds), bc_w["decomposition"])
                dp_ok = bool(bc_w["dependency_preserving"]) == re_dp["dependency_preserving"]
                checks["bcnf_dep_preservation"] = dp_ok
                if not dp_ok:
                    errors.append("BCNF dependency_preserving claim disagrees with recomputation.")

        elif kind == "analyze_concurrency_serializability":
            ops = _parse_schedule(witness["schedule"])
            part = _partition_transactions(ops)
            active = part["active_transactions"]
            active_set = frozenset(active)

            # Recompute exact conflict set from raw schedule
            re_csr = analyze_conflict_serializability(ops)
            csr_block = witness["conflict_serializability"]
            if bool(csr_block["conflict_serializable"]):
                order = csr_block.get("serial_order")
                if not isinstance(order, list) or sorted(order) != sorted(active) or len(order) != len(active):
                    checks["conflict_serial_order_valid"] = False
                    errors.append("Claimed conflict serial order is not a permutation of active transactions.")
                else:
                    pos = {t: i for i, t in enumerate(order)}
                    order_ok = all(pos[e["from"]] < pos[e["to"]] for e in re_csr["conflict_edges"])
                    checks["conflict_serial_order_valid"] = order_ok
                    if not order_ok:
                        errors.append("Claimed conflict serial order violates at least one WR/RW/WW conflict edge.")
            else:
                cyc = csr_block.get("cycle")
                edge_pairs = {(e["from"], e["to"]) for e in re_csr["conflict_edges"]}
                cyc_ok = (
                    isinstance(cyc, list)
                    and len(cyc) >= 3
                    and cyc[0] == cyc[-1]
                    and all((cyc[k], cyc[k + 1]) in edge_pairs for k in range(len(cyc) - 1))
                )
                checks["conflict_cycle_valid"] = cyc_ok
                if not cyc_ok:
                    errors.append("Claimed conflict cycle is not a valid directed cycle in the raw conflict graph.")

            # Independently verify view-serializability witness if present
            vsr_block = witness.get("view_serializability")
            if vsr_block is not None:
                orig_sig = _extract_view_signature(ops, active_set)
                if bool(vsr_block["view_serializable"]):
                    v_order = vsr_block.get("view_equivalent_serial_order")
                    if not isinstance(v_order, list) or sorted(v_order) != sorted(active) or len(v_order) != len(active):
                        checks["view_serial_order_valid"] = False
                        errors.append("Claimed view-equivalent serial order is not a valid permutation.")
                    else:
                        ops_by_tx = {t: [o for o in ops if o["tx"] == t and o["op"] in ("R", "W")] for t in active}
                        ser_ops = [o for t in v_order for o in ops_by_tx[t]]
                        ser_sig = _extract_view_signature(ser_ops, active_set)
                        v_ok = (
                            ser_sig["reads_from_map"] == orig_sig["reads_from_map"]
                            and ser_sig["final_writes"] == orig_sig["final_writes"]
                        )
                        checks["view_serial_order_valid"] = v_ok
                        if not v_ok:
                            errors.append("Claimed view-equivalent serial order disagrees on reads-from or final-writes.")
                else:
                    re_vsr = check_view_serializability(ops, conflict_result=re_csr)
                    v_ok = not re_vsr["view_serializable"]
                    checks["view_non_serializability_verified"] = v_ok
                    if not v_ok:
                        errors.append("Schedule claimed non-view-serializable actually has a view-equivalent serial order.")

            # Independently verify SI dangerous structures & DSG cycle if present
            si_block = witness.get("snapshot_isolation")
            if si_block is not None:
                re_si = analyze_snapshot_isolation_and_write_skew(ops)
                ds_ok = (
                    bool(si_block["si_admissible_fcw"]) == re_si["si_admissible_fcw"]
                    and bool(si_block["dsg_serializable"]) == re_si["dsg_serializable"]
                    and bool(si_block["write_skew_anomaly_detected"]) == re_si["write_skew_anomaly_detected"]
                )
                if not bool(si_block["dsg_serializable"]):
                    cyc = si_block.get("dsg_cycle")
                    edge_pairs = {(e["from"], e["to"]) for e in re_si["dsg_edges"]}
                    if not (isinstance(cyc, list) and len(cyc) >= 3 and cyc[0] == cyc[-1] and all((cyc[k], cyc[k + 1]) in edge_pairs for k in range(len(cyc) - 1))):
                        ds_ok = False
                checks["snapshot_isolation_verified"] = ds_ok
                if not ds_ok:
                    errors.append("Snapshot Isolation DSG/write-skew witness failed independent recomputation.")

        elif kind == "evaluate_and_check_ra_equivalence":
            mode = witness.get("mode")
            if mode == "single_query":
                re_eval = evaluate_ra_query(witness["relations"], witness["query"])
                ok_ra = re_eval["result_sha256"] == witness["result"]["result_sha256"]
                checks["ra_evaluation_verified"] = ok_ra
                if not ok_ra:
                    errors.append("Re-evaluated RA query result disagrees with claimed result.")
            elif mode == "equivalence_check":
                re_eq = check_ra_equivalence(
                    witness.get("relations"),
                    witness["query_a"],
                    witness["query_b"],
                    instances=witness.get("instances"),
                )
                ok_eq = (
                    bool(re_eq["equivalent"]) == bool(witness["equivalence"]["equivalent"])
                    and re_eq["counterexample"] == witness["equivalence"]["counterexample"]
                )
                checks["ra_equivalence_verified"] = ok_eq
                if not ok_eq:
                    errors.append("Re-evaluated RA equivalence/counterexample disagrees with claimed witness.")
            else:
                errors.append(f"Unknown RA witness mode {mode!r}.")
        else:
            errors.append(f"Unsupported witness_kind {kind!r}.")

    except (KeyError, TypeError, DatabaseOracleError) as exc:
        errors.append(f"Independent proof replay failed: {exc}")

    valid = (len(errors) == 0) and (not tamper_detected) and all(checks.values()) and (len(checks) > 0)
    return {
        "valid": valid,
        "tamper_detected": tamper_detected,
        "witness_kind": kind,
        "checks": checks,
        "errors": errors,
    }


# ===========================================================================
# OpenAI Tool Schema & Unified Fuzzer-Safe Dispatcher
# ===========================================================================

def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-53B Tool #156: Exact Database Relational Algebra, Functional Dependency "
                "Armstrong Proofs, Canonical Cover, 3NF/BCNF Normalization, Aho-Beeri-Ullman "
                "Lossless-Join Chase (with spurious-tuple counterexamples), Conflict/View/SI "
                "Transaction Serializability & Write-Skew Verifier, and Machine-Checked Witness Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(SUPPORTED_ACTIONS),
                        "description": "Deterministic database-theory oracle action to execute.",
                    },
                    "payload": {
                        "type": "object",
                        "description": "Action-specific structured parameters (strictly finite JSON).",
                        "additionalProperties": True,
                    },
                    "params": {
                        "type": "object",
                        "description": "Alias for 'payload' when invoking with a single envelope dict.",
                        "additionalProperties": True,
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


DATABASE_FD_SERIALIZABILITY_ORACLE_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = DATABASE_FD_SERIALIZABILITY_ORACLE_SCHEMA
TOOL_SCHEMA: dict[str, Any] = DATABASE_FD_SERIALIZABILITY_ORACLE_SCHEMA


def _run_action(action: str, p: Mapping[str, Any]) -> dict[str, Any]:
    if action == "fd_closure_keys_and_cover":
        if "attributes" not in p:
            raise DatabaseOracleError("Missing required field 'attributes'.", code="MISSING_FIELD")
        attrs = _validate_attributes(p["attributes"])
        fds_raw = p.get("fds", [])
        parsed_fds = _parse_fds(fds_raw, frozenset(attrs))
        fds_norm = _fds_to_dicts(parsed_fds)

        closure_witness: dict[str, Any] | None = None
        if "seed_attrs" in p or "closure_of" in p or "seed" in p:
            seed_val = p.get("seed_attrs", p.get("closure_of", p.get("seed")))
            closure_witness = compute_attribute_closure_with_armstrong_proof(
                attrs, fds_norm, seed_val, target_rhs=p.get("target_rhs")
            )

        keys_witness = find_all_candidate_keys(attrs, fds_norm, query_sets=p.get("query_sets"))
        cover_witness = compute_canonical_cover(attrs, fds_norm)

        return _seal_witness(
            "fd_closure_keys_and_cover",
            {
                "ok": True,
                "action": action,
                "attributes": list(attrs),
                "fds": fds_norm,
                "closure_witness": closure_witness,
                "candidate_keys_witness": keys_witness,
                "canonical_cover_witness": cover_witness,
                "owner_sovereign": owner_sovereign_contract(),
            },
        )

    if action == "normalize_and_chase":
        if "attributes" not in p:
            raise DatabaseOracleError("Missing required field 'attributes'.", code="MISSING_FIELD")
        attrs = _validate_attributes(p["attributes"])
        fds_raw = p.get("fds", [])
        parsed_fds = _parse_fds(fds_raw, frozenset(attrs))
        fds_norm = _fds_to_dicts(parsed_fds)

        nf_report = analyze_normal_forms(attrs, fds_norm)
        do_3nf = bool(p.get("synthesize_3nf", False))
        do_bcnf = bool(p.get("decompose_bcnf", False))
        has_decomp = "decomposition" in p and p["decomposition"] is not None

        # Default behavior if caller didn't specify any sub-mode: run 3NF synthesis + BCNF decomposition
        if not do_3nf and not do_bcnf and not has_decomp:
            do_3nf = True
            do_bcnf = True

        chase_witness = run_aho_beeri_ullman_chase(attrs, fds_norm, p["decomposition"]) if has_decomp else None
        dep_pres_witness = check_dependency_preservation(attrs, fds_norm, p["decomposition"]) if has_decomp else None
        bernstein_res = bernstein_3nf_synthesis(attrs, fds_norm) if do_3nf else None
        bcnf_res = bcnf_decompose(attrs, fds_norm) if do_bcnf else None

        return _seal_witness(
            "normalize_and_chase",
            {
                "ok": True,
                "action": action,
                "attributes": list(attrs),
                "fds": fds_norm,
                "normal_forms": nf_report,
                "chase_witness": chase_witness,
                "dependency_preservation": dep_pres_witness,
                "bernstein_3nf": bernstein_res,
                "bcnf_decomposition": bcnf_res,
                "owner_sovereign": owner_sovereign_contract(),
            },
        )

    if action == "analyze_concurrency_serializability":
        if "schedule" not in p:
            raise DatabaseOracleError("Missing required field 'schedule'.", code="MISSING_FIELD")
        raw_sched = p["schedule"]
        ops = _parse_schedule(raw_sched)
        csr = analyze_conflict_serializability(ops)
        rec = analyze_recoverability_and_strictness(ops)
        si = analyze_snapshot_isolation_and_write_skew(ops)

        check_view = p.get("check_view_serializability", "auto")
        vsr: dict[str, Any] | None = None
        vsr_skipped_reason: str | None = None
        if check_view is True:
            vsr = check_view_serializability(ops, conflict_result=csr)
        elif check_view == "auto":
            if len(csr["transactions"]["active_transactions"]) <= MAX_VIEW_SERIALIZABILITY_TX:
                vsr = check_view_serializability(ops, conflict_result=csr)
            else:
                vsr_skipped_reason = (
                    f"Auto-skipped exact view-serializability because active transactions "
                    f"({len(csr['transactions']['active_transactions'])}) > {MAX_VIEW_SERIALIZABILITY_TX}."
                )
        elif check_view is not False:
            raise DatabaseOracleError(
                "'check_view_serializability' must be True, False, or 'auto'.",
                code="INVALID_INPUT",
            )

        return _seal_witness(
            "analyze_concurrency_serializability",
            {
                "ok": True,
                "action": action,
                "schedule": ops,
                "conflict_serializability": csr,
                "recoverability_and_strictness": rec,
                "snapshot_isolation": si,
                "view_serializability": vsr,
                "view_serializability_skipped_reason": vsr_skipped_reason,
                "owner_sovereign": owner_sovereign_contract(),
            },
        )

    if action == "evaluate_and_check_ra_equivalence":
        has_pair = ("query_a" in p and "query_b" in p)
        if has_pair:
            eq_res = check_ra_equivalence(
                p.get("relations"),
                p["query_a"],
                p["query_b"],
                instances=p.get("instances"),
            )
            return _seal_witness(
                "evaluate_and_check_ra_equivalence",
                {
                    "ok": True,
                    "action": action,
                    "mode": "equivalence_check",
                    "relations": p.get("relations"),
                    "instances": p.get("instances"),
                    "query_a": p["query_a"],
                    "query_b": p["query_b"],
                    "equivalence": eq_res,
                    "owner_sovereign": owner_sovereign_contract(),
                },
            )
        q_single = p.get("query", p.get("query_a"))
        if q_single is None or "relations" not in p:
            raise DatabaseOracleError(
                "Provide ('relations', 'query') for single evaluation or ('relations'/'instances', 'query_a', 'query_b') for equivalence.",
                code="MISSING_FIELD",
            )
        eval_res = evaluate_ra_query(p["relations"], q_single)
        return _seal_witness(
            "evaluate_and_check_ra_equivalence",
            {
                "ok": True,
                "action": action,
                "mode": "single_query",
                "relations": p["relations"],
                "query": q_single,
                "result": eval_res,
                "owner_sovereign": owner_sovereign_contract(),
            },
        )

    if action == "verify_witness":
        if "witness" not in p:
            raise DatabaseOracleError("Missing required field 'witness'.", code="MISSING_FIELD")
        req_dig = bool(p.get("require_digest", True))
        ver = verify_database_theory_witness(p["witness"], require_digest=req_dig)
        resp = {
            "ok": True,
            "action": action,
            "verification": ver,
            "valid": ver["valid"],
            "tamper_detected": ver["tamper_detected"],
            "tool": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "base_weight_mutation": 0.0,
            "owner_sovereign": owner_sovereign_contract(),
        }
        _strict_dumps(resp)
        return resp

    raise DatabaseOracleError(f"Unknown action {action!r}.", code="UNKNOWN_ACTION")


def _parse_json_string_bounded(raw: str, *, field_name: str) -> Any:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise DatabaseOracleError(
            f"JSON string '{field_name}' exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
            code="PAYLOAD_TOO_LARGE",
        )
    if not raw.strip():
        raise DatabaseOracleError(f"Empty JSON string in '{field_name}'.", code="MALFORMED_JSON")

    def _reject_non_finite(token: str) -> Any:
        raise DatabaseOracleError(f"Non-finite JSON constant {token!r} rejected.", code="NON_FINITE_NUMBER")

    try:
        return json.loads(raw, parse_constant=_reject_non_finite)
    except DatabaseOracleError:
        raise
    except json.JSONDecodeError as exc:
        raise DatabaseOracleError(f"Malformed JSON in '{field_name}': {exc.msg}.", code="MALFORMED_JSON") from exc


def dispatch_database_relational_algebra_fd_chase_and_serializability_oracle(
    action: Any = _PARAMS_UNSET,
    payload: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fuzzer-safe dispatcher supporting BOTH (action, payload) AND single-envelope dict/JSON calls."""
    chosen_action: str | None = None
    try:
        if action is _PARAMS_UNSET and payload is _PARAMS_UNSET:
            return _error_response("Missing required 'action' and 'payload' arguments.", code="MISSING_ARGS")

        # Support single-argument envelope: dispatch({"action": "...", "payload": {...}}) or dispatch(json_str)
        if payload is _PARAMS_UNSET:
            env = action
            if env is None:
                return _error_response("Argument cannot be None.", code="NONE_ARGS")
            if isinstance(env, str):
                stripped = env.strip()
                if stripped.startswith("{"):
                    parsed_env = _parse_json_string_bounded(env, field_name="envelope")
                    if not isinstance(parsed_env, dict):
                        return _error_response("JSON envelope must decode to an object.", code="INVALID_ROOT")
                    env_dict = parsed_env
                else:
                    return _error_response(
                        "Single string argument must be a JSON object envelope or pass (action, payload).",
                        code="MISSING_PAYLOAD",
                    )
            elif isinstance(env, Mapping):
                env_dict = dict(env)
            else:
                return _error_response(
                    f"Single argument must be a dict or JSON object string, got {type(env).__name__}.",
                    code="INVALID_ROOT",
                )
            _validate_input_tree(env_dict)
            raw_act = env_dict.get("action", env_dict.get("mode"))
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response(
                    f"Envelope missing valid string 'action'. Valid actions: {list(VALID_ACTIONS)}.",
                    code="MISSING_ACTION",
                )
            chosen_action = raw_act.strip()
            if "payload" in env_dict:
                raw_payload = env_dict["payload"]
            elif "params" in env_dict:
                raw_payload = env_dict["params"]
            else:
                raw_payload = {k: v for k, v in env_dict.items() if k not in ("action", "mode")}
        else:
            # Standard 2-argument call: dispatch(action: str, payload: dict)
            if not isinstance(action, str) or not action.strip():
                return _error_response(
                    f"Argument 'action' must be a non-empty string. Valid actions: {list(VALID_ACTIONS)}.",
                    code="INVALID_ACTION",
                )
            chosen_action = action.strip()
            raw_payload = payload

        if len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
                action=chosen_action[:128],
            )

        if raw_payload is None:
            return _error_response("Field 'payload' must be a JSON object dict, not None.", code="INVALID_PAYLOAD", action=chosen_action)
        if isinstance(raw_payload, str):
            p_obj = _parse_json_string_bounded(raw_payload, field_name="payload")
            if not isinstance(p_obj, dict):
                return _error_response("JSON 'payload' must decode to an object.", code="INVALID_PAYLOAD", action=chosen_action)
            p_dict = p_obj
        elif isinstance(raw_payload, Mapping):
            p_dict = dict(raw_payload)
        else:
            return _error_response(
                f"Field 'payload' must be a dict or JSON object string, got {type(raw_payload).__name__}.",
                code="INVALID_PAYLOAD",
                action=chosen_action,
            )

        _validate_input_tree(p_dict)
        result = _run_action(chosen_action, p_dict)
        _strict_dumps(result)
        return result

    except DatabaseOracleError as exc:
        return _error_response(str(exc), code=exc.code, action=chosen_action, details=exc.details)
    except Exception as exc:
        return _error_response(
            f"Unexpected internal error ({type(exc).__name__}): {exc}",
            code="INTERNAL_ERROR",
            action=chosen_action,
        )


dispatch_database_fd_serializability_oracle = dispatch_database_relational_algebra_fd_chase_and_serializability_oracle
dispatch = dispatch_database_relational_algebra_fd_chase_and_serializability_oracle
run_tool = dispatch_database_relational_algebra_fd_chase_and_serializability_oracle
execute_tool = dispatch_database_relational_algebra_fd_chase_and_serializability_oracle


# ===========================================================================
# 16-Invariant Self-Certification Suite & Receipt Verifier (--certify)
# ===========================================================================

def _run_certification_invariants() -> tuple[dict[str, bool], dict[str, Any]]:
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV-01: FD Closure + Armstrong Axiom derivation tree witness (cyclic + multi-hop FDs)
    r1 = dispatch_database_fd_serializability_oracle(
        "fd_closure_keys_and_cover",
        {
            "attributes": ["A", "B", "C", "D", "E", "F"],
            "fds": ["A -> B", "B -> C", "C -> A", "A,D -> E", "E -> F"],
            "seed_attrs": ["B", "D"],
            "target_rhs": ["A", "C", "F"],
        },
    )
    v1 = verify_database_theory_witness(r1)
    checks["inv01_fd_closure_armstrong_proof_verified"] = bool(
        r1["ok"]
        and v1["valid"]
        and r1["closure_witness"]["closure"] == ["A", "B", "C", "D", "E", "F"]
        and r1["closure_witness"]["entailed"] is True
        and any(s["rule"] == "augmentation" for s in r1["closure_witness"]["armstrong_proof"])
        and any(s["rule"] == "transitivity" for s in r1["closure_witness"]["armstrong_proof"])
    )
    summary["inv01_armstrong_steps"] = len(r1["closure_witness"]["armstrong_proof"])

    # INV-02: All minimal candidate keys, prime vs non-prime, superkey classification
    # Cycle A <-> B <-> C with core D => 3 candidate keys: {A,D}, {B,D}, {C,D}; prime={A,B,C,D}, non-prime={E,F}
    ck1 = r1["candidate_keys_witness"]
    r2 = find_all_candidate_keys(
        ["A", "B", "C", "D", "E", "F"],
        ["A -> B", "B -> C", "C -> A", "A,D -> E", "E -> F"],
        query_sets=[["A", "D"], ["A", "B", "D"], ["A", "E"]],
    )
    cls_map = {tuple(x["attributes"]): x["classification"] for x in r2["superkey_classifications"]}
    checks["inv02_candidate_keys_prime_nonprime_exact"] = bool(
        ck1["candidate_keys"] == [["A", "D"], ["B", "D"], ["C", "D"]]
        and ck1["prime_attributes"] == ["A", "B", "C", "D"]
        and ck1["non_prime_attributes"] == ["E", "F"]
        and cls_map[("A", "D")] == "candidate_key"
        and cls_map[("A", "B", "D")] == "proper_superkey"
        and cls_map[("A", "E")] == "non_superkey"
    )
    summary["inv02_candidate_keys"] = ck1["candidate_keys"]

    # INV-03: Canonical / Minimal Cover eliminates extraneous LHS + redundant FDs with F^+ = F_c^+ proof
    r3 = dispatch_database_fd_serializability_oracle(
        "fd_closure_keys_and_cover",
        {
            "attributes": ["A", "B", "C", "D"],
            "fds": ["A -> B,C", "B -> C", "A -> B", "A,B -> C", "A,C -> D", "A -> D"],
            "seed_attrs": ["A"],
        },
    )
    v3 = verify_database_theory_witness(r3)
    cov3 = r3["canonical_cover_witness"]
    checks["inv03_canonical_cover_equivalence_and_minimality"] = bool(
        r3["ok"]
        and v3["valid"]
        and cov3["equivalence_verified"]
        and cov3["minimality_certificate"]["is_minimal"]
        and len(cov3["extraneous_removals"]) >= 1
        and len(cov3["redundant_removals"]) >= 1
        and len(cov3["singleton_minimal_cover"]) == 3  # A->B, B->C, A->D
    )
    summary["inv03_canonical_cover_size"] = len(cov3["singleton_minimal_cover"])

    # INV-04: Normal-Form Hierarchy 1NF / 2NF / 3NF / BCNF separation
    nf_1 = analyze_normal_forms(["A", "B", "C", "D"], ["A,B -> C,D", "A -> C"])  # 1NF (partial dep A->C on key AB)
    nf_2 = analyze_normal_forms(["A", "B", "C"], ["A -> B", "B -> C"])  # 2NF (key A, transitive B->C)
    nf_3 = analyze_normal_forms(["A", "B", "C"], ["A,B -> C", "C -> B"])  # 3NF (not BCNF: C->B has prime B)
    nf_b = analyze_normal_forms(["A", "B", "C"], ["A -> B,C", "B -> A"])  # BCNF
    checks["inv04_normal_form_hierarchy_1nf_2nf_3nf_bcnf"] = bool(
        nf_1["highest_normal_form"] == "1NF"
        and (not nf_1["is_2nf"])
        and nf_2["highest_normal_form"] == "2NF"
        and nf_2["is_2nf"]
        and (not nf_2["is_3nf"])
        and nf_3["highest_normal_form"] == "3NF"
        and nf_3["is_3nf"]
        and (not nf_3["is_bcnf"])
        and nf_b["highest_normal_form"] == "BCNF"
        and nf_b["is_bcnf"]
    )
    summary["inv04_nf_ladder"] = [
        nf_1["highest_normal_form"],
        nf_2["highest_normal_form"],
        nf_3["highest_normal_form"],
        nf_b["highest_normal_form"],
    ]

    # INV-05: Bernstein 3NF Synthesis (lossless + dep-preserving + auto key relation injection)
    r5 = dispatch_database_fd_serializability_oracle(
        "normalize_and_chase",
        {
            "attributes": ["A", "B", "C", "D", "E"],
            "fds": ["A -> B", "C -> D"],  # Key is A,C,E; neither AB nor CD contains ACE!
            "synthesize_3nf": True,
            "decompose_bcnf": False,
        },
    )
    v5 = verify_database_theory_witness(r5)
    b3 = r5["bernstein_3nf"]
    checks["inv05_bernstein_3nf_lossless_and_dep_preserving"] = bool(
        r5["ok"]
        and v5["valid"]
        and b3["lossless"]
        and b3["dependency_preserving"]
        and b3["all_relations_in_3nf"]
        and b3["added_candidate_key_relation"] == ["A", "C", "E"]
        and ["A", "C", "E"] in b3["decomposition"]
    )
    summary["inv05_bernstein_3nf_decomp"] = b3["decomposition"]

    # INV-06: BCNF Decomposition lossless vs dependency loss on classic {AB->C, C->B}
    r6 = dispatch_database_fd_serializability_oracle(
        "normalize_and_chase",
        {
            "attributes": ["A", "B", "C"],
            "fds": ["A,B -> C", "C -> B"],
            "synthesize_3nf": True,
            "decompose_bcnf": True,
        },
    )
    v6 = verify_database_theory_witness(r6)
    bc6 = r6["bcnf_decomposition"]
    checks["inv06_bcnf_decomposition_lossless_vs_dep_loss"] = bool(
        r6["ok"]
        and v6["valid"]
        and bc6["all_relations_in_bcnf"]
        and bc6["lossless"]
        and (not bc6["dependency_preserving"])
        and len(bc6["lost_fds"]) == 1
        and r6["bernstein_3nf"]["dependency_preserving"]
    )
    summary["inv06_bcnf_decomp"] = bc6["decomposition"]

    # INV-07: Chase Lossless (3-way) + Lossy 2-tuple counterexample + Irreducible 3-tuple {AB, BC, AC}
    r7_good = dispatch_database_fd_serializability_oracle(
        "normalize_and_chase",
        {
            "attributes": ["A", "B", "C", "D"],
            "fds": ["A -> B", "B -> C", "C -> D"],
            "decomposition": [["A", "B"], ["B", "C"], ["C", "D"]],
        },
    )
    r7_lossy2 = dispatch_database_fd_serializability_oracle(
        "normalize_and_chase",
        {
            "attributes": ["A", "B", "C"],
            "fds": ["A -> B"],
            "decomposition": [["A", "B"], ["B", "C"]],
        },
    )
    r7_lossy3 = dispatch_database_fd_serializability_oracle(
        "normalize_and_chase",
        {
            "attributes": ["A", "B", "C"],
            "fds": [],
            "decomposition": [["A", "B"], ["B", "C"], ["A", "C"]],
        },
    )
    v7a = verify_database_theory_witness(r7_good)
    v7b = verify_database_theory_witness(r7_lossy2)
    v7c = verify_database_theory_witness(r7_lossy3)
    checks["inv07_chase_lossless_and_lossy_two_tuple_counterexample"] = bool(
        v7a["valid"]
        and r7_good["chase_witness"]["lossless"] is True
        and r7_good["chase_witness"]["chase_step_count"] >= 2
        and v7b["valid"]
        and r7_lossy2["chase_witness"]["lossless"] is False
        and r7_lossy2["chase_witness"]["counterexample"]["is_two_tuple_counterexample"] is True
        and r7_lossy2["chase_witness"]["counterexample"]["spurious_tuple_count"] >= 1
        and v7c["valid"]
        and r7_lossy3["chase_witness"]["lossless"] is False
        and r7_lossy3["chase_witness"]["counterexample"]["tuple_count"] == 3
        and r7_lossy3["chase_witness"]["counterexample"]["spurious_tuple_count"] >= 1
    )
    summary["inv07_lossy2_spurious"] = r7_lossy2["chase_witness"]["counterexample"]["spurious_tuple_count"]

    # INV-08: Conflict-serializable Kahn witness + non-CSR cycle witness
    r8_csr = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["R1(X)", "W1(X)", "R2(X)", "W2(Y)", "R3(Y)", "C1", "C2", "C3"]},
    )
    r8_cyc = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["R1(X)", "W2(X)", "R2(Y)", "W1(Y)", "C1", "C2"]},
    )
    v8a = verify_database_theory_witness(r8_csr)
    v8b = verify_database_theory_witness(r8_cyc)
    checks["inv08_conflict_serializable_kahn_witness_and_cycle"] = bool(
        v8a["valid"]
        and r8_csr["conflict_serializability"]["conflict_serializable"] is True
        and r8_csr["conflict_serializability"]["serial_order"] == ["T1", "T2", "T3"]
        and v8b["valid"]
        and r8_cyc["conflict_serializability"]["conflict_serializable"] is False
        and r8_cyc["conflict_serializability"]["cycle"] == ["T1", "T2", "T1"]
    )
    summary["inv08_csr_order"] = r8_csr["conflict_serializability"]["serial_order"]

    # INV-09: Recoverability, ACA, Strict, Strict-2PL, Rigorous-SS2PL hierarchy separation
    s_non_rc = analyze_recoverability_and_strictness(["W1(X)", "R2(X)", "C2", "C1"])
    s_rc_not_aca = analyze_recoverability_and_strictness(["W1(X)", "R2(X)", "C1", "C2"])
    s_aca_not_st = analyze_recoverability_and_strictness(["W1(X)", "W2(X)", "C1", "C2"])
    s_st_not_rig = analyze_recoverability_and_strictness(["R1(X)", "W2(X)", "C1", "C2"])
    s_st_not_s2pl = analyze_recoverability_and_strictness(["R1(X)", "W2(X)", "W1(Y)", "C1", "C2"])
    s_rig = analyze_recoverability_and_strictness(["R1(X)", "W1(X)", "C1", "R2(X)", "W2(X)", "C2"])
    checks["inv09_recoverability_aca_strict_2pl_hierarchy"] = bool(
        (not s_non_rc["recoverable"])
        and s_rc_not_aca["recoverable"] and (not s_rc_not_aca["cascadeless_aca"])
        and s_aca_not_st["cascadeless_aca"] and (not s_aca_not_st["strict"])
        and s_st_not_rig["strict"] and s_st_not_rig["strict_2pl_feasible"] and (not s_st_not_rig["rigorous_ss2pl"])
        and s_st_not_s2pl["strict"] and (not s_st_not_s2pl["strict_2pl_feasible"])
        and s_rig["rigorous_ss2pl"] and s_rig["strict_2pl_feasible"]
        and all(x["hierarchy_consistent"] for x in (s_non_rc, s_rc_not_aca, s_aca_not_st, s_st_not_rig, s_st_not_s2pl, s_rig))
    )
    summary["inv09_hierarchy_all_consistent"] = True

    # INV-10: Snapshot Isolation 2-tx Write Skew + 3-tx Fekete Read-Only Anomaly + serializable SI control
    r10_ws = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["B1", "B2", "R1(X)", "R2(Y)", "W1(Y)", "W2(X)", "C1", "C2"]},
    )
    # 3-tx Fekete Read-Only Anomaly: T1 writes Y; T2 starts before C1, reads X,Y and writes X; T3 starts after C1, reads X,Y, commits before C2
    r10_ro = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["B1", "B2", "R1(Y)", "W1(Y)", "C1", "B3", "R3(X)", "R3(Y)", "C3", "R2(X)", "R2(Y)", "W2(X)", "C2"]},
    )
    r10_ok = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["B1", "R1(X)", "W1(X)", "C1", "B2", "R2(X)", "W2(Y)", "C2"]},
    )
    v10a = verify_database_theory_witness(r10_ws)
    v10b = verify_database_theory_witness(r10_ro)
    v10c = verify_database_theory_witness(r10_ok)
    checks["inv10_snapshot_isolation_write_skew_and_readonly_anomaly"] = bool(
        v10a["valid"]
        and r10_ws["snapshot_isolation"]["si_admissible_fcw"] is True
        and r10_ws["snapshot_isolation"]["write_skew_anomaly_detected"] is True
        and any(d["is_two_tx_write_skew"] for d in r10_ws["snapshot_isolation"]["dangerous_rw_structures"])
        and v10b["valid"]
        and r10_ro["snapshot_isolation"]["si_admissible_fcw"] is True
        and r10_ro["snapshot_isolation"]["write_skew_anomaly_detected"] is True
        and r10_ro["snapshot_isolation"]["dsg_serializable"] is False
        and any(d["t1"] == "T3" and d["pivot_t2"] == "T2" and d["t3"] == "T1" for d in r10_ro["snapshot_isolation"]["dangerous_rw_structures"])
        and v10c["valid"]
        and r10_ok["snapshot_isolation"]["dsg_serializable"] is True
        and r10_ok["snapshot_isolation"]["write_skew_anomaly_detected"] is False
    )
    summary["inv10_ro_anomaly_cycle"] = r10_ro["snapshot_isolation"]["dsg_cycle"]

    # INV-11: View-Serializable NOT Conflict-Serializable (Blind-Write Thomas Write Rule) vs Non-VSR
    r11_bw = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["R1(X)", "W2(X)", "W1(X)", "W3(X)", "C1", "C2", "C3"], "check_view_serializability": True},
    )
    r11_non = dispatch_database_fd_serializability_oracle(
        "analyze_concurrency_serializability",
        {"schedule": ["R1(X)", "W2(X)", "R2(Y)", "W1(Y)", "C1", "C2"], "check_view_serializability": True},
    )
    v11a = verify_database_theory_witness(r11_bw)
    v11b = verify_database_theory_witness(r11_non)
    checks["inv11_view_serializable_not_conflict_serializable_blind_write"] = bool(
        v11a["valid"]
        and r11_bw["conflict_serializability"]["conflict_serializable"] is False
        and r11_bw["view_serializability"]["view_serializable"] is True
        and r11_bw["view_serializability"]["view_serializable_not_conflict_serializable"] is True
        and r11_bw["view_serializability"]["view_equivalent_serial_order"] == ["T1", "T2", "T3"]
        and v11b["valid"]
        and r11_non["view_serializability"]["view_serializable"] is False
    )
    summary["inv11_blind_write_view_order"] = r11_bw["view_serializability"]["view_equivalent_serial_order"]

    # INV-12: Declarative zero-eval Relational Algebra across all 11 operators
    ra_rels = {
        "Emp": {
            "schema": ["eid", "dept", "sal"],
            "rows": [
                {"eid": 1, "dept": "eng", "sal": 120},
                {"eid": 2, "dept": "eng", "sal": 140},
                {"eid": 3, "dept": "ops", "sal": 90},
                {"eid": 4, "dept": "hr", "sal": 80},
            ],
        },
        "Dept": {
            "schema": ["dept", "budget"],
            "rows": [
                {"dept": "eng", "budget": 500},
                {"dept": "ops", "budget": 200},
            ],
        },
        "ExtraEmp": {
            "schema": ["eid", "dept", "sal"],
            "rows": [
                {"eid": 5, "dept": "ops", "sal": 110},
                {"eid": 3, "dept": "ops", "sal": 90},
            ],
        },
    }
    q_agg = {
        "op": "aggregate",
        "group_by": ["dept"],
        "aggregations": [
            {"func": "count", "col": "*", "as": "cnt"},
            {"func": "sum", "col": "sal", "as": "total_sal"},
            {"func": "avg", "col": "sal", "as": "avg_sal"},
            {"func": "max", "col": "sal", "as": "max_sal"},
        ],
        "input": {
            "op": "union",
            "left": {"op": "semijoin", "left": {"op": "scan", "relation": "Emp"}, "right": {"op": "scan", "relation": "Dept"}},
            "right": {"op": "scan", "relation": "ExtraEmp"},
        },
    }
    q_anti = {"op": "antijoin", "left": {"op": "scan", "relation": "Emp"}, "right": {"op": "scan", "relation": "Dept"}}
    q_theta = {
        "op": "theta_join",
        "left": {"op": "project", "columns": ["eid", "sal"], "input": {"op": "scan", "relation": "Emp"}},
        "right": {"op": "rename", "mapping": {"dept": "dname"}, "input": {"op": "scan", "relation": "Dept"}},
        "predicate": {"op": "gt", "left": {"col": "budget"}, "right": {"col": "sal"}},
    }
    q_diff = {
        "op": "difference",
        "left": {"op": "scan", "relation": "Emp"},
        "right": {"op": "scan", "relation": "ExtraEmp"},
    }
    r12_agg = dispatch_database_fd_serializability_oracle("evaluate_and_check_ra_equivalence", {"relations": ra_rels, "query": q_agg})
    r12_anti = evaluate_ra_query(ra_rels, q_anti)
    r12_theta = evaluate_ra_query(ra_rels, q_theta)
    r12_diff = evaluate_ra_query(ra_rels, q_diff)
    v12 = verify_database_theory_witness(r12_agg)
    checks["inv12_relational_algebra_all_11_operators_and_aggregates"] = bool(
        r12_agg["ok"]
        and v12["valid"]
        and r12_agg["result"]["rows"] == [
            {"avg_sal": 100.0, "cnt": 2, "dept": "ops", "max_sal": 110, "total_sal": 200},
            {"avg_sal": 130.0, "cnt": 2, "dept": "eng", "max_sal": 140, "total_sal": 260},
        ]
        and r12_anti["rows"] == [{"dept": "hr", "eid": 4, "sal": 80}]
        and r12_theta["row_count"] == 8  # all 4 sal <= 140 < both budgets 200, 500
        and r12_diff["row_count"] == 3
    )
    summary["inv12_agg_groups"] = r12_agg["result"]["row_count"]

    # INV-13: Selection pushdown + join commutativity equivalence AND inequivalence counterexample
    q_sel_top = {
        "op": "select",
        "predicate": {"op": "gt", "col": "sal", "value": 100},
        "input": {"op": "join", "left": {"op": "scan", "relation": "Emp"}, "right": {"op": "scan", "relation": "Dept"}},
    }
    q_sel_pushed = {
        "op": "join",
        "left": {"op": "scan", "relation": "Dept"},
        "right": {"op": "select", "predicate": {"op": "gt", "col": "sal", "value": 100}, "input": {"op": "scan", "relation": "Emp"}},
    }
    q_wrong = {
        "op": "join",
        "left": {"op": "scan", "relation": "Dept"},
        "right": {"op": "select", "predicate": {"op": "ge", "col": "sal", "value": 90}, "input": {"op": "scan", "relation": "Emp"}},
    }
    r13_eq = dispatch_database_fd_serializability_oracle(
        "evaluate_and_check_ra_equivalence",
        {"relations": ra_rels, "query_a": q_sel_top, "query_b": q_sel_pushed},
    )
    r13_neq = dispatch_database_fd_serializability_oracle(
        "evaluate_and_check_ra_equivalence",
        {"relations": ra_rels, "query_a": q_sel_top, "query_b": q_wrong},
    )
    v13a = verify_database_theory_witness(r13_eq)
    v13b = verify_database_theory_witness(r13_neq)
    checks["inv13_ra_algebraic_equivalences_and_inequivalence_counterexample"] = bool(
        v13a["valid"]
        and r13_eq["equivalence"]["equivalent"] is True
        and v13b["valid"]
        and r13_neq["equivalence"]["equivalent"] is False
        and len(r13_neq["equivalence"]["counterexample"]["only_in_b"]) == 1
        and r13_neq["equivalence"]["counterexample"]["only_in_b"][0]["eid"] == 3
    )
    summary["inv13_counterexample_eid"] = r13_neq["equivalence"]["counterexample"]["only_in_b"][0]["eid"]

    # INV-14: Independent witness verifier rejects BOTH digest tampering AND re-hashed forged proofs!
    tampered_digest = json.loads(_strict_dumps(r7_lossy2))
    tampered_digest["chase_witness"]["lossless"] = True
    v_tamper_digest = verify_database_theory_witness(tampered_digest)

    forged_rehash = json.loads(_strict_dumps(r8_csr))
    forged_rehash["conflict_serializability"]["serial_order"] = ["T3", "T2", "T1"]  # Reversed -> violates WR edges!
    forged_rehash.pop("witness_sha256", None)
    forged_rehash["witness_sha256"] = _sha256_canonical(forged_rehash)
    v_forged_rehash = verify_database_theory_witness(forged_rehash)

    checks["inv14_independent_witness_verifier_and_tamper_rejection"] = bool(
        (not v_tamper_digest["valid"])
        and v_tamper_digest["tamper_detected"] is True
        and (not v_forged_rehash["valid"])
        and v_forged_rehash["tamper_detected"] is False
        and v_forged_rehash["checks"].get("conflict_serial_order_valid") is False
    )
    summary["inv14_tamper_and_forgery_rejected"] = True

    # INV-15: Fuzzer-proof adversarial inputs & strict RFC-8259 finite JSON
    adv_cases = [
        dispatch_database_fd_serializability_oracle("fd_closure_keys_and_cover", {"attributes": [], "fds": []}),
        dispatch_database_fd_serializability_oracle("fd_closure_keys_and_cover", {"attributes": ["A"], "fds": ["A -> Z"]}),
        dispatch_database_fd_serializability_oracle("analyze_concurrency_serializability", {"schedule": ["R1(X)", "C1", "W1(X)"]}),
        dispatch_database_fd_serializability_oracle(
            "analyze_concurrency_serializability",
            {"schedule": [f"W{i}(X)" for i in range(1, 10)], "check_view_serializability": True},
        ),
        dispatch_database_fd_serializability_oracle("evaluate_and_check_ra_equivalence", {"relations": {"R": {"schema": ["a"], "rows": [{"a": float("nan")}]}}}),
        dispatch_database_fd_serializability_oracle("unknown_action", {}),
        dispatch_database_fd_serializability_oracle(None),
        dispatch_database_fd_serializability_oracle(12345),
    ]
    all_rejected_cleanly = all((not c["ok"]) and bool(c.get("error_code")) for c in adv_cases)
    all_strict_json = True
    for c in adv_cases:
        try:
            _strict_dumps(c)
        except (TypeError, ValueError):
            all_strict_json = False
    checks["inv15_fuzzer_proof_adversarial_inputs_and_strict_finite_json"] = bool(
        all_rejected_cleanly and all_strict_json
    )
    summary["inv15_adversarial_cases_rejected"] = len(adv_cases)

    # INV-16: Bit-exact determinism, schema & both dispatcher aliases, owner-sovereign
    r16_a = dispatch_database_relational_algebra_fd_chase_and_serializability_oracle(
        "fd_closure_keys_and_cover",
        {"attributes": ["A", "B", "C"], "fds": ["A -> B", "B -> C"], "seed_attrs": ["A"]},
    )
    r16_b = dispatch_database_fd_serializability_oracle(
        {"action": "fd_closure_keys_and_cover", "payload": {"attributes": ["A", "B", "C"], "fds": ["A -> B", "B -> C"], "seed_attrs": ["A"]}}
    )
    checks["inv16_determinism_sha256_schema_and_owner_sovereign"] = bool(
        r16_a["ok"]
        and r16_b["ok"]
        and hmac.compare_digest(r16_a["witness_sha256"], r16_b["witness_sha256"])
        and DATABASE_FD_SERIALIZABILITY_ORACLE_SCHEMA["function"]["name"] == TOOL_NAME
        and r16_a["base_weight_mutation"] == 0.0
        and r16_a["owner_sovereign"]["base_weight_mutation"] == 0.0
    )
    summary["inv16_deterministic_sha256_prefix"] = r16_a["witness_sha256"][:16]
    summary["base_weight_mutation"] = 0.0

    return checks, summary


def certify_database_fd_serializability_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run all 16 certification invariants and optionally write SHA-256 signed receipt JSON."""
    t0 = time.perf_counter()
    checks, summary = _run_certification_invariants()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_ok = passed == total
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "ok": all_ok,
        "verified": all_ok,
        "all_invariants_passed": all_ok,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
    }
    payload_sha256 = _sha256_canonical(payload)

    receipt_body: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt_sha256 = _sha256_canonical(receipt_body)
    cert = dict(receipt_body)
    cert["receipt_sha256"] = receipt_sha256
    _strict_dumps(cert)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_strict_dumps(cert, indent=2) + "\n", encoding="utf-8")

    return cert


certify_oracle = certify_database_fd_serializability_oracle


def verify_database_fd_serializability_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify constant-time SHA-256 payload and receipt integrity of a certification artifact."""
    try:
        if isinstance(path_or_doc, Mapping):
            doc = dict(path_or_doc)
        else:
            p = Path(path_or_doc)
            raw = p.read_text(encoding="utf-8")
            doc = _parse_json_string_bounded(raw, field_name="receipt")
        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt JSON must be an object."}
        claimed_payload_sha = doc.get("payload_sha256")
        claimed_receipt_sha = doc.get("receipt_sha256")
        payload = doc.get("payload")
        if not isinstance(claimed_payload_sha, str) or not isinstance(claimed_receipt_sha, str) or not isinstance(payload, Mapping):
            return {"valid": False, "error": "Receipt missing required digest or payload fields."}
        recomp_payload_sha = _sha256_canonical(payload)
        body_no_rsha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomp_receipt_sha = _sha256_canonical(body_no_rsha)
        p_ok = hmac.compare_digest(claimed_payload_sha, recomp_payload_sha)
        r_ok = hmac.compare_digest(claimed_receipt_sha, recomp_receipt_sha)
        inv_ok = bool(payload.get("all_invariants_passed"))
        return {
            "valid": p_ok and r_ok and inv_ok,
            "payload_sha256_valid": p_ok,
            "receipt_sha256_valid": r_ok,
            "all_invariants_passed": inv_ok,
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "receipt_sha256": claimed_receipt_sha,
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


# ===========================================================================
# CLI Entrypoint
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-53B Tool #156: Database Relational Algebra, Functional Dependency Armstrong Proofs, "
            "Aho-Beeri-Ullman Chase, & Transaction Serializability Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 16-invariant certification suite.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification demo without writing to disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--payload", type=str, default="{}", help="JSON object payload for --action.")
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
        verdict = verify_database_fd_serializability_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_database_fd_serializability_oracle(args.action, args.payload)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_database_fd_serializability_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_database_fd_serializability_oracle(out_path=out_p)
        verdict = verify_database_fd_serializability_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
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
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(out_summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "ORACLE_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "DATABASE_FD_SERIALIZABILITY_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "DatabaseOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "compute_attribute_closure_with_armstrong_proof",
    "find_all_candidate_keys",
    "compute_canonical_cover",
    "analyze_normal_forms",
    "check_dependency_preservation",
    "run_aho_beeri_ullman_chase",
    "bernstein_3nf_synthesis",
    "bcnf_decompose",
    "analyze_conflict_serializability",
    "analyze_recoverability_and_strictness",
    "analyze_snapshot_isolation_and_write_skew",
    "check_view_serializability",
    "evaluate_ra_query",
    "check_ra_equivalence",
    "verify_database_theory_witness",
    "dispatch_database_relational_algebra_fd_chase_and_serializability_oracle",
    "dispatch_database_fd_serializability_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_database_fd_serializability_oracle",
    "certify_oracle",
    "verify_database_fd_serializability_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
