#!/usr/bin/env python3
"""Wave-48C — Tool #131 / Engine #85:
Edmonds General Blossom Matching, Matroid Intersection, Hungarian Weighted Bipartite
Matching, Fujishige-Wolfe Submodular Minimization & Chu-Liu/Edmonds Spanning
Arborescence Primal-Dual Witness Oracle
(`matroid_intersection_submodular_and_matching_witness_oracle.py`).

100% deterministic, zero-fabrication combinatorial optimization oracle built purely on
Python stdlib + NumPy ONLY (ZERO SciPy, ZERO NetworkX, ZERO eval/exec/compile/
__import__/pickle/marshal/yaml/subprocess/network; strict fail-closed input & resource
caps; constant-time SHA-256 receipt sealing; strict RFC-8259 finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path; Owner-Sovereign
`base_weight_mutation == 0.0`).

Five Deep Deterministic Primal-Dual Actions (Zero Stubs):
  1. `edmonds_blossom_matching_with_tutte_berge_witness`:
     - Exact Edmonds blossom-shrinking maximum cardinality matching on arbitrary
       non-bipartite graphs (odd cycles, Petersen graph, arbitrarily nested blossoms)
       via recursive blossom contraction and path lifting.
     - Explicit Gallai-Edmonds decomposition (D, A, C) and Tutte-Berge dual barrier
       certificate U = A independently verified by connected-component analysis of
       G - U: |M| == (|V| + |U| - odd(G - U)) / 2 (`exact_duality_gap == 0`).

  2. `matroid_intersection_with_minimax_witness`:
     - Exact unweighted (max-cardinality) and weighted (max-weight / max-weight
       max-cardinality) Matroid Intersection over graphic, partition, and uniform
       matroids (e.g. rainbow spanning trees, bounded-degree forests, directed
       arborescences as graphic cap head-partition) via shortest augmenting paths
       in the exchange digraph with exact rational arithmetic (`Fraction`).
     - Emits BOTH the optimal common independent set I AND:
       * Unweighted / cardinality minimax certificate: explicit dual partition U <= E
         independently verifying |I| == r_1(U) + r_2(E \\ U) (`exact_duality_gap == 0`).
       * Weighted certificate: exact Frank weight-splitting (w^(1), w^(2)) with
         w^(1) + w^(2) == w (plus optional cardinality shift for max-card mode),
         independently verified by running the exact Matroid Greedy algorithm on
         (M_1, w^(1)) and (M_2, w^(2)) (`exact_duality_gap == 0`).

  3. `weighted_bipartite_hungarian_dual_cert`:
     - Exact integer/rational O(N^3) Hungarian / Jonker-Volgenant maximum-weight
       (or minimum-cost) bipartite matching supporting square, rectangular, sparse,
       perfect, and optional-unmatched (`maximum_weight`) matchings in exact
       `Fraction` arithmetic.
     - Explicit dual vertex potentials (u, v) independently verified for zero dual
       violation (u_i + v_j >= w_ij for all edges; u_i, v_j >= 0 for optional mode)
       and exact zero duality gap (sum u_i + sum v_j == sum_{(i,j) in M} w_ij).
     - On infeasible sparse perfect-matching instances, emits an explicit Hall's
       Marriage Theorem violated witness S <= L with |N(S)| < |S|.

  4. `submodular_minimization_fujishige_wolfe`:
     - Exact Lovasz extension + Fujishige-Wolfe Minimum-Norm-Point (MNP) algorithm
       over the Edmonds base polytope B(f) for graph cuts, weighted coverage shifts,
       matroid rank shifts (densest subgraph / arboricity), positive-definite
       log-determinant shifts, and explicit value tables.
     - Verifies exact submodularity diminishing-returns inequalities, exact Lovasz
       extension identities, and an explicit self-contained dual base-polytope
       certificate x* = sum_k lambda_k b^(k) in B(f - f(empty)) (with recorded
       Edmonds greedy permutations independently re-evaluated) verifying
       f(S*) >= f(empty) + x*(S*) >= f(empty) + x*^-(V) with near-zero gap.

  5. `edmonds_arborescence_chu_liu_witness`:
     - Exact minimum-weight (or maximum-weight) spanning arborescence rooted at r
       via Chu-Liu / Edmonds cycle contraction & reverse unwinding in exact
       `Fraction` arithmetic (handling nested cycle contractions and negative weights).
     - Emits an explicit dual laminar-family packing certificate (L, y) independently
       verified for strict laminarity, zero arc dual violation, exact complementary
       slackness (|delta^-(S) cap T| == 1 for all S in L, every arc in T tight), and
       exact zero duality gap (`sum c_a == sum y_S`).
     - On unreachable/disconnected graphs, emits an explicit directed cut
       infeasibility witness S <= V \\ {r} with delta^-(S) == empty.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from collections import deque
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "matroid_intersection_submodular_and_matching_witness_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-48C"
TOOL_NUMBER = 131
ENGINE_NUMBER = 85
SUPER_ENGINE_NUMBER = 85
ENGINE_ID = "super_engine_85"
SCHEMA_VERSION = "exocore.matroid_matching_submodular.v1"
RECEIPT_SCHEMA_VERSION = "exocore.matroid_matching_submodular_receipt.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "matroid_matching_submodular_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "edmonds_blossom_matching_with_tutte_berge_witness",
    "matroid_intersection_with_minimax_witness",
    "weighted_bipartite_hungarian_dual_cert",
    "submodular_minimization_fujishige_wolfe",
    "edmonds_arborescence_chu_liu_witness",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 20
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e12
MAX_SAFE_INT = 1_000_000_000

# Per-engine combinatorial caps so fuzzer never hangs or OOMs
MAX_MATCHING_NODES = 120
MAX_MATCHING_EDGES = 4_000

MAX_MATROID_NODES = 80
MAX_MATROID_ELEMENTS = 160

MAX_HUNGARIAN_DIM = 80
MAX_HUNGARIAN_EDGES = 6_400

MAX_SUBMODULAR_N = 24
MAX_SUBMODULAR_EXPLICIT_N = 12
MAX_SUBMODULAR_ITERS = 500
MAX_SUBMODULAR_EDGES = 600
MAX_SUBMODULAR_UNIVERSE = 128

MAX_ARBORESCENCE_NODES = 100
MAX_ARBORESCENCE_EDGES = 3_000

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "base_weight_mutation": 0.0,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/var/root",
    "/private/etc",
    "/.ssh/",
)


class CombinatorialOracleError(ValueError):
    """Fail-closed validation or numerical guard error."""


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

MATROID_MATCHING_SUBMODULAR_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-48C Tool #131 / Engine #85: "
            "Edmonds General Blossom Matching with Tutte-Berge / Gallai-Edmonds Witness, "
            "Exact Unweighted & Weighted Matroid Intersection with Edmonds Minimax & Frank "
            "Weight-Splitting Duals, Exact Rational Hungarian Bipartite Matching with Zero-Gap "
            "Potentials, Fujishige-Wolfe Submodular Minimization with Lovasz Extension & Base-"
            "Polytope Certificate, and Chu-Liu/Edmonds Spanning Arborescence with Laminar-Family "
            "Dual Packing (pure stdlib + NumPy ONLY; strict finite allow_nan=False JSON; "
            "Owner-Sovereign base_weight_mutation == 0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Combinatorial primal-dual witness action to execute (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`edmonds_blossom_matching_with_tutte_berge_witness` -> {preset?, num_nodes?, edges?}; "
                        "`matroid_intersection_with_minimax_witness` -> {preset?, num_nodes?, edges?, "
                        "matroid1_type?, matroid2_type?, capacities?, capacities1?, capacities2?, "
                        "uniform_rank1?, uniform_rank2?, objective?, root?}; "
                        "`weighted_bipartite_hungarian_dual_cert` -> {preset?, weight_matrix?, cost_matrix?, "
                        "left_nodes?, right_nodes?, edges?, sense?, matching_type?}; "
                        "`submodular_minimization_fujishige_wolfe` -> {preset?, function_type?, num_elements?, "
                        "edges?, modular_weights?, directed?, source?, sink?, sets?, universe_weights?, "
                        "element_costs?, matroid_type?, matroid_nodes?, matroid_edges?, rank_scale?, "
                        "values?, kernel_matrix?, jitter?, max_iters?, tol?, verify_exhaustive?, "
                        "lovasz_probe_point?}; "
                        "`edmonds_arborescence_chu_liu_witness` -> {preset?, num_nodes?, root?, edges?, sense?}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

TOOL_SCHEMA = MATROID_MATCHING_SUBMODULAR_SCHEMA
OPENAI_TOOL_SCHEMA = MATROID_MATCHING_SUBMODULAR_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(MATROID_MATCHING_SUBMODULAR_SCHEMA)


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Exact Fraction Helpers & Fail-Closed Input Guards
# ---------------------------------------------------------------------------

def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _sanitize_strict_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise CombinatorialOracleError("Output exceeded maximum JSON nesting depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Fraction):
        val = float(obj)
        if not math.isfinite(val):
            raise CombinatorialOracleError("Non-finite Fraction conversion in output.")
        return val
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise CombinatorialOracleError(f"Non-finite float {val!r} rejected for strict JSON.")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_strict_json(x, _depth + 1) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(x, _depth + 1) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_strict_json(x, _depth + 1) for x in sorted(obj)]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_strict_json(v, _depth + 1)
        return out
    raise CombinatorialOracleError(f"Unsupported type in strict JSON output: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _check_input_tree(obj: Any) -> None:
    """Iterative fail-closed structural & finiteness guard against deep/huge/NaN payloads."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise CombinatorialOracleError(f"Input nesting depth exceeded {MAX_NESTING_DEPTH}.")
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise CombinatorialOracleError(f"Input node count exceeded {MAX_TOTAL_PARAM_NODES}.")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > MAX_SAFE_INT:
                raise CombinatorialOracleError(f"Integer magnitude exceeded {MAX_SAFE_INT}.")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv):
                raise CombinatorialOracleError("Non-finite float (NaN/Inf) rejected.")
            if abs(fv) > MAX_SAFE_MAGNITUDE:
                raise CombinatorialOracleError(f"Float magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
            continue
        if isinstance(cur, str):
            if "\x00" in cur:
                raise CombinatorialOracleError("NUL byte in string rejected.")
            if len(cur) > MAX_STRING_LEN:
                raise CombinatorialOracleError(f"String length exceeded {MAX_STRING_LEN}.")
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise CombinatorialOracleError("Sequence exceeds maximum allowed length.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise CombinatorialOracleError("Mapping exceeds maximum allowed size.")
            for k, v in cur.items():
                if not isinstance(k, (str, int)):
                    raise CombinatorialOracleError(f"Invalid mapping key type: {type(k).__name__}")
                stack.append((k, depth + 1))
                stack.append((v, depth + 1))
            continue
        raise CombinatorialOracleError(f"Unsupported input type: {type(cur).__name__}")


def _to_exact_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CombinatorialOracleError(f"'{name}' must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise CombinatorialOracleError(f"'{name}' must be >= {min_val}, got {iv}.")
    if max_val is not None and iv > max_val:
        raise CombinatorialOracleError(f"'{name}' must be <= {max_val}, got {iv}.")
    return iv


def _to_exact_fraction(val: Any, name: str) -> Fraction:
    if isinstance(val, bool):
        raise CombinatorialOracleError(f"'{name}' must be numeric/rational, got bool.")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if abs(iv) > MAX_SAFE_INT:
            raise CombinatorialOracleError(f"'{name}' integer magnitude exceeded {MAX_SAFE_INT}.")
        return Fraction(iv)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
            raise CombinatorialOracleError(f"'{name}' must be a finite bounded number.")
        return Fraction(str(fv)).limit_denominator(1_000_000)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64:
            raise CombinatorialOracleError(f"'{name}' invalid rational string.")
        try:
            fr = Fraction(s)
        except Exception as exc:
            raise CombinatorialOracleError(f"'{name}' invalid rational literal {val!r}: {exc}") from exc
        if abs(fr) > MAX_SAFE_MAGNITUDE:
            raise CombinatorialOracleError(f"'{name}' rational magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
        return fr
    raise CombinatorialOracleError(f"'{name}' must be numeric or rational string, got {type(val).__name__}.")


def _to_finite_float(
    val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise CombinatorialOracleError(f"'{name}' must be a finite number, got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
        raise CombinatorialOracleError(f"'{name}' must be finite and bounded.")
    if min_val is not None and fv < min_val:
        raise CombinatorialOracleError(f"'{name}' must be >= {min_val}, got {fv}.")
    if max_val is not None and fv > max_val:
        raise CombinatorialOracleError(f"'{name}' must be <= {max_val}, got {fv}.")
    return fv


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _validate_safe_out_path(path: Path) -> Path:
    s = str(path)
    if "\x00" in s:
        raise CombinatorialOracleError("NUL byte in output path rejected.")
    resolved = path.resolve()
    rs = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in rs:
            raise CombinatorialOracleError(f"Refusing to write to sensitive path fragment: {frag}")
    return resolved


def _finalize_ok(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
    out = {
        "ok": True,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "mode": action,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "elapsed_ms": elapsed_ms,
    }
    out.update(body)
    clean = _sanitize_strict_json(out)
    # Self-verify strict finite RFC-8259 JSON serialization on every return path
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


def _finalize_error(
    message: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    out = {
        "ok": False,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "mode": action,
        "error_code": error_code,
        "error": _truncate_err(message),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_strict_json(out)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_strict_json(payload)
    payload_bytes = json.dumps(clean_payload, sort_keys=True, allow_nan=False).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    receipt_body = json.dumps(receipt, sort_keys=True, allow_nan=False).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_body).hexdigest()
    return _sanitize_strict_json(receipt)


def verify_matroid_matching_submodular_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident canonical SHA-256 hashes of a certification receipt."""
    try:
        if isinstance(path_or_doc, Mapping):
            doc = dict(path_or_doc)
        else:
            p = Path(path_or_doc)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Unexpected receipt schema_version: {doc.get('schema_version')!r}"}
        payload = doc.get("payload")
        if not isinstance(payload, dict):
            return {"valid": False, "error": "Receipt missing payload object."}
        stored_payload_sha = str(doc.get("payload_sha256", ""))
        stored_receipt_sha = str(doc.get("receipt_sha256", ""))

        recomputed_payload_sha = hashlib.sha256(
            json.dumps(_sanitize_strict_json(payload), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()
        doc_no_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomputed_receipt_sha = hashlib.sha256(
            json.dumps(_sanitize_strict_json(doc_no_sig), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, recomputed_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, recomputed_receipt_sha)
        invs_ok = bool(payload.get("all_invariants_passed", False))
        bw_ok = float(payload.get("base_weight_mutation", -1.0)) == 0.0
        valid = bool(payload_match and receipt_match and invs_ok and bw_ok)
        return _sanitize_strict_json({
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invs_ok,
            "base_weight_mutation_zero": bw_ok,
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "payload_sha256": recomputed_payload_sha,
            "receipt_sha256": recomputed_receipt_sha,
        })
    except Exception as exc:
        return {"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")}


# ===========================================================================
# ACTION 1: EDMONDS GENERAL BLOSSOM MATCHING + TUTTE-BERGE / GALLAI-EDMONDS
# ===========================================================================

def _blossom_presets() -> dict[str, dict[str, Any]]:
    # 1. Petersen graph: 10 vertices, 15 edges, 3-regular non-bipartite, |M|=5
    petersen_edges = [
        [0, 1], [1, 2], [2, 3], [3, 4], [4, 0],  # outer 5-cycle
        [5, 7], [7, 9], [9, 6], [6, 8], [8, 5],  # inner 5-star
        [0, 5], [1, 6], [2, 7], [3, 8], [4, 9],  # spokes
    ]
    # 2. Nested blossom (depth >= 2): forces contracting an inner triangle {2,3,4}
    #    inside an outer odd cycle {0,1,{2,3,4},5,6}, then augmenting out of vertex 1
    #    through an outer blossom to exposed vertex 9!
    #    Wait: let's construct a graph where greedy initial matching misses the max
    #    matching, OR where Edmonds MUST contract nested blossoms during augmentation.
    #    Even better: a 12-vertex nested blossom gadget + 11-vertex nested blossom!
    nested_blossom_edges = [
        # Outer stem and cycle 1 (inner 5-cycle {2,3,4,5,6})
        [0, 1], [1, 2],
        [2, 3], [3, 4], [4, 5], [5, 6], [6, 2],
        # Outer blossom wrapping {2,3,4,5,6} via 0-1-2 and 4-7-8-0
        [4, 7], [7, 8], [8, 0],
        # Third level wrapping via 8-9-10-1
        [8, 9], [9, 10], [10, 1],
        # Escape edge from inner odd vertex 5 to leaf 11
        [5, 11],
        # Extra leaf from 9 to 12 creating dual structure
        [9, 12],
    ]
    # 3. Tutte-Berge barrier graph with |U|=2, odd components D (triangle + 5-cycle + 2 singletons),
    #    and even component C (K_4 / 4-cycle) attached to U:
    #    U = {0, 1}
    #    Odd comp 1 (triangle): {2, 3, 4}, connected to 0
    #    Odd comp 2 (5-cycle): {5, 6, 7, 8, 9}, connected to 0 and 1
    #    Odd comp 3 (singleton): {10}, connected to 1
    #    Odd comp 4 (singleton): {11}, connected to 0 and 1
    #    Odd comp 5 (triangle): {12, 13, 14}, connected to 1
    #    Even comp C (4-cycle with chord): {15, 16, 17, 18}, connected to 0 and 1
    #    n = 19, |U| = 2, odd(G - U) = 5 -> |M| = (19 + 2 - 5)/2 = 8!
    tutte_barrier_edges = [
        # Triangle 1: {2,3,4}
        [2, 3], [3, 4], [4, 2], [0, 2], [0, 3],
        # 5-cycle: {5,6,7,8,9}
        [5, 6], [6, 7], [7, 8], [8, 9], [9, 5], [0, 5], [1, 7],
        # Singletons {10}, {11}
        [1, 10], [0, 11], [1, 11],
        # Triangle 2: {12,13,14}
        [12, 13], [13, 14], [14, 12], [1, 12],
        # Even component C: {15,16,17,18}
        [15, 16], [16, 17], [17, 18], [18, 15], [15, 17],
        [0, 15], [1, 18],
    ]
    # 4. Odd cycle C5
    c5_edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]
    # 5. Complete graph K7
    k7_edges = [[i, j] for i in range(7) for j in range(i + 1, 7)]
    # 6. Bipartite K_{3,3}
    k33_edges = [[i, 3 + j] for i in range(3) for j in range(3)]
    return {
        "petersen": {"num_nodes": 10, "edges": petersen_edges},
        "nested_blossom": {"num_nodes": 13, "edges": nested_blossom_edges},
        "tutte_claw_barrier": {"num_nodes": 19, "edges": tutte_barrier_edges},
        "odd_cycle_c5": {"num_nodes": 5, "edges": c5_edges},
        "complete_k7": {"num_nodes": 7, "edges": k7_edges},
        "bipartite_k33": {"num_nodes": 6, "edges": k33_edges},
    }


def _lift_even_cycle_path(cycle: list[int], j: int) -> list[int]:
    """Return even-length alternating path from cycle[0] (base) to cycle[j] inside odd cycle.

    In `cycle = [c_0, c_1, ..., c_{2k}]`, matched edges are (c_1, c_2), (c_3, c_4), ..., (c_{2k-1}, c_{2k}).
    - If j is even: [c_0, c_1, ..., c_j] starts with unmatched (c_0, c_1) and ends with matched (c_{j-1}, c_j).
    - If j is odd:  [c_0, c_{2k}, c_{2k-1}, ..., c_j] starts with unmatched (c_0, c_{2k}) and ends with matched.
    """
    if j == 0:
        return [cycle[0]]
    if j % 2 == 0:
        return cycle[: j + 1]
    return [cycle[0]] + list(reversed(cycle[j:]))


def _edmonds_search_recursive(
    n: int,
    adj: list[list[int]],
    match: list[int],
    depth: int = 0,
) -> tuple[list[int] | None, tuple[set[int], set[int], set[int]] | None, int, int]:
    """Exact Edmonds 1965 recursive blossom-contraction alternating forest search.

    Returns:
      (augmenting_path_or_None, gallai_edmonds_DAC_or_None, blossoms_contracted, max_depth_reached)
    If an augmenting path exists, returns (path, None, blossoms, max_depth).
    If no augmenting path exists, returns (None, (D, A, C), blossoms, max_depth) where
    (D, A, C) is the EXACT Gallai-Edmonds decomposition of the current graph.
    """
    label = [0] * n  # 0 = unvisited, +1 = EVEN (outer), -1 = ODD (inner)
    parent = [-1] * n
    root = [-1] * n
    q: deque[int] = deque()

    for v in range(n):
        if match[v] == -1:
            label[v] = 1
            root[v] = v
            q.append(v)

    while q:
        u = q.popleft()
        for v in adj[u]:
            if label[v] == 0:
                w = match[v]
                if w == -1:
                    # Should not occur because all exposed vertices start with label == 1
                    raise CombinatorialOracleError("Internal invariant violation: unvisited exposed vertex.")
                label[v] = -1
                parent[v] = u
                root[v] = root[u]
                label[w] = 1
                parent[w] = v
                root[w] = root[u]
                q.append(w)
            elif label[v] == 1:
                if root[u] != root[v]:
                    # Found an M-augmenting path between two distinct alternating trees!
                    path_u: list[int] = []
                    cur = u
                    while cur != -1:
                        path_u.append(cur)
                        cur = parent[cur]
                    path_u.reverse()
                    path_v: list[int] = []
                    cur = v
                    while cur != -1:
                        path_v.append(cur)
                        cur = parent[cur]
                    return (path_u + path_v, None, 0, depth)

                # Same tree -> odd cycle (blossom)! Trace LCA of u and v.
                anc_u: list[int] = []
                anc_pos: dict[int, int] = {}
                cur = u
                while cur != -1:
                    anc_pos[cur] = len(anc_u)
                    anc_u.append(cur)
                    cur = parent[cur]
                path_v_to_b: list[int] = []
                cur = v
                while cur not in anc_pos:
                    path_v_to_b.append(cur)
                    cur = parent[cur]
                b = cur
                path_u_to_b = anc_u[: anc_pos[b] + 1]
                # Cycle in exact cyclic order: [b = c_0, c_1, ..., u, v, ..., c_{2k}]
                cycle = list(reversed(path_u_to_b)) + path_v_to_b
                if len(cycle) < 3 or len(cycle) % 2 == 0:
                    raise CombinatorialOracleError(f"Internal invariant violation: blossom length {len(cycle)} not odd >= 3.")
                cycle_set = set(cycle)
                cycle_pos = {node: idx for idx, node in enumerate(cycle)}

                # Build contracted graph G' = G / cycle
                old_to_new: dict[int, int] = {}
                new_to_old: list[int] = []
                for x in range(n):
                    if x not in cycle_set:
                        old_to_new[x] = len(new_to_old)
                        new_to_old.append(x)
                b_new = len(new_to_old)
                n_new = b_new + 1

                adj_sets: list[set[int]] = [set() for _ in range(n_new)]
                # For each external vertex x_new adjacent to cycle, record which c in cycle it touches
                # (prefer unmatched edge contact if x_new != match_new[b_new])
                contact_in_cycle: dict[int, int] = {}
                for x in range(n):
                    if x in cycle_set:
                        for y in adj[x]:
                            if y not in cycle_set:
                                yn = old_to_new[y]
                                adj_sets[b_new].add(yn)
                                adj_sets[yn].add(b_new)
                                if yn not in contact_in_cycle or (match[b] == y and x != b):
                                    # Keep deterministic contact; note for unmatched edges yn != map(match[b])
                                    if yn not in contact_in_cycle:
                                        contact_in_cycle[yn] = x
                    else:
                        xn = old_to_new[x]
                        for y in adj[x]:
                            if y not in cycle_set:
                                adj_sets[xn].add(old_to_new[y])

                adj_new = [sorted(s) for s in adj_sets]
                match_new = [-1] * n_new
                for x in range(n):
                    if x not in cycle_set and match[x] != -1:
                        mx = match[x]
                        if mx in cycle_set:
                            # Only the blossom base b can be matched outside cycle
                            match_new[old_to_new[x]] = b_new
                            match_new[b_new] = old_to_new[x]
                        else:
                            match_new[old_to_new[x]] = old_to_new[mx]

                sub_path, sub_dac, sub_blossoms, sub_max_depth = _edmonds_search_recursive(
                    n_new, adj_new, match_new, depth=depth + 1
                )
                total_blossoms = 1 + sub_blossoms
                best_depth = max(depth + 1, sub_max_depth)

                if sub_path is None:
                    assert sub_dac is not None
                    d_sub, a_sub, c_sub = sub_dac
                    # Uncontract b_new back into D (b_new is reachable by even path from exposed root!)
                    d_full: set[int] = set()
                    a_full: set[int] = set()
                    c_full: set[int] = set()
                    for xn in d_sub:
                        if xn == b_new:
                            d_full.update(cycle_set)
                        else:
                            d_full.add(new_to_old[xn])
                    for xn in a_sub:
                        if xn == b_new:
                            d_full.update(cycle_set)
                        else:
                            a_full.add(new_to_old[xn])
                    for xn in c_sub:
                        if xn == b_new:
                            d_full.update(cycle_set)
                        else:
                            c_full.add(new_to_old[xn])
                    return (None, (d_full, a_full, c_full), total_blossoms, best_depth)

                # Lift augmenting path sub_path through the odd cycle!
                if b_new not in sub_path:
                    lifted = [new_to_old[xn] for xn in sub_path]
                    return (lifted, None, total_blossoms, best_depth)

                idx = sub_path.index(b_new)
                last_idx = len(sub_path) - 1
                if idx == 0:
                    nxt = sub_path[1]
                    c_contact = contact_in_cycle[nxt]
                    seg = _lift_even_cycle_path(cycle, cycle_pos[c_contact])
                    lifted = seg + [new_to_old[xn] for xn in sub_path[1:]]
                elif idx == last_idx:
                    prv = sub_path[last_idx - 1]
                    c_contact = contact_in_cycle[prv]
                    seg = list(reversed(_lift_even_cycle_path(cycle, cycle_pos[c_contact])))
                    lifted = [new_to_old[xn] for xn in sub_path[:-1]] + seg
                elif idx % 2 == 1:
                    # Edge (sub_path[idx-1], b_new) is UNMATCHED; (b_new, sub_path[idx+1]) is MATCHED (at b=c_0)
                    prv = sub_path[idx - 1]
                    c_contact = contact_in_cycle[prv]
                    seg = list(reversed(_lift_even_cycle_path(cycle, cycle_pos[c_contact])))
                    lifted = (
                        [new_to_old[xn] for xn in sub_path[:idx]]
                        + seg
                        + [new_to_old[xn] for xn in sub_path[idx + 1 :]]
                    )
                else:
                    # Edge (sub_path[idx-1], b_new) is MATCHED (at b=c_0); (b_new, sub_path[idx+1]) is UNMATCHED
                    nxt = sub_path[idx + 1]
                    c_contact = contact_in_cycle[nxt]
                    seg = _lift_even_cycle_path(cycle, cycle_pos[c_contact])
                    lifted = (
                        [new_to_old[xn] for xn in sub_path[:idx]]
                        + seg
                        + [new_to_old[xn] for xn in sub_path[idx + 1 :]]
                    )
                return (lifted, None, total_blossoms, best_depth)

    # Queue exhausted with no augmenting path and no further blossoms:
    # (EVEN, ODD, UNVISITED) is the EXACT Gallai-Edmonds decomposition!
    d_set = {v for v in range(n) if label[v] == 1}
    a_set = {v for v in range(n) if label[v] == -1}
    c_set = {v for v in range(n) if label[v] == 0}
    return (None, (d_set, a_set, c_set), 0, depth)


def _connected_components_excluding(n: int, adj: list[list[int]], excluded: set[int]) -> list[list[int]]:
    visited = [False] * n
    comps: list[list[int]] = []
    for start in range(n):
        if start in excluded or visited[start]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in excluded and not visited[v]:
                    visited[v] = True
                    q.append(v)
        comp.sort()
        comps.append(comp)
    return comps


def solve_edmonds_blossom_matching(
    num_nodes: int,
    edges: Sequence[tuple[int, int]],
    *,
    greedy_init: bool = False,
) -> dict[str, Any]:
    """Run exact Edmonds blossom-shrinking maximum matching + independent Tutte-Berge verification."""
    adj_sets: list[set[int]] = [set() for _ in range(num_nodes)]
    edge_set: set[tuple[int, int]] = set()
    self_loops = 0
    duplicates = 0
    for u, v in edges:
        if u == v:
            self_loops += 1
            continue
        e = (u, v) if u < v else (v, u)
        if e in edge_set:
            duplicates += 1
            continue
        edge_set.add(e)
        adj_sets[u].add(v)
        adj_sets[v].add(u)
    adj = [sorted(s) for s in adj_sets]

    match = [-1] * num_nodes
    if greedy_init:
        for u in range(num_nodes):
            if match[u] != -1:
                continue
            for v in adj[u]:
                if match[v] == -1:
                    match[u] = v
                    match[v] = u
                    break

    total_blossoms = 0
    max_nesting_depth = 0
    augmentations = 0
    final_dac: tuple[set[int], set[int], set[int]] | None = None

    while True:
        aug_path, dac, bloss, mdepth = _edmonds_search_recursive(num_nodes, adj, match, depth=0)
        total_blossoms += bloss
        if mdepth > max_nesting_depth:
            max_nesting_depth = mdepth
        if aug_path is None:
            final_dac = dac
            break
        # Independently verify the augmenting path before flipping
        if (
            len(aug_path) < 2
            or len(aug_path) % 2 != 0
            or len(set(aug_path)) != len(aug_path)
            or match[aug_path[0]] != -1
            or match[aug_path[-1]] != -1
        ):
            raise CombinatorialOracleError("Internal verification failed on lifted augmenting path.")
        for idx in range(len(aug_path) - 1):
            a_u, a_v = aug_path[idx], aug_path[idx + 1]
            canon = (a_u, a_v) if a_u < a_v else (a_v, a_u)
            if canon not in edge_set:
                raise CombinatorialOracleError("Internal verification failed: non-edge in augmenting path.")
            if idx % 2 == 1 and match[a_u] != a_v:
                raise CombinatorialOracleError("Internal verification failed: parity break in augmenting path.")
        # Flip along augmenting path
        for idx in range(0, len(aug_path), 2):
            a_u, a_v = aug_path[idx], aug_path[idx + 1]
            match[a_u] = a_v
            match[a_v] = a_u
        augmentations += 1

    assert final_dac is not None
    d_set, a_set, c_set = final_dac
    matching_edges = sorted((u, match[u]) for u in range(num_nodes) if match[u] > u)

    # INDEPENDENT PRIMAL VALIDATION
    seen_matched: set[int] = set()
    matching_is_valid = True
    for u, v in matching_edges:
        if (u, v) not in edge_set or u in seen_matched or v in seen_matched:
            matching_is_valid = False
            break
        seen_matched.add(u)
        seen_matched.add(v)

    # INDEPENDENT TUTTE-BERGE DUAL BARRIER VERIFICATION ON ORIGINAL GRAPH G - U
    barrier_u = sorted(a_set)
    u_set = set(barrier_u)
    comps = _connected_components_excluding(num_nodes, adj, u_set)
    odd_comps = [c for c in comps if len(c) % 2 == 1]
    even_comps = [c for c in comps if len(c) % 2 == 0]
    odd_count = len(odd_comps)
    tb_numerator = num_nodes + len(barrier_u) - odd_count
    tb_parity_even = (tb_numerator % 2 == 0)
    tb_upper_bound = tb_numerator // 2
    primal_size = len(matching_edges)
    exact_duality_gap = tb_upper_bound - primal_size

    # Verify Gallai-Edmonds structural properties independently:
    # (1) Partition covers V disjointly, (2) no edge between D and C, (3) every vertex in A matched to D
    ge_partition_valid = (
        len(d_set) + len(a_set) + len(c_set) == num_nodes
        and len(d_set & a_set) == 0
        and len(d_set & c_set) == 0
        and len(a_set & c_set) == 0
    )
    no_dc_edges = all(not (v in c_set) for u in d_set for v in adj[u])
    all_a_matched_to_d = all(match[u] != -1 and match[u] in d_set for u in a_set)
    all_c_matched_in_c = all(match[u] != -1 and match[u] in c_set for u in c_set)

    certificate_verified = bool(
        matching_is_valid
        and tb_parity_even
        and exact_duality_gap == 0
        and ge_partition_valid
        and no_dc_edges
        and all_a_matched_to_d
        and all_c_matched_in_c
    )

    return {
        "num_nodes": num_nodes,
        "num_edges": len(edge_set),
        "self_loops_ignored": self_loops,
        "duplicate_edges_ignored": duplicates,
        "matching": [[u, v] for u, v in matching_edges],
        "primal_matching_size": primal_size,
        "exposed_vertices": [v for v in range(num_nodes) if match[v] == -1],
        "is_perfect_matching": (2 * primal_size == num_nodes),
        "augmentations_performed": augmentations,
        "blossoms_contracted": total_blossoms,
        "max_blossom_nesting_depth": max_nesting_depth,
        "gallai_edmonds_decomposition": {
            "D": sorted(d_set),
            "A": sorted(a_set),
            "C": sorted(c_set),
            "partition_valid": ge_partition_valid,
            "no_D_to_C_edges": no_dc_edges,
            "all_A_matched_to_D": all_a_matched_to_d,
            "all_C_matched_within_C": all_c_matched_in_c,
        },
        "tutte_berge_certificate": {
            "barrier_U": barrier_u,
            "barrier_size": len(barrier_u),
            "odd_components_of_G_minus_U": odd_comps,
            "even_components_of_G_minus_U": even_comps,
            "odd_component_count": odd_count,
            "formula_numerator_V_plus_U_minus_odd": tb_numerator,
            "dual_upper_bound": tb_upper_bound,
            "primal_matching_size": primal_size,
            "exact_duality_gap": exact_duality_gap,
        },
        "exact_duality_gap": exact_duality_gap,
        "matching_is_valid": matching_is_valid,
        "certificate_verified": certificate_verified,
    }


def action_edmonds_blossom_matching(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _blossom_presets()
    preset_name = params.get("preset")
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        spec = presets[preset_name]
        num_nodes = spec["num_nodes"]
        raw_edges = spec["edges"]
    elif "num_nodes" not in params and "edges" not in params:
        preset_name = "petersen"
        spec = presets[preset_name]
        num_nodes = spec["num_nodes"]
        raw_edges = spec["edges"]
    else:
        if "num_nodes" not in params or "edges" not in params:
            raise CombinatorialOracleError("Provide both 'num_nodes' and 'edges' (or a valid 'preset').")
        num_nodes = _to_exact_int(params["num_nodes"], "num_nodes", min_val=0, max_val=MAX_MATCHING_NODES)
        raw_edges = params["edges"]

    if not isinstance(raw_edges, (list, tuple)):
        raise CombinatorialOracleError("'edges' must be a list of [u, v] pairs.")
    if len(raw_edges) > MAX_MATCHING_EDGES:
        raise CombinatorialOracleError(f"Edge count {len(raw_edges)} exceeds cap {MAX_MATCHING_EDGES}.")

    parsed_edges: list[tuple[int, int]] = []
    for idx, item in enumerate(raw_edges):
        if isinstance(item, Mapping):
            u = _to_exact_int(item.get("u"), f"edges[{idx}].u", min_val=0, max_val=max(0, num_nodes - 1))
            v = _to_exact_int(item.get("v"), f"edges[{idx}].v", min_val=0, max_val=max(0, num_nodes - 1))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if num_nodes == 0:
                raise CombinatorialOracleError("Cannot have edges when num_nodes == 0.")
            u = _to_exact_int(item[0], f"edges[{idx}][0]", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item[1], f"edges[{idx}][1]", min_val=0, max_val=num_nodes - 1)
        else:
            raise CombinatorialOracleError(f"edges[{idx}] must be [u, v] or {{u, v}}.")
        parsed_edges.append((u, v))

    greedy_init = bool(params.get("greedy_init", False))
    result = solve_edmonds_blossom_matching(num_nodes, parsed_edges, greedy_init=greedy_init)
    result["preset"] = preset_name
    return _finalize_ok("edmonds_blossom_matching_with_tutte_berge_witness", result, start_t)


# ===========================================================================
# ACTION 2: MATROID INTERSECTION (UNWEIGHTED MINIMAX & WEIGHTED FRANK SPLIT)
# ===========================================================================

class _BaseMatroid(ABC):
    name: str = "base"

    @abstractmethod
    def is_independent(self, subset: Sequence[int]) -> bool:
        raise NotImplementedError

    @abstractmethod
    def rank(self, subset: Sequence[int]) -> int:
        raise NotImplementedError

    @abstractmethod
    def can_add(self, indep: set[int], elem: int) -> bool:
        raise NotImplementedError

    @abstractmethod
    def circuit_members_in_I(self, indep: set[int], elem: int) -> list[int]:
        """Assuming `indep` is independent and `indep | {elem}` is dependent,
        return {y in indep : (indep \\ {y}) | {elem} is independent}."""
        raise NotImplementedError


class _GraphicMatroid(_BaseMatroid):
    name = "graphic"

    def __init__(self, num_nodes: int, endpoints: list[tuple[int, int]]) -> None:
        self.num_nodes = num_nodes
        self.endpoints = endpoints

    def _dsu_build(self, subset: Sequence[int]) -> tuple[list[int], int]:
        parent = list(range(self.num_nodes))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        merges = 0
        for e in subset:
            u, v = self.endpoints[e]
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                merges += 1
        return parent, merges

    def is_independent(self, subset: Sequence[int]) -> bool:
        seen = set(subset)
        if len(seen) != len(subset):
            return False
        _, merges = self._dsu_build(subset)
        return merges == len(subset)

    def rank(self, subset: Sequence[int]) -> int:
        _, merges = self._dsu_build(subset)
        return merges

    def can_add(self, indep: set[int], elem: int) -> bool:
        u, v = self.endpoints[elem]
        if u == v:
            return False
        parent, _ = self._dsu_build(list(indep))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        return find(u) != find(v)

    def circuit_members_in_I(self, indep: set[int], elem: int) -> list[int]:
        u, v = self.endpoints[elem]
        if u == v:
            return []  # Self-loop is a loop (circuit = {elem})
        adj: list[list[tuple[int, int]]] = [[] for _ in range(self.num_nodes)]
        for e in indep:
            a, b = self.endpoints[e]
            adj[a].append((b, e))
            adj[b].append((a, e))
        # BFS in forest I from u to v to extract unique tree path edges
        prev_node = [-1] * self.num_nodes
        prev_edge = [-1] * self.num_nodes
        prev_node[u] = u
        q: deque[int] = deque([u])
        while q:
            cur = q.popleft()
            if cur == v:
                break
            for nxt, edge_id in adj[cur]:
                if prev_node[nxt] == -1:
                    prev_node[nxt] = cur
                    prev_edge[nxt] = edge_id
                    q.append(nxt)
        if prev_node[v] == -1:
            return []
        path_edges: list[int] = []
        cur = v
        while cur != u:
            path_edges.append(prev_edge[cur])
            cur = prev_node[cur]
        path_edges.sort()
        return path_edges


class _PartitionMatroid(_BaseMatroid):
    name = "partition"

    def __init__(self, groups: list[str], capacities: dict[str, int]) -> None:
        self.groups = groups
        self.capacities = dict(capacities)

    def is_independent(self, subset: Sequence[int]) -> bool:
        counts: dict[str, int] = {}
        for e in subset:
            g = self.groups[e]
            counts[g] = counts.get(g, 0) + 1
            if counts[g] > self.capacities.get(g, 1):
                return False
        return True

    def rank(self, subset: Sequence[int]) -> int:
        counts: dict[str, int] = {}
        for e in subset:
            g = self.groups[e]
            counts[g] = counts.get(g, 0) + 1
        total = 0
        for g, c in counts.items():
            cap = self.capacities.get(g, 1)
            total += min(c, cap)
        return total

    def can_add(self, indep: set[int], elem: int) -> bool:
        g = self.groups[elem]
        cap = self.capacities.get(g, 1)
        if cap <= 0:
            return False
        used = sum(1 for y in indep if self.groups[y] == g)
        return used < cap

    def circuit_members_in_I(self, indep: set[int], elem: int) -> list[int]:
        g = self.groups[elem]
        cap = self.capacities.get(g, 1)
        if cap <= 0:
            return []  # elem is a matroid loop
        return sorted(y for y in indep if self.groups[y] == g)


class _UniformMatroid(_BaseMatroid):
    name = "uniform"

    def __init__(self, max_rank: int) -> None:
        self.max_rank = max_rank

    def is_independent(self, subset: Sequence[int]) -> bool:
        return len(set(subset)) == len(subset) and len(subset) <= self.max_rank

    def rank(self, subset: Sequence[int]) -> int:
        return min(len(set(subset)), self.max_rank)

    def can_add(self, indep: set[int], elem: int) -> bool:
        return len(indep) < self.max_rank

    def circuit_members_in_I(self, indep: set[int], elem: int) -> list[int]:
        if self.max_rank <= 0:
            return []
        return sorted(indep)


def _matroid_greedy_max_weight(
    matroid: _BaseMatroid,
    m: int,
    weights: list[Fraction],
) -> tuple[list[int], Fraction]:
    """Exact Edmonds-Rado greedy algorithm for maximum-weight independent set in a single matroid."""
    order = sorted(range(m), key=lambda e: (-weights[e], e))
    chosen: set[int] = set()
    total = Fraction(0)
    for e in order:
        if weights[e] <= 0:
            break
        if matroid.can_add(chosen, e):
            chosen.add(e)
            total += weights[e]
    return sorted(chosen), total


def _build_exchange_graph(
    m: int,
    m1: _BaseMatroid,
    m2: _BaseMatroid,
    indep: set[int],
) -> tuple[list[int], list[int], list[list[int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Build exact exchange digraph D(I):
      - X1 = {x not in I : I + x in I_1}
      - X2 = {x not in I : I + x in I_2}
      - M1 arcs (y -> x) for y in C1(I, x) \\ {x}
      - M2 arcs (x -> y) for y in C2(I, x) \\ {x}
    """
    x1: list[int] = []
    x2: list[int] = []
    adj: list[list[int]] = [[] for _ in range(m)]
    m1_arcs: list[tuple[int, int]] = []
    m2_arcs: list[tuple[int, int]] = []

    for x in range(m):
        if x in indep:
            continue
        if m1.can_add(indep, x):
            x1.append(x)
        else:
            for y in m1.circuit_members_in_I(indep, x):
                adj[y].append(x)
                m1_arcs.append((y, x))
        if m2.can_add(indep, x):
            x2.append(x)
        else:
            for y in m2.circuit_members_in_I(indep, x):
                adj[x].append(y)
                m2_arcs.append((x, y))
    return x1, x2, adj, m1_arcs, m2_arcs


def _compute_frank_weight_split(
    m: int,
    m1: _BaseMatroid,
    m2: _BaseMatroid,
    indep: set[int],
    weights: list[Fraction],
) -> tuple[list[Fraction], list[Fraction]]:
    """Compute exact Frank weight-splitting (w^(1), w^(2)) with w^(1) + w^(2) == w
    such that `indep` is simultaneously max-weight in M1 under w^(1) and in M2 under w^(2).

    Solved via exact rational Bellman-Ford on the difference-constraint system for pi_e = w^(2)_e
    anchored at pi_{v0} = 0 (with v0 = m).
    """
    x1, x2, _, m1_arcs, m2_arcs = _build_exchange_graph(m, m1, m2, indep)
    v0 = m
    n_nodes = m + 1
    # Difference constraints pi[dst] - pi[src] <= cost  ==>  edge (src -> dst, cost)
    dc_edges: list[tuple[int, int, Fraction]] = []
    for y in indep:
        dc_edges.append((v0, y, weights[y]))       # pi_y <= w_y  (w1_y >= 0)
        dc_edges.append((y, v0, Fraction(0)))      # -pi_y <= 0   (w2_y >= 0)
    for x in x1:
        dc_edges.append((x, v0, -weights[x]))      # -pi_x <= -w_x (w1_x <= 0)
    for x in x2:
        dc_edges.append((v0, x, Fraction(0)))      # pi_x <= 0     (w2_x <= 0)
    for y, x in m1_arcs:
        # w1_x <= w1_y  <=>  pi_y - pi_x <= w_y - w_x
        dc_edges.append((x, y, weights[y] - weights[x]))
    for x, y in m2_arcs:
        # w2_x <= w2_y  <=>  pi_x - pi_y <= 0
        dc_edges.append((y, x, Fraction(0)))

    # Initialize all potentials to 0 (equivalent to a super-source with 0-edges to all nodes)
    dist = [Fraction(0)] * n_nodes
    for _ in range(n_nodes - 1):
        changed = False
        for src, dst, cost in dc_edges:
            cand = dist[src] + cost
            if cand < dist[dst]:
                dist[dst] = cand
                changed = True
        if not changed:
            break

    # Verify zero negative cycle (optimality guarantee)
    for src, dst, cost in dc_edges:
        if dist[src] + cost < dist[dst]:
            raise CombinatorialOracleError("Internal verification failed: negative cycle in Frank dual system.")

    shift = dist[v0]
    w2 = [dist[e] - shift for e in range(m)]
    w1 = [weights[e] - w2[e] for e in range(m)]
    return w1, w2


def solve_matroid_intersection(
    m: int,
    m1: _BaseMatroid,
    m2: _BaseMatroid,
    *,
    weights: list[Fraction] | None = None,
    objective: str = "max_cardinality",
) -> dict[str, Any]:
    """Exact unweighted & weighted Matroid Intersection with independent minimax / Frank dual verification."""
    if objective not in ("max_cardinality", "max_weight", "max_weight_max_cardinality"):
        raise CombinatorialOracleError(
            f"Unsupported objective {objective!r}; expected 'max_cardinality', 'max_weight', or 'max_weight_max_cardinality'."
        )

    is_weighted = objective != "max_cardinality"
    if weights is None:
        w_vec = [Fraction(1)] * m
    else:
        w_vec = list(weights)

    indep: set[int] = set()
    augmentations = 0
    history: list[tuple[set[int], Fraction]] = [(set(), Fraction(0))]
    final_reachable_r: set[int] | None = None

    if not is_weighted:
        # Exact BFS shortest augmenting path in exchange graph D(I)
        while True:
            x1, x2, adj, _, _ = _build_exchange_graph(m, m1, m2, indep)
            x2_set = set(x2)
            parent = [-1] * m
            visited = [False] * m
            q: deque[int] = deque()
            for s in x1:
                visited[s] = True
                q.append(s)
            target = -1
            while q:
                u = q.popleft()
                if u in x2_set:
                    target = u
                    break
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        parent[v] = u
                        q.append(v)
            if target == -1:
                final_reachable_r = {e for e in range(m) if visited[e]}
                break
            # Symmetric difference I ^ P
            cur = target
            while cur != -1:
                if cur in indep:
                    indep.remove(cur)
                else:
                    indep.add(cur)
                cur = parent[cur]
            augmentations += 1
            history.append((set(indep), Fraction(len(indep))))
    else:
        # Exact Weighted Matroid Intersection via lexicographic (cost, hops) Bellman-Ford
        # Minimizing cost = -sum_{x not in I} w_x + sum_{y in I} w_y with fewest hops!
        while True:
            x1, x2, adj, _, _ = _build_exchange_graph(m, m1, m2, indep)
            x2_set = set(x2)
            # Track shortest (cost, hops) from X1 to each vertex in D(I)
            dist: list[tuple[Fraction, int] | None] = [None] * m
            parent = [-1] * m
            for s in x1:
                dist[s] = (-w_vec[s], 0)

            all_arcs: list[tuple[int, int, Fraction]] = []
            for u in range(m):
                for v in adj[u]:
                    step_cost = w_vec[v] if v in indep else -w_vec[v]
                    all_arcs.append((u, v, step_cost))

            for _ in range(max(0, m - 1)):
                changed = False
                for u, v, step_cost in all_arcs:
                    du = dist[u]
                    if du is None:
                        continue
                    cand = (du[0] + step_cost, du[1] + 1)
                    dv = dist[v]
                    if dv is None or cand < dv:
                        dist[v] = cand
                        parent[v] = u
                        changed = True
                if not changed:
                    break

            best_t = -1
            best_key: tuple[Fraction, int] | None = None
            for t in x2:
                dt = dist[t]
                if dt is not None and (best_key is None or dt < best_key):
                    best_key = dt
                    best_t = t

            if best_t == -1:
                final_reachable_r = {e for e in range(m) if dist[e] is not None}
                break

            cur = best_t
            while cur != -1:
                if cur in indep:
                    indep.remove(cur)
                else:
                    indep.add(cur)
                cur = parent[cur]
            augmentations += 1
            cur_w = sum((w_vec[e] for e in indep), Fraction(0))
            history.append((set(indep), cur_w))

    assert final_reachable_r is not None
    max_card_set = set(indep)
    # Exact Edmonds minimax cardinality dual partition U = E \ R
    dual_u = sorted(e for e in range(m) if e not in final_reachable_r)
    dual_e_minus_u = sorted(final_reachable_r)
    r1_u = m1.rank(dual_u)
    r2_comp = m2.rank(dual_e_minus_u)
    cardinality_minimax_gap = (r1_u + r2_comp) - len(max_card_set)

    # Choose target optimal set according to objective
    if objective == "max_weight":
        best_set, best_weight = max(history, key=lambda pair: (pair[1], len(pair[0])))
        selected_set = set(best_set)
    else:
        selected_set = set(max_card_set)
        best_weight = sum((w_vec[e] for e in selected_set), Fraction(0))

    selected_list = sorted(selected_set)
    indep_m1 = m1.is_independent(selected_list)
    indep_m2 = m2.is_independent(selected_list)

    # Emit exact Frank weight-splitting certificate for weighted modes
    frank_cert: dict[str, Any] | None = None
    exact_duality_gap: Fraction
    if not is_weighted:
        exact_duality_gap = Fraction(cardinality_minimax_gap)
        certificate_verified = bool(indep_m1 and indep_m2 and cardinality_minimax_gap == 0)
    else:
        cardinality_shift = Fraction(0)
        eff_weights = list(w_vec)
        if objective == "max_weight_max_cardinality" and len(history) >= 2:
            # By concavity of W(I_k) in k, shift by Delta = max(0, W(I_{k_max - 1}) - W(I_{k_max}))
            # so I_{k_max} becomes overall max-weight under w' = w + Delta * 1!
            prev_w = history[-2][1]
            last_w = history[-1][1]
            if prev_w > last_w:
                cardinality_shift = prev_w - last_w
                eff_weights = [w + cardinality_shift for w in w_vec]

        w1_split, w2_split = _compute_frank_weight_split(m, m1, m2, selected_set, eff_weights)
        # Independent verification via exact Edmonds-Rado Matroid Greedy on M1 and M2!
        g1_set, g1_val = _matroid_greedy_max_weight(m1, m, w1_split)
        g2_set, g2_val = _matroid_greedy_max_weight(m2, m, w2_split)
        w1_selected = sum((w1_split[e] for e in selected_list), Fraction(0))
        w2_selected = sum((w2_split[e] for e in selected_list), Fraction(0))
        split_identity_ok = all(w1_split[e] + w2_split[e] == eff_weights[e] for e in range(m))
        dual_upper_eff = g1_val + g2_val
        dual_upper_orig = dual_upper_eff - cardinality_shift * len(selected_list)
        exact_duality_gap = dual_upper_orig - best_weight

        frank_cert = {
            "cardinality_shift": float(cardinality_shift),
            "cardinality_shift_rational": _frac_str(cardinality_shift),
            "w1": [float(x) for x in w1_split],
            "w2": [float(x) for x in w2_split],
            "w1_rational": [_frac_str(x) for x in w1_split],
            "w2_rational": [_frac_str(x) for x in w2_split],
            "split_sum_matches_weights": split_identity_ok,
            "m1_greedy_opt_weight": float(g1_val),
            "m1_selected_weight": float(w1_selected),
            "m1_greedy_matches_selected": (g1_val == w1_selected),
            "m2_greedy_opt_weight": float(g2_val),
            "m2_selected_weight": float(w2_selected),
            "m2_greedy_matches_selected": (g2_val == w2_selected),
            "m1_greedy_witness_indices": g1_set,
            "m2_greedy_witness_indices": g2_set,
            "dual_upper_bound": float(dual_upper_orig),
            "dual_upper_bound_rational": _frac_str(dual_upper_orig),
            "primal_weight": float(best_weight),
            "primal_weight_rational": _frac_str(best_weight),
            "exact_duality_gap": float(exact_duality_gap),
            "exact_duality_gap_rational": _frac_str(exact_duality_gap),
        }
        certificate_verified = bool(
            indep_m1
            and indep_m2
            and split_identity_ok
            and g1_val == w1_selected
            and g2_val == w2_selected
            and exact_duality_gap == 0
            and cardinality_minimax_gap == 0
        )

    return {
        "ground_set_size": m,
        "matroid1_type": m1.name,
        "matroid2_type": m2.name,
        "objective": objective,
        "optimal_indices": selected_list,
        "optimal_cardinality": len(selected_list),
        "max_common_cardinality": len(max_card_set),
        "optimal_weight": float(best_weight),
        "optimal_weight_rational": _frac_str(best_weight),
        "augmentations_performed": augmentations,
        "independent_in_m1": indep_m1,
        "independent_in_m2": indep_m2,
        "edmonds_minimax_certificate": {
            "partition_U": dual_u,
            "partition_E_minus_U": dual_e_minus_u,
            "r1_of_U": r1_u,
            "r2_of_E_minus_U": r2_comp,
            "minimax_sum": r1_u + r2_comp,
            "max_common_cardinality": len(max_card_set),
            "exact_cardinality_gap": cardinality_minimax_gap,
        },
        "frank_weight_splitting_certificate": frank_cert,
        "exact_duality_gap": float(exact_duality_gap),
        "exact_duality_gap_rational": _frac_str(exact_duality_gap),
        "certificate_verified": certificate_verified,
    }


def _matroid_intersection_presets() -> dict[str, dict[str, Any]]:
    # 1. Rainbow spanning tree (5 nodes -> max tree size 4, 4 colors, requires augmenting swaps!)
    rainbow_tree = {
        "num_nodes": 5,
        "matroid1_type": "graphic",
        "matroid2_type": "partition",
        "objective": "max_cardinality",
        "edges": [
            {"u": 0, "v": 1, "color": "red", "weight": 5},
            {"u": 1, "v": 2, "color": "red", "weight": 4},
            {"u": 0, "v": 2, "color": "blue", "weight": 6},
            {"u": 2, "v": 3, "color": "blue", "weight": 7},
            {"u": 1, "v": 3, "color": "green", "weight": 3},
            {"u": 3, "v": 4, "color": "green", "weight": 8},
            {"u": 2, "v": 4, "color": "gold", "weight": 9},
            {"u": 0, "v": 4, "color": "red", "weight": 2},
        ],
        "capacities": {"red": 1, "blue": 1, "green": 1, "gold": 1},
    }
    # 2. Rainbow forest with genuine non-trivial minimax bottleneck U (|I| = 3 < 4 = n-1!)
    #    Nodes {0,1,2} only have edges of colors red & blue (r1(U)=2 on {0,1,2}), while all edges
    #    crossing to {3,4} share a single color "gold" (r2(E\U)=1), so |I| = 2 + 1 = 3!
    rainbow_bottleneck = {
        "num_nodes": 5,
        "matroid1_type": "graphic",
        "matroid2_type": "partition",
        "objective": "max_cardinality",
        "edges": [
            {"u": 0, "v": 1, "color": "red"},
            {"u": 1, "v": 2, "color": "blue"},
            {"u": 0, "v": 2, "color": "green"},
            {"u": 2, "v": 3, "color": "gold"},
            {"u": 3, "v": 4, "color": "gold"},
            {"u": 1, "v": 4, "color": "gold"},
            {"u": 0, "v": 3, "color": "gold"},
        ],
        "capacities": {"red": 1, "blue": 1, "green": 1, "gold": 1},
    }
    # 3. Weighted rainbow spanning tree with non-trivial weight trade-offs
    weighted_rainbow = {
        "num_nodes": 5,
        "matroid1_type": "graphic",
        "matroid2_type": "partition",
        "objective": "max_weight",
        "edges": [
            {"u": 0, "v": 1, "color": "c0", "weight": 10},
            {"u": 1, "v": 2, "color": "c0", "weight": 15},
            {"u": 0, "v": 2, "color": "c1", "weight": 12},
            {"u": 2, "v": 3, "color": "c1", "weight": 20},
            {"u": 1, "v": 3, "color": "c2", "weight": 18},
            {"u": 3, "v": 4, "color": "c2", "weight": 7},
            {"u": 2, "v": 4, "color": "c3", "weight": 14},
            {"u": 0, "v": 4, "color": "c3", "weight": 25},
            {"u": 0, "v": 3, "color": "c0", "weight": -4},
        ],
        "capacities": {"c0": 1, "c1": 1, "c2": 1, "c3": 1},
    }
    # 4. Bounded-degree / multi-capacity color forest (partition capacities > 1)
    bounded_forest = {
        "num_nodes": 6,
        "matroid1_type": "graphic",
        "matroid2_type": "partition",
        "objective": "max_weight",
        "edges": [
            {"u": 0, "v": 1, "color": "fiber", "weight": 11},
            {"u": 1, "v": 2, "color": "fiber", "weight": 13},
            {"u": 2, "v": 3, "color": "fiber", "weight": 9},
            {"u": 0, "v": 3, "color": "copper", "weight": 8},
            {"u": 3, "v": 4, "color": "copper", "weight": 16},
            {"u": 4, "v": 5, "color": "copper", "weight": 14},
            {"u": 2, "v": 5, "color": "radio", "weight": 19},
            {"u": 1, "v": 4, "color": "radio", "weight": 7},
            {"u": 0, "v": 5, "color": "fiber", "weight": 15},
        ],
        "capacities": {"fiber": 2, "copper": 2, "radio": 1},
    }
    # 5. Arborescence formulated directly as Graphic cap Head-Partition Matroid Intersection
    #    (matching preset "classic_chuliu_5" negated for max-weight parity!)
    arb_mi = {
        "num_nodes": 5,
        "root": 0,
        "matroid1_type": "graphic",
        "matroid2_type": "head_partition",
        "objective": "max_weight_max_cardinality",
        "edges": [
            {"u": 0, "v": 1, "weight": -10},
            {"u": 0, "v": 2, "weight": -9},
            {"u": 1, "v": 2, "weight": -2},
            {"u": 2, "v": 3, "weight": -3},
            {"u": 3, "v": 1, "weight": -1},
            {"u": 2, "v": 4, "weight": -6},
            {"u": 3, "v": 4, "weight": -4},
            {"u": 1, "v": 4, "weight": -8},
        ],
    }
    return {
        "rainbow_spanning_tree": rainbow_tree,
        "rainbow_forest_bottleneck": rainbow_bottleneck,
        "weighted_rainbow_tree": weighted_rainbow,
        "bounded_degree_forest": bounded_forest,
        "arborescence_matroid_intersection": arb_mi,
    }


def _build_matroid_from_spec(
    mtype: str,
    *,
    num_nodes: int,
    endpoints: list[tuple[int, int]],
    groups: list[str],
    capacities: dict[str, int],
    uniform_rank: int | None,
    root: int,
) -> _BaseMatroid:
    if mtype == "graphic":
        if num_nodes <= 0:
            raise CombinatorialOracleError("Graphic matroid requires num_nodes >= 1.")
        return _GraphicMatroid(num_nodes, endpoints)
    if mtype == "partition":
        return _PartitionMatroid(groups, capacities)
    if mtype == "head_partition":
        if num_nodes <= 0:
            raise CombinatorialOracleError("head_partition matroid requires num_nodes >= 1.")
        head_groups = [str(v) for _, v in endpoints]
        head_caps = {str(v): (0 if v == root else 1) for v in range(num_nodes)}
        return _PartitionMatroid(head_groups, head_caps)
    if mtype == "uniform":
        r = _to_exact_int(
            uniform_rank if uniform_rank is not None else len(endpoints),
            "uniform_rank",
            min_val=0,
            max_val=MAX_MATROID_ELEMENTS,
        )
        return _UniformMatroid(r)
    raise CombinatorialOracleError(
        f"Unsupported matroid type {mtype!r}; expected 'graphic', 'partition', 'head_partition', or 'uniform'."
    )


def action_matroid_intersection(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _matroid_intersection_presets()
    preset_name = params.get("preset")
    merged: dict[str, Any]
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif "edges" not in params:
        preset_name = "rainbow_spanning_tree"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    m1_type = str(merged.get("matroid1_type", "graphic"))
    m2_type = str(merged.get("matroid2_type", "partition"))
    objective = str(merged.get("objective", "max_cardinality"))

    raw_edges = merged.get("edges")
    if not isinstance(raw_edges, (list, tuple)):
        raise CombinatorialOracleError("'edges' must be a list of edge objects or tuples.")
    if len(raw_edges) > MAX_MATROID_ELEMENTS:
        raise CombinatorialOracleError(f"Ground set size {len(raw_edges)} exceeds cap {MAX_MATROID_ELEMENTS}.")
    m = len(raw_edges)

    needs_nodes = m1_type in ("graphic", "head_partition") or m2_type in ("graphic", "head_partition")
    num_nodes = _to_exact_int(
        merged.get("num_nodes", 0),
        "num_nodes",
        min_val=1 if needs_nodes else 0,
        max_val=MAX_MATROID_NODES,
    )
    root = _to_exact_int(merged.get("root", 0), "root", min_val=0, max_val=max(0, num_nodes - 1)) if num_nodes > 0 else 0

    endpoints: list[tuple[int, int]] = []
    groups1: list[str] = []
    groups2: list[str] = []
    weights: list[Fraction] = []
    edge_records: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_edges):
        if isinstance(item, Mapping):
            u = _to_exact_int(item.get("u", 0), f"edges[{idx}].u", min_val=0, max_val=max(0, num_nodes - 1)) if needs_nodes else 0
            v = _to_exact_int(item.get("v", 0), f"edges[{idx}].v", min_val=0, max_val=max(0, num_nodes - 1)) if needs_nodes else 0
            g2 = str(item.get("group2", item.get("color", item.get("group", f"g{idx}"))))
            g1 = str(item.get("group1", item.get("color1", g2)))
            w = _to_exact_fraction(item.get("weight", 1), f"edges[{idx}].weight")
        elif isinstance(item, (list, tuple)) and len(item) in (2, 3, 4):
            u = _to_exact_int(item[0], f"edges[{idx}][0]", min_val=0, max_val=max(0, num_nodes - 1)) if needs_nodes else 0
            v = _to_exact_int(item[1], f"edges[{idx}][1]", min_val=0, max_val=max(0, num_nodes - 1)) if needs_nodes else 0
            g2 = str(item[2]) if len(item) >= 3 else f"g{idx}"
            g1 = g2
            w = _to_exact_fraction(item[3], f"edges[{idx}][3]") if len(item) == 4 else Fraction(1)
        else:
            raise CombinatorialOracleError(f"edges[{idx}] must be dict or [u, v, color?, weight?].")
        endpoints.append((u, v))
        groups1.append(g1)
        groups2.append(g2)
        weights.append(w)
        edge_records.append({"index": idx, "u": u, "v": v, "color": g2, "weight": float(w)})

    raw_caps = merged.get("capacities", {})
    raw_caps1 = merged.get("capacities1", raw_caps)
    raw_caps2 = merged.get("capacities2", raw_caps)
    if not isinstance(raw_caps1, Mapping) or not isinstance(raw_caps2, Mapping):
        raise CombinatorialOracleError("'capacities' must be a mapping of group -> non-negative integer capacity.")
    caps1 = {str(k): _to_exact_int(val, f"capacities1[{k}]", min_val=0, max_val=MAX_MATROID_ELEMENTS) for k, val in raw_caps1.items()}
    caps2 = {str(k): _to_exact_int(val, f"capacities2[{k}]", min_val=0, max_val=MAX_MATROID_ELEMENTS) for k, val in raw_caps2.items()}

    m1 = _build_matroid_from_spec(
        m1_type,
        num_nodes=num_nodes,
        endpoints=endpoints,
        groups=groups1,
        capacities=caps1,
        uniform_rank=merged.get("uniform_rank1"),
        root=root,
    )
    m2 = _build_matroid_from_spec(
        m2_type,
        num_nodes=num_nodes,
        endpoints=endpoints,
        groups=groups2,
        capacities=caps2,
        uniform_rank=merged.get("uniform_rank2"),
        root=root,
    )

    res = solve_matroid_intersection(m, m1, m2, weights=weights, objective=objective)
    res["preset"] = preset_name
    res["optimal_edges"] = [edge_records[i] for i in res["optimal_indices"]]
    return _finalize_ok("matroid_intersection_with_minimax_witness", res, start_t)


# ===========================================================================
# ACTION 3: WEIGHTED BIPARTITE HUNGARIAN / JONKER-VOLGENANT DUAL CERT
# ===========================================================================

def _hungarian_min_cost_exact(cost: list[list[Fraction]]) -> tuple[list[int], list[Fraction], list[Fraction]]:
    """Exact O(n^2 m) Kuhn-Munkres / Jonker-Volgenant shortest-augmenting-path solver
    in exact `Fraction` arithmetic for n <= m.

    Returns (row_to_col, u_pot, v_pot) satisfying:
      - u_pot[i] + v_pot[j] <= cost[i][j] for all (i, j),
      - v_pot[j] == 0 for all unmatched columns j,
      - sum(u_pot) + sum(v_pot) == sum_i cost[i][row_to_col[i]] identically!
    """
    n = len(cost)
    if n == 0:
        return [], [], []
    m = len(cost[0])
    if n > m:
        raise CombinatorialOracleError("Internal Hungarian solver requires n <= m.")

    u = [Fraction(0)] * (n + 1)
    v = [Fraction(0)] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv: list[Fraction | None] = [None] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta: Fraction | None = None
            j1 = 0
            row_i0 = cost[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    mj = minv[j]
                    if mj is None or cur < mj:
                        minv[j] = cur
                        way[j] = j0
                        mj = cur
                    if delta is None or mj < delta:
                        delta = mj
                        j1 = j
            assert delta is not None
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    mj = minv[j]
                    assert mj is not None
                    minv[j] = mj - delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col, u[1:], v[1:]


def _find_hall_violated_set(
    n_left: int,
    n_right: int,
    adj_left: list[list[int]],
) -> tuple[list[int], list[int]]:
    """Find a maximum unweighted matching and, if size < n_left, extract an explicit
    Hall's Marriage Theorem witness S <= L with |N(S)| < |S|."""
    match_r = [-1] * n_right
    match_l = [-1] * n_left

    def dfs(u: int, seen: list[bool]) -> bool:
        for v in adj_left[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] == -1 or dfs(match_r[v], seen):
                match_r[v] = u
                match_l[u] = v
                return True
        return False

    for u in range(n_left):
        dfs(u, [False] * n_right)

    # König / Hall BFS from unmatched left vertices
    vis_l = [False] * n_left
    vis_r = [False] * n_right
    q: deque[int] = deque()
    for u in range(n_left):
        if match_l[u] == -1:
            vis_l[u] = True
            q.append(u)
    while q:
        u = q.popleft()
        for v in adj_left[u]:
            if not vis_r[v]:
                vis_r[v] = True
                if match_r[v] != -1 and not vis_l[match_r[v]]:
                    vis_l[match_r[v]] = True
                    q.append(match_r[v])
    witness_s = [u for u in range(n_left) if vis_l[u]]
    nbrs_s = [v for v in range(n_right) if vis_r[v]]
    return witness_s, nbrs_s


def solve_weighted_bipartite_hungarian(
    weights: list[list[Fraction | None]],
    *,
    sense: str = "max",
    matching_type: str = "perfect",
) -> dict[str, Any]:
    """Exact rational Hungarian / Jonker-Volgenant solver with independent dual potential certificate."""
    if sense not in ("max", "min"):
        raise CombinatorialOracleError(f"Unsupported sense {sense!r}; expected 'max' or 'min'.")
    if matching_type not in ("perfect", "maximum_weight"):
        raise CombinatorialOracleError(
            f"Unsupported matching_type {matching_type!r}; expected 'perfect' or 'maximum_weight'."
        )
    n_l = len(weights)
    n_r = len(weights[0]) if n_l > 0 else 0
    if n_l == 0 or n_r == 0:
        return {
            "left_nodes": n_l,
            "right_nodes": n_r,
            "sense": sense,
            "matching_type": matching_type,
            "feasible": True,
            "matching": [],
            "matching_size": 0,
            "primal_objective": 0.0,
            "primal_objective_rational": "0",
            "dual_potentials_u": [0.0] * n_l,
            "dual_potentials_v": [0.0] * n_r,
            "dual_potentials_u_rational": ["0"] * n_l,
            "dual_potentials_v_rational": ["0"] * n_r,
            "dual_objective": 0.0,
            "dual_objective_rational": "0",
            "exact_duality_gap": 0.0,
            "exact_duality_gap_rational": "0",
            "max_dual_violation": 0.0,
            "all_matched_edges_tight": True,
            "certificate_verified": True,
        }

    sign = Fraction(1) if sense == "max" else Fraction(-1)
    # Build effective max-weight matrix (None = absent edge)
    eff_w: list[list[Fraction | None]] = [
        [None if weights[i][j] is None else sign * weights[i][j] for j in range(n_r)]  # type: ignore[operator]
        for i in range(n_l)
    ]

    max_abs = Fraction(1)
    for i in range(n_l):
        for j in range(n_r):
            val = eff_w[i][j]
            if val is not None and abs(val) > max_abs:
                max_abs = abs(val)

    if matching_type == "maximum_weight":
        # Any matching (not forced full): maximize sum w_ij with u_i >= 0, v_j >= 0, u_i + v_j >= w_ij!
        # Form (n_l + n_r + 1) x (n_l + n_r + 1) square cost matrix where dummy rows/cols have 0 weight,
        # ensuring at least one dummy-dummy match so dummy potentials shift cleanly to 0!
        n_tot = n_l + n_r + 1
        cost_ext: list[list[Fraction]] = [[Fraction(0)] * n_tot for _ in range(n_tot)]
        for i in range(n_l):
            for j in range(n_r):
                val = eff_w[i][j]
                if val is not None and val > 0:
                    cost_ext[i][j] = -val
                else:
                    # Forbidden or negative edge can never beat leaving unmatched (0 weight)
                    cost_ext[i][j] = Fraction(0)
        row_to_col, p_ext, q_ext = _hungarian_min_cost_exact(cost_ext)
        # Convert min-cost potentials to max-weight potentials: U = -p, V = -q
        u_ext = [-x for x in p_ext]
        v_ext = [-x for x in q_ext]
        # Shift by dummy row potential so dummy rows & cols are identically 0:
        # Since dummy-dummy block is all 0 and at least one dummy row matches a dummy col,
        # let shift = max(u_ext[n_l:]); then all dummy u' <= 0 and dummy v' >= 0, wait:
        # actually every dummy row has identical row 0 in cost_ext -> all u_ext[n_l:] are equal!
        # Let shift = u_ext[n_l], set u' = u - shift, v' = v + shift.
        shift = u_ext[n_l]
        u_eff = [u_ext[i] - shift for i in range(n_l)]
        v_eff = [v_ext[j] + shift for j in range(n_r)]
        matched_pairs: list[tuple[int, int]] = []
        for i in range(n_l):
            j = row_to_col[i]
            if j < n_r and eff_w[i][j] is not None and eff_w[i][j] > 0:  # type: ignore[operator]
                matched_pairs.append((i, j))
    else:
        # Full-smaller-side ("perfect") matching of cardinality min(n_l, n_r)
        # Check feasibility via unweighted bipartite matching if any edge is missing
        has_missing = any(eff_w[i][j] is None for i in range(n_l) for j in range(n_r))
        transposed = n_l > n_r
        if transposed:
            # Transpose so rows <= cols
            work_w = [[eff_w[i][j] for i in range(n_l)] for j in range(n_r)]
            nr_work, nc_work = n_r, n_l
        else:
            work_w = eff_w
            nr_work, nc_work = n_l, n_r

        if has_missing:
            adj_l = [[j for j in range(nc_work) if work_w[i][j] is not None] for i in range(nr_work)]
            hall_s, hall_ns = _find_hall_violated_set(nr_work, nc_work, adj_l)
            if len(hall_ns) < len(hall_s):
                side = "right" if transposed else "left"
                return {
                    "left_nodes": n_l,
                    "right_nodes": n_r,
                    "sense": sense,
                    "matching_type": matching_type,
                    "feasible": False,
                    "hall_infeasibility_certificate": {
                        "violated_side": side,
                        "subset_S": hall_s,
                        "neighborhood_N_S": hall_ns,
                        "size_S": len(hall_s),
                        "size_N_S": len(hall_ns),
                        "hall_violation_verified": (len(hall_ns) < len(hall_s)),
                    },
                    "certificate_verified": (len(hall_ns) < len(hall_s)),
                }

        forbid_penalty = max_abs * (2 * nc_work + 10) + Fraction(100)
        cost_mat: list[list[Fraction]] = [
            [
                forbid_penalty if work_w[i][j] is None else -work_w[i][j]  # type: ignore[operator]
                for j in range(nc_work)
            ]
            for i in range(nr_work)
        ]
        row_to_col, p_sol, q_sol = _hungarian_min_cost_exact(cost_mat)
        # Convert to max-weight potentials: U = -p, V = -q
        u_work = [-x for x in p_sol]
        v_work = [-x for x in q_sol]
        if transposed:
            u_eff = v_work
            v_eff = u_work
            matched_pairs = sorted((row_to_col[j], j) for j in range(nr_work))
        else:
            u_eff = u_work
            v_eff = v_work
            matched_pairs = [(i, row_to_col[i]) for i in range(nr_work)]

    # Convert potentials back to original sense:
    # For sense == "max": u_i + v_j >= w_ij  and  sum u + sum v == sum w
    # For sense == "min": u_i + v_j <= c_ij  and  sum u + sum v == sum c  (via u = -u_eff, v = -v_eff)
    u_orig = [sign * x for x in u_eff]
    v_orig = [sign * x for x in v_eff]

    # INDEPENDENT PRIMAL & DUAL VERIFICATION
    primal_obj = Fraction(0)
    used_l: set[int] = set()
    used_r: set[int] = set()
    matching_valid = True
    all_matched_tight = True
    matched_records: list[dict[str, Any]] = []
    for i, j in matched_pairs:
        w_ij = weights[i][j]
        if w_ij is None or i in used_l or j in used_r:
            matching_valid = False
            break
        used_l.add(i)
        used_r.add(j)
        primal_obj += w_ij
        if u_orig[i] + v_orig[j] != w_ij:
            all_matched_tight = False
        matched_records.append({"left": i, "right": j, "weight": float(w_ij), "weight_rational": _frac_str(w_ij)})

    if matching_type == "perfect" and len(matched_pairs) != min(n_l, n_r):
        matching_valid = False

    max_violation = Fraction(0)
    for i in range(n_l):
        for j in range(n_r):
            w_ij = weights[i][j]
            if w_ij is None:
                continue
            if sense == "max":
                # Require u_i + v_j >= w_ij  ==> violation = max(0, w_ij - (u_i + v_j))
                viol = w_ij - (u_orig[i] + v_orig[j])
            else:
                # Require u_i + v_j <= c_ij  ==> violation = max(0, (u_i + v_j) - c_ij)
                viol = (u_orig[i] + v_orig[j]) - w_ij
            if viol > max_violation:
                max_violation = viol

    nonneg_potentials_ok = True
    if matching_type == "maximum_weight":
        # Must satisfy sign*u_i >= 0 and sign*v_j >= 0 for optional matching!
        if any(x < 0 for x in u_eff) or any(y < 0 for y in v_eff):
            nonneg_potentials_ok = False
    elif n_l != n_r:
        # Unmatched vertices on larger side must have potential == 0 and >= 0 (in max sense)
        if n_l < n_r:
            if any(v_eff[j] < 0 for j in range(n_r)) or any(v_eff[j] != 0 for j in range(n_r) if j not in used_r):
                nonneg_potentials_ok = False
        else:
            if any(u_eff[i] < 0 for i in range(n_l)) or any(u_eff[i] != 0 for i in range(n_l) if i not in used_l):
                nonneg_potentials_ok = False

    dual_obj = sum(u_orig, Fraction(0)) + sum(v_orig, Fraction(0))
    gap = (dual_obj - primal_obj) if sense == "max" else (primal_obj - dual_obj)
    cert_verified = bool(
        matching_valid
        and max_violation == 0
        and all_matched_tight
        and nonneg_potentials_ok
        and gap == 0
    )

    return {
        "left_nodes": n_l,
        "right_nodes": n_r,
        "sense": sense,
        "matching_type": matching_type,
        "feasible": True,
        "matching": [[i, j] for i, j in matched_pairs],
        "matching_details": matched_records,
        "matching_size": len(matched_pairs),
        "primal_objective": float(primal_obj),
        "primal_objective_rational": _frac_str(primal_obj),
        "dual_potentials_u": [float(x) for x in u_orig],
        "dual_potentials_v": [float(y) for y in v_orig],
        "dual_potentials_u_rational": [_frac_str(x) for x in u_orig],
        "dual_potentials_v_rational": [_frac_str(y) for y in v_orig],
        "dual_objective": float(dual_obj),
        "dual_objective_rational": _frac_str(dual_obj),
        "exact_duality_gap": float(gap),
        "exact_duality_gap_rational": _frac_str(gap),
        "max_dual_violation": float(max_violation),
        "all_matched_edges_tight": all_matched_tight,
        "unmatched_side_potential_condition_ok": nonneg_potentials_ok,
        "matching_is_valid": matching_valid,
        "certificate_verified": cert_verified,
    }


def _hungarian_presets() -> dict[str, dict[str, Any]]:
    return {
        "assignment_5x5": {
            "sense": "max",
            "matching_type": "perfect",
            "weight_matrix": [
                [12, 7, 9, 7, 9],
                [8, 9, 6, 6, 6],
                [7, 17, 12, 14, 9],
                [15, 14, 6, 6, 10],
                [4, 10, 7, 10, 9],
            ],
        },
        "rectangular_4x6": {
            "sense": "max",
            "matching_type": "perfect",
            "weight_matrix": [
                ["7/2", "3", "5/2", "4", "1", "9/2"],
                ["2", "11/2", "3", "7/3", "5", "4"],
                ["6", "4", "13/2", "5", "3/2", "2"],
                ["1", "5/2", "4", "17/3", "6", "7/2"],
            ],
        },
        "negative_weights_max_matching": {
            "sense": "max",
            "matching_type": "maximum_weight",
            "weight_matrix": [
                [10, -5, 3, -2],
                [-4, -1, -8, -3],
                [2, 7, -6, 4],
                [-9, 3, 5, -1],
            ],
        },
        "rational_weights_4x4": {
            "sense": "min",
            "matching_type": "perfect",
            "cost_matrix": [
                ["1/3", "2/5", "3/7", "1/2"],
                ["5/6", "1/4", "2/3", "3/5"],
                ["3/4", "7/8", "1/6", "2/9"],
                ["4/5", "1/2", "5/7", "1/3"],
            ],
        },
        "hall_infeasible_sparse": {
            "sense": "max",
            "matching_type": "perfect",
            "left_nodes": 4,
            "right_nodes": 4,
            "edges": [
                [0, 0, 5], [0, 1, 6],
                [1, 0, 4], [1, 1, 7],
                [2, 0, 8], [2, 1, 3],
                [3, 2, 9], [3, 3, 2],
            ],
        },
    }


def action_weighted_bipartite_hungarian(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _hungarian_presets()
    preset_name = params.get("preset")
    merged: dict[str, Any]
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif not any(k in params for k in ("weight_matrix", "cost_matrix", "edges")):
        preset_name = "assignment_5x5"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    has_cost = "cost_matrix" in merged and merged["cost_matrix"] is not None
    default_sense = "min" if has_cost and "weight_matrix" not in merged else "max"
    sense = str(merged.get("sense", default_sense))
    matching_type = str(merged.get("matching_type", "perfect"))

    raw_mat = merged.get("weight_matrix") if merged.get("weight_matrix") is not None else merged.get("cost_matrix")
    matrix: list[list[Fraction | None]]
    if raw_mat is not None:
        if not isinstance(raw_mat, (list, tuple)):
            raise CombinatorialOracleError("weight_matrix/cost_matrix must be a 2D list.")
        n_l = len(raw_mat)
        if n_l > MAX_HUNGARIAN_DIM:
            raise CombinatorialOracleError(f"Row count {n_l} exceeds cap {MAX_HUNGARIAN_DIM}.")
        if n_l == 0:
            matrix = []
        else:
            if not isinstance(raw_mat[0], (list, tuple)):
                raise CombinatorialOracleError("Matrix rows must be lists.")
            n_r = len(raw_mat[0])
            if n_r > MAX_HUNGARIAN_DIM:
                raise CombinatorialOracleError(f"Column count {n_r} exceeds cap {MAX_HUNGARIAN_DIM}.")
            matrix = []
            for i, row in enumerate(raw_mat):
                if not isinstance(row, (list, tuple)) or len(row) != n_r:
                    raise CombinatorialOracleError(f"Row {i} length mismatch (expected {n_r}).")
                parsed_row: list[Fraction | None] = []
                for j, val in enumerate(row):
                    if val is None:
                        parsed_row.append(None)
                    else:
                        parsed_row.append(_to_exact_fraction(val, f"matrix[{i}][{j}]"))
                matrix.append(parsed_row)
    else:
        n_l = _to_exact_int(merged.get("left_nodes", 0), "left_nodes", min_val=0, max_val=MAX_HUNGARIAN_DIM)
        n_r = _to_exact_int(merged.get("right_nodes", 0), "right_nodes", min_val=0, max_val=MAX_HUNGARIAN_DIM)
        raw_edges = merged.get("edges", [])
        if not isinstance(raw_edges, (list, tuple)):
            raise CombinatorialOracleError("'edges' must be a list of [i, j, w] triples.")
        if len(raw_edges) > MAX_HUNGARIAN_EDGES:
            raise CombinatorialOracleError(f"Edge count {len(raw_edges)} exceeds cap {MAX_HUNGARIAN_EDGES}.")
        matrix = [[None for _ in range(n_r)] for _ in range(n_l)]
        for idx, item in enumerate(raw_edges):
            if isinstance(item, Mapping):
                li = _to_exact_int(item.get("left", item.get("u")), f"edges[{idx}].left", min_val=0, max_val=max(0, n_l - 1))
                rj = _to_exact_int(item.get("right", item.get("v")), f"edges[{idx}].right", min_val=0, max_val=max(0, n_r - 1))
                w = _to_exact_fraction(item.get("weight", 1), f"edges[{idx}].weight")
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                if n_l == 0 or n_r == 0:
                    raise CombinatorialOracleError("Edges provided with zero left_nodes or right_nodes.")
                li = _to_exact_int(item[0], f"edges[{idx}][0]", min_val=0, max_val=n_l - 1)
                rj = _to_exact_int(item[1], f"edges[{idx}][1]", min_val=0, max_val=n_r - 1)
                w = _to_exact_fraction(item[2], f"edges[{idx}][2]")
            else:
                raise CombinatorialOracleError(f"edges[{idx}] must be [left, right, weight] or dict.")
            prev = matrix[li][rj]
            if prev is None or (sense == "max" and w > prev) or (sense == "min" and w < prev):
                matrix[li][rj] = w

    res = solve_weighted_bipartite_hungarian(matrix, sense=sense, matching_type=matching_type)
    res["preset"] = preset_name
    return _finalize_ok("weighted_bipartite_hungarian_dual_cert", res, start_t)


# ===========================================================================
# ACTION 4: SUBMODULAR MINIMIZATION — LOVÁSZ EXTENSION + FUJISHIGE-WOLFE MNP
# ===========================================================================

def _evaluate_lovasz_extension(
    n: int,
    f_tilde: Callable[[frozenset[int]], float],
    x: Sequence[float],
) -> float:
    """Exact Lovasz extension f_hat(x) for normalized f_tilde (with f_tilde(empty) == 0):
    sort x_{sigma(1)} >= ... >= x_{sigma(n)};
    f_hat(x) = sum_k x_{sigma(k)} * (f_tilde(S_k) - f_tilde(S_{k-1})).
    """
    order = sorted(range(n), key=lambda i: (-float(x[i]), i))
    cur: set[int] = set()
    prev_val = f_tilde(frozenset())
    total = 0.0
    for idx in order:
        cur.add(idx)
        cur_val = f_tilde(frozenset(cur))
        total += float(x[idx]) * (cur_val - prev_val)
        prev_val = cur_val
    return total


def _edmonds_greedy_extreme_base(
    n: int,
    f_tilde: Callable[[frozenset[int]], float],
    c: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Compute exact Edmonds greedy extreme base q in argmin_{q in B(f_tilde)} <c, q>
    by sorting elements in non-decreasing order of c_i."""
    perm = sorted(range(n), key=lambda i: (float(c[i]), i))
    q = np.zeros(n, dtype=np.float64)
    cur: set[int] = set()
    prev_val = f_tilde(frozenset())
    for idx in perm:
        cur.add(idx)
        cur_val = f_tilde(frozenset(cur))
        q[idx] = cur_val - prev_val
        prev_val = cur_val
    return q, perm


def _base_from_permutation(
    n: int,
    f_tilde: Callable[[frozenset[int]], float],
    perm: Sequence[int],
) -> np.ndarray:
    """Independently reconstruct extreme base b(perm) in B(f_tilde) from a permutation."""
    q = np.zeros(n, dtype=np.float64)
    cur: set[int] = set()
    prev_val = f_tilde(frozenset())
    for idx in perm:
        cur.add(idx)
        cur_val = f_tilde(frozenset(cur))
        q[idx] = cur_val - prev_val
        prev_val = cur_val
    return q


def _verify_submodularity(
    n: int,
    f_eval: Callable[[frozenset[int]], float],
    *,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Verify diminishing-returns submodularity:
    f(S | {a}) - f(S) >= f(S | {a, b}) - f(S | {b}) for all distinct a, b not in S.
    Exhaustive for n <= 8; deterministic structured + PRNG sample for n > 8.
    """
    checks = 0
    max_violation = 0.0
    counterexample: dict[str, Any] | None = None

    if n <= 8:
        exhaustive = True
        for a in range(n):
            for b in range(a + 1, n):
                others = [i for i in range(n) if i != a and i != b]
                for mask in range(1 << len(others)):
                    s_list = [others[k] for k in range(len(others)) if (mask >> k) & 1]
                    s = frozenset(s_list)
                    lhs = f_eval(s | {a}) + f_eval(s | {b})
                    rhs = f_eval(s) + f_eval(s | {a, b})
                    viol = rhs - lhs
                    checks += 1
                    if viol > max_violation:
                        max_violation = viol
                        if viol > tol and counterexample is None:
                            counterexample = {
                                "A": sorted(s | {a}),
                                "B": sorted(s | {b}),
                                "f_A_plus_f_B": lhs,
                                "f_union_plus_f_inter": rhs,
                                "violation": viol,
                            }
    else:
        exhaustive = False
        rng = np.random.default_rng(20264885)
        n_samples = 400
        for _ in range(n_samples):
            a, b = rng.choice(n, size=2, replace=False)
            ai, bi = int(a), int(b)
            others = [i for i in range(n) if i != ai and i != bi]
            p = float(rng.uniform(0.0, 1.0))
            s = frozenset(i for i in others if rng.random() < p)
            lhs = f_eval(s | {ai}) + f_eval(s | {bi})
            rhs = f_eval(s) + f_eval(s | {ai, bi})
            viol = rhs - lhs
            checks += 1
            if viol > max_violation:
                max_violation = viol
                if viol > tol and counterexample is None:
                    counterexample = {
                        "A": sorted(s | {ai}),
                        "B": sorted(s | {bi}),
                        "f_A_plus_f_B": lhs,
                        "f_union_plus_f_inter": rhs,
                        "violation": viol,
                    }

    return {
        "is_submodular": (max_violation <= tol),
        "exhaustive": exhaustive,
        "pairs_checked": checks,
        "max_submodularity_violation": max(0.0, float(max_violation)),
        "counterexample": counterexample,
    }


def solve_fujishige_wolfe_sfm(
    n: int,
    f_eval: Callable[[frozenset[int]], float],
    *,
    max_iters: int = 250,
    tol: float = 1e-10,
    verify_exhaustive: bool = False,
    lovasz_probe_point: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Exact Fujishige-Wolfe Minimum-Norm-Point submodular function minimization
    with self-contained dual base-polytope optimality certificate."""
    submod_check = _verify_submodularity(n, f_eval)
    if not submod_check["is_submodular"]:
        raise CombinatorialOracleError(
            f"Function is NOT submodular (max violation {submod_check['max_submodularity_violation']:.6g}, "
            f"counterexample={submod_check['counterexample']})."
        )

    f_empty = float(f_eval(frozenset()))

    def f_tilde(s: frozenset[int]) -> float:
        return float(f_eval(s)) - f_empty

    if n == 0:
        return {
            "num_elements": 0,
            "minimizer_set": [],
            "primal_min_value": f_empty,
            "f_empty": f_empty,
            "dual_lower_bound": f_empty,
            "duality_gap": 0.0,
            "base_polytope_point_x": [],
            "x_at_minimizer": f_empty,
            "convex_combination_weights": [],
            "extreme_base_permutations": [],
            "major_iterations": 0,
            "minor_iterations": 0,
            "submodularity_verification": submod_check,
            "lovasz_extension_checks": {"empty_matches": True, "minimizer_matches": True},
            "certificate_verified": True,
        }

    # Initialize Wolfe MNP corral with first Edmonds greedy extreme base
    q0, perm0 = _edmonds_greedy_extreme_base(n, f_tilde, np.arange(n, dtype=np.float64))
    corral_vecs: list[np.ndarray] = [q0]
    corral_perms: list[list[int]] = [perm0]
    lambdas = np.array([1.0], dtype=np.float64)
    x = q0.copy()

    def best_level_set_for(vec: np.ndarray) -> tuple[list[int], float]:
        order = sorted(range(n), key=lambda i: (float(vec[i]), i))
        best_s: list[int] = []
        best_v = f_empty
        cur: set[int] = set()
        for idx in order:
            cur.add(idx)
            v = float(f_eval(frozenset(cur)))
            if v < best_v - 1e-13:
                best_v = v
                best_s = sorted(cur)
        return best_s, best_v

    major_iters = 0
    minor_iters = 0
    best_set, best_val = best_level_set_for(x)

    for major in range(1, max_iters + 1):
        major_iters = major
        q, perm = _edmonds_greedy_extreme_base(n, f_tilde, x)
        x_norm2 = float(np.dot(x, x))
        mnp_gap = x_norm2 - float(np.dot(x, q))

        cand_set, cand_val = best_level_set_for(x)
        if cand_val < best_val:
            best_set, best_val = cand_set, cand_val
        dual_lb = f_empty + float(np.sum(np.minimum(x, 0.0)))
        submod_gap = best_val - dual_lb

        if submod_gap <= tol or mnp_gap <= tol * max(1.0, x_norm2):
            break

        # Avoid duplicate column already in corral
        if any(float(np.linalg.norm(q - col)) <= 1e-12 for col in corral_vecs):
            break

        corral_vecs.append(q)
        corral_perms.append(perm)
        lambdas = np.append(lambdas, 0.0)

        # Minor cycle: affine projection -> convex hull retraction
        for _ in range(len(corral_vecs) + 4):
            minor_iters += 1
            k = len(corral_vecs)
            mat = np.column_stack(corral_vecs)  # shape (n, k)
            if k == 1:
                alpha = np.array([1.0], dtype=np.float64)
                y = corral_vecs[0].copy()
            else:
                # Condition-number-preserving affine minimizer:
                # min ||q_0 + D beta||_2^2 where D = [q_1 - q_0, ..., q_{k-1} - q_0]
                q_ref = corral_vecs[0]
                d_mat = mat[:, 1:] - q_ref[:, None]
                beta, _, _, _ = np.linalg.lstsq(d_mat, -q_ref, rcond=1e-13)
                alpha = np.empty(k, dtype=np.float64)
                alpha[0] = 1.0 - float(np.sum(beta))
                alpha[1:] = beta
                y = mat @ alpha

            if float(np.min(alpha)) > 1e-12:
                lambdas = alpha
                x = y
                break

            # Project along segment from lambdas to alpha until boundary of simplex
            ratios = [
                float(lambdas[j] / (lambdas[j] - alpha[j]))
                for j in range(k)
                if alpha[j] <= 1e-12 and (lambdas[j] - alpha[j]) > 1e-15
            ]
            theta = min(ratios) if ratios else 0.0
            theta = max(0.0, min(1.0, theta))
            lambdas = (1.0 - theta) * lambdas + theta * alpha
            # Drop inactive vertices (keep at least the largest weight)
            keep = [j for j in range(k) if lambdas[j] > 1e-12]
            if not keep:
                keep = [int(np.argmax(lambdas))]
            corral_vecs = [corral_vecs[j] for j in keep]
            corral_perms = [corral_perms[j] for j in keep]
            lambdas = lambdas[keep]
            lam_sum = float(np.sum(lambdas))
            if lam_sum <= 0.0:
                lambdas = np.full(len(keep), 1.0 / len(keep), dtype=np.float64)
            else:
                lambdas = lambdas / lam_sum
            x = np.column_stack(corral_vecs) @ lambdas
            if theta <= 1e-15:
                break

    # Final candidate evaluation
    cand_set, cand_val = best_level_set_for(x)
    if cand_val < best_val:
        best_set, best_val = cand_set, cand_val
    neg_set = sorted(i for i in range(n) if x[i] < -1e-10)
    neg_val = float(f_eval(frozenset(neg_set)))
    if neg_val < best_val - 1e-13:
        best_set, best_val = neg_set, neg_val

    # INDEPENDENT SELF-CONTAINED CERTIFICATE VERIFICATION:
    # 1. Re-evaluate every extreme base b^(k) from its recorded permutation perm^(k)
    reconstructed_x = np.zeros(n, dtype=np.float64)
    lam_list = [float(w) for w in lambdas]
    for w_k, perm_k in zip(lam_list, corral_perms):
        b_k = _base_from_permutation(n, f_tilde, perm_k)
        reconstructed_x += w_k * b_k

    convex_weights_valid = bool(
        len(lam_list) >= 1
        and all(w >= -1e-12 for w in lam_list)
        and abs(sum(lam_list) - 1.0) <= 1e-10
    )
    x_reconstruction_err = float(np.linalg.norm(reconstructed_x - x))
    dual_lower_bound = f_empty + float(np.sum(np.minimum(reconstructed_x, 0.0)))
    x_at_s_star = f_empty + float(sum(reconstructed_x[i] for i in best_set))
    duality_gap = best_val - dual_lower_bound
    base_ineq_holds = bool(best_val >= x_at_s_star - 1e-8)

    # 2. Lovasz extension verification checks:
    #    f_hat(1_{S*}) == f_tilde(S*), f_hat(0) == 0, convexity midpoint check!
    ind_s_star = [1.0 if i in best_set else 0.0 for i in range(n)]
    lovasz_at_s_star = f_empty + _evaluate_lovasz_extension(n, f_tilde, ind_s_star)
    lovasz_at_all = f_empty + _evaluate_lovasz_extension(n, f_tilde, [1.0] * n)
    f_all = float(f_eval(frozenset(range(n))))
    # Convexity check: f_hat(0.5*a + 0.5*b) <= 0.5*f_hat(a) + 0.5*f_hat(b)
    p_a = [float((i + 1) / (n + 1)) for i in range(n)]
    p_b = [float((n - i) / (n + 1)) for i in range(n)]
    p_mid = [0.5 * (p_a[i] + p_b[i]) for i in range(n)]
    lv_a = _evaluate_lovasz_extension(n, f_tilde, p_a)
    lv_b = _evaluate_lovasz_extension(n, f_tilde, p_b)
    lv_mid = _evaluate_lovasz_extension(n, f_tilde, p_mid)
    lovasz_convex_ok = (lv_mid <= 0.5 * (lv_a + lv_b) + 1e-9)
    probe_val: float | None = None
    if lovasz_probe_point is not None:
        if len(lovasz_probe_point) != n:
            raise CombinatorialOracleError(f"lovasz_probe_point length {len(lovasz_probe_point)} != {n}.")
        probe_val = f_empty + _evaluate_lovasz_extension(n, f_tilde, lovasz_probe_point)

    lovasz_checks = {
        "lovasz_at_minimizer": lovasz_at_s_star,
        "minimizer_indicator_error": abs(lovasz_at_s_star - best_val),
        "full_set_indicator_error": abs(lovasz_at_all - f_all),
        "convexity_midpoint_satisfied": lovasz_convex_ok,
        "probe_value": probe_val,
    }

    # 3. Optional exhaustive 2^n cross-check when requested (for n <= 12)
    exhaustive_check: dict[str, Any] | None = None
    exhaustive_ok = True
    if verify_exhaustive:
        if n > MAX_SUBMODULAR_EXPLICIT_N:
            raise CombinatorialOracleError(
                f"verify_exhaustive is only supported for n <= {MAX_SUBMODULAR_EXPLICIT_N}, got {n}."
            )
        brute_min = float("inf")
        brute_set: list[int] = []
        max_base_viol = 0.0
        for mask in range(1 << n):
            s = frozenset(i for i in range(n) if (mask >> i) & 1)
            fv = float(f_eval(s))
            xv = f_empty + float(sum(reconstructed_x[i] for i in s))
            if xv - fv > max_base_viol:
                max_base_viol = xv - fv
            if fv < brute_min - 1e-13:
                brute_min = fv
                brute_set = sorted(s)
        exhaustive_ok = (abs(best_val - brute_min) <= 1e-8) and (max_base_viol <= 1e-8)
        exhaustive_check = {
            "subsets_evaluated": 1 << n,
            "brute_force_min_value": brute_min,
            "brute_force_minimizer": brute_set,
            "value_matches_brute_force": (abs(best_val - brute_min) <= 1e-8),
            "max_base_polytope_violation_all_subsets": max(0.0, float(max_base_viol)),
        }

    cert_verified = bool(
        submod_check["is_submodular"]
        and convex_weights_valid
        and x_reconstruction_err <= 1e-8
        and base_ineq_holds
        and duality_gap >= -1e-8
        and duality_gap <= max(1e-6, tol * 1000.0)
        and abs(lovasz_at_s_star - best_val) <= 1e-9
        and abs(lovasz_at_all - f_all) <= 1e-9
        and lovasz_convex_ok
        and exhaustive_ok
    )

    return {
        "num_elements": n,
        "minimizer_set": best_set,
        "primal_min_value": best_val,
        "f_empty": f_empty,
        "dual_lower_bound": dual_lower_bound,
        "duality_gap": max(0.0, float(duality_gap)) if abs(duality_gap) <= 1e-9 else float(duality_gap),
        "raw_duality_gap": float(duality_gap),
        "base_polytope_point_x": [float(v) for v in reconstructed_x],
        "x_at_minimizer": x_at_s_star,
        "f_S_star_ge_x_S_star": base_ineq_holds,
        "x_reconstruction_error": x_reconstruction_err,
        "convex_combination_weights": lam_list,
        "extreme_base_permutations": corral_perms,
        "corral_size": len(corral_perms),
        "major_iterations": major_iters,
        "minor_iterations": minor_iters,
        "submodularity_verification": submod_check,
        "lovasz_extension_checks": lovasz_checks,
        "exhaustive_verification": exhaustive_check,
        "certificate_verified": cert_verified,
    }


def _submodular_presets() -> dict[str, dict[str, Any]]:
    # 1. Directed s-t min-cut on 6-node flow network (source=0 pinned via modular -100, sink=5 pinned +100,
    #    or equivalently minimize cut on internal nodes {1,2,3,4} where source-edges become modular!)
    #    Better: direct cut on V = {0..5} with modular weights pinning s=0 in S and t=5 out of S:
    #    Let actual network have 6 nodes: 0=s, 5=t.
    #    Arcs (u -> v, cap): 0->1:10, 0->2:10, 1->2:2, 1->3:4, 1->4:8, 2->4:9, 4->3:6, 3->5:10, 4->5:10.
    #    Min s-t cut capacity = 19 (S={0,1,2,4}: 1->3 (4) + 4->3 (6) + 4->5 (10) = 20;
    #    wait S={0,2}: 0->1 (10) + 2->4 (9) = 19! Check max-flow: 0-1-3-5 (4), 0-1-4-5 (6), 0-2-4-5 (4), 0-2-4-3-5 (5) = 19!).
    #    Add modular shift m_0 = -50, m_5 = +50 so S* includes 0 and excludes 5 -> f(S*) = 19 - 50 = -31!
    st_min_cut_6 = {
        "function_type": "graph_cut",
        "num_elements": 6,
        "directed": True,
        "edges": [
            [0, 1, 10.0], [0, 2, 10.0], [1, 2, 2.0], [1, 3, 4.0],
            [1, 4, 8.0], [2, 4, 9.0], [4, 3, 6.0], [3, 5, 10.0], [4, 5, 10.0],
        ],
        "modular_weights": [-50.0, 0.0, 0.0, 0.0, 0.0, 50.0],
        "verify_exhaustive": True,
    }
    # 2. Undirected Ising / MRF cut energy on 8 nodes
    ising_cut_8 = {
        "function_type": "graph_cut",
        "num_elements": 8,
        "directed": False,
        "edges": [
            [0, 1, 3.0], [1, 2, 2.5], [2, 3, 3.0], [0, 4, 2.0],
            [1, 5, 4.0], [2, 6, 1.5], [3, 7, 3.5], [4, 5, 3.0],
            [5, 6, 2.0], [6, 7, 3.0], [0, 5, 1.0], [3, 6, 1.5],
        ],
        "modular_weights": [-4.0, -2.5, 1.5, 3.0, -3.5, -1.0, 2.5, 4.0],
        "verify_exhaustive": True,
    }
    # 3. Weighted set coverage minus modular profit/cost
    weighted_coverage_6 = {
        "function_type": "coverage",
        "num_elements": 6,
        "universe_weights": [4.0, 3.0, 5.0, 2.0, 6.0, 3.0, 4.0, 5.0],
        "sets": [
            [0, 1, 2],
            [1, 2, 3],
            [2, 4, 5],
            [4, 5, 6],
            [5, 6, 7],
            [0, 3, 7],
        ],
        "element_costs": [8.5, 6.0, 9.0, 10.5, 7.0, 6.5],
        "verify_exhaustive": True,
    }
    # 4. Graphic matroid rank shift f(S) = 2 * r_graphic(S) - sum_{e in S} w_e
    #    (finds densest edge subgraph!)
    graphic_density_7 = {
        "function_type": "matroid_rank_shift",
        "matroid_type": "graphic",
        "matroid_nodes": 5,
        "matroid_edges": [
            [0, 1], [1, 2], [2, 0],  # dense K3 (3 edges, rank 2 -> 2*2 - 3*1.6 = -0.8)
            [0, 3], [3, 4], [1, 3], [2, 4],
        ],
        "rank_scale": 2.0,
        "modular_weights": [1.6, 1.6, 1.6, 0.9, 0.7, 1.1, 0.8],
        "verify_exhaustive": True,
    }
    # 5. Positive-definite log-determinant shift f(S) = log det(K_{S,S} + 0.5 I) - sum w_i
    log_det_5 = {
        "function_type": "log_det",
        "num_elements": 5,
        "kernel_matrix": [
            [2.0, 0.8, 0.3, 0.1, 0.0],
            [0.8, 2.2, 0.7, 0.2, 0.1],
            [0.3, 0.7, 1.9, 0.6, 0.2],
            [0.1, 0.2, 0.6, 2.1, 0.9],
            [0.0, 0.1, 0.2, 0.9, 2.3],
        ],
        "jitter": 0.5,
        "modular_weights": [0.95, 0.85, 0.75, 0.9, 0.8],
        "verify_exhaustive": True,
    }
    return {
        "st_min_cut_6": st_min_cut_6,
        "ising_cut_8": ising_cut_8,
        "weighted_coverage_6": weighted_coverage_6,
        "graphic_matroid_density_7": graphic_density_7,
        "log_det_5": log_det_5,
    }


def _build_submodular_oracle(params: Mapping[str, Any]) -> tuple[int, Callable[[frozenset[int]], float], str]:
    ftype = str(params.get("function_type", "graph_cut"))

    if ftype == "graph_cut":
        n = _to_exact_int(params.get("num_elements", 0), "num_elements", min_val=0, max_val=MAX_SUBMODULAR_N)
        directed = bool(params.get("directed", False))
        raw_edges = params.get("edges", [])
        if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) > MAX_SUBMODULAR_EDGES:
            raise CombinatorialOracleError("Invalid or oversized 'edges' for graph_cut.")
        edges: list[tuple[int, int, float]] = []
        for idx, item in enumerate(raw_edges):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise CombinatorialOracleError(f"edges[{idx}] must be [u, v, non_negative_weight].")
            u = _to_exact_int(item[0], f"edges[{idx}][0]", min_val=0, max_val=max(0, n - 1))
            v = _to_exact_int(item[1], f"edges[{idx}][1]", min_val=0, max_val=max(0, n - 1))
            w = _to_finite_float(item[2], f"edges[{idx}][2]", min_val=0.0)
            edges.append((u, v, w))
        raw_mod = params.get("modular_weights", [0.0] * n)
        if not isinstance(raw_mod, (list, tuple)) or len(raw_mod) != n:
            raise CombinatorialOracleError(f"modular_weights must have length {n}.")
        mod_w = [_to_finite_float(raw_mod[i], f"modular_weights[{i}]") for i in range(n)]

        def f_cut(s: frozenset[int]) -> float:
            val = sum(mod_w[i] for i in s)
            for u, v, w in edges:
                if u in s and v not in s:
                    val += w
                if not directed and v in s and u not in s:
                    val += w
            return val

        return n, f_cut, ftype

    if ftype == "coverage":
        raw_sets = params.get("sets")
        raw_uw = params.get("universe_weights")
        if not isinstance(raw_sets, (list, tuple)) or not isinstance(raw_uw, (list, tuple)):
            raise CombinatorialOracleError("coverage requires 'sets' and 'universe_weights'.")
        n = len(raw_sets)
        if n > MAX_SUBMODULAR_N:
            raise CombinatorialOracleError(f"Number of sets {n} exceeds cap {MAX_SUBMODULAR_N}.")
        m_u = len(raw_uw)
        if m_u > MAX_SUBMODULAR_UNIVERSE:
            raise CombinatorialOracleError(f"Universe size {m_u} exceeds cap {MAX_SUBMODULAR_UNIVERSE}.")
        uw = [_to_finite_float(raw_uw[j], f"universe_weights[{j}]", min_val=0.0) for j in range(m_u)]
        sets_parsed: list[frozenset[int]] = []
        for i, st in enumerate(raw_sets):
            if not isinstance(st, (list, tuple)):
                raise CombinatorialOracleError(f"sets[{i}] must be a list of universe indices.")
            sets_parsed.append(
                frozenset(_to_exact_int(x, f"sets[{i}]", min_val=0, max_val=max(0, m_u - 1)) for x in st)
            )
        raw_costs = params.get("element_costs", [0.0] * n)
        if not isinstance(raw_costs, (list, tuple)) or len(raw_costs) != n:
            raise CombinatorialOracleError(f"element_costs must have length {n}.")
        costs = [_to_finite_float(raw_costs[i], f"element_costs[{i}]") for i in range(n)]

        def f_cov(s: frozenset[int]) -> float:
            covered: set[int] = set()
            for i in s:
                covered.update(sets_parsed[i])
            return sum(uw[j] for j in covered) - sum(costs[i] for i in s)

        return n, f_cov, ftype

    if ftype == "matroid_rank_shift":
        mtype = str(params.get("matroid_type", "graphic"))
        rank_scale = _to_finite_float(params.get("rank_scale", 1.0), "rank_scale", min_val=0.0)
        if mtype == "graphic":
            mn = _to_exact_int(params.get("matroid_nodes", 0), "matroid_nodes", min_val=1, max_val=MAX_MATROID_NODES)
            raw_me = params.get("matroid_edges", [])
            if not isinstance(raw_me, (list, tuple)) or len(raw_me) > MAX_SUBMODULAR_N:
                raise CombinatorialOracleError(f"matroid_edges must be list with len <= {MAX_SUBMODULAR_N}.")
            endpoints = [
                (
                    _to_exact_int(e[0], f"matroid_edges[{i}][0]", min_val=0, max_val=mn - 1),
                    _to_exact_int(e[1], f"matroid_edges[{i}][1]", min_val=0, max_val=mn - 1),
                )
                for i, e in enumerate(raw_me)
                if isinstance(e, (list, tuple)) and len(e) == 2
            ]
            if len(endpoints) != len(raw_me):
                raise CombinatorialOracleError("Each matroid_edge must be a [u, v] pair.")
            matroid: _BaseMatroid = _GraphicMatroid(mn, endpoints)
            n = len(endpoints)
        elif mtype == "partition":
            raw_groups = params.get("matroid_groups", [])
            if not isinstance(raw_groups, (list, tuple)) or len(raw_groups) > MAX_SUBMODULAR_N:
                raise CombinatorialOracleError(f"matroid_groups must be list with len <= {MAX_SUBMODULAR_N}.")
            groups = [str(g) for g in raw_groups]
            raw_caps = params.get("matroid_capacities", {})
            if not isinstance(raw_caps, Mapping):
                raise CombinatorialOracleError("matroid_capacities must be a mapping.")
            caps = {str(k): _to_exact_int(v, f"matroid_capacities[{k}]", min_val=0, max_val=MAX_SUBMODULAR_N) for k, v in raw_caps.items()}
            matroid = _PartitionMatroid(groups, caps)
            n = len(groups)
        else:
            raise CombinatorialOracleError(f"Unsupported matroid_type {mtype!r} for matroid_rank_shift.")
        raw_mod = params.get("modular_weights", [0.0] * n)
        if not isinstance(raw_mod, (list, tuple)) or len(raw_mod) != n:
            raise CombinatorialOracleError(f"modular_weights must have length {n}.")
        mod_w = [_to_finite_float(raw_mod[i], f"modular_weights[{i}]") for i in range(n)]

        def f_rank(s: frozenset[int]) -> float:
            return rank_scale * float(matroid.rank(list(s))) - sum(mod_w[i] for i in s)

        return n, f_rank, ftype

    if ftype == "log_det":
        raw_k = params.get("kernel_matrix")
        if not isinstance(raw_k, (list, tuple)) or len(raw_k) == 0:
            raise CombinatorialOracleError("log_det requires non-empty symmetric PSD 'kernel_matrix'.")
        n = len(raw_k)
        if n > MAX_SUBMODULAR_N:
            raise CombinatorialOracleError(f"kernel_matrix dim {n} exceeds cap {MAX_SUBMODULAR_N}.")
        k_mat = np.zeros((n, n), dtype=np.float64)
        for i, row in enumerate(raw_k):
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise CombinatorialOracleError(f"kernel_matrix row {i} must have length {n}.")
            for j, val in enumerate(row):
                k_mat[i, j] = _to_finite_float(val, f"kernel_matrix[{i}][{j}]")
        if float(np.max(np.abs(k_mat - k_mat.T))) > 1e-8:
            raise CombinatorialOracleError("kernel_matrix must be symmetric.")
        k_mat = 0.5 * (k_mat + k_mat.T)
        jitter = _to_finite_float(params.get("jitter", 0.5), "jitter", min_val=1e-6)
        min_eig = float(np.min(np.linalg.eigvalsh(k_mat)))
        if min_eig + jitter <= 1e-8:
            raise CombinatorialOracleError(f"kernel_matrix + jitter*I must be SPD (min eig={min_eig + jitter:.3g}).")
        k_spd = k_mat + jitter * np.eye(n, dtype=np.float64)
        raw_mod = params.get("modular_weights", [0.0] * n)
        if not isinstance(raw_mod, (list, tuple)) or len(raw_mod) != n:
            raise CombinatorialOracleError(f"modular_weights must have length {n}.")
        mod_w = [_to_finite_float(raw_mod[i], f"modular_weights[{i}]") for i in range(n)]

        def f_logdet(s: frozenset[int]) -> float:
            if not s:
                return 0.0
            idx = sorted(s)
            sub = k_spd[np.ix_(idx, idx)]
            sign_d, ld = np.linalg.slogdet(sub)
            if sign_d <= 0:
                raise CombinatorialOracleError("Submatrix determinant non-positive.")
            return float(ld) - sum(mod_w[i] for i in idx)

        return n, f_logdet, ftype

    if ftype == "explicit_table":
        n = _to_exact_int(params.get("num_elements", 0), "num_elements", min_val=0, max_val=MAX_SUBMODULAR_EXPLICIT_N)
        raw_vals = params.get("values")
        if not isinstance(raw_vals, (list, tuple)) or len(raw_vals) != (1 << n):
            raise CombinatorialOracleError(f"explicit_table requires 'values' list of exact length 2^{n} = {1 << n}.")
        table = [_to_finite_float(raw_vals[mask], f"values[{mask}]") for mask in range(1 << n)]

        def f_table(s: frozenset[int]) -> float:
            mask = 0
            for i in s:
                mask |= 1 << i
            return table[mask]

        return n, f_table, ftype

    raise CombinatorialOracleError(
        f"Unsupported function_type {ftype!r}; expected 'graph_cut', 'coverage', "
        f"'matroid_rank_shift', 'log_det', or 'explicit_table'."
    )


def action_submodular_minimization(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _submodular_presets()
    preset_name = params.get("preset")
    merged: dict[str, Any]
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif "function_type" not in params:
        preset_name = "st_min_cut_6"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    n, f_eval, ftype = _build_submodular_oracle(merged)
    max_iters = _to_exact_int(merged.get("max_iters", 250), "max_iters", min_val=1, max_val=MAX_SUBMODULAR_ITERS)
    tol = _to_finite_float(merged.get("tol", 1e-10), "tol", min_val=1e-14, max_val=1e-2)
    verify_exhaustive = bool(merged.get("verify_exhaustive", n <= 10))
    probe = merged.get("lovasz_probe_point")
    probe_list: list[float] | None = None
    if probe is not None:
        if not isinstance(probe, (list, tuple)):
            raise CombinatorialOracleError("'lovasz_probe_point' must be a list of floats.")
        probe_list = [_to_finite_float(v, f"lovasz_probe_point[{i}]") for i, v in enumerate(probe)]

    res = solve_fujishige_wolfe_sfm(
        n,
        f_eval,
        max_iters=max_iters,
        tol=tol,
        verify_exhaustive=verify_exhaustive,
        lovasz_probe_point=probe_list,
    )
    res["preset"] = preset_name
    res["function_type"] = ftype
    return _finalize_ok("submodular_minimization_fujishige_wolfe", res, start_t)


# ===========================================================================
# ACTION 5: CHU-LIU / EDMONDS SPANNING ARBORESCENCE + LAMINAR DUAL PACKING
# ===========================================================================

def _verify_laminar_family(sets: Sequence[frozenset[int]], root: int, num_nodes: int) -> bool:
    """Verify every S in family is non-empty, subset of V \\ {root}, distinct, and pairwise laminar."""
    seen: set[frozenset[int]] = set()
    for s in sets:
        if not s or root in s or any(v < 0 or v >= num_nodes for v in s):
            return False
        if s in seen:
            return False
        seen.add(s)
    lst = list(sets)
    for i in range(len(lst)):
        si = lst[i]
        for j in range(i + 1, len(lst)):
            sj = lst[j]
            inter = si & sj
            if inter and inter != si and inter != sj:
                return False
    return True


def solve_chu_liu_edmonds_arborescence(
    num_nodes: int,
    root: int,
    directed_edges: Sequence[tuple[int, int, Fraction]],
    *,
    sense: str = "min",
) -> dict[str, Any]:
    """Exact Chu-Liu / Edmonds minimum-weight (or maximum-weight) spanning arborescence
    with exact laminar-family dual packing certificate in exact `Fraction` arithmetic."""
    if sense not in ("min", "max"):
        raise CombinatorialOracleError(f"Unsupported sense {sense!r}; expected 'min' or 'max'.")

    if num_nodes == 0:
        raise CombinatorialOracleError("num_nodes must be >= 1 for arborescence.")
    if num_nodes == 1:
        return {
            "num_nodes": 1,
            "root": 0,
            "sense": sense,
            "feasible": True,
            "arborescence_edges": [],
            "primal_weight": 0.0,
            "primal_weight_rational": "0",
            "cycles_contracted": 0,
            "laminar_dual_certificate": {
                "dual_sets": [],
                "is_laminar": True,
                "dual_packing_value": 0.0,
                "dual_packing_value_rational": "0",
                "max_dual_violation": 0.0,
                "all_arborescence_arcs_tight": True,
                "complementary_slackness_all_sets_entered_once": True,
                "non_singleton_duals_sign_valid": True,
            },
            "exact_duality_gap": 0.0,
            "exact_duality_gap_rational": "0",
            "certificate_verified": True,
        }

    # Filter self-loops and root-entering arcs (neither can ever appear in any spanning arborescence rooted at root)
    sign = Fraction(1) if sense == "min" else Fraction(-1)
    arcs: list[tuple[int, int, Fraction, Fraction]] = []  # (u, v, orig_w, min_cost)
    self_loops_ignored = 0
    root_incoming_arcs_ignored = 0
    for u, v, w in directed_edges:
        if u == v:
            self_loops_ignored += 1
            continue
        if v == root:
            root_incoming_arcs_ignored += 1
            continue
        arcs.append((u, v, w, sign * w))

    # First check reachability from root (necessary & sufficient for feasibility!)
    out_adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v, _, _ in arcs:
        out_adj[u].append(v)
    reachable = [False] * num_nodes
    reachable[root] = True
    q: deque[int] = deque([root])
    while q:
        u = q.popleft()
        for v in out_adj[u]:
            if not reachable[v]:
                reachable[v] = True
                q.append(v)
    unreachable = [v for v in range(num_nodes) if not reachable[v]]
    if unreachable:
        # Independent verification of directed cut infeasibility witness S = unreachable:
        # delta^-(S) must be empty!
        unreach_set = set(unreachable)
        crossing = [(u, v) for u, v, _, _ in arcs if u not in unreach_set and v in unreach_set]
        return {
            "num_nodes": num_nodes,
            "root": root,
            "sense": sense,
            "feasible": False,
            "infeasibility_cut_witness": {
                "unreachable_set_S": unreachable,
                "root_outside_S": (root not in unreach_set),
                "incoming_arcs_delta_minus_S": len(crossing),
                "cut_empty_verified": (len(crossing) == 0 and root not in unreach_set),
            },
            "certificate_verified": (len(crossing) == 0 and root not in unreach_set),
        }

    # Phase 1: Primal-Dual Chu-Liu / Edmonds Cycle Contraction in exact Fraction arithmetic
    # Super-nodes represented by unique IDs; each super-node owns a frozenset of original vertices.
    super_members: dict[int, frozenset[int]] = {v: frozenset([v]) for v in range(num_nodes)}
    active_ids: list[int] = list(range(num_nodes))
    vert_to_super: list[int] = list(range(num_nodes))
    root_super = root
    next_super_id = num_nodes

    reduced_cost: list[Fraction] = [c for _, _, _, c in arcs]
    dual_map: dict[frozenset[int], Fraction] = {}
    # Contraction log for reverse unwinding:
    # (new_super_id, member_super_ids, cycle_arc_indices)
    contractions: list[tuple[int, list[int], list[int]]] = []

    while True:
        # Step 1: For every non-root active super-node W, find minimum-reduced-cost incoming arc
        #         and subtract its reduced cost from ALL arcs in delta^-(W), recording dual y_W!
        best_in_arc: dict[int, int] = {}
        best_in_cost: dict[int, Fraction] = {}
        for arc_idx, (u, v, _, _) in enumerate(arcs):
            su = vert_to_super[u]
            sv = vert_to_super[v]
            if su == sv or sv == root_super:
                continue
            rc = reduced_cost[arc_idx]
            prev_c = best_in_cost.get(sv)
            if prev_c is None or rc < prev_c:
                best_in_cost[sv] = rc
                best_in_arc[sv] = arc_idx

        # Apply dual shift y_W = best_in_cost[W] to all arcs entering W
        for sv in active_ids:
            if sv == root_super:
                continue
            delta = best_in_cost[sv]
            if delta != 0:
                s_set = super_members[sv]
                dual_map[s_set] = dual_map.get(s_set, Fraction(0)) + delta
                for arc_idx, (u, v, _, _) in enumerate(arcs):
                    if vert_to_super[u] != sv and vert_to_super[v] == sv:
                        reduced_cost[arc_idx] -= delta

        # Step 2: Detect directed cycles in the functional graph sv -> su(best_in_arc[sv])
        state: dict[int, int] = {sv: 0 for sv in active_ids}  # 0=unvisited, 1=visiting, 2=done
        state[root_super] = 2
        cycles_found: list[list[int]] = []

        for start in active_ids:
            if state[start] != 0:
                continue
            path: list[int] = []
            pos_in_path: dict[int, int] = {}
            cur = start
            while state[cur] == 0:
                state[cur] = 1
                pos_in_path[cur] = len(path)
                path.append(cur)
                in_arc = best_in_arc[cur]
                cur = vert_to_super[arcs[in_arc][0]]
            if state[cur] == 1:
                cyc = path[pos_in_path[cur] :]
                cycles_found.append(cyc)
            for node in path:
                state[node] = 2

        if not cycles_found:
            # Acyclic! `best_in_arc` on active super-nodes forms the optimal top-level arborescence.
            chosen_arc_indices: set[int] = {best_in_arc[sv] for sv in active_ids if sv != root_super}
            break

        # Step 3: Contract every detected cycle into a new super-node
        for cyc in cycles_found:
            cyc_set = set(cyc)
            cyc_arcs = [best_in_arc[sv] for sv in cyc]
            merged_verts = frozenset().union(*(super_members[sv] for sv in cyc))
            new_id = next_super_id
            next_super_id += 1
            super_members[new_id] = merged_verts
            for v in merged_verts:
                vert_to_super[v] = new_id
            active_ids = [sv for sv in active_ids if sv not in cyc_set] + [new_id]
            contractions.append((new_id, list(cyc), cyc_arcs))

    # Phase 2: Reverse unwinding of contracted cycles to reconstruct exact spanning arborescence T
    for new_id, cyc_members, cyc_arcs in reversed(contractions):
        merged_verts = super_members[new_id]
        # Find the unique chosen arc entering `merged_verts` from outside
        entering = [idx for idx in chosen_arc_indices if arcs[idx][0] not in merged_verts and arcs[idx][1] in merged_verts]
        if len(entering) != 1:
            raise CombinatorialOracleError(
                f"Internal unwinding invariant failed: expected 1 incoming arc to cycle super-node, got {len(entering)}."
            )
        entry_head = arcs[entering[0]][1]
        # Drop the single cycle arc entering the member super-node containing `entry_head`; add all others!
        dropped = 0
        for member_id, cyc_arc_idx in zip(cyc_members, cyc_arcs):
            if entry_head in super_members[member_id]:
                dropped += 1
            else:
                chosen_arc_indices.add(cyc_arc_idx)
        if dropped != 1:
            raise CombinatorialOracleError("Internal unwinding invariant failed: entry head not matched uniquely.")

    chosen_list = sorted(chosen_arc_indices)
    chosen_arcs = [arcs[idx] for idx in chosen_list]

    # INDEPENDENT PRIMAL VALIDATION OF SPANNING ARBORESCENCE T
    in_deg = [0] * num_nodes
    t_out: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v, _, _ in chosen_arcs:
        in_deg[v] += 1
        t_out[u].append(v)
    vis = [False] * num_nodes
    vis[root] = True
    tq: deque[int] = deque([root])
    while tq:
        u = tq.popleft()
        for v in t_out[u]:
            if not vis[v]:
                vis[v] = True
                tq.append(v)
    arborescence_valid = bool(
        len(chosen_arcs) == num_nodes - 1
        and in_deg[root] == 0
        and all(in_deg[v] == 1 for v in range(num_nodes) if v != root)
        and all(vis)
    )

    # Build clean laminar dual list (only non-zero duals, oriented to original sense)
    dual_items = sorted(
        [(s, sign * y) for s, y in dual_map.items() if y != 0],
        key=lambda item: (len(item[0]), sorted(item[0])),
    )
    dual_sets_only = [s for s, _ in dual_items]
    is_laminar = _verify_laminar_family(dual_sets_only, root, num_nodes)

    # Verify sign constraint on non-singleton sets (y_S >= 0 for min, y_S <= 0 for max)
    non_singleton_sign_ok = all(
        (y >= 0 if sense == "min" else y <= 0)
        for s, y in dual_items
        if len(s) >= 2
    )

    # INDEPENDENT DUAL FEASIBILITY & TIGHTNESS ON EVERY ORIGINAL ARC
    max_dual_viol = Fraction(0)
    all_t_tight = True
    chosen_idx_set = set(chosen_list)
    for arc_idx, (u, v, orig_w, _) in enumerate(arcs):
        load = sum((y for s, y in dual_items if u not in s and v in s), Fraction(0))
        if sense == "min":
            # Require load <= orig_w
            viol = load - orig_w
        else:
            # Require load >= orig_w
            viol = orig_w - load
        if viol > max_dual_viol:
            max_dual_viol = viol
        if arc_idx in chosen_idx_set and load != orig_w:
            all_t_tight = False

    # INDEPENDENT COMPLEMENTARY SLACKNESS: every S in L must have |delta^-_T(S)| == 1!
    cs_all_once = True
    dual_cert_records: list[dict[str, Any]] = []
    for s, y in dual_items:
        entered_by = sum(1 for u, v, _, _ in chosen_arcs if u not in s and v in s)
        if entered_by != 1:
            cs_all_once = False
        dual_cert_records.append({
            "subset_S": sorted(s),
            "dual_y": float(y),
            "dual_y_rational": _frac_str(y),
            "arborescence_arcs_entering_S": entered_by,
        })

    primal_weight = sum((orig_w for _, _, orig_w, _ in chosen_arcs), Fraction(0))
    dual_value = sum((y for _, y in dual_items), Fraction(0))
    exact_gap = (primal_weight - dual_value) if sense == "min" else (dual_value - primal_weight)

    cert_verified = bool(
        arborescence_valid
        and is_laminar
        and non_singleton_sign_ok
        and max_dual_viol == 0
        and all_t_tight
        and cs_all_once
        and exact_gap == 0
    )

    return {
        "num_nodes": num_nodes,
        "num_edges": len(arcs),
        "self_loops_ignored": self_loops_ignored,
        "root_incoming_arcs_ignored": root_incoming_arcs_ignored,
        "root": root,
        "sense": sense,
        "feasible": True,
        "arborescence_edges": [
            {"u": u, "v": v, "weight": float(orig_w), "weight_rational": _frac_str(orig_w)}
            for u, v, orig_w, _ in chosen_arcs
        ],
        "primal_weight": float(primal_weight),
        "primal_weight_rational": _frac_str(primal_weight),
        "cycles_contracted": len(contractions),
        "arborescence_is_valid": arborescence_valid,
        "laminar_dual_certificate": {
            "dual_sets": dual_cert_records,
            "num_dual_sets": len(dual_cert_records),
            "is_laminar": is_laminar,
            "non_singleton_duals_sign_valid": non_singleton_sign_ok,
            "dual_packing_value": float(dual_value),
            "dual_packing_value_rational": _frac_str(dual_value),
            "max_dual_violation": float(max_dual_viol),
            "all_arborescence_arcs_tight": all_t_tight,
            "complementary_slackness_all_sets_entered_once": cs_all_once,
        },
        "exact_duality_gap": float(exact_gap),
        "exact_duality_gap_rational": _frac_str(exact_gap),
        "certificate_verified": cert_verified,
    }


def _arborescence_presets() -> dict[str, dict[str, Any]]:
    # 1. Classic 5-node Chu-Liu cycle contraction (identical graph to matroid_intersection preset #5!)
    classic_5 = {
        "num_nodes": 5,
        "root": 0,
        "sense": "min",
        "edges": [
            [0, 1, 10], [0, 2, 9],
            [1, 2, 2], [2, 3, 3], [3, 1, 1],  # tight cycle 1->2->3->1
            [2, 4, 6], [3, 4, 4], [1, 4, 8],
        ],
    }
    # 2. Nested 2-level cycle contraction:
    #    Inner cycle {1, 2} (weights 1, 1); after contracting {1, 2}, outer cycle {{1,2}, 3, 4}
    #    forms via {1,2}->3 (2), 3->4 (2), 4->1 (3), while root 0 reaches {1,2,3,4} via expensive edges!
    nested_cycles_6 = {
        "num_nodes": 6,
        "root": 0,
        "sense": "min",
        "edges": [
            # Inner tight cycle 1 <-> 2
            [1, 2, 1], [2, 1, 1],
            # Outer cycle wrapping {1,2} with 3 and 4
            [2, 3, 2], [3, 4, 2], [4, 1, 3],
            # Root entry arcs (expensive, forcing both contractions!)
            [0, 1, 12], [0, 3, 11], [0, 4, 14],
            # Leaf 5 hanging off cycle
            [3, 5, 4], [4, 5, 7], [0, 5, 20],
        ],
    }
    # 3. Double disjoint inner cycles merging into an outer super-cycle (7 nodes, 3 contractions!)
    double_cycle_7 = {
        "num_nodes": 7,
        "root": 0,
        "sense": "min",
        "edges": [
            # Inner cycle A: 1 <-> 2
            [1, 2, 1], [2, 1, 1],
            # Inner cycle B: 3 <-> 4
            [3, 4, 1], [4, 3, 1],
            # Outer cycle linking A, B, and 5
            [2, 3, 3], [4, 5, 2], [5, 1, 3],
            # Root entry arcs
            [0, 1, 15], [0, 3, 14], [0, 5, 13],
            # Extra node 6
            [5, 6, 4], [2, 6, 5], [0, 6, 18],
        ],
    }
    # 4. Negative weights + rational weights
    negative_5 = {
        "num_nodes": 5,
        "root": 0,
        "sense": "min",
        "edges": [
            [0, 1, "5/2"], [0, 2, "3"],
            [1, 2, "-4"], [2, 3, "-3"], [3, 1, "-2"],
            [2, 4, "-1/2"], [3, 4, "-5/2"], [0, 4, "4"],
        ],
    }
    # 5. Disconnected infeasible directed graph (nodes 3, 4 unreachable from root 0)
    disconnected_5 = {
        "num_nodes": 5,
        "root": 0,
        "sense": "min",
        "edges": [
            [0, 1, 2], [1, 2, 3],
            [3, 4, 1], [4, 3, 1], [3, 1, 5],  # edge leaves {3,4} to 1, none enters {3,4}!
        ],
    }
    return {
        "classic_chuliu_5": classic_5,
        "nested_cycles_6": nested_cycles_6,
        "double_cycle_contraction_7": double_cycle_7,
        "negative_weights_5": negative_5,
        "disconnected_infeasible_5": disconnected_5,
    }


def action_edmonds_arborescence(params: Mapping[str, Any]) -> dict[str, Any]:
    start_t = time.perf_counter()
    presets = _arborescence_presets()
    preset_name = params.get("preset")
    merged: dict[str, Any]
    if preset_name is not None:
        if not isinstance(preset_name, str) or preset_name not in presets:
            raise CombinatorialOracleError(
                f"Unknown preset {preset_name!r}; valid presets: {sorted(presets.keys())}."
            )
        merged = copy.deepcopy(presets[preset_name])
        for k, v in params.items():
            if k != "preset":
                merged[k] = v
    elif "num_nodes" not in params and "edges" not in params:
        preset_name = "nested_cycles_6"
        merged = copy.deepcopy(presets[preset_name])
    else:
        merged = dict(params)

    num_nodes = _to_exact_int(merged.get("num_nodes"), "num_nodes", min_val=1, max_val=MAX_ARBORESCENCE_NODES)
    root = _to_exact_int(merged.get("root", 0), "root", min_val=0, max_val=num_nodes - 1)
    sense = str(merged.get("sense", "min"))
    raw_edges = merged.get("edges", [])
    if not isinstance(raw_edges, (list, tuple)):
        raise CombinatorialOracleError("'edges' must be a list of [u, v, weight] triples or dicts.")
    if len(raw_edges) > MAX_ARBORESCENCE_EDGES:
        raise CombinatorialOracleError(f"Edge count {len(raw_edges)} exceeds cap {MAX_ARBORESCENCE_EDGES}.")

    parsed_edges: list[tuple[int, int, Fraction]] = []
    for idx, item in enumerate(raw_edges):
        if isinstance(item, Mapping):
            u = _to_exact_int(item.get("u"), f"edges[{idx}].u", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item.get("v"), f"edges[{idx}].v", min_val=0, max_val=num_nodes - 1)
            w = _to_exact_fraction(item.get("weight", 1), f"edges[{idx}].weight")
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            u = _to_exact_int(item[0], f"edges[{idx}][0]", min_val=0, max_val=num_nodes - 1)
            v = _to_exact_int(item[1], f"edges[{idx}][1]", min_val=0, max_val=num_nodes - 1)
            w = _to_exact_fraction(item[2], f"edges[{idx}][2]")
        else:
            raise CombinatorialOracleError(f"edges[{idx}] must be [u, v, weight] or {{u, v, weight}}.")
        parsed_edges.append((u, v, w))

    res = solve_chu_liu_edmonds_arborescence(num_nodes, root, parsed_edges, sense=sense)
    res["preset"] = preset_name
    return _finalize_ok("edmonds_arborescence_chu_liu_witness", res, start_t)


# ===========================================================================
# UNIFIED FUZZER-PROOF DISPATCHER
# ===========================================================================

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "edmonds_blossom_matching_with_tutte_berge_witness": action_edmonds_blossom_matching,
    "matroid_intersection_with_minimax_witness": action_matroid_intersection,
    "weighted_bipartite_hungarian_dual_cert": action_weighted_bipartite_hungarian,
    "submodular_minimization_fujishige_wolfe": action_submodular_minimization,
    "edmonds_arborescence_chu_liu_witness": action_edmonds_arborescence,
}


def dispatch_matroid_matching_submodular_oracle(payload: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    action_name: str | None = None
    try:
        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _finalize_error(f"JSON payload exceeds cap ({MAX_JSON_ARG_BYTES} bytes).")
            parsed = json.loads(payload)
            if not isinstance(parsed, dict):
                return _finalize_error("JSON payload must decode to a JSON object.")
            data: dict[str, Any] = parsed
        elif isinstance(payload, Mapping):
            data = dict(payload)
        else:
            return _finalize_error(f"Payload must be a dict or JSON string, got {type(payload).__name__}.")

        _check_input_tree(data)

        raw_action = data.get("action")
        raw_mode = data.get("mode")
        if raw_action is not None and raw_mode is not None:
            if not isinstance(raw_action, str) or not isinstance(raw_mode, str):
                return _finalize_error("'action' and 'mode' must be strings.")
            if raw_action.strip() != raw_mode.strip():
                return _finalize_error(f"Conflicting 'action' ({raw_action!r}) and 'mode' ({raw_mode!r}).")
            chosen = raw_action
        elif raw_action is not None:
            chosen = raw_action
        elif raw_mode is not None:
            chosen = raw_mode
        else:
            return _finalize_error("Missing required string argument 'action' (or 'mode').")

        if not isinstance(chosen, str) or not chosen.strip():
            return _finalize_error("Invalid empty/non-string 'action'.")
        if len(chosen) > 128:
            return _finalize_error("Argument 'action' exceeds maximum length (128).")
        action_name = chosen.strip()

        if action_name not in _ACTION_HANDLERS:
            return _finalize_error(
                f"Unknown action {action_name!r}; supported actions: {list(SUPPORTED_ACTIONS)}.",
                action=action_name,
                error_code="UNKNOWN_ACTION",
            )

        if "params" in data:
            raw_params = data["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _finalize_error(
                        f"JSON 'params' exceeds cap ({MAX_JSON_ARG_BYTES} bytes).",
                        action=action_name,
                    )
                raw_params = json.loads(raw_params)
            if raw_params is None:
                params: dict[str, Any] = {}
            elif isinstance(raw_params, Mapping):
                params = dict(raw_params)
            else:
                return _finalize_error(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            _check_input_tree(params)
        else:
            params = {k: v for k, v in data.items() if k not in ("action", "mode")}

        return _ACTION_HANDLERS[action_name](params)
    except CombinatorialOracleError as exc:
        return _finalize_error(str(exc), action=action_name, error_code="VALIDATION_ERROR")
    except Exception as exc:
        return _finalize_error(f"{type(exc).__name__}: {exc}", action=action_name, error_code="INTERNAL_GUARD_ERROR")


dispatch = dispatch_matroid_matching_submodular_oracle


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #131 / Engine #85."""
    return dispatch_matroid_matching_submodular_oracle(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_matroid_matching_submodular_oracle({"action": arguments, "params": dict(params)})
    return dispatch_matroid_matching_submodular_oracle(arguments)


# ===========================================================================
# 14-INVARIANT DETERMINISTIC CERTIFICATION SUITE (`--certify`)
# ===========================================================================

def certify_matroid_matching_submodular_oracle(out_path: Path | str | None = None) -> dict[str, Any]:
    """Run all 14 quantitative mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Petersen graph exact matching |M|=5 and Tutte-Berge zero duality gap
    r1 = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_blossom_matching_with_tutte_berge_witness",
        "params": {"preset": "petersen"},
    })
    checks["inv01_edmonds_petersen_perfect_matching_and_tutte_berge_gap_zero"] = bool(
        r1.get("ok")
        and r1.get("primal_matching_size") == 5
        and r1.get("is_perfect_matching") is True
        and r1.get("exact_duality_gap") == 0
        and r1.get("certificate_verified") is True
    )
    summary["petersen_matching_size"] = r1.get("primal_matching_size")

    # INV 02: Deep nested blossom expansion (depth >= 2) with exact Tutte-Berge gap == 0
    # Construct explicit nested blossom graph with greedy-free search so depth >= 2 blossoms contract!
    r2 = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_blossom_matching_with_tutte_berge_witness",
        "params": {
            "num_nodes": 12,
            "edges": [
                [0, 1], [1, 2], [2, 3], [3, 4], [4, 2],  # inner triangle {2,3,4}
                [3, 5], [5, 6], [6, 0],                  # outer odd cycle wrapping {2,3,4}
                [6, 7], [7, 8], [8, 1],                  # third cycle
                [4, 9], [9, 10], [10, 4],                # second triangle {4,9,10}
                [7, 11],                                 # escape leaf
            ],
        },
    })
    # Also test specifically constructed forced-nested-blossom graph (augment through depth-2 blossom!)
    r2_nested = solve_edmonds_blossom_matching(
        11,
        [
            # Pre-matched chain: (1,2), (3,4), (5,6), (7,8), (9,10)? Let Edmonds find from empty:
            # Forced depth-2 nesting via concentric odd cycles C3 inside C5 inside C7:
            (0, 1), (1, 2), (2, 0),
            (2, 3), (3, 4), (4, 5), (5, 0),
            (4, 6), (6, 7), (7, 8), (8, 1),
            (7, 9), (9, 10), (10, 6),
        ],
        greedy_init=True,
    )
    max_nested_depth = max(r2.get("max_blossom_nesting_depth", 0), r2_nested.get("max_blossom_nesting_depth", 0))
    total_bloss = r2.get("blossoms_contracted", 0) + r2_nested.get("blossoms_contracted", 0)
    checks["inv02_edmonds_nested_blossom_contraction_and_duality_zero"] = bool(
        r2.get("ok")
        and r2.get("certificate_verified") is True
        and r2.get("exact_duality_gap") == 0
        and r2_nested.get("certificate_verified") is True
        and r2_nested.get("exact_duality_gap") == 0
        and max_nested_depth >= 2
        and total_bloss >= 3
    )
    summary["nested_blossom_max_depth"] = max_nested_depth
    summary["nested_blossom_total_contracted"] = total_bloss

    # INV 03: Non-trivial Tutte-Berge barrier U (|U|>=2, D!=empty, C!=empty, odd(G-U)=5, |M|=8)
    r3 = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_blossom_matching_with_tutte_berge_witness",
        "params": {"preset": "tutte_claw_barrier"},
    })
    tb3 = r3.get("tutte_berge_certificate", {})
    ge3 = r3.get("gallai_edmonds_decomposition", {})
    checks["inv03_edmonds_nontrivial_tutte_berge_barrier_and_gallai_edmonds"] = bool(
        r3.get("ok")
        and r3.get("primal_matching_size") == 8
        and tb3.get("barrier_size") == 2
        and tb3.get("odd_component_count") == 5
        and len(ge3.get("C", [])) == 4
        and r3.get("exact_duality_gap") == 0
        and r3.get("certificate_verified") is True
    )
    summary["tutte_barrier_U"] = tb3.get("barrier_U")

    # INV 04: Unweighted matroid intersection (rainbow tree + rainbow bottleneck minimax |I|=r1(U)+r2(E\U))
    r4a = dispatch_matroid_matching_submodular_oracle({
        "action": "matroid_intersection_with_minimax_witness",
        "params": {"preset": "rainbow_spanning_tree"},
    })
    r4b = dispatch_matroid_matching_submodular_oracle({
        "action": "matroid_intersection_with_minimax_witness",
        "params": {"preset": "rainbow_forest_bottleneck"},
    })
    mm4b = r4b.get("edmonds_minimax_certificate", {})
    checks["inv04_matroid_intersection_rainbow_tree_and_bottleneck_minimax_zero"] = bool(
        r4a.get("ok")
        and r4a.get("optimal_cardinality") == 4
        and r4a.get("exact_duality_gap") == 0.0
        and r4a.get("certificate_verified") is True
        and r4b.get("ok")
        and r4b.get("optimal_cardinality") == 3
        and mm4b.get("r1_of_U", 0) > 0
        and mm4b.get("r2_of_E_minus_U", 0) > 0
        and mm4b.get("exact_cardinality_gap") == 0
        and r4b.get("certificate_verified") is True
    )
    summary["rainbow_tree_size"] = r4a.get("optimal_cardinality")
    summary["rainbow_bottleneck_r1_plus_r2"] = [mm4b.get("r1_of_U"), mm4b.get("r2_of_E_minus_U")]

    # INV 05: Weighted matroid intersection with Frank weight-splitting exact zero duality gap
    r5 = dispatch_matroid_matching_submodular_oracle({
        "action": "matroid_intersection_with_minimax_witness",
        "params": {"preset": "weighted_rainbow_tree"},
    })
    fw5 = r5.get("frank_weight_splitting_certificate", {})
    checks["inv05_matroid_intersection_weighted_frank_splitting_zero_gap"] = bool(
        r5.get("ok")
        and r5.get("certificate_verified") is True
        and r5.get("exact_duality_gap_rational") == "0"
        and fw5.get("split_sum_matches_weights") is True
        and fw5.get("m1_greedy_matches_selected") is True
        and fw5.get("m2_greedy_matches_selected") is True
    )
    summary["weighted_rainbow_opt_weight"] = r5.get("optimal_weight")

    # INV 06: Cross-engine parity: Graphic cap Head-Partition Matroid Intersection == Chu-Liu Arborescence!
    r6_mi = dispatch_matroid_matching_submodular_oracle({
        "action": "matroid_intersection_with_minimax_witness",
        "params": {"preset": "arborescence_matroid_intersection"},
    })
    r6_cl = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_arborescence_chu_liu_witness",
        "params": {"preset": "classic_chuliu_5"},
    })
    parity_ok = (
        r6_mi.get("ok")
        and r6_cl.get("ok")
        and r6_mi.get("certificate_verified") is True
        and r6_cl.get("certificate_verified") is True
        and abs((-float(r6_mi["optimal_weight"])) - float(r6_cl["primal_weight"])) == 0.0
    )
    checks["inv06_matroid_intersection_vs_chuliu_arborescence_exact_parity"] = bool(parity_ok)
    summary["arborescence_parity_weight"] = r6_cl.get("primal_weight")

    # INV 07: Exact square Hungarian max-weight matching with zero-gap dual potentials (u, v)
    r7 = dispatch_matroid_matching_submodular_oracle({
        "action": "weighted_bipartite_hungarian_dual_cert",
        "params": {"preset": "assignment_5x5"},
    })
    checks["inv07_hungarian_square_max_weight_zero_gap_potentials"] = bool(
        r7.get("ok")
        and r7.get("feasible") is True
        and r7.get("matching_size") == 5
        and r7.get("exact_duality_gap_rational") == "0"
        and r7.get("max_dual_violation") == 0.0
        and r7.get("all_matched_edges_tight") is True
        and r7.get("certificate_verified") is True
    )
    summary["hungarian_5x5_opt"] = r7.get("primal_objective")

    # INV 08: Rectangular rational + negative-weight optional Hungarian + Hall infeasibility witness
    r8a = dispatch_matroid_matching_submodular_oracle({
        "action": "weighted_bipartite_hungarian_dual_cert",
        "params": {"preset": "rectangular_4x6"},
    })
    r8b = dispatch_matroid_matching_submodular_oracle({
        "action": "weighted_bipartite_hungarian_dual_cert",
        "params": {"preset": "negative_weights_max_matching"},
    })
    r8c = dispatch_matroid_matching_submodular_oracle({
        "action": "weighted_bipartite_hungarian_dual_cert",
        "params": {"preset": "hall_infeasible_sparse"},
    })
    checks["inv08_hungarian_rectangular_rational_optional_and_hall_witness"] = bool(
        r8a.get("ok")
        and r8a.get("certificate_verified") is True
        and r8a.get("exact_duality_gap_rational") == "0"
        and r8b.get("ok")
        and r8b.get("certificate_verified") is True
        and r8b.get("exact_duality_gap_rational") == "0"
        and r8b.get("matching_size") == 3
        and r8c.get("ok")
        and r8c.get("feasible") is False
        and r8c.get("certificate_verified") is True
    )
    summary["hungarian_rect_opt_rational"] = r8a.get("primal_objective_rational")

    # INV 09: Fujishige-Wolfe SFM on directed s-t min-cut & Ising MRF cut
    r9a = dispatch_matroid_matching_submodular_oracle({
        "action": "submodular_minimization_fujishige_wolfe",
        "params": {"preset": "st_min_cut_6"},
    })
    r9b = dispatch_matroid_matching_submodular_oracle({
        "action": "submodular_minimization_fujishige_wolfe",
        "params": {"preset": "ising_cut_8"},
    })
    checks["inv09_submodular_fujishige_wolfe_st_min_cut_and_ising_exact"] = bool(
        r9a.get("ok")
        and r9a.get("certificate_verified") is True
        and abs(float(r9a.get("primal_min_value", 0.0)) - (-31.0)) <= 1e-9
        and float(r9a.get("duality_gap", 1.0)) <= 1e-8
        and r9a.get("exhaustive_verification", {}).get("value_matches_brute_force") is True
        and r9b.get("ok")
        and r9b.get("certificate_verified") is True
        and float(r9b.get("duality_gap", 1.0)) <= 1e-8
        and r9b.get("exhaustive_verification", {}).get("value_matches_brute_force") is True
    )
    summary["sfm_st_min_cut_value"] = float(r9a.get("primal_min_value", 0.0)) + 50.0
    summary["sfm_st_min_cut_gap"] = r9a.get("duality_gap")

    # INV 10: Fujishige-Wolfe SFM on weighted coverage & graphic matroid rank shift
    r10a = dispatch_matroid_matching_submodular_oracle({
        "action": "submodular_minimization_fujishige_wolfe",
        "params": {"preset": "weighted_coverage_6"},
    })
    r10b = dispatch_matroid_matching_submodular_oracle({
        "action": "submodular_minimization_fujishige_wolfe",
        "params": {"preset": "graphic_matroid_density_7"},
    })
    checks["inv10_submodular_fujishige_wolfe_coverage_and_matroid_rank_exact"] = bool(
        r10a.get("ok")
        and r10a.get("certificate_verified") is True
        and float(r10a.get("duality_gap", 1.0)) <= 1e-8
        and r10a.get("exhaustive_verification", {}).get("value_matches_brute_force") is True
        and r10b.get("ok")
        and r10b.get("certificate_verified") is True
        and float(r10b.get("duality_gap", 1.0)) <= 1e-8
        and r10b.get("exhaustive_verification", {}).get("value_matches_brute_force") is True
    )
    summary["sfm_graphic_density_minimizer"] = r10b.get("minimizer_set")

    # INV 11: Fujishige-Wolfe SFM on SPD log-determinant submodular function
    r11 = dispatch_matroid_matching_submodular_oracle({
        "action": "submodular_minimization_fujishige_wolfe",
        "params": {"preset": "log_det_5"},
    })
    checks["inv11_submodular_fujishige_wolfe_log_det_exact"] = bool(
        r11.get("ok")
        and r11.get("certificate_verified") is True
        and float(r11.get("duality_gap", 1.0)) <= 1e-8
        and r11.get("exhaustive_verification", {}).get("value_matches_brute_force") is True
    )
    summary["sfm_log_det_gap"] = r11.get("duality_gap")

    # INV 12: Chu-Liu/Edmonds nested multi-cycle contraction + exact laminar dual packing
    r12a = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_arborescence_chu_liu_witness",
        "params": {"preset": "nested_cycles_6"},
    })
    r12b = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_arborescence_chu_liu_witness",
        "params": {"preset": "double_cycle_contraction_7"},
    })
    checks["inv12_arborescence_nested_cycle_contraction_and_laminar_dual_zero_gap"] = bool(
        r12a.get("ok")
        and r12a.get("cycles_contracted", 0) >= 2
        and r12a.get("exact_duality_gap_rational") == "0"
        and r12a.get("laminar_dual_certificate", {}).get("is_laminar") is True
        and r12a.get("laminar_dual_certificate", {}).get("complementary_slackness_all_sets_entered_once") is True
        and r12a.get("certificate_verified") is True
        and r12b.get("ok")
        and r12b.get("cycles_contracted", 0) >= 3
        and r12b.get("exact_duality_gap_rational") == "0"
        and r12b.get("certificate_verified") is True
    )
    summary["arborescence_double_cycle_contractions"] = r12b.get("cycles_contracted")
    summary["arborescence_double_cycle_weight"] = r12b.get("primal_weight")

    # INV 13: Chu-Liu/Edmonds negative/rational weights & disconnected cut infeasibility witness
    r13a = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_arborescence_chu_liu_witness",
        "params": {"preset": "negative_weights_5"},
    })
    r13b = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_arborescence_chu_liu_witness",
        "params": {"preset": "disconnected_infeasible_5"},
    })
    checks["inv13_arborescence_negative_rational_and_infeasible_cut_witness"] = bool(
        r13a.get("ok")
        and r13a.get("certificate_verified") is True
        and r13a.get("exact_duality_gap_rational") == "0"
        and r13b.get("ok")
        and r13b.get("feasible") is False
        and r13b.get("certificate_verified") is True
    )
    summary["arborescence_neg_weight_rational"] = r13a.get("primal_weight_rational")

    # INV 14: Owner-Sovereign contract, schema identity, strict JSON, and fuzzer fail-closed guards
    f_nan = dispatch_matroid_matching_submodular_oracle({
        "action": "weighted_bipartite_hungarian_dual_cert",
        "params": {"weight_matrix": [[float("nan")]]},
    })
    f_huge = dispatch_matroid_matching_submodular_oracle({
        "action": "edmonds_blossom_matching_with_tutte_berge_witness",
        "params": {"num_nodes": 10000, "edges": []},
    })
    f_bad_act = dispatch_matroid_matching_submodular_oracle({"action": "nonexistent_action"})
    schema_obj = get_openai_tool_schema()
    checks["inv14_owner_sovereign_strict_json_schema_and_fuzzer_fail_closed"] = bool(
        f_nan.get("ok") is False
        and f_huge.get("ok") is False
        and f_bad_act.get("ok") is False
        and schema_obj["function"]["name"] == TOOL_NAME
        and len(schema_obj["function"]["parameters"]["properties"]["action"]["enum"]) == 5
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["can_refuse"] is False
        and OWNER_SOVEREIGN_CONTRACT["can_override_owner"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total
    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": MODULE_VERSION,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    if out_path is not None:
        p = Path(out_path)
        if not p.is_absolute():
            p = LAB_ROOT / p
        p = _validate_safe_out_path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


certify_oracle = certify_matroid_matching_submodular_oracle


# ===========================================================================
# CLI ENTRYPOINT
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-48C Tool #131 / Engine #85: Edmonds General Blossom Matching, "
            "Matroid Intersection, Hungarian Matching, Fujishige-Wolfe Submodular Minimization "
            "& Chu-Liu/Edmonds Spanning Arborescence Primal-Dual Witness Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 14-invariant certification.")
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
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic certification demo without writing disk.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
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
        verdict = verify_matroid_matching_submodular_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_matroid_matching_submodular_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_matroid_matching_submodular_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_matroid_matching_submodular_oracle(out_path=out_p)
        verdict = verify_matroid_matching_submodular_receipt(out_p)
        out_summary = {
            "schema_version": cert["schema_version"],
            "tool": cert["tool"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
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
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "MATROID_MATCHING_SUBMODULAR_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "CombinatorialOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "solve_edmonds_blossom_matching",
    "solve_matroid_intersection",
    "solve_weighted_bipartite_hungarian",
    "solve_fujishige_wolfe_sfm",
    "solve_chu_liu_edmonds_arborescence",
    "dispatch_matroid_matching_submodular_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_matroid_matching_submodular_oracle",
    "certify_oracle",
    "verify_matroid_matching_submodular_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
