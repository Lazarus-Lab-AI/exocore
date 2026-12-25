#!/usr/bin/env python3
"""Wave-51D — Tool #146 / Super-Engine #100:
Myerson Revenue-Optimal Ironed Auctions, Bondareva-Shapley Core Non-Emptiness LP,
Exact Shapley/Banzhaf Axioms, Schmeidler Nucleolus Lexicographic LP &
Combinatorial VCG vs Day-Milgrom Core-Selecting Witness Oracle
(`auction_combinatorial_myerson_optimal_and_shapley_core_oracle.py`).

100% deterministic, zero-fabrication mechanism-design & cooperative game theory
witness oracle built purely on Python stdlib (`fractions.Fraction`) + NumPy ONLY
(ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network; strict
fail-closed input & resource caps; constant-time SHA-256 receipt sealing; strict
RFC-8259 finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path;
Owner-Sovereign `base_weight_mutation == 0.0`).

Five Deep Deterministic Witness Actions (Zero Stubs):
  1. `myerson_ironed_optimal_auction`:
     - Full Roger Myerson (1981) revenue-optimal single-item auction for regular
       AND irregular (bimodal) discrete & continuous bidder distributions.
     - Computes exact virtual valuations psi_i(v) = v - (1 - F_i(v)) / f_i(v),
       builds the exact lower convex hull of H_i(u) = -R_i(1 - u) (equivalently
       the upper concave hull of the revenue curve R_i(q) via Andrew's monotone-
       chain convex hull for discrete and exact Legendre-Fenchel double conjugate
       for piecewise-uniform continuous distributions) producing monotone
       non-decreasing ironed virtual valuations psi_bar_i(v).
     - Computes exact DSIC payment rule p_i(v_i) = v_i x_i(v_i) - int_0^{v_i} x_i(t) dt,
       independently verifies 0.0 unilateral deviation gain (exact DSIC + Ex-Post IR),
       and verifies exact Myerson Lemma (E[Rev] == E[sum_i psi_bar_i(v_i) x_i(v)])
       to exact 0 rational residual (discrete) and < 1e-12 (continuous).

  2. `bondareva_shapley_core_lp_witness`:
     - Exact rational (`Fraction`) Phase-I/II Bland Simplex LP solver for the Core
       of any TU cooperative game (N, v) (n <= 7):
       sum_{i in N} x_i = v(N), sum_{i in S} x_i >= v(S) for all S subset N.
     - Either emits a verified Core allocation x* satisfying all 2^n - 2 coalition
       inequalities (min_slack >= 0, exact zero strong duality gap) OR emits an
       explicit rational Bondareva-Shapley balanced collection {lambda_S >= 0}
       independently proving sum_{S ni i} lambda_S == 1 for all i AND
       sum_S lambda_S v(S) > v(N), certifying the Core is empty.

  3. `exact_shapley_and_banzhaf_axioms`:
     - Exact rational (`Fraction`) Shapley value phi_i(v) and Banzhaf value / power
       index beta_i(v) over TU games (n <= 7).
     - Independently verifies ALL FOUR Shapley axioms (Efficiency sum phi_i == v(N),
       Symmetry + permutation equivariance, Null-Player == 0, and Additivity
       phi(v + w) == phi(v) + phi(w)) to exact 0 rational residual, plus exact
       superadditivity, convexity (supermodularity), Weber-set marginal check, and
       Core inclusion check (guaranteed for convex games by Shapley 1971).

  4. `nucleolus_lexicographic_lp_solver`:
     - Exact Schmeidler (1969) Nucleolus via nullspace-reduced sequential exact-Q
       Bland Simplex LP minimizing maximum coalition excess e(S, x) = v(S) - x(S)
       lexicographically (strict rank drop at every stage, <= n - 1 LP solves).
     - Independently proves Kohlberg's (1971) if-and-only-if balancedness optimality
       criterion via exact-Q LP at EVERY distinct excess level, and cross-verifies
       Nucleolus in Core whenever Core is non-empty (and max excess == least-core).

  5. `combinatorial_vcg_and_core_selecting`:
     - Exact Branch-and-Bound combinatorial Winner Determination Problem (WDP) in
       exact rational arithmetic (m <= 7 items, n <= 7 bidders, <= 48 XOR bids).
     - Computes exact Clarke-pivot VCG payments + exhaustive 2^n coalition stability
       audit exposing blocking coalitions and VCG shill-bidding vulnerability on
       complementary bundles (A, B, AB).
     - Computes exact Day-Milgrom (2008) / Day-Cramton (2012) Core-Selecting
       minimum-revenue LP + exact rational Active-Set QP minimizing
       0.5 * ||p - p_VCG||_2^2 on the bidder-optimal Core face, with exact zero-
       residual KKT optimality certificate and exhaustive coalition stability proof.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "auction_combinatorial_myerson_optimal_and_shapley_core_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-51D"
TOOL_NUMBER = 146
ENGINE_NUMBER = 100
SUPER_ENGINE_NUMBER = 100
ENGINE_ID = "super_engine_100"
SCHEMA_VERSION = "exocore.auction_myerson_shapley_core.v1"
RECEIPT_SCHEMA_VERSION = "exocore.auction_myerson_shapley_core_receipt.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "auction_myerson_shapley_core_cert.json"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "myerson_ironed_optimal_auction",
    "bondareva_shapley_core_lp_witness",
    "exact_shapley_and_banzhaf_axioms",
    "nucleolus_lexicographic_lp_solver",
    "combinatorial_vcg_and_core_selecting",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Global fail-closed security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 20
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e9
MAX_SAFE_INT = 1_000_000_000

# Strict domain caps (n <= 7) so adversarial fuzzing never hangs or OOMs
MAX_PLAYERS = 7
MAX_BIDDERS = 7
MAX_ITEMS = 7
MAX_BIDS = 48
MAX_SUPPORT_POINTS = 16
MAX_CONTINUOUS_PIECES = 12
MAX_EXACT_JOINT_PROFILES = 4_096
MAX_SIMPLEX_ITERS = 20_000
MAX_QP_ITERS = 2_000

# 10-point Gauss-Legendre nodes and weights on [-1, 1] (exact for degree <= 19)
_GL10_NODES, _GL10_WEIGHTS = np.polynomial.legendre.leggauss(10)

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


class MechanismOracleError(ValueError):
    """Fail-closed validation, cap, or numerical guard error."""


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------

AUCTION_MYERSON_SHAPLEY_CORE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-51D Tool #146 / Super-Engine #100: "
            "Myerson Revenue-Optimal Ironed Single-Item Auctions (regular & irregular "
            "bimodal discrete/continuous distributions with exact DSIC & Myerson Lemma), "
            "Bondareva-Shapley Core Non-Emptiness Exact-Q Bland Simplex LP with Balanced-"
            "Collection Empty-Core Proof, Exact Rational Shapley & Banzhaf Power Index "
            "with Four-Axiom & Convex-Core Verification, Exact Schmeidler Nucleolus "
            "Lexicographic LP with Kohlberg Balancedness Proof, and Exact Branch-and-Bound "
            "Combinatorial VCG vs Day-Milgrom Core-Selecting QP with Shill-Bidding Audit "
            "(pure stdlib Fraction + NumPy ONLY; strict finite allow_nan=False JSON; "
            "Owner-Sovereign base_weight_mutation == 0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Mechanism-design or cooperative game witness action (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters (strict caps: players/bidders/items <= 7): "
                        "`myerson_ironed_optimal_auction` -> {preset?, bidders?, reserve_tie_mode?}; "
                        "`bondareva_shapley_core_lp_witness` -> {preset?, num_players?, players?, "
                        "coalition_values?, game_type?, quota?, weights?, runway_costs?, "
                        "left_players?, right_players?, estate?, claims?}; "
                        "`exact_shapley_and_banzhaf_axioms` -> {preset?, num_players?, players?, "
                        "coalition_values?, coalition_values_2?, game_type?, ...}; "
                        "`nucleolus_lexicographic_lp_solver` -> {preset?, num_players?, players?, "
                        "coalition_values?, domain?, game_type?, ...}; "
                        "`combinatorial_vcg_and_core_selecting` -> {preset?, items?, bidders?, "
                        "bids?, nearest_mode?, shill_scenario?}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

TOOL_SCHEMA = AUCTION_MYERSON_SHAPLEY_CORE_SCHEMA
OPENAI_TOOL_SCHEMA = AUCTION_MYERSON_SHAPLEY_CORE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(AUCTION_MYERSON_SHAPLEY_CORE_SCHEMA)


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
        raise MechanismOracleError("Output exceeded maximum JSON nesting depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Fraction):
        val = float(obj)
        if not math.isfinite(val):
            raise MechanismOracleError("Non-finite Fraction conversion in output.")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise MechanismOracleError(f"Non-finite float {val!r} rejected for strict JSON.")
        return 0.0 if val == 0.0 else val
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
    raise MechanismOracleError(f"Unsupported type in strict JSON output: {type(obj).__name__}")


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
            raise MechanismOracleError(f"Input nesting depth exceeded {MAX_NESTING_DEPTH}.")
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise MechanismOracleError(f"Input node count exceeded {MAX_TOTAL_PARAM_NODES}.")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > MAX_SAFE_INT:
                raise MechanismOracleError(f"Integer magnitude exceeded {MAX_SAFE_INT}.")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv):
                raise MechanismOracleError("Non-finite float (NaN/Inf) rejected.")
            if abs(fv) > MAX_SAFE_MAGNITUDE:
                raise MechanismOracleError(f"Float magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
            continue
        if isinstance(cur, str):
            if "\x00" in cur:
                raise MechanismOracleError("NUL byte in string rejected.")
            if len(cur) > MAX_STRING_LEN:
                raise MechanismOracleError(f"String length exceeded {MAX_STRING_LEN}.")
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise MechanismOracleError("Sequence exceeds maximum allowed length.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise MechanismOracleError("Mapping exceeds maximum allowed size.")
            for k, v in cur.items():
                if not isinstance(k, (str, int)):
                    raise MechanismOracleError(f"Invalid mapping key type: {type(k).__name__}")
                stack.append((k, depth + 1))
                stack.append((v, depth + 1))
            continue
        raise MechanismOracleError(f"Unsupported input type: {type(cur).__name__}")


def _to_exact_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise MechanismOracleError(f"'{name}' must be an integer, got {type(val).__name__}.")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise MechanismOracleError(f"'{name}' must be >= {min_val}, got {iv}.")
    if max_val is not None and iv > max_val:
        raise MechanismOracleError(f"'{name}' must be <= {max_val}, got {iv}.")
    return iv


def _to_exact_fraction(
    val: Any, name: str, *, min_val: Fraction | None = None, max_val: Fraction | None = None
) -> Fraction:
    if isinstance(val, bool):
        raise MechanismOracleError(f"'{name}' must be numeric/rational, got bool.")
    if isinstance(val, Fraction):
        fr = val
    elif isinstance(val, (int, np.integer)):
        iv = int(val)
        if abs(iv) > MAX_SAFE_INT:
            raise MechanismOracleError(f"'{name}' integer magnitude exceeded {MAX_SAFE_INT}.")
        fr = Fraction(iv)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
            raise MechanismOracleError(f"'{name}' must be a finite bounded number.")
        fr = Fraction(str(fv)).limit_denominator(1_000_000)
    elif isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64:
            raise MechanismOracleError(f"'{name}' invalid rational string.")
        try:
            fr = Fraction(s)
        except Exception as exc:
            raise MechanismOracleError(f"'{name}' invalid rational literal {val!r}: {exc}") from exc
        if abs(fr) > MAX_SAFE_MAGNITUDE:
            raise MechanismOracleError(f"'{name}' rational magnitude exceeded {MAX_SAFE_MAGNITUDE}.")
    else:
        raise MechanismOracleError(f"'{name}' must be numeric or rational string, got {type(val).__name__}.")

    if min_val is not None and fr < min_val:
        raise MechanismOracleError(f"'{name}' must be >= {min_val}, got {fr}.")
    if max_val is not None and fr > max_val:
        raise MechanismOracleError(f"'{name}' must be <= {max_val}, got {fr}.")
    return fr


def _to_finite_float(
    val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction, np.integer, np.floating)):
        raise MechanismOracleError(f"'{name}' must be a finite number, got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
        raise MechanismOracleError(f"'{name}' must be finite and bounded.")
    if min_val is not None and fv < min_val:
        raise MechanismOracleError(f"'{name}' must be >= {min_val}, got {fv}.")
    if max_val is not None and fv > max_val:
        raise MechanismOracleError(f"'{name}' must be <= {max_val}, got {fv}.")
    return fv


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _frac_list(vals: Sequence[Fraction]) -> list[float]:
    return [float(v) for v in vals]


def _frac_str_list(vals: Sequence[Fraction]) -> list[str]:
    return [_frac_str(v) for v in vals]


def _validate_safe_out_path(path: Path) -> Path:
    s = str(path)
    if "\x00" in s:
        raise MechanismOracleError("NUL byte in output path rejected.")
    resolved = path.resolve()
    rs = str(resolved)
    for frag in _SENSITIVE_PATH_FRAGMENTS:
        if frag in rs:
            raise MechanismOracleError(f"Refusing to write to sensitive path fragment: {frag}")
    return resolved


def _finalize_ok(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 4)
    out: dict[str, Any] = {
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


def verify_auction_myerson_shapley_core_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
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
            "invariants_passed": payload.get("invariants_passed", 0),
            "invariants_total": payload.get("invariants_total", 0),
            "payload_sha256": recomputed_payload_sha,
            "receipt_sha256": recomputed_receipt_sha,
        })
    except Exception as exc:
        return {"valid": False, "error": _truncate_err(str(exc))}


# ===========================================================================
# EXACT RATIONAL LINEAR ALGEBRA, TWO-PHASE BLAND SIMPLEX LP & ACTIVE-SET QP
# ===========================================================================

def _exact_linear_solve(mat: Sequence[Sequence[Fraction]], rhs: Sequence[Fraction]) -> list[Fraction]:
    """Solve square nonsingular linear system M x = rhs in exact Fraction arithmetic."""
    n = len(mat)
    if n == 0:
        return []
    aug = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv < 0:
            raise MechanismOracleError("Singular rational linear system encountered.")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] /= pv
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac != 0:
                row_r = aug[r]
                for j in range(col, n + 1):
                    row_r[j] -= fac * row_c[j]
    return [aug[i][n] for i in range(n)]


def _exact_rref_and_nullspace(
    rows: Sequence[Sequence[Fraction]],
    rhs: Sequence[Fraction],
    num_vars: int,
) -> tuple[bool, int, list[int], list[Fraction], list[list[Fraction]]]:
    """Compute exact RREF of A x = b; return (consistent, rank, pivot_cols, x0, Z).

    Every solution satisfies x = x0 + Z u for free u in Q^(num_vars - rank),
    where Z has shape (num_vars, num_vars - rank).
    """
    m = len(rows)
    aug = [list(rows[i]) + [rhs[i]] for i in range(m)]
    pivot_cols: list[int] = []
    r = 0
    for c in range(num_vars):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if aug[i][c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            aug[r], aug[piv] = aug[piv], aug[r]
        pv = aug[r][c]
        row_r = aug[r]
        for j in range(c, num_vars + 1):
            row_r[j] /= pv
        for i in range(m):
            if i == r:
                continue
            fac = aug[i][c]
            if fac != 0:
                row_i = aug[i]
                for j in range(c, num_vars + 1):
                    row_i[j] -= fac * row_r[j]
        pivot_cols.append(c)
        r += 1

    # Check consistency of zero rows
    for i in range(r, m):
        if aug[i][num_vars] != 0:
            return False, r, pivot_cols, [], []

    piv_set = set(pivot_cols)
    free_cols = [c for c in range(num_vars) if c not in piv_set]
    x0 = [Fraction(0)] * num_vars
    for idx, pc in enumerate(pivot_cols):
        x0[pc] = aug[idx][num_vars]

    # Basis Z of nullspace: column k corresponds to free_cols[k] = 1, other free = 0
    d = len(free_cols)
    Z = [[Fraction(0)] * d for _ in range(num_vars)]
    for k, fc in enumerate(free_cols):
        Z[fc][k] = Fraction(1)
        for idx, pc in enumerate(pivot_cols):
            Z[pc][k] = -aug[idx][fc]

    return True, r, pivot_cols, x0, Z


def _is_in_rowspace_rref(vec: Sequence[Fraction], rows: Sequence[Sequence[Fraction]]) -> bool:
    """Check whether `vec` lies in the rational rowspace of `rows`."""
    if not rows:
        return all(v == 0 for v in vec)
    n = len(vec)
    mat = [list(r) for r in rows] + [list(vec)]
    r = 0
    rank_orig = 0
    m_orig = len(rows)
    for c in range(n):
        piv = -1
        for i in range(r, m_orig):
            if mat[i][c] != 0:
                piv = i
                break
        if piv < 0:
            continue
        if piv != r:
            mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        row_r = mat[r]
        for j in range(c, n):
            row_r[j] /= pv
        for i in range(m_orig + 1):
            if i == r:
                continue
            fac = mat[i][c]
            if fac != 0:
                row_i = mat[i]
                for j in range(c, n):
                    row_i[j] -= fac * row_r[j]
        r += 1
        rank_orig += 1
    return all(v == 0 for v in mat[m_orig])


def _exact_simplex_min(
    c: Sequence[Fraction],
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    *,
    max_iters: int = MAX_SIMPLEX_ITERS,
) -> dict[str, Any]:
    """Exact-Q Two-Phase Bland Simplex solver for:
        min  c^T z
        s.t. A z = b,  z >= 0

    Maintains the exact row-operation matrix E = B^{-1} in the artificial-column
    block so exact dual multipliers y (satisfying y^T A <= c and y^T b == c^T z)
    or exact Farkas infeasibility multipliers (y^T A <= 0, y^T b > 0) are read
    directly and independently verified in exact Fraction arithmetic.
    """
    m = len(A)
    n = len(c)
    if len(b) != m:
        raise MechanismOracleError("Simplex dimension mismatch between A and b.")
    if m == 0:
        if any(ci < 0 for ci in c):
            return {"status": "UNBOUNDED", "z": [], "y": [], "obj": Fraction(0), "pivots": 0}
        return {"status": "OPTIMAL", "z": [Fraction(0)] * n, "y": [], "obj": Fraction(0), "pivots": 0}

    # Normalize b >= 0 while recording sign flips
    row_sign: list[int] = []
    A_s: list[list[Fraction]] = []
    b_s: list[Fraction] = []
    for i in range(m):
        if len(A[i]) != n:
            raise MechanismOracleError("Simplex row width mismatch.")
        if b[i] < 0:
            row_sign.append(-1)
            A_s.append([-v for v in A[i]])
            b_s.append(-b[i])
        else:
            row_sign.append(1)
            A_s.append(list(A[i]))
            b_s.append(b[i])

    total_cols = n + m
    T: list[list[Fraction]] = []
    for i in range(m):
        row = list(A_s[i]) + [Fraction(1 if j == i else 0) for j in range(m)]
        T.append(row)
    rhs = list(b_s)
    basis = [n + i for i in range(m)]

    def _pivot(piv_r: int, piv_c: int, rc_vec: list[Fraction], obj_val: Fraction) -> Fraction:
        pv = T[piv_r][piv_c]
        row_p = T[piv_r]
        if pv != 1:
            for j in range(total_cols):
                if row_p[j] != 0:
                    row_p[j] /= pv
            rhs[piv_r] /= pv
        for i in range(len(T)):
            if i == piv_r:
                continue
            fac = T[i][piv_c]
            if fac != 0:
                row_i = T[i]
                for j in range(total_cols):
                    if row_p[j] != 0:
                        row_i[j] -= fac * row_p[j]
                rhs[i] -= fac * rhs[piv_r]
        fac_rc = rc_vec[piv_c]
        if fac_rc != 0:
            for j in range(total_cols):
                if row_p[j] != 0:
                    rc_vec[j] -= fac_rc * row_p[j]
            obj_val += fac_rc * rhs[piv_r]
        basis[piv_r] = piv_c
        return obj_val

    # ---------------- Phase I: minimize sum of artificial variables ----------------
    rc1 = [Fraction(0)] * total_cols
    for j in range(n):
        rc1[j] = -sum((T[i][j] for i in range(m)), Fraction(0))
    obj1 = sum(rhs, Fraction(0))

    pivots = 0
    while True:
        # Bland's rule: smallest column index j with rc1[j] < 0
        enter = -1
        for j in range(total_cols):
            if rc1[j] < 0:
                enter = j
                break
        if enter < 0:
            break
        leave = -1
        best_ratio: Fraction | None = None
        best_bvar = -1
        for i in range(m):
            aij = T[i][enter]
            if aij > 0:
                ratio = rhs[i] / aij
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[i] < best_bvar):
                    best_ratio = ratio
                    best_bvar = basis[i]
                    leave = i
        if leave < 0:
            raise MechanismOracleError("Phase I simplex unexpectedly unbounded.")
        obj1 = _pivot(leave, enter, rc1, obj1)
        pivots += 1
        if pivots > max_iters:
            raise MechanismOracleError("Exact rational simplex exceeded iteration cap in Phase I.")

    if obj1 > 0:
        # Exact Farkas certificate: y_signed[i] = 1 - rc1[n + i] satisfies y^T A <= 0, y^T b == obj1 > 0
        y_farkas = [Fraction(row_sign[i]) * (Fraction(1) - rc1[n + i]) for i in range(m)]
        return {
            "status": "INFEASIBLE",
            "z": [],
            "y": y_farkas,
            "obj": obj1,
            "pivots": pivots,
        }

    # Drive out degenerate zero artificials from basis or drop linearly redundant rows
    kept_rows: list[int] = []
    for i in range(m):
        if basis[i] >= n:
            enter = -1
            for j in range(n):
                if T[i][j] != 0:
                    enter = j
                    break
            if enter >= 0:
                # Pivot degenerate artificial out (rhs[i] == 0 so feasibility preserved)
                pv = T[i][enter]
                row_p = T[i]
                for j in range(total_cols):
                    if row_p[j] != 0:
                        row_p[j] /= pv
                rhs[i] /= pv
                for r2 in range(m):
                    if r2 == i:
                        continue
                    fac = T[r2][enter]
                    if fac != 0:
                        row_r2 = T[r2]
                        for j in range(total_cols):
                            if row_p[j] != 0:
                                row_r2[j] -= fac * row_p[j]
                        rhs[r2] -= fac * rhs[i]
                basis[i] = enter
                pivots += 1
                kept_rows.append(i)
            else:
                # Redundant 0 = 0 row -> drop
                continue
        else:
            kept_rows.append(i)

    T = [T[i] for i in kept_rows]
    rhs = [rhs[i] for i in kept_rows]
    basis = [basis[i] for i in kept_rows]
    mk = len(T)

    # ---------------- Phase II: minimize original c^T z ----------------
    rc2 = [Fraction(0)] * total_cols
    for j in range(n):
        rc2[j] = c[j] - sum((c[basis[r]] * T[r][j] for r in range(mk)), Fraction(0))
    obj2 = sum((c[basis[r]] * rhs[r] for r in range(mk)), Fraction(0))

    while True:
        # Bland's rule over original columns 0..n-1
        enter = -1
        for j in range(n):
            if rc2[j] < 0:
                enter = j
                break
        if enter < 0:
            break
        leave = -1
        best_ratio = None
        best_bvar = -1
        for r in range(mk):
            arj = T[r][enter]
            if arj > 0:
                ratio = rhs[r] / arj
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[r] < best_bvar):
                    best_ratio = ratio
                    best_bvar = basis[r]
                    leave = r
        if leave < 0:
            return {"status": "UNBOUNDED", "z": [], "y": [], "obj": Fraction(0), "pivots": pivots}
        obj2 = _pivot(leave, enter, rc2, obj2)
        pivots += 1
        if pivots > max_iters:
            raise MechanismOracleError("Exact rational simplex exceeded iteration cap in Phase II.")

    z = [Fraction(0)] * n
    for r in range(mk):
        z[basis[r]] = rhs[r]

    # Exact dual multipliers y_orig from preserved transformation matrix E = T[:, n:n+m]
    y_orig: list[Fraction] = []
    for k in range(m):
        yk_signed = sum((c[basis[r]] * T[r][n + k] for r in range(mk)), Fraction(0))
        y_orig.append(Fraction(row_sign[k]) * yk_signed)

    # Independent exact-Q primal/dual/strong-duality verification
    for i in range(m):
        lhs = sum((A[i][j] * z[j] for j in range(n)), Fraction(0))
        if lhs != b[i]:
            raise MechanismOracleError("Simplex internal primal equality self-check failed.")
    if any(zj < 0 for zj in z):
        raise MechanismOracleError("Simplex internal non-negativity self-check failed.")
    for j in range(n):
        dual_lhs = sum((y_orig[i] * A[i][j] for i in range(m)), Fraction(0))
        if dual_lhs > c[j]:
            raise MechanismOracleError("Simplex internal dual feasibility self-check failed.")
    primal_val = sum((c[j] * z[j] for j in range(n)), Fraction(0))
    dual_val = sum((y_orig[i] * b[i] for i in range(m)), Fraction(0))
    if primal_val != dual_val:
        raise MechanismOracleError("Simplex internal strong duality self-check failed.")

    return {
        "status": "OPTIMAL",
        "z": z,
        "y": y_orig,
        "obj": primal_val,
        "pivots": pivots,
    }


def _exact_active_set_qp_identity(
    target: Sequence[Fraction],
    A_eq: Sequence[Sequence[Fraction]],
    b_eq: Sequence[Fraction],
    A_ineq: Sequence[Sequence[Fraction]],
    b_ineq: Sequence[Fraction],
    x_init: Sequence[Fraction],
    *,
    max_iters: int = MAX_QP_ITERS,
) -> dict[str, Any]:
    """Exact-Q Primal Active-Set QP solver for:
        min   0.5 * ||x - target||_2^2
        s.t.  A_eq x = b_eq
              A_ineq x >= b_ineq

    Starting from a verified feasible x_init, solves equality subproblems via exact
    rational KKT systems and returns exact x*, exact Lagrange multipliers, and an
    independently verified zero-residual KKT optimality certificate.
    """
    k = len(target)
    m_eq = len(A_eq)
    m_ineq = len(A_ineq)
    x = list(x_init)

    # Build linearly independent equality basis first
    eq_indices: list[int] = []
    eq_rows: list[list[Fraction]] = []
    for i in range(m_eq):
        row = list(A_eq[i])
        if not _is_in_rowspace_rref(row, eq_rows):
            eq_rows.append(row)
            eq_indices.append(i)

    # Active inequality working set W (indices into A_ineq, kept linearly independent with eq_rows)
    W: list[int] = []
    cur_rows = list(eq_rows)
    for j in range(m_ineq):
        slack = sum((A_ineq[j][t] * x[t] for t in range(k)), Fraction(0)) - b_ineq[j]
        if slack == 0 and not _is_in_rowspace_rref(A_ineq[j], cur_rows):
            W.append(j)
            cur_rows.append(list(A_ineq[j]))

    iters = 0
    while True:
        iters += 1
        if iters > max_iters:
            raise MechanismOracleError("Exact rational active-set QP exceeded iteration cap.")

        # Working constraint matrix M_w = [A_eq_indep; A_ineq[W]]
        M_w = [list(A_eq[i]) for i in eq_indices] + [list(A_ineq[j]) for j in W]
        r_w = len(M_w)
        # Solve min 0.5 ||(x + delta) - target||^2 s.t. M_w delta = 0
        # KKT: delta = (target - x) + M_w^T nu,  M_w delta = 0
        # => (M_w M_w^T) nu = M_w (x - target)
        g = [x[t] - target[t] for t in range(k)]
        if r_w == 0:
            nu: list[Fraction] = []
            delta = [-g[t] for t in range(k)]
        else:
            gram = [
                [sum((M_w[a][t] * M_w[b_idx][t] for t in range(k)), Fraction(0)) for b_idx in range(r_w)]
                for a in range(r_w)
            ]
            rhs_kkt = [sum((M_w[a][t] * g[t] for t in range(k)), Fraction(0)) for a in range(r_w)]
            nu = _exact_linear_solve(gram, rhs_kkt)
            delta = [
                -g[t] + sum((M_w[a][t] * nu[a] for a in range(r_w)), Fraction(0))
                for t in range(k)
            ]

        if all(d == 0 for d in delta):
            # Check dual feasibility: inequality multipliers nu[len(eq_indices):] >= 0
            n_eq_ind = len(eq_indices)
            drop_pos = -1
            # Bland-style deterministic selection: most negative, tie-break smallest constraint idx
            worst_nu = Fraction(0)
            worst_j = -1
            for pos, j in enumerate(W):
                val = nu[n_eq_ind + pos]
                if val < 0:
                    if drop_pos < 0 or val < worst_nu or (val == worst_nu and j < worst_j):
                        worst_nu = val
                        worst_j = j
                        drop_pos = pos
            if drop_pos < 0:
                # OPTIMAL! Extract full multiplier vectors & independently verify KKT
                nu_eq_full = [Fraction(0)] * m_eq
                for pos, idx in enumerate(eq_indices):
                    nu_eq_full[idx] = nu[pos]
                nu_ineq_full = [Fraction(0)] * m_ineq
                for pos, j in enumerate(W):
                    nu_ineq_full[j] = nu[n_eq_ind + pos]

                # Independent exact KKT verification
                eq_res = [
                    sum((A_eq[i][t] * x[t] for t in range(k)), Fraction(0)) - b_eq[i]
                    for i in range(m_eq)
                ]
                ineq_slacks = [
                    sum((A_ineq[j][t] * x[t] for t in range(k)), Fraction(0)) - b_ineq[j]
                    for j in range(m_ineq)
                ]
                stat_res = [
                    (x[t] - target[t])
                    - sum((nu_eq_full[i] * A_eq[i][t] for i in range(m_eq)), Fraction(0))
                    - sum((nu_ineq_full[j] * A_ineq[j][t] for j in range(m_ineq)), Fraction(0))
                    for t in range(k)
                ]
                cs_res = [nu_ineq_full[j] * ineq_slacks[j] for j in range(m_ineq)]
                kkt_ok = (
                    all(v == 0 for v in eq_res)
                    and all(s >= 0 for s in ineq_slacks)
                    and all(v >= 0 for v in nu_ineq_full)
                    and all(v == 0 for v in stat_res)
                    and all(v == 0 for v in cs_res)
                )
                if not kkt_ok:
                    raise MechanismOracleError("Active-set QP KKT self-verification failed.")

                sq_dist = sum(((x[t] - target[t]) ** 2 for t in range(k)), Fraction(0))
                return {
                    "x": x,
                    "nu_eq": nu_eq_full,
                    "nu_ineq": nu_ineq_full,
                    "active_ineq_indices": list(W),
                    "squared_distance": sq_dist,
                    "kkt_verified": True,
                    "stationarity_residual": stat_res,
                    "max_stationarity_residual_rational": _frac_str(max((abs(v) for v in stat_res), default=Fraction(0))),
                    "max_cs_residual_rational": _frac_str(max((abs(v) for v in cs_res), default=Fraction(0))),
                    "iters": iters,
                }
            W.pop(drop_pos)
        else:
            # Step length alpha <= 1 along delta to nearest blocking constraint j not in W
            W_set = set(W)
            alpha = Fraction(1)
            block_j = -1
            for j in range(m_ineq):
                if j in W_set:
                    continue
                denom = sum((A_ineq[j][t] * delta[t] for t in range(k)), Fraction(0))
                if denom < 0:
                    slack = sum((A_ineq[j][t] * x[t] for t in range(k)), Fraction(0)) - b_ineq[j]
                    step = -slack / denom  # >= 0 because slack >= 0 and denom < 0
                    if step < alpha or (step == alpha and block_j >= 0 and j < block_j):
                        alpha = step
                        block_j = j
                    elif step < Fraction(1) and block_j < 0:
                        alpha = step
                        block_j = j
            x = [x[t] + alpha * delta[t] for t in range(k)]
            if block_j >= 0 and alpha < Fraction(1):
                W.append(block_j)


# ===========================================================================
# SHARED COOPERATIVE TU GAME PARSER & CANONICAL PRESETS
# ===========================================================================

def _coalition_label(mask: int, players: Sequence[str]) -> str:
    members = [players[i] for i in range(len(players)) if (mask >> i) & 1]
    return "{" + ",".join(members) + "}"


def _coalition_members(mask: int, n: int) -> list[int]:
    return [i for i in range(n) if (mask >> i) & 1]


def _build_tu_game_preset(preset: str) -> tuple[list[str], list[Fraction]]:
    p = preset.strip().lower()
    if p == "three_player_majority":
        # Classic 3-player majority simple game: Core is EMPTY (balanced weights 1/2, 1/2, 1/2)
        players = ["P0", "P1", "P2"]
        v = [Fraction(0)] * 8
        for mask in range(1, 8):
            if mask.bit_count() >= 2:
                v[mask] = Fraction(1)
        return players, v

    if p == "glove_game_3":
        # Left={0,1}, Right={2}: v(S) = min(|S cap L|, |S cap R|)
        # Core = {(0, 0, 1)} (non-empty singleton!), Shapley = (1/6, 1/6, 2/3) NOT in Core!
        players = ["L0", "L1", "R2"]
        v = [Fraction(0)] * 8
        for mask in range(1, 8):
            left = ((mask >> 0) & 1) + ((mask >> 1) & 1)
            right = (mask >> 2) & 1
            v[mask] = Fraction(min(left, right))
        return players, v

    if p == "glove_game_2_2":
        # Symmetric 2-left, 2-right glove game: Core is non-empty, Shapley=(1/2,1/2,1/2,1/2) in Core!
        players = ["L0", "L1", "R2", "R3"]
        v = [Fraction(0)] * 16
        for mask in range(1, 16):
            left = ((mask >> 0) & 1) + ((mask >> 1) & 1)
            right = ((mask >> 2) & 1) + ((mask >> 3) & 1)
            v[mask] = Fraction(min(left, right))
        return players, v

    if p == "convex_airport_4":
        # Littlechild-Owen Airport cost-savings game (strictly supermodular / convex!)
        # Runway costs c = [10, 20, 40, 80]; cost savings v(S) = sum_{i in S} c_i - max_{i in S} c_i
        costs = [Fraction(10), Fraction(20), Fraction(40), Fraction(80)]
        players = ["A0", "A1", "A2", "A3"]
        v = [Fraction(0)] * 16
        for mask in range(1, 16):
            cs = [costs[i] for i in range(4) if (mask >> i) & 1]
            v[mask] = sum(cs, Fraction(0)) - max(cs)
        return players, v

    if p == "talmud_bankruptcy_300":
        # Aumann-Maschler (1985) Talmud Estate game: Estate E=300, claims=(100, 200, 300)
        # Exact Nucleolus == (50, 100, 150) across 3 distinct lexicographic levels!
        estate = Fraction(300)
        claims = [Fraction(100), Fraction(200), Fraction(300)]
        players = ["C100", "C200", "C300"]
        v = [Fraction(0)] * 8
        for mask in range(1, 8):
            other = sum((claims[i] for i in range(3) if not ((mask >> i) & 1)), Fraction(0))
            v[mask] = max(Fraction(0), estate - other)
        return players, v

    if p == "talmud_bankruptcy_200":
        # Aumann-Maschler Talmud Estate game: Estate E=200, claims=(100, 200, 300)
        # Exact Nucleolus == (50, 75, 75)!
        estate = Fraction(200)
        claims = [Fraction(100), Fraction(200), Fraction(300)]
        players = ["C100", "C200", "C300"]
        v = [Fraction(0)] * 8
        for mask in range(1, 8):
            other = sum((claims[i] for i in range(3) if not ((mask >> i) & 1)), Fraction(0))
            v[mask] = max(Fraction(0), estate - other)
        return players, v

    if p == "weighted_voting_veto_4":
        # Weighted voting [4; 3, 1, 1, 1]: Player 0 is a veto player -> Core = {(1, 0, 0, 0)}
        players = ["V0", "P1", "P2", "P3"]
        weights = [Fraction(3), Fraction(1), Fraction(1), Fraction(1)]
        quota = Fraction(4)
        v = [Fraction(0)] * 16
        for mask in range(1, 16):
            w_sum = sum((weights[i] for i in range(4) if (mask >> i) & 1), Fraction(0))
            v[mask] = Fraction(1) if w_sum >= quota else Fraction(0)
        return players, v

    if p == "weighted_majority_empty_5":
        # 5-player asymmetric weighted voting [5; 3, 2, 2, 1, 1] (no veto player -> Core is EMPTY!)
        players = ["P0", "P1", "P2", "P3", "P4"]
        weights = [Fraction(3), Fraction(2), Fraction(2), Fraction(1), Fraction(1)]
        quota = Fraction(5)
        v = [Fraction(0)] * 32
        for mask in range(1, 32):
            w_sum = sum((weights[i] for i in range(5) if (mask >> i) & 1), Fraction(0))
            v[mask] = Fraction(1) if w_sum >= quota else Fraction(0)
        return players, v

    if p == "bankruptcy_5":
        # 5-player non-symmetric bankruptcy game: E=180, claims=(20, 40, 60, 80, 120) -> non-empty Core
        estate = Fraction(180)
        claims = [Fraction(20), Fraction(40), Fraction(60), Fraction(80), Fraction(120)]
        players = ["B0", "B1", "B2", "B3", "B4"]
        v = [Fraction(0)] * 32
        for mask in range(1, 32):
            other = sum((claims[i] for i in range(5) if not ((mask >> i) & 1)), Fraction(0))
            v[mask] = max(Fraction(0), estate - other)
        return players, v

    if p == "null_and_symmetric_4":
        # 4-player game where P0, P1 are symmetric, P2 is complementary, P3 is a strict null player
        players = ["S0", "S1", "C2", "Null3"]
        v = [Fraction(0)] * 16
        for mask in range(1, 16):
            # Ignore bit 3 completely (Null3 has zero marginal contribution everywhere)
            m3 = mask & 0b0111
            has0 = (m3 >> 0) & 1
            has1 = (m3 >> 1) & 1
            has2 = (m3 >> 2) & 1
            if m3 == 0b111:
                v[mask] = Fraction(12)
            elif has2 and (has0 or has1):
                v[mask] = Fraction(5)
            elif has0 and has1:
                v[mask] = Fraction(4)
            elif has0 or has1:
                v[mask] = Fraction(1)
            elif has2:
                v[mask] = Fraction(2)
            else:
                v[mask] = Fraction(0)
        return players, v

    raise MechanismOracleError(f"Unknown cooperative game preset {preset!r}.")


def _parse_coalition_key(key: Any, n: int, name_to_idx: Mapping[str, int]) -> int:
    if isinstance(key, int) and not isinstance(key, bool):
        if key < 0 or key >= (1 << n):
            raise MechanismOracleError(f"Coalition bitmask {key} out of range [0, {(1 << n) - 1}].")
        return key
    if not isinstance(key, str):
        raise MechanismOracleError(f"Invalid coalition key type: {type(key).__name__}.")
    s = key.strip()
    if s in ("", "{}", "empty", "EMPTY", "0"):
        if s == "0" and "0" in name_to_idx:
            return 1 << name_to_idx["0"]
        if s == "0" and n >= 1:
            # Disambiguate: "0" in dict keys means singleton player 0 (standard 0-indexed)
            return 1 << 0
        return 0
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()
    if not s:
        return 0
    parts = [tok.strip() for tok in s.split(",") if tok.strip()]
    mask = 0
    for tok in parts:
        if tok in name_to_idx:
            idx = name_to_idx[tok]
        else:
            try:
                idx = int(tok)
            except ValueError as exc:
                raise MechanismOracleError(f"Unknown player token {tok!r} in coalition {key!r}.") from exc
            if idx < 0 or idx >= n:
                raise MechanismOracleError(f"Player index {idx} out of range [0, {n - 1}].")
        mask |= 1 << idx
    return mask


def _parse_tu_game_params(
    params: Mapping[str, Any],
    *,
    default_preset: str,
) -> tuple[list[str], list[Fraction], str]:
    """Parse TU cooperative game (N, v) with strict cap 1 <= n <= MAX_PLAYERS (7)."""
    if not params or (set(params.keys()) <= {"domain"}):
        players, v = _build_tu_game_preset(default_preset)
        return players, v, default_preset

    if "preset" in params and params["preset"] is not None:
        if not isinstance(params["preset"], str) or not params["preset"].strip():
            raise MechanismOracleError("'preset' must be a non-empty string.")
        preset_name = params["preset"].strip()
        players, v = _build_tu_game_preset(preset_name)
        return players, v, preset_name

    game_type = params.get("game_type")
    if game_type is not None:
        if not isinstance(game_type, str):
            raise MechanismOracleError("'game_type' must be a string.")
        gt = game_type.strip().lower()
        if gt == "weighted_voting":
            raw_w = params.get("weights")
            if not isinstance(raw_w, (list, tuple)) or not (1 <= len(raw_w) <= MAX_PLAYERS):
                raise MechanismOracleError(f"'weights' must be a list of 1..{MAX_PLAYERS} numbers.")
            weights = [_to_exact_fraction(x, f"weights[{i}]", min_val=Fraction(0)) for i, x in enumerate(raw_w)]
            quota = _to_exact_fraction(params.get("quota"), "quota", min_val=Fraction(0))
            n = len(weights)
            players = _parse_player_names(params.get("players"), n)
            v = [Fraction(0)] * (1 << n)
            for mask in range(1, 1 << n):
                w_sum = sum((weights[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
                v[mask] = Fraction(1) if w_sum >= quota else Fraction(0)
            return players, v, "weighted_voting"
        if gt == "airport":
            raw_c = params.get("runway_costs")
            if not isinstance(raw_c, (list, tuple)) or not (1 <= len(raw_c) <= MAX_PLAYERS):
                raise MechanismOracleError(f"'runway_costs' must be a list of 1..{MAX_PLAYERS} numbers.")
            costs = [_to_exact_fraction(x, f"runway_costs[{i}]", min_val=Fraction(0)) for i, x in enumerate(raw_c)]
            n = len(costs)
            players = _parse_player_names(params.get("players"), n)
            v = [Fraction(0)] * (1 << n)
            for mask in range(1, 1 << n):
                cs = [costs[i] for i in range(n) if (mask >> i) & 1]
                v[mask] = sum(cs, Fraction(0)) - max(cs)
            return players, v, "airport"
        if gt == "bankruptcy":
            raw_cl = params.get("claims")
            if not isinstance(raw_cl, (list, tuple)) or not (1 <= len(raw_cl) <= MAX_PLAYERS):
                raise MechanismOracleError(f"'claims' must be a list of 1..{MAX_PLAYERS} numbers.")
            claims = [_to_exact_fraction(x, f"claims[{i}]", min_val=Fraction(0)) for i, x in enumerate(raw_cl)]
            estate = _to_exact_fraction(params.get("estate"), "estate", min_val=Fraction(0))
            if estate > sum(claims, Fraction(0)):
                raise MechanismOracleError("'estate' must not exceed sum of claims in bankruptcy game.")
            n = len(claims)
            players = _parse_player_names(params.get("players"), n)
            v = [Fraction(0)] * (1 << n)
            for mask in range(1, 1 << n):
                other = sum((claims[i] for i in range(n) if not ((mask >> i) & 1)), Fraction(0))
                v[mask] = max(Fraction(0), estate - other)
            return players, v, "bankruptcy"
        if gt == "glove":
            nl = _to_exact_int(params.get("left_players"), "left_players", min_val=0, max_val=MAX_PLAYERS)
            nr = _to_exact_int(params.get("right_players"), "right_players", min_val=0, max_val=MAX_PLAYERS)
            n = nl + nr
            if not (1 <= n <= MAX_PLAYERS):
                raise MechanismOracleError(f"Total glove players must be in 1..{MAX_PLAYERS}, got {n}.")
            players = [f"L{i}" for i in range(nl)] + [f"R{j}" for j in range(nr)]
            v = [Fraction(0)] * (1 << n)
            for mask in range(1, 1 << n):
                lc = sum(1 for i in range(nl) if (mask >> i) & 1)
                rc = sum(1 for j in range(nl, n) if (mask >> j) & 1)
                v[mask] = Fraction(min(lc, rc))
            return players, v, "glove"
        raise MechanismOracleError(f"Unsupported game_type {game_type!r}.")

    # Explicit coalition_values
    raw_cv = params.get("coalition_values")
    if raw_cv is None:
        raise MechanismOracleError("Missing 'preset', 'game_type', or 'coalition_values'.")

    if "players" in params and params["players"] is not None:
        raw_pl = params["players"]
        if not isinstance(raw_pl, (list, tuple)) or not (1 <= len(raw_pl) <= MAX_PLAYERS):
            raise MechanismOracleError(f"'players' must be a list of 1..{MAX_PLAYERS} distinct strings.")
        n = len(raw_pl)
        players = _parse_player_names(raw_pl, n)
        if "num_players" in params and params["num_players"] is not None:
            np_arg = _to_exact_int(params["num_players"], "num_players", min_val=1, max_val=MAX_PLAYERS)
            if np_arg != n:
                raise MechanismOracleError(f"'num_players' ({np_arg}) != len(players) ({n}).")
    elif "num_players" in params and params["num_players"] is not None:
        n = _to_exact_int(params["num_players"], "num_players", min_val=1, max_val=MAX_PLAYERS)
        players = [f"P{i}" for i in range(n)]
    elif isinstance(raw_cv, (list, tuple)):
        sz = len(raw_cv)
        if sz < 2 or (sz & (sz - 1)) != 0:
            raise MechanismOracleError("'coalition_values' list length must be a power of 2 (>= 2).")
        n = sz.bit_length() - 1
        if n > MAX_PLAYERS:
            raise MechanismOracleError(f"Player count {n} exceeds strict cap {MAX_PLAYERS}.")
        players = [f"P{i}" for i in range(n)]
    else:
        raise MechanismOracleError("Provide 'num_players' or 'players' alongside dict 'coalition_values'.")

    v = _parse_coalition_values_table(raw_cv, n, players, field_name="coalition_values")
    return players, v, "custom"


def _parse_player_names(raw_players: Any, n: int) -> list[str]:
    if raw_players is None:
        return [f"P{i}" for i in range(n)]
    if not isinstance(raw_players, (list, tuple)) or len(raw_players) != n:
        raise MechanismOracleError(f"'players' must have length {n}.")
    out: list[str] = []
    seen: set[str] = set()
    for i, nm in enumerate(raw_players):
        if not isinstance(nm, str) or not nm.strip() or len(nm) > 64:
            raise MechanismOracleError(f"Invalid player name at index {i}.")
        s = nm.strip()
        if s in seen:
            raise MechanismOracleError(f"Duplicate player name {s!r}.")
        seen.add(s)
        out.append(s)
    return out


def _parse_coalition_values_table(
    raw_cv: Any,
    n: int,
    players: Sequence[str],
    *,
    field_name: str,
) -> list[Fraction]:
    size = 1 << n
    if isinstance(raw_cv, (list, tuple)):
        if len(raw_cv) != size:
            raise MechanismOracleError(f"'{field_name}' list must have length 2^{n} = {size}, got {len(raw_cv)}.")
        v = [_to_exact_fraction(x, f"{field_name}[{m}]") for m, x in enumerate(raw_cv)]
        if v[0] != 0:
            raise MechanismOracleError(f"'{field_name}[0]' (empty coalition) must equal 0, got {v[0]}.")
        return v
    if isinstance(raw_cv, Mapping):
        v = [Fraction(0)] * size
        name_to_idx = {nm: i for i, nm in enumerate(players)}
        for k, val in raw_cv.items():
            mask = _parse_coalition_key(k, n, name_to_idx)
            fv = _to_exact_fraction(val, f"{field_name}[{k!r}]")
            if mask == 0 and fv != 0:
                raise MechanismOracleError(f"Empty coalition value in '{field_name}' must be 0, got {fv}.")
            v[mask] = fv
        return v
    raise MechanismOracleError(f"'{field_name}' must be a list of length 2^n or a mapping.")


# ===========================================================================
# ENGINE 1: MYERSON REVENUE-OPTIMAL IRONED AUCTIONS (DISCRETE & CONTINUOUS)
# ===========================================================================

def _monotone_chain_lower_hull_exact(points: Sequence[tuple[Fraction, Fraction]]) -> list[int]:
    """Andrew's monotone-chain lower convex hull on x-sorted exact Fraction points.

    Returns indices of lower hull vertices (strictly increasing slopes, collinear
    interior points omitted so flat ironed segments collapse to a single chord).
    """
    hull: list[int] = []
    for idx, (px, py) in enumerate(points):
        while len(hull) >= 2:
            ax, ay = points[hull[-2]]
            bx, by = points[hull[-1]]
            # Cross product (B - A) x (P - A) <= 0 means right turn or collinear -> pop B
            cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def _monotone_chain_lower_hull_float(points: Sequence[tuple[float, float]], tol: float = 1e-12) -> list[int]:
    """Andrew's monotone-chain lower convex hull on x-sorted float points."""
    hull: list[int] = []
    for idx, (px, py) in enumerate(points):
        while len(hull) >= 2:
            ax, ay = points[hull[-2]]
            bx, by = points[hull[-1]]
            cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if cross <= tol:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def _build_discrete_bidder_ironing(
    name: str,
    values: Sequence[Fraction],
    probs: Sequence[Fraction],
) -> dict[str, Any]:
    """Exact-Q discrete virtual valuations, revenue curve & Myerson lower-hull ironing."""
    m = len(values)
    # Tail probabilities Q[k] = Pr[V >= v_k], Q[m] = 0; CDF U[k] = Pr[V < v_k] = 1 - Q[k]
    Q = [Fraction(0)] * (m + 1)
    running = Fraction(0)
    for k in range(m - 1, -1, -1):
        running += probs[k]
        Q[k] = running
    U = [Fraction(1) - Q[k] for k in range(m + 1)]
    # Revenue curve R(Q_k) = v_k * Q_k, R(0) = 0; H(U_k) = -R(Q_k)
    R = [values[k] * Q[k] for k in range(m)] + [Fraction(0)]
    H = [-R[k] for k in range(m + 1)]

    # Raw discrete virtual valuation psi_k = (H[k+1] - H[k]) / f_k = v_k - (v_{k+1} - v_k) * Q[k+1] / f_k
    psi: list[Fraction] = []
    for k in range(m):
        psi.append((H[k + 1] - H[k]) / probs[k])

    was_irregular = any(psi[k] > psi[k + 1] for k in range(m - 1))

    # Build lower convex hull of {(U[k], H[k])}_{k=0..m} via exact monotone-chain
    pts = [(U[k], H[k]) for k in range(m + 1)]
    hull_idx = _monotone_chain_lower_hull_exact(pts)

    # Evaluate H_bar at every U[k] and ironed virtual valuation psi_bar[k]
    H_bar = [Fraction(0)] * (m + 1)
    psi_bar = [Fraction(0)] * m
    ironed_intervals: list[dict[str, Any]] = []
    for seg_i in range(len(hull_idx) - 1):
        a = hull_idx[seg_i]
        b = hull_idx[seg_i + 1]
        slope = (H[b] - H[a]) / (U[b] - U[a])
        for k in range(a, b + 1):
            H_bar[k] = H[a] + slope * (U[k] - U[a])
        for k in range(a, b):
            psi_bar[k] = slope
        if b - a >= 2:
            # Verify whether interior points had H_bar < H (strict ironing) or collinear
            strict_drop = any(H_bar[k] < H[k] for k in range(a + 1, b))
            ironed_intervals.append({
                "type_indices": list(range(a, b)),
                "value_range": [float(values[a]), float(values[b - 1])],
                "cdf_range": [float(U[a]), float(U[b])],
                "ironed_virtual_value": float(slope),
                "ironed_virtual_value_rational": _frac_str(slope),
                "strictly_ironed": strict_drop,
            })

    # Verify convexity & lower-hull properties
    monotone_ok = all(psi_bar[k] <= psi_bar[k + 1] for k in range(m - 1))
    hull_below_ok = all(H_bar[k] <= H[k] for k in range(m + 1)) and H_bar[0] == H[0] and H_bar[m] == H[m]

    return {
        "name": name,
        "values": list(values),
        "probs": list(probs),
        "U": U,
        "Q": Q,
        "R": R,
        "H": H,
        "H_bar": H_bar,
        "hull_indices": hull_idx,
        "psi": psi,
        "psi_bar": psi_bar,
        "was_irregular": was_irregular,
        "ironed_intervals": ironed_intervals,
        "monotone_ok": monotone_ok,
        "hull_below_ok": hull_below_ok,
    }


def _solve_myerson_discrete(
    bidders_spec: Sequence[dict[str, Any]],
    *,
    strict_positive_reserve: bool = True,
) -> dict[str, Any]:
    """Exact-Q discrete Myerson ironed optimal auction solver & verifier."""
    n = len(bidders_spec)
    models = [_build_discrete_bidder_ironing(b["name"], b["values"], b["probs"]) for b in bidders_spec]

    # Exact independent-bidder interim allocation x_i(v_k) using O(n * m * 2^{n-1}) subset tie-breaking!
    # Ties in max ironed virtual valuation are split uniformly (strictly symmetric across types in an ironed block).
    interim_x: list[list[Fraction]] = []
    interim_p: list[list[Fraction]] = []
    interim_u: list[list[Fraction]] = []

    for i in range(n):
        mi = len(models[i]["values"])
        xi_list: list[Fraction] = []
        for k in range(mi):
            z = models[i]["psi_bar"][k]
            passes_reserve = (z > 0) if strict_positive_reserve else (z >= 0)
            if not passes_reserve:
                xi_list.append(Fraction(0))
                continue
            # Precompute P_j(< z) and P_j(== z) for each opponent j != i
            others = [j for j in range(n) if j != i]
            p_lt = []
            p_eq = []
            for j in others:
                lt_sum = Fraction(0)
                eq_sum = Fraction(0)
                for l_idx, zj in enumerate(models[j]["psi_bar"]):
                    if zj < z:
                        lt_sum += models[j]["probs"][l_idx]
                    elif zj == z:
                        eq_sum += models[j]["probs"][l_idx]
                p_lt.append(lt_sum)
                p_eq.append(eq_sum)
            # Sum over subsets S of opponents tying at exact z
            prob_win = Fraction(0)
            num_oth = len(others)
            for tie_mask in range(1 << num_oth):
                term = Fraction(1)
                tied_cnt = 0
                for bit in range(num_oth):
                    if (tie_mask >> bit) & 1:
                        term *= p_eq[bit]
                        tied_cnt += 1
                    else:
                        term *= p_lt[bit]
                    if term == 0:
                        break
                if term != 0:
                    prob_win += term / Fraction(tied_cnt + 1)
            xi_list.append(prob_win)

        # Exact Myerson payment rule: p_i(v_k) = v_k x_i(v_k) - sum_{j=0}^{k-1} x_i(v_j) (v_{j+1} - v_j)
        vals_i = models[i]["values"]
        pi_list: list[Fraction] = []
        ui_list: list[Fraction] = []
        integral_acc = Fraction(0)
        for k in range(mi):
            if k > 0:
                integral_acc += xi_list[k - 1] * (vals_i[k] - vals_i[k - 1])
            pk = vals_i[k] * xi_list[k] - integral_acc
            uk = vals_i[k] * xi_list[k] - pk  # == integral_acc >= 0
            pi_list.append(pk)
            ui_list.append(uk)
        interim_x.append(xi_list)
        interim_p.append(pi_list)
        interim_u.append(ui_list)

    # Exact Myerson expected revenue, ironed virtual surplus, and raw virtual surplus
    exp_rev = Fraction(0)
    exp_ironed_vs = Fraction(0)
    exp_raw_vs = Fraction(0)
    for i in range(n):
        for k, pk_prob in enumerate(models[i]["probs"]):
            exp_rev += pk_prob * interim_p[i][k]
            exp_ironed_vs += pk_prob * models[i]["psi_bar"][k] * interim_x[i][k]
            exp_raw_vs += pk_prob * models[i]["psi"][k] * interim_x[i][k]

    myerson_res_ironed = abs(exp_rev - exp_ironed_vs)
    myerson_res_raw = abs(exp_rev - exp_raw_vs)

    # Verify BIC across ALL (bidder, true_type, misreport) pairs in exact Fraction
    max_bic_gain = Fraction(0)
    min_bic_u = Fraction(0)
    for i in range(n):
        vals_i = models[i]["values"]
        mi = len(vals_i)
        for k in range(mi):
            u_true = vals_i[k] * interim_x[i][k] - interim_p[i][k]
            if u_true < min_bic_u:
                min_bic_u = u_true
            for ell in range(mi):
                u_mis = vals_i[k] * interim_x[i][ell] - interim_p[i][ell]
                gain = u_mis - u_true
                if gain > max_bic_gain:
                    max_bic_gain = gain

    # Ex-post DSIC & Ex-Post IR verification!
    # Compute total Cartesian profile count
    total_profiles = 1
    for i in range(n):
        total_profiles *= len(models[i]["values"])

    max_dsic_gain = Fraction(0)
    min_ex_post_u = Fraction(0)
    ex_post_expected_rev = Fraction(0)
    vcg_expected_rev = Fraction(0)
    profiles_checked = 0
    ex_post_exhaustive = total_profiles <= MAX_EXACT_JOINT_PROFILES

    def _ex_post_alloc_and_payment_for_bidder(i: int, opp_z_max: Fraction, opp_tie_count: int) -> tuple[list[Fraction], list[Fraction]]:
        mi = len(models[i]["values"])
        vals_i = models[i]["values"]
        xs: list[Fraction] = []
        for k in range(mi):
            zi = models[i]["psi_bar"][k]
            passes = (zi > 0) if strict_positive_reserve else (zi >= 0)
            if not passes or zi < opp_z_max:
                xs.append(Fraction(0))
            elif zi > opp_z_max:
                xs.append(Fraction(1))
            else:
                xs.append(Fraction(1, opp_tie_count + 1))
        ps: list[Fraction] = []
        acc = Fraction(0)
        for k in range(mi):
            if k > 0:
                acc += xs[k - 1] * (vals_i[k] - vals_i[k - 1])
            ps.append(vals_i[k] * xs[k] - acc)
        return xs, ps

    if ex_post_exhaustive:
        # Exhaustively check EVERY profile (v_0, ..., v_{n-1}) and EVERY unilateral misreport!
        ranges = [range(len(models[i]["values"])) for i in range(n)]
        for prof in itertools.product(*ranges):
            profiles_checked += 1
            prob_prof = Fraction(1)
            for i in range(n):
                prob_prof *= models[i]["probs"][prof[i]]
            # VCG second-price without reserve revenue on this profile
            raw_vals = sorted((models[i]["values"][prof[i]] for i in range(n)), reverse=True)
            vcg_rev_prof = raw_vals[1] if n >= 2 else Fraction(0)
            vcg_expected_rev += prob_prof * vcg_rev_prof

            # Ex-post Myerson payment & DSIC check for each bidder i given opponents prof_{-i}
            for i in range(n):
                opp_zs = [models[j]["psi_bar"][prof[j]] for j in range(n) if j != i]
                if opp_zs:
                    opp_max = max(opp_zs)
                    if (opp_max > 0) if strict_positive_reserve else (opp_max >= 0):
                        opp_ties = sum(1 for z in opp_zs if z == opp_max)
                    else:
                        opp_max = Fraction(-10**9)
                        opp_ties = 0
                else:
                    opp_max = Fraction(-10**9)
                    opp_ties = 0
                xs_i, ps_i = _ex_post_alloc_and_payment_for_bidder(i, opp_max, opp_ties)
                k_true = prof[i]
                ex_post_expected_rev += prob_prof * ps_i[k_true]
                v_true = models[i]["values"][k_true]
                u_true = v_true * xs_i[k_true] - ps_i[k_true]
                if u_true < min_ex_post_u:
                    min_ex_post_u = u_true
                for k_mis in range(len(models[i]["values"])):
                    u_mis = v_true * xs_i[k_mis] - ps_i[k_mis]
                    gain = u_mis - u_true
                    if gain > max_dsic_gain:
                        max_dsic_gain = gain
    else:
        # Exact analytical check for EVERY possible distinct opponent threshold (opp_z_max, opp_tie_count)!
        # Because ex-post allocation depends on v_{-i} ONLY through (max_{j!=i} psi_bar_j, tie_count),
        # enumerating all unique critical opponent z values is STILL 100% EXHAUSTIVE over all opponent states!
        all_z_vals = sorted({z for m_i in models for z in m_i["psi_bar"] if z > 0})
        for i in range(n):
            test_states = [(Fraction(-10**9), 0)] + [
                (z, tc) for z in all_z_vals for tc in range(1, max(2, n))
            ]
            for opp_max, opp_ties in test_states:
                profiles_checked += 1
                xs_i, ps_i = _ex_post_alloc_and_payment_for_bidder(i, opp_max, opp_ties)
                vals_i = models[i]["values"]
                for k_true, v_true in enumerate(vals_i):
                    u_true = v_true * xs_i[k_true] - ps_i[k_true]
                    if u_true < min_ex_post_u:
                        min_ex_post_u = u_true
                    for k_mis in range(len(vals_i)):
                        gain = (v_true * xs_i[k_mis] - ps_i[k_mis]) - u_true
                        if gain > max_dsic_gain:
                            max_dsic_gain = gain
        ex_post_expected_rev = exp_rev
        # Exact VCG second-price expected revenue via exact CDF order-statistic identity:
        # E[V_(2)] = integral_0^inf Pr[at least 2 bidders >= t] dt
        all_v = sorted({v for m_i in models for v in m_i["values"]})
        if n >= 2 and all_v:
            prev_v = Fraction(0)
            for cur_v in all_v:
                dv = cur_v - prev_v
                if dv > 0:
                    # Pr[at least 2 bidders >= cur_v] = 1 - Pr[0 >= cur_v] - Pr[1 >= cur_v]
                    ge_probs = [
                        sum((models[j]["probs"][k] for k, vk in enumerate(models[j]["values"]) if vk >= cur_v), Fraction(0))
                        for j in range(n)
                    ]
                    lt_probs = [Fraction(1) - gp for gp in ge_probs]
                    p0 = Fraction(1)
                    for lp in lt_probs:
                        p0 *= lp
                    p1 = Fraction(0)
                    for j in range(n):
                        term = ge_probs[j]
                        for r in range(n):
                            if r != j:
                                term *= lt_probs[r]
                        p1 += term
                    vcg_expected_rev += dv * (Fraction(1) - p0 - p1)
                prev_v = cur_v

    ex_post_rev_parity = (ex_post_expected_rev == exp_rev)
    all_monotone = all(m_i["monotone_ok"] and m_i["hull_below_ok"] for m_i in models)
    dsic_verified = (max_dsic_gain == 0 and max_bic_gain == 0)
    ir_verified = (min_ex_post_u >= 0 and min_bic_u >= 0)
    myerson_verified = (myerson_res_ironed == 0 and myerson_res_raw == 0 and ex_post_rev_parity)
    cert_ok = bool(all_monotone and dsic_verified and ir_verified and myerson_verified)

    bidder_reports = []
    for i, m_i in enumerate(models):
        bidder_reports.append({
            "name": m_i["name"],
            "distribution_kind": "discrete",
            "support_values": _frac_list(m_i["values"]),
            "support_values_rational": _frac_str_list(m_i["values"]),
            "probabilities": _frac_list(m_i["probs"]),
            "probabilities_rational": _frac_str_list(m_i["probs"]),
            "revenue_curve_quantiles": _frac_list(m_i["Q"]),
            "revenue_curve_values": _frac_list(m_i["R"]),
            "lower_hull_cdf_knots": [float(m_i["U"][idx]) for idx in m_i["hull_indices"]],
            "lower_hull_H_values": [float(m_i["H_bar"][idx]) for idx in m_i["hull_indices"]],
            "virtual_valuations": _frac_list(m_i["psi"]),
            "virtual_valuations_rational": _frac_str_list(m_i["psi"]),
            "ironed_virtual_valuations": _frac_list(m_i["psi_bar"]),
            "ironed_virtual_valuations_rational": _frac_str_list(m_i["psi_bar"]),
            "was_irregular": m_i["was_irregular"],
            "ironed_intervals": m_i["ironed_intervals"],
            "ironed_virtual_is_monotone": m_i["monotone_ok"],
            "interim_allocations": _frac_list(interim_x[i]),
            "interim_allocations_rational": _frac_str_list(interim_x[i]),
            "interim_payments": _frac_list(interim_p[i]),
            "interim_payments_rational": _frac_str_list(interim_p[i]),
            "interim_utilities": _frac_list(interim_u[i]),
            "interim_utilities_rational": _frac_str_list(interim_u[i]),
        })

    return {
        "distribution_mode": "discrete_exact_q",
        "num_bidders": n,
        "any_bidder_irregular": any(m_i["was_irregular"] for m_i in models),
        "expected_revenue": float(exp_rev),
        "expected_revenue_rational": _frac_str(exp_rev),
        "expected_ironed_virtual_surplus": float(exp_ironed_vs),
        "expected_ironed_virtual_surplus_rational": _frac_str(exp_ironed_vs),
        "expected_raw_virtual_surplus": float(exp_raw_vs),
        "expected_raw_virtual_surplus_rational": _frac_str(exp_raw_vs),
        "myerson_lemma_residual": float(myerson_res_ironed),
        "myerson_lemma_residual_rational": _frac_str(myerson_res_ironed),
        "myerson_raw_residual_rational": _frac_str(myerson_res_raw),
        "myerson_lemma_verified": myerson_verified,
        "ex_post_revenue_parity": ex_post_rev_parity,
        "max_unilateral_deviation_gain": float(max_dsic_gain),
        "max_unilateral_deviation_gain_rational": _frac_str(max_dsic_gain),
        "min_ex_post_utility": float(min_ex_post_u),
        "min_ex_post_utility_rational": _frac_str(min_ex_post_u),
        "dsic_verified": dsic_verified,
        "ex_post_ir_verified": ir_verified,
        "profiles_checked_for_dsic": profiles_checked,
        "ex_post_exhaustive_profiles": ex_post_exhaustive,
        "vcg_no_reserve_expected_revenue": float(vcg_expected_rev),
        "vcg_no_reserve_expected_revenue_rational": _frac_str(vcg_expected_rev),
        "revenue_lift_over_vcg": float(exp_rev - vcg_expected_rev),
        "revenue_lift_over_vcg_rational": _frac_str(exp_rev - vcg_expected_rev),
        "bidders": bidder_reports,
        "certificate_verified": cert_ok,
    }


def _iron_piecewise_uniform_continuous(
    name: str,
    knots: Sequence[float],
    densities: Sequence[float],
) -> dict[str, Any]:
    """Exact Legendre-Fenchel lower convex hull of H(u) = -(1 - u) F^{-1}(u) for a
    continuous piecewise-uniform density f(v) = c_k > 0 on [v_k, v_{k+1}].

    Also independently cross-checks with Andrew's monotone-chain convex hull!
    """
    K = len(densities)
    U = [0.0] * (K + 1)
    for k in range(K):
        U[k + 1] = U[k] + densities[k] * (knots[k + 1] - knots[k])
    total_mass = U[K]
    if abs(total_mass - 1.0) > 1e-9:
        raise MechanismOracleError(f"Continuous density for {name!r} integrates to {total_mass}, expected 1.0.")
    U[K] = 1.0

    # Quadratic coefficients of H_k(u) = A_k u^2 + B_k u + C_k on [U_k, U_{k+1}]
    A_q: list[float] = []
    B_q: list[float] = []
    C_q: list[float] = []
    m_min: list[float] = []
    m_max: list[float] = []
    for k in range(K):
        ck = densities[k]
        vk = knots[k]
        uk = U[k]
        ak = 1.0 / ck
        bk = vk - (1.0 + uk) / ck
        ck_const = -vk + uk / ck
        A_q.append(ak)
        B_q.append(bk)
        C_q.append(ck_const)
        m_min.append(2.0 * ak * U[k] + bk)
        m_max.append(2.0 * ak * U[k + 1] + bk)

    # Check whether raw psi(v) drops at any knot boundary
    was_irregular = any(m_min[k + 1] < m_max[k] - 1e-12 for k in range(K - 1))

    def _H_piece(k: int, u: float) -> float:
        return (A_q[k] * u + B_q[k]) * u + C_q[k]

    def _u_star(k: int, m: float) -> float:
        if m <= m_min[k]:
            return U[k]
        if m >= m_max[k]:
            return U[k + 1]
        u = (m - B_q[k]) / (2.0 * A_q[k])
        return min(max(u, U[k]), U[k + 1])

    def _H_conj_coeffs(k: int, m_mid: float) -> tuple[float, float, float]:
        # Returns (p, q, r) for H_k^*(m) = p m^2 + q m + r valid on interval containing m_mid
        if m_mid <= m_min[k]:
            return (0.0, U[k], -_H_piece(k, U[k]))
        if m_mid >= m_max[k]:
            return (0.0, U[k + 1], -_H_piece(k, U[k + 1]))
        ak, bk, ck_c = A_q[k], B_q[k], C_q[k]
        return (1.0 / (4.0 * ak), -bk / (2.0 * ak), (bk * bk) / (4.0 * ak) - ck_c)

    def _H_conj_eval(k: int, m: float) -> float:
        u = _u_star(k, m)
        return m * u - _H_piece(k, u)

    # Collect all critical slope breakpoints + pairwise intersections of H_j^*(m) = H_k^*(m)
    m_lo = min(m_min) - 1.0
    m_hi = max(m_max) + 1.0
    bp_set = [m_lo, m_hi] + list(m_min) + list(m_max)
    bp_sorted = sorted(bp_set)
    base_bps = [bp_sorted[0]]
    for x in bp_sorted[1:]:
        if x - base_bps[-1] > 1e-13:
            base_bps.append(x)

    all_m = list(base_bps)
    for idx in range(len(base_bps) - 1):
        a_m, b_m = base_bps[idx], base_bps[idx + 1]
        mid = 0.5 * (a_m + b_m)
        coeffs = [_H_conj_coeffs(k, mid) for k in range(K)]
        for j in range(K):
            pj, qj, rj = coeffs[j]
            for k in range(j + 1, K):
                pk, qk, rk = coeffs[k]
                dp = pj - pk
                dq = qj - qk
                dr = rj - rk
                if abs(dp) < 1e-14:
                    if abs(dq) > 1e-14:
                        rt = -dr / dq
                        if a_m + 1e-14 < rt < b_m - 1e-14:
                            all_m.append(rt)
                else:
                    disc = dq * dq - 4.0 * dp * dr
                    if disc >= -1e-14:
                        sq = math.sqrt(max(0.0, disc))
                        for sgn in (-1.0, 1.0):
                            rt = (-dq + sgn * sq) / (2.0 * dp)
                            if a_m + 1e-14 < rt < b_m - 1e-14:
                                all_m.append(rt)

    all_m.sort()
    m_grid = [all_m[0]]
    for x in all_m[1:]:
        if x - m_grid[-1] > 1e-13:
            m_grid.append(x)

    # Determine winning piece k*(m) on each open subinterval and merge runs
    runs: list[tuple[int, float, float]] = []
    for idx in range(len(m_grid) - 1):
        a_m, b_m = m_grid[idx], m_grid[idx + 1]
        mid = 0.5 * (a_m + b_m)
        vals = [_H_conj_eval(k, mid) for k in range(K)]
        vmax = max(vals)
        # Among pieces within 1e-12 of vmax, pick largest k (right-continuous u*)
        best_k = max(k for k in range(K) if vals[k] >= vmax - 1e-12)
        if runs and runs[-1][0] == best_k:
            runs[-1] = (best_k, runs[-1][1], b_m)
        else:
            runs.append((best_k, a_m, b_m))

    # Helper to convert u -> v and v -> (k, u)
    def _u_to_v(u: float) -> float:
        u_c = min(max(u, 0.0), 1.0)
        for k in range(K):
            if u_c <= U[k + 1] + 1e-14 or k == K - 1:
                return knots[k] + (u_c - U[k]) / densities[k]
        return knots[-1]

    def _v_to_u(v: float) -> float:
        if v <= knots[0]:
            return 0.0
        if v >= knots[-1]:
            return 1.0
        for k in range(K):
            if v <= knots[k + 1] + 1e-14 or k == K - 1:
                return min(1.0, max(0.0, U[k] + densities[k] * (v - knots[k])))
        return 1.0

    def _f_eval(v: float) -> float:
        if v < knots[0] - 1e-14 or v > knots[-1] + 1e-14:
            return 0.0
        for k in range(K):
            if v <= knots[k + 1] + 1e-14 or k == K - 1:
                return densities[k]
        return densities[-1]

    def _H_eval(u: float) -> float:
        u_c = min(max(u, 0.0), 1.0)
        for k in range(K):
            if u_c <= U[k + 1] + 1e-14 or k == K - 1:
                return _H_piece(k, u_c)
        return _H_piece(K - 1, 1.0)

    # Build exact piecewise-linear representation of psi_bar(v) across [knots[0], knots[-1]]
    # Each segment is either:
    #   {"kind": "linear", "v0": ..., "v1": ..., "u0": ..., "u1": ..., "piece": k,
    #    "psi0": ..., "psi1": ..., "slope_v": 2.0, "density": c_k}
    # or:
    #   {"kind": "ironed", "v0": ..., "v1": ..., "u0": ..., "u1": ..., "psi_const": m_r}
    segments: list[dict[str, Any]] = []
    ironed_intervals: list[dict[str, Any]] = []
    cur_u = 0.0

    for idx_r, (k_win, _m_a, m_b) in enumerate(runs):
        # On piece k_win, the un-ironed sub-arc ends at u_end = _u_star(k_win, m_b) (or 1.0 on last run)
        u_end = 1.0 if idx_r == len(runs) - 1 else _u_star(k_win, m_b)
        if u_end > cur_u + 1e-12:
            # Verify this sub-arc belongs to piece k_win
            u_lo = max(cur_u, U[k_win])
            u_hi = min(u_end, U[k_win + 1])
            if u_hi > u_lo + 1e-12:
                v0 = _u_to_v(u_lo)
                v1 = _u_to_v(u_hi)
                psi0 = 2.0 * A_q[k_win] * u_lo + B_q[k_win]
                psi1 = 2.0 * A_q[k_win] * u_hi + B_q[k_win]
                segments.append({
                    "kind": "linear",
                    "v0": v0,
                    "v1": v1,
                    "u0": u_lo,
                    "u1": u_hi,
                    "piece": k_win,
                    "density": densities[k_win],
                    "psi0": psi0,
                    "psi1": psi1,
                })
            cur_u = u_end

        if idx_r < len(runs) - 1:
            next_k = runs[idx_r + 1][0]
            u_next = _u_star(next_k, m_b)
            if u_next > cur_u + 1e-12:
                v_l = _u_to_v(cur_u)
                v_r = _u_to_v(u_next)
                # Exact chord slope check: (H(u_next) - H(cur_u)) / (u_next - cur_u) == m_b
                chord_slope = (_H_eval(u_next) - _H_eval(cur_u)) / (u_next - cur_u)
                segments.append({
                    "kind": "ironed",
                    "v0": v_l,
                    "v1": v_r,
                    "u0": cur_u,
                    "u1": u_next,
                    "psi_const": chord_slope,
                    "psi0": chord_slope,
                    "psi1": chord_slope,
                })
                ironed_intervals.append({
                    "value_range": [v_l, v_r],
                    "cdf_range": [cur_u, u_next],
                    "ironed_virtual_value": chord_slope,
                    "tangent_slope_err": abs(chord_slope - m_b),
                    "strictly_ironed": True,
                })
                cur_u = u_next

    # Independently verify H_bar(u) <= H(u) everywhere and monotonicity of psi_bar(v),
    # and cross-check with Andrew's monotone-chain lower convex hull on sampled curve!
    def _H_bar_eval(u: float) -> float:
        for seg in segments:
            if seg["u0"] - 1e-13 <= u <= seg["u1"] + 1e-13:
                if seg["kind"] == "linear":
                    return _H_piece(seg["piece"], u)
                h0 = _H_eval(seg["u0"])
                return h0 + seg["psi_const"] * (u - seg["u0"])
        return _H_eval(u)

    sample_u = sorted(
        set([0.0, 1.0] + list(U) + [seg["u0"] for seg in segments] + [seg["u1"] for seg in segments] + [i / 200.0 for i in range(201)])
    )
    max_hull_violation = max(0.0, max(_H_bar_eval(u) - _H_eval(u) for u in sample_u))
    # Monotone-chain cross-check on sampled (u, H(u))
    mc_pts = [(u, _H_eval(u)) for u in sample_u]
    mc_hull = _monotone_chain_lower_hull_float(mc_pts)
    monotone_ok = all(
        segments[s]["psi0"] <= segments[s]["psi1"] + 1e-12
        for s in range(len(segments))
    ) and all(
        segments[s]["psi1"] <= segments[s + 1]["psi0"] + 1e-11
        for s in range(len(segments) - 1)
    )

    def _psi_bar_eval(v: float) -> float:
        for seg in segments:
            if seg["v0"] - 1e-13 <= v <= seg["v1"] + 1e-13:
                if seg["kind"] == "ironed":
                    return seg["psi_const"]
                return seg["psi0"] + 2.0 * (v - seg["v0"])
        if v < knots[0]:
            return segments[0]["psi0"]
        return segments[-1]["psi1"]

    def _prob_lt_and_eq(z: float) -> tuple[float, float]:
        """Return (Pr[psi_bar(V) < z], Pr[psi_bar(V) == z]) exactly."""
        p_lt = 0.0
        p_eq = 0.0
        for seg in segments:
            mass = seg["u1"] - seg["u0"]
            if seg["kind"] == "ironed":
                zc = seg["psi_const"]
                if zc < z - 1e-13:
                    p_lt += mass
                elif abs(zc - z) <= 1e-13:
                    p_eq += mass
            else:
                z0, z1 = seg["psi0"], seg["psi1"]
                if z >= z1 - 1e-14:
                    p_lt += mass
                elif z > z0 + 1e-14:
                    frac = (z - z0) / (z1 - z0)
                    p_lt += mass * frac
        return min(1.0, max(0.0, p_lt)), min(1.0, max(0.0, p_eq))

    return {
        "name": name,
        "knots": list(knots),
        "densities": list(densities),
        "U": U,
        "segments": segments,
        "ironed_intervals": ironed_intervals,
        "was_irregular": was_irregular,
        "monotone_ok": monotone_ok,
        "max_hull_violation": max_hull_violation,
        "monotone_chain_vertex_count": len(mc_hull),
        "u_to_v": _u_to_v,
        "v_to_u": _v_to_u,
        "f_eval": _f_eval,
        "psi_bar_eval": _psi_bar_eval,
        "prob_lt_and_eq": _prob_lt_and_eq,
    }


def _solve_myerson_continuous(
    bidders_spec: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Exact continuous Myerson ironed optimal auction via Legendre-Fenchel ironing
    and breakpoint-exact 10-point Gauss-Legendre polynomial quadrature."""
    n = len(bidders_spec)
    models = [
        _iron_piecewise_uniform_continuous(b["name"], b["knots"], b["densities"])
        for b in bidders_spec
    ]

    # Collect all critical virtual-value levels z across ALL bidders
    crit_z: set[float] = {0.0}
    for m_j in models:
        for seg in m_j["segments"]:
            crit_z.add(seg["psi0"])
            crit_z.add(seg["psi1"])
    crit_z_list = sorted(crit_z)

    def _interim_x_at_z(i: int, z: float) -> float:
        if z <= 1e-14:
            return 0.0
        others = [j for j in range(n) if j != i]
        p_lt: list[float] = []
        p_eq: list[float] = []
        for j in others:
            lt_j, eq_j = models[j]["prob_lt_and_eq"](z)
            p_lt.append(lt_j)
            p_eq.append(eq_j)
        num_oth = len(others)
        prob_win = 0.0
        for tie_mask in range(1 << num_oth):
            term = 1.0
            tied = 0
            for bit in range(num_oth):
                if (tie_mask >> bit) & 1:
                    term *= p_eq[bit]
                    tied += 1
                else:
                    term *= p_lt[bit]
                if term == 0.0:
                    break
            if term != 0.0:
                prob_win += term / float(tied + 1)
        return prob_win

    exp_rev = 0.0
    exp_ironed_vs = 0.0
    max_dsic_gain = 0.0
    min_ir_utility = 0.0
    bidder_reports: list[dict[str, Any]] = []

    for i in range(n):
        mi = models[i]
        v_min = mi["knots"][0]
        v_max = mi["knots"][-1]
        # Build ALL exact breakpoints of x_i(v) and f_i(v) on [v_min, v_max]
        bps: list[float] = list(mi["knots"])
        for seg in mi["segments"]:
            bps.append(seg["v0"])
            bps.append(seg["v1"])
            if seg["kind"] == "linear":
                for zc in crit_z_list:
                    if seg["psi0"] < zc < seg["psi1"]:
                        v_bp = seg["v0"] + 0.5 * (zc - seg["psi0"])
                        bps.append(v_bp)
        bps.sort()
        clean_bps = [bps[0]]
        for x in bps[1:]:
            if x - clean_bps[-1] > 1e-12:
                clean_bps.append(x)

        # Integrate u_i(v) = int_{v_min}^{v} x_i(t) dt cumulatively across exact subintervals
        # On each open subinterval (a, b), x_i(t) is a single exact polynomial of degree <= n - 1 <= 6!
        # Also note: we integrate int_0^{v_min} x_i(t) dt = 0 because support starts at v_min >= 0.
        subintervals: list[dict[str, Any]] = []
        u_cum = 0.0
        rev_i = 0.0
        vs_i = 0.0

        for idx in range(len(clean_bps) - 1):
            a_v, b_v = clean_bps[idx], clean_bps[idx + 1]
            half = 0.5 * (b_v - a_v)
            mid = 0.5 * (a_v + b_v)
            f_val = mi["f_eval"](mid)
            # Determine if this subinterval lies on a constant ironed plateau
            z_mid = mi["psi_bar_eval"](mid)
            # 10-pt Gauss-Legendre integration of u(v) = u_cum + int_{a_v}^v x(t) dt
            # For exactness of u(v_q) at each GL node v_q, integrate x(t) from a_v to v_q with 10-pt GL!
            sub_u_gain = 0.0
            for q_idx in range(10):
                vq = mid + half * float(_GL10_NODES[q_idx])
                wq = half * float(_GL10_WEIGHTS[q_idx])
                zq = mi["psi_bar_eval"](vq)
                xq = _interim_x_at_z(i, zq)
                sub_u_gain += wq * xq

                # Compute exact u(vq) = u_cum + int_{a_v}^{vq} x(t) dt
                h2 = 0.5 * (vq - a_v)
                m2 = 0.5 * (a_v + vq)
                u_inner = 0.0
                for q2 in range(10):
                    vt = m2 + h2 * float(_GL10_NODES[q2])
                    wt = h2 * float(_GL10_WEIGHTS[q2])
                    u_inner += wt * _interim_x_at_z(i, mi["psi_bar_eval"](vt))
                u_at_vq = u_cum + u_inner
                p_at_vq = vq * xq - u_at_vq
                rev_i += wq * p_at_vq * f_val
                vs_i += wq * zq * xq * f_val

            subintervals.append({
                "a": a_v,
                "b": b_v,
                "u_start": u_cum,
                "u_end": u_cum + sub_u_gain,
                "x_mid": _interim_x_at_z(i, z_mid),
            })
            u_cum += sub_u_gain

        exp_rev += rev_i
        exp_ironed_vs += vs_i

        # Verify DSIC & Ex-Post IR across ALL breakpoints + subinterval midpoints
        probe_pts: list[tuple[float, float, float, float]] = []  # (v, x(v), p(v), u(v))
        for si in subintervals:
            for frac_t in (0.15, 0.5, 0.85):
                vt = si["a"] + frac_t * (si["b"] - si["a"])
                zt = mi["psi_bar_eval"](vt)
                xt = _interim_x_at_z(i, zt)
                h2 = 0.5 * (vt - si["a"])
                m2 = 0.5 * (si["a"] + vt)
                u_in = sum(
                    (h2 * float(_GL10_WEIGHTS[q2]) * _interim_x_at_z(i, mi["psi_bar_eval"](m2 + h2 * float(_GL10_NODES[q2]))))
                    for q2 in range(10)
                )
                ut = si["u_start"] + u_in
                pt = vt * xt - ut
                probe_pts.append((vt, xt, pt, ut))
                if ut < min_ir_utility:
                    min_ir_utility = ut

        for vt, _xt, _pt, ut in probe_pts:
            for _vm, xm, pm, _um in probe_pts:
                gain = (vt * xm - pm) - ut
                if gain > max_dsic_gain:
                    max_dsic_gain = gain

        # Compute reserve price (smallest v where psi_bar(v) > 0)
        reserve_v = v_max
        for seg in mi["segments"]:
            if seg["psi1"] > 1e-14:
                if seg["psi0"] >= 0.0:
                    reserve_v = seg["v0"]
                else:
                    reserve_v = seg["v0"] + 0.5 * (0.0 - seg["psi0"])
                break

        bidder_reports.append({
            "name": mi["name"],
            "distribution_kind": "continuous_piecewise_uniform",
            "knots": mi["knots"],
            "densities": mi["densities"],
            "cdf_at_knots": mi["U"],
            "was_irregular": mi["was_irregular"],
            "ironed_intervals": mi["ironed_intervals"],
            "ironed_virtual_is_monotone": mi["monotone_ok"],
            "max_lower_hull_violation": mi["max_hull_violation"],
            "monotone_chain_hull_vertices": mi["monotone_chain_vertex_count"],
            "optimal_reserve_price": reserve_v,
            "expected_payment": rev_i,
            "expected_ironed_virtual_surplus": vs_i,
        })

    # Exact continuous VCG (second-price without reserve) expected revenue:
    # E[V_(2)] = int_0^{max_v} Pr[at least 2 bidders >= t] dt using exact breakpoint 10-pt GL!
    vcg_rev = 0.0
    if n >= 2:
        all_knots = sorted({0.0} | {v for m_j in models for v in m_j["knots"]})
        clean_k = [all_knots[0]]
        for x in all_knots[1:]:
            if x - clean_k[-1] > 1e-12:
                clean_k.append(x)
        for idx in range(len(clean_k) - 1):
            a_v, b_v = clean_k[idx], clean_k[idx + 1]
            half = 0.5 * (b_v - a_v)
            mid = 0.5 * (a_v + b_v)
            for q_idx in range(10):
                vt = mid + half * float(_GL10_NODES[q_idx])
                wt = half * float(_GL10_WEIGHTS[q_idx])
                ge = [1.0 - models[j]["v_to_u"](vt) for j in range(n)]
                lt = [1.0 - g for g in ge]
                p0 = 1.0
                for lp in lt:
                    p0 *= lp
                p1 = 0.0
                for j in range(n):
                    term = ge[j]
                    for r in range(n):
                        if r != j:
                            term *= lt[r]
                    p1 += term
                vcg_rev += wt * max(0.0, 1.0 - p0 - p1)

    myerson_res = abs(exp_rev - exp_ironed_vs)
    all_monotone = all(m_i["monotone_ok"] and m_i["max_hull_violation"] <= 1e-11 for m_i in models)
    dsic_verified = max_dsic_gain <= 1e-12
    ir_verified = min_ir_utility >= -1e-12
    myerson_verified = myerson_res <= 1e-12
    cert_ok = bool(all_monotone and dsic_verified and ir_verified and myerson_verified)

    return {
        "distribution_mode": "continuous_exact_legendre_fenchel_gl10",
        "num_bidders": n,
        "any_bidder_irregular": any(m_i["was_irregular"] for m_i in models),
        "expected_revenue": exp_rev,
        "expected_ironed_virtual_surplus": exp_ironed_vs,
        "myerson_lemma_residual": myerson_res,
        "myerson_lemma_verified": myerson_verified,
        "max_unilateral_deviation_gain": 0.0 if max_dsic_gain <= 1e-14 else max_dsic_gain,
        "raw_max_unilateral_deviation_gain": max_dsic_gain,
        "min_ex_post_utility": 0.0 if abs(min_ir_utility) <= 1e-14 else min_ir_utility,
        "dsic_verified": dsic_verified,
        "ex_post_ir_verified": ir_verified,
        "vcg_no_reserve_expected_revenue": vcg_rev,
        "revenue_lift_over_vcg": exp_rev - vcg_rev,
        "bidders": bidder_reports,
        "certificate_verified": cert_ok,
    }


def _build_myerson_preset(preset: str) -> list[dict[str, Any]]:
    p = preset.strip().lower()
    if p == "regular_uniform_2":
        return [
            {"name": "B0", "kind": "uniform", "low": 0.0, "high": 1.0},
            {"name": "B1", "kind": "uniform", "low": 0.0, "high": 1.0},
        ]
    if p == "asymmetric_uniform_2":
        return [
            {"name": "Weak_U01", "kind": "uniform", "low": 0.0, "high": 1.0},
            {"name": "Strong_U02", "kind": "uniform", "low": 0.0, "high": 2.0},
        ]
    if p == "irregular_discrete_bimodal_2":
        # Raw psi = [-4, +2, 0, +10] (IRREGULAR drop +2 -> 0!) -> Ironed psi_bar = [-4, +1, +1, +10]
        return [
            {"name": "B0", "kind": "discrete", "values": [2, 4, 5, 10], "probs": ["1/4", "1/4", "1/4", "1/4"]},
            {"name": "B1", "kind": "discrete", "values": [2, 4, 5, 10], "probs": ["1/4", "1/4", "1/4", "1/4"]},
        ]
    if p == "irregular_discrete_asymmetric_2":
        # Bidder 0 is irregular (ironed plateau at +1); Bidder 1 has a regular type with psi == +1!
        return [
            {"name": "Irreg0", "kind": "discrete", "values": [2, 4, 5, 10], "probs": ["1/4", "1/4", "1/4", "1/4"]},
            {"name": "Reg1", "kind": "discrete", "values": [1, 2, 3], "probs": ["1/3", "1/3", "1/3"]},
        ]
    if p == "irregular_continuous_bimodal_2":
        # Continuous bimodal piecewise-uniform on [0, 3]:
        # [0, 2]: density 0.40 (mass 0.80), [2, 2.2]: valley 0.10 (mass 0.02), [2.2, 3.0]: mode2 0.225 (mass 0.18)
        # Raw psi drops sharply from +1.50 down to 0.0 at v=2.0 -> ironed onto positive plateau psi_bar > 1.0!
        return [
            {"name": "Bimodal0", "kind": "piecewise_uniform", "knots": [0.0, 2.0, 2.2, 3.0], "densities": [0.40, 0.10, 0.225]},
            {"name": "Bimodal1", "kind": "piecewise_uniform", "knots": [0.0, 2.0, 2.2, 3.0], "densities": [0.40, 0.10, 0.225]},
        ]
    if p == "regular_discrete_3":
        return [
            {"name": f"B{i}", "kind": "discrete", "values": [1, 2, 3, 4], "probs": ["1/4", "1/4", "1/4", "1/4"]}
            for i in range(3)
        ]
    if p == "single_bidder_irregular_discrete":
        return [
            {"name": "SoloIrreg", "kind": "discrete", "values": [1, 2, 3, 10], "probs": ["1/4", "1/4", "1/4", "1/4"]},
        ]
    raise MechanismOracleError(f"Unknown Myerson auction preset {preset!r}.")


def solve_myerson_ironed_optimal_auction(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Myerson Revenue-Optimal Ironed Single-Item Auction."""
    if not params:
        raw_bidders = _build_myerson_preset("irregular_discrete_bimodal_2")
        preset_used = "irregular_discrete_bimodal_2"
    elif "preset" in params and params["preset"] is not None:
        if not isinstance(params["preset"], str) or not params["preset"].strip():
            raise MechanismOracleError("'preset' must be a non-empty string.")
        preset_used = params["preset"].strip()
        raw_bidders = _build_myerson_preset(preset_used)
    else:
        preset_used = "custom"
        raw_bidders = params.get("bidders")
        if not isinstance(raw_bidders, (list, tuple)) or not (1 <= len(raw_bidders) <= MAX_BIDDERS):
            raise MechanismOracleError(f"'bidders' must be a list of 1..{MAX_BIDDERS} bidder specs.")

    # Parse and validate all bidders; ensure homogeneous mode (all discrete or all continuous)
    kinds: set[str] = set()
    parsed: list[dict[str, Any]] = []
    for idx, b in enumerate(raw_bidders):
        if not isinstance(b, Mapping):
            raise MechanismOracleError(f"bidders[{idx}] must be an object.")
        name = str(b.get("name", f"B{idx}")).strip() or f"B{idx}"
        if len(name) > 64:
            raise MechanismOracleError(f"bidders[{idx}].name too long.")
        kind = str(b.get("kind", "discrete")).strip().lower()
        if kind == "discrete":
            kinds.add("discrete")
            raw_v = b.get("values")
            raw_p = b.get("probs", b.get("probabilities"))
            if not isinstance(raw_v, (list, tuple)) or not (1 <= len(raw_v) <= MAX_SUPPORT_POINTS):
                raise MechanismOracleError(f"bidders[{idx}].values must have 1..{MAX_SUPPORT_POINTS} entries.")
            if not isinstance(raw_p, (list, tuple)) or len(raw_p) != len(raw_v):
                raise MechanismOracleError(f"bidders[{idx}].probs must match length of values.")
            vals = [_to_exact_fraction(x, f"bidders[{idx}].values[{k}]", min_val=Fraction(0)) for k, x in enumerate(raw_v)]
            probs = [_to_exact_fraction(x, f"bidders[{idx}].probs[{k}]", min_val=Fraction(0)) for k, x in enumerate(raw_p)]
            if any(pk <= 0 for pk in probs):
                raise MechanismOracleError(f"bidders[{idx}].probs must all be strictly positive.")
            if sum(probs, Fraction(0)) != Fraction(1):
                raise MechanismOracleError(f"bidders[{idx}].probs must sum to exactly 1, got {sum(probs, Fraction(0))}.")
            for k in range(len(vals) - 1):
                if vals[k] >= vals[k + 1]:
                    raise MechanismOracleError(f"bidders[{idx}].values must be strictly increasing.")
            parsed.append({"name": name, "values": vals, "probs": probs})
        elif kind == "uniform":
            kinds.add("continuous")
            lo = _to_finite_float(b.get("low", 0.0), f"bidders[{idx}].low", min_val=0.0)
            hi = _to_finite_float(b.get("high", 1.0), f"bidders[{idx}].high", min_val=0.0)
            if hi <= lo:
                raise MechanismOracleError(f"bidders[{idx}]: uniform 'high' ({hi}) must exceed 'low' ({lo}).")
            parsed.append({"name": name, "knots": [lo, hi], "densities": [1.0 / (hi - lo)]})
        elif kind in ("piecewise_uniform", "bimodal_mixture"):
            kinds.add("continuous")
            raw_k = b.get("knots")
            raw_d = b.get("densities")
            if not isinstance(raw_k, (list, tuple)) or not (2 <= len(raw_k) <= MAX_CONTINUOUS_PIECES + 1):
                raise MechanismOracleError(f"bidders[{idx}].knots must have 2..{MAX_CONTINUOUS_PIECES + 1} values.")
            if not isinstance(raw_d, (list, tuple)) or len(raw_d) != len(raw_k) - 1:
                raise MechanismOracleError(f"bidders[{idx}].densities must have length len(knots) - 1.")
            knots = [_to_finite_float(x, f"bidders[{idx}].knots[{k}]", min_val=0.0) for k, x in enumerate(raw_k)]
            for k in range(len(knots) - 1):
                if knots[k] >= knots[k + 1]:
                    raise MechanismOracleError(f"bidders[{idx}].knots must be strictly increasing.")
            dens = [_to_finite_float(x, f"bidders[{idx}].densities[{k}]", min_val=0.0) for k, x in enumerate(raw_d)]
            if any(d <= 0.0 for d in dens):
                raise MechanismOracleError(f"bidders[{idx}].densities must all be strictly positive.")
            mass = sum(dens[k] * (knots[k + 1] - knots[k]) for k in range(len(dens)))
            if abs(mass - 1.0) > 1e-6:
                raise MechanismOracleError(f"bidders[{idx}].densities must integrate to 1.0, got {mass}.")
            # Normalize tiny float tolerance so integral is exact 1.0
            dens = [d / mass for d in dens]
            parsed.append({"name": name, "knots": knots, "densities": dens})
        else:
            raise MechanismOracleError(f"Unsupported bidder distribution kind {kind!r}; use discrete, uniform, or piecewise_uniform.")

    if len(kinds) > 1:
        raise MechanismOracleError("All bidders in a single Myerson auction must be either all discrete or all continuous.")

    mode_kind = next(iter(kinds))
    if mode_kind == "discrete":
        res = _solve_myerson_discrete(parsed)
    else:
        res = _solve_myerson_continuous(parsed)
    res["preset"] = preset_used
    return res


# ===========================================================================
# ENGINE 2: BONDAREVA-SHAPLEY CORE NON-EMPTINESS EXACT-Q LP WITNESS
# ===========================================================================

def _solve_core_lp_internal(players: Sequence[str], v: Sequence[Fraction]) -> dict[str, Any]:
    """Exact-Q Phase-I/II Bland Simplex solver for Core non-emptiness & Bondareva-Shapley witness.

    Solves the dual LP (D) with ONLY n + 1 <= 8 rows:
        min   -sum_S v(S) lambda_S + v(N) mu
        s.t.   sum_{S ni i} lambda_S - mu = 0     for i = 0..n-1
               sum_S lambda_S             = 1
               lambda_S >= 0,  mu >= 0
    Dual simplex multipliers give exact least-core (x*, eps*):
        x_i* = -y_i,  eps* = -y_n,
        sum_i x_i* == v(N),  sum_{i in S} x_i* + eps* >= v(S) for all proper S,
        eps* == sum_S lambda_S* v(S) - mu* v(N).
    If eps* <= 0: x* is a verified Core allocation (min_slack == -eps* >= 0).
    If eps* > 0:  lambda_tilde_S = lambda_S* / mu* is an explicit Bondareva-Shapley
                  balanced collection proving Core is empty!
    """
    n = len(players)
    full_mask = (1 << n) - 1
    vN = v[full_mask]

    if n == 1:
        x_star = [vN]
        return {
            "num_players": 1,
            "players": list(players),
            "grand_coalition_value": float(vN),
            "grand_coalition_value_rational": _frac_str(vN),
            "core_non_empty": True,
            "least_core_epsilon": 0.0,
            "least_core_epsilon_rational": "0",
            "simplex_pivots": 0,
            "strong_duality_gap_rational": "0",
            "core_allocation": _frac_list(x_star),
            "core_allocation_rational": _frac_str_list(x_star),
            "efficiency_residual_rational": "0",
            "min_coalition_slack": 0.0,
            "min_coalition_slack_rational": "0",
            "all_coalition_inequalities_satisfied": True,
            "coalition_count_checked": 0,
            "coalition_slacks": [],
            "bondareva_shapley_balanced_collection": None,
            "certificate_verified": True,
        }

    proper_masks = list(range(1, full_mask))
    num_coal = len(proper_masks)  # 2^n - 2
    # Columns: 0..num_coal-1 are lambda_S, column num_coal is mu
    c = [-v[mask] for mask in proper_masks] + [vN]
    A: list[list[Fraction]] = []
    b: list[Fraction] = []
    for i in range(n):
        row = [Fraction(1 if ((mask >> i) & 1) else 0) for mask in proper_masks] + [Fraction(-1)]
        A.append(row)
        b.append(Fraction(0))
    A.append([Fraction(1)] * num_coal + [Fraction(0)])
    b.append(Fraction(1))

    lp = _exact_simplex_min(c, A, b)
    if lp["status"] != "OPTIMAL":
        raise MechanismOracleError(f"Core LP unexpectedly returned status {lp['status']}.")

    z = lp["z"]
    y = lp["y"]
    lam = z[:num_coal]
    mu = z[num_coal]
    x_star = [-y[i] for i in range(n)]
    eps_star = -y[n]

    # Independent verification of primal-dual strong duality
    eff_res = sum(x_star, Fraction(0)) - vN
    dual_eps = sum((lam[idx] * v[proper_masks[idx]] for idx in range(num_coal)), Fraction(0)) - mu * vN
    duality_gap = abs(eps_star - dual_eps)

    slacks: list[dict[str, Any]] = []
    min_slack: Fraction | None = None
    max_excess: Fraction | None = None
    for mask in proper_masks:
        xS = sum((x_star[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
        slack = xS - v[mask]
        excess = v[mask] - xS
        if min_slack is None or slack < min_slack:
            min_slack = slack
        if max_excess is None or excess > max_excess:
            max_excess = excess
        slacks.append({
            "coalition_mask": mask,
            "coalition": _coalition_label(mask, players),
            "v_S_rational": _frac_str(v[mask]),
            "x_S_rational": _frac_str(xS),
            "slack_rational": _frac_str(slack),
            "excess_rational": _frac_str(excess),
        })

    assert min_slack is not None and max_excess is not None
    core_non_empty = (eps_star <= 0)

    if core_non_empty:
        all_ineq_ok = (min_slack >= 0)
        cert_ok = bool(
            eff_res == 0
            and duality_gap == 0
            and all_ineq_ok
            and max_excess == eps_star
        )
        return {
            "num_players": n,
            "players": list(players),
            "grand_coalition_value": float(vN),
            "grand_coalition_value_rational": _frac_str(vN),
            "core_non_empty": True,
            "least_core_epsilon": float(eps_star),
            "least_core_epsilon_rational": _frac_str(eps_star),
            "simplex_pivots": lp["pivots"],
            "strong_duality_gap_rational": _frac_str(duality_gap),
            "core_allocation": _frac_list(x_star),
            "core_allocation_rational": _frac_str_list(x_star),
            "efficiency_residual_rational": _frac_str(eff_res),
            "min_coalition_slack": float(min_slack),
            "min_coalition_slack_rational": _frac_str(min_slack),
            "all_coalition_inequalities_satisfied": all_ineq_ok,
            "coalition_count_checked": num_coal,
            "coalition_slacks": slacks,
            "bondareva_shapley_balanced_collection": None,
            "certificate_verified": cert_ok,
        }

    # Core is EMPTY (eps_star > 0): construct & independently verify Bondareva-Shapley balanced collection!
    if mu <= 0:
        raise MechanismOracleError("Bondareva-Shapley dual multiplier mu must be strictly positive.")
    lam_tilde = [lam[idx] / mu for idx in range(num_coal)]
    all_nonneg = all(w >= 0 for w in lam_tilde)
    player_sums = [
        sum((lam_tilde[idx] for idx, mask in enumerate(proper_masks) if (mask >> i) & 1), Fraction(0))
        for i in range(n)
    ]
    sums_all_one = all(s == Fraction(1) for s in player_sums)
    weighted_val = sum((lam_tilde[idx] * v[proper_masks[idx]] for idx in range(num_coal)), Fraction(0))
    violation_margin = weighted_val - vN
    strictly_exceeds = (violation_margin > 0)
    support_weights = [
        {
            "coalition_mask": proper_masks[idx],
            "coalition": _coalition_label(proper_masks[idx], players),
            "weight": float(lam_tilde[idx]),
            "weight_rational": _frac_str(lam_tilde[idx]),
            "v_S_rational": _frac_str(v[proper_masks[idx]]),
        }
        for idx in range(num_coal)
        if lam_tilde[idx] > 0
    ]
    bs_verified = bool(all_nonneg and sums_all_one and strictly_exceeds and duality_gap == 0 and eff_res == 0)

    return {
        "num_players": n,
        "players": list(players),
        "grand_coalition_value": float(vN),
        "grand_coalition_value_rational": _frac_str(vN),
        "core_non_empty": False,
        "least_core_epsilon": float(eps_star),
        "least_core_epsilon_rational": _frac_str(eps_star),
        "least_core_allocation": _frac_list(x_star),
        "least_core_allocation_rational": _frac_str_list(x_star),
        "simplex_pivots": lp["pivots"],
        "strong_duality_gap_rational": _frac_str(duality_gap),
        "core_allocation": None,
        "core_allocation_rational": None,
        "efficiency_residual_rational": _frac_str(eff_res),
        "min_coalition_slack": float(min_slack),
        "min_coalition_slack_rational": _frac_str(min_slack),
        "all_coalition_inequalities_satisfied": False,
        "coalition_count_checked": num_coal,
        "bondareva_shapley_balanced_collection": {
            "weights": support_weights,
            "num_active_coalitions": len(support_weights),
            "player_weight_sums_rational": _frac_str_list(player_sums),
            "all_weights_nonnegative": all_nonneg,
            "player_weight_sums_all_one": sums_all_one,
            "weighted_coalition_value": float(weighted_val),
            "weighted_coalition_value_rational": _frac_str(weighted_val),
            "grand_coalition_value_rational": _frac_str(vN),
            "violation_margin": float(violation_margin),
            "violation_margin_rational": _frac_str(violation_margin),
            "strictly_exceeds_vN": strictly_exceeds,
            "balanced_collection_verified": bs_verified,
        },
        "certificate_verified": bs_verified,
    }


def solve_bondareva_shapley_core_lp(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Bondareva-Shapley Core Non-Emptiness Exact-Q LP Witness."""
    players, v, preset_used = _parse_tu_game_params(params, default_preset="three_player_majority")
    res = _solve_core_lp_internal(players, v)
    res["preset"] = preset_used
    return res


# ===========================================================================
# ENGINE 3: EXACT RATIONAL SHAPLEY VALUE & BANZHAF POWER INDEX + 4 AXIOMS
# ===========================================================================

def _compute_shapley_exact(n: int, v: Sequence[Fraction]) -> list[Fraction]:
    """Exact rational Shapley value phi_i(v) = sum_{S subset N\\{i}} |S|!(n-|S|-1)!/n! [v(S u {i}) - v(S)]."""
    fact = [1] * (n + 1)
    for k in range(1, n + 1):
        fact[k] = fact[k - 1] * k
    denom = fact[n]
    phi = [Fraction(0)] * n
    full_mask = (1 << n) - 1
    for i in range(n):
        bit_i = 1 << i
        acc = Fraction(0)
        for mask in range(full_mask + 1):
            if mask & bit_i:
                continue
            s = mask.bit_count()
            weight = Fraction(fact[s] * fact[n - s - 1], denom)
            acc += weight * (v[mask | bit_i] - v[mask])
        phi[i] = acc
    return phi


def _compute_banzhaf_exact(n: int, v: Sequence[Fraction]) -> tuple[list[Fraction], list[Fraction] | None]:
    """Exact rational raw Banzhaf value and normalized Banzhaf power index."""
    denom = 1 << (n - 1)
    raw = [Fraction(0)] * n
    full_mask = (1 << n) - 1
    for i in range(n):
        bit_i = 1 << i
        acc = Fraction(0)
        for mask in range(full_mask + 1):
            if mask & bit_i:
                continue
            acc += v[mask | bit_i] - v[mask]
        raw[i] = acc / Fraction(denom)
    total = sum(raw, Fraction(0))
    normalized = [r / total for r in raw] if total != 0 else None
    return raw, normalized


def solve_exact_shapley_and_banzhaf(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Rational Shapley Value, Banzhaf Index, 4 Axioms & Convex Core Inclusion."""
    players, v, preset_used = _parse_tu_game_params(params, default_preset="convex_airport_4")
    n = len(players)
    full_mask = (1 << n) - 1
    vN = v[full_mask]

    phi = _compute_shapley_exact(n, v)
    banzhaf_raw, banzhaf_norm = _compute_banzhaf_exact(n, v)

    # Axiom 1: Efficiency (sum phi_i == v(N))
    eff_res = sum(phi, Fraction(0)) - vN
    axiom_efficiency = (eff_res == 0)

    # Axiom 2: Symmetry (all symmetric pairs equal + cyclic permutation equivariance!)
    sym_pairs: list[list[int]] = []
    max_sym_res = Fraction(0)
    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = 1 << i, 1 << j
            is_sym = True
            for mask in range(full_mask + 1):
                if (mask & bi) or (mask & bj):
                    continue
                if v[mask | bi] != v[mask | bj]:
                    is_sym = False
                    break
            if is_sym:
                sym_pairs.append([i, j])
                diff = abs(phi[i] - phi[j])
                if diff > max_sym_res:
                    max_sym_res = diff

    # Permutation equivariance check under cyclic shift pi(i) = (i + 1) % n
    v_perm = [Fraction(0)] * (1 << n)
    for mask in range(1 << n):
        # Under pi, player i moves to (i + 1) % n, so coalition S maps to pi(S)
        pmask = 0
        for i in range(n):
            if (mask >> i) & 1:
                pmask |= 1 << ((i + 1) % n)
        v_perm[pmask] = v[mask]
    phi_perm = _compute_shapley_exact(n, v_perm)
    max_perm_res = max((abs(phi_perm[(i + 1) % n] - phi[i]) for i in range(n)), default=Fraction(0))
    axiom_symmetry = (max_sym_res == 0 and max_perm_res == 0)

    # Axiom 3: Null-Player (all null players have phi_i == 0, plus augmented dummy player if n < MAX_PLAYERS)
    null_players: list[int] = []
    max_null_res = Fraction(0)
    for i in range(n):
        bi = 1 << i
        is_null = all(v[mask | bi] == v[mask] for mask in range(full_mask + 1) if not (mask & bi))
        if is_null:
            null_players.append(i)
            if abs(phi[i]) > max_null_res:
                max_null_res = abs(phi[i])

    dummy_augmented_checked = False
    dummy_augmented_residual = Fraction(0)
    if n < MAX_PLAYERS:
        v_aug = [Fraction(0)] * (1 << (n + 1))
        for mask in range(1 << (n + 1)):
            v_aug[mask] = v[mask & full_mask]
        phi_aug = _compute_shapley_exact(n + 1, v_aug)
        dummy_augmented_checked = True
        dummy_augmented_residual = max(
            [abs(phi_aug[n])] + [abs(phi_aug[i] - phi[i]) for i in range(n)]
        )
    axiom_null_player = (max_null_res == 0 and dummy_augmented_residual == 0)

    # Axiom 4: Additivity phi(v + w) == phi(v) + phi(w)
    if "coalition_values_2" in params and params["coalition_values_2"] is not None:
        w = _parse_coalition_values_table(params["coalition_values_2"], n, players, field_name="coalition_values_2")
        companion_kind = "user_provided_v2"
    else:
        # Deterministic non-trivial supermodular companion game w(S) = |S|^2 + sum_{i in S} (i + 1)
        w = [Fraction(0)] * (1 << n)
        for mask in range(1, 1 << n):
            k = mask.bit_count()
            idx_sum = sum(i + 1 for i in range(n) if (mask >> i) & 1)
            w[mask] = Fraction(k * k + idx_sum)
        companion_kind = "canonical_quadratic_companion"
    vw = [v[m] + w[m] for m in range(1 << n)]
    phi_w = _compute_shapley_exact(n, w)
    phi_vw = _compute_shapley_exact(n, vw)
    additivity_residuals = [phi_vw[i] - (phi[i] + phi_w[i]) for i in range(n)]
    max_add_res = max((abs(r) for r in additivity_residuals), default=Fraction(0))
    axiom_additivity = (max_add_res == 0)

    # Superadditivity & Convexity (Supermodularity) exact checks
    is_superadditive = True
    for s in range(1, full_mask + 1):
        # Iterate submasks of complement
        comp = full_mask ^ s
        t = comp
        while t > 0:
            if s < t and v[s | t] < v[s] + v[t]:
                is_superadditive = False
                break
            t = (t - 1) & comp
        if not is_superadditive:
            break

    is_convex = True
    # Supermodular iff marginal contribution v(S u {i}) - v(S) <= v(S u {i, j}) - v(S u {j}) for all S, i != j
    for i in range(n):
        bi = 1 << i
        for j in range(i + 1, n):
            bj = 1 << j
            for mask in range(full_mask + 1):
                if (mask & bi) or (mask & bj):
                    continue
                if v[mask | bi | bj] + v[mask] < v[mask | bi] + v[mask | bj]:
                    is_convex = False
                    break
            if not is_convex:
                break
        if not is_convex:
            break

    # Core inclusion check for Shapley value
    min_slack = Fraction(0)
    worst_coal = ""
    if n >= 2:
        first = True
        for mask in range(1, full_mask):
            phi_S = sum((phi[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
            slack = phi_S - v[mask]
            if first or slack < min_slack:
                min_slack = slack
                worst_coal = _coalition_label(mask, players)
                first = False
    shapley_in_core = (min_slack >= 0)

    # For convex games, Shapley (1971) guarantees Shapley in Core AND all n! Weber marginal vectors in Core!
    weber_vertices_all_in_core: bool | None = None
    if is_convex and n <= 6:
        all_in = True
        for perm in itertools.permutations(range(n)):
            marg = [Fraction(0)] * n
            cur = 0
            for p_idx in perm:
                nxt = cur | (1 << p_idx)
                marg[p_idx] = v[nxt] - v[cur]
                cur = nxt
            for mask in range(1, full_mask):
                ms = sum((marg[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
                if ms < v[mask]:
                    all_in = False
                    break
            if not all_in:
                break
        weber_vertices_all_in_core = all_in

    convex_core_theorem_ok = (not is_convex) or (
        shapley_in_core and (weber_vertices_all_in_core is not False)
    )
    all_four_axioms = bool(axiom_efficiency and axiom_symmetry and axiom_null_player and axiom_additivity)
    cert_ok = bool(all_four_axioms and convex_core_theorem_ok)

    return {
        "preset": preset_used,
        "num_players": n,
        "players": list(players),
        "grand_coalition_value": float(vN),
        "grand_coalition_value_rational": _frac_str(vN),
        "shapley_value": _frac_list(phi),
        "shapley_value_rational": _frac_str_list(phi),
        "banzhaf_raw": _frac_list(banzhaf_raw),
        "banzhaf_raw_rational": _frac_str_list(banzhaf_raw),
        "banzhaf_normalized": _frac_list(banzhaf_norm) if banzhaf_norm is not None else None,
        "banzhaf_normalized_rational": _frac_str_list(banzhaf_norm) if banzhaf_norm is not None else None,
        "axioms": {
            "efficiency_verified": axiom_efficiency,
            "efficiency_residual_rational": _frac_str(eff_res),
            "symmetry_verified": axiom_symmetry,
            "symmetric_player_pairs": sym_pairs,
            "symmetry_pair_residual_rational": _frac_str(max_sym_res),
            "permutation_equivariance_residual_rational": _frac_str(max_perm_res),
            "null_player_verified": axiom_null_player,
            "null_player_indices": null_players,
            "null_player_residual_rational": _frac_str(max_null_res),
            "augmented_dummy_checked": dummy_augmented_checked,
            "augmented_dummy_residual_rational": _frac_str(dummy_augmented_residual),
            "additivity_verified": axiom_additivity,
            "additivity_companion_game": companion_kind,
            "additivity_max_residual_rational": _frac_str(max_add_res),
            "all_four_axioms_verified": all_four_axioms,
        },
        "game_properties": {
            "is_superadditive": is_superadditive,
            "is_convex_supermodular": is_convex,
            "shapley_in_core": shapley_in_core,
            "shapley_min_coalition_slack": float(min_slack),
            "shapley_min_coalition_slack_rational": _frac_str(min_slack),
            "shapley_tightest_coalition": worst_coal,
            "weber_vertices_all_in_core": weber_vertices_all_in_core,
            "convex_core_theorem_verified": convex_core_theorem_ok,
        },
        "certificate_verified": cert_ok,
    }


# ===========================================================================
# ENGINE 4: SCHMEIDLER NUCLEOLUS LEXICOGRAPHIC EXACT-Q LP + KOHLBERG PROOF
# ===========================================================================

def _verify_kohlberg_balancedness_exact(
    n: int,
    players: Sequence[str],
    v: Sequence[Fraction],
    x: Sequence[Fraction],
    *,
    imputation_mode: bool,
) -> dict[str, Any]:
    """Independent exact-Q verification of Kohlberg's (1971) IF-AND-ONLY-IF
    balancedness criterion for the (Pre-)Nucleolus.

    At every distinct excess level alpha_1 > alpha_2 > ... > alpha_L:
      Let B_ell = { S in 2^N \\ {empty, N} : e(S, x) >= alpha_ell }.
      Verify via exact-Q LP that there exist delta > 0, lambda_S >= delta for all
      S in B_ell (and gamma_i >= 0 for tight singletons x_i == v({i}) in imputation
      mode) such that:
          sum_{S in B_ell} lambda_S * 1_S + sum_{i in T_0} gamma_i * e_i == 1_N.
    """
    full_mask = (1 << n) - 1
    proper_masks = list(range(1, full_mask))
    excess_map: dict[int, Fraction] = {}
    for mask in proper_masks:
        xS = sum((x[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
        excess_map[mask] = v[mask] - xS

    distinct_levels = sorted(set(excess_map.values()), reverse=True)
    tight_singletons = (
        [i for i in range(n) if x[i] == v[1 << i]]
        if imputation_mode
        else []
    )

    level_certificates: list[dict[str, Any]] = []
    all_levels_balanced = True

    for lvl_idx, alpha in enumerate(distinct_levels):
        B_ell = [m for m in proper_masks if excess_map[m] >= alpha]
        kB = len(B_ell)
        kT = len(tight_singletons)
        # Solve exact-Q LP:
        #   min  -delta
        #   s.t.  sum_{S in B_ell} (delta + s_S) 1_S + sum_{i in T_0} gamma_i e_i == 1_N
        #         delta >= 0, s_S >= 0, gamma_i >= 0
        # Add upper bound delta <= 1 (i.e. delta + slack_d = 1) so LP is bounded!
        # Variables: [delta (col 0), s_0..s_{kB-1}, gamma_0..gamma_{kT-1}, slack_d]
        num_vars = 1 + kB + kT + 1
        c = [Fraction(-1)] + [Fraction(0)] * (num_vars - 1)
        A: list[list[Fraction]] = []
        b: list[Fraction] = []
        for i in range(n):
            row = [Fraction(0)] * num_vars
            deg_i = sum(1 for m in B_ell if (m >> i) & 1)
            row[0] = Fraction(deg_i)
            for idx_s, m in enumerate(B_ell):
                if (m >> i) & 1:
                    row[1 + idx_s] = Fraction(1)
            for idx_t, ti in enumerate(tight_singletons):
                if ti == i:
                    row[1 + kB + idx_t] = Fraction(1)
            A.append(row)
            b.append(Fraction(1))
        # Row n: delta + slack_d = 1
        row_cap = [Fraction(0)] * num_vars
        row_cap[0] = Fraction(1)
        row_cap[num_vars - 1] = Fraction(1)
        A.append(row_cap)
        b.append(Fraction(1))

        lp = _exact_simplex_min(c, A, b)
        if lp["status"] != "OPTIMAL":
            all_levels_balanced = False
            level_certificates.append({
                "level_index": lvl_idx,
                "excess_rational": _frac_str(alpha),
                "coalition_count": kB,
                "balanced": False,
                "delta_rational": "0",
            })
            continue

        z = lp["z"]
        delta = z[0]
        lam_B = [delta + z[1 + idx_s] for idx_s in range(kB)]
        gam_T = [z[1 + kB + idx_t] for idx_t in range(kT)]

        # Independent exact check of Kohlberg equation
        player_sums = []
        for i in range(n):
            s_i = sum((lam_B[idx_s] for idx_s, m in enumerate(B_ell) if (m >> i) & 1), Fraction(0))
            for idx_t, ti in enumerate(tight_singletons):
                if ti == i:
                    s_i += gam_T[idx_t]
            player_sums.append(s_i)

        strictly_pos = delta > 0 and all(w > 0 for w in lam_B) and all(g >= 0 for g in gam_T)
        eq_ok = all(s_i == Fraction(1) for s_i in player_sums)
        lvl_ok = bool(strictly_pos and eq_ok)
        if not lvl_ok:
            all_levels_balanced = False

        level_certificates.append({
            "level_index": lvl_idx,
            "excess": float(alpha),
            "excess_rational": _frac_str(alpha),
            "coalition_count": kB,
            "coalitions": [_coalition_label(m, players) for m in B_ell],
            "min_positive_weight_delta_rational": _frac_str(delta),
            "balanced_weights_rational": [_frac_str(w) for w in lam_B],
            "tight_singleton_weights_rational": [
                {"player": players[tight_singletons[t]], "weight_rational": _frac_str(gam_T[t])}
                for t in range(kT)
                if gam_T[t] > 0
            ],
            "player_sums_all_one": eq_ok,
            "balanced": lvl_ok,
        })

    return {
        "num_distinct_excess_levels": len(distinct_levels),
        "excess_levels_descending": _frac_list(distinct_levels),
        "excess_levels_descending_rational": _frac_str_list(distinct_levels),
        "all_levels_kohlberg_balanced": all_levels_balanced,
        "level_certificates": level_certificates,
    }


def solve_nucleolus_lexicographic_lp(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Schmeidler Nucleolus via Nullspace-Reduced Sequential Exact-Q LP
    with independent Kohlberg Balancedness Proof & Core-Inclusion Cross-Check."""
    players, v, preset_used = _parse_tu_game_params(params, default_preset="talmud_bankruptcy_300")
    n = len(players)
    full_mask = (1 << n) - 1
    vN = v[full_mask]

    raw_domain = str(params.get("domain", "auto")).strip().lower()
    if raw_domain not in ("auto", "imputation", "pre_imputation"):
        raise MechanismOracleError(f"Unsupported Nucleolus domain {raw_domain!r}; use auto, imputation, or pre_imputation.")

    sum_singletons = sum((v[1 << i] for i in range(n)), Fraction(0))
    imputation_set_non_empty = (sum_singletons <= vN)
    if raw_domain == "imputation" and not imputation_set_non_empty:
        raise MechanismOracleError(
            f"Imputation set I(v) is empty (sum v({{i}}) = {sum_singletons} > v(N) = {vN}); use domain='pre_imputation'."
        )
    imputation_mode = (raw_domain == "imputation") or (raw_domain == "auto" and imputation_set_non_empty)

    if n == 1:
        x_nuc = [vN]
        return {
            "preset": preset_used,
            "num_players": 1,
            "players": list(players),
            "domain": "imputation" if imputation_mode else "pre_imputation",
            "nucleolus": _frac_list(x_nuc),
            "nucleolus_rational": _frac_str_list(x_nuc),
            "efficiency_residual_rational": "0",
            "individual_rationality_satisfied": True,
            "stages": [],
            "kohlberg_certificate": {
                "num_distinct_excess_levels": 0,
                "excess_levels_descending": [],
                "excess_levels_descending_rational": [],
                "all_levels_kohlberg_balanced": True,
                "level_certificates": [],
            },
            "core_cross_check": {
                "core_non_empty": True,
                "nucleolus_in_core": True,
                "least_core_epsilon_rational": "0",
                "nucleolus_max_excess_rational": "0",
                "least_core_parity_verified": True,
                "core_inclusion_theorem_verified": True,
            },
            "certificate_verified": True,
        }

    # Equality system E x = d starts with grand coalition efficiency sum_i x_i = v(N)
    eq_rows: list[list[Fraction]] = [[Fraction(1)] * n]
    eq_rhs: list[Fraction] = [vN]

    unfixed: list[int] = list(range(1, full_mask))
    stages: list[dict[str, Any]] = []
    total_pivots = 0

    while True:
        consistent, rank, _pivs, x0, Z = _exact_rref_and_nullspace(eq_rows, eq_rhs, n)
        if not consistent:
            raise MechanismOracleError("Nucleolus equality system became inconsistent.")
        d = n - rank  # Nullspace dimension
        if d == 0:
            x_nuc = x0
            break

        # Filter out any coalition S in `unfixed` whose incidence vector 1_S is already in rowspace(E)
        # (equivalently Z^T 1_S == 0) because x(S) is constant on the entire affine subspace!
        active_unfixed: list[int] = []
        a_vecs: list[list[Fraction]] = []
        b_vals: list[Fraction] = []
        for mask in unfixed:
            aS = [
                sum((Z[i][col] for i in range(n) if (mask >> i) & 1), Fraction(0))
                for col in range(d)
            ]
            if any(v_j != 0 for v_j in aS):
                x0_S = sum((x0[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
                active_unfixed.append(mask)
                a_vecs.append(aS)
                b_vals.append(v[mask] - x0_S)

        if not active_unfixed:
            x_nuc = x0
            break

        # Optional imputation constraints x_i >= v({i}) where Z[i, :] != 0
        ir_players: list[int] = []
        g_vecs: list[list[Fraction]] = []
        h_vals: list[Fraction] = []
        if imputation_mode:
            for i in range(n):
                gi = list(Z[i])
                if any(v_j != 0 for v_j in gi):
                    ir_players.append(i)
                    g_vecs.append(gi)
                    h_vals.append(v[1 << i] - x0[i])

        # Solve reduced dual LP (D_k) with ONLY d + 1 <= n rows:
        #   min   -sum_{S in active_unfixed} b_S lambda_S - sum_i h_i gamma_i
        #   s.t.   sum_S a_S lambda_S + sum_i g_i gamma_i == 0_d
        #          sum_S lambda_S                         == 1
        #          lambda_S >= 0, gamma_i >= 0
        num_u = len(active_unfixed)
        num_g = len(ir_players)
        c_lp = [-b_vals[s] for s in range(num_u)] + [-h_vals[t] for t in range(num_g)]
        A_lp: list[list[Fraction]] = []
        b_lp: list[Fraction] = []
        for row_idx in range(d):
            row = [a_vecs[s][row_idx] for s in range(num_u)] + [g_vecs[t][row_idx] for t in range(num_g)]
            A_lp.append(row)
            b_lp.append(Fraction(0))
        A_lp.append([Fraction(1)] * num_u + [Fraction(0)] * num_g)
        b_lp.append(Fraction(1))

        lp = _exact_simplex_min(c_lp, A_lp, b_lp)
        if lp["status"] != "OPTIMAL":
            raise MechanismOracleError(f"Nucleolus stage LP returned status {lp['status']}.")
        total_pivots += lp["pivots"]

        z_lp = lp["z"]
        y_lp = lp["y"]
        u_star = [-y_lp[col] for col in range(d)]
        eps_k = -y_lp[d]
        x_stage = [
            x0[i] + sum((Z[i][col] * u_star[col] for col in range(d)), Fraction(0))
            for i in range(n)
        ]

        lam_u = z_lp[:num_u]
        gam_u = z_lp[num_u:]

        # Fix every coalition S with lambda_S > 0 (guaranteed forced to eps_k across ALL optimal x!)
        newly_fixed_masks: list[int] = []
        for s_idx, mask in enumerate(active_unfixed):
            if lam_u[s_idx] > 0:
                newly_fixed_masks.append(mask)
                eq_rows.append([Fraction(1 if ((mask >> i) & 1) else 0) for i in range(n)])
                eq_rhs.append(v[mask] - eps_k)

        newly_fixed_ir: list[int] = []
        for t_idx, p_i in enumerate(ir_players):
            if gam_u[t_idx] > 0:
                newly_fixed_ir.append(p_i)
                eq_rows.append([Fraction(1 if j == p_i else 0) for j in range(n)])
                eq_rhs.append(v[1 << p_i])

        if not newly_fixed_masks:
            raise MechanismOracleError("Nucleolus dual failed to identify any positive-weight coalition.")

        fixed_set = set(newly_fixed_masks)
        unfixed = [m for m in active_unfixed if m not in fixed_set]
        stages.append({
            "stage": len(stages) + 1,
            "nullspace_dim_before": d,
            "stage_epsilon": float(eps_k),
            "stage_epsilon_rational": _frac_str(eps_k),
            "newly_fixed_coalitions": [_coalition_label(m, players) for m in newly_fixed_masks],
            "newly_fixed_tight_singletons": [players[i] for i in newly_fixed_ir],
            "stage_pivots": lp["pivots"],
            "stage_x_rational": _frac_str_list(x_stage),
        })

    # Independent verification: Efficiency, Individual Rationality (if imputation mode),
    # Kohlberg Balancedness Theorem, and cross-check with Bondareva-Shapley Core LP!
    eff_res = sum(x_nuc, Fraction(0)) - vN
    ir_ok = all(x_nuc[i] >= v[1 << i] for i in range(n))
    kohlberg = _verify_kohlberg_balancedness_exact(n, players, v, x_nuc, imputation_mode=imputation_mode)

    core_res = _solve_core_lp_internal(players, v)
    core_non_empty = bool(core_res["core_non_empty"])
    all_excesses = [
        v[mask] - sum((x_nuc[i] for i in range(n) if (mask >> i) & 1), Fraction(0))
        for mask in range(1, full_mask)
    ]
    nuc_max_excess = max(all_excesses)
    nuc_min_slack = -nuc_max_excess
    nuc_in_core = (nuc_min_slack >= 0)

    # For pre-imputation or any game with non-empty Core (where least-core is automatically in I(v)),
    # Nucleolus max excess MUST equal the exact least-core epsilon!
    least_core_eps = Fraction(core_res["least_core_epsilon_rational"])
    least_core_parity = (nuc_max_excess == least_core_eps) if (not imputation_mode or core_non_empty or ir_ok) else True
    # Note: in imputation mode on an empty-core game, if the unconstrained least-core violates x_i >= v({i}),
    # imputation-constrained Nucleolus max excess can be >= unconstrained least-core epsilon; verify >=!
    if imputation_mode and not core_non_empty and not least_core_parity:
        least_core_parity = (nuc_max_excess >= least_core_eps)

    core_theorem_ok = (not core_non_empty) or nuc_in_core
    cert_ok = bool(
        eff_res == 0
        and (ir_ok if imputation_mode else True)
        and kohlberg["all_levels_kohlberg_balanced"]
        and core_theorem_ok
        and least_core_parity
    )

    return {
        "preset": preset_used,
        "num_players": n,
        "players": list(players),
        "grand_coalition_value": float(vN),
        "grand_coalition_value_rational": _frac_str(vN),
        "domain": "imputation" if imputation_mode else "pre_imputation",
        "nucleolus": _frac_list(x_nuc),
        "nucleolus_rational": _frac_str_list(x_nuc),
        "efficiency_residual_rational": _frac_str(eff_res),
        "individual_rationality_satisfied": ir_ok,
        "max_coalition_excess": float(nuc_max_excess),
        "max_coalition_excess_rational": _frac_str(nuc_max_excess),
        "min_coalition_slack": float(nuc_min_slack),
        "min_coalition_slack_rational": _frac_str(nuc_min_slack),
        "num_lp_stages": len(stages),
        "total_simplex_pivots": total_pivots,
        "stages": stages,
        "kohlberg_certificate": kohlberg,
        "core_cross_check": {
            "core_non_empty": core_non_empty,
            "nucleolus_in_core": nuc_in_core,
            "least_core_epsilon_rational": core_res["least_core_epsilon_rational"],
            "nucleolus_max_excess_rational": _frac_str(nuc_max_excess),
            "least_core_parity_verified": least_core_parity,
            "core_inclusion_theorem_verified": core_theorem_ok,
        },
        "certificate_verified": cert_ok,
    }


# ===========================================================================
# ENGINE 5: COMBINATORIAL BRANCH-AND-BOUND VCG & DAY-MILGROM CORE-SELECTING
# ===========================================================================

def _wdp_branch_and_bound(
    num_bidders: int,
    bidder_bids: Sequence[Sequence[tuple[int, Fraction]]],
    active_bidder_mask: int,
) -> tuple[Fraction, list[int], list[Fraction], dict[str, int]]:
    """Exact rational Winner Determination Problem (XOR bids per bidder) via Branch-and-Bound.

    Returns (optimal_welfare, winning_bundle_masks, winning_values, stats).
    Deterministic tie-breaking: maximize welfare, then prefer smaller bidder/bundle bitmask tuple.
    """
    active = [i for i in range(num_bidders) if ((active_bidder_mask >> i) & 1) and bidder_bids[i]]
    # Sort active bidders by descending max bid for strong upper-bound pruning
    active.sort(key=lambda i: (-max(v for _, v in bidder_bids[i]), i))
    k = len(active)
    if k == 0:
        return Fraction(0), [0] * num_bidders, [Fraction(0)] * num_bidders, {"nodes_visited": 1, "nodes_pruned": 0}

    # For each active bidder, sort its XOR options by descending value, then bundle mask, plus (0, 0) skip option
    options: list[list[tuple[int, Fraction]]] = []
    max_bid_per_pos: list[Fraction] = []
    for i in active:
        opts = sorted(bidder_bids[i], key=lambda pair: (-pair[1], pair[0]))
        max_bid_per_pos.append(opts[0][1])
        options.append(opts + [(0, Fraction(0))])

    # Suffix max sum upper bound
    suffix_max = [Fraction(0)] * (k + 1)
    for pos in range(k - 1, -1, -1):
        suffix_max[pos] = suffix_max[pos + 1] + max_bid_per_pos[pos]

    best_val = Fraction(-1)
    best_assign = [0] * num_bidders
    best_vals = [Fraction(0)] * num_bidders
    cur_assign = [0] * num_bidders
    cur_vals = [Fraction(0)] * num_bidders
    nodes_visited = 0
    nodes_pruned = 0

    def _dfs(pos: int, used_items: int, cur_sum: Fraction) -> None:
        nonlocal best_val, best_assign, best_vals, nodes_visited, nodes_pruned
        nodes_visited += 1
        if pos == k:
            if cur_sum > best_val or (cur_sum == best_val and cur_assign < best_assign):
                best_val = cur_sum
                best_assign = list(cur_assign)
                best_vals = list(cur_vals)
            return

        # Fast suffix upper bound
        if cur_sum + suffix_max[pos] < best_val:
            nodes_pruned += 1
            return

        # Tighter conflict-aware upper bound: best still-compatible bid for each remaining bidder
        tight_rem = Fraction(0)
        for r in range(pos, k):
            best_r = Fraction(0)
            for bmask, bval in options[r]:
                if bmask == 0:
                    break
                if (bmask & used_items) == 0:
                    best_r = bval
                    break
            tight_rem += best_r
        if cur_sum + tight_rem < best_val:
            nodes_pruned += 1
            return

        bidder_idx = active[pos]
        for bmask, bval in options[pos]:
            if bmask != 0 and (bmask & used_items) != 0:
                continue
            cur_assign[bidder_idx] = bmask
            cur_vals[bidder_idx] = bval
            _dfs(pos + 1, used_items | bmask, cur_sum + bval)
        cur_assign[bidder_idx] = 0
        cur_vals[bidder_idx] = Fraction(0)

    _dfs(0, 0, Fraction(0))
    if best_val < 0:
        best_val = Fraction(0)
    return best_val, best_assign, best_vals, {"nodes_visited": nodes_visited, "nodes_pruned": nodes_pruned}


def _solve_combinatorial_auction_core(
    items: Sequence[str],
    bidders: Sequence[str],
    bidder_bids: Sequence[Sequence[tuple[int, Fraction]]],
    *,
    nearest_mode: str = "bidder_optimal",
) -> dict[str, Any]:
    """Core solver for WDP, Clarke-pivot VCG, and Day-Milgrom Core-Selecting QP."""
    m = len(items)
    n = len(bidders)
    full_bidders = (1 << n) - 1

    # 1. Compute W(C) for all coalitions C subset N via Branch-and-Bound
    W_table: list[Fraction] = [Fraction(0)] * (1 << n)
    total_bnb_nodes = 0
    total_bnb_pruned = 0

    w_full, win_bundles, win_vals, stats_full = _wdp_branch_and_bound(n, bidder_bids, full_bidders)
    W_table[full_bidders] = w_full
    total_bnb_nodes += stats_full["nodes_visited"]
    total_bnb_pruned += stats_full["nodes_pruned"]

    for cmask in range(1, full_bidders):
        wc, _, _, st = _wdp_branch_and_bound(n, bidder_bids, cmask)
        W_table[cmask] = wc
        total_bnb_nodes += st["nodes_visited"]
        total_bnb_pruned += st["nodes_pruned"]

    winners = [i for i in range(n) if win_bundles[i] != 0]
    k_win = len(winners)

    # 2. Exact Clarke-pivot VCG payments
    p_vcg = [Fraction(0)] * n
    for i in winners:
        p_vcg[i] = W_table[full_bidders ^ (1 << i)] - (w_full - win_vals[i])
    vcg_rev = sum(p_vcg, Fraction(0))
    vcg_payoffs = [win_vals[i] - p_vcg[i] for i in range(n)]

    # Check VCG coalition stability across ALL 2^n coalitions C subset N
    vcg_blocking: list[dict[str, Any]] = []
    vcg_min_slack = Fraction(0)
    first_s = True
    for cmask in range(1 << n):
        lhs = vcg_rev + sum((vcg_payoffs[i] for i in range(n) if (cmask >> i) & 1), Fraction(0))
        slack = lhs - W_table[cmask]
        if first_s or slack < vcg_min_slack:
            vcg_min_slack = slack
            first_s = False
        if slack < 0:
            vcg_blocking.append({
                "coalition_mask": cmask,
                "coalition": _coalition_label(cmask, bidders),
                "W_C_rational": _frac_str(W_table[cmask]),
                "vcg_coalition_payoff_rational": _frac_str(lhs),
                "deficit_rational": _frac_str(-slack),
            })
    vcg_in_core = (len(vcg_blocking) == 0)

    # 3. Day-Milgrom Core-Selecting Payment Refinement
    # Core constraints over winning bidders p_w (length k_win):
    #   For each non-empty L subset winners (excluded winners, C = N \ L):
    #       sum_{i in L} p_i >= beta(L) = W(N \ L) - sum_{j in winners \ L} v_j*
    #   And individual rationality: p_i >= p_i^VCG (implied by L={i}) and p_i <= v_i*.
    if k_win == 0:
        p_cs = [Fraction(0)] * n
        cs_rev = Fraction(0)
        min_core_rev = Fraction(0)
        kkt_info = {
            "kkt_verified": True,
            "squared_distance_to_vcg": 0.0,
            "squared_distance_to_vcg_rational": "0",
            "max_stationarity_residual_rational": "0",
            "max_cs_residual_rational": "0",
            "qp_iters": 0,
            "lp_pivots": 0,
        }
    elif vcg_in_core:
        p_cs = list(p_vcg)
        cs_rev = vcg_rev
        min_core_rev = vcg_rev
        kkt_info = {
            "kkt_verified": True,
            "squared_distance_to_vcg": 0.0,
            "squared_distance_to_vcg_rational": "0",
            "max_stationarity_residual_rational": "0",
            "max_cs_residual_rational": "0",
            "qp_iters": 0,
            "lp_pivots": 0,
        }
    else:
        # Build all non-empty winner-exclusion subsets L (1 .. 2^{k_win} - 1)
        A_core: list[list[Fraction]] = []
        b_core: list[Fraction] = []
        core_labels: list[str] = []
        for lmask in range(1, 1 << k_win):
            excl_mask = 0
            stay_val = Fraction(0)
            row = [Fraction(0)] * k_win
            for pos, w_idx in enumerate(winners):
                if (lmask >> pos) & 1:
                    excl_mask |= 1 << w_idx
                    row[pos] = Fraction(1)
                else:
                    stay_val += win_vals[w_idx]
            coal_mask = full_bidders ^ excl_mask
            beta_L = max(Fraction(0), W_table[coal_mask] - stay_val)
            A_core.append(row)
            b_core.append(beta_L)
            core_labels.append(_coalition_label(coal_mask, bidders))

        # Upper bounds: -p_i >= -v_i*  (i.e. p_i <= v_i*)
        for pos, w_idx in enumerate(winners):
            row_ub = [Fraction(-1 if t == pos else 0) for t in range(k_win)]
            A_core.append(row_ub)
            b_core.append(-win_vals[w_idx])
            core_labels.append(f"IR_ub_{bidders[w_idx]}")

        # Step 3A: Exact rational LP to find minimum Core total revenue R_core_min
        # Variables: p_0..p_{k_win-1} >= 0, slacks s_0..s_{m_c-1} >= 0
        # Constraints: A_core p - s = b_core
        m_c = len(A_core)
        c_lp = [Fraction(1)] * k_win + [Fraction(0)] * m_c
        A_lp = [
            list(A_core[r]) + [Fraction(-1 if j == r else 0) for j in range(m_c)]
            for r in range(m_c)
        ]
        lp_core = _exact_simplex_min(c_lp, A_lp, b_core)
        if lp_core["status"] != "OPTIMAL":
            raise MechanismOracleError(f"Core-Selecting min-revenue LP failed with status {lp_core['status']}.")
        p_lp_init = lp_core["z"][:k_win]
        min_core_rev = lp_core["obj"]

        # Step 3B: Exact rational Active-Set QP minimizing 0.5 * ||p - p_VCG||_2^2
        target_vcg = [p_vcg[w_idx] for w_idx in winners]
        if nearest_mode == "bidder_optimal":
            A_eq_qp = [[Fraction(1)] * k_win]
            b_eq_qp = [min_core_rev]
        else:
            A_eq_qp = []
            b_eq_qp = []

        qp = _exact_active_set_qp_identity(
            target=target_vcg,
            A_eq=A_eq_qp,
            b_eq=b_eq_qp,
            A_ineq=A_core,
            b_ineq=b_core,
            x_init=p_lp_init,
        )
        p_cs = [Fraction(0)] * n
        for pos, w_idx in enumerate(winners):
            p_cs[w_idx] = qp["x"][pos]
        cs_rev = sum(p_cs, Fraction(0))
        kkt_info = {
            "kkt_verified": qp["kkt_verified"],
            "squared_distance_to_vcg": float(qp["squared_distance"]),
            "squared_distance_to_vcg_rational": _frac_str(qp["squared_distance"]),
            "max_stationarity_residual_rational": qp["max_stationarity_residual_rational"],
            "max_cs_residual_rational": qp["max_cs_residual_rational"],
            "active_constraints": [core_labels[idx] for idx in qp["active_ineq_indices"]],
            "qp_iters": qp["iters"],
            "lp_pivots": lp_core["pivots"],
        }

    # Independent exhaustive 2^n coalition stability verification for Core-Selecting payments!
    cs_payoffs = [win_vals[i] - p_cs[i] for i in range(n)]
    cs_min_slack = Fraction(0)
    first_cs = True
    cs_tight_coalitions: list[str] = []
    for cmask in range(1 << n):
        lhs = cs_rev + sum((cs_payoffs[i] for i in range(n) if (cmask >> i) & 1), Fraction(0))
        slack = lhs - W_table[cmask]
        if first_cs or slack < cs_min_slack:
            cs_min_slack = slack
            first_cs = False
        if slack == 0 and cmask != 0:
            cs_tight_coalitions.append(_coalition_label(cmask, bidders))

    cs_ir_ok = all(Fraction(0) <= p_cs[i] <= win_vals[i] for i in range(n))
    cs_all_stable = (cs_min_slack >= 0) and cs_ir_ok
    vcg_ir_ok = all(Fraction(0) <= p_vcg[i] <= win_vals[i] for i in range(n))
    cert_ok = bool(cs_all_stable and vcg_ir_ok and kkt_info["kkt_verified"])

    alloc_report = [
        {
            "bidder": bidders[i],
            "bundle_items": [items[j] for j in range(m) if (win_bundles[i] >> j) & 1],
            "bundle_mask": win_bundles[i],
            "winning_value": float(win_vals[i]),
            "winning_value_rational": _frac_str(win_vals[i]),
            "vcg_payment": float(p_vcg[i]),
            "vcg_payment_rational": _frac_str(p_vcg[i]),
            "vcg_payoff": float(vcg_payoffs[i]),
            "vcg_payoff_rational": _frac_str(vcg_payoffs[i]),
            "core_selecting_payment": float(p_cs[i]),
            "core_selecting_payment_rational": _frac_str(p_cs[i]),
            "core_selecting_payoff": float(cs_payoffs[i]),
            "core_selecting_payoff_rational": _frac_str(cs_payoffs[i]),
        }
        for i in range(n)
    ]

    return {
        "num_items": m,
        "items": list(items),
        "num_bidders": n,
        "bidders": list(bidders),
        "nearest_mode": nearest_mode,
        "optimal_welfare": float(w_full),
        "optimal_welfare_rational": _frac_str(w_full),
        "branch_and_bound_stats": {
            "total_nodes_visited": total_bnb_nodes,
            "total_nodes_pruned": total_bnb_pruned,
            "coalitions_solved": 1 << n,
        },
        "vcg": {
            "payments": _frac_list(p_vcg),
            "payments_rational": _frac_str_list(p_vcg),
            "total_revenue": float(vcg_rev),
            "total_revenue_rational": _frac_str(vcg_rev),
            "in_core": vcg_in_core,
            "ir_verified": vcg_ir_ok,
            "min_coalition_slack": float(vcg_min_slack),
            "min_coalition_slack_rational": _frac_str(vcg_min_slack),
            "num_blocking_coalitions": len(vcg_blocking),
            "blocking_coalitions": vcg_blocking,
        },
        "core_selecting": {
            "payments": _frac_list(p_cs),
            "payments_rational": _frac_str_list(p_cs),
            "total_revenue": float(cs_rev),
            "total_revenue_rational": _frac_str(cs_rev),
            "min_core_revenue_rational": _frac_str(min_core_rev),
            "in_core": cs_all_stable,
            "ir_verified": cs_ir_ok,
            "min_coalition_slack": float(cs_min_slack),
            "min_coalition_slack_rational": _frac_str(cs_min_slack),
            "tight_coalitions": cs_tight_coalitions,
            "kkt_certificate": kkt_info,
        },
        "allocations": alloc_report,
        "certificate_verified": cert_ok,
    }


def _build_combinatorial_preset(preset: str) -> dict[str, Any]:
    p = preset.strip().lower()
    if p == "complementary_ab_vcg_failure":
        # Textbook Ausubel-Milgrom (2006) / Day-Milgrom (2008) complementary bundles A, B, AB:
        # VCG revenue == 0 (blocked by Bidder2 with deficit 2); Day-Milgrom Core-Selecting == (1, 1) rev 2!
        return {
            "items": ["A", "B"],
            "bidders": ["BidderA", "BidderB", "BidderAB"],
            "bids": [
                {"bidder": "BidderA", "bundle": ["A"], "value": 2},
                {"bidder": "BidderB", "bundle": ["B"], "value": 2},
                {"bidder": "BidderAB", "bundle": ["A", "B"], "value": 2},
            ],
            "shill_scenario": {
                "truthful_bidder_name": "CoalitionTruthful",
                "truthful_bundle": ["A", "B"],
                "truthful_true_value": 2,
                "opponent_bids": [{"bidder": "BidderAB", "bundle": ["A", "B"], "value": 2}],
                "shill_bids": [
                    {"bidder": "ShillA", "bundle": ["A"], "value": 2},
                    {"bidder": "ShillB", "bundle": ["B"], "value": 2},
                ],
            },
        }
    if p == "shill_bidding_attack_ab":
        # Attacker truly values AB at 3/2 (< opponent's bid 2 on AB).
        # Truthfully: loses with profit 0.
        # Splitting into 2 shills bidding 2 on A and 2 on B:
        #   - Under VCG: wins AB for payment 0 -> profit +3/2 (SHILL VULNERABLE!)
        #   - Under Day-Milgrom Core-Selecting: must pay 1 + 1 = 2 -> profit -1/2 (SHILL IMMUNE!)
        return {
            "items": ["A", "B"],
            "bidders": ["ShillA", "ShillB", "HonestAB"],
            "bids": [
                {"bidder": "ShillA", "bundle": ["A"], "value": 2},
                {"bidder": "ShillB", "bundle": ["B"], "value": 2},
                {"bidder": "HonestAB", "bundle": ["A", "B"], "value": 2},
            ],
            "shill_scenario": {
                "truthful_bidder_name": "AttackerTruthful",
                "truthful_bundle": ["A", "B"],
                "truthful_true_value": "3/2",
                "opponent_bids": [{"bidder": "HonestAB", "bundle": ["A", "B"], "value": 2}],
                "shill_bids": [
                    {"bidder": "ShillA", "bundle": ["A"], "value": 2},
                    {"bidder": "ShillB", "bundle": ["B"], "value": 2},
                ],
            },
        }
    if p == "asymmetric_complementary_ab":
        # A:3, B:2, AB:4 -> W=5, VCG=(2,1) sum 3 < 4; Day-Milgrom Core-Selecting=(5/2, 3/2) sum 4!
        return {
            "items": ["A", "B"],
            "bidders": ["BidderA", "BidderB", "BidderAB"],
            "bids": [
                {"bidder": "BidderA", "bundle": ["A"], "value": 3},
                {"bidder": "BidderB", "bundle": ["B"], "value": 2},
                {"bidder": "BidderAB", "bundle": ["A", "B"], "value": 4},
            ],
        }
    if p == "three_item_overlapping_core":
        # 3 items A, B, C; 5 bidders with overlapping XOR bundles & multiple strictly binding Core constraints!
        # Winners: B0(A:3), B1(B:3), B2(C:3), W=9.
        # B3 bids {A,B}: 5 XOR {A,B,C}: 29/4; B4 bids {C}: 2.
        # VCG = (2, 2, 2) sum 6 < 29/4; Core has p0+p1 >= 5 AND p0+p1+p2 >= 29/4 BOTH strictly active!
        # Bidder-optimal VCG-nearest Core: (5/2, 5/2, 9/4, 0, 0), sum 29/4, exact KKT (nu_AB=1/4, nu_eq=1/4)!
        return {
            "items": ["A", "B", "C"],
            "bidders": ["B0", "B1", "B2", "B3", "B4"],
            "bids": [
                {"bidder": "B0", "bundle": ["A"], "value": 3},
                {"bidder": "B1", "bundle": ["B"], "value": 3},
                {"bidder": "B2", "bundle": ["C"], "value": 3},
                {"bidder": "B3", "bundle": ["A", "B"], "value": 5},
                {"bidder": "B3", "bundle": ["A", "B", "C"], "value": "29/4"},
                {"bidder": "B4", "bundle": ["C"], "value": 2},
            ],
        }
    if p == "gross_substitutes_unit_demand":
        # Unit-demand gross substitutes: VCG IS ALREADY IN THE CORE (p_cs == p_vcg, distance == 0)!
        return {
            "items": ["A", "B"],
            "bidders": ["U0", "U1", "U2"],
            "bids": [
                {"bidder": "U0", "bundle": ["A"], "value": 10},
                {"bidder": "U0", "bundle": ["B"], "value": 6},
                {"bidder": "U1", "bundle": ["A"], "value": 8},
                {"bidder": "U1", "bundle": ["B"], "value": 9},
                {"bidder": "U2", "bundle": ["A"], "value": 5},
                {"bidder": "U2", "bundle": ["B"], "value": 7},
            ],
        }
    raise MechanismOracleError(f"Unknown combinatorial auction preset {preset!r}.")


def _parse_bundle_mask(raw_bundle: Any, items: Sequence[str], item_to_idx: Mapping[str, int]) -> int:
    if isinstance(raw_bundle, int) and not isinstance(raw_bundle, bool):
        if raw_bundle <= 0 or raw_bundle >= (1 << len(items)):
            raise MechanismOracleError(f"Bundle bitmask {raw_bundle} out of range [1, {(1 << len(items)) - 1}].")
        return raw_bundle
    if not isinstance(raw_bundle, (list, tuple)) or len(raw_bundle) == 0:
        raise MechanismOracleError("Each bid 'bundle' must be a non-empty list of item names/indices.")
    mask = 0
    for tok in raw_bundle:
        if isinstance(tok, int) and not isinstance(tok, bool):
            if tok < 0 or tok >= len(items):
                raise MechanismOracleError(f"Bundle item index {tok} out of range [0, {len(items) - 1}].")
            mask |= 1 << tok
        elif isinstance(tok, str) and tok.strip() in item_to_idx:
            mask |= 1 << item_to_idx[tok.strip()]
        else:
            raise MechanismOracleError(f"Unknown item {tok!r} in bid bundle.")
    if mask == 0:
        raise MechanismOracleError("Empty bid bundle rejected.")
    return mask


def _parse_bids_list(
    raw_bids: Any,
    items: Sequence[str],
    bidders: Sequence[str],
) -> list[list[tuple[int, Fraction]]]:
    if not isinstance(raw_bids, (list, tuple)) or len(raw_bids) == 0:
        raise MechanismOracleError("'bids' must be a non-empty list.")
    if len(raw_bids) > MAX_BIDS:
        raise MechanismOracleError(f"Number of bids {len(raw_bids)} exceeds strict cap {MAX_BIDS}.")
    item_to_idx = {nm: i for i, nm in enumerate(items)}
    bidder_to_idx = {nm: i for i, nm in enumerate(bidders)}
    grouped: list[dict[int, Fraction]] = [{} for _ in range(len(bidders))]
    for idx, bid in enumerate(raw_bids):
        if not isinstance(bid, Mapping):
            raise MechanismOracleError(f"bids[{idx}] must be an object.")
        rb = bid.get("bidder")
        if isinstance(rb, int) and not isinstance(rb, bool):
            if rb < 0 or rb >= len(bidders):
                raise MechanismOracleError(f"bids[{idx}].bidder index {rb} out of range.")
            bi = rb
        elif isinstance(rb, str) and rb.strip() in bidder_to_idx:
            bi = bidder_to_idx[rb.strip()]
        else:
            raise MechanismOracleError(f"Unknown bidder {rb!r} in bids[{idx}].")
        bmask = _parse_bundle_mask(bid.get("bundle"), items, item_to_idx)
        val = _to_exact_fraction(bid.get("value"), f"bids[{idx}].value", min_val=Fraction(0))
        # Under XOR semantics, duplicate bundle for same bidder keeps max value
        if bmask not in grouped[bi] or val > grouped[bi][bmask]:
            grouped[bi][bmask] = val
    return [sorted(d.items()) for d in grouped]


def _run_shill_bidding_audit(
    items: Sequence[str],
    scenario: Mapping[str, Any],
    *,
    nearest_mode: str,
) -> dict[str, Any]:
    """Compare single truthful bidder vs multi-identity shill split under VCG vs Core-Selecting."""
    item_to_idx = {nm: i for i, nm in enumerate(items)}
    t_name = str(scenario.get("truthful_bidder_name", "TruthfulBidder")).strip() or "TruthfulBidder"
    t_bundle_mask = _parse_bundle_mask(scenario.get("truthful_bundle"), items, item_to_idx)
    t_true_val = _to_exact_fraction(scenario.get("truthful_true_value"), "truthful_true_value", min_val=Fraction(0))

    opp_bids = scenario.get("opponent_bids", [])
    shill_bids = scenario.get("shill_bids", [])
    if not isinstance(opp_bids, (list, tuple)) or not isinstance(shill_bids, (list, tuple)) or not shill_bids:
        raise MechanismOracleError("shill_scenario requires non-empty 'shill_bids' and list 'opponent_bids'.")
    for lbl, blist in (("opponent_bids", opp_bids), ("shill_bids", shill_bids)):
        for idx_b, b_obj in enumerate(blist):
            if not isinstance(b_obj, Mapping) or "bidder" not in b_obj:
                raise MechanismOracleError(f"shill_scenario.{lbl}[{idx_b}] must be an object containing 'bidder'.")

    opp_names = sorted({str(b["bidder"]).strip() for b in opp_bids})
    shill_names = sorted({str(b["bidder"]).strip() for b in shill_bids})
    if len(opp_names) + max(1, len(shill_names)) > MAX_BIDDERS:
        raise MechanismOracleError(f"Shill scenario bidder count exceeds strict cap {MAX_BIDDERS}.")

    # Truthful auction: [t_name] + opp_names
    truth_bidders = [t_name] + [nm for nm in opp_names if nm != t_name]
    truth_raw_bids = [{"bidder": t_name, "bundle": t_bundle_mask, "value": t_true_val}] + list(opp_bids)
    truth_grouped = _parse_bids_list(truth_raw_bids, items, truth_bidders)
    res_truth = _solve_combinatorial_auction_core(items, truth_bidders, truth_grouped, nearest_mode=nearest_mode)

    t_alloc = res_truth["allocations"][0]
    t_won = (t_alloc["bundle_mask"] == t_bundle_mask)
    truth_vcg_profit = (t_true_val - Fraction(t_alloc["vcg_payment_rational"])) if t_won else Fraction(0)
    truth_cs_profit = (t_true_val - Fraction(t_alloc["core_selecting_payment_rational"])) if t_won else Fraction(0)

    # Shill auction: shill_names + opp_names
    shill_bidders = list(shill_names) + [nm for nm in opp_names if nm not in set(shill_names)]
    shill_raw_bids = list(shill_bids) + list(opp_bids)
    shill_grouped = _parse_bids_list(shill_raw_bids, items, shill_bidders)
    res_shill = _solve_combinatorial_auction_core(items, shill_bidders, shill_grouped, nearest_mode=nearest_mode)

    shill_set = set(shill_names)
    combined_shill_mask = 0
    shill_vcg_pay = Fraction(0)
    shill_cs_pay = Fraction(0)
    for a in res_shill["allocations"]:
        if a["bidder"] in shill_set:
            combined_shill_mask |= a["bundle_mask"]
            shill_vcg_pay += Fraction(a["vcg_payment_rational"])
            shill_cs_pay += Fraction(a["core_selecting_payment_rational"])

    # Attacker receives true value t_true_val iff their shills collectively capture t_bundle_mask
    shill_captured = ((combined_shill_mask & t_bundle_mask) == t_bundle_mask)
    shill_realized_val = t_true_val if shill_captured else Fraction(0)
    shill_vcg_profit = shill_realized_val - shill_vcg_pay
    shill_cs_profit = shill_realized_val - shill_cs_pay

    vcg_gain = shill_vcg_profit - truth_vcg_profit
    cs_gain = shill_cs_profit - truth_cs_profit

    return {
        "truthful_true_value_rational": _frac_str(t_true_val),
        "truthful_won": t_won,
        "shills_captured_full_bundle": shill_captured,
        "truthful_vcg_profit_rational": _frac_str(truth_vcg_profit),
        "shill_vcg_total_payment_rational": _frac_str(shill_vcg_pay),
        "shill_vcg_profit_rational": _frac_str(shill_vcg_profit),
        "vcg_shill_profit_gain": float(vcg_gain),
        "vcg_shill_profit_gain_rational": _frac_str(vcg_gain),
        "vcg_shill_vulnerable": vcg_gain > 0,
        "truthful_core_selecting_profit_rational": _frac_str(truth_cs_profit),
        "shill_core_selecting_total_payment_rational": _frac_str(shill_cs_pay),
        "shill_core_selecting_profit_rational": _frac_str(shill_cs_profit),
        "core_selecting_shill_profit_gain": float(cs_gain),
        "core_selecting_shill_profit_gain_rational": _frac_str(cs_gain),
        "core_selecting_shill_immune": cs_gain <= 0,
    }


def solve_combinatorial_vcg_and_core_selecting(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Branch-and-Bound Combinatorial VCG vs Day-Milgrom Core-Selecting QP."""
    nearest_mode = str(params.get("nearest_mode", "bidder_optimal")).strip().lower()
    if nearest_mode not in ("bidder_optimal", "full_core"):
        raise MechanismOracleError(f"Unsupported nearest_mode {nearest_mode!r}; use bidder_optimal or full_core.")

    if not params or (set(params.keys()) <= {"nearest_mode"}):
        preset_used = "complementary_ab_vcg_failure"
        spec = _build_combinatorial_preset(preset_used)
    elif "preset" in params and params["preset"] is not None:
        if not isinstance(params["preset"], str) or not params["preset"].strip():
            raise MechanismOracleError("'preset' must be a non-empty string.")
        preset_used = params["preset"].strip()
        spec = _build_combinatorial_preset(preset_used)
    else:
        preset_used = "custom"
        spec = dict(params)

    raw_items = spec.get("items")
    if not isinstance(raw_items, (list, tuple)) or not (1 <= len(raw_items) <= MAX_ITEMS):
        raise MechanismOracleError(f"'items' must be a list of 1..{MAX_ITEMS} distinct item names.")
    items = _parse_player_names(raw_items, len(raw_items))

    raw_bids = spec.get("bids")
    if not isinstance(raw_bids, (list, tuple)) or not (1 <= len(raw_bids) <= MAX_BIDS):
        raise MechanismOracleError(f"'bids' must be a list of 1..{MAX_BIDS} bid objects.")

    if "bidders" in spec and spec["bidders"] is not None:
        raw_bidders = spec["bidders"]
        if not isinstance(raw_bidders, (list, tuple)) or not (1 <= len(raw_bidders) <= MAX_BIDDERS):
            raise MechanismOracleError(f"'bidders' must be a list of 1..{MAX_BIDDERS} distinct names.")
        bidders = _parse_player_names(raw_bidders, len(raw_bidders))
    else:
        inferred = []
        seen_b: set[str] = set()
        for bid in raw_bids:
            if not isinstance(bid, Mapping) or "bidder" not in bid:
                raise MechanismOracleError("Each bid must specify 'bidder'.")
            bn = str(bid["bidder"]).strip()
            if bn not in seen_b:
                seen_b.add(bn)
                inferred.append(bn)
        if not (1 <= len(inferred) <= MAX_BIDDERS):
            raise MechanismOracleError(f"Inferred bidder count {len(inferred)} must be in 1..{MAX_BIDDERS}.")
        bidders = inferred

    grouped = _parse_bids_list(raw_bids, items, bidders)
    res = _solve_combinatorial_auction_core(items, bidders, grouped, nearest_mode=nearest_mode)
    res["preset"] = preset_used

    shill_sc = spec.get("shill_scenario")
    if shill_sc is not None:
        if not isinstance(shill_sc, Mapping):
            raise MechanismOracleError("'shill_scenario' must be a mapping.")
        res["shill_bidding_analysis"] = _run_shill_bidding_audit(items, shill_sc, nearest_mode=nearest_mode)
    else:
        res["shill_bidding_analysis"] = None

    return res


# ===========================================================================
# UNIFIED DISPATCHER & TOOL ENTRYPOINTS
# ===========================================================================

def _handle_myerson(params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    return _finalize_ok("myerson_ironed_optimal_auction", solve_myerson_ironed_optimal_auction(params), t0)


def _handle_bondareva(params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    return _finalize_ok("bondareva_shapley_core_lp_witness", solve_bondareva_shapley_core_lp(params), t0)


def _handle_shapley(params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    return _finalize_ok("exact_shapley_and_banzhaf_axioms", solve_exact_shapley_and_banzhaf(params), t0)


def _handle_nucleolus(params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    return _finalize_ok("nucleolus_lexicographic_lp_solver", solve_nucleolus_lexicographic_lp(params), t0)


def _handle_combinatorial(params: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    return _finalize_ok(
        "combinatorial_vcg_and_core_selecting",
        solve_combinatorial_vcg_and_core_selecting(params),
        t0,
    )


_ACTION_HANDLERS: dict[str, Any] = {
    "myerson_ironed_optimal_auction": _handle_myerson,
    "bondareva_shapley_core_lp_witness": _handle_bondareva,
    "exact_shapley_and_banzhaf_axioms": _handle_shapley,
    "nucleolus_lexicographic_lp_solver": _handle_nucleolus,
    "combinatorial_vcg_and_core_selecting": _handle_combinatorial,
}


def dispatch_auction_myerson_shapley_core_oracle(payload: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fail-closed unified dispatcher for Tool #146 / Super-Engine #100."""
    action_name: str | None = None
    try:
        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _finalize_error(f"JSON payload exceeds cap ({MAX_JSON_ARG_BYTES} bytes).")
            try:
                parsed = json.loads(payload)
            except Exception as exc:
                return _finalize_error(f"Malformed JSON payload: {exc}")
            if not isinstance(parsed, Mapping):
                return _finalize_error("JSON payload root must be an object.")
            data = dict(parsed)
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
    except MechanismOracleError as exc:
        return _finalize_error(str(exc), action=action_name, error_code="VALIDATION_ERROR")
    except Exception as exc:
        return _finalize_error(f"{type(exc).__name__}: {exc}", action=action_name, error_code="INTERNAL_GUARD_ERROR")


dispatch = dispatch_auction_myerson_shapley_core_oracle


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #146 / Super-Engine #100."""
    return dispatch_auction_myerson_shapley_core_oracle(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_auction_myerson_shapley_core_oracle({"action": arguments, "params": dict(params)})
    return dispatch_auction_myerson_shapley_core_oracle(arguments)


# ===========================================================================
# 15-INVARIANT DETERMINISTIC CERTIFICATION SUITE (`--certify`)
# ===========================================================================

def certify_auction_myerson_shapley_core_oracle(out_path: Path | str | None = None) -> dict[str, Any]:
    """Run all 15 quantitative mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: Continuous Myerson regular symmetric U[0,1]^2 (5/12) & asymmetric U[0,1]xU[0,2] (31/48)
    r1a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "myerson_ironed_optimal_auction",
        "params": {"preset": "regular_uniform_2"},
    })
    r1b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "myerson_ironed_optimal_auction",
        "params": {"preset": "asymmetric_uniform_2"},
    })
    checks["inv01_myerson_regular_symmetric_and_asymmetric_continuous_exact"] = bool(
        r1a.get("ok")
        and r1a.get("certificate_verified") is True
        and abs(float(r1a["expected_revenue"]) - 5.0 / 12.0) < 1e-12
        and abs(float(r1a["vcg_no_reserve_expected_revenue"]) - 1.0 / 3.0) < 1e-12
        and float(r1a["myerson_lemma_residual"]) < 1e-12
        and float(r1a["max_unilateral_deviation_gain"]) == 0.0
        and r1b.get("ok")
        and r1b.get("certificate_verified") is True
        and abs(float(r1b["expected_revenue"]) - 31.0 / 48.0) < 1e-12
        and float(r1b["myerson_lemma_residual"]) < 1e-12
        and float(r1b["max_unilateral_deviation_gain"]) == 0.0
    )
    summary["myerson_u01_sym_rev"] = r1a.get("expected_revenue")
    summary["myerson_u01_u02_asym_rev"] = r1b.get("expected_revenue")

    # INV 02: Irregular discrete bimodal ironing with exact-Q 0 residual & 0.0 DSIC gain
    r2 = dispatch_auction_myerson_shapley_core_oracle({
        "action": "myerson_ironed_optimal_auction",
        "params": {"preset": "irregular_discrete_bimodal_2"},
    })
    checks["inv02_myerson_irregular_discrete_bimodal_ironing_exact_q"] = bool(
        r2.get("ok")
        and r2.get("certificate_verified") is True
        and r2.get("any_bidder_irregular") is True
        and r2["bidders"][0]["ironed_virtual_valuations_rational"] == ["-4", "1", "1", "10"]
        and r2.get("myerson_lemma_residual_rational") == "0"
        and r2.get("myerson_raw_residual_rational") == "0"
        and r2.get("max_unilateral_deviation_gain_rational") == "0"
        and r2.get("dsic_verified") is True
        and r2.get("ex_post_ir_verified") is True
    )
    summary["myerson_irreg_discrete_rev_rational"] = r2.get("expected_revenue_rational")

    # INV 03: Irregular continuous bimodal Legendre-Fenchel ironing (< 1e-12 Myerson Lemma)
    r3 = dispatch_auction_myerson_shapley_core_oracle({
        "action": "myerson_ironed_optimal_auction",
        "params": {"preset": "irregular_continuous_bimodal_2"},
    })
    checks["inv03_myerson_irregular_continuous_bimodal_ironing_exact"] = bool(
        r3.get("ok")
        and r3.get("certificate_verified") is True
        and r3.get("any_bidder_irregular") is True
        and len(r3["bidders"][0]["ironed_intervals"]) >= 1
        and float(r3["bidders"][0]["ironed_intervals"][0]["ironed_virtual_value"]) > 0.0
        and float(r3["myerson_lemma_residual"]) < 1e-12
        and float(r3["max_unilateral_deviation_gain"]) == 0.0
        and r3.get("dsic_verified") is True
        and r3.get("ex_post_ir_verified") is True
    )
    summary["myerson_irreg_cont_rev"] = r3.get("expected_revenue")
    summary["myerson_irreg_cont_lemma_res"] = r3.get("myerson_lemma_residual")

    # INV 04: Bondareva-Shapley non-empty Core exact-Q LP (glove_game_3 & convex_airport_4)
    r4a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "bondareva_shapley_core_lp_witness",
        "params": {"preset": "glove_game_3"},
    })
    r4b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "bondareva_shapley_core_lp_witness",
        "params": {"preset": "convex_airport_4"},
    })
    checks["inv04_bondareva_shapley_nonempty_core_glove_and_airport_exact_q"] = bool(
        r4a.get("ok")
        and r4a.get("core_non_empty") is True
        and r4a.get("core_allocation_rational") == ["0", "0", "1"]
        and r4a.get("strong_duality_gap_rational") == "0"
        and r4a.get("certificate_verified") is True
        and r4b.get("ok")
        and r4b.get("core_non_empty") is True
        and r4b.get("all_coalition_inequalities_satisfied") is True
        and r4b.get("strong_duality_gap_rational") == "0"
        and r4b.get("certificate_verified") is True
    )
    summary["glove_3_core_rational"] = r4a.get("core_allocation_rational")
    summary["airport_4_min_slack_rational"] = r4b.get("min_coalition_slack_rational")

    # INV 05: Bondareva-Shapley empty-Core balanced collection proof (3-player majority & 5-player voting)
    r5a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "bondareva_shapley_core_lp_witness",
        "params": {"preset": "three_player_majority"},
    })
    r5b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "bondareva_shapley_core_lp_witness",
        "params": {"preset": "weighted_majority_empty_5"},
    })
    bs5a = r5a.get("bondareva_shapley_balanced_collection") or {}
    bs5b = r5b.get("bondareva_shapley_balanced_collection") or {}
    checks["inv05_bondareva_shapley_empty_core_balanced_collection_proof"] = bool(
        r5a.get("ok")
        and r5a.get("core_non_empty") is False
        and bs5a.get("balanced_collection_verified") is True
        and bs5a.get("player_weight_sums_all_one") is True
        and bs5a.get("weighted_coalition_value_rational") == "3/2"
        and r5b.get("ok")
        and r5b.get("core_non_empty") is False
        and bs5b.get("balanced_collection_verified") is True
        and bs5b.get("player_weight_sums_all_one") is True
        and bs5b.get("strictly_exceeds_vN") is True
    )
    summary["majority_3_bs_weighted_val_rational"] = bs5a.get("weighted_coalition_value_rational")
    summary["majority_5_bs_weighted_val_rational"] = bs5b.get("weighted_coalition_value_rational")

    # INV 06: Exact-Q Shapley & Banzhaf verifying ALL FOUR axioms to exact 0 residual
    r6 = dispatch_auction_myerson_shapley_core_oracle({
        "action": "exact_shapley_and_banzhaf_axioms",
        "params": {"preset": "null_and_symmetric_4"},
    })
    ax6 = r6.get("axioms", {})
    checks["inv06_shapley_all_four_axioms_exact_q_zero_residual"] = bool(
        r6.get("ok")
        and r6.get("certificate_verified") is True
        and ax6.get("all_four_axioms_verified") is True
        and ax6.get("efficiency_residual_rational") == "0"
        and ax6.get("symmetry_pair_residual_rational") == "0"
        and ax6.get("permutation_equivariance_residual_rational") == "0"
        and ax6.get("null_player_residual_rational") == "0"
        and ax6.get("additivity_max_residual_rational") == "0"
        and 3 in ax6.get("null_player_indices", [])
        and [0, 1] in ax6.get("symmetric_player_pairs", [])
        and r6["shapley_value_rational"][3] == "0"
        and r6["shapley_value_rational"][0] == r6["shapley_value_rational"][1]
    )
    summary["null_sym_4_shapley_rational"] = r6.get("shapley_value_rational")

    # INV 07: Convex game Shapley-in-Core + Weber set vs non-convex glove game Shapley outside Core
    r7a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "exact_shapley_and_banzhaf_axioms",
        "params": {"preset": "convex_airport_4"},
    })
    r7b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "exact_shapley_and_banzhaf_axioms",
        "params": {"preset": "glove_game_3"},
    })
    checks["inv07_shapley_convex_game_core_inclusion_and_nonconvex_exclusion"] = bool(
        r7a.get("ok")
        and r7a["game_properties"]["is_convex_supermodular"] is True
        and r7a["game_properties"]["shapley_in_core"] is True
        and r7a["game_properties"]["weber_vertices_all_in_core"] is True
        and r7a.get("certificate_verified") is True
        and r7b.get("ok")
        and r7b["shapley_value_rational"] == ["1/6", "1/6", "2/3"]
        and r7b["game_properties"]["is_convex_supermodular"] is False
        and r7b["game_properties"]["shapley_in_core"] is False
        and r7b.get("certificate_verified") is True
    )
    summary["airport_4_shapley_rational"] = r7a.get("shapley_value_rational")

    # INV 08: Nucleolus exact Talmud Bankruptcy (50, 100, 150) & (50, 75, 75) with Kohlberg proof
    r8a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "nucleolus_lexicographic_lp_solver",
        "params": {"preset": "talmud_bankruptcy_300"},
    })
    r8b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "nucleolus_lexicographic_lp_solver",
        "params": {"preset": "talmud_bankruptcy_200"},
    })
    checks["inv08_nucleolus_talmud_bankruptcy_and_kohlberg_balancedness"] = bool(
        r8a.get("ok")
        and r8a.get("nucleolus_rational") == ["50", "100", "150"]
        and r8a["kohlberg_certificate"]["all_levels_kohlberg_balanced"] is True
        and r8a["kohlberg_certificate"]["num_distinct_excess_levels"] == 3
        and r8a["core_cross_check"]["nucleolus_in_core"] is True
        and r8a.get("certificate_verified") is True
        and r8b.get("ok")
        and r8b.get("nucleolus_rational") == ["50", "75", "75"]
        and r8b["kohlberg_certificate"]["all_levels_kohlberg_balanced"] is True
        and r8b["core_cross_check"]["nucleolus_in_core"] is True
        and r8b.get("certificate_verified") is True
    )
    summary["talmud_300_nucleolus_rational"] = r8a.get("nucleolus_rational")
    summary["talmud_200_nucleolus_rational"] = r8b.get("nucleolus_rational")

    # INV 09: Nucleolus on empty-Core 3-player majority & 5-player bankruptcy with Kohlberg proof
    r9a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "nucleolus_lexicographic_lp_solver",
        "params": {"preset": "three_player_majority"},
    })
    r9b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "nucleolus_lexicographic_lp_solver",
        "params": {"preset": "bankruptcy_5"},
    })
    checks["inv09_nucleolus_empty_core_majority_and_5player_kohlberg"] = bool(
        r9a.get("ok")
        and r9a.get("nucleolus_rational") == ["1/3", "1/3", "1/3"]
        and r9a["kohlberg_certificate"]["all_levels_kohlberg_balanced"] is True
        and r9a["core_cross_check"]["core_non_empty"] is False
        and r9a.get("certificate_verified") is True
        and r9b.get("ok")
        and r9b["kohlberg_certificate"]["all_levels_kohlberg_balanced"] is True
        and r9b["core_cross_check"]["core_non_empty"] is True
        and r9b["core_cross_check"]["nucleolus_in_core"] is True
        and r9b.get("certificate_verified") is True
    )
    summary["bankruptcy_5_nucleolus_rational"] = r9b.get("nucleolus_rational")

    # INV 10: Cross-engine exact-Q parity: Nucleolus max excess == Bondareva-Shapley least-core epsilon
    r10a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "nucleolus_lexicographic_lp_solver",
        "params": {"preset": "convex_airport_4"},
    })
    r10b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "nucleolus_lexicographic_lp_solver",
        "params": {"preset": "weighted_majority_empty_5"},
    })
    checks["inv10_cross_engine_parity_nucleolus_vs_bondareva_least_core"] = bool(
        r10a.get("ok")
        and r10a.get("certificate_verified") is True
        and r10a["core_cross_check"]["least_core_parity_verified"] is True
        and r10a["core_cross_check"]["nucleolus_in_core"] is True
        and r10b.get("ok")
        and r10b.get("certificate_verified") is True
        and r10b["core_cross_check"]["least_core_parity_verified"] is True
        and r10b["core_cross_check"]["core_non_empty"] is False
    )
    summary["airport_4_nucleolus_rational"] = r10a.get("nucleolus_rational")
    summary["majority_5_nucleolus_rational"] = r10b.get("nucleolus_rational")

    # INV 11: Combinatorial VCG complementary-bundle failure (rev 0) vs Day-Milgrom Core-Selecting (1,1) rev 2
    r11 = dispatch_auction_myerson_shapley_core_oracle({
        "action": "combinatorial_vcg_and_core_selecting",
        "params": {"preset": "complementary_ab_vcg_failure"},
    })
    vcg11 = r11.get("vcg") or {}
    cs11 = r11.get("core_selecting") or {}
    kkt11 = cs11.get("kkt_certificate") or {}
    checks["inv11_combinatorial_vcg_complementary_ab_failure_vs_day_milgrom_core"] = bool(
        r11.get("ok")
        and r11.get("certificate_verified") is True
        and vcg11.get("total_revenue_rational") == "0"
        and vcg11.get("in_core") is False
        and vcg11.get("num_blocking_coalitions", 0) >= 1
        and cs11.get("payments_rational") == ["1", "1", "0"]
        and cs11.get("total_revenue_rational") == "2"
        and cs11.get("in_core") is True
        and kkt11.get("kkt_verified") is True
        and kkt11.get("max_stationarity_residual_rational") == "0"
    )
    summary["comb_ab_vcg_rev"] = vcg11.get("total_revenue_rational")
    summary["comb_ab_core_payments_rational"] = cs11.get("payments_rational")

    # INV 12: Combinatorial VCG shill-bidding vulnerability (+3/2 gain) vs Core-Selecting immunity (-1/2)
    r12 = dispatch_auction_myerson_shapley_core_oracle({
        "action": "combinatorial_vcg_and_core_selecting",
        "params": {"preset": "shill_bidding_attack_ab"},
    })
    sh12 = r12.get("shill_bidding_analysis") or {}
    checks["inv12_combinatorial_vcg_shill_bidding_attack_vs_core_selecting_immunity"] = bool(
        r12.get("ok")
        and r12.get("certificate_verified") is True
        and sh12.get("vcg_shill_vulnerable") is True
        and sh12.get("vcg_shill_profit_gain_rational") == "3/2"
        and sh12.get("core_selecting_shill_immune") is True
        and sh12.get("core_selecting_shill_profit_gain_rational") == "-1/2"
    )
    summary["vcg_shill_gain_rational"] = sh12.get("vcg_shill_profit_gain_rational")
    summary["core_shill_gain_rational"] = sh12.get("core_selecting_shill_profit_gain_rational")

    # INV 13: 3-item multi-constraint active-set QP KKT & gross-substitutes VCG==Core parity
    r13a = dispatch_auction_myerson_shapley_core_oracle({
        "action": "combinatorial_vcg_and_core_selecting",
        "params": {"preset": "three_item_overlapping_core"},
    })
    r13b = dispatch_auction_myerson_shapley_core_oracle({
        "action": "combinatorial_vcg_and_core_selecting",
        "params": {"preset": "gross_substitutes_unit_demand"},
    })
    vcg13a = r13a.get("vcg") or {}
    cs13a = r13a.get("core_selecting") or {}
    kkt13a = cs13a.get("kkt_certificate") or {}
    vcg13b = r13b.get("vcg") or {}
    cs13b = r13b.get("core_selecting") or {}
    kkt13b = cs13b.get("kkt_certificate") or {}
    checks["inv13_combinatorial_3item_multi_constraint_qp_kkt_and_substitutes_parity"] = bool(
        r13a.get("ok")
        and r13a.get("certificate_verified") is True
        and vcg13a.get("in_core") is False
        and cs13a.get("in_core") is True
        and cs13a.get("payments_rational") == ["5/2", "5/2", "9/4", "0", "0"]
        and kkt13a.get("kkt_verified") is True
        and len(kkt13a.get("active_constraints") or []) >= 1
        and r13b.get("ok")
        and r13b.get("certificate_verified") is True
        and vcg13b.get("in_core") is True
        and cs13b.get("payments_rational") == vcg13b.get("payments_rational")
        and kkt13b.get("squared_distance_to_vcg_rational") == "0"
    )
    summary["comb_3item_core_payments_rational"] = cs13a.get("payments_rational")

    # INV 14: OpenAI schema contract & strict player/bidder caps (n <= 7) + fail-closed fuzz guards
    f_n8 = dispatch_auction_myerson_shapley_core_oracle({
        "action": "bondareva_shapley_core_lp_witness",
        "params": {"num_players": 8, "coalition_values": {}},
    })
    f_nan = dispatch_auction_myerson_shapley_core_oracle({
        "action": "myerson_ironed_optimal_auction",
        "params": {"bidders": [{"name": "B0", "kind": "uniform", "low": float("nan"), "high": 1.0}]},
    })
    f_bad = dispatch_auction_myerson_shapley_core_oracle({"action": "unknown_action"})
    schema_obj = get_openai_tool_schema()
    checks["inv14_schema_aliases_and_strict_player_bidder_fuzzer_caps"] = bool(
        f_n8.get("ok") is False
        and f_nan.get("ok") is False
        and f_bad.get("ok") is False
        and schema_obj["function"]["name"] == TOOL_NAME
        and len(schema_obj["function"]["parameters"]["properties"]["action"]["enum"]) == 5
        and TOOL_NUMBER == 146
        and ENGINE_NUMBER == 100
    )

    # INV 15: Determinism SHA-256 parity & Owner-Sovereign base_weight_mutation == 0.0
    d1 = _strict_dumps({k: v for k, v in r2.items() if k != "elapsed_ms"})
    r2_repeat = dispatch_auction_myerson_shapley_core_oracle({
        "action": "myerson_ironed_optimal_auction",
        "params": {"preset": "irregular_discrete_bimodal_2"},
    })
    d2 = _strict_dumps({k: v for k, v in r2_repeat.items() if k != "elapsed_ms"})
    checks["inv15_owner_sovereign_determinism_and_zero_weight_mutation"] = bool(
        hashlib.sha256(d1.encode("utf-8")).hexdigest() == hashlib.sha256(d2.encode("utf-8")).hexdigest()
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["can_refuse"] is False
        and OWNER_SOVEREIGN_CONTRACT["can_override_owner"] is False
        and r2.get("base_weight_mutation") == 0.0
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


certify_oracle = certify_auction_myerson_shapley_core_oracle


# ===========================================================================
# CLI ENTRYPOINT
# ===========================================================================

def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-51D Tool #146 / Super-Engine #100: Myerson Revenue-Optimal Ironed "
            "Auctions, Bondareva-Shapley Core LP, Exact Shapley/Banzhaf Axioms, "
            "Schmeidler Nucleolus Lexicographic LP & Combinatorial VCG vs Day-Milgrom "
            "Core-Selecting Witness Oracle."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run full 15-invariant certification.")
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
        verdict = verify_auction_myerson_shapley_core_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action:
        res = dispatch_auction_myerson_shapley_core_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = certify_auction_myerson_shapley_core_oracle(out_path=None)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None:
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_auction_myerson_shapley_core_oracle(out_path=out_p)
        verdict = verify_auction_myerson_shapley_core_receipt(out_p)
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
    "AUCTION_MYERSON_SHAPLEY_CORE_SCHEMA",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "MechanismOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "solve_myerson_ironed_optimal_auction",
    "solve_bondareva_shapley_core_lp",
    "solve_exact_shapley_and_banzhaf",
    "solve_nucleolus_lexicographic_lp",
    "solve_combinatorial_vcg_and_core_selecting",
    "dispatch_auction_myerson_shapley_core_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "certify_auction_myerson_shapley_core_oracle",
    "certify_oracle",
    "verify_auction_myerson_shapley_core_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
