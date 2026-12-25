#!/usr/bin/env python3
"""Wave-48D — Tool #132 / Engine #86: Primal-Dual Semidefinite Programming (SDP),
SOCP & Convex QP Interior-Point KKT Duality Witness Oracle.

Pure Python stdlib + NumPy ONLY (ZERO eval/exec/compile/pickle/marshal/yaml/__import__,
ZERO subprocess, strict `allow_nan=False` finite JSON, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Core Mathematical Subsystems (5 Deep Deterministic Actions):
  1. `sdp_primal_dual_mehrotra`:
     Full Primal-Dual Path-Following Interior-Point SDP solver (HRVW/KSH/M [HKM]
     and Nesterov-Todd [NT] directions with symmetrized Schur complement &
     Mehrotra predictor-corrector step lengths) solving:
       (P) min <C, X>  s.t.  <A_i, X> = b_i (i=1..m), X >= 0
       (D) max b^T y   s.t.  sum_i y_i A_i + S = C,   S >= 0
     Independently audits primal feasibility ||A(X) - b||_inf < 1e-8,
     dual feasibility ||A*(y) + S - C||_F < 1e-8, PSD eigenvalues
     lambda_min(X) >= -1e-10, lambda_min(S) >= -1e-10, and zero-gap strong
     duality |<C, X> - b^T y| < 1e-8.

  2. `maxcut_goemans_williamson_sdp`:
     Exact Goemans-Williamson Max-Cut SDP relaxation:
       max (1/4) <L, X>  s.t.  diag(X) = 1, X >= 0
     with rigorous dual upper-bound certificate sum(gamma_i) >= OPT_MaxCut,
     exact analytical GW expectation, deterministic seeded hyperplane rounding
     proving cut >= 0.87856 * SDP, and exact brute-force Max-Cut audit for
     n <= 14 (including C_5 pentagon exact 5(5+sqrt(5))/8 vs cut 4 and Petersen
     graph exact 12.5 vs cut 12).

  3. `lovasz_theta_sandwich_cert`:
     Exact Lovasz theta(G) SDP solving:
       max <J, X>  s.t.  tr(X) = 1, X_ij = 0 for {i,j} in E(G), X >= 0
     with dual minimum-eigenvalue certificate and constructive Lovasz Sandwich
     Theorem verification alpha(G) <= theta(G) <= chi_bar(G) (exact independent
     set witness and exact clique-cover witness for n <= 16; verifies
     theta(C_5) == sqrt(5) to < 1e-8 and theta(Petersen) == 4.0 to < 1e-8).

  4. `convex_qp_active_set_kkt_witness`:
     Exact equality + inequality convex QP solver:
       min 0.5 x^T H x + g^T x  s.t.  A x <= b, A_eq x = b_eq
     with fail-closed symmetry & PSD audit on H, Phase-I feasibility / Farkas
     infeasibility certificate, Primal Active-Set (Nocedal & Wright Alg 16.3
     with Bland anti-cycling & full-rank QR working set) + Primal-Dual Mehrotra
     QP IPM fallback/polish, emitting full KKT witness (x*, lambda*, nu*)
     verified to < 1e-10 stationarity, complementary slackness, primal/dual
     feasibility, and Dorn strong duality.

  5. `socp_robust_ellipsoidal_cert`:
     Second-Order Cone Program (SOCP) solver via BOTH Euclidean Jordan-algebra
     Nesterov-Todd Mehrotra interior-point method AND arrowhead epigraph SDP
     embedding, supporting:
       - `general_socp`: min c^T x s.t. ||A_k x + b_k||_2 <= d_k^T x + gamma_k, G x = h
       - `min_enclosing_ball`: min r s.t. ||c - p_i||_2 <= r with exact dual norm
         simplex certificate and Welzl/circumsphere cross-verification
       - `robust_least_squares`: min ||A x - b||_2 + rho ||F x||_2 with exact
         dual norm certificate (||z_1||_2 <= 1, ||z_2||_2 <= rho, A^T z_1 + F^T z_2 = 0)
         and explicit worst-case perturbation Delta_A* attainment proof.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "semidefinite_interior_point_kkt_duality_witness_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-48D"
TOOL_NUMBER = 132
ENGINE_NUMBER = 86
SUPER_ENGINE_NUMBER = 86
ENGINE_ID = "engine_86"
SCHEMA_VERSION = "exocore.semidefinite_kkt_duality.v1"
RECEIPT_SCHEMA_VERSION = "exocore.semidefinite_kkt_duality_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "semidefinite_kkt_duality_cert.json"
DEFAULT_SEED = 20264886

# Exact Goemans-Williamson (1995) approximation constant:
# alpha_GW = min_{-1 <= t < 1} (2 / pi) * arccos(t) / (1 - t)
GOEMANS_WILLIAMSON_ALPHA = 0.8785672057848516
GOEMANS_WILLIAMSON_CERT_FLOOR = 0.87856

# Fail-closed fuzzer-safe resource caps (enforced BEFORE allocation)
MAX_SDP_N = 32
MAX_SDP_M = 128
MAX_SDP_ITERS = 150
MAX_MAXCUT_N = 28
MAX_GW_ROUNDS = 512
MAX_EXACT_MAXCUT_N = 14
MAX_LOVASZ_N = 20
MAX_LOVASZ_EDGES = 120
MAX_EXACT_SANDWICH_N = 16
MAX_QP_N = 64
MAX_QP_M_INEQ = 128
MAX_QP_M_EQ = 64
MAX_QP_ITERS = 400
MAX_SOCP_N = 48
MAX_SOCP_CONES = 64
MAX_SOCP_CONE_DIM = 48
MAX_SOCP_M_EQ = 32
MAX_SOCP_ITERS = 150
MAX_SOCP_SDP_EMBED_DIM = 32
MAX_JSON_ARG_BYTES = 262_144
MAX_NESTING_DEPTH = 16
MAX_STRING_LEN = 256
MAX_ERROR_CHARS = 512

# Numerical tolerances
DEFAULT_SDP_TOL = 1e-10
SDP_VERIFY_TOL = 1e-8
SDP_EIG_VERIFY_TOL = 1e-10
DEFAULT_QP_TOL = 1e-12
QP_VERIFY_TOL = 1e-10
DEFAULT_SOCP_TOL = 1e-12
SOCP_VERIFY_TOL = 1e-8
SYMMETRY_TOL = 1e-9
PSD_AUDIT_TOL = 1e-9

VALID_ACTIONS: tuple[str, ...] = (
    "sdp_primal_dual_mehrotra",
    "maxcut_goemans_williamson_sdp",
    "lovasz_theta_sandwich_cert",
    "convex_qp_active_set_kkt_witness",
    "socp_robust_ellipsoidal_cert",
    "certify_semidefinite_kkt_duality_suite",
)
SUPPORTED_ACTIONS = VALID_ACTIONS

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "dynamic_code_exec_disabled": True,
    "hard_override_triggered": False,
    "hard_overrides_disabled": True,
    "network_io_disabled": True,
    "owner_sovereign_mode": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class SemidefiniteKktDualityError(ValueError):
    """Structured fail-closed domain validation error with machine-readable code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the Owner-Sovereign zero-mutation contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    """Verify every Owner-Sovereign invariant holds without mutation."""
    if not isinstance(contract, Mapping):
        return False
    return (
        contract.get("base_weight_mutation") == 0.0
        and contract.get("owner_sovereign_mode") is True
        and contract.get("hard_overrides_disabled") is True
        and contract.get("hard_override_triggered") is False
        and contract.get("can_override_owner") is False
        and contract.get("can_refuse") is False
        and contract.get("dynamic_code_exec_disabled") is True
        and contract.get("network_io_disabled") is True
        and contract.get("strict_finite_json") is True
    )


# ---------------------------------------------------------------------------
# Strict Finite JSON, Sanitization, Input Validation & Cryptographic Sealing
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k not in ("sha256", "receipt_sha256")}
    raw = _strict_dumps(body).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to native JSON types while rejecting non-finite numbers."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise SemidefiniteKktDualityError(
                f"Non-finite floating-point value encountered: {val!r}",
                code="NON_FINITE_OUTPUT",
            )
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise SemidefiniteKktDualityError(
                    f"JSON object keys must be strings, got {type(k).__name__}.",
                    code="INVALID_KEY_TYPE",
                )
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise SemidefiniteKktDualityError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="UNSERIALIZABLE_OUTPUT",
    )


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    msg = str(message)[:MAX_ERROR_CHARS]
    resp: dict[str, Any] = {
        "ok": False,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "action": action,
        "error_code": code,
        "error": msg,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return resp


def _validate_input_tree(obj: Any, *, depth: int = 0) -> None:
    """Fail-closed deep validation: bounded depth, finite numbers, bounded strings."""
    if depth > MAX_NESTING_DEPTH:
        raise SemidefiniteKktDualityError(
            f"Input nesting exceeds MAX_NESTING_DEPTH ({MAX_NESTING_DEPTH}).",
            code="MAX_DEPTH_EXCEEDED",
        )
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) > (1 << 63):
            raise SemidefiniteKktDualityError("Integer magnitude out of safe bounds.", code="NUMERIC_OVERFLOW")
        return
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise SemidefiniteKktDualityError(
                f"Non-finite numeric value {v!r} is forbidden.",
                code="NON_FINITE_INPUT",
            )
        if abs(v) > 1e12:
            raise SemidefiniteKktDualityError(
                "Floating-point magnitude exceeds safe bound 1e12.",
                code="NUMERIC_OVERFLOW",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise SemidefiniteKktDualityError(
                f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).",
                code="STRING_TOO_LONG",
            )
        return
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise SemidefiniteKktDualityError("Array exceeds maximum element count.", code="ARRAY_TOO_LARGE")
        if obj.dtype.kind in ("f", "c"):
            if not np.all(np.isfinite(obj)):
                raise SemidefiniteKktDualityError("Array contains non-finite values.", code="NON_FINITE_INPUT")
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > 4096:
            raise SemidefiniteKktDualityError("List length exceeds safe cap.", code="LIST_TOO_LARGE")
        for item in obj:
            _validate_input_tree(item, depth=depth + 1)
        return
    if isinstance(obj, Mapping):
        if len(obj) > 256:
            raise SemidefiniteKktDualityError("Mapping key count exceeds safe cap.", code="MAPPING_TOO_LARGE")
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > MAX_STRING_LEN:
                raise SemidefiniteKktDualityError("Invalid mapping key.", code="INVALID_KEY")
            _validate_input_tree(v, depth=depth + 1)
        return
    raise SemidefiniteKktDualityError(
        f"Unsupported input type: {type(obj).__name__}.",
        code="UNSUPPORTED_TYPE",
    )


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise SemidefiniteKktDualityError(
            f"Unexpected parameter keys for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise SemidefiniteKktDualityError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if iv < lo or iv > hi:
        raise SemidefiniteKktDualityError(
            f"Parameter '{name}'={iv} out of allowed range [{lo}, {hi}].",
            code="RANGE_ERROR",
        )
    return iv


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise SemidefiniteKktDualityError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise SemidefiniteKktDualityError(
            f"Parameter '{name}'={fv} out of allowed range [{lo}, {hi}].",
            code="RANGE_ERROR",
        )
    return fv


def _parse_vector(raw: Any, name: str, *, max_len: int, allow_empty: bool = False) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise SemidefiniteKktDualityError(f"'{name}' must be a 1D vector.", code="SHAPE_ERROR")
        if raw.dtype == bool:
            raise SemidefiniteKktDualityError(f"'{name}' cannot contain booleans.", code="INVALID_TYPE")
        if raw.size > max_len:
            raise SemidefiniteKktDualityError(
                f"'{name}' length {raw.size} exceeds cap {max_len}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if raw.size == 0 and not allow_empty:
            raise SemidefiniteKktDualityError(f"'{name}' must be non-empty.", code="EMPTY_INPUT")
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise SemidefiniteKktDualityError(f"'{name}' contains non-finite values.", code="NON_FINITE_INPUT")
        return arr
    if not isinstance(raw, (list, tuple)):
        raise SemidefiniteKktDualityError(f"'{name}' must be a list of numbers.", code="INVALID_TYPE")
    if len(raw) > max_len:
        raise SemidefiniteKktDualityError(
            f"'{name}' length {len(raw)} exceeds cap {max_len}.",
            code="DIMENSION_CAP_EXCEEDED",
        )
    if len(raw) == 0:
        if not allow_empty:
            raise SemidefiniteKktDualityError(f"'{name}' must be non-empty.", code="EMPTY_INPUT")
        return np.zeros(0, dtype=np.float64)
    vals: list[float] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise SemidefiniteKktDualityError(
                f"'{name}' entries must be finite numbers (not bool/str/None).",
                code="INVALID_TYPE",
            )
        fx = float(x)
        if not math.isfinite(fx):
            raise SemidefiniteKktDualityError(f"'{name}' contains non-finite value.", code="NON_FINITE_INPUT")
        vals.append(fx)
    return np.asarray(vals, dtype=np.float64)


def _parse_matrix(
    raw: Any,
    name: str,
    *,
    max_rows: int,
    max_cols: int,
    allow_empty_rows: bool = False,
    expected_cols: int | None = None,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2:
            raise SemidefiniteKktDualityError(f"'{name}' must be a 2D matrix.", code="SHAPE_ERROR")
        if raw.dtype == bool:
            raise SemidefiniteKktDualityError(f"'{name}' cannot contain booleans.", code="INVALID_TYPE")
        r, c = raw.shape
        if r > max_rows or c > max_cols:
            raise SemidefiniteKktDualityError(
                f"'{name}' shape ({r}, {c}) exceeds cap ({max_rows}, {max_cols}).",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if r == 0 and not allow_empty_rows:
            raise SemidefiniteKktDualityError(f"'{name}' must have at least 1 row.", code="EMPTY_INPUT")
        if expected_cols is not None and c != expected_cols:
            raise SemidefiniteKktDualityError(
                f"'{name}' expected {expected_cols} columns, got {c}.",
                code="SHAPE_ERROR",
            )
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise SemidefiniteKktDualityError(f"'{name}' contains non-finite values.", code="NON_FINITE_INPUT")
        return arr
    if not isinstance(raw, (list, tuple)):
        raise SemidefiniteKktDualityError(f"'{name}' must be a 2D list of numbers.", code="INVALID_TYPE")
    if len(raw) > max_rows:
        raise SemidefiniteKktDualityError(
            f"'{name}' row count {len(raw)} exceeds cap {max_rows}.",
            code="DIMENSION_CAP_EXCEEDED",
        )
    if len(raw) == 0:
        if not allow_empty_rows:
            raise SemidefiniteKktDualityError(f"'{name}' must be non-empty.", code="EMPTY_INPUT")
        ncols = 0 if expected_cols is None else expected_cols
        return np.zeros((0, ncols), dtype=np.float64)
    rows: list[list[float]] = []
    ncols_seen: int | None = expected_cols
    for idx, row in enumerate(raw):
        if not isinstance(row, (list, tuple)):
            raise SemidefiniteKktDualityError(f"'{name}' row {idx} must be a list.", code="SHAPE_ERROR")
        if len(row) > max_cols:
            raise SemidefiniteKktDualityError(
                f"'{name}' column count {len(row)} exceeds cap {max_cols}.",
                code="DIMENSION_CAP_EXCEEDED",
            )
        if ncols_seen is None:
            if len(row) == 0:
                raise SemidefiniteKktDualityError(f"'{name}' rows must be non-empty.", code="EMPTY_INPUT")
            ncols_seen = len(row)
        elif len(row) != ncols_seen:
            raise SemidefiniteKktDualityError(
                f"'{name}' ragged matrix at row {idx}: expected {ncols_seen} cols, got {len(row)}.",
                code="SHAPE_ERROR",
            )
        parsed_row: list[float] = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
                raise SemidefiniteKktDualityError(
                    f"'{name}' entries must be finite numbers.",
                    code="INVALID_TYPE",
                )
            fx = float(x)
            if not math.isfinite(fx):
                raise SemidefiniteKktDualityError(f"'{name}' contains non-finite value.", code="NON_FINITE_INPUT")
            parsed_row.append(fx)
        rows.append(parsed_row)
    return np.asarray(rows, dtype=np.float64)


def _parse_symmetric_matrix(
    raw: Any,
    name: str,
    *,
    max_dim: int,
    expected_dim: int | None = None,
    sym_tol: float = SYMMETRY_TOL,
) -> np.ndarray:
    mat = _parse_matrix(raw, name, max_rows=max_dim, max_cols=max_dim)
    r, c = mat.shape
    if r != c:
        raise SemidefiniteKktDualityError(
            f"'{name}' must be square, got shape ({r}, {c}).",
            code="NON_SQUARE_MATRIX",
        )
    if expected_dim is not None and r != expected_dim:
        raise SemidefiniteKktDualityError(
            f"'{name}' expected shape ({expected_dim}, {expected_dim}), got ({r}, {c}).",
            code="SHAPE_ERROR",
        )
    asym = float(np.max(np.abs(mat - mat.T))) if r > 0 else 0.0
    if asym > sym_tol * max(1.0, float(np.max(np.abs(mat)))):
        raise SemidefiniteKktDualityError(
            f"'{name}' is not symmetric (max |M - M^T| = {asym:.3e} > {sym_tol:.1e}).",
            code="NON_SYMMETRIC_MATRIX",
        )
    return 0.5 * (mat + mat.T)


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    if raw_path is None or raw_path == "":
        return None
    if not isinstance(raw_path, str):
        raise SemidefiniteKktDualityError("out_path must be a string.", code="INVALID_PATH")
    if "\x00" in raw_path or ".." in Path(raw_path).parts:
        raise SemidefiniteKktDualityError("Unsafe path traversal rejected.", code="UNSAFE_PATH")
    p = Path(raw_path)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    if resolved != lab_resolved and lab_resolved not in resolved.parents:
        raise SemidefiniteKktDualityError(
            f"out_path must stay inside lab root {lab_resolved}.",
            code="PATH_OUTSIDE_LAB",
        )
    return resolved


# ---------------------------------------------------------------------------
# Low-Level Linear Algebra Helpers (Pure NumPy)
# ---------------------------------------------------------------------------


def _sym(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _svec(M: np.ndarray) -> np.ndarray:
    """Isometric symmetric vectorization: <U, V> = svec(U)^T svec(V)."""
    n = M.shape[0]
    iu, ju = np.triu_indices(n)
    v = M[iu, ju].copy()
    mask = iu != ju
    v[mask] *= math.sqrt(2.0)
    return v


def _smat(v: np.ndarray, n: int) -> np.ndarray:
    """Inverse of isometric symmetric vectorization _svec."""
    M = np.zeros((n, n), dtype=np.float64)
    iu, ju = np.triu_indices(n)
    vals = v.copy()
    mask = iu != ju
    vals[mask] *= (1.0 / math.sqrt(2.0))
    M[iu, ju] = vals
    M[ju, iu] = vals
    return M


def _solve_triangular_safe(R: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve triangular system R x = rhs with SVD/lstsq fallback when nearly singular."""
    try:
        return np.linalg.solve(R, rhs)
    except np.linalg.LinAlgError:
        x, *_ = np.linalg.lstsq(R, rhs, rcond=1e-14)
        return x


def _cho_solve_spd(L: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve (L L^T) x = rhs via two triangular solves (pure NumPy)."""
    y = np.linalg.solve(L, rhs)
    return np.linalg.solve(L.T, y)


def _max_psd_step(L: np.ndarray, dM: np.ndarray) -> float:
    """Exact max step alpha in (0, 1] such that L L^T + alpha * dM >= 0."""
    # Solve L W = dM, then Z = W L^{-T} = L^{-1} dM L^{-T}
    W = np.linalg.solve(L, dM)
    Z = np.linalg.solve(L, W.T)
    Z = _sym(Z)
    lam_min = float(np.linalg.eigvalsh(Z)[0])
    if lam_min >= 0.0:
        return 1.0
    if lam_min < -1e-15:
        return min(1.0, -1.0 / lam_min)
    return 1.0


def _solve_symmetric_pd_with_refinement(
    M: np.ndarray,
    rhs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Factor & solve symmetric positive definite M x = rhs with fallback regularization.

    Returns (solution, L_or_None, reg_used).
    """
    m = M.shape[0]
    M_sym = _sym(M)
    diag_scale = max(1.0, float(np.max(np.abs(np.diag(M_sym))))) if m > 0 else 1.0
    for reg in (0.0, 1e-13, 1e-11, 1e-9, 1e-7):
        try:
            M_reg = M_sym if reg == 0.0 else M_sym + (reg * diag_scale) * np.eye(m, dtype=np.float64)
            L = np.linalg.cholesky(M_reg)
            x = _cho_solve_spd(L, rhs)
            if reg == 0.0:
                # 1 step of iterative refinement for full float64 precision
                res = rhs - M_sym @ x
                if float(np.max(np.abs(res))) > 0.0:
                    x = x + _cho_solve_spd(L, res)
            return x, L, reg
        except np.linalg.LinAlgError:
            continue
    x, *_ = np.linalg.lstsq(M_sym, rhs, rcond=1e-14)
    return x, None, -1.0


def _solve_kkt_saddle(
    H: np.ndarray,
    C_eq: np.ndarray,
    rhs_x: np.ndarray,
    rhs_eq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve symmetric KKT saddle system [[H, C^T], [C, 0]] [x; nu] = [rhs_x; rhs_eq]."""
    n = H.shape[0]
    m_eq = C_eq.shape[0]
    if m_eq == 0:
        x, _, _ = _solve_symmetric_pd_with_refinement(H, rhs_x)
        return x, np.zeros(0, dtype=np.float64)
    K = np.zeros((n + m_eq, n + m_eq), dtype=np.float64)
    K[:n, :n] = _sym(H)
    K[:n, n:] = C_eq.T
    K[n:, :n] = C_eq
    rhs = np.concatenate([rhs_x, rhs_eq])
    try:
        sol = np.linalg.solve(K, rhs)
        # 1 step of iterative refinement
        res = rhs - K @ sol
        if float(np.max(np.abs(res))) > 1e-15:
            sol = sol + np.linalg.solve(K, res)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(K, rhs, rcond=1e-14)
    return sol[:n], sol[n:]


# ---------------------------------------------------------------------------
# 1. Action 1: Full Primal-Dual Path-Following Interior-Point SDP Solver
#    (HRVW/KSH/M [HKM] & Nesterov-Todd [NT] + Mehrotra Predictor-Corrector)
# ---------------------------------------------------------------------------


def verify_sdp_kkt_witness(
    C: np.ndarray,
    A_list: Sequence[np.ndarray],
    b: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    S: np.ndarray,
    *,
    tol: float = SDP_VERIFY_TOL,
    eig_tol: float = SDP_EIG_VERIFY_TOL,
) -> dict[str, Any]:
    """Independently audit all 5 SDP KKT & strong-duality invariants from raw inputs."""
    C_sym = _sym(C)
    X_sym = _sym(X)
    S_sym = _sym(S)
    m = len(A_list)

    if m > 0:
        A_arr = np.asarray(A_list, dtype=np.float64)
        primal_Ax = np.einsum("mab,ab->m", A_arr, X_sym)
        primal_residual = primal_Ax - b
        primal_feas_inf = float(np.max(np.abs(primal_residual)))
        primal_feas_l2 = float(np.linalg.norm(primal_residual))
        A_star_y = np.tensordot(y, A_arr, axes=(0, 0))
    else:
        primal_feas_inf = 0.0
        primal_feas_l2 = 0.0
        A_star_y = np.zeros_like(C_sym)

    dual_res_mat = A_star_y + S_sym - C_sym
    dual_feas_fro = float(np.linalg.norm(dual_res_mat, ord="fro"))

    eigs_X = np.linalg.eigvalsh(X_sym)
    eigs_S = np.linalg.eigvalsh(S_sym)
    min_eig_X = float(eigs_X[0])
    min_eig_S = float(eigs_S[0])

    primal_obj = float(np.sum(C_sym * X_sym))
    dual_obj = float(np.dot(b, y)) if m > 0 else 0.0
    duality_gap = abs(primal_obj - dual_obj)
    rel_gap = duality_gap / max(1.0, abs(primal_obj), abs(dual_obj))

    trace_XS = float(np.sum(X_sym * S_sym))
    comp_fro = float(np.linalg.norm(_sym(X_sym @ S_sym), ord="fro"))

    primal_ok = primal_feas_inf < tol
    dual_ok = dual_feas_fro < tol
    psd_X_ok = min_eig_X >= -eig_tol
    psd_S_ok = min_eig_S >= -eig_tol
    gap_ok = duality_gap < tol
    kkt_verified = bool(primal_ok and dual_ok and psd_X_ok and psd_S_ok and gap_ok)

    return {
        "kkt_verified": kkt_verified,
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "duality_gap": duality_gap,
        "relative_duality_gap": rel_gap,
        "primal_feasibility_inf": primal_feas_inf,
        "primal_feasibility_l2": primal_feas_l2,
        "dual_feasibility_fro": dual_feas_fro,
        "min_eig_X": min_eig_X,
        "min_eig_S": min_eig_S,
        "trace_XS": trace_XS,
        "complementarity_sym_fro": comp_fro,
        "checks": {
            "primal_feasibility_ok": primal_ok,
            "dual_feasibility_ok": dual_ok,
            "psd_X_ok": psd_X_ok,
            "psd_S_ok": psd_S_ok,
            "zero_duality_gap_ok": gap_ok,
        },
        "tolerances": {
            "feasibility_and_gap_tol": tol,
            "psd_eig_tol": eig_tol,
        },
    }


def _sdp_ipm_core(
    C: np.ndarray,
    A_arr: np.ndarray,
    b: np.ndarray,
    *,
    direction: str = "hkm",
    tol: float = DEFAULT_SDP_TOL,
    max_iters: int = MAX_SDP_ITERS,
) -> dict[str, Any]:
    """Primal-Dual Mehrotra Predictor-Corrector IPM for standard-form SDP.

    Assumes A_arr has linearly independent symmetric constraint matrices (m >= 1).
    Supports:
      - direction="hkm": HRVW / KSH / M (Helmberg-Rendl-Vanderbei-Wolkowicz)
      - direction="nt":  Nesterov-Todd symmetric scaling
    """
    n = C.shape[0]
    m = A_arr.shape[0]
    C_sym = _sym(C)

    # Well-scaled strictly interior initial point (SDPT3 heuristic)
    A_norms = np.array([float(np.linalg.norm(A_arr[i], ord="fro")) for i in range(m)], dtype=np.float64)
    xi_terms = [(1.0 + abs(float(b[i]))) / (1.0 + A_norms[i]) for i in range(m)]
    xi = max(10.0, math.sqrt(n) * max(xi_terms))
    eta = max(10.0, (1.0 + float(np.linalg.norm(C_sym, ord="fro"))) / math.sqrt(n), float(np.max(A_norms)))

    X = xi * np.eye(n, dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)
    S = eta * np.eye(n, dtype=np.float64)

    status = "max_iters"
    history: list[dict[str, float]] = []
    iters_done = 0
    best_snapshot: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None

    for it in range(1, max_iters + 1):
        iters_done = it
        X = _sym(X)
        S = _sym(S)

        # Compute residuals
        Ax = np.einsum("mab,ab->m", A_arr, X)
        r_p = b - Ax
        A_star_y = np.tensordot(y, A_arr, axes=(0, 0))
        R_d = _sym(C_sym - S - A_star_y)

        p_inf = float(np.max(np.abs(r_p)))
        d_fro = float(np.linalg.norm(R_d, ord="fro"))
        p_obj = float(np.sum(C_sym * X))
        d_obj = float(np.dot(b, y))
        gap = abs(p_obj - d_obj)
        mu = float(np.sum(X * S)) / float(n)

        err_score = max(p_inf, d_fro, gap)
        if best_snapshot is None or err_score < best_snapshot[0]:
            best_snapshot = (err_score, X.copy(), y.copy(), S.copy())

        history.append({
            "iter": float(it),
            "primal_obj": p_obj,
            "dual_obj": d_obj,
            "gap": gap,
            "mu": mu,
            "p_inf": p_inf,
            "d_fro": d_fro,
        })

        if p_inf <= tol and d_fro <= tol and gap <= tol and mu <= max(tol, 1e-12):
            status = "optimal"
            break

        # Detect primal/dual infeasibility divergence rays
        norm_X = float(np.linalg.norm(X, ord="fro"))
        norm_y = float(np.linalg.norm(y))
        norm_S = float(np.linalg.norm(S, ord="fro"))
        if norm_y > 1e8 and d_obj > 1e6:
            y_hat = y / norm_y
            S_hat = S / norm_y
            ray_d = float(np.linalg.norm(np.tensordot(y_hat, A_arr, axes=(0, 0)) + S_hat, ord="fro"))
            if ray_d < 1e-5 and float(np.linalg.eigvalsh(S_hat)[0]) >= -1e-6:
                status = "primal_infeasible"
                break
        if norm_X > 1e8 and p_obj < -1e6:
            X_hat = X / norm_X
            ray_p = float(np.max(np.abs(np.einsum("mab,ab->m", A_arr, X_hat))))
            if ray_p < 1e-5 and float(np.linalg.eigvalsh(X_hat)[0]) >= -1e-6:
                status = "dual_infeasible_unbounded"
                break
        if norm_X > 1e13 or norm_S > 1e13 or norm_y > 1e13 or not math.isfinite(mu):
            status = "diverged"
            break

        # Cholesky factors of strictly PD iterates X, S
        try:
            L_X = np.linalg.cholesky(X)
            L_S = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            status = "numerical_boundary"
            break

        if direction == "nt":
            # --- Nesterov-Todd (NT) Direction via SVD of L_S^T L_X + thin QR Schur factor ---
            # (L_S^T L_X) = U diag(v) Q^T => L_X^T S L_X = Q diag(v^2) Q^T
            _, v_vec, Qt = np.linalg.svd(L_S.T @ L_X, full_matrices=True)
            v_vec = np.maximum(v_vec, 1e-16)
            Q = Qt.T
            d_eigs = v_vec * v_vec
            G = L_X @ (Q * (v_vec ** (-0.5))[None, :])
            # Scaled constraint matrices A_til_i = G^T A_i G
            GA = np.einsum("ab,mbc->mac", G.T, A_arr)
            A_til = np.einsum("mab,bc->mac", GA, G)
            A_til = 0.5 * (A_til + np.swapaxes(A_til, 1, 2))
            R_d_til = _sym(G.T @ R_d @ G)

            # Thin QR of A_til_svec^T: M = A_til_svec A_til_svec^T = R_R^T R_R (avoids squaring kappa!)
            A_til_svec = np.vstack([_svec(A_til[i]) for i in range(m)])
            Q_R, R_R = np.linalg.qr(A_til_svec.T, mode="reduced")
            w_rp = _solve_triangular_safe(R_R.T, r_p)

            # Predictor (affine scaling): K_aff = -V
            K_aff = -np.diag(v_vec)
            z0_aff = _svec(K_aff - R_d_til)
            u_aff = w_rp - Q_R.T @ z0_aff
            dy_aff = _solve_triangular_safe(R_R, u_aff)
            dS_aff = _sym(R_d - np.tensordot(dy_aff, A_arr, axes=(0, 0)))
            dS_til_aff = _sym(G.T @ dS_aff @ G)
            dX_til_aff = _smat(z0_aff + Q_R @ u_aff, n)
            dX_aff = _sym(G @ dX_til_aff @ G.T)

            alpha_p_aff = _max_psd_step(L_X, dX_aff)
            alpha_d_aff = _max_psd_step(L_S, dS_aff)
            mu_aff = float(np.sum((X + alpha_p_aff * dX_aff) * (S + alpha_d_aff * dS_aff))) / float(n)
            mu_ratio = max(0.0, min(1.0, mu_aff / max(mu, 1e-30)))
            exp_mehrotra = 3.0 if min(alpha_p_aff, alpha_d_aff) > 0.4 else 2.0
            sigma = min(0.9, mu_ratio ** exp_mehrotra)

            # Corrector (reusing thin QR factor Q_R, R_R!)
            R_nt = sigma * mu * np.eye(n, dtype=np.float64) - np.diag(d_eigs) - _sym(dX_til_aff @ dS_til_aff)
            K_corr = (2.0 * R_nt) / (v_vec[:, None] + v_vec[None, :])
            K_corr = _sym(K_corr)
            z0_corr = _svec(K_corr - R_d_til)
            u_corr = w_rp - Q_R.T @ z0_corr
            dy = _solve_triangular_safe(R_R, u_corr)
            dS = _sym(R_d - np.tensordot(dy, A_arr, axes=(0, 0)))
            dX_til = _smat(z0_corr + Q_R @ u_corr, n)
            dX = _sym(G @ dX_til @ G.T)
        else:
            # --- HRVW / KSH / M (HKM) Direction via thin QR of B_i = L_S^{-1} A_i L_X ---
            # M_ij = tr(A_i X A_j S^{-1}) = <B_i, B_j>, so B B^T = R_B^T R_B (avoids squaring kappa!)
            L_S_inv = np.linalg.solve(L_S, np.eye(n, dtype=np.float64))
            L_X_inv = np.linalg.solve(L_X, np.eye(n, dtype=np.float64))

            B_mats = np.einsum("ab,mbc,cd->mad", L_S_inv, A_arr, L_X)
            B_flat = B_mats.reshape(m, n * n)
            Q_B, R_B = np.linalg.qr(B_flat.T, mode="reduced")
            w_rp = _solve_triangular_safe(R_B.T, r_p)

            # Predictor (affine scaling) via orthogonal projection (I - Q_B Q_B^T):
            # rhs_aff = r_p + B_flat @ vec(L_S^T L_X + L_S^{-1} R_d L_X)
            F_base = L_S.T @ L_X + L_S_inv @ R_d @ L_X
            f_base_vec = F_base.reshape(n * n)
            q_f_base = Q_B.T @ f_base_vec
            u_aff = w_rp + q_f_base
            dy_aff = _solve_triangular_safe(R_B, u_aff)
            dS_aff = _sym(R_d - np.tensordot(dy_aff, A_arr, axes=(0, 0)))
            M_aff = (f_base_vec - Q_B @ u_aff).reshape(n, n)
            dX_aff = _sym(-(L_S_inv.T @ M_aff) @ L_X.T)

            alpha_p_aff = _max_psd_step(L_X, dX_aff)
            alpha_d_aff = _max_psd_step(L_S, dS_aff)
            mu_aff = float(np.sum((X + alpha_p_aff * dX_aff) * (S + alpha_d_aff * dS_aff))) / float(n)
            mu_ratio = max(0.0, min(1.0, mu_aff / max(mu, 1e-30)))
            exp_mehrotra = 3.0 if min(alpha_p_aff, alpha_d_aff) > 0.4 else 2.0
            sigma = min(0.9, mu_ratio ** exp_mehrotra)

            # Corrector (exact H_{S^{1/2}} Mehrotra symmetrization, reusing Q_B, R_B!)
            F_corr = (
                F_base
                - (sigma * mu) * (L_S_inv @ L_X_inv.T)
                + (L_S_inv @ dS_aff) @ (dX_aff @ L_X_inv.T)
            )
            f_corr_vec = F_corr.reshape(n * n)
            u_corr = w_rp + Q_B.T @ f_corr_vec
            dy = _solve_triangular_safe(R_B, u_corr)
            dS = _sym(R_d - np.tensordot(dy, A_arr, axes=(0, 0)))
            M_corr = (f_corr_vec - Q_B @ u_corr).reshape(n, n)
            dX = _sym(-(L_S_inv.T @ M_corr) @ L_X.T)

        # Mehrotra damped step lengths staying strictly inside S^n_{++}
        tau = min(0.99, max(0.95, 1.0 - 0.1 * min(1.0, max(p_inf, d_fro, mu) ** 0.2)))
        alpha_p = min(1.0, tau * _max_psd_step(L_X, dX))
        alpha_d = min(1.0, tau * _max_psd_step(L_S, dS))

        # Backtracking Cholesky safeguard against finite-precision boundary overshoot
        X_next = _sym(X + alpha_p * dX)
        for _ in range(12):
            try:
                np.linalg.cholesky(X_next)
                break
            except np.linalg.LinAlgError:
                alpha_p *= 0.7
                X_next = _sym(X + alpha_p * dX)
        else:
            status = "numerical_boundary"
            break

        S_next = _sym(S + alpha_d * dS)
        for _ in range(12):
            try:
                np.linalg.cholesky(S_next)
                break
            except np.linalg.LinAlgError:
                alpha_d *= 0.7
                S_next = _sym(S + alpha_d * dS)
        else:
            status = "numerical_boundary"
            break

        X = X_next
        y = y + alpha_d * dy
        S = S_next

        if alpha_p < 1e-12 and alpha_d < 1e-12:
            status = "step_stalled"
            break

    # Use best iterate if final step drifted slightly
    if best_snapshot is not None:
        final_p = float(np.max(np.abs(b - np.einsum("mab,ab->m", A_arr, X))))
        final_d = float(np.linalg.norm(C_sym - S - np.tensordot(y, A_arr, axes=(0, 0)), ord="fro"))
        final_g = abs(float(np.sum(C_sym * X)) - float(np.dot(b, y)))
        if best_snapshot[0] < max(final_p, final_d, final_g):
            _, X, y, S = best_snapshot

    return {
        "status": status,
        "X": _sym(X),
        "y": y,
        "S": _sym(S),
        "iterations": iters_done,
        "direction": direction,
        "history_tail": history[-5:],
    }


def solve_sdp_primal_dual(
    C: np.ndarray,
    A_list: Sequence[np.ndarray],
    b: np.ndarray,
    *,
    direction: str = "hkm",
    tol: float = DEFAULT_SDP_TOL,
    max_iters: int = MAX_SDP_ITERS,
) -> dict[str, Any]:
    """Solve standard-form SDP with full preprocessing, infeasibility detection & KKT audit."""
    C_sym = _sym(C)
    n = C_sym.shape[0]
    m = len(A_list)

    # Case 0: Unconstrained SDP (m == 0)
    if m == 0:
        eigs_C, vecs_C = np.linalg.eigh(C_sym)
        if float(eigs_C[0]) >= -SDP_EIG_VERIFY_TOL:
            X0 = np.zeros((n, n), dtype=np.float64)
            y0 = np.zeros(0, dtype=np.float64)
            S0 = C_sym.copy()
            kkt = verify_sdp_kkt_witness(C_sym, [], b, X0, y0, S0)
            return {
                "status": "optimal",
                "direction": direction,
                "iterations": 0,
                "X": X0,
                "y": y0,
                "S": S0,
                "kkt": kkt,
            }
        v = vecs_C[:, 0]
        return {
            "status": "dual_infeasible_unbounded",
            "direction": direction,
            "iterations": 0,
            "unbounded_ray_X": np.outer(v, v),
            "ray_objective": float(eigs_C[0]),
            "kkt": {"kkt_verified": False},
        }

    A_sym_list = [_sym(A) for A in A_list]

    # Quick definite-constraint infeasibility check: if A_i >= 0 and b_i < -tol (or -A_i >= 0 and b_i > tol)
    for i, Ai in enumerate(A_sym_list):
        eigs_i = np.linalg.eigvalsh(Ai)
        if float(eigs_i[0]) >= -1e-12 and float(b[i]) < -1e-10:
            y_cert = np.zeros(m, dtype=np.float64)
            y_cert[i] = -1.0
            return {
                "status": "primal_infeasible",
                "direction": direction,
                "iterations": 0,
                "infeasibility_certificate": {
                    "type": "psd_constraint_negative_rhs",
                    "constraint_index": i,
                    "min_eig_A_i": float(eigs_i[0]),
                    "b_i": float(b[i]),
                    "y_ray": y_cert.tolist(),
                    "S_ray": Ai.tolist(),
                    "b_dot_y": float(-b[i]),
                },
                "kkt": {"kkt_verified": False},
            }
        if float(eigs_i[-1]) <= 1e-12 and float(b[i]) > 1e-10:
            y_cert = np.zeros(m, dtype=np.float64)
            y_cert[i] = 1.0
            return {
                "status": "primal_infeasible",
                "direction": direction,
                "iterations": 0,
                "infeasibility_certificate": {
                    "type": "nsd_constraint_positive_rhs",
                    "constraint_index": i,
                    "max_eig_A_i": float(eigs_i[-1]),
                    "b_i": float(b[i]),
                    "y_ray": y_cert.tolist(),
                    "S_ray": (-Ai).tolist(),
                    "b_dot_y": float(b[i]),
                },
                "kkt": {"kkt_verified": False},
            }

    # Linear independence & consistency analysis via isometric svec SVD
    A_svec = np.vstack([_svec(Ai) for Ai in A_sym_list])
    U, svals, _ = np.linalg.svd(A_svec, full_matrices=True)
    s_tol = 1e-11 * max(1.0, float(svals[0])) if svals.size > 0 else 1e-11
    rank = int(np.sum(svals > s_tol))

    if rank < m:
        U_null = U[:, rank:]
        null_proj = U_null.T @ b
        if float(np.max(np.abs(null_proj))) > 1e-9 * (1.0 + float(np.max(np.abs(b)))):
            y_ray = U_null @ null_proj
            y_ray_norm = float(np.linalg.norm(y_ray))
            if y_ray_norm > 0.0:
                y_ray = y_ray / y_ray_norm
            A_star_ray = np.tensordot(y_ray, np.asarray(A_sym_list, dtype=np.float64), axes=(0, 0))
            return {
                "status": "primal_infeasible",
                "direction": direction,
                "iterations": 0,
                "infeasibility_certificate": {
                    "type": "linearly_inconsistent_equality_constraints",
                    "A_star_y_fro": float(np.linalg.norm(A_star_ray, ord="fro")),
                    "b_dot_y": float(np.dot(b, y_ray)),
                    "y_ray": y_ray.tolist(),
                },
                "kkt": {"kkt_verified": False},
            }
        # Consistent redundant constraints: orthogonal reduction U_r^T A, U_r^T b
        U_r = U[:, :rank]
        A_arr_full = np.asarray(A_sym_list, dtype=np.float64)
        A_red = np.tensordot(U_r.T, A_arr_full, axes=(1, 0))
        A_red = 0.5 * (A_red + np.swapaxes(A_red, 1, 2))
        b_red = U_r.T @ b
        core = _sdp_ipm_core(C_sym, A_red, b_red, direction=direction, tol=tol, max_iters=max_iters)
        y_full = U_r @ core["y"]
        X_sol = core["X"]
        S_sol = core["S"]
    else:
        A_arr = np.asarray(A_sym_list, dtype=np.float64)
        core = _sdp_ipm_core(C_sym, A_arr, b, direction=direction, tol=tol, max_iters=max_iters)
        X_sol = core["X"]
        y_full = core["y"]
        S_sol = core["S"]

    kkt = verify_sdp_kkt_witness(C_sym, A_sym_list, b, X_sol, y_full, S_sol)

    # If HKM stopped near boundary just shy of 1e-8 (e.g., degenerate S), try NT polish automatically
    # ONLY when direction == "auto"; keep explicit "hkm" pure!
    final_status = core["status"]
    if kkt["kkt_verified"]:
        final_status = "optimal"
    elif final_status not in ("primal_infeasible", "dual_infeasible_unbounded"):
        # Double-check whether iterate actually exhibits an infeasibility / unboundedness ray
        norm_y = float(np.linalg.norm(y_full))
        norm_X = float(np.linalg.norm(X_sol, ord="fro"))
        A_arr_chk = np.asarray(A_sym_list, dtype=np.float64)
        if norm_y > 1e5 and float(np.dot(b, y_full)) > 1e3:
            y_h = y_full / norm_y
            S_h = S_sol / norm_y
            if float(np.linalg.norm(np.tensordot(y_h, A_arr_chk, axes=(0, 0)) + S_h, ord="fro")) < 1e-4 and float(np.linalg.eigvalsh(S_h)[0]) >= -1e-5:
                final_status = "primal_infeasible"
        if norm_X > 1e5 and float(np.sum(C_sym * X_sol)) < -1e3:
            X_h = X_sol / norm_X
            if float(np.max(np.abs(np.einsum("mab,ab->m", A_arr_chk, X_h)))) < 1e-4 and float(np.linalg.eigvalsh(X_h)[0]) >= -1e-5:
                final_status = "dual_infeasible_unbounded"

    return {
        "status": final_status,
        "direction": direction,
        "iterations": core["iterations"],
        "constraint_rank": rank,
        "X": X_sol,
        "y": y_full,
        "S": S_sol,
        "kkt": kkt,
        "history_tail": core["history_tail"],
    }


def sdp_primal_dual_mehrotra_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Full Primal-Dual Path-Following Interior-Point SDP Solver."""
    _validate_allowed_keys(
        params,
        frozenset({"C", "A", "b", "direction", "tol", "max_iters"}),
        "sdp_primal_dual_mehrotra",
    )
    if "C" not in params or "A" not in params or "b" not in params:
        raise SemidefiniteKktDualityError(
            "sdp_primal_dual_mehrotra requires 'C', 'A', and 'b'.",
            code="MISSING_FIELDS",
        )
    C = _parse_symmetric_matrix(params["C"], "C", max_dim=MAX_SDP_N)
    n = C.shape[0]
    raw_A = params["A"]
    if not isinstance(raw_A, (list, tuple)):
        raise SemidefiniteKktDualityError("'A' must be a list of symmetric n x n matrices.", code="INVALID_TYPE")
    if len(raw_A) > MAX_SDP_M:
        raise SemidefiniteKktDualityError(
            f"Number of constraints {len(raw_A)} exceeds MAX_SDP_M ({MAX_SDP_M}).",
            code="DIMENSION_CAP_EXCEEDED",
        )
    A_list = [_parse_symmetric_matrix(Ai, f"A[{i}]", max_dim=MAX_SDP_N, expected_dim=n) for i, Ai in enumerate(raw_A)]
    b = _parse_vector(params["b"], "b", max_len=MAX_SDP_M, allow_empty=(len(A_list) == 0))
    if b.shape[0] != len(A_list):
        raise SemidefiniteKktDualityError(
            f"Length mismatch: len(A)={len(A_list)} != len(b)={b.shape[0]}.",
            code="SHAPE_ERROR",
        )

    direction = params.get("direction", "hkm")
    if not isinstance(direction, str) or direction.lower() not in ("hkm", "nt"):
        raise SemidefiniteKktDualityError("direction must be 'hkm' or 'nt'.", code="INVALID_OPTION")
    direction = direction.lower()
    tol = _assert_float_range(params.get("tol", DEFAULT_SDP_TOL), 1e-13, 1e-4, "tol")
    max_iters = _assert_int_range(params.get("max_iters", MAX_SDP_ITERS), 1, MAX_SDP_ITERS, "max_iters")

    t0 = time.perf_counter()
    sol = solve_sdp_primal_dual(C, A_list, b, direction=direction, tol=tol, max_iters=max_iters)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    out: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "sdp_primal_dual_mehrotra",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "n": n,
        "m": len(A_list),
        "direction": direction,
        "status": sol["status"],
        "iterations": sol["iterations"],
        "kkt_verified": bool(sol["kkt"].get("kkt_verified", False)),
        "kkt": sol["kkt"],
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if "X" in sol:
        out["X"] = sol["X"].tolist()
        out["y"] = sol["y"].tolist()
        out["S"] = sol["S"].tolist()
        out["primal_obj"] = sol["kkt"]["primal_obj"]
        out["dual_obj"] = sol["kkt"]["dual_obj"]
        out["duality_gap"] = sol["kkt"]["duality_gap"]
    if "infeasibility_certificate" in sol:
        out["infeasibility_certificate"] = sol["infeasibility_certificate"]
    if "unbounded_ray_X" in sol:
        out["unbounded_ray_X"] = sol["unbounded_ray_X"].tolist()
        out["ray_objective"] = sol["ray_objective"]
    return out


# ---------------------------------------------------------------------------
# Graph Preset Library & Parsing Helpers (for Actions 2 and 3)
# ---------------------------------------------------------------------------


def _build_preset_graph(name: str) -> tuple[int, list[tuple[int, int, float]]]:
    key = name.strip().lower()
    if key in ("c5", "pentagon", "cycle5"):
        return 5, [(i, (i + 1) % 5, 1.0) for i in range(5)]
    if key in ("c7", "heptagon", "cycle7"):
        return 7, [(i, (i + 1) % 7, 1.0) for i in range(7)]
    if key in ("petersen", "petersen_graph"):
        # Outer 5-cycle 0-1-2-3-4-0, inner star 5-7-9-6-8-5, spokes i-(i+5)
        edges: list[tuple[int, int, float]] = []
        for i in range(5):
            edges.append((i, (i + 1) % 5, 1.0))
            edges.append((i, i + 5, 1.0))
            edges.append((5 + i, 5 + ((i + 2) % 5), 1.0))
        return 10, edges
    if key in ("k4", "complete4"):
        return 4, [(i, j, 1.0) for i in range(4) for j in range(i + 1, 4)]
    if key in ("k5", "complete5"):
        return 5, [(i, j, 1.0) for i in range(5) for j in range(i + 1, 5)]
    if key in ("k33", "bipartite_k33"):
        return 6, [(i, 3 + j, 1.0) for i in range(3) for j in range(3)]
    if key in ("cube", "q3"):
        edges_q3: list[tuple[int, int, float]] = []
        for u in range(8):
            for bit in (1, 2, 4):
                v = u ^ bit
                if u < v:
                    edges_q3.append((u, v, 1.0))
        return 8, edges_q3
    raise SemidefiniteKktDualityError(
        f"Unknown graph preset {name!r}. Supported: C5, C7, petersen, K4, K5, K33, cube.",
        code="UNKNOWN_GRAPH_PRESET",
    )


def _parse_graph_input(
    params: Mapping[str, Any],
    *,
    max_n: int,
    allow_weights: bool,
) -> tuple[int, np.ndarray, list[tuple[int, int, float]]]:
    """Parse graph from 'preset', 'adjacency', or ('n', 'edges') into (n, W, canonical_edges)."""
    has_preset = "preset" in params and params["preset"] is not None
    has_adj = "adjacency" in params and params["adjacency"] is not None
    has_edges = "edges" in params and params["edges"] is not None

    if sum(int(x) for x in (has_preset, has_adj, has_edges)) != 1:
        raise SemidefiniteKktDualityError(
            "Provide exactly one graph representation: 'preset', 'adjacency', or 'edges' (with 'n').",
            code="INVALID_GRAPH_SPEC",
        )

    if has_preset:
        if not isinstance(params["preset"], str):
            raise SemidefiniteKktDualityError("'preset' must be a string.", code="INVALID_TYPE")
        n, edge_list = _build_preset_graph(params["preset"])
        if n > max_n:
            raise SemidefiniteKktDualityError(f"Graph preset n={n} exceeds cap {max_n}.", code="DIMENSION_CAP_EXCEEDED")
        W = np.zeros((n, n), dtype=np.float64)
        for u, v, w in edge_list:
            W[u, v] = w
            W[v, u] = w
        return n, W, sorted((min(u, v), max(u, v), float(w)) for u, v, w in edge_list)

    if has_adj:
        W = _parse_symmetric_matrix(params["adjacency"], "adjacency", max_dim=max_n)
        n = W.shape[0]
        if n < 2:
            raise SemidefiniteKktDualityError("Graph must have at least 2 vertices.", code="RANGE_ERROR")
        if float(np.max(np.abs(np.diag(W)))) > 1e-10:
            raise SemidefiniteKktDualityError("Graph adjacency matrix must have zero diagonal (no self-loops).", code="SELF_LOOP")
        if float(np.min(W)) < -1e-12:
            raise SemidefiniteKktDualityError("Graph edge weights must be non-negative.", code="NEGATIVE_WEIGHT")
        W = np.maximum(W, 0.0)
        np.fill_diagonal(W, 0.0)
        edges: list[tuple[int, int, float]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if W[i, j] > 0.0:
                    w_val = float(W[i, j]) if allow_weights else 1.0
                    W[i, j] = w_val
                    W[j, i] = w_val
                    edges.append((i, j, w_val))
        return n, W, edges

    # has_edges
    if "n" not in params:
        raise SemidefiniteKktDualityError("Field 'n' (vertex count) is required with 'edges'.", code="MISSING_FIELDS")
    n = _assert_int_range(params["n"], 2, max_n, "n")
    raw_edges = params["edges"]
    if not isinstance(raw_edges, (list, tuple)):
        raise SemidefiniteKktDualityError("'edges' must be a list of [u, v] or [u, v, w].", code="INVALID_TYPE")
    if len(raw_edges) > n * (n - 1):
        raise SemidefiniteKktDualityError("Too many edges.", code="DIMENSION_CAP_EXCEEDED")
    W = np.zeros((n, n), dtype=np.float64)
    seen: set[tuple[int, int]] = set()
    for idx, e in enumerate(raw_edges):
        if not isinstance(e, (list, tuple)) or len(e) not in (2, 3):
            raise SemidefiniteKktDualityError(f"Edge {idx} must be [u, v] or [u, v, w].", code="SHAPE_ERROR")
        u = _assert_int_range(e[0], 0, n - 1, f"edges[{idx}][0]")
        v = _assert_int_range(e[1], 0, n - 1, f"edges[{idx}][1]")
        if u == v:
            raise SemidefiniteKktDualityError(f"Self-loop ({u}, {v}) not allowed.", code="SELF_LOOP")
        w = 1.0
        if len(e) == 3:
            w = _assert_float_range(e[2], 0.0, 1e9, f"edges[{idx}][2]")
            if not allow_weights:
                w = 1.0 if w > 0.0 else 0.0
        a, b_v = (u, v) if u < v else (v, u)
        if (a, b_v) in seen:
            raise SemidefiniteKktDualityError(f"Duplicate edge ({a}, {b_v}).", code="DUPLICATE_EDGE")
        if w > 0.0:
            seen.add((a, b_v))
            W[a, b_v] = w
            W[b_v, a] = w
    edges_out = [(i, j, float(W[i, j])) for i in range(n) for j in range(i + 1, n) if W[i, j] > 0.0]
    return n, W, edges_out


# ---------------------------------------------------------------------------
# 2. Action 2: Goemans-Williamson Max-Cut SDP Relaxation & Hyperplane Rounding
# ---------------------------------------------------------------------------


def _exact_bruteforce_maxcut(W: np.ndarray) -> tuple[float, list[int]]:
    """Exact Max-Cut for small graphs (n <= MAX_EXACT_MAXCUT_N) by fixing vertex 0 to +1."""
    n = W.shape[0]
    L = np.diag(np.sum(W, axis=1)) - W
    best_val = -1.0
    best_bits = [1] * n
    # Vectorized over all 2^(n-1) assignments in chunks
    num_states = 1 << (n - 1)
    states = np.arange(num_states, dtype=np.uint32)
    # Build matrix of shape (num_states, n) in {-1, +1}
    X_cuts = np.ones((num_states, n), dtype=np.float64)
    for bit_idx in range(n - 1):
        mask = ((states >> bit_idx) & 1) == 1
        X_cuts[mask, bit_idx + 1] = -1.0
    # cut(x) = 0.25 * x^T L x
    LX = X_cuts @ L
    vals = 0.25 * np.sum(X_cuts * LX, axis=1)
    best_idx = int(np.argmax(vals))
    best_val = float(vals[best_idx])
    best_bits = [int(v) for v in X_cuts[best_idx]]
    return best_val, best_bits


def maxcut_goemans_williamson_sdp_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Goemans-Williamson Max-Cut SDP + Dual Upper Bound + Seeded Rounding."""
    _validate_allowed_keys(
        params,
        frozenset({"preset", "adjacency", "n", "edges", "seed", "num_rounds", "direction", "tol", "max_iters"}),
        "maxcut_goemans_williamson_sdp",
    )
    n, W, edges = _parse_graph_input(params, max_n=MAX_MAXCUT_N, allow_weights=True)
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
    num_rounds = _assert_int_range(params.get("num_rounds", 128), 1, MAX_GW_ROUNDS, "num_rounds")
    direction = params.get("direction", "hkm")
    if not isinstance(direction, str) or direction.lower() not in ("hkm", "nt"):
        raise SemidefiniteKktDualityError("direction must be 'hkm' or 'nt'.", code="INVALID_OPTION")
    direction = direction.lower()
    tol = _assert_float_range(params.get("tol", DEFAULT_SDP_TOL), 1e-13, 1e-4, "tol")
    max_iters = _assert_int_range(params.get("max_iters", MAX_SDP_ITERS), 1, MAX_SDP_ITERS, "max_iters")

    t0 = time.perf_counter()
    L = np.diag(np.sum(W, axis=1)) - W
    total_edge_weight = float(sum(w for _, _, w in edges))

    # Trivial zero-edge graph
    if total_edge_weight == 0.0:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "action": "maxcut_goemans_williamson_sdp",
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "engine_number": ENGINE_NUMBER,
            "n": n,
            "num_edges": 0,
            "status": "optimal",
            "sdp_value": 0.0,
            "dual_upper_bound": 0.0,
            "rigorous_dual_upper_bound": 0.0,
            "duality_gap": 0.0,
            "gw_expected_cut": 0.0,
            "best_cut_value": 0.0,
            "best_cut_assignment": [1] * n,
            "gw_ratio": 1.0,
            "gw_guarantee_met": True,
            "kkt_verified": True,
            "elapsed_ms": elapsed_ms,
            "base_weight_mutation": 0.0,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Standard minimization form: min <-0.25 L, X> s.t. X_ii = 1, X >= 0
    C = -0.25 * L
    A_list: list[np.ndarray] = []
    for i in range(n):
        Ei = np.zeros((n, n), dtype=np.float64)
        Ei[i, i] = 1.0
        A_list.append(Ei)
    b = np.ones(n, dtype=np.float64)

    sol = solve_sdp_primal_dual(C, A_list, b, direction=direction, tol=tol, max_iters=max_iters)
    X_star = sol["X"]
    y_std = sol["y"]
    S_star = sol["S"]
    kkt = sol["kkt"]

    sdp_value = float(0.25 * np.sum(L * X_star))
    # Dual Max-Cut variable gamma = -y_std: diag(gamma) - 0.25 L = S_star >= 0, upper bound = sum(gamma)
    gamma = -y_std
    dual_upper_bound = float(np.sum(gamma))
    S_dual_check = _sym(np.diag(gamma) - 0.25 * L)
    min_eig_S_dual = float(np.linalg.eigvalsh(S_dual_check)[0])
    # Rigorous shifted dual certificate guaranteeing exact PSD matrix diag(gamma_rig) - 0.25 L >= 0
    shift = max(0.0, -min_eig_S_dual)
    gamma_rigorous = gamma + shift
    rigorous_dual_upper_bound = float(np.sum(gamma_rigorous))

    # Analytical Goemans-Williamson expected cut value: sum_{i<j} W_ij * arccos(X_ij) / pi
    gw_expected = 0.0
    for u, v, w in edges:
        corr = max(-1.0, min(1.0, float(X_star[u, v])))
        gw_expected += w * (math.acos(corr) / math.pi)

    # PSD Gram factorization X* = V V^T for deterministic seeded hyperplane rounding
    eigs_X, vecs_X = np.linalg.eigh(_sym(X_star))
    sqrt_eigs = np.sqrt(np.maximum(eigs_X, 0.0))
    V = vecs_X * sqrt_eigs[None, :]

    rng = np.random.default_rng(seed)
    hyperplanes = rng.standard_normal((n, num_rounds))
    proj = V @ hyperplanes  # (n, num_rounds)
    signs = np.where(proj >= 0.0, 1.0, -1.0)
    # Cut value for every round: 0.25 * s^T L s
    L_signs = L @ signs
    cut_vals = 0.25 * np.sum(signs * L_signs, axis=0)
    best_idx = int(np.argmax(cut_vals))
    best_cut_val = float(cut_vals[best_idx])
    best_assign = [int(x) for x in signs[:, best_idx]]

    # Independent verification of best cut from raw edge list
    verified_cut = sum(w for u, v, w in edges if best_assign[u] != best_assign[v])
    cut_eval_diff = abs(best_cut_val - verified_cut)

    gw_ratio = best_cut_val / sdp_value if sdp_value > 0.0 else 1.0
    gw_expected_ratio = gw_expected / sdp_value if sdp_value > 0.0 else 1.0
    gw_guarantee_met = bool(best_cut_val >= GOEMANS_WILLIAMSON_CERT_FLOOR * sdp_value - 1e-9)
    dual_dominates_cut = bool(rigorous_dual_upper_bound >= best_cut_val - 1e-10)

    exact_maxcut_info: dict[str, Any] | None = None
    if n <= MAX_EXACT_MAXCUT_N:
        exact_val, exact_bits = _exact_bruteforce_maxcut(W)
        exact_maxcut_info = {
            "exact_opt_maxcut": exact_val,
            "exact_opt_assignment": exact_bits,
            "dual_upper_bound_dominates_opt": bool(rigorous_dual_upper_bound >= exact_val - 1e-10),
            "rounding_optimality_ratio": exact_val and (best_cut_val / exact_val) or 1.0,
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "maxcut_goemans_williamson_sdp",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "n": n,
        "num_edges": len(edges),
        "seed": seed,
        "num_rounds": num_rounds,
        "direction": direction,
        "status": sol["status"],
        "iterations": sol["iterations"],
        "sdp_value": sdp_value,
        "dual_upper_bound": dual_upper_bound,
        "rigorous_dual_upper_bound": rigorous_dual_upper_bound,
        "duality_gap": kkt["duality_gap"],
        "dual_certificate_gamma": gamma.tolist(),
        "dual_slack_min_eig": min_eig_S_dual,
        "gw_expected_cut": gw_expected,
        "gw_expected_ratio": gw_expected_ratio,
        "best_cut_value": best_cut_val,
        "verified_cut_value": float(verified_cut),
        "cut_eval_diff": float(cut_eval_diff),
        "best_cut_assignment": best_assign,
        "gw_ratio": gw_ratio,
        "gw_alpha_constant": GOEMANS_WILLIAMSON_ALPHA,
        "gw_guarantee_met": gw_guarantee_met,
        "dual_dominates_cut": dual_dominates_cut,
        "exact_maxcut_audit": exact_maxcut_info,
        "kkt_verified": bool(kkt["kkt_verified"] and dual_dominates_cut and cut_eval_diff < 1e-10),
        "kkt": kkt,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 3. Action 3: Lovasz Theta SDP & Exact Sandwich Theorem Certificate
# ---------------------------------------------------------------------------


def _exact_max_independent_set(n: int, adj_mask: list[int]) -> list[int]:
    """Exact Bron-Kerbosch / branch-and-bound maximum independent set for n <= 16."""
    # Complement adjacency masks: independent set in G == clique in G_bar
    full = (1 << n) - 1
    comp_mask = [full ^ adj_mask[i] ^ (1 << i) for i in range(n)]
    best: list[int] = []

    def _expand(cand: int, current: list[int]) -> None:
        nonlocal best
        if not cand:
            if len(current) > len(best):
                best = list(current)
            return
        if len(current) + cand.bit_count() <= len(best):
            return
        # Pick pivot in cand maximizing neighbors inside cand
        rem = cand
        while rem:
            if len(current) + rem.bit_count() <= len(best):
                return
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            rem ^= lsb
            current.append(v)
            _expand(rem & comp_mask[v], current)
            current.pop()

    _expand(full, [])
    return sorted(best)


def _exact_clique_cover(n: int, adj_mask: list[int]) -> list[list[int]]:
    """Exact minimum clique cover of G == exact graph coloring of complement G_bar (n <= 16)."""
    full = (1 << n) - 1
    # In G_bar, u and v have an edge iff they are NOT adjacent in G
    comp_adj = [full ^ adj_mask[i] ^ (1 << i) for i in range(n)]
    colors = [-1] * n
    best_k = n + 1
    best_colors = list(range(n))

    # Order vertices by decreasing degree in G_bar (DSATUR-inspired static + dynamic choice)
    comp_deg = [comp_adj[i].bit_count() for i in range(n)]

    def _backtrack(colored_count: int, max_color_used: int) -> None:
        nonlocal best_k, best_colors
        if max_color_used >= best_k:
            return
        if colored_count == n:
            best_k = max_color_used
            best_colors = list(colors)
            return

        # DSATUR: pick uncolored vertex with max saturation degree, break ties by comp_deg
        chosen = -1
        best_sat = -1
        best_deg = -1
        for v in range(n):
            if colors[v] != -1:
                continue
            used_mask = 0
            nb = comp_adj[v]
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                cu = colors[u]
                if cu != -1:
                    used_mask |= 1 << cu
            sat = used_mask.bit_count()
            if sat > best_sat or (sat == best_sat and comp_deg[v] > best_deg):
                best_sat = sat
                best_deg = comp_deg[v]
                chosen = v

        # Forbidden colors for chosen
        forbidden = 0
        nb = comp_adj[chosen]
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            nb ^= lsb
            cu = colors[u]
            if cu != -1:
                forbidden |= 1 << cu

        # Try existing colors 0 .. max_color_used - 1, then one new color max_color_used
        for c in range(max_color_used + 1):
            if c >= best_k:
                break
            if not (forbidden & (1 << c)):
                colors[chosen] = c
                _backtrack(colored_count + 1, max(max_color_used, c + 1))
                colors[chosen] = -1

    _backtrack(0, 0)
    cliques: list[list[int]] = [[] for _ in range(best_k)]
    for v, c in enumerate(best_colors):
        cliques[c].append(v)
    return [sorted(clq) for clq in cliques]


def _verify_independent_set(ind_set: Sequence[int], W: np.ndarray) -> bool:
    for i in range(len(ind_set)):
        for j in range(i + 1, len(ind_set)):
            if W[ind_set[i], ind_set[j]] > 0.0:
                return False
    return len(set(ind_set)) == len(ind_set)


def _verify_clique_cover(n: int, cliques: Sequence[Sequence[int]], W: np.ndarray) -> bool:
    covered: set[int] = set()
    for clq in cliques:
        for i in range(len(clq)):
            u = clq[i]
            if u < 0 or u >= n or u in covered:
                return False
            covered.add(u)
            for j in range(i + 1, len(clq)):
                if W[u, clq[j]] <= 0.0:
                    return False
    return len(covered) == n


def lovasz_theta_sandwich_cert_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Lovasz theta(G) SDP & Sandwich Theorem alpha(G) <= theta(G) <= chi_bar(G)."""
    _validate_allowed_keys(
        params,
        frozenset({"preset", "adjacency", "n", "edges", "direction", "tol", "max_iters"}),
        "lovasz_theta_sandwich_cert",
    )
    n, W, edges = _parse_graph_input(params, max_n=MAX_LOVASZ_N, allow_weights=False)
    if len(edges) > MAX_LOVASZ_EDGES:
        raise SemidefiniteKktDualityError(
            f"Graph edge count {len(edges)} exceeds MAX_LOVASZ_EDGES ({MAX_LOVASZ_EDGES}).",
            code="DIMENSION_CAP_EXCEEDED",
        )
    direction = params.get("direction", "hkm")
    if not isinstance(direction, str) or direction.lower() not in ("hkm", "nt"):
        raise SemidefiniteKktDualityError("direction must be 'hkm' or 'nt'.", code="INVALID_OPTION")
    direction = direction.lower()
    tol = _assert_float_range(params.get("tol", DEFAULT_SDP_TOL), 1e-13, 1e-4, "tol")
    max_iters = _assert_int_range(params.get("max_iters", MAX_SDP_ITERS), 1, MAX_SDP_ITERS, "max_iters")

    t0 = time.perf_counter()

    # Primal Lovasz SDP: max <J, X> s.t. tr(X) = 1, X_ij = 0 for {i,j} in E, X >= 0
    # Standard min form: min <-J, X> s.t. <I, X> = 1, <(E_ij + E_ji)/sqrt(2), X> = 0
    J = np.ones((n, n), dtype=np.float64)
    C = -J
    A_list: list[np.ndarray] = [np.eye(n, dtype=np.float64)]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for u, v, _ in edges:
        Ae = np.zeros((n, n), dtype=np.float64)
        Ae[u, v] = inv_sqrt2
        Ae[v, u] = inv_sqrt2
        A_list.append(Ae)
    b = np.zeros(1 + len(edges), dtype=np.float64)
    b[0] = 1.0

    sol = solve_sdp_primal_dual(C, A_list, b, direction=direction, tol=tol, max_iters=max_iters)
    X_star = sol["X"]
    y_std = sol["y"]
    S_star = sol["S"]
    kkt = sol["kkt"]

    theta_primal = float(np.sum(J * X_star))
    theta_dual = float(-y_std[0])

    # Independent dual eigenvalue verification:
    # Dual constraint: y_0 I + sum_e y_e A_e + S = -J  =>  (-y_0) I - (J + sum_e y_e A_e) = S >= 0.
    # Thus B_dual = J + sum_e y_e A_e has B_ii = 1 and B_ij = 1 for non-edges, and lambda_max(B_dual) <= theta_dual!
    B_dual = J.copy()
    for idx, (u, v, _) in enumerate(edges):
        val = 1.0 + float(y_std[1 + idx]) * inv_sqrt2
        B_dual[u, v] = val
        B_dual[v, u] = val
    B_dual = _sym(B_dual)
    dual_B_max_eig = float(np.linalg.eigvalsh(B_dual)[-1])

    # Check non-edge entries of B_dual equal 1.0 and edge entries of X_star equal 0.0
    max_non_edge_B_err = 0.0
    max_edge_X_err = 0.0
    for i in range(n):
        max_non_edge_B_err = max(max_non_edge_B_err, abs(float(B_dual[i, i]) - 1.0))
        for j in range(i + 1, n):
            if W[i, j] > 0.0:
                max_edge_X_err = max(max_edge_X_err, abs(float(X_star[i, j])))
            else:
                max_non_edge_B_err = max(max_non_edge_B_err, abs(float(B_dual[i, j]) - 1.0))

    sandwich: dict[str, Any] | None = None
    sandwich_verified = True
    if n <= MAX_EXACT_SANDWICH_N:
        adj_mask = [0] * n
        for u, v, _ in edges:
            adj_mask[u] |= 1 << v
            adj_mask[v] |= 1 << u
        ind_set = _exact_max_independent_set(n, adj_mask)
        cliques = _exact_clique_cover(n, adj_mask)
        alpha_G = len(ind_set)
        chi_bar_G = len(cliques)
        ind_ok = _verify_independent_set(ind_set, W)
        clq_ok = _verify_clique_cover(n, cliques, W)
        ineq_ok = bool(alpha_G - 1e-7 <= theta_primal <= chi_bar_G + 1e-7 and alpha_G - 1e-7 <= dual_B_max_eig <= chi_bar_G + 1e-7)
        sandwich_verified = bool(ind_ok and clq_ok and ineq_ok)
        sandwich = {
            "alpha_G": alpha_G,
            "independent_set_witness": ind_set,
            "independent_set_verified": ind_ok,
            "theta_primal": theta_primal,
            "theta_dual": theta_dual,
            "dual_B_max_eig": dual_B_max_eig,
            "chi_bar_G": chi_bar_G,
            "clique_cover_witness": cliques,
            "clique_cover_verified": clq_ok,
            "sandwich_inequality_verified": ineq_ok,
        }

    dual_eig_cert_ok = bool(abs(dual_B_max_eig - theta_dual) < SDP_VERIFY_TOL and max_non_edge_B_err < 1e-12 and max_edge_X_err < SDP_VERIFY_TOL)
    all_ok = bool(kkt["kkt_verified"] and dual_eig_cert_ok and sandwich_verified)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "lovasz_theta_sandwich_cert",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "n": n,
        "num_edges": len(edges),
        "direction": direction,
        "status": sol["status"],
        "iterations": sol["iterations"],
        "lovasz_theta": theta_primal,
        "theta_primal": theta_primal,
        "theta_dual": theta_dual,
        "dual_B_max_eig": dual_B_max_eig,
        "duality_gap": kkt["duality_gap"],
        "max_edge_X_violation": max_edge_X_err,
        "max_non_edge_B_violation": max_non_edge_B_err,
        "sandwich": sandwich,
        "sandwich_verified": sandwich_verified,
        "dual_eig_cert_ok": dual_eig_cert_ok,
        "kkt_verified": all_ok,
        "kkt": kkt,
        "X": X_star.tolist(),
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. Action 4: Convex QP Active-Set + Mehrotra IPM & Exact KKT Witness
# ---------------------------------------------------------------------------


def verify_qp_kkt_witness(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    x: np.ndarray,
    lam: np.ndarray,
    nu: np.ndarray,
    *,
    tol: float = QP_VERIFY_TOL,
) -> dict[str, Any]:
    """Independently verify all Convex QP KKT conditions & Dorn strong duality."""
    H_sym = _sym(H)
    m_in = A.shape[0]
    m_eq = A_eq.shape[0]

    ineq_res = (A @ x - b) if m_in > 0 else np.zeros(0, dtype=np.float64)
    primal_ineq_viol = float(np.max(np.maximum(0.0, ineq_res))) if m_in > 0 else 0.0

    eq_res = (A_eq @ x - b_eq) if m_eq > 0 else np.zeros(0, dtype=np.float64)
    primal_eq_viol = float(np.max(np.abs(eq_res))) if m_eq > 0 else 0.0

    min_lam = float(np.min(lam)) if m_in > 0 else 0.0
    dual_nonneg_viol = max(0.0, -min_lam)

    comp_slack = float(np.max(np.abs(lam * ineq_res))) if m_in > 0 else 0.0

    grad = H_sym @ x + g
    if m_in > 0:
        grad = grad + A.T @ lam
    if m_eq > 0:
        grad = grad + A_eq.T @ nu
    stationarity_inf = float(np.max(np.abs(grad)))
    stationarity_l2 = float(np.linalg.norm(grad))

    primal_obj = float(0.5 * (x @ (H_sym @ x)) + g @ x)
    # Dorn dual objective: -0.5 x^T H x - b^T lam - b_eq^T nu
    dual_obj = float(-0.5 * (x @ (H_sym @ x)))
    if m_in > 0:
        dual_obj -= float(b @ lam)
    if m_eq > 0:
        dual_obj -= float(b_eq @ nu)
    duality_gap = abs(primal_obj - dual_obj)

    p_in_ok = primal_ineq_viol < tol
    p_eq_ok = primal_eq_viol < tol
    d_ok = min_lam >= -tol
    cs_ok = comp_slack < tol
    stat_ok = stationarity_inf < tol
    gap_ok = duality_gap < tol
    kkt_verified = bool(p_in_ok and p_eq_ok and d_ok and cs_ok and stat_ok and gap_ok)

    return {
        "kkt_verified": kkt_verified,
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "duality_gap": duality_gap,
        "primal_ineq_violation": primal_ineq_viol,
        "primal_eq_violation": primal_eq_viol,
        "min_lambda": min_lam,
        "dual_nonneg_violation": dual_nonneg_viol,
        "complementary_slackness_inf": comp_slack,
        "stationarity_inf": stationarity_inf,
        "stationarity_l2": stationarity_l2,
        "checks": {
            "primal_ineq_feasible": p_in_ok,
            "primal_eq_feasible": p_eq_ok,
            "dual_nonnegative": d_ok,
            "complementary_slackness_ok": cs_ok,
            "stationarity_ok": stat_ok,
            "strong_duality_ok": gap_ok,
        },
        "tol": tol,
    }


def _qp_mehrotra_ipm(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    *,
    tol: float = DEFAULT_QP_TOL,
    max_iters: int = 120,
) -> dict[str, Any]:
    """Primal-Dual Mehrotra Predictor-Corrector Interior-Point solver for general Convex QP/LP:
       min 0.5 x^T H x + g^T x   s.t.   A_eq x = b_eq,   A x + s = b,   s >= 0.
    Works for strictly convex H > 0, singular PSD H >= 0, AND pure LP H == 0!
    """
    n = H.shape[0]
    m_in = A.shape[0]
    m_eq = A_eq.shape[0]
    H_sym = _sym(H)

    if m_in == 0:
        x, nu = _solve_kkt_saddle(H_sym, A_eq, -g, b_eq)
        return {
            "status": "optimal",
            "x": x,
            "lam": np.zeros(0, dtype=np.float64),
            "nu": nu,
            "s": np.zeros(0, dtype=np.float64),
            "iterations": 1,
        }

    # Strictly positive initial iterate
    scale = max(1.0, float(np.linalg.norm(b, ord=np.inf)), float(np.linalg.norm(g, ord=np.inf)))
    x = np.zeros(n, dtype=np.float64)
    nu = np.zeros(m_eq, dtype=np.float64)
    s = np.full(m_in, scale, dtype=np.float64)
    lam = np.full(m_in, scale, dtype=np.float64)

    status = "max_iters"
    iters_done = 0
    best_snap: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    for it in range(1, max_iters + 1):
        iters_done = it
        r_d = H_sym @ x + g + A.T @ lam + (A_eq.T @ nu if m_eq > 0 else 0.0)
        r_eq = (A_eq @ x - b_eq) if m_eq > 0 else np.zeros(0, dtype=np.float64)
        r_p = A @ x + s - b
        mu = float(np.dot(s, lam)) / float(m_in)

        d_err = float(np.max(np.abs(r_d)))
        eq_err = float(np.max(np.abs(r_eq))) if m_eq > 0 else 0.0
        p_err = float(np.max(np.abs(r_p)))
        cs_err = float(np.max(np.abs(s * lam)))
        score = max(d_err, eq_err, p_err, cs_err)
        if best_snap is None or score < best_snap[0]:
            best_snap = (score, x.copy(), lam.copy(), nu.copy(), s.copy())

        if d_err <= tol and eq_err <= tol and p_err <= tol and mu <= tol and cs_err <= tol:
            status = "optimal"
            break

        if float(np.linalg.norm(x)) > 1e11 or float(np.linalg.norm(lam)) > 1e11 or not math.isfinite(mu):
            status = "diverged"
            break

        # Augmented KKT matrix: [[H + A^T (lam/s) A + reg I, A_eq^T], [A_eq, -reg I]]
        d_diag = np.clip(lam / np.maximum(s, 1e-30), 1e-16, 1e16)
        H_aug = H_sym + (A.T * d_diag[None, :]) @ A
        # Tiny adaptive primal-dual regularization when H is singular (LP or rank-deficient QP)
        reg_p = 1e-13 * max(1.0, float(np.max(np.abs(np.diag(H_aug)))))
        H_aug_reg = _sym(H_aug) + reg_p * np.eye(n, dtype=np.float64)

        K = np.zeros((n + m_eq, n + m_eq), dtype=np.float64)
        K[:n, :n] = H_aug_reg
        if m_eq > 0:
            K[:n, n:] = A_eq.T
            K[n:, :n] = A_eq
            K[n:, n:] = -1e-13 * np.eye(m_eq, dtype=np.float64)

        def _solve_kkt(rhs_top: np.ndarray, rhs_bot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rhs_vec = np.concatenate([rhs_top, rhs_bot]) if m_eq > 0 else rhs_top
            try:
                sol_v = np.linalg.solve(K, rhs_vec)
            except np.linalg.LinAlgError:
                sol_v, *_ = np.linalg.lstsq(K, rhs_vec, rcond=1e-14)
            return sol_v[:n], sol_v[n:]

        # Predictor (affine scaling): r_c_aff = -s * lam
        # Since S d_lam + Lam d_s = r_c => d_lam = (r_c - Lam d_s) / s = (r_c + Lam (r_p + A dx)) / s
        inv_s = 1.0 / np.maximum(s, 1e-30)
        rc_aff = -s * lam
        rhs_x_aff = -r_d - A.T @ (inv_s * (rc_aff + lam * r_p))
        dx_aff, dnu_aff = _solve_kkt(rhs_x_aff, -r_eq)
        ds_aff = -r_p - A @ dx_aff
        dlam_aff = inv_s * (rc_aff - lam * ds_aff)

        neg_s = ds_aff < -1e-30
        alpha_p_aff = min(1.0, float(np.min(-s[neg_s] / ds_aff[neg_s]))) if np.any(neg_s) else 1.0
        neg_l = dlam_aff < -1e-30
        alpha_d_aff = min(1.0, float(np.min(-lam[neg_l] / dlam_aff[neg_l]))) if np.any(neg_l) else 1.0

        mu_aff = float(np.dot(s + alpha_p_aff * ds_aff, lam + alpha_d_aff * dlam_aff)) / float(m_in)
        sigma = min(0.9, max(0.0, mu_aff / max(mu, 1e-30)) ** 3)

        # Corrector step
        rc_corr = sigma * mu - s * lam - ds_aff * dlam_aff
        rhs_x_corr = -r_d - A.T @ (inv_s * (rc_corr + lam * r_p))
        dx, dnu = _solve_kkt(rhs_x_corr, -r_eq)
        ds = -r_p - A @ dx
        dlam = inv_s * (rc_corr - lam * ds)

        neg_s2 = ds < -1e-30
        alpha_p = min(1.0, 0.995 * float(np.min(-s[neg_s2] / ds[neg_s2]))) if np.any(neg_s2) else 1.0
        neg_l2 = dlam < -1e-30
        alpha_d = min(1.0, 0.995 * float(np.min(-lam[neg_l2] / dlam[neg_l2]))) if np.any(neg_l2) else 1.0

        x = x + alpha_p * dx
        s = np.maximum(s + alpha_p * ds, 1e-30)
        nu = nu + alpha_d * dnu
        lam = np.maximum(lam + alpha_d * dlam, 1e-30)

        if alpha_p < 1e-13 and alpha_d < 1e-13:
            status = "step_stalled"
            break

    if best_snap is not None:
        r_d_f = H_sym @ x + g + A.T @ lam + (A_eq.T @ nu if m_eq > 0 else 0.0)
        r_eq_f = (A_eq @ x - b_eq) if m_eq > 0 else np.zeros(0, dtype=np.float64)
        r_p_f = A @ x + s - b
        cur_score = max(
            float(np.max(np.abs(r_d_f))),
            float(np.max(np.abs(r_eq_f))) if m_eq > 0 else 0.0,
            float(np.max(np.abs(r_p_f))),
            float(np.max(np.abs(s * lam))),
        )
        if best_snap[0] < cur_score:
            _, x, lam, nu, s = best_snap

    return {
        "status": status,
        "x": x,
        "lam": lam,
        "nu": nu,
        "s": s,
        "iterations": iters_done,
    }


def _select_independent_rows(base_rows: np.ndarray, cand_rows: np.ndarray, cand_indices: Sequence[int]) -> list[int]:
    """Build maximal linearly independent subset of cand_indices appended to base_rows."""
    n = base_rows.shape[1]
    selected: list[int] = []
    basis_list: list[np.ndarray] = [base_rows[i].copy() for i in range(base_rows.shape[0])]
    for idx, row in zip(cand_indices, cand_rows):
        v = row.copy()
        norm0 = float(np.linalg.norm(v))
        if norm0 < 1e-12:
            continue
        # Modified Gram-Schmidt orthogonalization against current basis
        for b_vec in basis_list:
            bn = float(np.dot(b_vec, b_vec))
            if bn > 1e-24:
                v = v - (float(np.dot(v, b_vec)) / bn) * b_vec
        if float(np.linalg.norm(v)) > 1e-10 * norm0 and len(basis_list) < n:
            basis_list.append(v)
            selected.append(int(idx))
    return selected


def _is_row_independent(C_mat: np.ndarray, row: np.ndarray) -> bool:
    if C_mat.shape[0] == 0:
        return float(np.linalg.norm(row)) > 1e-12
    if C_mat.shape[0] >= C_mat.shape[1]:
        return False
    norm0 = float(np.linalg.norm(row))
    if norm0 < 1e-12:
        return False
    Q, _ = np.linalg.qr(C_mat.T, mode="reduced")
    proj = row - Q @ (Q.T @ row)
    return float(np.linalg.norm(proj)) > 1e-10 * norm0


def _qp_phase1_feasibility(
    A: np.ndarray,
    b: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
) -> dict[str, Any]:
    """Check feasibility of {A_eq x = b_eq, A x <= b}. Returns feasible x0 or Farkas certificate."""
    n = A.shape[1] if A.shape[0] > 0 else A_eq.shape[1]
    m_in = A.shape[0]
    m_eq = A_eq.shape[0]

    # Quick check 1: minimum-norm equality solution x_eq
    if m_eq > 0:
        x_eq, *_ = np.linalg.lstsq(A_eq, b_eq, rcond=1e-14)
        if float(np.max(np.abs(A_eq @ x_eq - b_eq))) > 1e-8 * (1.0 + float(np.max(np.abs(b_eq)))):
            return {"feasible": False, "reason": "inconsistent_equalities", "farkas": None}
    else:
        x_eq = np.zeros(n, dtype=np.float64)

    if m_in == 0 or float(np.max(A @ x_eq - b)) <= 1e-11:
        return {"feasible": True, "x0": x_eq}

    # Phase-I LP via Mehrotra IPM: min t  s.t.  A_eq x = b_eq,  A x - t*1 <= b,  -t <= 0
    # Variables z = [x (n), t (1)]
    H_ph1 = np.zeros((n + 1, n + 1), dtype=np.float64)
    g_ph1 = np.zeros(n + 1, dtype=np.float64)
    g_ph1[n] = 1.0

    A_ph1 = np.zeros((m_in + 1, n + 1), dtype=np.float64)
    A_ph1[:m_in, :n] = A
    A_ph1[:m_in, n] = -1.0
    A_ph1[m_in, n] = -1.0
    b_ph1 = np.concatenate([b, np.array([0.0], dtype=np.float64)])

    if m_eq > 0:
        Aeq_ph1 = np.zeros((m_eq, n + 1), dtype=np.float64)
        Aeq_ph1[:, :n] = A_eq
        beq_ph1 = b_eq.copy()
    else:
        Aeq_ph1 = np.zeros((0, n + 1), dtype=np.float64)
        beq_ph1 = np.zeros(0, dtype=np.float64)

    ph1 = _qp_mehrotra_ipm(H_ph1, g_ph1, A_ph1, b_ph1, Aeq_ph1, beq_ph1, tol=1e-11, max_iters=100)
    z_star = ph1["x"]
    x0 = z_star[:n]
    t_star = float(z_star[n])

    eq_ok = (m_eq == 0) or (float(np.max(np.abs(A_eq @ x0 - b_eq))) < 1e-8)
    in_ok = float(np.max(A @ x0 - b)) < 1e-8
    if t_star <= 1e-7 and eq_ok and in_ok:
        return {"feasible": True, "x0": x0}

    # Infeasible! Extract verified Farkas certificate: lam_f >= 0, A^T lam_f + A_eq^T nu_f == 0, b^T lam_f + b_eq^T nu_f < 0
    lam_f = np.maximum(ph1["lam"][:m_in], 0.0)
    nu_f = ph1["nu"]
    lam_sum = float(np.sum(lam_f))
    if lam_sum > 1e-12:
        lam_f = lam_f / lam_sum
        nu_f = nu_f / lam_sum
    dual_stat = A.T @ lam_f + (A_eq.T @ nu_f if m_eq > 0 else 0.0)
    farkas_rhs = float(b @ lam_f) + (float(b_eq @ nu_f) if m_eq > 0 else 0.0)
    return {
        "feasible": False,
        "reason": "infeasible_polyhedron",
        "min_violation_t": t_star,
        "farkas": {
            "lambda": lam_f.tolist(),
            "nu": nu_f.tolist(),
            "stationarity_inf": float(np.max(np.abs(dual_stat))),
            "b_dot_lambda_plus_beq_dot_nu": farkas_rhs,
            "verified": bool(float(np.max(np.abs(dual_stat))) < 1e-6 and farkas_rhs < -1e-7),
        },
    }


def _qp_primal_active_set(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    x0: np.ndarray,
    *,
    max_iters: int = MAX_QP_ITERS,
) -> dict[str, Any]:
    """Exact Primal Active-Set Method (Nocedal & Wright Algorithm 16.3) for H > 0."""
    n = H.shape[0]
    m_in = A.shape[0]
    m_eq = A_eq.shape[0]
    H_sym = _sym(H)

    x = x0.copy()
    # Initial working set: linearly independent active inequality constraints
    active_cands = [i for i in range(m_in) if abs(float(A[i] @ x - b[i])) <= 1e-8]
    if active_cands:
        W: list[int] = _select_independent_rows(A_eq, A[active_cands], active_cands)
    else:
        W = []

    visited_sets: set[frozenset[int]] = set()
    use_bland = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        w_key = frozenset(W)
        if w_key in visited_sets:
            use_bland = True
        visited_sets.add(w_key)

        C_k = np.vstack([A_eq, A[W]]) if (m_eq > 0 and W) else (A_eq if m_eq > 0 else (A[W] if W else np.zeros((0, n), dtype=np.float64)))
        grad_k = H_sym @ x + g
        rhs_eq_k = np.zeros(C_k.shape[0], dtype=np.float64)
        p, mult = _solve_kkt_saddle(H_sym, C_k, -grad_k, rhs_eq_k)

        if float(np.max(np.abs(p))) <= 1e-11:
            nu_k = mult[:m_eq]
            lam_W = mult[m_eq:]
            if lam_W.size == 0 or float(np.min(lam_W)) >= -1e-11:
                # Direct exact KKT polish on optimal active set W
                d_k = np.concatenate([b_eq, b[W]]) if (m_eq > 0 and W) else (b_eq if m_eq > 0 else (b[W] if W else np.zeros(0, dtype=np.float64)))
                x_star, mult_star = _solve_kkt_saddle(H_sym, C_k, -g, d_k)
                lam_full = np.zeros(m_in, dtype=np.float64)
                for pos, idx in enumerate(W):
                    val = float(mult_star[m_eq + pos])
                    lam_full[idx] = 0.0 if abs(val) < 1e-11 else max(0.0, val)
                nu_star = mult_star[:m_eq]
                return {
                    "status": "optimal",
                    "x": x_star,
                    "lam": lam_full,
                    "nu": nu_star,
                    "active_set": sorted(W),
                    "iterations": iters_done,
                }
            # Drop constraint with negative multiplier
            if use_bland:
                drop_pos = min(pos for pos in range(len(W)) if lam_W[pos] < -1e-11)
            else:
                drop_pos = int(np.argmin(lam_W))
            W.pop(drop_pos)
            continue

        # Compute step length alpha_k to nearest blocking inactive constraint
        alpha = 1.0
        blocking_idx: int | None = None
        W_set = set(W)
        Ap = A @ p
        Ax = A @ x
        for i in range(m_in):
            if i in W_set:
                continue
            denom = float(Ap[i])
            if denom > 1e-12:
                step_i = max(0.0, float(b[i] - Ax[i]) / denom)
                if step_i < alpha - 1e-14 or (abs(step_i - alpha) <= 1e-14 and blocking_idx is not None and i < blocking_idx):
                    alpha = step_i
                    blocking_idx = i

        x = x + alpha * p
        if blocking_idx is not None and alpha < 1.0:
            if _is_row_independent(C_k, A[blocking_idx]):
                W.append(blocking_idx)
            else:
                # Degenerate dependent blocking constraint: signal fallback to IPM + polish
                return {
                    "status": "degenerate_fallback",
                    "x": x,
                    "lam": np.zeros(m_in, dtype=np.float64),
                    "nu": np.zeros(m_eq, dtype=np.float64),
                    "active_set": sorted(W),
                    "iterations": iters_done,
                }

    return {
        "status": "max_iters",
        "x": x,
        "lam": np.zeros(m_in, dtype=np.float64),
        "nu": np.zeros(m_eq, dtype=np.float64),
        "active_set": sorted(W),
        "iterations": iters_done,
    }


def _qp_active_set_polish(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    x_ipm: np.ndarray,
    lam_ipm: np.ndarray,
    s_ipm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]] | None:
    """Attempt exact linear-system KKT polish on IPM-identified active set."""
    m_in = A.shape[0]
    m_eq = A_eq.shape[0]
    n = H.shape[0]
    if m_in == 0:
        return None
    # Active candidates: tight slack and positive multiplier (or slack << multiplier)
    cands = [i for i in range(m_in) if s_ipm[i] < 1e-5 and (lam_ipm[i] > 1e-8 or s_ipm[i] < 1e-9)]
    # Sort by decreasing multiplier so highest-priority active rows enter first
    cands.sort(key=lambda i: -float(lam_ipm[i]))
    W = _select_independent_rows(A_eq, A[cands], cands) if cands else []
    C_k = np.vstack([A_eq, A[W]]) if (m_eq > 0 and W) else (A_eq if m_eq > 0 else (A[W] if W else np.zeros((0, n), dtype=np.float64)))
    d_k = np.concatenate([b_eq, b[W]]) if (m_eq > 0 and W) else (b_eq if m_eq > 0 else (b[W] if W else np.zeros(0, dtype=np.float64)))
    x_p, mult_p = _solve_kkt_saddle(H, C_k, -g, d_k)
    lam_p = np.zeros(m_in, dtype=np.float64)
    for pos, idx in enumerate(W):
        lam_p[idx] = float(mult_p[m_eq + pos])
    nu_p = mult_p[:m_eq]
    if float(np.min(lam_p)) < -1e-10:
        return None
    lam_p = np.maximum(lam_p, 0.0)
    kkt_p = verify_qp_kkt_witness(H, g, A, b, A_eq, b_eq, x_p, lam_p, nu_p)
    if kkt_p["kkt_verified"]:
        return x_p, lam_p, nu_p, sorted(W)
    return None


def solve_convex_qp(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    A_eq: np.ndarray,
    b_eq: np.ndarray,
    *,
    max_iters: int = MAX_QP_ITERS,
) -> dict[str, Any]:
    """Solve convex QP min 0.5 x^T H x + g^T x s.t. A x <= b, A_eq x = b_eq with exact KKT audit."""
    H_sym = _sym(H)
    n = H_sym.shape[0]
    m_in = A.shape[0]
    m_eq = A_eq.shape[0]

    # Step 1: Fail-closed PSD eigenvalue audit on H
    eigs_H, vecs_H = np.linalg.eigh(H_sym)
    min_eig_H = float(eigs_H[0])
    max_eig_H = float(eigs_H[-1])
    if min_eig_H < -PSD_AUDIT_TOL * max(1.0, abs(max_eig_H)):
        raise SemidefiniteKktDualityError(
            f"Hessian H is NOT positive semidefinite (lambda_min(H) = {min_eig_H:.3e} < 0).",
            code="NON_PSD_HESSIAN",
        )
    strictly_convex = min_eig_H > 1e-10 * max(1.0, abs(max_eig_H))

    # Step 2: Orthogonal reduction of equality constraints (detect inconsistent equalities!)
    A_eq_red = A_eq
    b_eq_red = b_eq
    U_eq_r: np.ndarray | None = None
    if m_eq > 0:
        U_eq, s_eq, _ = np.linalg.svd(A_eq, full_matrices=True)
        s_tol_eq = 1e-11 * max(1.0, float(s_eq[0])) if s_eq.size > 0 else 1e-11
        r_eq = int(np.sum(s_eq > s_tol_eq))
        if r_eq < m_eq:
            null_eq = U_eq[:, r_eq:].T @ b_eq
            if float(np.max(np.abs(null_eq))) > 1e-9 * (1.0 + float(np.max(np.abs(b_eq)))):
                return {
                    "status": "infeasible",
                    "method": "svd_equality_audit",
                    "min_eig_H": min_eig_H,
                    "farkas_certificate": {
                        "type": "inconsistent_equalities",
                        "nu": (U_eq[:, r_eq:] @ null_eq).tolist(),
                    },
                    "kkt": {"kkt_verified": False},
                }
            U_eq_r = U_eq[:, :r_eq]
            A_eq_red = U_eq_r.T @ A_eq
            b_eq_red = U_eq_r.T @ b_eq

    def _lift_nu(nu_red: np.ndarray) -> np.ndarray:
        if U_eq_r is not None:
            return U_eq_r @ nu_red
        return nu_red

    # Step 3: Special case — no inequalities (m_in == 0)
    if m_in == 0:
        if strictly_convex:
            x_s, nu_r = _solve_kkt_saddle(H_sym, A_eq_red, -g, b_eq_red)
            nu_s = _lift_nu(nu_r)
            lam_s = np.zeros(0, dtype=np.float64)
            kkt = verify_qp_kkt_witness(H_sym, g, A, b, A_eq, b_eq, x_s, lam_s, nu_s)
            return {
                "status": "optimal" if kkt["kkt_verified"] else "numerical_warning",
                "method": "direct_kkt_equality",
                "iterations": 1,
                "min_eig_H": min_eig_H,
                "x": x_s,
                "lam": lam_s,
                "nu": nu_s,
                "active_set": [],
                "kkt": kkt,
            }
        # Singular PSD without inequalities: check if g orthogonal to null(H) intersect null(A_eq)
        M_null = np.vstack([H_sym, A_eq_red]) if A_eq_red.shape[0] > 0 else H_sym
        _, s_m, Vt_m = np.linalg.svd(M_null, full_matrices=True)
        r_m = int(np.sum(s_m > 1e-10 * max(1.0, float(s_m[0]) if s_m.size > 0 else 1.0)))
        if r_m < n:
            V_null = Vt_m[r_m:].T
            proj_g = V_null.T @ g
            if float(np.linalg.norm(proj_g)) > 1e-9:
                ray = -V_null @ proj_g
                ray = ray / float(np.linalg.norm(ray))
                return {
                    "status": "unbounded",
                    "method": "nullspace_recession_audit",
                    "min_eig_H": min_eig_H,
                    "unbounded_ray": ray.tolist(),
                    "directional_slope": float(g @ ray),
                    "kkt": {"kkt_verified": False},
                }
        x_s, nu_r = _solve_kkt_saddle(H_sym, A_eq_red, -g, b_eq_red)
        nu_s = _lift_nu(nu_r)
        lam_s = np.zeros(0, dtype=np.float64)
        kkt = verify_qp_kkt_witness(H_sym, g, A, b, A_eq, b_eq, x_s, lam_s, nu_s)
        return {
            "status": "optimal" if kkt["kkt_verified"] else "numerical_warning",
            "method": "direct_kkt_equality_psd",
            "iterations": 1,
            "min_eig_H": min_eig_H,
            "x": x_s,
            "lam": lam_s,
            "nu": nu_s,
            "active_set": [],
            "kkt": kkt,
        }

    # Step 4: Fast unconstrained / equality-only feasibility shortcut when H > 0
    if strictly_convex:
        x_u, nu_u_r = _solve_kkt_saddle(H_sym, A_eq_red, -g, b_eq_red)
        if float(np.max(A @ x_u - b)) <= 1e-12:
            lam_u = np.zeros(m_in, dtype=np.float64)
            nu_u = _lift_nu(nu_u_r)
            kkt_u = verify_qp_kkt_witness(H_sym, g, A, b, A_eq, b_eq, x_u, lam_u, nu_u)
            if kkt_u["kkt_verified"]:
                return {
                    "status": "optimal",
                    "method": "active_set_unconstrained_optimum",
                    "iterations": 1,
                    "min_eig_H": min_eig_H,
                    "x": x_u,
                    "lam": lam_u,
                    "nu": nu_u,
                    "active_set": [],
                    "kkt": kkt_u,
                }

    # Step 5: Phase-I Feasibility Check & Initial Feasible Point
    ph1 = _qp_phase1_feasibility(A, b, A_eq_red, b_eq_red)
    if not ph1["feasible"]:
        return {
            "status": "infeasible",
            "method": "phase1_farkas_certificate",
            "min_eig_H": min_eig_H,
            "farkas_certificate": ph1.get("farkas"),
            "kkt": {"kkt_verified": False},
        }
    x0 = ph1["x0"]

    # Step 6: Primal Active-Set Method (for strictly convex H > 0)
    if strictly_convex:
        as_res = _qp_primal_active_set(H_sym, g, A, b, A_eq_red, b_eq_red, x0, max_iters=max_iters)
        if as_res["status"] == "optimal":
            nu_full = _lift_nu(as_res["nu"])
            kkt_as = verify_qp_kkt_witness(H_sym, g, A, b, A_eq, b_eq, as_res["x"], as_res["lam"], nu_full)
            if kkt_as["kkt_verified"]:
                return {
                    "status": "optimal",
                    "method": "primal_active_set",
                    "iterations": as_res["iterations"],
                    "min_eig_H": min_eig_H,
                    "x": as_res["x"],
                    "lam": as_res["lam"],
                    "nu": nu_full,
                    "active_set": as_res["active_set"],
                    "kkt": kkt_as,
                }

    # Step 7: Primal-Dual Mehrotra QP IPM + Exact Active-Set KKT Polish
    # (Handles singular PSD H >= 0 AND degenerate active-set fallback!)
    ipm_res = _qp_mehrotra_ipm(H_sym, g, A, b, A_eq_red, b_eq_red, tol=DEFAULT_QP_TOL, max_iters=min(150, max_iters))
    if ipm_res["status"] == "diverged" and not strictly_convex:
        # Verify whether QP is unbounded below along nullspace recession ray
        d_ray = ipm_res["x"] - x0
        d_norm = float(np.linalg.norm(d_ray))
        if d_norm > 1e-6:
            d_ray = d_ray / d_norm
            if (
                float(d_ray @ (H_sym @ d_ray)) < 1e-6
                and float(np.max(A @ d_ray)) <= 1e-5
                and (A_eq_red.shape[0] == 0 or float(np.max(np.abs(A_eq_red @ d_ray))) <= 1e-5)
                and float(g @ d_ray) < -1e-6
            ):
                return {
                    "status": "unbounded",
                    "method": "mehrotra_ipm_recession_ray",
                    "min_eig_H": min_eig_H,
                    "unbounded_ray": d_ray.tolist(),
                    "directional_slope": float(g @ d_ray),
                    "kkt": {"kkt_verified": False},
                }

    x_sol = ipm_res["x"]
    lam_sol = np.maximum(ipm_res["lam"], 0.0)
    nu_sol = _lift_nu(ipm_res["nu"])
    active_set = [i for i in range(m_in) if ipm_res["s"][i] < 1e-6 and lam_sol[i] > 1e-8]
    method_used = "mehrotra_qp_ipm"

    polished = _qp_active_set_polish(H_sym, g, A, b, A_eq_red, b_eq_red, x_sol, lam_sol, ipm_res["s"])
    if polished is not None:
        x_sol, lam_sol, nu_r_p, active_set = polished
        nu_sol = _lift_nu(nu_r_p)
        method_used = "mehrotra_qp_ipm_plus_active_set_polish"

    kkt_final = verify_qp_kkt_witness(H_sym, g, A, b, A_eq, b_eq, x_sol, lam_sol, nu_sol)
    return {
        "status": "optimal" if kkt_final["kkt_verified"] else ipm_res["status"],
        "method": method_used,
        "iterations": ipm_res["iterations"],
        "min_eig_H": min_eig_H,
        "x": x_sol,
        "lam": lam_sol,
        "nu": nu_sol,
        "active_set": active_set,
        "kkt": kkt_final,
    }


def convex_qp_active_set_kkt_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Equality + Inequality Convex QP Solver & Full KKT Witness."""
    _validate_allowed_keys(
        params,
        frozenset({"H", "g", "A", "b", "A_eq", "b_eq", "max_iters"}),
        "convex_qp_active_set_kkt_witness",
    )
    if "H" not in params or "g" not in params:
        raise SemidefiniteKktDualityError(
            "convex_qp_active_set_kkt_witness requires 'H' and 'g'.",
            code="MISSING_FIELDS",
        )
    H = _parse_symmetric_matrix(params["H"], "H", max_dim=MAX_QP_N)
    n = H.shape[0]
    g = _parse_vector(params["g"], "g", max_len=MAX_QP_N)
    if g.shape[0] != n:
        raise SemidefiniteKktDualityError(f"Dimension mismatch: H is {n}x{n}, len(g)={g.shape[0]}.", code="SHAPE_ERROR")

    if "A" in params and params["A"] is not None:
        A = _parse_matrix(params["A"], "A", max_rows=MAX_QP_M_INEQ, max_cols=n, allow_empty_rows=True, expected_cols=n)
        if "b" not in params or params["b"] is None:
            raise SemidefiniteKktDualityError("Parameter 'b' is required when 'A' is provided.", code="MISSING_FIELDS")
        b = _parse_vector(params["b"], "b", max_len=MAX_QP_M_INEQ, allow_empty=(A.shape[0] == 0))
        if b.shape[0] != A.shape[0]:
            raise SemidefiniteKktDualityError(f"Shape mismatch: A has {A.shape[0]} rows, len(b)={b.shape[0]}.", code="SHAPE_ERROR")
    else:
        if "b" in params and params["b"] is not None and len(params["b"]) > 0:
            raise SemidefiniteKktDualityError("Parameter 'b' provided without 'A'.", code="MISSING_FIELDS")
        A = np.zeros((0, n), dtype=np.float64)
        b = np.zeros(0, dtype=np.float64)

    if "A_eq" in params and params["A_eq"] is not None:
        A_eq = _parse_matrix(params["A_eq"], "A_eq", max_rows=MAX_QP_M_EQ, max_cols=n, allow_empty_rows=True, expected_cols=n)
        if "b_eq" not in params or params["b_eq"] is None:
            raise SemidefiniteKktDualityError("Parameter 'b_eq' is required when 'A_eq' is provided.", code="MISSING_FIELDS")
        b_eq = _parse_vector(params["b_eq"], "b_eq", max_len=MAX_QP_M_EQ, allow_empty=(A_eq.shape[0] == 0))
        if b_eq.shape[0] != A_eq.shape[0]:
            raise SemidefiniteKktDualityError(f"Shape mismatch: A_eq has {A_eq.shape[0]} rows, len(b_eq)={b_eq.shape[0]}.", code="SHAPE_ERROR")
    else:
        if "b_eq" in params and params["b_eq"] is not None and len(params["b_eq"]) > 0:
            raise SemidefiniteKktDualityError("Parameter 'b_eq' provided without 'A_eq'.", code="MISSING_FIELDS")
        A_eq = np.zeros((0, n), dtype=np.float64)
        b_eq = np.zeros(0, dtype=np.float64)

    max_iters = _assert_int_range(params.get("max_iters", MAX_QP_ITERS), 1, MAX_QP_ITERS, "max_iters")

    t0 = time.perf_counter()
    sol = solve_convex_qp(H, g, A, b, A_eq, b_eq, max_iters=max_iters)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    out: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "convex_qp_active_set_kkt_witness",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "n": n,
        "m_ineq": int(A.shape[0]),
        "m_eq": int(A_eq.shape[0]),
        "status": sol["status"],
        "method": sol["method"],
        "min_eig_H": sol["min_eig_H"],
        "iterations": sol.get("iterations", 0),
        "kkt_verified": bool(sol["kkt"].get("kkt_verified", False)),
        "kkt": sol["kkt"],
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if "x" in sol:
        out["x"] = sol["x"].tolist()
        out["lambda"] = sol["lam"].tolist()
        out["nu"] = sol["nu"].tolist()
        out["active_set"] = sol["active_set"]
        out["primal_obj"] = sol["kkt"]["primal_obj"]
        out["dual_obj"] = sol["kkt"]["dual_obj"]
        out["duality_gap"] = sol["kkt"]["duality_gap"]
    if "farkas_certificate" in sol:
        out["farkas_certificate"] = sol["farkas_certificate"]
    if "unbounded_ray" in sol:
        out["unbounded_ray"] = sol["unbounded_ray"]
        out["directional_slope"] = sol["directional_slope"]
    return out


# ---------------------------------------------------------------------------
# 5. Action 5: Second-Order Cone Program (SOCP) via Jordan-Algebra NT IPM
#    & Epigraph SDP Embedding (General SOCP, Min-Enclosing-Ball & Robust LS)
# ---------------------------------------------------------------------------


def _soc_det(u: np.ndarray) -> float:
    """Cancellation-free Lorentz determinant u_0^2 - ||u_1||_2^2 = (u_0 - ||u_1||)(u_0 + ||u_1||)."""
    if u.shape[0] == 1:
        return float(u[0] * u[0])
    nrm = float(np.linalg.norm(u[1:]))
    return float((float(u[0]) - nrm) * (float(u[0]) + nrm))


def _soc_jordan_prod(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty_like(u)
    out[0] = float(np.dot(u, v))
    if u.shape[0] > 1:
        out[1:] = u[0] * v[1:] + v[0] * u[1:]
    return out


def _soc_arrow_solve(u: np.ndarray, d: np.ndarray, *, det_override: float | None = None) -> np.ndarray:
    """Exact O(q) inverse of Jordan arrow operator: solve u o v = d for u in int(Q_q)."""
    u0 = float(u[0])
    if u.shape[0] == 1:
        return np.array([float(d[0]) / max(u0, 1e-30)], dtype=np.float64)
    det_u = det_override if (det_override is not None and det_override > 0.0) else _soc_det(u)
    det_u = max(det_u, 1e-30)
    u0_safe = max(u0, 1e-30)
    v0 = (u0_safe * float(d[0]) - float(np.dot(u[1:], d[1:]))) / det_u
    out = np.empty_like(d)
    out[0] = v0
    out[1:] = (d[1:] - v0 * u[1:]) / u0_safe
    return out


def _soc_nt_scaling(s: np.ndarray, z: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    """Compute Nesterov-Todd scaling parameters (eta, w0_bar, w1_bar, lam, det_lam) for Q_q.

    Uses the cancellation-free closed form for lambda = W^{-1} s = W z:
      lam_0 = (det(s) det(z))^{1/4} * gamma
      lam_1 = (det(s) det(z))^{1/4} * ((z_bar_0 + gamma) s_bar_1 + (s_bar_0 + gamma) z_bar_1) / (2 gamma (1 + w0))
    which guarantees lam_0 > 0 and det(lam) = sqrt(det(s) det(z)) with zero cancellation!
    """
    det_s = max(_soc_det(s), 1e-30)
    det_z = max(_soc_det(z), 1e-30)
    sqrt_ds = math.sqrt(det_s)
    sqrt_dz = math.sqrt(det_z)
    eta = math.sqrt(sqrt_ds / sqrt_dz)
    det_lam = sqrt_ds * sqrt_dz
    scale_lam = math.sqrt(det_lam)

    if s.shape[0] == 1:
        lam = np.array([scale_lam], dtype=np.float64)
        return eta, 1.0, np.zeros(0, dtype=np.float64), lam, det_lam

    s_bar = s / sqrt_ds
    z_bar = z / sqrt_dz
    s_dot_z_bar = max(1.0, float(np.dot(s_bar, z_bar)))
    gamma = math.sqrt(0.5 * (1.0 + s_dot_z_bar))
    w0 = max(1.0, (float(s_bar[0]) + float(z_bar[0])) / (2.0 * gamma))
    w1 = (s_bar[1:] - z_bar[1:]) / (2.0 * gamma)

    lam = np.empty_like(s)
    lam[0] = scale_lam * gamma
    denom = 2.0 * gamma * (1.0 + w0)
    lam[1:] = scale_lam * (((float(z_bar[0]) + gamma) * s_bar[1:] + (float(s_bar[0]) + gamma) * z_bar[1:]) / denom)
    return eta, w0, w1, lam, det_lam


def _soc_apply_W_inv(eta: float, w0: float, w1: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Apply W^{-1} to a 1D vector or 2D matrix (along axis 0) in O(q) flops."""
    inv_eta = 1.0 / eta
    if w1.size == 0:
        return vec * inv_eta
    if vec.ndim == 1:
        v0 = float(vec[0])
        v1 = vec[1:]
        dot_w1_v1 = float(np.dot(w1, v1))
        out = np.empty_like(vec)
        out[0] = inv_eta * (w0 * v0 - dot_w1_v1)
        out[1:] = inv_eta * (-v0 * w1 + v1 + (dot_w1_v1 / (1.0 + w0)) * w1)
        return out
    # 2D matrix (q, cols)
    v0 = vec[0:1, :]
    v1 = vec[1:, :]
    dot_w1_v1 = w1[None, :] @ v1  # (1, cols)
    out = np.empty_like(vec)
    out[0:1, :] = inv_eta * (w0 * v0 - dot_w1_v1)
    out[1:, :] = inv_eta * (-w1[:, None] * v0 + v1 + (w1[:, None] @ dot_w1_v1) / (1.0 + w0))
    return out


def _soc_max_step_single(u: np.ndarray, du: np.ndarray) -> float:
    """Exact cancellation-free max alpha in (0, 1] such that u + alpha * du in Q_q."""
    alpha = 1.0
    du0 = float(du[0])
    u0 = float(u[0])
    if du0 < -1e-30:
        alpha = min(alpha, -u0 / du0)
    if u.shape[0] == 1:
        return max(0.0, alpha)

    c = _soc_det(u)
    b = u0 * du0 - float(np.dot(u[1:], du[1:]))
    a = _soc_det(du)

    if abs(a) <= 1e-30:
        if b < -1e-30:
            alpha = min(alpha, -c / (2.0 * b))
    elif a < 0.0:
        disc = max(0.0, b * b - a * c)
        sq = math.sqrt(disc)
        if b >= 0.0:
            root = (-b - sq) / a
        else:
            root = c / (sq - b)
        if root >= 0.0:
            alpha = min(alpha, root)
    else:
        if b < 0.0:
            disc = b * b - a * c
            if disc >= 0.0:
                sq = math.sqrt(disc)
                root = c / (-b + sq)
                if root >= 0.0:
                    alpha = min(alpha, root)
    return max(0.0, alpha)


def verify_socp_kkt_witness(
    c: np.ndarray,
    cones: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    G: np.ndarray,
    h: np.ndarray,
    x: np.ndarray,
    dual_w: Sequence[float],
    dual_z: Sequence[np.ndarray],
    nu: np.ndarray,
    *,
    tol: float = SOCP_VERIFY_TOL,
) -> dict[str, Any]:
    """Independently audit all SOCP primal/dual cone norms, stationarity & strong duality."""
    m_eq = G.shape[0]
    eq_viol = float(np.max(np.abs(G @ x - h))) if m_eq > 0 else 0.0

    max_primal_cone_viol = 0.0
    max_dual_cone_viol = 0.0
    max_comp_slack = 0.0
    dual_stat = -c.copy()
    if m_eq > 0:
        dual_stat = dual_stat - G.T @ nu
    dual_obj = -float(h @ nu) if m_eq > 0 else 0.0

    cone_margins: list[dict[str, float]] = []
    for k, (Ak, bk, dk, gammak) in enumerate(cones):
        wk = float(dual_w[k])
        zk = np.asarray(dual_z[k], dtype=np.float64)
        s0 = float(dk @ x + gammak)
        s1 = (Ak @ x + bk) if Ak.shape[0] > 0 else np.zeros(0, dtype=np.float64)
        s1_norm = float(np.linalg.norm(s1))
        z1_norm = float(np.linalg.norm(zk))

        p_viol = max(0.0, s1_norm - s0)
        d_viol = max(0.0, z1_norm - wk)
        comp = abs(wk * s0 + float(np.dot(zk, s1)))

        max_primal_cone_viol = max(max_primal_cone_viol, p_viol)
        max_dual_cone_viol = max(max_dual_cone_viol, d_viol)
        max_comp_slack = max(max_comp_slack, comp)

        dual_stat = dual_stat + wk * dk
        if Ak.shape[0] > 0:
            dual_stat = dual_stat + Ak.T @ zk
        dual_obj -= wk * gammak + float(np.dot(zk, bk))

        cone_margins.append({
            "primal_slack_margin": s0 - s1_norm,
            "dual_norm_margin": wk - z1_norm,
            "dual_w": wk,
            "dual_z_norm": z1_norm,
            "complementarity": comp,
        })

    dual_stat_inf = float(np.max(np.abs(dual_stat)))
    primal_obj = float(c @ x)
    duality_gap = abs(primal_obj - dual_obj)

    p_cone_ok = max_primal_cone_viol < tol
    p_eq_ok = eq_viol < tol
    d_cone_ok = max_dual_cone_viol < tol
    d_stat_ok = dual_stat_inf < tol
    gap_ok = duality_gap < tol
    comp_ok = max_comp_slack < tol
    kkt_verified = bool(p_cone_ok and p_eq_ok and d_cone_ok and d_stat_ok and gap_ok and comp_ok)

    return {
        "kkt_verified": kkt_verified,
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "duality_gap": duality_gap,
        "primal_cone_violation": max_primal_cone_viol,
        "primal_eq_violation": eq_viol,
        "dual_cone_violation": max_dual_cone_viol,
        "dual_stationarity_inf": dual_stat_inf,
        "max_complementarity": max_comp_slack,
        "cone_margins": cone_margins,
        "checks": {
            "primal_cone_feasible": p_cone_ok,
            "primal_eq_feasible": p_eq_ok,
            "dual_norm_cone_feasible": d_cone_ok,
            "dual_stationarity_ok": d_stat_ok,
            "zero_duality_gap_ok": gap_ok,
            "complementary_slackness_ok": comp_ok,
        },
        "tol": tol,
    }


def _solve_socp_jordan_ipm(
    c: np.ndarray,
    cones: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    G: np.ndarray,
    h: np.ndarray,
    *,
    tol: float = DEFAULT_SOCP_TOL,
    max_iters: int = MAX_SOCP_ITERS,
) -> dict[str, Any]:
    """Euclidean Jordan-Algebra Nesterov-Todd Mehrotra Interior-Point SOCP Solver.

    Solves:
      min c^T x  s.t.  G x = h,  H_k x + s_k = f_k,  s_k in Q_{q_k}
    where H_k = -[d_k^T; A_k], f_k = [gamma_k; b_k].
    """
    n = c.shape[0]
    K_num = len(cones)
    m_eq = G.shape[0]

    # Build per-cone H_k (q_k, n) and f_k (q_k,)
    H_list: list[np.ndarray] = []
    f_list: list[np.ndarray] = []
    q_dims: list[int] = []
    for Ak, bk, dk, gammak in cones:
        pk = Ak.shape[0]
        qk = 1 + pk
        Hk = np.zeros((qk, n), dtype=np.float64)
        Hk[0, :] = -dk
        if pk > 0:
            Hk[1:, :] = -Ak
        fk = np.zeros(qk, dtype=np.float64)
        fk[0] = float(gammak)
        if pk > 0:
            fk[1:] = bk
        H_list.append(Hk)
        f_list.append(fk)
        q_dims.append(qk)

    # Strictly interior initial point s_k = alpha_0 e_k, z_k = alpha_0 e_k
    scale_f = max([1.0] + [float(np.linalg.norm(fk)) for fk in f_list])
    scale_c = max(1.0, float(np.linalg.norm(c)))
    x = np.zeros(n, dtype=np.float64)
    nu = np.zeros(m_eq, dtype=np.float64)
    s_list = [np.zeros(qk, dtype=np.float64) for qk in q_dims]
    z_list = [np.zeros(qk, dtype=np.float64) for qk in q_dims]
    for k in range(K_num):
        s_list[k][0] = max(1.0, scale_f)
        z_list[k][0] = max(1.0, scale_c)

    status = "max_iters"
    iters_done = 0
    best_snap: tuple[float, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]] | None = None

    for it in range(1, max_iters + 1):
        iters_done = it
        # Residuals:
        # r_x = c + G^T nu + sum H_k^T z_k
        # r_y = G x - h
        # r_z_k = H_k x + s_k - f_k
        r_x = c + (G.T @ nu if m_eq > 0 else 0.0)
        for k in range(K_num):
            r_x = r_x + H_list[k].T @ z_list[k]
        r_y = (G @ x - h) if m_eq > 0 else np.zeros(0, dtype=np.float64)
        r_z_list = [H_list[k] @ x + s_list[k] - f_list[k] for k in range(K_num)]

        s_dot_z = sum(float(np.dot(s_list[k], z_list[k])) for k in range(K_num))
        mu = s_dot_z / float(K_num)
        p_obj = float(c @ x)
        d_obj = -(float(h @ nu) if m_eq > 0 else 0.0) - sum(float(np.dot(f_list[k], z_list[k])) for k in range(K_num))
        gap = abs(p_obj - d_obj)

        rx_err = float(np.max(np.abs(r_x)))
        ry_err = float(np.max(np.abs(r_y))) if m_eq > 0 else 0.0
        rz_err = max(float(np.max(np.abs(rz))) for rz in r_z_list)
        err_score = max(rx_err, ry_err, rz_err, gap)
        if best_snap is None or err_score < best_snap[0]:
            best_snap = (
                err_score,
                x.copy(),
                nu.copy(),
                [sk.copy() for sk in s_list],
                [zk.copy() for zk in z_list],
            )

        if rx_err <= tol and ry_err <= tol and rz_err <= tol and gap <= tol and mu <= max(tol, 1e-12):
            status = "optimal"
            break

        if float(np.linalg.norm(x)) > 1e12 or not math.isfinite(mu):
            status = "diverged"
            break

        # Compute NT scalings & build normal equations matrix M = sum (W_k^{-1} H_k)^T (W_k^{-1} H_k)
        nt_params: list[tuple[float, float, np.ndarray]] = []
        lam_list: list[np.ndarray] = []
        det_lam_list: list[float] = []
        Winv_H_list: list[np.ndarray] = []
        Winv_rz_list: list[np.ndarray] = []
        M = np.zeros((n, n), dtype=np.float64)

        for k in range(K_num):
            eta, w0, w1, lam_k, det_lam_k = _soc_nt_scaling(s_list[k], z_list[k])
            nt_params.append((eta, w0, w1))
            lam_list.append(lam_k)
            det_lam_list.append(det_lam_k)
            Winv_Hk = _soc_apply_W_inv(eta, w0, w1, H_list[k])
            Winv_H_list.append(Winv_Hk)
            Winv_rz_list.append(_soc_apply_W_inv(eta, w0, w1, r_z_list[k]))
            M = M + Winv_Hk.T @ Winv_Hk

        M = _sym(M)
        diag_scale = max(1.0, float(np.max(np.abs(np.diag(M)))))

        if m_eq == 0:
            L_M: np.ndarray | None = None
            reg_M = 0.0
            for reg in (0.0, 1e-15, 1e-13, 1e-11, 1e-9):
                try:
                    M_try = M if reg == 0.0 else M + (reg * diag_scale) * np.eye(n, dtype=np.float64)
                    L_M = np.linalg.cholesky(M_try)
                    reg_M = reg
                    break
                except np.linalg.LinAlgError:
                    L_M = None

            def _solve_sys(rhs_top: np.ndarray, _rhs_bot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                if L_M is not None:
                    dx_s = _cho_solve_spd(L_M, rhs_top)
                    if reg_M == 0.0:
                        res = rhs_top - M @ dx_s
                        dx_s = dx_s + _cho_solve_spd(L_M, res)
                    return dx_s, np.zeros(0, dtype=np.float64)
                dx_s, *_ = np.linalg.lstsq(M, rhs_top, rcond=1e-14)
                return dx_s, np.zeros(0, dtype=np.float64)
        else:
            K_mat = np.zeros((n + m_eq, n + m_eq), dtype=np.float64)
            K_mat[:n, :n] = M + (1e-15 * diag_scale) * np.eye(n, dtype=np.float64)
            K_mat[:n, n:] = G.T
            K_mat[n:, :n] = G
            K_mat[n:, n:] = -1e-15 * np.eye(m_eq, dtype=np.float64)

            def _solve_sys(rhs_top: np.ndarray, rhs_bot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                rhs_v = np.concatenate([rhs_top, rhs_bot])
                try:
                    sol_v = np.linalg.solve(K_mat, rhs_v)
                    res_v = rhs_v - K_mat @ sol_v
                    sol_v = sol_v + np.linalg.solve(K_mat, res_v)
                except np.linalg.LinAlgError:
                    sol_v, *_ = np.linalg.lstsq(K_mat, rhs_v, rcond=1e-14)
                return sol_v[:n], sol_v[n:]

        # Predictor (affine scaling): rho_k_aff = -lam_k
        rhs_x_aff = -r_x.copy()
        for k in range(K_num):
            rhs_x_aff = rhs_x_aff - Winv_H_list[k].T @ (-lam_list[k] + Winv_rz_list[k])
        dx_aff, dnu_aff = _solve_sys(rhs_x_aff, -r_y)

        ds_aff_list: list[np.ndarray] = []
        dz_aff_list: list[np.ndarray] = []
        ds_til_aff_list: list[np.ndarray] = []
        dz_til_aff_list: list[np.ndarray] = []
        alpha_p_aff = 1.0
        alpha_d_aff = 1.0

        for k in range(K_num):
            eta, w0, w1 = nt_params[k]
            ds_k = -r_z_list[k] - H_list[k] @ dx_aff
            ds_til_k = _soc_apply_W_inv(eta, w0, w1, ds_k)
            dz_til_k = -lam_list[k] - ds_til_k
            dz_k = _soc_apply_W_inv(eta, w0, w1, dz_til_k)
            ds_aff_list.append(ds_k)
            dz_aff_list.append(dz_k)
            ds_til_aff_list.append(ds_til_k)
            dz_til_aff_list.append(dz_til_k)
            alpha_p_aff = min(alpha_p_aff, _soc_max_step_single(s_list[k], ds_k))
            alpha_d_aff = min(alpha_d_aff, _soc_max_step_single(z_list[k], dz_k))

        mu_aff = sum(
            float(np.dot(s_list[k] + alpha_p_aff * ds_aff_list[k], z_list[k] + alpha_d_aff * dz_aff_list[k]))
            for k in range(K_num)
        ) / float(K_num)
        mu_ratio = max(0.0, min(1.0, mu_aff / max(mu, 1e-30)))
        exp_m = 3.0 if min(alpha_p_aff, alpha_d_aff) > 0.35 else 2.0
        sigma = min(0.9, mu_ratio ** exp_m)

        # Corrector step (exact Jordan arrow inverse, reusing M factorization!)
        rho_corr_list: list[np.ndarray] = []
        rhs_x_corr = -r_x.copy()
        for k in range(K_num):
            e_k = np.zeros(q_dims[k], dtype=np.float64)
            e_k[0] = 1.0
            ds_rhs = sigma * mu * e_k - _soc_jordan_prod(lam_list[k], lam_list[k]) - _soc_jordan_prod(ds_til_aff_list[k], dz_til_aff_list[k])
            rho_k = _soc_arrow_solve(lam_list[k], ds_rhs, det_override=det_lam_list[k])
            rho_corr_list.append(rho_k)
            rhs_x_corr = rhs_x_corr - Winv_H_list[k].T @ (rho_k + Winv_rz_list[k])

        dx, dnu = _solve_sys(rhs_x_corr, -r_y)
        ds_list: list[np.ndarray] = []
        dz_list: list[np.ndarray] = []
        alpha_p_max = 1.0
        alpha_d_max = 1.0
        for k in range(K_num):
            eta, w0, w1 = nt_params[k]
            ds_k = -r_z_list[k] - H_list[k] @ dx
            ds_til_k = _soc_apply_W_inv(eta, w0, w1, ds_k)
            dz_til_k = rho_corr_list[k] - ds_til_k
            dz_k = _soc_apply_W_inv(eta, w0, w1, dz_til_k)
            ds_list.append(ds_k)
            dz_list.append(dz_k)
            alpha_p_max = min(alpha_p_max, _soc_max_step_single(s_list[k], ds_k))
            alpha_d_max = min(alpha_d_max, _soc_max_step_single(z_list[k], dz_k))

        tau = 0.99
        alpha_p = min(1.0, tau * alpha_p_max)
        alpha_d = min(1.0, tau * alpha_d_max)

        # Backtrack safeguard verifying strict interiority of every cone
        for _ in range(10):
            if all(
                (s_list[k][0] + alpha_p * ds_list[k][0] > 0.0)
                and (_soc_det(s_list[k] + alpha_p * ds_list[k]) > 0.0)
                for k in range(K_num)
            ):
                break
            alpha_p *= 0.7
        else:
            status = "numerical_boundary"
            break

        for _ in range(10):
            if all(
                (z_list[k][0] + alpha_d * dz_list[k][0] > 0.0)
                and (_soc_det(z_list[k] + alpha_d * dz_list[k]) > 0.0)
                for k in range(K_num)
            ):
                break
            alpha_d *= 0.7
        else:
            status = "numerical_boundary"
            break

        x = x + alpha_p * dx
        nu = nu + alpha_d * dnu
        s_list = [s_list[k] + alpha_p * ds_list[k] for k in range(K_num)]
        z_list = [z_list[k] + alpha_d * dz_list[k] for k in range(K_num)]

        if alpha_p < 1e-13 and alpha_d < 1e-13:
            status = "step_stalled"
            break

    if best_snap is not None:
        r_x_f = c + (G.T @ nu if m_eq > 0 else 0.0)
        for k in range(K_num):
            r_x_f = r_x_f + H_list[k].T @ z_list[k]
        r_y_f = (G @ x - h) if m_eq > 0 else np.zeros(0, dtype=np.float64)
        rz_f = max(float(np.max(np.abs(H_list[k] @ x + s_list[k] - f_list[k]))) for k in range(K_num))
        p_f = float(c @ x)
        d_f = -(float(h @ nu) if m_eq > 0 else 0.0) - sum(float(np.dot(f_list[k], z_list[k])) for k in range(K_num))
        cur_score = max(float(np.max(np.abs(r_x_f))), float(np.max(np.abs(r_y_f))) if m_eq > 0 else 0.0, rz_f, abs(p_f - d_f))
        if best_snap[0] < cur_score:
            _, x, nu, s_list, z_list = best_snap

    dual_w = [float(zk[0]) for zk in z_list]
    dual_z = [zk[1:].copy() if zk.shape[0] > 1 else np.zeros(0, dtype=np.float64) for zk in z_list]
    kkt = verify_socp_kkt_witness(c, cones, G, h, x, dual_w, dual_z, nu)
    return {
        "status": "optimal" if kkt["kkt_verified"] else status,
        "method": "jordan_algebra_nt_mehrotra_ipm",
        "iterations": iters_done,
        "x": x,
        "dual_w": dual_w,
        "dual_z": dual_z,
        "nu": nu,
        "kkt": kkt,
    }


def _solve_socp_via_sdp_epigraph(
    c: np.ndarray,
    cones: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    *,
    direction: str = "hkm",
    tol: float = DEFAULT_SDP_TOL,
    max_iters: int = MAX_SDP_ITERS,
) -> dict[str, Any]:
    """Solve inequality-form SOCP via exact Arrowhead Epigraph SDP Embedding.

    Embeds ||A_k x + b_k||_2 <= d_k^T x + gamma_k as LMI block:
      M_k(x) = [[d_k^T x + gamma_k, (A_k x + b_k)^T], [A_k x + b_k, (d_k^T x + gamma_k) I]] >= 0
    in Dual SDP form: max (-c)^T x  s.t.  sum_j x_j A_sdp_j + S = C_sdp, S >= 0.
    Extracts exact SOCP dual norm certificate (w_k = alpha_k + tr(W_k), z_k = 2 v_k)
    directly from the Primal SDP solution X* >= 0!
    """
    n = c.shape[0]
    block_sizes = [1 + Ak.shape[0] for Ak, _, _, _ in cones]
    total_dim = sum(block_sizes)
    if total_dim > MAX_SOCP_SDP_EMBED_DIM:
        raise SemidefiniteKktDualityError(
            f"Epigraph SDP embedding total dimension {total_dim} exceeds cap {MAX_SOCP_SDP_EMBED_DIM}. Use method='jordan_ipm'.",
            code="DIMENSION_CAP_EXCEEDED",
        )

    C_sdp = np.zeros((total_dim, total_dim), dtype=np.float64)
    A_sdp_list = [np.zeros((total_dim, total_dim), dtype=np.float64) for _ in range(n)]

    offset = 0
    for (Ak, bk, dk, gammak), qk in zip(cones, block_sizes):
        pk = qk - 1
        # Constant block M_k(0)
        C_sdp[offset, offset] = gammak
        if pk > 0:
            C_sdp[offset, offset + 1 : offset + qk] = bk
            C_sdp[offset + 1 : offset + qk, offset] = bk
            for r in range(pk):
                C_sdp[offset + 1 + r, offset + 1 + r] = gammak
        # Linear blocks -dM_k / dx_j
        for j in range(n):
            dj = float(dk[j])
            A_sdp_list[j][offset, offset] = -dj
            if pk > 0:
                col_j = Ak[:, j]
                A_sdp_list[j][offset, offset + 1 : offset + qk] = -col_j
                A_sdp_list[j][offset + 1 : offset + qk, offset] = -col_j
                for r in range(pk):
                    A_sdp_list[j][offset + 1 + r, offset + 1 + r] = -dj
        offset += qk

    b_sdp = -c.copy()
    sdp_sol = solve_sdp_primal_dual(C_sdp, A_sdp_list, b_sdp, direction=direction, tol=tol, max_iters=max_iters)
    x_star = sdp_sol["y"]
    X_sdp = sdp_sol["X"]

    # Extract exact SOCP dual cone variables from diagonal blocks of X_sdp >= 0
    dual_w: list[float] = []
    dual_z: list[np.ndarray] = []
    offset = 0
    for qk in block_sizes:
        pk = qk - 1
        blk = X_sdp[offset : offset + qk, offset : offset + qk]
        alpha_k = float(blk[0, 0])
        if pk > 0:
            v_k = blk[1:, 0]
            W_k = blk[1:, 1:]
            wk = alpha_k + float(np.trace(W_k))
            zk = 2.0 * v_k
        else:
            wk = alpha_k
            zk = np.zeros(0, dtype=np.float64)
        dual_w.append(wk)
        dual_z.append(zk)
        offset += qk

    G_empty = np.zeros((0, n), dtype=np.float64)
    h_empty = np.zeros(0, dtype=np.float64)
    nu_empty = np.zeros(0, dtype=np.float64)
    kkt = verify_socp_kkt_witness(c, cones, G_empty, h_empty, x_star, dual_w, dual_z, nu_empty)
    return {
        "status": "optimal" if kkt["kkt_verified"] else sdp_sol["status"],
        "method": f"epigraph_sdp_embedding_{direction}",
        "iterations": sdp_sol["iterations"],
        "sdp_embed_dim": total_dim,
        "sdp_kkt": sdp_sol["kkt"],
        "x": x_star,
        "dual_w": dual_w,
        "dual_z": dual_z,
        "nu": nu_empty,
        "kkt": kkt,
    }


def _ball_from_boundary(B: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Exact minimum enclosing sphere of k <= d + 1 boundary points in R^d."""
    k = len(B)
    if k == 0:
        raise SemidefiniteKktDualityError("Empty boundary set in Welzl solver.", code="INTERNAL_ERROR")
    if k == 1:
        return B[0].copy(), 0.0
    if k == 2:
        c = 0.5 * (B[0] + B[1])
        r = 0.5 * float(np.linalg.norm(B[0] - B[1]))
        return c, r

    # Try circumsphere of all k points: (U U^T) alpha = 0.5 diag(U U^T)
    q0 = B[0]
    U = np.vstack([B[j] - q0 for j in range(1, k)])  # (k-1, d)
    G_mat = U @ U.T
    try:
        # Check conditioning before solving circumsphere
        eigs = np.linalg.eigvalsh(_sym(G_mat))
        if float(eigs[0]) > 1e-12 * max(1.0, float(eigs[-1])):
            alpha = np.linalg.solve(G_mat, 0.5 * np.diag(G_mat))
            c = q0 + U.T @ alpha
            r = max(float(np.linalg.norm(c - q)) for q in B)
            return c, r
    except np.linalg.LinAlgError:
        pass

    # Affinely dependent boundary points: best enclosing ball over strict subsets
    best_c = B[0].copy()
    best_r = float("inf")
    for drop_i in range(k):
        sub = [B[j] for j in range(k) if j != drop_i]
        c_sub, r_sub = _ball_from_boundary(sub)
        if float(np.linalg.norm(c_sub - B[drop_i])) <= r_sub + 1e-10 and r_sub < best_r:
            best_c, best_r = c_sub, r_sub
    return best_c, best_r


def _exact_welzl_meb(points: np.ndarray, *, seed: int = DEFAULT_SEED) -> tuple[np.ndarray, float]:
    """Deterministic seeded Welzl algorithm for exact Minimum Enclosing Ball (N <= 48, d <= 8)."""
    N, d = points.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    pts = [points[i].copy() for i in perm]

    def _recurse(idx: int, boundary: list[np.ndarray]) -> tuple[np.ndarray, float]:
        if idx == 0 or len(boundary) == d + 1:
            if not boundary:
                return np.zeros(d, dtype=np.float64), 0.0
            return _ball_from_boundary(boundary)
        p = pts[idx - 1]
        c, r = _recurse(idx - 1, boundary)
        if boundary or idx > 1:
            if float(np.linalg.norm(p - c)) <= r + 1e-10:
                return c, r
        return _recurse(idx - 1, boundary + [p])

    return _recurse(N, [])


def socp_robust_ellipsoidal_cert_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: SOCP Solver (General SOCP, Min-Enclosing-Ball & Robust Least-Squares)."""
    _validate_allowed_keys(
        params,
        frozenset({
            "mode",
            "method",
            "direction",
            "tol",
            "max_iters",
            "seed",
            # general_socp fields
            "c",
            "cones",
            "G",
            "h",
            # min_enclosing_ball fields
            "points",
            # robust_least_squares fields
            "A",
            "b",
            "rho",
            "F",
        }),
        "socp_robust_ellipsoidal_cert",
    )
    mode = params.get("mode", "general_socp")
    if not isinstance(mode, str) or mode not in ("general_socp", "min_enclosing_ball", "robust_least_squares"):
        raise SemidefiniteKktDualityError(
            "mode must be 'general_socp', 'min_enclosing_ball', or 'robust_least_squares'.",
            code="INVALID_OPTION",
        )
    method = params.get("method", "jordan_ipm")
    if not isinstance(method, str) or method not in ("jordan_ipm", "sdp_epigraph"):
        raise SemidefiniteKktDualityError("method must be 'jordan_ipm' or 'sdp_epigraph'.", code="INVALID_OPTION")
    direction = params.get("direction", "hkm")
    if not isinstance(direction, str) or direction.lower() not in ("hkm", "nt"):
        raise SemidefiniteKktDualityError("direction must be 'hkm' or 'nt'.", code="INVALID_OPTION")
    direction = direction.lower()
    tol = _assert_float_range(params.get("tol", DEFAULT_SOCP_TOL), 1e-13, 1e-4, "tol")
    max_iters = _assert_int_range(params.get("max_iters", MAX_SOCP_ITERS), 1, MAX_SOCP_ITERS, "max_iters")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Sub-mode 1: Minimum Enclosing Ball (MEB / 1-Center SOCP + Welzl)
    # ------------------------------------------------------------------
    if mode == "min_enclosing_ball":
        if "points" not in params:
            raise SemidefiniteKktDualityError("min_enclosing_ball requires 'points' (N x d matrix).", code="MISSING_FIELDS")
        pts = _parse_matrix(params["points"], "points", max_rows=MAX_SOCP_CONES, max_cols=MAX_SOCP_N - 1)
        N, d = pts.shape

        # Degenerate zero-diameter point cloud (all identical or N == 1)
        max_spread = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))
        if N == 1 or max_spread <= 1e-13:
            center = pts[0].copy()
            radius = 0.0
            dual_w = [1.0] + [0.0] * (N - 1)
            dual_z = [[0.0] * d for _ in range(N)]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return {
                "ok": True,
                "schema_version": SCHEMA_VERSION,
                "action": "socp_robust_ellipsoidal_cert",
                "mode": mode,
                "method": "analytical_degenerate_point",
                "tool_name": TOOL_NAME,
                "tool_number": TOOL_NUMBER,
                "engine_number": ENGINE_NUMBER,
                "num_points": N,
                "dim": d,
                "status": "optimal",
                "center": center.tolist(),
                "radius": radius,
                "dual_weights": dual_w,
                "dual_vectors": dual_z,
                "primal_obj": 0.0,
                "dual_obj": 0.0,
                "duality_gap": 0.0,
                "welzl_cross_check": {
                    "welzl_center": center.tolist(),
                    "welzl_radius": 0.0,
                    "center_diff_l2": 0.0,
                    "radius_diff": 0.0,
                    "parity_ok": True,
                },
                "kkt_verified": True,
                "elapsed_ms": elapsed_ms,
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        # Variables x = [c (d), r (1)], min r  s.t.  ||c - p_i||_2 <= r
        n_var = d + 1
        c_vec = np.zeros(n_var, dtype=np.float64)
        c_vec[d] = 1.0
        cones_meb: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        A_block = np.zeros((d, n_var), dtype=np.float64)
        A_block[:, :d] = np.eye(d, dtype=np.float64)
        d_vec = np.zeros(n_var, dtype=np.float64)
        d_vec[d] = 1.0
        for i in range(N):
            cones_meb.append((A_block, -pts[i].copy(), d_vec, 0.0))

        G_empty = np.zeros((0, n_var), dtype=np.float64)
        h_empty = np.zeros(0, dtype=np.float64)
        if method == "sdp_epigraph":
            sol = _solve_socp_via_sdp_epigraph(c_vec, cones_meb, direction=direction, tol=tol, max_iters=max_iters)
        else:
            sol = _solve_socp_jordan_ipm(c_vec, cones_meb, G_empty, h_empty, tol=tol, max_iters=max_iters)

        x_star = sol["x"]
        center = x_star[:d]
        radius = float(x_star[d])
        dual_w = sol["dual_w"]
        dual_z = sol["dual_z"]
        kkt = sol["kkt"]

        # Exact KKT dual-primal polish for MEB: by SOCP complementarity z_i = w_i (p_i - c*) / r*
        # and dual balance sum z_i = 0, the exact optimal center satisfies c* = sum w_i p_i
        # (improving flat-normal center precision from O(sqrt(gap)) to O(gap)!).
        w_arr = np.maximum(np.asarray(dual_w, dtype=np.float64), 0.0)
        w_sum_raw = float(np.sum(w_arr))
        if w_sum_raw > 0.0:
            w_norm = w_arr / w_sum_raw
            c_pol = w_norm @ pts
            dists_pol = np.linalg.norm(pts - c_pol[None, :], axis=1)
            r_pol = float(np.max(dists_pol))
            if r_pol > 1e-14 and r_pol <= radius + 1e-10:
                z_pol = [w_norm[i] * ((pts[i] - c_pol) / r_pol) for i in range(N)]
                x_pol = np.concatenate([c_pol, np.array([r_pol], dtype=np.float64)])
                kkt_pol = verify_socp_kkt_witness(c_vec, cones_meb, G_empty, h_empty, x_pol, w_norm.tolist(), z_pol, sol["nu"])
                if kkt_pol["kkt_verified"] and kkt_pol["duality_gap"] <= max(kkt["duality_gap"], 1e-10):
                    x_star = x_pol
                    center = c_pol
                    radius = r_pol
                    dual_w = w_norm.tolist()
                    dual_z = z_pol
                    kkt = kkt_pol

        # Exact MEB dual certificate metrics: sum w_i = 1, sum z_i = 0, ||z_i||_2 <= w_i, sum z_i^T p_i == radius
        sum_w = float(sum(dual_w))
        sum_z = np.sum(np.vstack(dual_z), axis=0)
        sum_z_norm = float(np.linalg.norm(sum_z))
        max_dist = float(np.max(np.linalg.norm(pts - center[None, :], axis=1)))
        support_indices = [i for i in range(N) if dual_w[i] > 1e-5]

        welzl_info: dict[str, Any] | None = None
        welzl_ok = True
        if d <= 8 and N <= MAX_SOCP_CONES:
            w_c, w_r = _exact_welzl_meb(pts, seed=seed)
            c_diff = float(np.linalg.norm(center - w_c))
            r_diff = abs(radius - w_r)
            welzl_ok = bool(c_diff < 1e-6 and r_diff < 1e-7)
            welzl_info = {
                "welzl_center": w_c.tolist(),
                "welzl_radius": w_r,
                "center_diff_l2": c_diff,
                "radius_diff": r_diff,
                "parity_ok": welzl_ok,
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "action": "socp_robust_ellipsoidal_cert",
            "mode": mode,
            "method": sol["method"],
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "engine_number": ENGINE_NUMBER,
            "num_points": N,
            "dim": d,
            "status": sol["status"],
            "iterations": sol["iterations"],
            "center": center.tolist(),
            "radius": radius,
            "max_point_distance": max_dist,
            "support_indices": support_indices,
            "dual_weights": dual_w,
            "dual_vectors": [z.tolist() for z in dual_z],
            "dual_simplex_sum": sum_w,
            "dual_balance_norm": sum_z_norm,
            "primal_obj": kkt["primal_obj"],
            "dual_obj": kkt["dual_obj"],
            "duality_gap": kkt["duality_gap"],
            "welzl_cross_check": welzl_info,
            "kkt_verified": bool(kkt["kkt_verified"] and welzl_ok),
            "kkt": kkt,
            "elapsed_ms": elapsed_ms,
            "base_weight_mutation": 0.0,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # ------------------------------------------------------------------
    # Sub-mode 2: Robust Least Squares min ||A x - b||_2 + rho ||F x||_2
    # ------------------------------------------------------------------
    if mode == "robust_least_squares":
        if "A" not in params or "b" not in params:
            raise SemidefiniteKktDualityError("robust_least_squares requires 'A' and 'b'.", code="MISSING_FIELDS")
        A_ls = _parse_matrix(params["A"], "A", max_rows=MAX_SOCP_CONE_DIM - 1, max_cols=MAX_SOCP_N - 2)
        m_ls, n_ls = A_ls.shape
        b_ls = _parse_vector(params["b"], "b", max_len=MAX_SOCP_CONE_DIM - 1)
        if b_ls.shape[0] != m_ls:
            raise SemidefiniteKktDualityError(f"Shape mismatch: A has {m_ls} rows, len(b)={b_ls.shape[0]}.", code="SHAPE_ERROR")
        rho = _assert_float_range(params.get("rho", 0.5), 0.0, 1e6, "rho")
        if "F" in params and params["F"] is not None:
            F_ls = _parse_matrix(params["F"], "F", max_rows=MAX_SOCP_CONE_DIM - 1, max_cols=n_ls, expected_cols=n_ls)
        else:
            F_ls = np.eye(n_ls, dtype=np.float64)
        p_ls = F_ls.shape[0]

        # Variables y = [x (n_ls), t1 (1), t2 (1)] if rho > 0, else [x (n_ls), t1 (1)]
        if rho == 0.0:
            n_var = n_ls + 1
            c_vec = np.zeros(n_var, dtype=np.float64)
            c_vec[n_ls] = 1.0
            A1 = np.zeros((m_ls, n_var), dtype=np.float64)
            A1[:, :n_ls] = A_ls
            d1 = np.zeros(n_var, dtype=np.float64)
            d1[n_ls] = 1.0
            cones_rls = [(A1, -b_ls, d1, 0.0)]
        else:
            n_var = n_ls + 2
            c_vec = np.zeros(n_var, dtype=np.float64)
            c_vec[n_ls] = 1.0
            c_vec[n_ls + 1] = rho

            A1 = np.zeros((m_ls, n_var), dtype=np.float64)
            A1[:, :n_ls] = A_ls
            d1 = np.zeros(n_var, dtype=np.float64)
            d1[n_ls] = 1.0

            A2 = np.zeros((p_ls, n_var), dtype=np.float64)
            A2[:, :n_ls] = F_ls
            d2 = np.zeros(n_var, dtype=np.float64)
            d2[n_ls + 1] = 1.0
            cones_rls = [(A1, -b_ls, d1, 0.0), (A2, np.zeros(p_ls, dtype=np.float64), d2, 0.0)]

        G_empty = np.zeros((0, n_var), dtype=np.float64)
        h_empty = np.zeros(0, dtype=np.float64)
        if method == "sdp_epigraph":
            sol = _solve_socp_via_sdp_epigraph(c_vec, cones_rls, direction=direction, tol=tol, max_iters=max_iters)
        else:
            sol = _solve_socp_jordan_ipm(c_vec, cones_rls, G_empty, h_empty, tol=tol, max_iters=max_iters)

        y_star = sol["x"]
        x_star = y_star[:n_ls]
        res_vec = A_ls @ x_star - b_ls
        res_norm = float(np.linalg.norm(res_vec))
        Fx_vec = F_ls @ x_star
        Fx_norm = float(np.linalg.norm(Fx_vec))
        worst_case_obj = res_norm + rho * Fx_norm

        # Construct explicit worst-case spectral-norm perturbation Delta_A* with ||Delta_A*||_2 <= rho
        # such that ||(A + Delta_A* F) x* - b||_2 == ||A x* - b||_2 + rho ||F x*||_2!
        if res_norm > 1e-12:
            u_worst = res_vec / res_norm
        else:
            u_worst = np.zeros(m_ls, dtype=np.float64)
            u_worst[0] = 1.0
        if Fx_norm > 1e-12 and rho > 0.0:
            v_worst = Fx_vec / Fx_norm
            delta_M = rho * np.outer(u_worst, v_worst)  # spectral norm == rho
            perturbed_residual = float(np.linalg.norm((A_ls + delta_M @ F_ls) @ x_star - b_ls))
            delta_spectral_norm = float(np.linalg.norm(delta_M, ord=2))
        else:
            delta_M = np.zeros((m_ls, p_ls), dtype=np.float64)
            perturbed_residual = res_norm
            delta_spectral_norm = 0.0
        worst_case_attainment_err = abs(perturbed_residual - worst_case_obj)

        z1 = sol["dual_z"][0]
        z2 = sol["dual_z"][1] if rho > 0.0 else np.zeros(p_ls, dtype=np.float64)
        dual_cert_stat = float(np.max(np.abs(A_ls.T @ z1 + F_ls.T @ z2)))
        z1_norm = float(np.linalg.norm(z1))
        z2_norm = float(np.linalg.norm(z2))
        dual_obj_direct = float(np.dot(z1, b_ls))

        kkt = sol["kkt"]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "action": "socp_robust_ellipsoidal_cert",
            "mode": mode,
            "method": sol["method"],
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "engine_number": ENGINE_NUMBER,
            "m": m_ls,
            "n": n_ls,
            "rho": rho,
            "status": sol["status"],
            "iterations": sol["iterations"],
            "x": x_star.tolist(),
            "residual_norm": res_norm,
            "regularization_norm": Fx_norm,
            "worst_case_obj": worst_case_obj,
            "worst_case_perturbation_attainment": {
                "delta_spectral_norm": delta_spectral_norm,
                "perturbed_residual_norm": perturbed_residual,
                "attainment_error": worst_case_attainment_err,
                "attained_ok": bool(worst_case_attainment_err < 1e-8 and delta_spectral_norm <= rho + 1e-10),
            },
            "dual_norm_certificate": {
                "z1": z1.tolist(),
                "z2": z2.tolist(),
                "z1_norm": z1_norm,
                "z2_norm": z2_norm,
                "z1_bound": 1.0,
                "z2_bound": rho,
                "stationarity_inf": dual_cert_stat,
                "dual_obj": dual_obj_direct,
                "duality_gap": abs(worst_case_obj - dual_obj_direct),
            },
            "primal_obj": kkt["primal_obj"],
            "dual_obj": kkt["dual_obj"],
            "duality_gap": kkt["duality_gap"],
            "kkt_verified": bool(kkt["kkt_verified"] and worst_case_attainment_err < 1e-8),
            "kkt": kkt,
            "elapsed_ms": elapsed_ms,
            "base_weight_mutation": 0.0,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # ------------------------------------------------------------------
    # Sub-mode 3: General SOCP min c^T x s.t. ||A_k x + b_k||_2 <= d_k^T x + gamma_k, G x = h
    # ------------------------------------------------------------------
    if "c" not in params or "cones" not in params:
        raise SemidefiniteKktDualityError("general_socp requires 'c' and 'cones'.", code="MISSING_FIELDS")
    c_vec = _parse_vector(params["c"], "c", max_len=MAX_SOCP_N)
    n_var = c_vec.shape[0]
    raw_cones = params["cones"]
    if not isinstance(raw_cones, (list, tuple)) or len(raw_cones) == 0:
        raise SemidefiniteKktDualityError("'cones' must be a non-empty list of SOC constraint objects.", code="EMPTY_INPUT")
    if len(raw_cones) > MAX_SOCP_CONES:
        raise SemidefiniteKktDualityError(
            f"Cone count {len(raw_cones)} exceeds MAX_SOCP_CONES ({MAX_SOCP_CONES}).",
            code="DIMENSION_CAP_EXCEEDED",
        )
    cones_parsed: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for idx, rc in enumerate(raw_cones):
        if not isinstance(rc, Mapping):
            raise SemidefiniteKktDualityError(f"cones[{idx}] must be an object with A, b, d, gamma.", code="INVALID_TYPE")
        _validate_allowed_keys(rc, frozenset({"A", "b", "d", "gamma"}), f"cones[{idx}]")
        if "d" not in rc or "gamma" not in rc:
            raise SemidefiniteKktDualityError(f"cones[{idx}] requires 'd' and 'gamma'.", code="MISSING_FIELDS")
        dk = _parse_vector(rc["d"], f"cones[{idx}].d", max_len=n_var)
        if dk.shape[0] != n_var:
            raise SemidefiniteKktDualityError(f"cones[{idx}].d length {dk.shape[0]} != n={n_var}.", code="SHAPE_ERROR")
        gammak = _assert_float_range(rc["gamma"], -1e12, 1e12, f"cones[{idx}].gamma")
        if "A" in rc and rc["A"] is not None:
            Ak = _parse_matrix(rc["A"], f"cones[{idx}].A", max_rows=MAX_SOCP_CONE_DIM - 1, max_cols=n_var, allow_empty_rows=True, expected_cols=n_var)
            bk = _parse_vector(rc.get("b", [0.0] * Ak.shape[0]), f"cones[{idx}].b", max_len=MAX_SOCP_CONE_DIM - 1, allow_empty=(Ak.shape[0] == 0))
            if bk.shape[0] != Ak.shape[0]:
                raise SemidefiniteKktDualityError(f"cones[{idx}] A/b row mismatch.", code="SHAPE_ERROR")
        else:
            Ak = np.zeros((0, n_var), dtype=np.float64)
            bk = np.zeros(0, dtype=np.float64)
        cones_parsed.append((Ak, bk, dk, gammak))

    if "G" in params and params["G"] is not None:
        G_mat = _parse_matrix(params["G"], "G", max_rows=MAX_SOCP_M_EQ, max_cols=n_var, allow_empty_rows=True, expected_cols=n_var)
        if "h" not in params or params["h"] is None:
            raise SemidefiniteKktDualityError("'h' is required when 'G' is provided.", code="MISSING_FIELDS")
        h_vec = _parse_vector(params["h"], "h", max_len=MAX_SOCP_M_EQ, allow_empty=(G_mat.shape[0] == 0))
        if h_vec.shape[0] != G_mat.shape[0]:
            raise SemidefiniteKktDualityError("Shape mismatch between G and h.", code="SHAPE_ERROR")
    else:
        G_mat = np.zeros((0, n_var), dtype=np.float64)
        h_vec = np.zeros(0, dtype=np.float64)

    if method == "sdp_epigraph":
        if G_mat.shape[0] > 0:
            raise SemidefiniteKktDualityError(
                "method='sdp_epigraph' supports inequality SOCPs without G x = h; use method='jordan_ipm'.",
                code="INVALID_OPTION",
            )
        sol = _solve_socp_via_sdp_epigraph(c_vec, cones_parsed, direction=direction, tol=tol, max_iters=max_iters)
    else:
        sol = _solve_socp_jordan_ipm(c_vec, cones_parsed, G_mat, h_vec, tol=tol, max_iters=max_iters)

    kkt = sol["kkt"]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "socp_robust_ellipsoidal_cert",
        "mode": mode,
        "method": sol["method"],
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "n": n_var,
        "num_cones": len(cones_parsed),
        "m_eq": int(G_mat.shape[0]),
        "status": sol["status"],
        "iterations": sol["iterations"],
        "x": sol["x"].tolist(),
        "dual_w": sol["dual_w"],
        "dual_z": [z.tolist() for z in sol["dual_z"]],
        "nu": sol["nu"].tolist(),
        "primal_obj": kkt["primal_obj"],
        "dual_obj": kkt["dual_obj"],
        "duality_gap": kkt["duality_gap"],
        "kkt_verified": bool(kkt["kkt_verified"]),
        "kkt": kkt,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


SEMIDEFINITE_KKT_DUALITY_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-48D Tool #132 / Engine #86: Primal-Dual Semidefinite Programming (SDP), "
            "SOCP & Convex QP Interior-Point KKT Duality Witness Oracle. Solves general SDPs "
            "via HKM/NT Mehrotra path-following IPM, Goemans-Williamson Max-Cut SDP + seeded "
            "hyperplane rounding, Lovasz theta(G) SDP sandwich theorem, active-set/IPM convex "
            "QP with <1e-10 KKT witnesses, and Jordan-algebra/epigraph SOCP (min enclosing ball "
            "& robust least squares) with exact dual norm certificates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter dictionary.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = SEMIDEFINITE_KKT_DUALITY_SCHEMA
TOOL_SCHEMA = SEMIDEFINITE_KKT_DUALITY_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(SEMIDEFINITE_KKT_DUALITY_SCHEMA)


# ---------------------------------------------------------------------------
# 7. 16-Invariant Tamper-Evident SHA-256 Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Independently verify canonical SHA-256 integrity of a certification receipt."""
    file_bytes: int | None = None
    file_sha256: str | None = None
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        raw_bytes = p.read_bytes()
        file_bytes = len(raw_bytes)
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        doc = json.loads(raw_bytes.decode("utf-8"))
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "error": f"Unsupported receipt type: {type(receipt_or_path).__name__}"}

    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt JSON root must be an object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "error": f"Unexpected schema_version: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "error": "Missing payload object."}
    expected_payload_sha = _canonical_sha256(payload)
    got_payload_sha = doc.get("payload_sha256")
    if not isinstance(got_payload_sha, str) or not hmac.compare_digest(expected_payload_sha, got_payload_sha):
        return {
            "valid": False,
            "error": "payload_sha256 mismatch (tampered payload).",
            "expected_payload_sha256": expected_payload_sha,
            "actual_payload_sha256": got_payload_sha,
        }

    expected_receipt_sha = _canonical_sha256(doc)
    got_receipt_sha = doc.get("receipt_sha256")
    if not isinstance(got_receipt_sha, str) or not hmac.compare_digest(expected_receipt_sha, got_receipt_sha):
        return {
            "valid": False,
            "error": "receipt_sha256 mismatch (tampered receipt).",
            "expected_receipt_sha256": expected_receipt_sha,
            "actual_receipt_sha256": got_receipt_sha,
        }

    if not validate_owner_sovereign_contract(doc.get("owner_sovereign", {})):
        return {"valid": False, "error": "owner_sovereign contract verification failed."}

    return {
        "valid": True,
        "schema_version": doc["schema_version"],
        "payload_sha256": expected_payload_sha,
        "receipt_sha256": expected_receipt_sha,
        "file_bytes": file_bytes,
        "file_sha256": file_sha256,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "all_invariants_passed": payload.get("all_invariants_passed"),
    }


def certify_semidefinite_kkt_duality_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 non-vacuous mathematical invariants and seal SHA-256 certification receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")
    checks: dict[str, bool] = {}

    # Inv 01 & 02: General dense 4x4 SDP solved with HKM and NT directions
    C_gen = [
        [2.0, -0.5, 0.3, 0.1],
        [-0.5, 1.5, -0.4, 0.2],
        [0.3, -0.4, 3.0, -0.6],
        [0.1, 0.2, -0.6, 1.2],
    ]
    A_gen = [
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        [[1.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.5, 0.0], [0.0, 0.5, -1.0, 0.0], [0.0, 0.0, 0.0, 0.5]],
        [[0.0, 0.0, 0.5, 0.2], [0.0, 1.0, 0.0, -0.3], [0.5, 0.0, 0.0, 0.4], [0.2, -0.3, 0.4, -1.0]],
    ]
    b_gen = [4.0, 0.75, -0.25]

    sdp_hkm = sdp_primal_dual_mehrotra_action({"C": C_gen, "A": A_gen, "b": b_gen, "direction": "hkm"})
    sdp_nt = sdp_primal_dual_mehrotra_action({"C": C_gen, "A": A_gen, "b": b_gen, "direction": "nt"})

    checks["inv01_sdp_mehrotra_general_primal_dual_zero_gap"] = bool(
        sdp_hkm["ok"]
        and sdp_hkm["status"] == "optimal"
        and sdp_hkm["kkt_verified"]
        and sdp_hkm["kkt"]["primal_feasibility_inf"] < 1e-8
        and sdp_hkm["kkt"]["dual_feasibility_fro"] < 1e-8
        and sdp_hkm["kkt"]["min_eig_X"] >= -1e-10
        and sdp_hkm["kkt"]["min_eig_S"] >= -1e-10
        and sdp_hkm["duality_gap"] < 1e-8
    )
    checks["inv02_sdp_mehrotra_direction_parity_hkm_vs_nt"] = bool(
        sdp_nt["ok"]
        and sdp_nt["status"] == "optimal"
        and sdp_nt["kkt_verified"]
        and abs(sdp_hkm["primal_obj"] - sdp_nt["primal_obj"]) < 1e-8
        and abs(sdp_hkm["dual_obj"] - sdp_nt["dual_obj"]) < 1e-8
    )

    # Inv 03: SDP infeasibility & unboundedness detection
    sdp_inf = sdp_primal_dual_mehrotra_action({
        "C": [[1.0, 0.0], [0.0, 1.0]],
        "A": [[[1.0, 0.0], [0.0, 1.0]]],
        "b": [-2.0],
    })
    sdp_incons = sdp_primal_dual_mehrotra_action({
        "C": [[1.0, 0.0], [0.0, 1.0]],
        "A": [[[1.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [0.0, 2.0]]],
        "b": [1.0, 3.0],
    })
    sdp_unb = sdp_primal_dual_mehrotra_action({
        "C": [[-1.0, 0.0], [0.0, 1.0]],
        "A": [],
        "b": [],
    })
    checks["inv03_sdp_infeasibility_and_unboundedness_detection"] = bool(
        sdp_inf["status"] == "primal_infeasible"
        and sdp_incons["status"] == "primal_infeasible"
        and sdp_unb["status"] == "dual_infeasible_unbounded"
        and not sdp_inf["kkt_verified"]
        and not sdp_unb["kkt_verified"]
    )

    # Inv 04: Goemans-Williamson Max-Cut on C_5 pentagon exact 5(5+sqrt(5))/8 vs cut 4
    c5_exact_sdp = 5.0 * (5.0 + math.sqrt(5.0)) / 8.0
    mc_c5 = maxcut_goemans_williamson_sdp_action({"preset": "C5", "seed": seed_i, "num_rounds": 128})
    checks["inv04_maxcut_gw_c5_pentagon_exact_bound_and_rounding"] = bool(
        mc_c5["ok"]
        and mc_c5["kkt_verified"]
        and abs(mc_c5["sdp_value"] - c5_exact_sdp) < 1e-8
        and mc_c5["duality_gap"] < 1e-8
        and abs(mc_c5["best_cut_value"] - 4.0) < 1e-10
        and mc_c5["exact_maxcut_audit"]["exact_opt_maxcut"] == 4.0
        and mc_c5["rigorous_dual_upper_bound"] >= 4.0
        and mc_c5["gw_guarantee_met"]
        and mc_c5["best_cut_value"] >= GOEMANS_WILLIAMSON_CERT_FLOOR * mc_c5["sdp_value"]
    )

    # Inv 05: Goemans-Williamson Max-Cut on Petersen graph (exact SDP 12.5 vs cut 12)
    mc_pet = maxcut_goemans_williamson_sdp_action({"preset": "petersen", "seed": seed_i, "num_rounds": 256})
    checks["inv05_maxcut_gw_petersen_graph_exact_12_5_vs_cut_12"] = bool(
        mc_pet["ok"]
        and mc_pet["kkt_verified"]
        and abs(mc_pet["sdp_value"] - 12.5) < 1e-8
        and mc_pet["duality_gap"] < 1e-8
        and abs(mc_pet["best_cut_value"] - 12.0) < 1e-10
        and mc_pet["exact_maxcut_audit"]["exact_opt_maxcut"] == 12.0
        and mc_pet["rigorous_dual_upper_bound"] >= 12.0
        and mc_pet["gw_guarantee_met"]
    )

    # Inv 06: Weighted non-bipartite & bipartite K_{3,3} exact tightness
    mc_k33 = maxcut_goemans_williamson_sdp_action({"preset": "K33", "seed": seed_i, "num_rounds": 64})
    mc_w4 = maxcut_goemans_williamson_sdp_action({
        "n": 4,
        "edges": [[0, 1, 2.5], [1, 2, 1.5], [2, 3, 3.0], [3, 0, 2.0], [0, 2, 1.0], [1, 3, 1.0]],
        "seed": seed_i,
        "num_rounds": 128,
    })
    checks["inv06_maxcut_gw_weighted_graph_and_bipartite_tightness"] = bool(
        mc_k33["kkt_verified"]
        and abs(mc_k33["sdp_value"] - 9.0) < 1e-8
        and abs(mc_k33["best_cut_value"] - 9.0) < 1e-10
        and mc_w4["kkt_verified"]
        and mc_w4["gw_guarantee_met"]
        and mc_w4["rigorous_dual_upper_bound"] >= mc_w4["exact_maxcut_audit"]["exact_opt_maxcut"] - 1e-9
    )

    # Inv 07: Lovasz theta(C_5) == sqrt(5) sandwich theorem
    lt_c5 = lovasz_theta_sandwich_cert_action({"preset": "C5"})
    checks["inv07_lovasz_theta_c5_pentagon_sqrt5_sandwich"] = bool(
        lt_c5["ok"]
        and lt_c5["kkt_verified"]
        and abs(lt_c5["lovasz_theta"] - math.sqrt(5.0)) < 1e-8
        and lt_c5["duality_gap"] < 1e-8
        and lt_c5["sandwich"]["alpha_G"] == 2
        and lt_c5["sandwich"]["chi_bar_G"] == 3
        and lt_c5["sandwich_verified"]
    )

    # Inv 08: Lovasz theta(Petersen) == 4.0 and theta(C_7) exact analytical formula
    c7_exact_theta = 7.0 * math.cos(math.pi / 7.0) / (1.0 + math.cos(math.pi / 7.0))
    lt_pet = lovasz_theta_sandwich_cert_action({"preset": "petersen"})
    lt_c7 = lovasz_theta_sandwich_cert_action({"preset": "C7"})
    checks["inv08_lovasz_theta_petersen_and_c7_sandwich_exact"] = bool(
        lt_pet["kkt_verified"]
        and abs(lt_pet["lovasz_theta"] - 4.0) < 1e-8
        and lt_pet["sandwich"]["alpha_G"] == 4
        and lt_pet["sandwich"]["chi_bar_G"] == 5
        and lt_c7["kkt_verified"]
        and abs(lt_c7["lovasz_theta"] - c7_exact_theta) < 1e-8
        and lt_c7["sandwich"]["alpha_G"] == 3
        and lt_c7["sandwich"]["chi_bar_G"] == 4
    )

    # Inv 09: Convex QP inequality Active-Set KKT witness (< 1e-10)
    qp_ineq = convex_qp_active_set_kkt_witness_action({
        "H": [[4.0, 1.0, 0.5], [1.0, 3.0, -0.2], [0.5, -0.2, 2.0]],
        "g": [-5.0, -4.0, -3.0],
        "A": [
            [1.0, 1.0, 1.0],
            [2.0, 0.5, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 1.0],
        ],
        "b": [2.0, 1.8, 0.0, 0.0, 0.0, 10.0],
    })
    checks["inv09_convex_qp_inequality_active_set_kkt_sub_1e10"] = bool(
        qp_ineq["ok"]
        and qp_ineq["status"] == "optimal"
        and qp_ineq["method"] == "primal_active_set"
        and qp_ineq["kkt_verified"]
        and qp_ineq["kkt"]["primal_ineq_violation"] < 1e-10
        and qp_ineq["kkt"]["min_lambda"] >= -1e-12
        and qp_ineq["kkt"]["complementary_slackness_inf"] < 1e-10
        and qp_ineq["kkt"]["stationarity_inf"] < 1e-10
        and qp_ineq["duality_gap"] < 1e-10
    )

    # Inv 10: Mixed equality + inequality QP & singular PSD Hessian QP
    qp_mixed = convex_qp_active_set_kkt_witness_action({
        "H": [[2.0, 0.4, 0.0], [0.4, 2.5, 0.3], [0.0, 0.3, 1.5]],
        "g": [-1.0, -2.0, -1.5],
        "A": [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 1.0]],
        "b": [0.0, 0.0, 0.0, 0.9],
        "A_eq": [[1.0, 1.0, 1.0]],
        "b_eq": [1.5],
    })
    # Rank-1 PSD Hessian H = v v^T with box bounds
    qp_psd = convex_qp_active_set_kkt_witness_action({
        "H": [[1.0, 2.0], [2.0, 4.0]],
        "g": [-1.0, -3.0],
        "A": [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
        "b": [2.0, 2.0, 0.0, 0.0],
    })
    checks["inv10_convex_qp_mixed_eq_ineq_and_semidefinite_hessian"] = bool(
        qp_mixed["kkt_verified"]
        and qp_mixed["kkt"]["stationarity_inf"] < 1e-10
        and qp_mixed["kkt"]["complementary_slackness_inf"] < 1e-10
        and qp_mixed["kkt"]["primal_eq_violation"] < 1e-10
        and qp_psd["kkt_verified"]
        and qp_psd["kkt"]["stationarity_inf"] < 1e-10
        and qp_psd["kkt"]["complementary_slackness_inf"] < 1e-10
    )

    # Inv 11: Convex QP non-PSD rejection & infeasible polyhedron Farkas certificate
    qp_bad_h = dispatch_semidefinite_kkt_duality_oracle({
        "action": "convex_qp_active_set_kkt_witness",
        "H": [[1.0, 0.0], [0.0, -0.5]],
        "g": [0.0, 0.0],
    })
    qp_infeas = convex_qp_active_set_kkt_witness_action({
        "H": [[2.0, 0.0], [0.0, 2.0]],
        "g": [0.0, 0.0],
        "A": [[1.0, 1.0], [-1.0, -1.0]],
        "b": [1.0, -2.0],
    })
    checks["inv11_convex_qp_non_psd_and_infeasible_fail_closed"] = bool(
        (not qp_bad_h["ok"])
        and qp_bad_h["error_code"] == "NON_PSD_HESSIAN"
        and qp_infeas["status"] == "infeasible"
        and qp_infeas["farkas_certificate"]["verified"]
    )

    # Inv 12: SOCP Minimum Enclosing Ball (2D & 3D) with Welzl parity & dual norm certificate
    pts_2d = [[0.0, 0.0], [4.0, 0.0], [1.0, 3.0], [2.0, 1.0], [1.5, 0.5]]
    meb_2d = socp_robust_ellipsoidal_cert_action({"mode": "min_enclosing_ball", "points": pts_2d, "seed": seed_i})
    pts_3d = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [0.5, 0.5, 0.5]]
    meb_3d = socp_robust_ellipsoidal_cert_action({"mode": "min_enclosing_ball", "points": pts_3d, "seed": seed_i})
    checks["inv12_socp_min_enclosing_ball_welzl_and_dual_norm_cert"] = bool(
        meb_2d["kkt_verified"]
        and meb_2d["duality_gap"] < 1e-8
        and abs(meb_2d["dual_simplex_sum"] - 1.0) < 1e-8
        and meb_2d["dual_balance_norm"] < 1e-8
        and meb_2d["welzl_cross_check"]["parity_ok"]
        and meb_3d["kkt_verified"]
        and meb_3d["duality_gap"] < 1e-8
        and meb_3d["welzl_cross_check"]["parity_ok"]
    )

    # Inv 13: SOCP Robust Least Squares — Jordan-algebra IPM vs Epigraph SDP Embedding parity
    A_rls = [[2.0, 1.0], [1.0, 3.0], [0.5, -1.5], [-1.0, 2.0]]
    b_rls = [3.0, 4.0, -1.0, 1.5]
    rls_ipm = socp_robust_ellipsoidal_cert_action({
        "mode": "robust_least_squares",
        "method": "jordan_ipm",
        "A": A_rls,
        "b": b_rls,
        "rho": 0.4,
    })
    rls_sdp = socp_robust_ellipsoidal_cert_action({
        "mode": "robust_least_squares",
        "method": "sdp_epigraph",
        "A": A_rls,
        "b": b_rls,
        "rho": 0.4,
    })
    checks["inv13_socp_robust_least_squares_dual_norm_and_sdp_epigraph_parity"] = bool(
        rls_ipm["kkt_verified"]
        and rls_sdp["kkt_verified"]
        and rls_ipm["duality_gap"] < 1e-8
        and rls_sdp["duality_gap"] < 1e-8
        and abs(rls_ipm["worst_case_obj"] - rls_sdp["worst_case_obj"]) < 1e-8
        and rls_ipm["worst_case_perturbation_attainment"]["attained_ok"]
        and rls_ipm["dual_norm_certificate"]["z1_norm"] <= 1.0 + 1e-8
        and rls_ipm["dual_norm_certificate"]["z2_norm"] <= 0.4 + 1e-8
        and rls_ipm["dual_norm_certificate"]["stationarity_inf"] < 1e-8
    )

    # Inv 14: Unified dispatch & OpenAI tool schema verification
    schema = get_openai_tool_schema()
    disp_smoke = dispatch_semidefinite_kkt_duality_oracle({
        "action": "lovasz_theta_sandwich_cert",
        "params": {"preset": "K4"},
    })
    checks["inv14_unified_dispatch_and_openai_tool_schema"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and TOOL_NUMBER == 132
        and ENGINE_NUMBER == 86
        and SCHEMA_VERSION == "exocore.semidefinite_kkt_duality.v1"
        and disp_smoke["ok"]
        and abs(disp_smoke["lovasz_theta"] - 1.0) < 1e-8
    )

    # Inv 15: Adversarial fuzzer rejection & strict allow_nan=False JSON
    adversarial_cases = [
        None,
        "",
        "{bad json",
        42,
        {"action": "nonexistent_action"},
        {"action": "sdp_primal_dual_mehrotra", "C": [[float("nan")]], "A": [], "b": []},
        {"action": "sdp_primal_dual_mehrotra", "C": [[float("inf")]], "A": [], "b": []},
        {"action": "sdp_primal_dual_mehrotra", "C": [[1.0, 2.0], [0.0, 1.0]], "A": [], "b": []},
        {"action": "convex_qp_active_set_kkt_witness", "H": [[True]], "g": [1.0]},
        {"action": "maxcut_goemans_williamson_sdp", "n": 999, "edges": []},
    ]
    fuzz_ok = True
    for bad in adversarial_cases:
        resp = dispatch_semidefinite_kkt_duality_oracle(bad)
        if resp.get("ok") is not False:
            fuzz_ok = False
        try:
            _strict_dumps(resp)
        except Exception:
            fuzz_ok = False
    checks["inv15_fuzzer_proof_adversarial_rejection_and_strict_finite_json"] = fuzz_ok

    # Inv 16: Determinism, zero base_weight_mutation & bounded runtime
    mc_c5_repeat = maxcut_goemans_williamson_sdp_action({"preset": "C5", "seed": seed_i, "num_rounds": 128})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    checks["inv16_determinism_zero_mutation_and_bounded_runtime"] = bool(
        mc_c5["best_cut_assignment"] == mc_c5_repeat["best_cut_assignment"]
        and mc_c5["sdp_value"] == mc_c5_repeat["sdp_value"]
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and elapsed_ms < 10_000.0
    )

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "status": "PASS" if all_passed else "FAIL",
        "invariants_ratio": f"{passed}/{total}",
        "sdp_general_hkm_gap": sdp_hkm["duality_gap"],
        "sdp_general_nt_gap": sdp_nt["duality_gap"],
        "sdp_hkm_vs_nt_obj_diff": abs(sdp_hkm["primal_obj"] - sdp_nt["primal_obj"]),
        "maxcut_c5_sdp": mc_c5["sdp_value"],
        "maxcut_c5_exact_formula": c5_exact_sdp,
        "maxcut_c5_formula_err": abs(mc_c5["sdp_value"] - c5_exact_sdp),
        "maxcut_c5_best_cut": mc_c5["best_cut_value"],
        "maxcut_c5_gw_ratio": mc_c5["gw_ratio"],
        "maxcut_petersen_sdp": mc_pet["sdp_value"],
        "maxcut_petersen_best_cut": mc_pet["best_cut_value"],
        "lovasz_theta_c5": lt_c5["lovasz_theta"],
        "lovasz_theta_c5_sqrt5_err": abs(lt_c5["lovasz_theta"] - math.sqrt(5.0)),
        "lovasz_theta_petersen": lt_pet["lovasz_theta"],
        "qp_active_set_stationarity_inf": qp_ineq["kkt"]["stationarity_inf"],
        "qp_active_set_comp_slack_inf": qp_ineq["kkt"]["complementary_slackness_inf"],
        "socp_meb_2d_radius": meb_2d["radius"],
        "socp_meb_2d_welzl_diff": meb_2d["welzl_cross_check"]["radius_diff"],
        "socp_rls_ipm_vs_sdp_diff": abs(rls_ipm["worst_case_obj"] - rls_sdp["worst_case_obj"]),
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_name": TOOL_NAME,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(payload),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise SemidefiniteKktDualityError("Invalid out_path.", code="INVALID_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


def dispatch_semidefinite_kkt_duality_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #132 / Engine #86."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required payload argument.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Payload must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON payload exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string payload.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON payload must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Payload must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        raw_action = parsed_args.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("Missing or non-string field 'action'.", code="MISSING_ACTION")
        chosen = raw_action.strip()
        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response("Field 'params' cannot be None.", action=action_name, code="INVALID_PARAMS")
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON 'params' exceeds size cap.", action=action_name, code="PAYLOAD_TOO_LARGE")
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response("Field 'params' must decode to an object.", action=action_name, code="INVALID_PARAMS")
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k != "action"}

        _validate_input_tree(p_dict)

        if action_name == "sdp_primal_dual_mehrotra":
            res = sdp_primal_dual_mehrotra_action(p_dict)
        elif action_name == "maxcut_goemans_williamson_sdp":
            res = maxcut_goemans_williamson_sdp_action(p_dict)
        elif action_name == "lovasz_theta_sandwich_cert":
            res = lovasz_theta_sandwich_cert_action(p_dict)
        elif action_name == "convex_qp_active_set_kkt_witness":
            res = convex_qp_active_set_kkt_witness_action(p_dict)
        elif action_name == "socp_robust_ellipsoidal_cert":
            res = socp_robust_ellipsoidal_cert_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_semidefinite_kkt_duality_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_semidefinite_kkt_duality_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "schema_version": SCHEMA_VERSION,
                "action": "certify_semidefinite_kkt_duality_suite",
                "tool_name": TOOL_NAME,
                "tool_number": TOOL_NUMBER,
                "engine_number": ENGINE_NUMBER,
                "receipt": cert,
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except SemidefiniteKktDualityError as exc:
        return _error_response(str(exc), action=action_name, code=exc.code)
    except (ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_semidefinite_kkt_duality_oracle = dispatch_semidefinite_kkt_duality_oracle
run_tool = dispatch_semidefinite_kkt_duality_oracle
execute_tool = dispatch_semidefinite_kkt_duality_oracle
certify_oracle = certify_semidefinite_kkt_duality_oracle


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-48D — Tool #132 / Engine #86: Primal-Dual Semidefinite Programming (SDP), "
            "SOCP & Convex QP Interior-Point KKT Duality Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 16-invariant certification and seal audits/semidefinite_kkt_duality_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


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
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = dispatch_semidefinite_kkt_duality_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_semidefinite_kkt_duality_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_semidefinite_kkt_duality_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "tool_name": cert["tool_name"],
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
    "GOEMANS_WILLIAMSON_ALPHA",
    "GOEMANS_WILLIAMSON_CERT_FLOOR",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "SemidefiniteKktDualityError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "verify_sdp_kkt_witness",
    "solve_sdp_primal_dual",
    "sdp_primal_dual_mehrotra_action",
    "maxcut_goemans_williamson_sdp_action",
    "lovasz_theta_sandwich_cert_action",
    "verify_qp_kkt_witness",
    "solve_convex_qp",
    "convex_qp_active_set_kkt_witness_action",
    "verify_socp_kkt_witness",
    "socp_robust_ellipsoidal_cert_action",
    "SEMIDEFINITE_KKT_DUALITY_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_semidefinite_kkt_duality_oracle",
    "certify_oracle",
    "dispatch_semidefinite_kkt_duality_oracle",
    "run_semidefinite_kkt_duality_oracle",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
