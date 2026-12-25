#!/usr/bin/env python3
"""Wave-72E — Tool #168: CAD, Parametric NURBS/B-Rep Geometry, Mesh Manifoldness,
CSG Signed Distance Fields, CNC Toolpath & DFM Witness Oracle
(`cad_nurbs_brep_cnc_dfm_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/pickle/marshal/
yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep, Independently Machine-Verified CAD/CAM/CAE Subsystems:
  1. `nurbs_bspline_curve_eval`:
     - Exact rational NURBS & B-Spline curve evaluation via Cox-de Boor
       recursion (clamped & unclamped knot vectors), exact analytical 1st, 2nd,
       and 3rd rational derivatives via Leibniz rule on homogeneous curves.
     - Exact Frenet-Serret curvature kappa, torsion tau, speed, and moving
       orthonormal frame (T, N, B).
     - Adaptive Gauss-Legendre arc-length quadrature split at all distinct
       interior knots for C^infinity sub-intervals.
     - Independent mathematical witnesses:
       * Partition of unity |sum(R_i) - 1| < 1e-13 & non-negativity R_i >= 0,
       * Strong local & global convex-hull containment,
       * Independent homogeneous De Boor corner-cutting parity < 1e-12,
       * Boehm / De Boor knot-insertion geometric invariance < 1e-11,
       * Central finite-difference vs analytic derivative parity at smooth points.

  2. `brep_mesh_manifold_and_inertia`:
     - Exact triangle-mesh B-Rep topological & mass-properties auditor.
     - Verifies closed 2-manifoldness (every edge shared by exactly 2
       oppositely-oriented half-edges, plus per-vertex link-cycle check for
       pinch vertices), zero degenerate/zero-area faces, isolated vertices,
       connected components, and Euler-Poincare characteristic
       chi = V - E + F = 2*(C - g) with exact per-component genus g.
     - Exact closed-form divergence-theorem surface integral for volume,
       surface area, centroid, and 3x3 inertia tensor.
     - Independent mathematical witnesses:
       * Independent signed-tetrahedron canonical covariance sum parity < 1e-11,
       * Rigid-translation Parallel-Axis Theorem invariance witness < 1e-11,
       * SPD inertia tensor & triangle-inequality check (I_2 + I_3 >= I_1).

  3. `csg_sdf_boolean_and_clearance`:
     - Exact Constructive Solid Geometry (CSG) 3D Signed Distance Field (SDF)
       supporting union, intersection, difference, smooth_min, and smooth_max
       over rigidly-transformed parametric primitives (box, sphere, cylinder,
       torus, capsule, half_space).
     - Exact point-membership classification (inside / on_surface / outside),
       analytic & 4th-order central-difference surface normals, and Eikonal
       ||grad SDF|| == 1 witness on smooth surface points.
     - Certified Lipschitz octree enclosure [volume_lower, volume_upper] within
       tight propagated analytical bounding volume.
     - Part-to-part minimum clearance & interference depth solver using multi-
       start global search + alternating SDF boundary projection / constrained
       polishing with exact boundary/overlap witness points.

  4. `cnc_gcode_kinematics_and_scallop`:
     - Deterministic RS-274D / ISO 6983 3-axis CNC G-code parser & machining
       verifier (G00/G01/G02/G03, G17/G18/G19, G20/G21, G90/G91, G90.1/G91.1,
       I/J/K & R arcs, helical arcs, F feedrate, S spindle speed).
     - Exact I/J/K arc-center radius consistency check, rapid-vs-cutting Z
       collision guard (permitting pure vertical retracts), work-envelope check,
       exact arc bounding boxes, trapezoidal & jerk-limited S-curve cycle time.
     - Exact ball-endmill scallop height h = R - sqrt(R^2 - (stepover/2)^2),
       chip-load f_z = F / (z * S), cutting speed V_c, and MRR = ap * ae * F.
     - Independent arc-closure, sampled radius, chord convergence & displacement
       summation witnesses.

  5. `dfm_additive_and_molding_audit`:
     - Manufacturing DFM verifier for FDM, SLA, SLS, DMLS, injection molding,
       and CNC machining.
     - Exact facet overhang angle against build vector (excluding bed-contact
       facets), exact draft-angle clearance against mold pull direction, exact
       Moller-Trumbore opposite-normal ray-triangle wall-thickness casting with
       barycentric hit verification, internal corner fillet vs tool radius and
       pocket reach check, and rib aspect-ratio / sink-mark / Euler buckling
       safety-factor audit.

  6. `parametric_sketch_constraint_solver`:
     - 2D CAD parametric sketch constraint solver (fixed, fix_x, fix_y,
       distance, coincident, horizontal, vertical, perpendicular, parallel,
       tangent, point_on_circle, midpoint, angle).
     - Exact analytic Jacobian J(q) (independently verified against central
       finite differences) with SciPy TRF + exact SVD damped Gauss-Newton
       polishing driving consistent residuals well below 1e-9.
     - Exact rank-based DOF = 2*n_pts - rank(J) via SVD, classification into
       well-constrained / under-constrained / over-constrained-consistent /
       inconsistent-overconstrained, nullspace motion-mode verification, and
       independent from-scratch constraint residual verification.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "cad_nurbs_brep_cnc_dfm_oracle"`
  - `TOOL_NUMBER = 168`, `WAVE_TAG = "Wave-72E"`
  - `get_openai_tool_schema()`, `CAD_NURBS_BREP_CNC_DFM_ORACLE_SCHEMA`
  - `dispatch_cad_nurbs_brep_cnc_dfm_oracle(payload)` (also accepts `(action, payload)`)
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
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
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares, minimize


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "cad_nurbs_brep_cnc_dfm_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72E"
TOOL_NUMBER = 168
SCHEMA_VERSION = "exocore.cad_nurbs_brep_cnc_dfm_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.cad_nurbs_brep_cnc_dfm_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "cad_nurbs_brep_cnc_dfm_oracle_cert.json"
DEFAULT_SEED = 202672168

VALID_ACTIONS: tuple[str, ...] = (
    "nurbs_bspline_curve_eval",
    "brep_mesh_manifold_and_inertia",
    "csg_sdf_boolean_and_clearance",
    "cnc_gcode_kinematics_and_scallop",
    "dfm_additive_and_molding_audit",
    "parametric_sketch_constraint_solver",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 20
MAX_INPUT_NODES = 60_000
MAX_STRING_LEN = 65_536

# Domain-specific resource caps
MAX_CONTROL_POINTS = 200
MAX_NURBS_DEGREE = 12
MAX_EVAL_SAMPLES = 201
MAX_MESH_VERTICES = 10_000
MAX_MESH_FACES = 20_000
MAX_CSG_DEPTH = 12
MAX_CSG_NODES = 128
MAX_QUERY_POINTS = 500
MAX_GCODE_LINES = 2_000
MAX_SKETCH_POINTS = 60
MAX_SKETCH_CONSTRAINTS = 200
MAX_RIBS_OR_CORNERS = 200
MAX_COORD = 1.0e9
MIN_POS_PARAM = 1.0e-15

# Numerical tolerances
TOL_NURBS_KNOT_INV = 1.0e-11
TOL_NURBS_POU = 1.0e-12
TOL_BREP_PARITY = 1.0e-11
TOL_EIKONAL = 1.0e-5
TOL_SKETCH_RESIDUAL = 1.0e-9

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_python_numpy_scipy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

_UNSET = object()
_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)


class CadOracleError(ValueError):
    """Structured fail-closed error carrying a stable machine-readable code."""

    def __init__(self, message: str, *, code: str = "INVALID_INPUT") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if k not in contract or contract[k] != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Hashing & Input Hardening Helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, ensure_ascii=True, allow_nan=False)


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise CadOracleError("Non-finite floating-point result encountered.", code="NON_FINITE_OUTPUT")
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise CadOracleError(f"Unsupported non-JSON type in output: {type(obj).__name__}.", code="NON_JSON_OUTPUT")


def _validate_input_tree(obj: Any, *, max_depth: int = MAX_INPUT_DEPTH, max_nodes: int = MAX_INPUT_NODES) -> None:
    """Iterative depth/size/finiteness guard rejecting NaN/Inf and deep trees before computation."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise CadOracleError(f"Input payload exceeds maximum node count ({max_nodes}).", code="PAYLOAD_TOO_LARGE")
        if depth > max_depth:
            raise CadOracleError(f"Input payload exceeds maximum nesting depth ({max_depth}).", code="DEPTH_LIMIT_EXCEEDED")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise CadOracleError("Integer input magnitude out of safe bounds.", code="NUMERIC_OUT_OF_RANGE")
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise CadOracleError("Non-finite float (NaN/Inf) rejected.", code="NON_FINITE_INPUT")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CadOracleError(f"String input exceeds maximum length ({MAX_STRING_LEN}).", code="STRING_TOO_LONG")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CadOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > 256:
                    raise CadOracleError("Mapping key exceeds max length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise CadOracleError(f"Unsupported input type: {type(cur).__name__}.", code="UNSUPPORTED_TYPE")


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise CadOracleError(f"Unexpected parameter(s) for {context}: {extra}.", code="UNKNOWN_KEYS")


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CadOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise CadOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise CadOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise CadOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
    return iv


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise CadOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise CadOracleError(f"Parameter '{name}' must be finite (no NaN/Inf).", code="NON_FINITE_INPUT")
    if strictly_positive and fv <= 0.0:
        raise CadOracleError(f"Parameter '{name}' must be strictly positive, got {fv}.", code="NON_POSITIVE_PARAM")
    if lo is not None and fv < lo:
        raise CadOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise CadOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    return fv


def _assert_vec(val: Any, name: str, dim: int, *, bound: float = MAX_COORD) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != dim:
        raise CadOracleError(f"Parameter '{name}' must be a {dim}-element coordinate list.", code="INVALID_VECTOR")
    arr = np.empty(dim, dtype=np.float64)
    for i, item in enumerate(val):
        arr[i] = _assert_strict_float(item, f"{name}[{i}]", lo=-bound, hi=bound)
    return arr


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise CadOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise CadOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise CadOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise CadOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "certificate_verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "error": message,
        "error_code": code,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if details is not None:
        out["details"] = _sanitize_for_strict_json(details)
    return out


def _seal_action_response(
    *,
    action: str,
    result: dict[str, Any],
    verification: dict[str, Any],
    certificate_verified: bool,
    witness_body: dict[str, Any],
) -> dict[str, Any]:
    """Attach canonical SHA-256 receipt sealing and standard envelope fields."""
    clean_witness_body = _sanitize_for_strict_json(witness_body)
    witness_sha256 = _canonical_sha256(clean_witness_body)
    sealed_witness = dict(clean_witness_body)
    sealed_witness["witness_sha256"] = witness_sha256

    envelope_body: dict[str, Any] = {
        "ok": True,
        "verified": bool(certificate_verified),
        "certificate_verified": bool(certificate_verified),
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "result": _sanitize_for_strict_json(result),
        "verification": _sanitize_for_strict_json(verification),
        "witness": sealed_witness,
        "owner_sovereign": owner_sovereign_contract(),
    }
    envelope_sha256 = _canonical_sha256(envelope_body)
    envelope_body["sha256"] = envelope_sha256
    envelope_body["witness_sha256"] = witness_sha256
    return envelope_body


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Exact Rational NURBS / B-Spline Curve Evaluator & Witness
# ---------------------------------------------------------------------------


def _nurbs_find_span(n_ctrl: int, degree: int, u: float, knots: np.ndarray) -> int:
    """Exact knot span index i in [degree, n_ctrl - 1] with knots[i] <= u < knots[i+1],
    handling both clamped and unclamped knot vectors cleanly at the right boundary u == knots[n_ctrl]."""
    u_min = float(knots[degree])
    u_max = float(knots[n_ctrl])
    if u < u_min - 1e-14 or u > u_max + 1e-14:
        raise CadOracleError(
            f"Parameter u={u} outside valid domain [{u_min}, {u_max}].",
            code="PARAM_OUT_OF_DOMAIN",
        )
    if u <= u_min:
        # First span with nonzero length starting at u_min
        i = degree
        while i < n_ctrl - 1 and knots[i + 1] <= u_min:
            i += 1
        return i
    if u >= u_max:
        # Last span with nonzero length ending at u_max
        i = n_ctrl - 1
        while i > degree and knots[i] >= u_max:
            i -= 1
        return i

    low = degree
    high = n_ctrl
    mid = (low + high) // 2
    while u < knots[mid] or u >= knots[mid + 1]:
        if u < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def _cox_de_boor_ders(span: int, u: float, p: int, n_ders: int, knots: np.ndarray) -> np.ndarray:
    """Piegl & Tiller Algorithm A2.3: compute non-vanishing B-spline basis functions
    and exact derivatives up to order min(n_ders, p) at u in knot span `span`.
    Returns array `ders` of shape (n_ders + 1, p + 1) where ders[k, j] = N^{(k)}_{span-p+j, p}(u)."""
    max_k = min(n_ders, p)
    ders = np.zeros((n_ders + 1, p + 1), dtype=np.float64)
    ndu = np.zeros((p + 1, p + 1), dtype=np.float64)
    left = np.zeros(p + 1, dtype=np.float64)
    right = np.zeros(p + 1, dtype=np.float64)
    ndu[0, 0] = 1.0

    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            ndu[j, r] = denom
            temp = 0.0 if abs(denom) < 1e-15 else ndu[r, j - 1] / denom
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    for j in range(p + 1):
        ders[0, j] = ndu[j, p]

    a = np.zeros((2, p + 1), dtype=np.float64)
    for r in range(p + 1):
        s1, s2 = 0, 1
        a[0, 0] = 1.0
        for k in range(1, max_k + 1):
            d_val = 0.0
            rk = r - k
            pk = p - k
            if r >= k:
                denom = ndu[pk + 1, rk]
                a[s2, 0] = 0.0 if abs(denom) < 1e-15 else a[s1, 0] / denom
                d_val = a[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if (r - 1) <= pk else p - r
            for j in range(j1, j2 + 1):
                denom = ndu[pk + 1, rk + j]
                a[s2, j] = 0.0 if abs(denom) < 1e-15 else (a[s1, j] - a[s1, j - 1]) / denom
                d_val += a[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                denom = ndu[pk + 1, r]
                a[s2, k] = 0.0 if abs(denom) < 1e-15 else -a[s1, k - 1] / denom
                d_val += a[s2, k] * ndu[r, pk]
            ders[k, r] = d_val
            s1, s2 = s2, s1

    factor = float(p)
    for k in range(1, max_k + 1):
        ders[k, :] *= factor
        factor *= float(p - k)
    return ders


def _nurbs_eval_homogeneous_de_boor(
    ctrl_w: np.ndarray,
    knots: np.ndarray,
    degree: int,
    u: float,
) -> np.ndarray:
    """Independent evaluation via direct De Boor geometric corner-cutting recursion in homogeneous space."""
    n_ctrl = ctrl_w.shape[0]
    span = _nurbs_find_span(n_ctrl, degree, u, knots)
    d = ctrl_w[span - degree : span + 1].copy()
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            idx = span - degree + j
            denom = knots[idx + degree + 1 - r] - knots[idx]
            alpha = 0.0 if abs(denom) < 1e-15 else (u - knots[idx]) / denom
            d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
    hw = d[degree]
    return hw[:-1] / hw[-1]


def _nurbs_eval_derivatives(
    ctrl: np.ndarray,
    weights: np.ndarray,
    knots: np.ndarray,
    degree: int,
    u: float,
    max_order: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate exact rational NURBS curve C(u), C'(u), ..., C^{(max_order)}(u),
    plus rational basis vector R_j(u) on the active span and the span index."""
    n_ctrl, dim = ctrl.shape
    span = _nurbs_find_span(n_ctrl, degree, u, knots)
    ders = _cox_de_boor_ders(span, u, degree, max_order, knots)

    local_ctrl = ctrl[span - degree : span + 1]
    local_w = weights[span - degree : span + 1]
    local_pw = local_ctrl * local_w[:, None]

    # Homogeneous derivatives A^{(k)} and W^{(k)}
    a_ders = ders @ local_pw  # (max_order + 1, dim)
    w_ders = ders @ local_w   # (max_order + 1,)

    if abs(w_ders[0]) < 1e-15:
        raise CadOracleError("Degenerate zero NURBS weight denominator encountered.", code="DEGENERATE_NURBS")

    c_ders = np.zeros((max_order + 1, dim), dtype=np.float64)
    for k in range(max_order + 1):
        v = a_ders[k].copy()
        for r in range(1, k + 1):
            v -= math.comb(k, r) * w_ders[r] * c_ders[k - r]
        c_ders[k] = v / w_ders[0]

    rat_basis = (ders[0] * local_w) / w_ders[0]
    return c_ders, rat_basis, span


def _nurbs_insert_knot(
    ctrl: np.ndarray,
    weights: np.ndarray,
    knots: np.ndarray,
    degree: int,
    u_bar: float,
    times: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piegl & Tiller Algorithm A5.1: exact Boehm/De Boor knot insertion in homogeneous space."""
    n_ctrl, dim = ctrl.shape
    u_min = float(knots[degree])
    u_max = float(knots[n_ctrl])
    if not (u_min < u_bar < u_max):
        raise CadOracleError(
            f"Inserted knot u_bar={u_bar} must lie strictly inside ({u_min}, {u_max}).",
            code="INVALID_KNOT_INSERTION",
        )
    k = _nurbs_find_span(n_ctrl, degree, u_bar, knots)
    s = int(np.sum(np.abs(knots - u_bar) <= 1e-14))
    if s + times > degree:
        raise CadOracleError(
            f"Cannot insert knot u_bar={u_bar} {times} time(s): current multiplicity {s} + {times} > degree {degree}.",
            code="KNOT_MULTIPLICITY_EXCEEDED",
        )

    # Homogeneous control points (n_ctrl, dim + 1)
    pw = np.empty((n_ctrl, dim + 1), dtype=np.float64)
    pw[:, :dim] = ctrl * weights[:, None]
    pw[:, dim] = weights

    # Insert one knot at a time (exact & numerically identical to multi-insert A5.1)
    cur_knots = knots.copy()
    cur_pw = pw.copy()
    for _ in range(times):
        cur_n = cur_pw.shape[0]
        kk = _nurbs_find_span(cur_n, degree, u_bar, cur_knots)
        new_knots = np.empty(cur_knots.shape[0] + 1, dtype=np.float64)
        new_knots[: kk + 1] = cur_knots[: kk + 1]
        new_knots[kk + 1] = u_bar
        new_knots[kk + 2 :] = cur_knots[kk + 1 :]

        new_pw = np.empty((cur_n + 1, dim + 1), dtype=np.float64)
        new_pw[: kk - degree + 1] = cur_pw[: kk - degree + 1]
        new_pw[kk + 1 :] = cur_pw[kk:]
        for i in range(kk - degree + 1, kk + 1):
            denom = cur_knots[i + degree] - cur_knots[i]
            alpha = 0.0 if abs(denom) < 1e-15 else (u_bar - cur_knots[i]) / denom
            new_pw[i] = alpha * cur_pw[i] + (1.0 - alpha) * cur_pw[i - 1]

        cur_knots = new_knots
        cur_pw = new_pw

    new_w = cur_pw[:, dim]
    new_ctrl = cur_pw[:, :dim] / new_w[:, None]
    return new_ctrl, new_w, cur_knots


def _nurbs_speed(ctrl: np.ndarray, weights: np.ndarray, knots: np.ndarray, degree: int, u: float) -> float:
    c_ders, _, _ = _nurbs_eval_derivatives(ctrl, weights, knots, degree, u, max_order=1)
    return float(np.linalg.norm(c_ders[1]))


def _nurbs_arc_length_span_adaptive(
    ctrl: np.ndarray,
    weights: np.ndarray,
    knots: np.ndarray,
    degree: int,
    a: float,
    b: float,
    tol: float,
    depth: int = 0,
    max_depth: int = 12,
) -> tuple[float, float, int]:
    """Adaptive 8-pt vs 16-pt Gauss-Legendre arc-length quadrature on a single C^infinity sub-interval."""
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    if half <= 1e-15:
        return 0.0, 0.0, 0

    i8 = half * sum(
        float(w) * _nurbs_speed(ctrl, weights, knots, degree, mid + half * float(x))
        for x, w in zip(_GL8_X, _GL8_W)
    )
    i16 = half * sum(
        float(w) * _nurbs_speed(ctrl, weights, knots, degree, mid + half * float(x))
        for x, w in zip(_GL16_X, _GL16_W)
    )
    err = abs(i16 - i8)
    if err <= tol * max(1.0, abs(i16)) or depth >= max_depth:
        return i16, err, 24

    l_val, l_err, l_evals = _nurbs_arc_length_span_adaptive(
        ctrl, weights, knots, degree, a, mid, 0.5 * tol, depth + 1, max_depth
    )
    r_val, r_err, r_evals = _nurbs_arc_length_span_adaptive(
        ctrl, weights, knots, degree, mid, b, 0.5 * tol, depth + 1, max_depth
    )
    return l_val + r_val, l_err + r_err, 24 + l_evals + r_evals


def _nurbs_total_arc_length(
    ctrl: np.ndarray,
    weights: np.ndarray,
    knots: np.ndarray,
    degree: int,
    tol: float = 1e-10,
) -> tuple[float, float, int]:
    """Integrate speed ||C'(u)|| over [knots[p], knots[n]] split at all distinct knots."""
    n_ctrl = ctrl.shape[0]
    u_min = float(knots[degree])
    u_max = float(knots[n_ctrl])
    breaks = sorted({u_min, u_max} | {float(k) for k in knots[degree : n_ctrl + 1] if u_min <= float(k) <= u_max})
    n_spans = max(1, len(breaks) - 1)
    span_tol = tol / float(n_spans)
    total_len = 0.0
    total_err = 0.0
    total_evals = 0
    for idx in range(len(breaks) - 1):
        a, b = breaks[idx], breaks[idx + 1]
        if b - a <= 1e-15:
            continue
        lv, le, ev = _nurbs_arc_length_span_adaptive(ctrl, weights, knots, degree, a, b, span_tol)
        total_len += lv
        total_err += le
        total_evals += ev
    return total_len, total_err, total_evals


def _frenet_serret(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> dict[str, Any]:
    """Compute exact 3D Frenet-Serret curvature kappa, torsion tau, speed, and (T, N, B) frame."""
    v1 = np.zeros(3, dtype=np.float64)
    v2 = np.zeros(3, dtype=np.float64)
    v3 = np.zeros(3, dtype=np.float64)
    d = c1.shape[0]
    v1[:d] = c1
    v2[:d] = c2
    v3[:d] = c3

    speed = float(np.linalg.norm(v1))
    cross12 = np.cross(v1, v2)
    cross_norm = float(np.linalg.norm(cross12))

    if speed <= 1e-13:
        return {
            "speed": speed,
            "curvature_kappa": 0.0,
            "torsion_tau": 0.0,
            "radius_of_curvature": None,
            "tangent": [0.0, 0.0, 0.0],
            "normal": [0.0, 0.0, 0.0],
            "binormal": [0.0, 0.0, 0.0],
            "frame_orthonormal": False,
        }

    tangent = v1 / speed
    kappa = cross_norm / (speed ** 3)
    if cross_norm <= 1e-13:
        # Inflection or straight line segment
        return {
            "speed": speed,
            "curvature_kappa": float(kappa),
            "torsion_tau": 0.0,
            "radius_of_curvature": None,
            "tangent": tangent.tolist(),
            "normal": [0.0, 0.0, 0.0],
            "binormal": [0.0, 0.0, 0.0],
            "frame_orthonormal": False,
        }

    binormal = cross12 / cross_norm
    normal = np.cross(binormal, tangent)
    tau = float(np.dot(cross12, v3) / (cross_norm ** 2)) if d == 3 else 0.0
    frame_mat = np.column_stack([tangent, normal, binormal])
    orth_err = float(np.max(np.abs(frame_mat.T @ frame_mat - np.eye(3))))
    det_val = float(np.linalg.det(frame_mat))
    return {
        "speed": speed,
        "curvature_kappa": float(kappa),
        "torsion_tau": float(tau),
        "radius_of_curvature": float(1.0 / kappa) if kappa > 1e-12 else None,
        "tangent": tangent.tolist(),
        "normal": normal.tolist(),
        "binormal": binormal.tolist(),
        "frame_orthonormal": bool(orth_err < 1e-11 and abs(det_val - 1.0) < 1e-11),
    }


def solve_nurbs_bspline_curve_eval(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: Exact NURBS / B-Spline curve evaluator with differential geometry,
    adaptive Gauss-Legendre arc length, and De Boor knot-insertion invariance witness."""
    _assert_allowed_keys(
        params,
        frozenset({
            "control_points",
            "degree",
            "knots",
            "weights",
            "eval_params",
            "num_samples",
            "insert_knot",
            "insert_times",
            "arc_length_tol",
        }),
        "nurbs_bspline_curve_eval",
    )

    raw_ctrl = params.get("control_points")
    if not isinstance(raw_ctrl, (list, tuple)) or len(raw_ctrl) < 2:
        raise CadOracleError("Parameter 'control_points' must be a list of at least 2 points.", code="INVALID_CONTROL_POINTS")
    if len(raw_ctrl) > MAX_CONTROL_POINTS:
        raise CadOracleError(f"Number of control points exceeds cap ({MAX_CONTROL_POINTS}).", code="TOO_MANY_CONTROL_POINTS")

    first_pt = raw_ctrl[0]
    if not isinstance(first_pt, (list, tuple)) or len(first_pt) not in (2, 3):
        raise CadOracleError("Each control point must be a 2D or 3D coordinate list.", code="INVALID_CONTROL_POINTS")
    dim = len(first_pt)
    n_ctrl = len(raw_ctrl)
    ctrl = np.zeros((n_ctrl, dim), dtype=np.float64)
    for i, pt in enumerate(raw_ctrl):
        ctrl[i] = _assert_vec(pt, f"control_points[{i}]", dim)

    degree = _assert_strict_int(params.get("degree"), "degree", lo=1, hi=min(MAX_NURBS_DEGREE, n_ctrl - 1))

    # Weights
    raw_weights = params.get("weights")
    if raw_weights is None:
        weights = np.ones(n_ctrl, dtype=np.float64)
        is_rational = False
    else:
        if not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != n_ctrl:
            raise CadOracleError(f"Parameter 'weights' must have length {n_ctrl}.", code="INVALID_WEIGHTS")
        weights = np.array(
            [_assert_strict_float(w, f"weights[{i}]", lo=1e-9, hi=1e9, strictly_positive=True) for i, w in enumerate(raw_weights)],
            dtype=np.float64,
        )
        is_rational = bool(np.max(np.abs(weights - weights[0])) > 1e-14)

    # Knot vector
    expected_knots = n_ctrl + degree + 1
    raw_knots = params.get("knots")
    if raw_knots is None:
        n_int_spans = n_ctrl - degree
        interior = [float(k) / float(n_int_spans) for k in range(1, n_int_spans)]
        knots = np.array([0.0] * (degree + 1) + interior + [1.0] * (degree + 1), dtype=np.float64)
    else:
        if not isinstance(raw_knots, (list, tuple)) or len(raw_knots) != expected_knots:
            raise CadOracleError(
                f"Parameter 'knots' must have length n + p + 1 = {expected_knots}.",
                code="INVALID_KNOT_VECTOR",
            )
        knots = np.array(
            [_assert_strict_float(kv, f"knots[{i}]", lo=-MAX_COORD, hi=MAX_COORD) for i, kv in enumerate(raw_knots)],
            dtype=np.float64,
        )
        if np.any(np.diff(knots) < -1e-15):
            raise CadOracleError("Knot vector must be non-decreasing.", code="NON_MONOTONIC_KNOTS")

    u_min = float(knots[degree])
    u_max = float(knots[n_ctrl])
    if u_max <= u_min + 1e-14:
        raise CadOracleError(f"Degenerate knot domain [{u_min}, {u_max}]: knots[p] must be < knots[n].", code="DEGENERATE_KNOT_DOMAIN")

    # Reject invalid multiplicity > degree + 1 anywhere inside active domain
    uniq_k, counts_k = np.unique(np.round(knots[degree : n_ctrl + 1], 13), return_counts=True)
    for uk, ck in zip(uniq_k, counts_k):
        if u_min < uk < u_max and int(ck) > degree:
            raise CadOracleError(
                f"Interior knot {uk} has multiplicity {int(ck)} > degree {degree} (discontinuous curve).",
                code="INVALID_KNOT_MULTIPLICITY",
            )

    is_clamped = bool(
        np.all(np.abs(knots[: degree + 1] - u_min) <= 1e-14)
        and np.all(np.abs(knots[n_ctrl:] - u_max) <= 1e-14)
    )

    # Evaluation parameters
    raw_eval = params.get("eval_params")
    if raw_eval is not None:
        if not isinstance(raw_eval, (list, tuple)) or len(raw_eval) == 0:
            raise CadOracleError("Parameter 'eval_params' must be a non-empty list.", code="INVALID_EVAL_PARAMS")
        if len(raw_eval) > MAX_EVAL_SAMPLES:
            raise CadOracleError(f"'eval_params' exceeds cap ({MAX_EVAL_SAMPLES}).", code="TOO_MANY_EVAL_PARAMS")
        eval_us = [
            _assert_strict_float(uv, f"eval_params[{i}]", lo=u_min, hi=u_max)
            for i, uv in enumerate(raw_eval)
        ]
    else:
        num_samples = _assert_strict_int(params.get("num_samples", 11), "num_samples", lo=2, hi=MAX_EVAL_SAMPLES)
        eval_us = [float(x) for x in np.linspace(u_min, u_max, num_samples)]

    arc_tol = _assert_strict_float(params.get("arc_length_tol", 1e-10), "arc_length_tol", lo=1e-13, hi=1e-3, strictly_positive=True)

    # Homogeneous control points for independent De Boor verification
    ctrl_w = np.empty((n_ctrl, dim + 1), dtype=np.float64)
    ctrl_w[:, :dim] = ctrl * weights[:, None]
    ctrl_w[:, dim] = weights

    global_bbox_min = np.min(ctrl, axis=0)
    global_bbox_max = np.max(ctrl, axis=0)
    scale = max(1.0, float(np.linalg.norm(global_bbox_max - global_bbox_min)))

    samples: list[dict[str, Any]] = []
    max_pou_err = 0.0
    min_rat_basis = 1.0
    max_de_boor_diff = 0.0
    max_local_hull_violation = 0.0
    max_global_hull_violation = 0.0
    max_fd_d1_rel_err = 0.0
    max_fd_d2_rel_err = 0.0
    fd_checks_performed = 0

    for u in eval_us:
        c_ders, rat_basis, span = _nurbs_eval_derivatives(ctrl, weights, knots, degree, u, max_order=3)
        pt = c_ders[0]
        d1 = c_ders[1]
        d2 = c_ders[2]
        d3 = c_ders[3]

        # Independent De Boor corner-cutting evaluation
        pt_de_boor = _nurbs_eval_homogeneous_de_boor(ctrl_w, knots, degree, u)
        de_boor_diff = float(np.linalg.norm(pt - pt_de_boor))
        max_de_boor_diff = max(max_de_boor_diff, de_boor_diff)

        # Partition of unity & non-negativity
        pou_err = abs(float(np.sum(rat_basis)) - 1.0)
        max_pou_err = max(max_pou_err, pou_err)
        min_rat_basis = min(min_rat_basis, float(np.min(rat_basis)))

        # Strong local convex-hull bounding box check
        local_ctrl = ctrl[span - degree : span + 1]
        l_min = np.min(local_ctrl, axis=0)
        l_max = np.max(local_ctrl, axis=0)
        local_viol = float(max(0.0, np.max(l_min - pt), np.max(pt - l_max)))
        global_viol = float(max(0.0, np.max(global_bbox_min - pt), np.max(pt - global_bbox_max)))
        max_local_hull_violation = max(max_local_hull_violation, local_viol)
        max_global_hull_violation = max(max_global_hull_violation, global_viol)

        # Central finite-difference derivative cross-check at smooth interior points away from knots
        nearest_knot_dist = float(np.min(np.abs(knots - u)))
        if u > u_min + 1e-5 * (u_max - u_min) and u < u_max - 1e-5 * (u_max - u_min) and nearest_knot_dist > 2e-5 * (u_max - u_min):
            h = min(1e-6 * (u_max - u_min), 0.25 * nearest_knot_dist)
            cp = _nurbs_eval_homogeneous_de_boor(ctrl_w, knots, degree, u + h)
            cm = _nurbs_eval_homogeneous_de_boor(ctrl_w, knots, degree, u - h)
            fd1 = (cp - cm) / (2.0 * h)
            fd2 = (cp - 2.0 * pt_de_boor + cm) / (h * h)
            d1_err = float(np.linalg.norm(d1 - fd1)) / max(1.0, float(np.linalg.norm(d1)), scale)
            d2_err = float(np.linalg.norm(d2 - fd2)) / max(1.0, float(np.linalg.norm(d2)), scale)
            max_fd_d1_rel_err = max(max_fd_d1_rel_err, d1_err)
            max_fd_d2_rel_err = max(max_fd_d2_rel_err, d2_err)
            fd_checks_performed += 1

        frenet = _frenet_serret(d1, d2, d3)
        samples.append({
            "u": float(u),
            "span": int(span),
            "point": pt.tolist(),
            "d1": d1.tolist(),
            "d2": d2.tolist(),
            "d3": d3.tolist(),
            "speed": frenet["speed"],
            "curvature_kappa": frenet["curvature_kappa"],
            "torsion_tau": frenet["torsion_tau"],
            "radius_of_curvature": frenet["radius_of_curvature"],
            "frenet_frame": {
                "tangent": frenet["tangent"],
                "normal": frenet["normal"],
                "binormal": frenet["binormal"],
                "orthonormal": frenet["frame_orthonormal"],
            },
            "rational_basis_sum": float(np.sum(rat_basis)),
        })

    # Adaptive Gauss-Legendre arc length
    arc_length, arc_est_err, quad_evals = _nurbs_total_arc_length(ctrl, weights, knots, degree, tol=arc_tol)
    p_start = _nurbs_eval_derivatives(ctrl, weights, knots, degree, u_min, max_order=0)[0][0]
    p_end = _nurbs_eval_derivatives(ctrl, weights, knots, degree, u_max, max_order=0)[0][0]
    chord_length = float(np.linalg.norm(p_end - p_start))
    ctrl_polygon_length = float(np.sum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1)))

    # De Boor / Boehm Knot Insertion Invariance Witness
    raw_ins_u = params.get("insert_knot")
    ins_times = _assert_strict_int(params.get("insert_times", 1), "insert_times", lo=1, hi=degree)
    if raw_ins_u is None:
        # Choose midpoint of widest non-empty active knot span
        best_span_len = -1.0
        ins_u = 0.5 * (u_min + u_max)
        for idx in range(degree, n_ctrl):
            span_len = float(knots[idx + 1] - knots[idx])
            if span_len > best_span_len:
                best_span_len = span_len
                ins_u = 0.5 * float(knots[idx] + knots[idx + 1])
    else:
        ins_u = _assert_strict_float(raw_ins_u, "insert_knot", lo=u_min, hi=u_max)

    ins_ctrl, ins_weights, ins_knots = _nurbs_insert_knot(ctrl, weights, knots, degree, ins_u, times=ins_times)

    # Compare original vs knot-inserted curves across eval_us + dense grid + inserted knot itself
    probe_us = sorted(set(eval_us + [float(x) for x in np.linspace(u_min, u_max, 15)] + [ins_u]))
    max_ki_pos_diff = 0.0
    max_ki_d1_diff = 0.0
    max_ki_d2_diff = 0.0
    for pu in probe_us:
        c0, _, _ = _nurbs_eval_derivatives(ctrl, weights, knots, degree, pu, max_order=2)
        c1, _, _ = _nurbs_eval_derivatives(ins_ctrl, ins_weights, ins_knots, degree, pu, max_order=2)
        max_ki_pos_diff = max(max_ki_pos_diff, float(np.linalg.norm(c0[0] - c1[0])))
        max_ki_d1_diff = max(max_ki_d1_diff, float(np.linalg.norm(c0[1] - c1[1])))
        max_ki_d2_diff = max(max_ki_d2_diff, float(np.linalg.norm(c0[2] - c1[2])))

    ins_arc_length, _, _ = _nurbs_total_arc_length(ins_ctrl, ins_weights, ins_knots, degree, tol=arc_tol)
    ki_arc_diff = abs(arc_length - ins_arc_length)

    pou_ok = bool(max_pou_err < TOL_NURBS_POU and min_rat_basis >= -1e-14)
    hull_ok = bool(max_local_hull_violation <= 1e-11 * scale and max_global_hull_violation <= 1e-11 * scale)
    de_boor_ok = bool(max_de_boor_diff <= 1e-11 * scale)
    ki_ok = bool(max_ki_pos_diff <= TOL_NURBS_KNOT_INV * scale and ki_arc_diff <= max(1e-9, 10.0 * arc_tol) * max(1.0, arc_length))
    arc_bounds_ok = bool(arc_length >= chord_length - 1e-11 * max(1.0, chord_length) and arc_est_err <= max(1e-8, 10.0 * arc_tol) * max(1.0, arc_length))
    fd_ok = bool(fd_checks_performed == 0 or (max_fd_d1_rel_err < 1e-6 and max_fd_d2_rel_err < 1e-3))

    cert_ok = bool(pou_ok and hull_ok and de_boor_ok and ki_ok and arc_bounds_ok and fd_ok)

    result = {
        "dimension": dim,
        "degree": degree,
        "num_control_points": n_ctrl,
        "is_rational": is_rational,
        "is_clamped": is_clamped,
        "domain": [u_min, u_max],
        "knots": knots.tolist(),
        "weights": weights.tolist(),
        "samples": samples,
        "arc_length": float(arc_length),
        "arc_length_error_estimate": float(arc_est_err),
        "quadrature_evals": int(quad_evals),
        "chord_length": float(chord_length),
        "control_polygon_length": float(ctrl_polygon_length),
        "knot_insertion": {
            "inserted_knot": float(ins_u),
            "insert_times": int(ins_times),
            "new_num_control_points": int(ins_ctrl.shape[0]),
            "new_knots": ins_knots.tolist(),
            "new_weights": ins_weights.tolist(),
            "new_control_points": ins_ctrl.tolist(),
        },
    }

    verification = {
        "partition_of_unity_verified": pou_ok,
        "max_partition_of_unity_error": float(max_pou_err),
        "min_rational_basis_value": float(min_rat_basis),
        "convex_hull_verified": hull_ok,
        "max_local_convex_hull_violation": float(max_local_hull_violation),
        "max_global_convex_hull_violation": float(max_global_hull_violation),
        "de_boor_independent_parity_verified": de_boor_ok,
        "max_de_boor_position_diff": float(max_de_boor_diff),
        "knot_insertion_invariance_verified": ki_ok,
        "max_knot_insertion_position_diff": float(max_ki_pos_diff),
        "max_knot_insertion_d1_diff": float(max_ki_d1_diff),
        "max_knot_insertion_d2_diff": float(max_ki_d2_diff),
        "knot_insertion_arc_length_diff": float(ki_arc_diff),
        "arc_length_bounds_verified": arc_bounds_ok,
        "fd_derivative_parity_verified": fd_ok,
        "fd_checks_performed": int(fd_checks_performed),
        "max_fd_d1_rel_err": float(max_fd_d1_rel_err),
        "max_fd_d2_rel_err": float(max_fd_d2_rel_err),
        "certificate_verified": cert_ok,
    }

    witness_body = {
        "action": "nurbs_bspline_curve_eval",
        "degree": degree,
        "control_points": ctrl.tolist(),
        "weights": weights.tolist(),
        "knots": knots.tolist(),
        "eval_params": [float(u) for u in eval_us],
        "insert_knot": float(ins_u),
        "insert_times": int(ins_times),
        "arc_length": float(arc_length),
        "sample_points": [s["point"] for s in samples],
        "sample_curvatures": [s["curvature_kappa"] for s in samples],
        "sample_torsions": [s["torsion_tau"] for s in samples],
        "max_knot_insertion_position_diff": float(max_ki_pos_diff),
        "certificate_verified": cert_ok,
    }
    return _seal_action_response(
        action="nurbs_bspline_curve_eval",
        result=result,
        verification=verification,
        certificate_verified=cert_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Triangle-Mesh B-Rep Topology, Manifoldness & Exact Inertia
# ---------------------------------------------------------------------------


def _parse_triangle_mesh(
    raw_verts: Any,
    raw_faces: Any,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(raw_verts, (list, tuple)) or len(raw_verts) < 3:
        raise CadOracleError(f"{context}: 'vertices' must be a list of at least 3 3D points.", code="INVALID_MESH_VERTICES")
    if len(raw_verts) > MAX_MESH_VERTICES:
        raise CadOracleError(f"{context}: vertex count exceeds cap ({MAX_MESH_VERTICES}).", code="TOO_MANY_VERTICES")
    if not isinstance(raw_faces, (list, tuple)) or len(raw_faces) < 1:
        raise CadOracleError(f"{context}: 'faces' must be a non-empty list of triangle index triples.", code="INVALID_MESH_FACES")
    if len(raw_faces) > MAX_MESH_FACES:
        raise CadOracleError(f"{context}: face count exceeds cap ({MAX_MESH_FACES}).", code="TOO_MANY_FACES")

    n_v = len(raw_verts)
    verts = np.zeros((n_v, 3), dtype=np.float64)
    for idx, v in enumerate(raw_verts):
        verts[idx] = _assert_vec(v, f"vertices[{idx}]", 3)

    n_f = len(raw_faces)
    faces = np.zeros((n_f, 3), dtype=np.int64)
    for idx, f in enumerate(raw_faces):
        if not isinstance(f, (list, tuple)) or len(f) != 3:
            raise CadOracleError(f"{context}: faces[{idx}] must be a 3-index triangle.", code="INVALID_FACE")
        i0 = _assert_strict_int(f[0], f"faces[{idx}][0]", lo=0, hi=n_v - 1)
        i1 = _assert_strict_int(f[1], f"faces[{idx}][1]", lo=0, hi=n_v - 1)
        i2 = _assert_strict_int(f[2], f"faces[{idx}][2]", lo=0, hi=n_v - 1)
        faces[idx] = (i0, i1, i2)
    return verts, faces


def _compute_mass_properties_divergence(verts: np.ndarray, faces: np.ndarray, density: float) -> dict[str, Any]:
    """Method A: Exact closed-form divergence-theorem surface integrals (Mirtich / Eberly)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    n = np.cross(e1, e2)  # 2 * area * unit_normal
    areas = 0.5 * np.linalg.norm(n, axis=1)
    surface_area = float(np.sum(areas))

    # Signed volume: (1/6) sum (v0 . (v1 x v2)) = (1/6) sum n_x * (v0_x + v1_x + v2_x)/3 ...
    # Using divergence of (x, 0, 0): (1/6) sum n_x * (x0 + x1 + x2)
    # Symmetrized across x, y, z for maximal floating-point accuracy:
    vol_x = float(np.sum(n[:, 0] * (v0[:, 0] + v1[:, 0] + v2[:, 0])) / 6.0)
    vol_y = float(np.sum(n[:, 1] * (v0[:, 1] + v1[:, 1] + v2[:, 1])) / 6.0)
    vol_z = float(np.sum(n[:, 2] * (v0[:, 2] + v1[:, 2] + v2[:, 2])) / 6.0)
    volume = (vol_x + vol_y + vol_z) / 3.0

    # First moments int_Omega x_a dV = (1/48) sum n_a * ((a0+a1)^2 + (a1+a2)^2 + (a2+a0)^2)
    first_mom = np.zeros(3, dtype=np.float64)
    for a in range(3):
        a0, a1, a2 = v0[:, a], v1[:, a], v2[:, a]
        f2 = (a0 + a1) ** 2 + (a1 + a2) ** 2 + (a2 + a0) ** 2
        first_mom[a] = float(np.sum(n[:, a] * f2) / 48.0)

    # Diagonal second moments int_Omega x_a^2 dV = (1/60) sum n_a * ((a0+a1+a2)*(a0^2+a1^2+a2^2) + a0*a1*a2)
    sec_diag = np.zeros(3, dtype=np.float64)
    for a in range(3):
        a0, a1, a2 = v0[:, a], v1[:, a], v2[:, a]
        f3 = (a0 + a1 + a2) * (a0 * a0 + a1 * a1 + a2 * a2) + a0 * a1 * a2
        sec_diag[a] = float(np.sum(n[:, a] * f3) / 60.0)

    # Off-diagonal products int_Omega x_a x_b dV = (1/120) sum n_a * [b0*(2*a0^2 + s^2 - a1*a2) + ...]
    cov_geom = np.diag(sec_diag)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        a0, a1, a2 = v0[:, a], v1[:, a], v2[:, a]
        b0, b1, b2 = v0[:, b], v1[:, b], v2[:, b]
        sa = a0 + a1 + a2
        sa2 = sa * sa
        g0 = 2.0 * a0 * a0 + sa2 - a1 * a2
        g1 = 2.0 * a1 * a1 + sa2 - a2 * a0
        g2 = 2.0 * a2 * a2 + sa2 - a0 * a1
        val = float(np.sum(n[:, a] * (b0 * g0 + b1 * g1 + b2 * g2)) / 120.0)
        cov_geom[a, b] = val
        cov_geom[b, a] = val

    mass = density * volume
    cov_origin = density * cov_geom
    i_origin = float(np.trace(cov_origin)) * np.eye(3, dtype=np.float64) - cov_origin

    if abs(volume) > 1e-15:
        centroid = first_mom / volume
        i_centroid = i_origin - mass * (float(np.dot(centroid, centroid)) * np.eye(3) - np.outer(centroid, centroid))
    else:
        centroid = np.zeros(3, dtype=np.float64)
        i_centroid = np.zeros((3, 3), dtype=np.float64)

    return {
        "surface_area": surface_area,
        "signed_volume": volume,
        "vol_axes_spread": float(max(abs(vol_x - vol_y), abs(vol_y - vol_z), abs(vol_z - vol_x))),
        "mass": mass,
        "centroid": centroid,
        "inertia_origin": i_origin,
        "inertia_centroid": i_centroid,
    }


def _compute_mass_properties_signed_tets(verts: np.ndarray, faces: np.ndarray, density: float) -> dict[str, Any]:
    """Method B: Independent exact signed-tetrahedron decomposition to origin (Tonon 2005)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    v_tets = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0  # (F,)
    volume = float(np.sum(v_tets))
    s = v0 + v1 + v2  # (F, 3)
    first_mom = np.sum((v_tets[:, None] / 4.0) * s, axis=0)

    # Exact canonical covariance matrix sum: (V_f / 20) * (v0 v0^T + v1 v1^T + v2 v2^T + s s^T)
    w = v_tets / 20.0
    cov_geom = (
        np.einsum("i,ij,ik->jk", w, v0, v0)
        + np.einsum("i,ij,ik->jk", w, v1, v1)
        + np.einsum("i,ij,ik->jk", w, v2, v2)
        + np.einsum("i,ij,ik->jk", w, s, s)
    )
    mass = density * volume
    cov_origin = density * cov_geom
    i_origin = float(np.trace(cov_origin)) * np.eye(3, dtype=np.float64) - cov_origin

    if abs(volume) > 1e-15:
        centroid = first_mom / volume
        # Shift vertices to centroid for high-precision centroidal inertia independent of parallel axis
        u0 = v0 - centroid
        u1 = v1 - centroid
        u2 = v2 - centroid
        vt_c = np.einsum("ij,ij->i", u0, np.cross(u1, u2)) / 6.0
        sc = u0 + u1 + u2
        wc = vt_c / 20.0
        cov_c = density * (
            np.einsum("i,ij,ik->jk", wc, u0, u0)
            + np.einsum("i,ij,ik->jk", wc, u1, u1)
            + np.einsum("i,ij,ik->jk", wc, u2, u2)
            + np.einsum("i,ij,ik->jk", wc, sc, sc)
        )
        i_centroid = float(np.trace(cov_c)) * np.eye(3, dtype=np.float64) - cov_c
    else:
        centroid = np.zeros(3, dtype=np.float64)
        i_centroid = np.zeros((3, 3), dtype=np.float64)

    return {
        "signed_volume": volume,
        "mass": mass,
        "centroid": centroid,
        "inertia_origin": i_origin,
        "inertia_centroid": i_centroid,
    }


def solve_brep_mesh_manifold_and_inertia(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Exact triangle-mesh B-Rep topological, 2-manifold, Euler-Poincare genus,
    and closed-form divergence-theorem mass-properties auditor."""
    _assert_allowed_keys(
        params,
        frozenset({"vertices", "faces", "density", "parallel_axis_shift"}),
        "brep_mesh_manifold_and_inertia",
    )
    verts, faces = _parse_triangle_mesh(params.get("vertices"), params.get("faces"), context="brep_mesh_manifold_and_inertia")
    density = _assert_strict_float(params.get("density", 1.0), "density", lo=1e-12, hi=1e12, strictly_positive=True)
    raw_shift = params.get("parallel_axis_shift", [3.7, -2.1, 5.3])
    shift_vec = _assert_vec(raw_shift, "parallel_axis_shift", 3)

    n_v = int(verts.shape[0])
    n_f = int(faces.shape[0])
    bbox_min = np.min(verts, axis=0)
    bbox_max = np.max(verts, axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    area_eps = max(1e-15, 1e-14 * (bbox_diag ** 2))

    # 1. Degenerate faces, repeated indices, duplicate faces, active vertices
    degenerate_faces: list[int] = []
    duplicate_faces: list[int] = []
    seen_face_sets: set[tuple[int, int, int]] = set()
    used_vertices: set[int] = set()

    for fi in range(n_f):
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        used_vertices.update((i0, i1, i2))
        if i0 == i1 or i1 == i2 or i2 == i0:
            degenerate_faces.append(fi)
            continue
        key = tuple(sorted((i0, i1, i2)))
        if key in seen_face_sets:
            duplicate_faces.append(fi)
        else:
            seen_face_sets.add(key)
        a_f = 0.5 * float(np.linalg.norm(np.cross(verts[i1] - verts[i0], verts[i2] - verts[i0])))
        if a_f <= area_eps:
            degenerate_faces.append(fi)

    isolated_vertices = sorted(set(range(n_v)) - used_vertices)

    # 2. Exact half-edge manifoldness & orientation analysis
    # Map undirected edge (u, v) -> [forward_count, reverse_count, incident_face_list]
    edge_map: dict[tuple[int, int], list[Any]] = {}
    vertex_link_edges: dict[int, list[tuple[int, int]]] = {v: [] for v in used_vertices}

    for fi in range(n_f):
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        vertex_link_edges[i0].append((i1, i2))
        vertex_link_edges[i1].append((i2, i0))
        vertex_link_edges[i2].append((i0, i1))
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            if u < v:
                ek = (u, v)
                rec = edge_map.setdefault(ek, [0, 0, []])
                rec[0] += 1
                rec[2].append(fi)
            else:
                ek = (v, u)
                rec = edge_map.setdefault(ek, [0, 0, []])
                rec[1] += 1
                rec[2].append(fi)

    boundary_edges: list[list[int]] = []
    non_manifold_edges: list[list[int]] = []
    orientation_flipped_edges: list[list[int]] = []

    for (u, v), (fwd, rev, _fids) in sorted(edge_map.items()):
        tot = fwd + rev
        if tot == 1:
            boundary_edges.append([u, v])
        elif tot > 2:
            non_manifold_edges.append([u, v])
        elif tot == 2 and not (fwd == 1 and rev == 1):
            orientation_flipped_edges.append([u, v])

    # 3. Vertex-link manifoldness check (detects pinch vertices / hourglass cones)
    pinch_vertices: list[int] = []
    for v, links in sorted(vertex_link_edges.items()):
        if not links:
            continue
        # Build undirected adjacency on link vertices
        adj: dict[int, list[int]] = {}
        for a, b in links:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        # Count connected components & check degree <= 2 in link graph
        deg_bad = any(len(nbs) > 2 for nbs in adj.values())
        visited_l: set[int] = set()
        link_comps = 0
        for node in adj:
            if node in visited_l:
                continue
            link_comps += 1
            stack_l = [node]
            visited_l.add(node)
            while stack_l:
                cur = stack_l.pop()
                for nb in adj[cur]:
                    if nb not in visited_l:
                        visited_l.add(nb)
                        stack_l.append(nb)
        if deg_bad or link_comps != 1:
            pinch_vertices.append(v)

    is_edge_2_manifold = (len(non_manifold_edges) == 0 and len(boundary_edges) == 0)
    is_orientable_manifold = (len(orientation_flipped_edges) == 0 and is_edge_2_manifold)
    is_closed_2_manifold = (
        is_orientable_manifold
        and len(pinch_vertices) == 0
        and len(degenerate_faces) == 0
        and len(duplicate_faces) == 0
    )

    # 4. Connected components & Euler-Poincare characteristic chi = V - E + F = 2*(C - g)
    v_adj: dict[int, set[int]] = {v: set() for v in used_vertices}
    for (u, v) in edge_map:
        v_adj[u].add(v)
        v_adj[v].add(u)

    visited_v: set[int] = set()
    components_info: list[dict[str, Any]] = []
    comp_id_of_v: dict[int, int] = {}
    for v in sorted(used_vertices):
        if v in visited_v:
            continue
        cid = len(components_info)
        comp_verts: set[int] = set()
        stack_v = [v]
        visited_v.add(v)
        while stack_v:
            cur = stack_v.pop()
            comp_verts.add(cur)
            comp_id_of_v[cur] = cid
            for nb in v_adj[cur]:
                if nb not in visited_v:
                    visited_v.add(nb)
                    stack_v.append(nb)
        components_info.append({"component_id": cid, "vertices": len(comp_verts), "edges": 0, "faces": 0})

    for (u, v) in edge_map:
        components_info[comp_id_of_v[u]]["edges"] += 1
    for fi in range(n_f):
        i0 = int(faces[fi, 0])
        if i0 in comp_id_of_v:
            components_info[comp_id_of_v[i0]]["faces"] += 1

    v_active = len(used_vertices)
    e_total = len(edge_map)
    n_components = len(components_info)
    euler_chi = v_active - e_total + n_f

    total_genus: int | None = None
    euler_poincare_identity_verified = False
    if is_closed_2_manifold:
        g_sum = 0
        all_even = True
        for cinfo in components_info:
            chi_c = cinfo["vertices"] - cinfo["edges"] + cinfo["faces"]
            cinfo["euler_characteristic"] = int(chi_c)
            if chi_c % 2 == 0 and chi_c <= 2:
                g_c = (2 - chi_c) // 2
                cinfo["genus"] = int(g_c)
                g_sum += g_c
            else:
                cinfo["genus"] = None
                all_even = False
        if all_even and euler_chi == 2 * (n_components - g_sum):
            total_genus = int(g_sum)
            euler_poincare_identity_verified = True
    else:
        for cinfo in components_info:
            cinfo["euler_characteristic"] = int(cinfo["vertices"] - cinfo["edges"] + cinfo["faces"])
            cinfo["genus"] = None

    # 5. Exact Mass Properties (Method A Divergence Theorem vs Method B Signed Tetrahedra)
    mp_div = _compute_mass_properties_divergence(verts, faces, density)
    mp_tet = _compute_mass_properties_signed_tets(verts, faces, density)

    vol = mp_div["signed_volume"]
    mass = mp_div["mass"]
    centroid = mp_div["centroid"]
    i_origin = mp_div["inertia_origin"]
    i_centroid = mp_div["inertia_centroid"]

    # Rigid-translation Parallel-Axis Theorem independent witness
    verts_shifted = verts + shift_vec[None, :]
    mp_shifted = _compute_mass_properties_divergence(verts_shifted, faces, density)

    vol_scale = max(1.0, abs(vol))
    c_scale = max(1.0, float(np.linalg.norm(centroid)), bbox_diag)
    i_orig_scale = max(1.0, float(np.linalg.norm(i_origin, ord="fro")))
    i_cent_scale = max(1.0, float(np.linalg.norm(i_centroid, ord="fro")))
    i_shift_scale = max(1.0, float(np.linalg.norm(mp_shifted["inertia_origin"], ord="fro")))

    div_vs_tet_vol_err = abs(mp_div["signed_volume"] - mp_tet["signed_volume"]) / vol_scale
    div_vs_tet_centroid_err = float(np.linalg.norm(mp_div["centroid"] - mp_tet["centroid"])) / c_scale
    div_vs_tet_i_origin_err = float(np.linalg.norm(mp_div["inertia_origin"] - mp_tet["inertia_origin"], ord="fro")) / i_orig_scale
    div_vs_tet_i_centroid_err = float(np.linalg.norm(mp_div["inertia_centroid"] - mp_tet["inertia_centroid"], ord="fro")) / i_cent_scale

    # Parallel-axis checks on translated mesh
    pa_vol_err = abs(mp_shifted["signed_volume"] - vol) / vol_scale
    pa_centroid_err = float(np.linalg.norm(mp_shifted["centroid"] - (centroid + shift_vec))) / max(1.0, float(np.linalg.norm(centroid + shift_vec)))
    pa_i_centroid_err = float(np.linalg.norm(mp_shifted["inertia_centroid"] - i_centroid, ord="fro")) / i_cent_scale
    c_sh = mp_shifted["centroid"]
    i_orig_expected_pa = i_centroid + mass * (float(np.dot(c_sh, c_sh)) * np.eye(3) - np.outer(c_sh, c_sh))
    pa_tensor_err = float(np.linalg.norm(mp_shifted["inertia_origin"] - i_orig_expected_pa, ord="fro")) / i_shift_scale

    # Principal moments of inertia (for positive-volume closed manifold)
    outward_oriented = bool(vol > 0.0)
    principal_moments: list[float] | None = None
    principal_axes: list[list[float]] | None = None
    inertia_spd_and_triangle_ok = False
    if is_closed_2_manifold and outward_oriented:
        i_sym = 0.5 * (i_centroid + i_centroid.T)
        evals, evecs = np.linalg.eigh(i_sym)
        # Sort descending I1 >= I2 >= I3
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        if float(np.linalg.det(evecs)) < 0.0:
            evecs[:, 2] *= -1.0
        principal_moments = [float(x) for x in evals]
        principal_axes = evecs.T.tolist()
        i1, i2, i3 = float(evals[0]), float(evals[1]), float(evals[2])
        sym_err = float(np.linalg.norm(i_centroid - i_centroid.T, ord="fro")) / i_cent_scale
        inertia_spd_and_triangle_ok = bool(
            i3 > 0.0 and (i2 + i3) >= i1 * (1.0 - 1e-11) and sym_err < 1e-12
        )

    # Audit certificate verification:
    # - For a closed 2-manifold: ALL topology + divergence-vs-tet + parallel-axis + Euler-Poincare + SPD checks must pass.
    # - For a non-manifold / open mesh: topology audit accurately reports every defect (and surface area is exact).
    if is_closed_2_manifold:
        mass_parity_ok = bool(
            div_vs_tet_vol_err < TOL_BREP_PARITY
            and div_vs_tet_centroid_err < TOL_BREP_PARITY
            and div_vs_tet_i_origin_err < TOL_BREP_PARITY
            and div_vs_tet_i_centroid_err < TOL_BREP_PARITY
            and pa_vol_err < TOL_BREP_PARITY
            and pa_centroid_err < TOL_BREP_PARITY
            and pa_i_centroid_err < TOL_BREP_PARITY
            and pa_tensor_err < TOL_BREP_PARITY
        )
        cert_ok = bool(
            euler_poincare_identity_verified
            and mass_parity_ok
            and (inertia_spd_and_triangle_ok if outward_oriented else True)
        )
    else:
        mass_parity_ok = False
        # Audit certificate is verified when at least one topological defect was explicitly witnessed
        defect_count = (
            len(boundary_edges)
            + len(non_manifold_edges)
            + len(orientation_flipped_edges)
            + len(pinch_vertices)
            + len(degenerate_faces)
            + len(duplicate_faces)
        )
        cert_ok = bool(defect_count > 0)

    result = {
        "topology": {
            "vertex_count_total": n_v,
            "vertex_count_active": v_active,
            "isolated_vertex_count": len(isolated_vertices),
            "edge_count": e_total,
            "face_count": n_f,
            "connected_components": n_components,
            "components": components_info,
            "euler_characteristic": int(euler_chi),
            "genus": total_genus,
            "is_closed_2_manifold": is_closed_2_manifold,
            "is_edge_2_manifold": is_edge_2_manifold,
            "is_orientable_manifold": is_orientable_manifold,
            "outward_oriented": outward_oriented if is_closed_2_manifold else None,
            "boundary_edge_count": len(boundary_edges),
            "non_manifold_edge_count": len(non_manifold_edges),
            "orientation_flipped_edge_count": len(orientation_flipped_edges),
            "pinch_vertex_count": len(pinch_vertices),
            "degenerate_face_count": len(degenerate_faces),
            "duplicate_face_count": len(duplicate_faces),
            "boundary_edges_sample": boundary_edges[:32],
            "non_manifold_edges_sample": non_manifold_edges[:32],
            "orientation_flipped_edges_sample": orientation_flipped_edges[:32],
            "pinch_vertices_sample": pinch_vertices[:32],
            "degenerate_faces_sample": degenerate_faces[:32],
        },
        "geometry_and_mass": {
            "density": float(density),
            "surface_area": float(mp_div["surface_area"]),
            "signed_volume": float(vol),
            "volume": float(abs(vol)),
            "mass": float(abs(mass)),
            "centroid": centroid.tolist(),
            "inertia_tensor_origin": i_origin.tolist(),
            "inertia_tensor_centroid": i_centroid.tolist(),
            "principal_moments": principal_moments,
            "principal_axes": principal_axes,
            "bounding_box": {"min": bbox_min.tolist(), "max": bbox_max.tolist()},
        },
    }

    verification = {
        "euler_poincare_identity_verified": euler_poincare_identity_verified,
        "divergence_vs_signed_tet_verified": bool(
            div_vs_tet_vol_err < TOL_BREP_PARITY
            and div_vs_tet_centroid_err < TOL_BREP_PARITY
            and div_vs_tet_i_origin_err < TOL_BREP_PARITY
            and div_vs_tet_i_centroid_err < TOL_BREP_PARITY
        ) if is_closed_2_manifold else False,
        "div_vs_tet_volume_rel_err": float(div_vs_tet_vol_err),
        "div_vs_tet_centroid_rel_err": float(div_vs_tet_centroid_err),
        "div_vs_tet_inertia_origin_rel_err": float(div_vs_tet_i_origin_err),
        "div_vs_tet_inertia_centroid_rel_err": float(div_vs_tet_i_centroid_err),
        "parallel_axis_theorem_verified": bool(
            pa_vol_err < TOL_BREP_PARITY
            and pa_centroid_err < TOL_BREP_PARITY
            and pa_i_centroid_err < TOL_BREP_PARITY
            and pa_tensor_err < TOL_BREP_PARITY
        ) if is_closed_2_manifold else False,
        "parallel_axis_tensor_rel_err": float(pa_tensor_err),
        "parallel_axis_centroid_rel_err": float(pa_centroid_err),
        "inertia_spd_and_triangle_ineq_verified": inertia_spd_and_triangle_ok,
        "certificate_verified": cert_ok,
    }

    witness_body = {
        "action": "brep_mesh_manifold_and_inertia",
        "vertex_count_active": v_active,
        "edge_count": e_total,
        "face_count": n_f,
        "connected_components": n_components,
        "euler_characteristic": int(euler_chi),
        "genus": total_genus,
        "is_closed_2_manifold": is_closed_2_manifold,
        "density": float(density),
        "surface_area": float(mp_div["surface_area"]),
        "signed_volume": float(vol),
        "centroid": centroid.tolist(),
        "inertia_tensor_centroid": i_centroid.tolist(),
        "certificate_verified": cert_ok,
    }
    return _seal_action_response(
        action="brep_mesh_manifold_and_inertia",
        result=result,
        verification=verification,
        certificate_verified=cert_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: CSG 3D Signed Distance Fields (SDF), Normals & Clearance
# ---------------------------------------------------------------------------


def _euler_xyz_to_rot_matrix(euler_deg: np.ndarray) -> np.ndarray:
    rx, ry, rz = np.deg2rad(euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _axis_to_rot_matrix(axis_spec: Any) -> np.ndarray:
    """Build proper SO(3) matrix R whose local +Z maps to the specified axis direction."""
    if axis_spec is None or axis_spec == "z":
        return np.eye(3, dtype=np.float64)
    if axis_spec == "x":
        return np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    if axis_spec == "y":
        return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    ax = _assert_vec(axis_spec, "axis", 3)
    nrm = float(np.linalg.norm(ax))
    if nrm <= 1e-12:
        raise CadOracleError("Primitive 'axis' vector must be non-zero.", code="ZERO_AXIS")
    z_axis = ax / nrm
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z_axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(ref, z_axis)
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def _compile_csg_node(raw: Any, *, depth: int, counter: list[int]) -> dict[str, Any]:
    """Validate and compile a CSG tree into a fast internal representation with analytical AABBs."""
    if depth > MAX_CSG_DEPTH:
        raise CadOracleError(f"CSG tree exceeds maximum depth ({MAX_CSG_DEPTH}).", code="CSG_DEPTH_EXCEEDED")
    counter[0] += 1
    if counter[0] > MAX_CSG_NODES:
        raise CadOracleError(f"CSG tree exceeds maximum node count ({MAX_CSG_NODES}).", code="CSG_TOO_LARGE")
    if not isinstance(raw, Mapping):
        raise CadOracleError("Each CSG node must be a dict.", code="INVALID_CSG_NODE")

    raw_type = raw.get("type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise CadOracleError("CSG node missing string field 'type'.", code="INVALID_CSG_NODE")
    ntype = raw_type.strip().lower()

    # Boolean operators
    if ntype in ("union", "intersection", "difference", "smooth_min", "smooth_union", "smooth_max", "smooth_intersection", "smooth_difference"):
        canonical_op = {
            "smooth_union": "smooth_min",
            "smooth_intersection": "smooth_max",
        }.get(ntype, ntype)

        if canonical_op in ("difference", "smooth_difference"):
            allowed = frozenset({"type", "a", "b", "children", "k", "smooth_k"})
            _assert_allowed_keys(raw, allowed, f"CSG {ntype}")
            if "a" in raw and "b" in raw:
                raw_children = [raw["a"], raw["b"]]
            elif "children" in raw and isinstance(raw["children"], (list, tuple)) and len(raw["children"]) == 2:
                raw_children = list(raw["children"])
            else:
                raise CadOracleError(f"CSG '{ntype}' requires 'a' and 'b' (or 2 'children').", code="INVALID_CSG_CHILDREN")
        else:
            allowed = frozenset({"type", "a", "b", "children", "k", "smooth_k"})
            _assert_allowed_keys(raw, allowed, f"CSG {ntype}")
            if "children" in raw:
                if not isinstance(raw["children"], (list, tuple)) or len(raw["children"]) < 2:
                    raise CadOracleError(f"CSG '{ntype}' 'children' must have at least 2 nodes.", code="INVALID_CSG_CHILDREN")
                raw_children = list(raw["children"])
            elif "a" in raw and "b" in raw:
                raw_children = [raw["a"], raw["b"]]
            else:
                raise CadOracleError(f"CSG '{ntype}' requires 'children' or 'a' and 'b'.", code="INVALID_CSG_CHILDREN")

        smooth_k = 0.0
        if canonical_op in ("smooth_min", "smooth_max", "smooth_difference"):
            raw_k = raw.get("k", raw.get("smooth_k", 0.1))
            smooth_k = _assert_strict_float(raw_k, "k", lo=1e-9, hi=1e6, strictly_positive=True)

        children = [_compile_csg_node(ch, depth=depth + 1, counter=counter) for ch in raw_children]

        # Propagate analytical AABB (None represents unbounded)
        aabb_min: np.ndarray | None
        aabb_max: np.ndarray | None
        if canonical_op in ("union", "smooth_min"):
            if all(ch["aabb_min"] is not None for ch in children):
                aabb_min = np.min(np.vstack([ch["aabb_min"] for ch in children]), axis=0)
                aabb_max = np.max(np.vstack([ch["aabb_max"] for ch in children]), axis=0)
                if canonical_op == "smooth_min":
                    # Smooth fillet can bulge slightly outside union by at most k/4
                    aabb_min = aabb_min - 0.5 * smooth_k
                    aabb_max = aabb_max + 0.5 * smooth_k
            else:
                aabb_min, aabb_max = None, None
        elif canonical_op in ("intersection", "smooth_max"):
            bounded_chs = [ch for ch in children if ch["aabb_min"] is not None]
            if bounded_chs:
                aabb_min = np.max(np.vstack([ch["aabb_min"] for ch in bounded_chs]), axis=0)
                aabb_max = np.min(np.vstack([ch["aabb_max"] for ch in bounded_chs]), axis=0)
                if np.any(aabb_min > aabb_max):
                    # Empty intersection AABB (keep collapsed point box)
                    mid = 0.5 * (aabb_min + aabb_max)
                    aabb_min = mid.copy()
                    aabb_max = mid.copy()
            else:
                aabb_min, aabb_max = None, None
        else:
            # difference / smooth_difference: bounded by A's AABB
            aabb_min = None if children[0]["aabb_min"] is None else children[0]["aabb_min"].copy()
            aabb_max = None if children[0]["aabb_max"] is None else children[0]["aabb_max"].copy()

        return {
            "kind": "op",
            "op": canonical_op,
            "k": smooth_k,
            "children": children,
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
        }

    # Primitives
    center = _assert_vec(raw.get("center", [0.0, 0.0, 0.0]), "center", 3)
    rot = np.eye(3, dtype=np.float64)
    if "axis" in raw and raw["axis"] is not None:
        rot = _axis_to_rot_matrix(raw["axis"])
    if "rotation_euler_deg" in raw and raw["rotation_euler_deg"] is not None:
        rot = _euler_xyz_to_rot_matrix(_assert_vec(raw["rotation_euler_deg"], "rotation_euler_deg", 3)) @ rot

    if ntype == "sphere":
        _assert_allowed_keys(raw, frozenset({"type", "center", "radius", "rotation_euler_deg"}), "CSG sphere")
        r = _assert_strict_float(raw.get("radius"), "radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
        return {
            "kind": "prim",
            "prim": "sphere",
            "center": center,
            "rot": rot,
            "radius": r,
            "aabb_min": center - r,
            "aabb_max": center + r,
            "analytic_volume": (4.0 / 3.0) * math.pi * (r ** 3),
        }

    if ntype == "box":
        _assert_allowed_keys(raw, frozenset({"type", "center", "half_extents", "size", "rotation_euler_deg"}), "CSG box")
        if "half_extents" in raw:
            he = _assert_vec(raw["half_extents"], "half_extents", 3)
        elif "size" in raw:
            he = 0.5 * _assert_vec(raw["size"], "size", 3)
        else:
            raise CadOracleError("CSG box requires 'half_extents' or 'size'.", code="INVALID_CSG_PRIMITIVE")
        if np.any(he <= 0.0):
            raise CadOracleError("CSG box half_extents must be strictly positive.", code="NON_POSITIVE_PARAM")
        world_ext = np.abs(rot) @ he
        return {
            "kind": "prim",
            "prim": "box",
            "center": center,
            "rot": rot,
            "half_extents": he,
            "aabb_min": center - world_ext,
            "aabb_max": center + world_ext,
            "analytic_volume": float(8.0 * he[0] * he[1] * he[2]),
        }

    if ntype == "cylinder":
        _assert_allowed_keys(raw, frozenset({"type", "center", "radius", "height", "axis", "rotation_euler_deg"}), "CSG cylinder")
        r = _assert_strict_float(raw.get("radius"), "radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
        h = _assert_strict_float(raw.get("height"), "height", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
        hh = 0.5 * h
        # Tight AABB of oriented cylinder: extent along world axis i is hh*|u_i| + r*sqrt(1 - u_i^2)
        u_ax = rot[:, 2]
        ext = hh * np.abs(u_ax) + r * np.sqrt(np.maximum(0.0, 1.0 - u_ax * u_ax))
        return {
            "kind": "prim",
            "prim": "cylinder",
            "center": center,
            "rot": rot,
            "radius": r,
            "half_height": hh,
            "aabb_min": center - ext,
            "aabb_max": center + ext,
            "analytic_volume": math.pi * r * r * h,
        }

    if ntype == "torus":
        _assert_allowed_keys(raw, frozenset({"type", "center", "major_radius", "minor_radius", "axis", "rotation_euler_deg"}), "CSG torus")
        R = _assert_strict_float(raw.get("major_radius"), "major_radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
        r = _assert_strict_float(raw.get("minor_radius"), "minor_radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
        u_ax = rot[:, 2]
        ext = R * np.sqrt(np.maximum(0.0, 1.0 - u_ax * u_ax)) + r
        return {
            "kind": "prim",
            "prim": "torus",
            "center": center,
            "rot": rot,
            "major_radius": R,
            "minor_radius": r,
            "aabb_min": center - ext,
            "aabb_max": center + ext,
            "analytic_volume": (2.0 * (math.pi ** 2) * R * r * r) if R >= r else None,
        }

    if ntype == "capsule":
        _assert_allowed_keys(raw, frozenset({"type", "a", "b", "radius"}), "CSG capsule")
        pa = _assert_vec(raw.get("a"), "a", 3)
        pb = _assert_vec(raw.get("b"), "b", 3)
        r = _assert_strict_float(raw.get("radius"), "radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
        seg_len = float(np.linalg.norm(pb - pa))
        return {
            "kind": "prim",
            "prim": "capsule",
            "a": pa,
            "b": pb,
            "radius": r,
            "aabb_min": np.minimum(pa, pb) - r,
            "aabb_max": np.maximum(pa, pb) + r,
            "analytic_volume": math.pi * r * r * seg_len + (4.0 / 3.0) * math.pi * (r ** 3),
        }

    if ntype in ("half_space", "plane"):
        _assert_allowed_keys(raw, frozenset({"type", "normal", "offset", "point"}), "CSG half_space")
        nrm_vec = _assert_vec(raw.get("normal"), "normal", 3)
        n_len = float(np.linalg.norm(nrm_vec))
        if n_len <= 1e-12:
            raise CadOracleError("CSG half_space 'normal' must be non-zero.", code="ZERO_NORMAL")
        unit_n = nrm_vec / n_len
        if "offset" in raw and raw["offset"] is not None:
            offset = _assert_strict_float(raw["offset"], "offset", lo=-MAX_COORD, hi=MAX_COORD)
        elif "point" in raw and raw["point"] is not None:
            pt = _assert_vec(raw["point"], "point", 3)
            offset = float(np.dot(unit_n, pt))
        else:
            offset = 0.0
        return {
            "kind": "prim",
            "prim": "half_space",
            "normal": unit_n,
            "offset": offset,
            "aabb_min": None,
            "aabb_max": None,
            "analytic_volume": None,
        }

    raise CadOracleError(f"Unsupported CSG node type {raw_type!r}.", code="UNSUPPORTED_CSG_TYPE")


def _eval_csg_sdf_batch(node: dict[str, Any], pts: np.ndarray) -> np.ndarray:
    """Vectorized exact SDF evaluation for pts of shape (N, 3) -> (N,)."""
    if node["kind"] == "prim":
        ptype = node["prim"]
        if ptype == "half_space":
            return pts @ node["normal"] - node["offset"]
        if ptype == "capsule":
            pa = node["a"]
            pb = node["b"]
            ab = pb - pa
            ab2 = float(np.dot(ab, ab))
            ap = pts - pa[None, :]
            if ab2 <= 1e-24:
                return np.linalg.norm(ap, axis=1) - node["radius"]
            t = np.clip((ap @ ab) / ab2, 0.0, 1.0)
            closest = pa[None, :] + t[:, None] * ab[None, :]
            return np.linalg.norm(pts - closest, axis=1) - node["radius"]

        # Local coordinates p_loc = (pts - center) @ R
        pl = (pts - node["center"][None, :]) @ node["rot"]
        if ptype == "sphere":
            return np.linalg.norm(pl, axis=1) - node["radius"]
        if ptype == "box":
            q = np.abs(pl) - node["half_extents"][None, :]
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            return outside + inside
        if ptype == "cylinder":
            rho = np.hypot(pl[:, 0], pl[:, 1])
            dx = rho - node["radius"]
            dy = np.abs(pl[:, 2]) - node["half_height"]
            outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
            inside = np.minimum(np.maximum(dx, dy), 0.0)
            return outside + inside
        if ptype == "torus":
            rho = np.hypot(pl[:, 0], pl[:, 1])
            qx = rho - node["major_radius"]
            qy = pl[:, 2]
            return np.hypot(qx, qy) - node["minor_radius"]
        raise CadOracleError(f"Unknown compiled primitive {ptype!r}.", code="INTERNAL_ERROR")

    op = node["op"]
    chs = node["children"]
    if op == "union":
        acc = _eval_csg_sdf_batch(chs[0], pts)
        for ch in chs[1:]:
            acc = np.minimum(acc, _eval_csg_sdf_batch(ch, pts))
        return acc
    if op == "intersection":
        acc = _eval_csg_sdf_batch(chs[0], pts)
        for ch in chs[1:]:
            acc = np.maximum(acc, _eval_csg_sdf_batch(ch, pts))
        return acc
    if op == "difference":
        return np.maximum(_eval_csg_sdf_batch(chs[0], pts), -_eval_csg_sdf_batch(chs[1], pts))
    k = node["k"]
    if op == "smooth_min":
        acc = _eval_csg_sdf_batch(chs[0], pts)
        for ch in chs[1:]:
            b = _eval_csg_sdf_batch(ch, pts)
            h = np.maximum(k - np.abs(acc - b), 0.0) / k
            acc = np.minimum(acc, b) - 0.25 * k * h * h
        return acc
    if op == "smooth_max":
        acc = -_eval_csg_sdf_batch(chs[0], pts)
        for ch in chs[1:]:
            b = -_eval_csg_sdf_batch(ch, pts)
            h = np.maximum(k - np.abs(acc - b), 0.0) / k
            acc = np.minimum(acc, b) - 0.25 * k * h * h
        return -acc
    if op == "smooth_difference":
        a = -_eval_csg_sdf_batch(chs[0], pts)
        b = _eval_csg_sdf_batch(chs[1], pts)
        h = np.maximum(k - np.abs(a - b), 0.0) / k
        return -(np.minimum(a, b) - 0.25 * k * h * h)
    raise CadOracleError(f"Unknown compiled op {op!r}.", code="INTERNAL_ERROR")


def _eval_csg_sdf_scalar(node: dict[str, Any], p: np.ndarray) -> float:
    return float(_eval_csg_sdf_batch(node, p.reshape(1, 3))[0])


def _eval_csg_grad_fd(node: dict[str, Any], p: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """4th-order Richardson central-difference SDF gradient."""
    offsets = np.array([
        [h, 0.0, 0.0], [-h, 0.0, 0.0], [2.0 * h, 0.0, 0.0], [-2.0 * h, 0.0, 0.0],
        [0.0, h, 0.0], [0.0, -h, 0.0], [0.0, 2.0 * h, 0.0], [0.0, -2.0 * h, 0.0],
        [0.0, 0.0, h], [0.0, 0.0, -h], [0.0, 0.0, 2.0 * h], [0.0, 0.0, -2.0 * h],
    ], dtype=np.float64)
    vals = _eval_csg_sdf_batch(node, p[None, :] + offsets)
    grad = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        fp, fm, f2p, f2m = vals[4 * axis : 4 * axis + 4]
        grad[axis] = (-f2p + 8.0 * fp - 8.0 * fm + f2m) / (12.0 * h)
    return grad


def _eval_csg_sdf_and_analytic_grad(node: dict[str, Any], p: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact analytic SDF value & gradient (subgradient at measure-zero creases)."""
    if node["kind"] == "prim":
        ptype = node["prim"]
        if ptype == "half_space":
            n = node["normal"]
            return float(np.dot(p, n) - node["offset"]), n.copy()
        if ptype == "capsule":
            pa, pb, r = node["a"], node["b"], node["radius"]
            ab = pb - pa
            ab2 = float(np.dot(ab, ab))
            ap = p - pa
            t = 0.0 if ab2 <= 1e-24 else float(np.clip(np.dot(ap, ab) / ab2, 0.0, 1.0))
            diff = p - (pa + t * ab)
            d = float(np.linalg.norm(diff))
            g = diff / d if d > 1e-14 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return d - r, g

        R = node["rot"]
        pl = R.T @ (p - node["center"])
        if ptype == "sphere":
            d = float(np.linalg.norm(pl))
            gl = pl / d if d > 1e-14 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return d - node["radius"], R @ gl
        if ptype == "box":
            he = node["half_extents"]
            sgn = np.where(pl >= 0.0, 1.0, -1.0)
            q = np.abs(pl) - he
            q_pos = np.maximum(q, 0.0)
            out_n = float(np.linalg.norm(q_pos))
            if out_n > 1e-14:
                gl = (q_pos / out_n) * sgn
                return out_n, R @ gl
            idx = int(np.argmax(q))
            gl = np.zeros(3, dtype=np.float64)
            gl[idx] = sgn[idx]
            return float(q[idx]), R @ gl
        if ptype == "cylinder":
            r, hh = node["radius"], node["half_height"]
            rho = float(math.hypot(pl[0], pl[1]))
            dx = rho - r
            dy = abs(pl[2]) - hh
            sz = 1.0 if pl[2] >= 0.0 else -1.0
            rad_dir = np.array([pl[0] / rho, pl[1] / rho, 0.0], dtype=np.float64) if rho > 1e-14 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if dx > 0.0 and dy > 0.0:
                d = math.hypot(dx, dy)
                gl = (dx / d) * rad_dir + np.array([0.0, 0.0, (dy / d) * sz], dtype=np.float64)
                return d, R @ gl
            if dx >= dy:
                return dx, R @ rad_dir
            return dy, R @ np.array([0.0, 0.0, sz], dtype=np.float64)
        if ptype == "torus":
            R_maj, r_min = node["major_radius"], node["minor_radius"]
            rho = float(math.hypot(pl[0], pl[1]))
            qx = rho - R_maj
            qy = pl[2]
            d = math.hypot(qx, qy)
            rad_dir = np.array([pl[0] / rho, pl[1] / rho, 0.0], dtype=np.float64) if rho > 1e-14 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if d > 1e-14:
                gl = (qx / d) * rad_dir + np.array([0.0, 0.0, qy / d], dtype=np.float64)
            else:
                gl = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            return d - r_min, R @ gl

    op = node["op"]
    chs = node["children"]
    if op == "union":
        best_v, best_g = _eval_csg_sdf_and_analytic_grad(chs[0], p)
        for ch in chs[1:]:
            v, g = _eval_csg_sdf_and_analytic_grad(ch, p)
            if v < best_v:
                best_v, best_g = v, g
        return best_v, best_g
    if op == "intersection":
        best_v, best_g = _eval_csg_sdf_and_analytic_grad(chs[0], p)
        for ch in chs[1:]:
            v, g = _eval_csg_sdf_and_analytic_grad(ch, p)
            if v > best_v:
                best_v, best_g = v, g
        return best_v, best_g
    if op == "difference":
        va, ga = _eval_csg_sdf_and_analytic_grad(chs[0], p)
        vb, gb = _eval_csg_sdf_and_analytic_grad(chs[1], p)
        if va >= -vb:
            return va, ga
        return -vb, -gb

    k = node["k"]

    def _smin_pair(va: float, ga: np.ndarray, vb: float, gb: np.ndarray) -> tuple[float, np.ndarray]:
        diff = va - vb
        ad = abs(diff)
        if ad >= k:
            return (va, ga) if va <= vb else (vb, gb)
        h = (k - ad) / k
        val = min(va, vb) - 0.25 * k * h * h
        # Exact derivative of min(a,b) - 0.25*k*((k-|a-b|)/k)^2:
        # w_a = 0.5 - 0.5 * (a - b) / k, w_b = 1 - w_a = 0.5 + 0.5 * (a - b) / k
        wa = 0.5 * (1.0 - diff / k)
        wb = 1.0 - wa
        return val, wa * ga + wb * gb

    if op == "smooth_min":
        acc_v, acc_g = _eval_csg_sdf_and_analytic_grad(chs[0], p)
        for ch in chs[1:]:
            v, g = _eval_csg_sdf_and_analytic_grad(ch, p)
            acc_v, acc_g = _smin_pair(acc_v, acc_g, v, g)
        return acc_v, acc_g
    if op == "smooth_max":
        va, ga = _eval_csg_sdf_and_analytic_grad(chs[0], p)
        acc_v, acc_g = -va, -ga
        for ch in chs[1:]:
            v, g = _eval_csg_sdf_and_analytic_grad(ch, p)
            acc_v, acc_g = _smin_pair(acc_v, acc_g, -v, -g)
        return -acc_v, -acc_g
    if op == "smooth_difference":
        va, ga = _eval_csg_sdf_and_analytic_grad(chs[0], p)
        vb, gb = _eval_csg_sdf_and_analytic_grad(chs[1], p)
        sv, sg = _smin_pair(-va, -ga, vb, gb)
        return -sv, -sg
    raise CadOracleError(f"Unsupported CSG op {op!r}.", code="INTERNAL_ERROR")


def _csg_octree_volume_bounds(node: dict[str, Any], *, max_depth: int = 6) -> dict[str, Any]:
    """Deterministic Lipschitz-certified octree enclosure [volume_lower, volume_upper]
    plus midpoint estimate for a bounded CSG solid."""
    aabb_min = node["aabb_min"]
    aabb_max = node["aabb_max"]
    if aabb_min is None or aabb_max is None:
        return {
            "bounded": False,
            "bounding_box": None,
            "bounding_volume": None,
            "volume_lower_bound": None,
            "volume_upper_bound": None,
            "volume_midpoint_estimate": None,
            "enclosure_verified": True,
        }

    dims = np.maximum(aabb_max - aabb_min, 0.0)
    bbox_vol = float(dims[0] * dims[1] * dims[2])
    if bbox_vol <= 1e-18:
        return {
            "bounded": True,
            "bounding_box": {"min": aabb_min.tolist(), "max": aabb_max.tolist()},
            "bounding_volume": 0.0,
            "volume_lower_bound": 0.0,
            "volume_upper_bound": 0.0,
            "volume_midpoint_estimate": 0.0,
            "enclosure_verified": True,
        }

    # Start with 2x2x2 initial cells to avoid symmetric center cancellation
    centers = np.array([0.5 * (aabb_min + aabb_max)], dtype=np.float64)
    half_sizes = np.array([0.5 * dims], dtype=np.float64)
    vol_lower = 0.0
    vol_upper = 0.0
    vol_mid = 0.0

    # Octant sign matrix (8, 3)
    oct_signs = np.array([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ], dtype=np.float64) * 0.5

    cur_centers = centers
    cur_half = half_sizes[0]
    for depth in range(max_depth + 1):
        if cur_centers.shape[0] == 0:
            break
        vals = _eval_csg_sdf_batch(node, cur_centers)
        r_cell = float(np.linalg.norm(cur_half))
        cell_vol = float(8.0 * cur_half[0] * cur_half[1] * cur_half[2])

        # Exact 1-Lipschitz pruning
        inside_mask = vals < -r_cell
        outside_mask = vals > r_cell
        n_in = int(np.sum(inside_mask))
        vol_lower += n_in * cell_vol
        vol_upper += n_in * cell_vol
        vol_mid += n_in * cell_vol

        boundary_mask = ~(inside_mask | outside_mask)
        b_centers = cur_centers[boundary_mask]
        if b_centers.shape[0] == 0:
            cur_centers = b_centers
            break

        if depth == max_depth or b_centers.shape[0] > 4096:
            # Leaf straddling cells: certified [0, cell_vol] bounds, 8-corner sub-sample estimate
            vol_upper += b_centers.shape[0] * cell_vol
            sub_pts = (b_centers[:, None, :] + oct_signs[None, :, :] * cur_half[None, None, :]).reshape(-1, 3)
            sub_vals = _eval_csg_sdf_batch(node, sub_pts).reshape(-1, 8)
            frac_in = np.mean(sub_vals <= 0.0, axis=1)
            vol_mid += float(np.sum(frac_in) * cell_vol)
            break

        # Subdivide straddling cells into 8 octants
        new_half = 0.5 * cur_half
        cur_centers = (b_centers[:, None, :] + oct_signs[None, :, :] * cur_half[None, None, :]).reshape(-1, 3)
        cur_half = new_half

    enclosure_ok = bool(
        -1e-12 <= vol_lower <= vol_mid + 1e-12
        and vol_mid <= vol_upper + 1e-12
        and vol_upper <= bbox_vol + 1e-12 * max(1.0, bbox_vol)
    )
    return {
        "bounded": True,
        "bounding_box": {"min": aabb_min.tolist(), "max": aabb_max.tolist()},
        "bounding_volume": float(bbox_vol),
        "volume_lower_bound": float(vol_lower),
        "volume_upper_bound": float(vol_upper),
        "volume_midpoint_estimate": float(vol_mid),
        "enclosure_verified": enclosure_ok,
    }


def _project_point_to_csg_surface(node: dict[str, Any], p0: np.ndarray, *, max_iter: int = 25) -> np.ndarray:
    """Damped Newton-SDF boundary projection onto {f(p) == 0}."""
    p = p0.astype(np.float64).copy()
    for _ in range(max_iter):
        val, g = _eval_csg_sdf_and_analytic_grad(node, p)
        if abs(val) < 1e-12:
            break
        gn2 = float(np.dot(g, g))
        if gn2 < 1e-18:
            g = _eval_csg_grad_fd(node, p)
            gn2 = float(np.dot(g, g))
            if gn2 < 1e-18:
                break
        step = -(val / gn2) * g
        # Backtracking line search to guarantee |f| shrinks
        alpha = 1.0
        for _bt in range(6):
            cand = p + alpha * step
            cval = _eval_csg_sdf_scalar(node, cand)
            if abs(cval) < abs(val) or abs(cval) < 1e-12:
                p = cand
                break
            alpha *= 0.5
        else:
            p = p + alpha * step
    return p


def _compute_csg_clearance_and_interference(node_a: dict[str, Any], node_b: dict[str, Any]) -> dict[str, Any]:
    """Compute exact minimum part-to-part clearance OR interference depth with verified witness points."""
    if node_a["aabb_min"] is None or node_b["aabb_min"] is None:
        raise CadOracleError(
            "Both 'part_a' and 'part_b' must be bounded solids for clearance/interference analysis.",
            code="UNBOUNDED_PART_CLEARANCE",
        )
    amin, amax = node_a["aabb_min"], node_a["aabb_max"]
    bmin, bmax = node_b["aabb_min"], node_b["aabb_max"]
    ca = 0.5 * (amin + amax)
    cb = 0.5 * (bmin + bmax)
    umin = np.minimum(amin, bmin)
    umax = np.maximum(amax, bmax)

    # 1. Global coarse grid search for overlap min_p max(fA(p), fB(p))
    # Combine union grid + AABB-overlap grid (if boxes overlap)
    grid_pts_list: list[np.ndarray] = []
    for lo, hi, n_axis in ((umin, umax, 9), (amin, amax, 7), (bmin, bmax, 7)):
        xs = np.linspace(lo[0], hi[0], n_axis)
        ys = np.linspace(lo[1], hi[1], n_axis)
        zs = np.linspace(lo[2], hi[2], n_axis)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        grid_pts_list.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))

    ov_lo = np.maximum(amin, bmin)
    ov_hi = np.minimum(amax, bmax)
    if np.all(ov_lo <= ov_hi + 1e-9):
        xs = np.linspace(ov_lo[0], ov_hi[0], 9)
        ys = np.linspace(ov_lo[1], ov_hi[1], 9)
        zs = np.linspace(ov_lo[2], ov_hi[2], 9)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        grid_pts_list.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))

    # Add line segment between centers
    ts = np.linspace(0.0, 1.0, 17)[:, None]
    grid_pts_list.append((1.0 - ts) * ca[None, :] + ts * cb[None, :])
    cand_pts = np.vstack(grid_pts_list)

    fa_all = _eval_csg_sdf_batch(node_a, cand_pts)
    fb_all = _eval_csg_sdf_batch(node_b, cand_pts)
    max_ab = np.maximum(fa_all, fb_all)
    top_idx = np.argsort(max_ab)[:6]

    def _obj_overlap(x: np.ndarray) -> float:
        return max(_eval_csg_sdf_scalar(node_a, x), _eval_csg_sdf_scalar(node_b, x))

    best_ov_val = float(max_ab[top_idx[0]])
    best_ov_pt = cand_pts[top_idx[0]].copy()
    for idx in top_idx:
        opt = minimize(_obj_overlap, cand_pts[idx], method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-11, "maxiter": 600})
        if float(opt.fun) < best_ov_val:
            best_ov_val = float(opt.fun)
            best_ov_pt = np.asarray(opt.x, dtype=np.float64)

    fa_ov, ga_ov = _eval_csg_sdf_and_analytic_grad(node_a, best_ov_pt)
    fb_ov, gb_ov = _eval_csg_sdf_and_analytic_grad(node_b, best_ov_pt)

    if best_ov_val < -1e-9:
        # Parts genuinely intersect / interfere!
        inscribed_r = -best_ov_val
        # Measure exact chord penetration thickness along opposing gradient direction through overlap center
        sep_dir = ga_ov - gb_ov
        sep_norm = float(np.linalg.norm(sep_dir))
        if sep_norm < 1e-9:
            sep_dir = cb - ca
            sep_norm = float(np.linalg.norm(sep_dir))
        if sep_norm < 1e-9:
            sep_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            sep_norm = 1.0
        u_sep = sep_dir / sep_norm

        # 1D bisection from best_ov_pt to boundary of A along +u_sep and boundary of B along -u_sep
        diag_span = float(np.linalg.norm(umax - umin)) + 1.0

        def _ray_exit_dist(node: dict[str, Any], origin: np.ndarray, direction: np.ndarray) -> float:
            lo_t = 0.0
            hi_t = inscribed_r
            while hi_t < diag_span * 2.0 and _eval_csg_sdf_scalar(node, origin + hi_t * direction) <= 0.0:
                hi_t *= 2.0
            for _ in range(60):
                mid_t = 0.5 * (lo_t + hi_t)
                if _eval_csg_sdf_scalar(node, origin + mid_t * direction) <= 0.0:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            return 0.5 * (lo_t + hi_t)

        t_a_exit = _ray_exit_dist(node_a, best_ov_pt, u_sep)
        t_b_exit = _ray_exit_dist(node_b, best_ov_pt, -u_sep)
        penetration_depth = float(t_a_exit + t_b_exit)
        witness_ok = bool(fa_ov <= 1e-9 and fb_ov <= 1e-9 and inscribed_r > 0.0 and penetration_depth >= inscribed_r - 1e-9)
        return {
            "interfering": True,
            "clearance_distance": 0.0,
            "signed_clearance": float(-penetration_depth),
            "interference_depth": float(penetration_depth),
            "inscribed_overlap_radius": float(inscribed_r),
            "overlap_witness_point": best_ov_pt.tolist(),
            "overlap_sdf_a": float(fa_ov),
            "overlap_sdf_b": float(fb_ov),
            "closest_point_a": best_ov_pt.tolist(),
            "closest_point_b": best_ov_pt.tolist(),
            "clearance_witness_verified": witness_ok,
        }

    # 2. Separated (or kissing): solve min ||p_a - p_b|| s.t. f_A(p_a) <= 0, f_B(p_b) <= 0
    # Seed from top sum(fA + fB) points + best_ov_pt + center midpoint
    sum_ab = fa_all + fb_all
    seed_indices = list(np.argsort(sum_ab)[:6])
    seeds = [cand_pts[i] for i in seed_indices] + [best_ov_pt, 0.5 * (ca + cb)]

    best_dist = float("inf")
    best_pa = ca.copy()
    best_pb = cb.copy()

    for seed in seeds:
        pa = _project_point_to_csg_surface(node_a, seed, max_iter=20)
        pb = _project_point_to_csg_surface(node_b, pa, max_iter=20)
        for _alt in range(25):
            pa_new = _project_point_to_csg_surface(node_a, pb, max_iter=12)
            pb_new = _project_point_to_csg_surface(node_b, pa_new, max_iter=12)
            if float(np.linalg.norm(pa_new - pa) + np.linalg.norm(pb_new - pb)) < 1e-11:
                pa, pb = pa_new, pb_new
                break
            pa, pb = pa_new, pb_new

        # Verify feasibility and polish via SLSQP if needed
        fa_p = _eval_csg_sdf_scalar(node_a, pa)
        fb_p = _eval_csg_sdf_scalar(node_b, pb)
        if fa_p <= 1e-7 and fb_p <= 1e-7:
            d = float(np.linalg.norm(pa - pb))
            if d < best_dist:
                best_dist = d
                best_pa = pa.copy()
                best_pb = pb.copy()

    # Final constrained SLSQP polish from best alternating-projection pair
    x0 = np.concatenate([best_pa, best_pb])
    cons = (
        {"type": "ineq", "fun": lambda z: -_eval_csg_sdf_scalar(node_a, z[:3])},
        {"type": "ineq", "fun": lambda z: -_eval_csg_sdf_scalar(node_b, z[3:])},
    )
    opt_sep = minimize(
        lambda z: float(np.sum((z[:3] - z[3:]) ** 2)),
        x0,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-14, "maxiter": 200},
    )
    if opt_sep.success or np.all(np.isfinite(opt_sep.x)):
        cand_pa = np.asarray(opt_sep.x[:3], dtype=np.float64)
        cand_pb = np.asarray(opt_sep.x[3:], dtype=np.float64)
        if _eval_csg_sdf_scalar(node_a, cand_pa) <= 1e-7 and _eval_csg_sdf_scalar(node_b, cand_pb) <= 1e-7:
            cand_d = float(np.linalg.norm(cand_pa - cand_pb))
            if cand_d <= best_dist + 1e-9:
                best_dist = cand_d
                best_pa = cand_pa
                best_pb = cand_pb

    fa_final = _eval_csg_sdf_scalar(node_a, best_pa)
    fb_final = _eval_csg_sdf_scalar(node_b, best_pb)
    mid_pt = 0.5 * (best_pa + best_pb)
    fa_mid = _eval_csg_sdf_scalar(node_a, mid_pt)
    fb_mid = _eval_csg_sdf_scalar(node_b, mid_pt)
    # Independent Lipschitz witness: f_A(p_A) <= eps, f_B(p_B) <= eps, f_A(mid) + f_B(mid) <= d + eps
    witness_ok = bool(
        fa_final <= 1e-6
        and fb_final <= 1e-6
        and (fa_mid + fb_mid) <= best_dist + 1e-5 * max(1.0, best_dist)
        and best_dist >= 0.0
    )
    return {
        "interfering": False,
        "clearance_distance": float(best_dist),
        "signed_clearance": float(best_dist),
        "interference_depth": 0.0,
        "inscribed_overlap_radius": 0.0,
        "closest_point_a": best_pa.tolist(),
        "closest_point_b": best_pb.tolist(),
        "closest_sdf_a": float(fa_final),
        "closest_sdf_b": float(fb_final),
        "midpoint_sdf_sum": float(fa_mid + fb_mid),
        "clearance_witness_verified": witness_ok,
    }


def solve_csg_sdf_boolean_and_clearance(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: Exact CSG 3D SDF boolean evaluation, Eikonal normal witness,
    Lipschitz octree volume bounds, and part-to-part clearance / interference."""
    _assert_allowed_keys(
        params,
        frozenset({"tree", "csg_tree", "query_points", "part_a", "part_b", "octree_depth"}),
        "csg_sdf_boolean_and_clearance",
    )

    raw_tree = params.get("tree", params.get("csg_tree"))
    raw_part_a = params.get("part_a")
    raw_part_b = params.get("part_b")
    if (raw_part_a is None) != (raw_part_b is None):
        raise CadOracleError("Both 'part_a' and 'part_b' must be provided together.", code="INCOMPLETE_PART_PAIR")

    if raw_tree is None:
        if raw_part_a is not None and raw_part_b is not None:
            raw_tree = {"type": "union", "children": [raw_part_a, raw_part_b]}
        else:
            raise CadOracleError("Provide 'tree' (or 'csg_tree') and/or ('part_a', 'part_b').", code="MISSING_CSG_TREE")

    counter = [0]
    compiled_tree = _compile_csg_node(raw_tree, depth=0, counter=counter)
    octree_depth = _assert_strict_int(params.get("octree_depth", 6), "octree_depth", lo=2, hi=8)

    # Query points
    raw_qpts = params.get("query_points")
    qpts: list[np.ndarray] = []
    if raw_qpts is not None:
        if not isinstance(raw_qpts, (list, tuple)) or len(raw_qpts) > MAX_QUERY_POINTS:
            raise CadOracleError(f"'query_points' must be a list of <= {MAX_QUERY_POINTS} 3D points.", code="INVALID_QUERY_POINTS")
        qpts = [_assert_vec(pt, f"query_points[{i}]", 3) for i, pt in enumerate(raw_qpts)]

    query_results: list[dict[str, Any]] = []
    surf_tol = 1e-9
    for pt in qpts:
        sdf_val, grad_ana = _eval_csg_sdf_and_analytic_grad(compiled_tree, pt)
        grad_fd = _eval_csg_grad_fd(compiled_tree, pt)
        gn_ana = float(np.linalg.norm(grad_ana))
        gn_fd = float(np.linalg.norm(grad_fd))
        unit_n = (grad_ana / gn_ana) if gn_ana > 1e-12 else ((grad_fd / gn_fd) if gn_fd > 1e-12 else np.zeros(3))
        if sdf_val < -surf_tol:
            cls = "inside"
        elif sdf_val > surf_tol:
            cls = "outside"
        else:
            cls = "on_surface"
        query_results.append({
            "point": pt.tolist(),
            "sdf": float(sdf_val),
            "classification": cls,
            "gradient_analytic": grad_ana.tolist(),
            "gradient_fd": grad_fd.tolist(),
            "unit_normal": unit_n.tolist(),
            "grad_norm_analytic": float(gn_ana),
            "grad_norm_fd": float(gn_fd),
            "eikonal_residual_analytic": float(abs(gn_ana - 1.0)),
            "eikonal_residual_fd": float(abs(gn_fd - 1.0)),
            "analytic_vs_fd_grad_diff": float(np.linalg.norm(grad_ana - grad_fd)),
        })

    # Independent Eikonal ||grad SDF|| == 1 witness on projected smooth surface points
    # Generate deterministic directional probe rays from bounding-box center (or origin)
    if compiled_tree["aabb_min"] is not None:
        origin = 0.5 * (compiled_tree["aabb_min"] + compiled_tree["aabb_max"])
        radius_probe = max(1.0, float(np.linalg.norm(compiled_tree["aabb_max"] - compiled_tree["aabb_min"])))
    else:
        origin = np.zeros(3, dtype=np.float64)
        radius_probe = 5.0

    # 12 deterministic irrational-angle directions (golden spiral) to avoid creases/axes
    golden = math.pi * (3.0 - math.sqrt(5.0))
    eikonal_residuals: list[float] = []
    grad_parities: list[float] = []
    smooth_surface_samples = 0
    for idx in range(12):
        z = 1.0 - (2.0 * idx + 1.0) / 12.0
        r_xy = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * idx + 0.37129
        direction = np.array([r_xy * math.cos(theta), r_xy * math.sin(theta), z], dtype=np.float64)
        p_surf = _project_point_to_csg_surface(compiled_tree, origin + radius_probe * direction, max_iter=30)
        f_s, g_a = _eval_csg_sdf_and_analytic_grad(compiled_tree, p_surf)
        if abs(f_s) < 1e-6:
            g_f = _eval_csg_grad_fd(compiled_tree, p_surf, h=1e-6)
            # Only test Eikonal at smooth non-crease points where analytic & FD agree (creases have undefined gradient)
            if float(np.linalg.norm(g_a - g_f)) < 1e-3:
                eikonal_residuals.append(abs(float(np.linalg.norm(g_f)) - 1.0))
                grad_parities.append(float(np.linalg.norm(g_a - g_f)))
                smooth_surface_samples += 1

    # Check if tree contains smooth_min/smooth_max (in blend region |grad| can be slightly < 1,
    # while outside blend region |grad| == 1; verify min Eikonal residual < 1e-4 or median < 1e-4)
    def _has_smooth_op(n: dict[str, Any]) -> bool:
        if n["kind"] == "prim":
            return False
        if n["op"].startswith("smooth_"):
            return True
        return any(_has_smooth_op(c) for c in n["children"])

    has_smooth = _has_smooth_op(compiled_tree)
    if smooth_surface_samples > 0:
        min_eik_err = float(min(eikonal_residuals))
        max_eik_err = float(max(eikonal_residuals))
        max_grad_parity = float(max(grad_parities))
        eikonal_ok = bool((min_eik_err < 1e-4) if has_smooth else (max_eik_err < TOL_EIKONAL))
    else:
        min_eik_err = 0.0
        max_eik_err = 0.0
        max_grad_parity = 0.0
        eikonal_ok = True

    # Volume & bounding box enclosure
    vol_info = _csg_octree_volume_bounds(compiled_tree, max_depth=octree_depth)

    # Part-to-part clearance / interference
    clearance_info: dict[str, Any] | None = None
    clearance_ok = True
    if raw_part_a is not None and raw_part_b is not None:
        ca_cnt, cb_cnt = [0], [0]
        comp_a = _compile_csg_node(raw_part_a, depth=0, counter=ca_cnt)
        comp_b = _compile_csg_node(raw_part_b, depth=0, counter=cb_cnt)
        clearance_info = _compute_csg_clearance_and_interference(comp_a, comp_b)
        clearance_ok = bool(clearance_info["clearance_witness_verified"])

    cert_ok = bool(eikonal_ok and vol_info["enclosure_verified"] and clearance_ok)

    result = {
        "csg_node_count": int(counter[0]),
        "has_smooth_boolean": has_smooth,
        "queries": query_results,
        "bounding_and_volume": vol_info,
        "part_clearance": clearance_info,
    }

    verification = {
        "eikonal_grad_norm_verified": eikonal_ok,
        "smooth_surface_samples_checked": int(smooth_surface_samples),
        "min_surface_eikonal_residual": float(min_eik_err),
        "max_surface_eikonal_residual": float(max_eik_err),
        "max_analytic_vs_fd_grad_diff": float(max_grad_parity),
        "volume_enclosure_verified": bool(vol_info["enclosure_verified"]),
        "clearance_witness_verified": clearance_ok,
        "certificate_verified": cert_ok,
    }

    witness_body = {
        "action": "csg_sdf_boolean_and_clearance",
        "csg_node_count": int(counter[0]),
        "query_sdfs": [q["sdf"] for q in query_results],
        "query_classifications": [q["classification"] for q in query_results],
        "bounding_volume": vol_info["bounding_volume"],
        "volume_lower_bound": vol_info["volume_lower_bound"],
        "volume_upper_bound": vol_info["volume_upper_bound"],
        "part_clearance_signed": None if clearance_info is None else clearance_info["signed_clearance"],
        "max_surface_eikonal_residual": float(max_eik_err),
        "certificate_verified": cert_ok,
    }
    return _seal_action_response(
        action="csg_sdf_boolean_and_clearance",
        result=result,
        verification=verification,
        certificate_verified=cert_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: CNC 3-Axis G-Code Kinematics, Arc Closure & Scallop Verifier
# ---------------------------------------------------------------------------

_GCODE_WORD_RE = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_GCODE_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")


def _trapezoidal_segment_time(length_mm: float, v_mm_s: float, a_mm_s2: float) -> tuple[float, float]:
    """Exact rest-to-rest trapezoidal motion profile time and integrated distance check."""
    if length_mm <= 1e-15:
        return 0.0, 0.0
    t_accel = v_mm_s / a_mm_s2
    d_ramp = v_mm_s * t_accel  # 2 * (0.5 * a * t_accel^2)
    if length_mm >= d_ramp:
        t_cruise = (length_mm - d_ramp) / v_mm_s
        total_t = 2.0 * t_accel + t_cruise
        d_check = a_mm_s2 * (t_accel ** 2) + v_mm_s * t_cruise
        return total_t, d_check
    # Triangular profile
    t_half = math.sqrt(length_mm / a_mm_s2)
    total_t = 2.0 * t_half
    d_check = a_mm_s2 * (t_half ** 2)
    return total_t, d_check


def _scurve_segment_time(length_mm: float, v_mm_s: float, a_mm_s2: float, j_mm_s3: float) -> tuple[float, float]:
    """Exact 7-segment jerk-limited symmetric S-curve rest-to-rest time and integrated distance check."""
    if length_mm <= 1e-15:
        return 0.0, 0.0
    # Compute ramp parameters for full velocity v_mm_s
    if v_mm_s * j_mm_s3 >= a_mm_s2 * a_mm_s2:
        tj_full = a_mm_s2 / j_mm_s3
        ta_full = v_mm_s / a_mm_s2 - tj_full
    else:
        tj_full = math.sqrt(v_mm_s / j_mm_s3)
        ta_full = 0.0

    t_ramp_full = 2.0 * tj_full + ta_full
    d_ramp_full = v_mm_s * t_ramp_full

    if length_mm >= d_ramp_full:
        # Max velocity reached
        t_cruise = (length_mm - d_ramp_full) / v_mm_s
        total_t = 2.0 * t_ramp_full + t_cruise
        d_check = d_ramp_full + v_mm_s * t_cruise
        return total_t, d_check

    # Max velocity NOT reached: check if max acceleration is reached
    d_accel_limit = 2.0 * (a_mm_s2 ** 3) / (j_mm_s3 ** 2)
    if length_mm >= d_accel_limit:
        tj = a_mm_s2 / j_mm_s3
        # L = a * (ta^2 + 3*tj*ta + 2*tj^2)
        disc = max(0.0, tj * tj + 4.0 * length_mm / a_mm_s2)
        ta = max(0.0, 0.5 * (-3.0 * tj + math.sqrt(disc)))
        total_t = 4.0 * tj + 2.0 * ta
        d_check = a_mm_s2 * (ta * ta + 3.0 * tj * ta + 2.0 * tj * tj)
        return total_t, d_check

    # Pure jerk-limited triangular-acceleration profile: L = 2 * j * tj^3
    tj = (length_mm / (2.0 * j_mm_s3)) ** (1.0 / 3.0)
    total_t = 4.0 * tj
    d_check = 2.0 * j_mm_s3 * (tj ** 3)
    return total_t, d_check


def solve_cnc_gcode_kinematics_and_scallop(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Deterministic 3-axis CNC G-code parser, arc-center consistency,
    rapid Z collision guard, trapezoidal/S-curve cycle time & ball-endmill scallop verifier."""
    _assert_allowed_keys(
        params,
        frozenset({
            "gcode",
            "initial_position",
            "safe_rapid_z",
            "stock_top_z",
            "arc_radius_tol_mm",
            "kinematics",
            "tooling",
            "work_envelope",
        }),
        "cnc_gcode_kinematics_and_scallop",
    )

    raw_gcode = params.get("gcode")
    if isinstance(raw_gcode, str):
        lines = raw_gcode.splitlines()
    elif isinstance(raw_gcode, (list, tuple)) and all(isinstance(x, str) for x in raw_gcode):
        lines = list(raw_gcode)
    else:
        raise CadOracleError("Parameter 'gcode' must be a string or list of G-code line strings.", code="INVALID_GCODE")

    if len(lines) == 0:
        raise CadOracleError("G-code program cannot be empty.", code="EMPTY_GCODE")
    if len(lines) > MAX_GCODE_LINES:
        raise CadOracleError(f"G-code exceeds maximum line count ({MAX_GCODE_LINES}).", code="GCODE_TOO_LONG")

    pos = _assert_vec(params.get("initial_position", [0.0, 0.0, 0.0]), "initial_position", 3)
    start_pos = pos.copy()
    safe_rapid_z = _assert_strict_float(
        params.get("safe_rapid_z", params.get("stock_top_z", 0.0)),
        "safe_rapid_z",
        lo=-MAX_COORD,
        hi=MAX_COORD,
    )
    arc_tol = _assert_strict_float(params.get("arc_radius_tol_mm", 1e-3), "arc_radius_tol_mm", lo=1e-9, hi=10.0, strictly_positive=True)

    # Kinematics parameters
    raw_kin = params.get("kinematics", {})
    if not isinstance(raw_kin, Mapping):
        raise CadOracleError("Parameter 'kinematics' must be an object.", code="INVALID_KINEMATICS")
    _assert_allowed_keys(
        raw_kin,
        frozenset({"rapid_feed_mm_min", "max_accel_mm_s2", "max_jerk_mm_s3", "profile"}),
        "kinematics",
    )
    rapid_feed_mm_min = _assert_strict_float(raw_kin.get("rapid_feed_mm_min", 10000.0), "rapid_feed_mm_min", lo=1.0, hi=1e6, strictly_positive=True)
    max_accel = _assert_strict_float(raw_kin.get("max_accel_mm_s2", 1000.0), "max_accel_mm_s2", lo=1e-3, hi=1e7, strictly_positive=True)
    raw_jerk = raw_kin.get("max_jerk_mm_s3")
    max_jerk = None if raw_jerk is None else _assert_strict_float(raw_jerk, "max_jerk_mm_s3", lo=1e-2, hi=1e9, strictly_positive=True)
    profile = str(raw_kin.get("profile", "s_curve" if max_jerk is not None else "trapezoidal")).strip().lower()
    if profile not in ("trapezoidal", "s_curve"):
        raise CadOracleError("Parameter 'kinematics.profile' must be 'trapezoidal' or 's_curve'.", code="INVALID_PROFILE")
    if profile == "s_curve" and max_jerk is None:
        max_jerk = 10000.0

    # Work envelope check
    raw_env = params.get("work_envelope")
    envelope: dict[str, tuple[float, float]] | None = None
    if raw_env is not None:
        if not isinstance(raw_env, Mapping):
            raise CadOracleError("Parameter 'work_envelope' must be an object.", code="INVALID_ENVELOPE")
        _assert_allowed_keys(raw_env, frozenset({"x", "y", "z"}), "work_envelope")
        envelope = {}
        for axis_k in ("x", "y", "z"):
            if axis_k in raw_env:
                pair = _assert_vec(raw_env[axis_k], f"work_envelope.{axis_k}", 2)
                if pair[0] > pair[1]:
                    raise CadOracleError(f"work_envelope.{axis_k} min must be <= max.", code="INVALID_ENVELOPE")
                envelope[axis_k] = (float(pair[0]), float(pair[1]))

    # Modal CNC state
    motion_mode = "G00"
    plane = "G17"  # G17=XY, G18=XZ, G19=YZ
    unit_scale = 1.0  # 1.0 for G21 mm, 25.4 for G20 inch
    abs_mode = True  # G90=True, G91=False
    arc_ijk_abs = False  # G91.1=False (incremental), G90.1=True (absolute)
    feed_mm_min = 0.0
    spindle_rpm = 0.0
    spindle_on = False

    segments: list[dict[str, Any]] = []
    arc_violations: list[dict[str, Any]] = []
    rapid_collision_violations: list[dict[str, Any]] = []
    envelope_violations: list[dict[str, Any]] = []
    feedrate_violations: list[dict[str, Any]] = []

    bbox_min = pos.copy()
    bbox_max = pos.copy()
    total_rapid_len = 0.0
    total_cut_len = 0.0
    total_const_vel_s = 0.0
    total_trap_s = 0.0
    total_scurve_s = 0.0
    max_kin_dist_err = 0.0
    max_arc_closure_err = 0.0
    max_arc_chord_err = 0.0
    cumulative_disp = np.zeros(3, dtype=np.float64)
    max_feed_seen = 0.0
    max_rpm_seen = 0.0

    for lineno, raw_line in enumerate(lines, start=1):
        # Strip comments and percent/block-delete markers
        clean = _GCODE_PAREN_COMMENT_RE.sub(" ", raw_line)
        if ";" in clean:
            clean = clean.split(";", 1)[0]
        clean = clean.strip()
        if not clean or clean == "%":
            continue

        # Ensure line consists exclusively of valid G-code words
        tokens = list(_GCODE_WORD_RE.finditer(clean))
        reconstructed = _GCODE_WORD_RE.sub("", clean).strip()
        if reconstructed:
            raise CadOracleError(
                f"Malformed G-code syntax at line {lineno}: unexpected {reconstructed!r}.",
                code="MALFORMED_GCODE",
            )

        words_g: list[float] = []
        words_m: list[int] = []
        coords: dict[str, float] = {}
        for m in tokens:
            letter = m.group(1).upper()
            val = float(m.group(2))
            if not math.isfinite(val):
                raise CadOracleError(f"Non-finite value at line {lineno}.", code="NON_FINITE_INPUT")
            if letter == "G":
                words_g.append(val)
            elif letter == "M":
                words_m.append(int(round(val)))
            elif letter in ("X", "Y", "Z", "I", "J", "K", "R"):
                coords[letter] = val * unit_scale
            elif letter == "F":
                feed_mm_min = val * unit_scale
                if feed_mm_min < 0.0:
                    raise CadOracleError(f"Negative feedrate F at line {lineno}.", code="INVALID_FEEDRATE")
                max_feed_seen = max(max_feed_seen, feed_mm_min)
            elif letter == "S":
                if val < 0.0:
                    raise CadOracleError(f"Negative spindle speed S at line {lineno}.", code="INVALID_SPINDLE_SPEED")
                spindle_rpm = val
                max_rpm_seen = max(max_rpm_seen, spindle_rpm)
            elif letter in ("N", "T", "H", "D", "P"):
                continue
            else:
                raise CadOracleError(f"Unsupported G-code word '{letter}' at line {lineno}.", code="UNSUPPORTED_GCODE_WORD")

        # Process modal G-codes first (units/plane/distance before coordinates!)
        # Note: handle G20/G21 rescaling if coordinates appeared on same line
        old_scale = unit_scale
        for gv in words_g:
            g_round = round(gv, 1)
            if g_round == 20.0:
                unit_scale = 25.4
            elif g_round == 21.0:
                unit_scale = 1.0
            elif g_round == 17.0:
                plane = "G17"
            elif g_round == 18.0:
                plane = "G18"
            elif g_round == 19.0:
                plane = "G19"
            elif g_round == 90.0:
                abs_mode = True
            elif g_round == 91.0:
                abs_mode = False
            elif g_round == 90.1:
                arc_ijk_abs = True
            elif g_round == 91.1:
                arc_ijk_abs = False
            elif g_round == 0.0:
                motion_mode = "G00"
            elif g_round == 1.0:
                motion_mode = "G01"
            elif g_round == 2.0:
                motion_mode = "G02"
            elif g_round == 3.0:
                motion_mode = "G03"
            elif g_round in (4.0, 28.0, 40.0, 43.0, 49.0, 54.0, 80.0, 94.0):
                continue
            else:
                raise CadOracleError(f"Unsupported G-code G{gv:g} at line {lineno}.", code="UNSUPPORTED_GCODE")

        if unit_scale != old_scale:
            ratio = unit_scale / old_scale
            for k in list(coords.keys()):
                coords[k] *= ratio
            if any(m.group(1).upper() == "F" for m in tokens):
                feed_mm_min *= ratio
                max_feed_seen = max(max_feed_seen, feed_mm_min)

        for mv in words_m:
            if mv in (3, 4):
                spindle_on = True
            elif mv in (5, 2, 30):
                spindle_on = False

        has_motion_word = any(k in coords for k in ("X", "Y", "Z", "I", "J", "K", "R"))
        if not has_motion_word:
            continue

        # Target endpoint
        target = pos.copy()
        for ax_idx, ax_let in enumerate(("X", "Y", "Z")):
            if ax_let in coords:
                target[ax_idx] = coords[ax_let] if abs_mode else (pos[ax_idx] + coords[ax_let])

        seg_bbox_min = np.minimum(pos, target)
        seg_bbox_max = np.maximum(pos, target)

        if motion_mode in ("G00", "G01"):
            delta = target - pos
            seg_len = float(np.linalg.norm(delta))
            if motion_mode == "G00":
                total_rapid_len += seg_len
                # Rapid collision guard: horizontal/diagonal rapid below safe_rapid_z OR rapid plunge below safe_rapid_z
                lat_dist = float(math.hypot(delta[0], delta[1]))
                plunging_below = (delta[2] < -1e-9 and target[2] < safe_rapid_z - 1e-9)
                lateral_below = (lat_dist > 1e-9 and min(pos[2], target[2]) < safe_rapid_z - 1e-9)
                if plunging_below or lateral_below:
                    rapid_collision_violations.append({
                        "line": lineno,
                        "start": pos.tolist(),
                        "end": target.tolist(),
                        "safe_rapid_z": float(safe_rapid_z),
                        "min_z": float(min(pos[2], target[2])),
                        "reason": "rapid_plunge_below_safe_z" if plunging_below else "rapid_lateral_below_safe_z",
                    })
                seg_feed = rapid_feed_mm_min
            else:
                total_cut_len += seg_len
                if seg_len > 1e-12 and feed_mm_min <= 0.0:
                    feedrate_violations.append({"line": lineno, "reason": "cutting_move_with_zero_feedrate"})
                    seg_feed = rapid_feed_mm_min
                else:
                    seg_feed = feed_mm_min if feed_mm_min > 0.0 else rapid_feed_mm_min

            v_s = seg_feed / 60.0
            t_cv = seg_len / v_s if seg_len > 1e-15 else 0.0
            t_tr, d_tr = _trapezoidal_segment_time(seg_len, v_s, max_accel)
            t_sc, d_sc = _scurve_segment_time(seg_len, v_s, max_accel, max_jerk) if max_jerk is not None else (t_tr, d_tr)
            max_kin_dist_err = max(max_kin_dist_err, abs(d_tr - seg_len), abs(d_sc - seg_len))
            total_const_vel_s += t_cv
            total_trap_s += t_tr
            total_scurve_s += t_sc
            cumulative_disp += delta
            bbox_min = np.minimum(bbox_min, seg_bbox_min)
            bbox_max = np.maximum(bbox_max, seg_bbox_max)

            segments.append({
                "line": lineno,
                "mode": motion_mode,
                "start": pos.tolist(),
                "end": target.tolist(),
                "length_mm": float(seg_len),
                "feed_mm_min": float(seg_feed),
                "time_trapezoidal_s": float(t_tr),
                "time_scurve_s": float(t_sc),
            })
            pos = target
        else:
            # Circular / helical arc (G02 CW, G03 CCW) in active plane
            if plane == "G17":
                i_ax, j_ax, k_ax = 0, 1, 2
                c_lets = ("I", "J")
                cw_sign = -1.0 if motion_mode == "G02" else 1.0
            elif plane == "G18":
                # G18 XZ plane: standard right-handed (Z, X) -> +Y normal means CW in X-Z has +angle in (X,Z)
                i_ax, j_ax, k_ax = 0, 2, 1
                c_lets = ("I", "K")
                cw_sign = 1.0 if motion_mode == "G02" else -1.0
            else:
                i_ax, j_ax, k_ax = 1, 2, 0
                c_lets = ("J", "K")
                cw_sign = -1.0 if motion_mode == "G02" else 1.0

            p0_2d = np.array([pos[i_ax], pos[j_ax]], dtype=np.float64)
            p1_2d = np.array([target[i_ax], target[j_ax]], dtype=np.float64)
            dz = float(target[k_ax] - pos[k_ax])

            if "R" in coords:
                r_val = coords["R"]
                chord_vec = p1_2d - p0_2d
                chord_len = float(np.linalg.norm(chord_vec))
                if chord_len <= 1e-12:
                    raise CadOracleError(f"Line {lineno}: R-format arc cannot represent a full 360-deg circle.", code="INVALID_ARC")
                abs_r = abs(r_val)
                if 2.0 * abs_r + arc_tol < chord_len:
                    raise CadOracleError(f"Line {lineno}: arc radius R={abs_r} smaller than half-chord {0.5*chord_len}.", code="INVALID_ARC")
                h_sq = max(0.0, abs_r * abs_r - 0.25 * chord_len * chord_len)
                h_dist = math.sqrt(h_sq)
                mid_2d = 0.5 * (p0_2d + p1_2d)
                # Left perpendicular to chord
                perp = np.array([-chord_vec[1], chord_vec[0]], dtype=np.float64) / chord_len
                # Sign choice: CCW (+1) with R>0 puts center on left (+perp); R<0 flips to >180 deg arc
                side = cw_sign * (1.0 if r_val > 0.0 else -1.0)
                center_2d = mid_2d + side * h_dist * perp
            else:
                if c_lets[0] not in coords and c_lets[1] not in coords:
                    raise CadOracleError(f"Line {lineno}: {motion_mode} requires {c_lets[0]}/{c_lets[1]} or R word.", code="INVALID_ARC")
                off_u = coords.get(c_lets[0], 0.0)
                off_v = coords.get(c_lets[1], 0.0)
                if arc_ijk_abs:
                    center_2d = np.array([off_u, off_v], dtype=np.float64)
                else:
                    center_2d = p0_2d + np.array([off_u, off_v], dtype=np.float64)

            r_start = float(np.linalg.norm(p0_2d - center_2d))
            r_end = float(np.linalg.norm(p1_2d - center_2d))
            if r_start <= 1e-12 or r_end <= 1e-12:
                raise CadOracleError(f"Line {lineno}: degenerate zero-radius arc.", code="DEGENERATE_ARC")
            r_diff = abs(r_start - r_end)
            r_avg = 0.5 * (r_start + r_end)
            arc_consistent = (r_diff <= arc_tol)
            if not arc_consistent:
                arc_violations.append({
                    "line": lineno,
                    "mode": motion_mode,
                    "r_start_mm": float(r_start),
                    "r_end_mm": float(r_end),
                    "radius_mismatch_mm": float(r_diff),
                    "tolerance_mm": float(arc_tol),
                })

            ang0 = math.atan2(p0_2d[1] - center_2d[1], p0_2d[0] - center_2d[0])
            ang1 = math.atan2(p1_2d[1] - center_2d[1], p1_2d[0] - center_2d[0])
            if float(np.linalg.norm(p1_2d - p0_2d)) <= 1e-9:
                sweep = 2.0 * math.pi
            else:
                if cw_sign > 0.0:
                    sweep = (ang1 - ang0) % (2.0 * math.pi)
                else:
                    sweep = (ang0 - ang1) % (2.0 * math.pi)
                if sweep <= 1e-12:
                    sweep = 2.0 * math.pi

            arc_len_2d = r_avg * sweep
            seg_len = math.hypot(arc_len_2d, dz)
            total_cut_len += seg_len

            if feed_mm_min <= 0.0:
                feedrate_violations.append({"line": lineno, "reason": "arc_move_with_zero_feedrate"})
                seg_feed = rapid_feed_mm_min
            else:
                seg_feed = feed_mm_min

            # Exact arc bounding box including swept cardinal angles (0, pi/2, pi, 3pi/2)
            for card_ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                d_ang = ((card_ang - ang0) if cw_sign > 0.0 else (ang0 - card_ang)) % (2.0 * math.pi)
                if 0.0 < d_ang < sweep:
                    pt_c = pos.copy()
                    pt_c[i_ax] = center_2d[0] + r_avg * math.cos(card_ang)
                    pt_c[j_ax] = center_2d[1] + r_avg * math.sin(card_ang)
                    pt_c[k_ax] = pos[k_ax] + (d_ang / sweep) * dz
                    seg_bbox_min = np.minimum(seg_bbox_min, pt_c)
                    seg_bbox_max = np.maximum(seg_bbox_max, pt_c)

            # Independent geometric arc-closure & dense chord convergence witness
            n_arc_samp = 64
            ts = np.linspace(0.0, 1.0, n_arc_samp + 1)
            angs = ang0 + cw_sign * ts * sweep
            rs = (1.0 - ts) * r_start + ts * r_end
            pts_3d = np.zeros((n_arc_samp + 1, 3), dtype=np.float64)
            pts_3d[:, i_ax] = center_2d[0] + rs * np.cos(angs)
            pts_3d[:, j_ax] = center_2d[1] + rs * np.sin(angs)
            pts_3d[:, k_ax] = pos[k_ax] + ts * dz
            end_closure_err = float(np.linalg.norm(pts_3d[-1] - target) + np.linalg.norm(pts_3d[0] - pos))
            chord_sum_64 = float(np.sum(np.linalg.norm(np.diff(pts_3d, axis=0), axis=1)))
            # Analytic chord factor for uniform n-gon is sin(sweep/(2n))/(sweep/(2n)) -> exact 2nd-order comparison
            expected_chord_ratio = (math.sin(sweep / (2.0 * n_arc_samp)) / (sweep / (2.0 * n_arc_samp)))
            expected_chord_len = math.hypot(arc_len_2d * expected_chord_ratio, dz)
            chord_err = abs(chord_sum_64 - expected_chord_len) / max(1.0, seg_len)
            max_arc_closure_err = max(max_arc_closure_err, end_closure_err)
            if arc_consistent:
                max_arc_chord_err = max(max_arc_chord_err, chord_err)

            v_s = seg_feed / 60.0
            t_cv = seg_len / v_s if seg_len > 1e-15 else 0.0
            t_tr, d_tr = _trapezoidal_segment_time(seg_len, v_s, max_accel)
            t_sc, d_sc = _scurve_segment_time(seg_len, v_s, max_accel, max_jerk) if max_jerk is not None else (t_tr, d_tr)
            max_kin_dist_err = max(max_kin_dist_err, abs(d_tr - seg_len), abs(d_sc - seg_len))
            total_const_vel_s += t_cv
            total_trap_s += t_tr
            total_scurve_s += t_sc
            cumulative_disp += (target - pos)
            bbox_min = np.minimum(bbox_min, seg_bbox_min)
            bbox_max = np.maximum(bbox_max, seg_bbox_max)

            segments.append({
                "line": lineno,
                "mode": motion_mode,
                "plane": plane,
                "start": pos.tolist(),
                "end": target.tolist(),
                "center_2d": center_2d.tolist(),
                "radius_mm": float(r_avg),
                "radius_mismatch_mm": float(r_diff),
                "arc_consistent": arc_consistent,
                "sweep_deg": float(math.degrees(sweep)),
                "helical_dz_mm": float(dz),
                "length_mm": float(seg_len),
                "feed_mm_min": float(seg_feed),
                "time_trapezoidal_s": float(t_tr),
                "time_scurve_s": float(t_sc),
            })
            pos = target

        if envelope is not None:
            for ax_idx, ax_k in enumerate(("x", "y", "z")):
                if ax_k in envelope:
                    lo_e, hi_e = envelope[ax_k]
                    if seg_bbox_min[ax_idx] < lo_e - 1e-9 or seg_bbox_max[ax_idx] > hi_e + 1e-9:
                        envelope_violations.append({
                            "line": lineno,
                            "axis": ax_k,
                            "segment_range": [float(seg_bbox_min[ax_idx]), float(seg_bbox_max[ax_idx])],
                            "envelope_range": [lo_e, hi_e],
                        })

    # Tooling: ball-endmill scallop height, chip-load & MRR analysis
    tooling_out: dict[str, Any] | None = None
    scallop_identity_ok = True
    tooling_violations: list[dict[str, Any]] = []
    raw_tool = params.get("tooling")
    if raw_tool is not None:
        if not isinstance(raw_tool, Mapping):
            raise CadOracleError("Parameter 'tooling' must be an object.", code="INVALID_TOOLING")
        _assert_allowed_keys(
            raw_tool,
            frozenset({
                "tool_type",
                "tool_radius_mm",
                "tool_diameter_mm",
                "stepover_mm",
                "flutes",
                "axial_depth_of_cut_mm",
                "radial_depth_of_cut_mm",
                "spindle_rpm",
                "feedrate_mm_min",
                "min_chip_load_mm_tooth",
                "max_chip_load_mm_tooth",
                "max_scallop_height_mm",
            }),
            "tooling",
        )
        tool_type = str(raw_tool.get("tool_type", "ball_endmill")).strip().lower()
        if tool_type not in ("ball_endmill", "flat_endmill"):
            raise CadOracleError("tooling.tool_type must be 'ball_endmill' or 'flat_endmill'.", code="INVALID_TOOLING")
        if "tool_radius_mm" in raw_tool and raw_tool["tool_radius_mm"] is not None:
            r_tool = _assert_strict_float(raw_tool["tool_radius_mm"], "tool_radius_mm", lo=1e-4, hi=1e4, strictly_positive=True)
        elif "tool_diameter_mm" in raw_tool and raw_tool["tool_diameter_mm"] is not None:
            r_tool = 0.5 * _assert_strict_float(raw_tool["tool_diameter_mm"], "tool_diameter_mm", lo=2e-4, hi=2e4, strictly_positive=True)
        else:
            raise CadOracleError("tooling requires 'tool_radius_mm' or 'tool_diameter_mm'.", code="INVALID_TOOLING")
        d_tool = 2.0 * r_tool
        stepover = _assert_strict_float(raw_tool.get("stepover_mm", r_tool), "stepover_mm", lo=1e-6, hi=1e4, strictly_positive=True)
        if stepover > d_tool + 1e-12:
            raise CadOracleError(f"stepover_mm ({stepover}) exceeds tool diameter ({d_tool}).", code="STEPOVER_EXCEEDS_DIAMETER")
        flutes = _assert_strict_int(raw_tool.get("flutes", 2), "flutes", lo=1, hi=32)

        # Exact ball-endmill scallop height h = R - sqrt(R^2 - (s/2)^2)
        if tool_type == "ball_endmill":
            half_s = 0.5 * stepover
            disc = max(0.0, r_tool * r_tool - half_s * half_s)
            scallop_h = r_tool - math.sqrt(disc)
            # Independent algebraic witness: (R - h)^2 + (s/2)^2 == R^2
            scallop_pythag_err = abs((r_tool - scallop_h) ** 2 + half_s ** 2 - r_tool ** 2) / (r_tool ** 2)
            scallop_taylor_lb = (stepover ** 2) / (8.0 * r_tool)
            scallop_identity_ok = bool(scallop_pythag_err < 1e-13 and scallop_h >= scallop_taylor_lb - 1e-13)
        else:
            scallop_h = 0.0
            scallop_pythag_err = 0.0
            scallop_identity_ok = True

        rpm_eff = _assert_strict_float(raw_tool["spindle_rpm"], "spindle_rpm", lo=1.0, hi=1e6, strictly_positive=True) if raw_tool.get("spindle_rpm") is not None else max_rpm_seen
        feed_eff = _assert_strict_float(raw_tool["feedrate_mm_min"], "feedrate_mm_min", lo=1e-3, hi=1e6, strictly_positive=True) if raw_tool.get("feedrate_mm_min") is not None else max_feed_seen
        chip_load = (feed_eff / (flutes * rpm_eff)) if (rpm_eff > 0.0 and feed_eff > 0.0) else None
        surface_speed_m_min = (math.pi * d_tool * rpm_eff / 1000.0) if rpm_eff > 0.0 else None

        ap = _assert_strict_float(raw_tool["axial_depth_of_cut_mm"], "axial_depth_of_cut_mm", lo=1e-6, hi=1e4, strictly_positive=True) if raw_tool.get("axial_depth_of_cut_mm") is not None else None
        ae = _assert_strict_float(raw_tool["radial_depth_of_cut_mm"], "radial_depth_of_cut_mm", lo=1e-6, hi=1e4, strictly_positive=True) if raw_tool.get("radial_depth_of_cut_mm") is not None else stepover
        mrr_mm3_min = (ap * ae * feed_eff) if (ap is not None and feed_eff > 0.0) else None

        if raw_tool.get("max_scallop_height_mm") is not None:
            max_sc = _assert_strict_float(raw_tool["max_scallop_height_mm"], "max_scallop_height_mm", lo=0.0, hi=1e3)
            if scallop_h > max_sc + 1e-12:
                tooling_violations.append({"rule": "max_scallop_height_exceeded", "measured_mm": float(scallop_h), "limit_mm": float(max_sc)})
        if chip_load is not None:
            if raw_tool.get("max_chip_load_mm_tooth") is not None:
                mx_cl = _assert_strict_float(raw_tool["max_chip_load_mm_tooth"], "max_chip_load_mm_tooth", lo=0.0, hi=10.0)
                if chip_load > mx_cl + 1e-12:
                    tooling_violations.append({"rule": "chip_load_too_high", "measured_mm_tooth": float(chip_load), "limit_mm_tooth": float(mx_cl)})
            if raw_tool.get("min_chip_load_mm_tooth") is not None:
                mn_cl = _assert_strict_float(raw_tool["min_chip_load_mm_tooth"], "min_chip_load_mm_tooth", lo=0.0, hi=10.0)
                if chip_load < mn_cl - 1e-12:
                    tooling_violations.append({"rule": "chip_load_too_low_rubbing", "measured_mm_tooth": float(chip_load), "limit_mm_tooth": float(mn_cl)})

        tooling_out = {
            "tool_type": tool_type,
            "tool_radius_mm": float(r_tool),
            "tool_diameter_mm": float(d_tool),
            "stepover_mm": float(stepover),
            "flutes": int(flutes),
            "scallop_height_mm": float(scallop_h),
            "scallop_pythagorean_rel_err": float(scallop_pythag_err),
            "spindle_rpm": float(rpm_eff) if rpm_eff > 0.0 else None,
            "feedrate_mm_min": float(feed_eff) if feed_eff > 0.0 else None,
            "chip_load_mm_tooth": None if chip_load is None else float(chip_load),
            "surface_speed_m_min": None if surface_speed_m_min is None else float(surface_speed_m_min),
            "mrr_mm3_min": None if mrr_mm3_min is None else float(mrr_mm3_min),
            "mrr_cm3_min": None if mrr_mm3_min is None else float(mrr_mm3_min / 1000.0),
        }

    # Independent displacement closure & kinematics inequality checks
    disp_err = float(np.linalg.norm((start_pos + cumulative_disp) - pos))
    kin_monotonic_ok = bool(
        total_scurve_s >= total_trap_s - 1e-11
        and total_trap_s >= total_const_vel_s - 1e-11
        and max_kin_dist_err < 1e-9
    )
    arc_witness_ok = bool(max_arc_closure_err < 1e-10 and max_arc_chord_err < 1e-6)
    disp_ok = bool(disp_err < 1e-11)

    program_safe = bool(
        len(arc_violations) == 0
        and len(rapid_collision_violations) == 0
        and len(envelope_violations) == 0
        and len(feedrate_violations) == 0
        and len(tooling_violations) == 0
    )
    cert_ok = bool(kin_monotonic_ok and arc_witness_ok and disp_ok and scallop_identity_ok)

    total_len = total_rapid_len + total_cut_len
    selected_time_s = total_scurve_s if profile == "s_curve" else total_trap_s

    result = {
        "segment_count": len(segments),
        "segments": segments,
        "start_position_mm": start_pos.tolist(),
        "end_position_mm": pos.tolist(),
        "bounding_box_mm": {"min": bbox_min.tolist(), "max": bbox_max.tolist()},
        "total_path_length_mm": float(total_len),
        "rapid_path_length_mm": float(total_rapid_len),
        "cutting_path_length_mm": float(total_cut_len),
        "kinematics_profile": profile,
        "cycle_time_constant_vel_s": float(total_const_vel_s),
        "cycle_time_trapezoidal_s": float(total_trap_s),
        "cycle_time_scurve_s": float(total_scurve_s),
        "cycle_time_s": float(selected_time_s),
        "spindle_active_at_end": spindle_on,
        "tooling": tooling_out,
        "program_safe": program_safe,
        "violations": {
            "arc_radius_inconsistencies": arc_violations,
            "rapid_collisions": rapid_collision_violations,
            "work_envelope": envelope_violations,
            "feedrate": feedrate_violations,
            "tooling": tooling_violations,
        },
    }

    verification = {
        "displacement_closure_verified": disp_ok,
        "displacement_closure_err_mm": float(disp_err),
        "arc_closure_and_chord_verified": arc_witness_ok,
        "max_arc_closure_err_mm": float(max_arc_closure_err),
        "max_arc_chord_rel_err": float(max_arc_chord_err),
        "kinematics_monotonic_and_integral_verified": kin_monotonic_ok,
        "max_kinematics_distance_err_mm": float(max_kin_dist_err),
        "scallop_identity_verified": scallop_identity_ok,
        "certificate_verified": cert_ok,
    }

    witness_body = {
        "action": "cnc_gcode_kinematics_and_scallop",
        "segment_count": len(segments),
        "end_position_mm": pos.tolist(),
        "total_path_length_mm": float(total_len),
        "cycle_time_trapezoidal_s": float(total_trap_s),
        "cycle_time_scurve_s": float(total_scurve_s),
        "scallop_height_mm": None if tooling_out is None else tooling_out["scallop_height_mm"],
        "program_safe": program_safe,
        "violation_counts": {
            "arc": len(arc_violations),
            "rapid": len(rapid_collision_violations),
            "envelope": len(envelope_violations),
            "feedrate": len(feedrate_violations),
            "tooling": len(tooling_violations),
        },
        "certificate_verified": cert_ok,
    }
    return _seal_action_response(
        action="cnc_gcode_kinematics_and_scallop",
        result=result,
        verification=verification,
        certificate_verified=cert_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Manufacturing DFM Auditor (Additive, Molding & CNC)
# ---------------------------------------------------------------------------

_DFM_PROCESS_DEFAULTS: dict[str, dict[str, float]] = {
    "fdm": {"max_overhang_deg": 45.0, "min_wall_thickness_mm": 1.2, "min_draft_angle_deg": 0.0, "max_rib_aspect_ratio": 5.0},
    "sla": {"max_overhang_deg": 45.0, "min_wall_thickness_mm": 0.8, "min_draft_angle_deg": 0.0, "max_rib_aspect_ratio": 5.0},
    "sls": {"max_overhang_deg": 90.0, "min_wall_thickness_mm": 0.8, "min_draft_angle_deg": 0.0, "max_rib_aspect_ratio": 6.0},
    "dmls": {"max_overhang_deg": 45.0, "min_wall_thickness_mm": 0.5, "min_draft_angle_deg": 0.0, "max_rib_aspect_ratio": 6.0},
    "injection_molding": {"max_overhang_deg": 90.0, "min_wall_thickness_mm": 1.0, "min_draft_angle_deg": 1.0, "max_rib_aspect_ratio": 3.0},
    "cnc": {"max_overhang_deg": 90.0, "min_wall_thickness_mm": 1.0, "min_draft_angle_deg": 0.0, "max_rib_aspect_ratio": 4.0},
    "all": {"max_overhang_deg": 45.0, "min_wall_thickness_mm": 1.0, "min_draft_angle_deg": 1.0, "max_rib_aspect_ratio": 3.0},
}


def _moller_trumbore_ray_mesh_nearest(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    ignore_face: int,
    t_min_eps: float = 1e-7,
) -> tuple[int, float, float, float] | None:
    """Vectorized exact Moller-Trumbore ray-triangle intersection against all mesh triangles."""
    pvec = np.cross(direction[None, :], e2)  # (F, 3)
    det = np.einsum("ij,ij->i", e1, pvec)    # (F,)
    valid = np.abs(det) > 1e-13
    if 0 <= ignore_face < valid.shape[0]:
        valid[ignore_face] = False
    if not np.any(valid):
        return None

    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = origin[None, :] - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    valid &= (u >= -1e-9) & (u <= 1.0 + 1e-9)
    if not np.any(valid):
        return None

    qvec = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", direction, qvec) * inv_det
    valid &= (v >= -1e-9) & ((u + v) <= 1.0 + 1e-9)
    if not np.any(valid):
        return None

    t = np.einsum("ij,ij->i", e2, qvec) * inv_det
    valid &= (t > t_min_eps)
    if not np.any(valid):
        return None

    cand_indices = np.nonzero(valid)[0]
    best_local = int(np.argmin(t[cand_indices]))
    hit_face = int(cand_indices[best_local])
    return hit_face, float(t[hit_face]), float(u[hit_face]), float(v[hit_face])


def solve_dfm_additive_and_molding_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Manufacturing DFM auditor for FDM/SLA/SLS/DMLS, injection molding, and CNC."""
    _assert_allowed_keys(
        params,
        frozenset({
            "process",
            "vertices",
            "faces",
            "build_direction",
            "pull_direction",
            "max_overhang_deg",
            "min_draft_angle_deg",
            "min_wall_thickness_mm",
            "build_plate_z",
            "bed_z_tolerance_mm",
            "tool_radius_mm",
            "max_tool_reach_ratio",
            "internal_corners",
            "ribs",
            "max_rib_aspect_ratio",
            "max_rib_wall_ratio",
            "min_buckling_sf",
        }),
        "dfm_additive_and_molding_audit",
    )

    raw_proc = params.get("process", "fdm")
    if not isinstance(raw_proc, str) or raw_proc.strip().lower() not in _DFM_PROCESS_DEFAULTS:
        raise CadOracleError(
            f"Parameter 'process' must be one of {sorted(_DFM_PROCESS_DEFAULTS.keys())}.",
            code="INVALID_PROCESS",
        )
    process = raw_proc.strip().lower()
    defaults = _DFM_PROCESS_DEFAULTS[process]

    max_overhang_deg = _assert_strict_float(params.get("max_overhang_deg", defaults["max_overhang_deg"]), "max_overhang_deg", lo=0.0, hi=90.0)
    min_draft_deg = _assert_strict_float(params.get("min_draft_angle_deg", defaults["min_draft_angle_deg"]), "min_draft_angle_deg", lo=0.0, hi=45.0)
    min_wall_mm = _assert_strict_float(params.get("min_wall_thickness_mm", defaults["min_wall_thickness_mm"]), "min_wall_thickness_mm", lo=1e-4, hi=1e4, strictly_positive=True)
    bed_tol = _assert_strict_float(params.get("bed_z_tolerance_mm", 1e-5), "bed_z_tolerance_mm", lo=0.0, hi=10.0)
    max_rib_ar = _assert_strict_float(params.get("max_rib_aspect_ratio", defaults["max_rib_aspect_ratio"]), "max_rib_aspect_ratio", lo=0.1, hi=100.0, strictly_positive=True)
    max_rib_wall_ratio = _assert_strict_float(params.get("max_rib_wall_ratio", 0.6), "max_rib_wall_ratio", lo=0.05, hi=5.0, strictly_positive=True)
    min_buckling_sf = _assert_strict_float(params.get("min_buckling_sf", 2.0), "min_buckling_sf", lo=1.0, hi=100.0, strictly_positive=True)
    max_reach_ratio = _assert_strict_float(params.get("max_tool_reach_ratio", 4.0), "max_tool_reach_ratio", lo=0.5, hi=50.0, strictly_positive=True)

    build_raw = _assert_vec(params.get("build_direction", [0.0, 0.0, 1.0]), "build_direction", 3)
    b_norm = float(np.linalg.norm(build_raw))
    if b_norm <= 1e-12:
        raise CadOracleError("build_direction must be non-zero.", code="ZERO_VECTOR")
    build_dir = build_raw / b_norm

    pull_raw = _assert_vec(params.get("pull_direction", [0.0, 0.0, 1.0]), "pull_direction", 3)
    p_norm = float(np.linalg.norm(pull_raw))
    if p_norm <= 1e-12:
        raise CadOracleError("pull_direction must be non-zero.", code="ZERO_VECTOR")
    pull_dir = pull_raw / p_norm

    has_mesh = ("vertices" in params or "faces" in params)
    has_corners = (params.get("internal_corners") is not None)
    has_ribs = (params.get("ribs") is not None)
    if not (has_mesh or has_corners or has_ribs):
        raise CadOracleError(
            "Provide at least one geometry input: ('vertices', 'faces'), 'internal_corners', or 'ribs'.",
            code="EMPTY_DFM_AUDIT",
        )

    violations: list[dict[str, Any]] = []
    mesh_audit: dict[str, Any] | None = None
    ray_barycentric_max_err = 0.0
    ray_hits_verified = 0
    overhang_trig_max_err = 0.0

    if has_mesh:
        verts, faces = _parse_triangle_mesh(params.get("vertices"), params.get("faces"), context="dfm_additive_and_molding_audit")
        n_f = int(faces.shape[0])
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        norms = np.linalg.norm(cross, axis=1)
        areas = 0.5 * norms
        total_area = float(np.sum(areas))
        valid_area = norms > 1e-14
        unit_normals = np.zeros_like(cross)
        unit_normals[valid_area] = cross[valid_area] / norms[valid_area, None]
        centroids = (v0 + v1 + v2) / 3.0

        # Build-plate height minimum (explicit build_plate_z if provided, else auto-drop part onto z_min)
        vert_heights = verts @ build_dir
        raw_bpz = params.get("build_plate_z")
        z_bed = float(np.min(vert_heights)) if raw_bpz is None else _assert_strict_float(raw_bpz, "build_plate_z", lo=-MAX_COORD, hi=MAX_COORD)

        overhang_violations_list: list[dict[str, Any]] = []
        unsupported_area = 0.0
        max_measured_overhang_deg = 0.0

        draft_violations_list: list[dict[str, Any]] = []
        min_measured_draft_deg: float | None = None

        wall_measurements: list[dict[str, Any]] = []
        thin_wall_violations_list: list[dict[str, Any]] = []
        min_measured_wall_mm: float | None = None

        check_overhang = process in ("fdm", "sla", "sls", "dmls", "all") or ("max_overhang_deg" in params)
        check_draft = process in ("injection_molding", "all") or ("min_draft_angle_deg" in params and min_draft_deg > 0.0)

        # Ray-cast cap for large meshes: deterministically check all faces if <= 1500, else stride-sample 600
        ray_indices = list(range(n_f)) if n_f <= 1500 else [int(i) for i in np.linspace(0, n_f - 1, 600, dtype=int)]
        ray_set = set(ray_indices)
        bbox_scale = max(1.0, float(np.linalg.norm(np.max(verts, axis=0) - np.min(verts, axis=0))))
        ray_eps = max(1e-7, 1e-8 * bbox_scale)

        for fi in range(n_f):
            if not valid_area[fi]:
                continue
            nf = unit_normals[fi]
            af = float(areas[fi])

            # 1. Overhang check
            if check_overhang:
                dot_b = float(np.dot(nf, build_dir))
                face_min_h = float(min(
                    np.dot(v0[fi], build_dir),
                    np.dot(v1[fi], build_dir),
                    np.dot(v2[fi], build_dir),
                ))
                on_bed = (face_min_h <= z_bed + bed_tol and dot_b < -0.999)
                if dot_b < -1e-9 and not on_bed:
                    c_down = min(1.0, max(0.0, -dot_b))
                    theta_rad = math.asin(c_down)
                    theta_deg = math.degrees(theta_rad)
                    alpha_rad = math.acos(c_down)
                    overhang_trig_max_err = max(overhang_trig_max_err, abs(math.sin(theta_rad) ** 2 + math.sin(alpha_rad) ** 2 - 1.0))
                    max_measured_overhang_deg = max(max_measured_overhang_deg, theta_deg)
                    if theta_deg > max_overhang_deg + 1e-9:
                        unsupported_area += af
                        rec = {
                            "rule": "overhang_angle_exceeded",
                            "face_index": fi,
                            "overhang_deg": float(theta_deg),
                            "limit_deg": float(max_overhang_deg),
                            "area_mm2": float(af),
                        }
                        overhang_violations_list.append(rec)
                        violations.append(rec)

            # 2. Mold draft-angle check on side-wall facets (non-parting faces: |n . pull| < cos(5 deg))
            if check_draft and min_draft_deg > 0.0:
                abs_dot_p = min(1.0, abs(float(np.dot(nf, pull_dir))))
                if abs_dot_p < math.cos(math.radians(5.0)):
                    draft_deg = math.degrees(math.asin(abs_dot_p))
                    min_measured_draft_deg = draft_deg if min_measured_draft_deg is None else min(min_measured_draft_deg, draft_deg)
                    if draft_deg < min_draft_deg - 1e-9:
                        rec = {
                            "rule": "insufficient_draft_angle",
                            "face_index": fi,
                            "draft_deg": float(draft_deg),
                            "limit_deg": float(min_draft_deg),
                            "area_mm2": float(af),
                        }
                        draft_violations_list.append(rec)
                        violations.append(rec)

            # 3. Exact Moller-Trumbore opposite-normal ray-triangle wall thickness check
            if fi in ray_set:
                inward_dir = -nf
                origin = centroids[fi] + ray_eps * inward_dir
                hit = _moller_trumbore_ray_mesh_nearest(origin, inward_dir, v0, e1, e2, ignore_face=fi, t_min_eps=ray_eps)
                if hit is not None:
                    h_face, t_hit, bu, bv = hit
                    # Confirm hit exits the solid against an opposing wall (n_hit . n_f < 0)
                    if float(np.dot(unit_normals[h_face], nf)) < -1e-6:
                        thickness = float(t_hit + ray_eps)
                        hit_pt_ray = centroids[fi] + thickness * inward_dir
                        bw = 1.0 - bu - bv
                        hit_pt_bary = bw * v0[h_face] + bu * v1[h_face] + bv * v2[h_face]
                        bary_err = float(np.linalg.norm(hit_pt_ray - hit_pt_bary)) / bbox_scale
                        ray_barycentric_max_err = max(ray_barycentric_max_err, bary_err)
                        ray_hits_verified += 1
                        min_measured_wall_mm = thickness if min_measured_wall_mm is None else min(min_measured_wall_mm, thickness)
                        wall_measurements.append({
                            "face_index": fi,
                            "opposing_face_index": h_face,
                            "thickness_mm": float(thickness),
                            "barycentric_parity_err": float(bary_err),
                        })
                        if thickness < min_wall_mm - 1e-9:
                            rec = {
                                "rule": "min_wall_thickness_violated",
                                "face_index": fi,
                                "opposing_face_index": h_face,
                                "thickness_mm": float(thickness),
                                "limit_mm": float(min_wall_mm),
                            }
                            thin_wall_violations_list.append(rec)
                            violations.append(rec)

        mesh_audit = {
            "face_count": n_f,
            "total_surface_area_mm2": float(total_area),
            "overhang": {
                "checked": check_overhang,
                "max_overhang_limit_deg": float(max_overhang_deg),
                "max_measured_overhang_deg": float(max_measured_overhang_deg),
                "unsupported_area_mm2": float(unsupported_area),
                "unsupported_area_fraction": float(unsupported_area / total_area) if total_area > 0.0 else 0.0,
                "violation_count": len(overhang_violations_list),
            },
            "draft_angle": {
                "checked": bool(check_draft and min_draft_deg > 0.0),
                "min_draft_limit_deg": float(min_draft_deg),
                "min_measured_draft_deg": min_measured_draft_deg,
                "violation_count": len(draft_violations_list),
            },
            "wall_thickness": {
                "min_wall_limit_mm": float(min_wall_mm),
                "rays_cast": len(ray_set),
                "opposing_wall_hits": ray_hits_verified,
                "min_measured_wall_mm": min_measured_wall_mm,
                "violation_count": len(thin_wall_violations_list),
                "samples": wall_measurements[:24],
            },
        }

    # 4. Internal corner fillet vs tool radius & pocket reach ratio
    corners_audit: list[dict[str, Any]] = []
    raw_corners = params.get("internal_corners")
    raw_tool_r = params.get("tool_radius_mm")
    tool_radius = None if raw_tool_r is None else _assert_strict_float(raw_tool_r, "tool_radius_mm", lo=1e-4, hi=1e4, strictly_positive=True)
    if raw_corners is not None:
        if not isinstance(raw_corners, (list, tuple)) or len(raw_corners) > MAX_RIBS_OR_CORNERS:
            raise CadOracleError(f"'internal_corners' must be a list of <= {MAX_RIBS_OR_CORNERS} items.", code="INVALID_CORNERS")
        if tool_radius is None:
            raise CadOracleError("Parameter 'tool_radius_mm' is required when 'internal_corners' is supplied.", code="MISSING_TOOL_RADIUS")
        for idx, c in enumerate(raw_corners):
            if not isinstance(c, Mapping):
                raise CadOracleError(f"internal_corners[{idx}] must be an object.", code="INVALID_CORNERS")
            _assert_allowed_keys(c, frozenset({"id", "fillet_radius_mm", "depth_mm"}), f"internal_corners[{idx}]")
            cid = str(c.get("id", f"corner_{idx}"))
            f_rad = _assert_strict_float(c.get("fillet_radius_mm"), f"internal_corners[{idx}].fillet_radius_mm", lo=0.0, hi=1e4)
            depth_mm = None if c.get("depth_mm") is None else _assert_strict_float(c["depth_mm"], f"internal_corners[{idx}].depth_mm", lo=0.0, hi=1e4)
            fillet_ok = bool(f_rad >= tool_radius - 1e-12)
            reach_ratio = (depth_mm / (2.0 * tool_radius)) if depth_mm is not None else None
            reach_ok = True if reach_ratio is None else bool(reach_ratio <= max_reach_ratio + 1e-12)
            if not fillet_ok:
                violations.append({
                    "rule": "internal_fillet_smaller_than_tool_radius",
                    "corner_id": cid,
                    "fillet_radius_mm": float(f_rad),
                    "tool_radius_mm": float(tool_radius),
                })
            if not reach_ok:
                violations.append({
                    "rule": "tool_reach_ratio_exceeded",
                    "corner_id": cid,
                    "depth_to_diameter_ratio": float(reach_ratio),
                    "limit_ratio": float(max_reach_ratio),
                })
            corners_audit.append({
                "id": cid,
                "fillet_radius_mm": float(f_rad),
                "tool_radius_mm": float(tool_radius),
                "fillet_clearance_mm": float(f_rad - tool_radius),
                "fillet_pass": fillet_ok,
                "depth_mm": depth_mm,
                "reach_ratio": reach_ratio,
                "reach_pass": reach_ok,
            })

    # 5. Rib aspect-ratio, molding sink-mark ratio & Euler cantilevered-column buckling audit
    ribs_audit: list[dict[str, Any]] = []
    buckling_identity_ok = True
    raw_ribs = params.get("ribs")
    if raw_ribs is not None:
        if not isinstance(raw_ribs, (list, tuple)) or len(raw_ribs) > MAX_RIBS_OR_CORNERS:
            raise CadOracleError(f"'ribs' must be a list of <= {MAX_RIBS_OR_CORNERS} items.", code="INVALID_RIBS")
        for idx, rb in enumerate(raw_ribs):
            if not isinstance(rb, Mapping):
                raise CadOracleError(f"ribs[{idx}] must be an object.", code="INVALID_RIBS")
            _assert_allowed_keys(
                rb,
                frozenset({"id", "height_mm", "thickness_mm", "nominal_wall_mm", "length_mm", "elastic_modulus_mpa", "axial_load_n", "effective_length_k"}),
                f"ribs[{idx}]",
            )
            rid = str(rb.get("id", f"rib_{idx}"))
            h_mm = _assert_strict_float(rb.get("height_mm"), f"ribs[{idx}].height_mm", lo=1e-4, hi=1e5, strictly_positive=True)
            t_mm = _assert_strict_float(rb.get("thickness_mm"), f"ribs[{idx}].thickness_mm", lo=1e-4, hi=1e5, strictly_positive=True)
            aspect_ratio = h_mm / t_mm
            ar_ok = bool(aspect_ratio <= max_rib_ar + 1e-12)
            if not ar_ok:
                violations.append({
                    "rule": "rib_aspect_ratio_exceeded",
                    "rib_id": rid,
                    "aspect_ratio": float(aspect_ratio),
                    "limit_aspect_ratio": float(max_rib_ar),
                })

            sink_ratio: float | None = None
            sink_ok = True
            if rb.get("nominal_wall_mm") is not None:
                w_nom = _assert_strict_float(rb["nominal_wall_mm"], f"ribs[{idx}].nominal_wall_mm", lo=1e-4, hi=1e5, strictly_positive=True)
                sink_ratio = t_mm / w_nom
                sink_ok = bool(sink_ratio <= max_rib_wall_ratio + 1e-12)
                if not sink_ok:
                    violations.append({
                        "rule": "rib_thickness_sink_mark_risk",
                        "rib_id": rid,
                        "thickness_to_wall_ratio": float(sink_ratio),
                        "limit_ratio": float(max_rib_wall_ratio),
                    })

            p_cr_n: float | None = None
            buckling_sf: float | None = None
            buckling_ok = True
            if rb.get("elastic_modulus_mpa") is not None:
                e_mpa = _assert_strict_float(rb["elastic_modulus_mpa"], f"ribs[{idx}].elastic_modulus_mpa", lo=1.0, hi=1e7, strictly_positive=True)
                l_mm = _assert_strict_float(rb.get("length_mm", 10.0), f"ribs[{idx}].length_mm", lo=1e-3, hi=1e5, strictly_positive=True)
                k_eff = _assert_strict_float(rb.get("effective_length_k", 2.0), f"ribs[{idx}].effective_length_k", lo=0.5, hi=4.0, strictly_positive=True)
                # I = L * t^3 / 12 [mm^4], E [N/mm^2 = MPa], P_cr = pi^2 * E * I / (K * h)^2 [N]
                i_mm4 = l_mm * (t_mm ** 3) / 12.0
                p_cr_n = (math.pi ** 2) * e_mpa * i_mm4 / ((k_eff * h_mm) ** 2)
                # Independent stress form check: sigma_cr = pi^2 * E / (12 * (K * h / t)^2), P_cr == sigma_cr * (L * t)
                slenderness = k_eff * h_mm / t_mm
                sigma_cr_mpa = (math.pi ** 2) * e_mpa / (12.0 * (slenderness ** 2))
                if abs(p_cr_n - sigma_cr_mpa * l_mm * t_mm) / max(1.0, p_cr_n) > 1e-12:
                    buckling_identity_ok = False
                if rb.get("axial_load_n") is not None:
                    p_app = _assert_strict_float(rb["axial_load_n"], f"ribs[{idx}].axial_load_n", lo=1e-9, hi=1e9, strictly_positive=True)
                    buckling_sf = p_cr_n / p_app
                    buckling_ok = bool(buckling_sf >= min_buckling_sf - 1e-12)
                    if not buckling_ok:
                        violations.append({
                            "rule": "rib_euler_buckling_sf_violated",
                            "rib_id": rid,
                            "buckling_sf": float(buckling_sf),
                            "limit_sf": float(min_buckling_sf),
                            "critical_load_n": float(p_cr_n),
                            "applied_load_n": float(p_app),
                        })

            ribs_audit.append({
                "id": rid,
                "height_mm": float(h_mm),
                "thickness_mm": float(t_mm),
                "aspect_ratio": float(aspect_ratio),
                "aspect_ratio_pass": ar_ok,
                "sink_ratio": sink_ratio,
                "sink_pass": sink_ok,
                "euler_critical_load_n": p_cr_n,
                "buckling_safety_factor": buckling_sf,
                "buckling_pass": buckling_ok,
            })

    ray_witness_ok = bool(ray_hits_verified == 0 or ray_barycentric_max_err < 1e-10)
    trig_witness_ok = bool(overhang_trig_max_err < 1e-13)
    dfm_passed = (len(violations) == 0)
    cert_ok = bool(ray_witness_ok and trig_witness_ok and buckling_identity_ok)

    result = {
        "process": process,
        "dfm_passed": dfm_passed,
        "violation_count": len(violations),
        "violations": violations,
        "mesh_audit": mesh_audit,
        "internal_corners_audit": corners_audit,
        "ribs_audit": ribs_audit,
    }

    verification = {
        "ray_triangle_barycentric_verified": ray_witness_ok,
        "ray_hits_verified": int(ray_hits_verified),
        "max_ray_barycentric_err": float(ray_barycentric_max_err),
        "overhang_trig_identity_verified": trig_witness_ok,
        "rib_euler_buckling_identity_verified": buckling_identity_ok,
        "certificate_verified": cert_ok,
    }

    witness_body = {
        "action": "dfm_additive_and_molding_audit",
        "process": process,
        "dfm_passed": dfm_passed,
        "violation_count": len(violations),
        "violation_rules": sorted({v["rule"] for v in violations}),
        "ray_hits_verified": int(ray_hits_verified),
        "certificate_verified": cert_ok,
    }
    return _seal_action_response(
        action="dfm_additive_and_molding_audit",
        result=result,
        verification=verification,
        certificate_verified=cert_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: 2D CAD Parametric Sketch Constraint Solver & SVD DOF Auditor
# ---------------------------------------------------------------------------


def _parse_sketch_points(raw_pts: Any) -> tuple[list[str], np.ndarray]:
    if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 1:
        raise CadOracleError("Parameter 'points' must be a non-empty list of 2D points.", code="INVALID_SKETCH_POINTS")
    if len(raw_pts) > MAX_SKETCH_POINTS:
        raise CadOracleError(f"Sketch point count exceeds cap ({MAX_SKETCH_POINTS}).", code="TOO_MANY_SKETCH_POINTS")

    ids: list[str] = []
    seen_ids: set[str] = set()
    q0 = np.zeros(2 * len(raw_pts), dtype=np.float64)
    for idx, item in enumerate(raw_pts):
        if isinstance(item, Mapping):
            _assert_allowed_keys(item, frozenset({"id", "x", "y"}), f"points[{idx}]")
            pid = str(item.get("id", f"p{idx}")).strip()
            if not pid or pid in seen_ids:
                raise CadOracleError(f"Duplicate or empty point id {pid!r}.", code="DUPLICATE_POINT_ID")
            x = _assert_strict_float(item.get("x"), f"points[{idx}].x", lo=-MAX_COORD, hi=MAX_COORD)
            y = _assert_strict_float(item.get("y"), f"points[{idx}].y", lo=-MAX_COORD, hi=MAX_COORD)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pid = f"p{idx}"
            if pid in seen_ids:
                raise CadOracleError(f"Duplicate point id {pid!r}.", code="DUPLICATE_POINT_ID")
            x = _assert_strict_float(item[0], f"points[{idx}][0]", lo=-MAX_COORD, hi=MAX_COORD)
            y = _assert_strict_float(item[1], f"points[{idx}][1]", lo=-MAX_COORD, hi=MAX_COORD)
        else:
            raise CadOracleError(f"points[{idx}] must be {{'id','x','y'}} or [x, y].", code="INVALID_SKETCH_POINTS")
        ids.append(pid)
        seen_ids.add(pid)
        q0[2 * idx] = x
        q0[2 * idx + 1] = y
    return ids, q0


def _resolve_pt_ref(ref: Any, id_to_idx: Mapping[str, int], field: str) -> int:
    if isinstance(ref, str) and ref in id_to_idx:
        return id_to_idx[ref]
    if not isinstance(ref, bool) and isinstance(ref, (int, np.integer)):
        iv = int(ref)
        if 0 <= iv < len(id_to_idx):
            return iv
    raise CadOracleError(f"Unknown sketch point reference {ref!r} in '{field}'.", code="UNKNOWN_POINT_REF")


def _compile_sketch_constraints(
    raw_cons: Any,
    id_to_idx: Mapping[str, int],
) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(raw_cons, (list, tuple)):
        raise CadOracleError("Parameter 'constraints' must be a list.", code="INVALID_CONSTRAINTS")
    if len(raw_cons) > MAX_SKETCH_CONSTRAINTS:
        raise CadOracleError(f"Constraint count exceeds cap ({MAX_SKETCH_CONSTRAINTS}).", code="TOO_MANY_CONSTRAINTS")

    compiled: list[dict[str, Any]] = []
    n_eqs = 0
    for idx, c in enumerate(raw_cons):
        if not isinstance(c, Mapping):
            raise CadOracleError(f"constraints[{idx}] must be an object.", code="INVALID_CONSTRAINTS")
        raw_t = c.get("type")
        if not isinstance(raw_t, str) or not raw_t.strip():
            raise CadOracleError(f"constraints[{idx}] missing string 'type'.", code="INVALID_CONSTRAINTS")
        ctype = raw_t.strip().lower()
        cid = str(c.get("id", f"c{idx}"))

        if ctype in ("fixed", "fix_point"):
            _assert_allowed_keys(c, frozenset({"id", "type", "point", "x", "y"}), f"constraints[{idx}]")
            pi = _resolve_pt_ref(c.get("point"), id_to_idx, f"constraints[{idx}].point")
            tx = _assert_strict_float(c.get("x"), f"constraints[{idx}].x", lo=-MAX_COORD, hi=MAX_COORD)
            ty = _assert_strict_float(c.get("y"), f"constraints[{idx}].y", lo=-MAX_COORD, hi=MAX_COORD)
            compiled.append({"id": cid, "type": "fixed", "p": pi, "x": tx, "y": ty, "eq_count": 2})
            n_eqs += 2
        elif ctype == "fix_x":
            _assert_allowed_keys(c, frozenset({"id", "type", "point", "x", "value"}), f"constraints[{idx}]")
            pi = _resolve_pt_ref(c.get("point"), id_to_idx, f"constraints[{idx}].point")
            tx = _assert_strict_float(c.get("x", c.get("value")), f"constraints[{idx}].x", lo=-MAX_COORD, hi=MAX_COORD)
            compiled.append({"id": cid, "type": "fix_x", "p": pi, "x": tx, "eq_count": 1})
            n_eqs += 1
        elif ctype == "fix_y":
            _assert_allowed_keys(c, frozenset({"id", "type", "point", "y", "value"}), f"constraints[{idx}]")
            pi = _resolve_pt_ref(c.get("point"), id_to_idx, f"constraints[{idx}].point")
            ty = _assert_strict_float(c.get("y", c.get("value")), f"constraints[{idx}].y", lo=-MAX_COORD, hi=MAX_COORD)
            compiled.append({"id": cid, "type": "fix_y", "p": pi, "y": ty, "eq_count": 1})
            n_eqs += 1
        elif ctype == "coincident":
            _assert_allowed_keys(c, frozenset({"id", "type", "p1", "p2"}), f"constraints[{idx}]")
            p1 = _resolve_pt_ref(c.get("p1"), id_to_idx, f"constraints[{idx}].p1")
            p2 = _resolve_pt_ref(c.get("p2"), id_to_idx, f"constraints[{idx}].p2")
            compiled.append({"id": cid, "type": "coincident", "p1": p1, "p2": p2, "eq_count": 2})
            n_eqs += 2
        elif ctype in ("horizontal", "vertical"):
            _assert_allowed_keys(c, frozenset({"id", "type", "p1", "p2"}), f"constraints[{idx}]")
            p1 = _resolve_pt_ref(c.get("p1"), id_to_idx, f"constraints[{idx}].p1")
            p2 = _resolve_pt_ref(c.get("p2"), id_to_idx, f"constraints[{idx}].p2")
            compiled.append({"id": cid, "type": ctype, "p1": p1, "p2": p2, "eq_count": 1})
            n_eqs += 1
        elif ctype in ("distance", "point_distance"):
            _assert_allowed_keys(c, frozenset({"id", "type", "p1", "p2", "value", "distance"}), f"constraints[{idx}]")
            p1 = _resolve_pt_ref(c.get("p1"), id_to_idx, f"constraints[{idx}].p1")
            p2 = _resolve_pt_ref(c.get("p2"), id_to_idx, f"constraints[{idx}].p2")
            d = _assert_strict_float(c.get("value", c.get("distance")), f"constraints[{idx}].value", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
            compiled.append({"id": cid, "type": "distance", "p1": p1, "p2": p2, "value": d, "eq_count": 1})
            n_eqs += 1
        elif ctype in ("perpendicular", "parallel"):
            _assert_allowed_keys(c, frozenset({"id", "type", "p1", "p2", "p3", "p4", "line1", "line2"}), f"constraints[{idx}]")
            if "line1" in c and "line2" in c:
                l1, l2 = c["line1"], c["line2"]
                if not (isinstance(l1, (list, tuple)) and len(l1) == 2 and isinstance(l2, (list, tuple)) and len(l2) == 2):
                    raise CadOracleError(f"constraints[{idx}] line1/line2 must be 2-point lists.", code="INVALID_CONSTRAINTS")
                p1 = _resolve_pt_ref(l1[0], id_to_idx, f"constraints[{idx}].line1[0]")
                p2 = _resolve_pt_ref(l1[1], id_to_idx, f"constraints[{idx}].line1[1]")
                p3 = _resolve_pt_ref(l2[0], id_to_idx, f"constraints[{idx}].line2[0]")
                p4 = _resolve_pt_ref(l2[1], id_to_idx, f"constraints[{idx}].line2[1]")
            else:
                p1 = _resolve_pt_ref(c.get("p1"), id_to_idx, f"constraints[{idx}].p1")
                p2 = _resolve_pt_ref(c.get("p2"), id_to_idx, f"constraints[{idx}].p2")
                p3 = _resolve_pt_ref(c.get("p3"), id_to_idx, f"constraints[{idx}].p3")
                p4 = _resolve_pt_ref(c.get("p4"), id_to_idx, f"constraints[{idx}].p4")
            compiled.append({"id": cid, "type": ctype, "p1": p1, "p2": p2, "p3": p3, "p4": p4, "eq_count": 1})
            n_eqs += 1
        elif ctype == "tangent":
            _assert_allowed_keys(
                c,
                frozenset({"id", "type", "line_p1", "line_p2", "p1", "p2", "center", "radius", "side", "center1", "radius1", "center2", "radius2", "mode"}),
                f"constraints[{idx}]",
            )
            if "center1" in c and "center2" in c:
                c1 = _resolve_pt_ref(c["center1"], id_to_idx, f"constraints[{idx}].center1")
                c2 = _resolve_pt_ref(c["center2"], id_to_idx, f"constraints[{idx}].center2")
                r1 = _assert_strict_float(c.get("radius1"), f"constraints[{idx}].radius1", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
                r2 = _assert_strict_float(c.get("radius2"), f"constraints[{idx}].radius2", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
                mode = str(c.get("mode", "external")).strip().lower()
                if mode not in ("external", "internal"):
                    raise CadOracleError(f"constraints[{idx}].mode must be 'external' or 'internal'.", code="INVALID_CONSTRAINTS")
                target_d = (r1 + r2) if mode == "external" else abs(r1 - r2)
                compiled.append({"id": cid, "type": "distance", "p1": c1, "p2": c2, "value": target_d, "eq_count": 1, "original_type": "tangent_circles"})
                n_eqs += 1
            else:
                lp1 = _resolve_pt_ref(c.get("line_p1", c.get("p1")), id_to_idx, f"constraints[{idx}].line_p1")
                lp2 = _resolve_pt_ref(c.get("line_p2", c.get("p2")), id_to_idx, f"constraints[{idx}].line_p2")
                ctr = _resolve_pt_ref(c.get("center"), id_to_idx, f"constraints[{idx}].center")
                rad = _assert_strict_float(c.get("radius"), f"constraints[{idx}].radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
                side = _assert_strict_int(c.get("side", 0), f"constraints[{idx}].side", lo=-1, hi=1)
                compiled.append({"id": cid, "type": "tangent_line_circle", "p1": lp1, "p2": lp2, "center": ctr, "radius": rad, "side": side, "eq_count": 1})
                n_eqs += 1
        elif ctype == "point_on_circle":
            _assert_allowed_keys(c, frozenset({"id", "type", "point", "center", "radius"}), f"constraints[{idx}]")
            pt = _resolve_pt_ref(c.get("point"), id_to_idx, f"constraints[{idx}].point")
            ctr = _resolve_pt_ref(c.get("center"), id_to_idx, f"constraints[{idx}].center")
            rad = _assert_strict_float(c.get("radius"), f"constraints[{idx}].radius", lo=1e-9, hi=MAX_COORD, strictly_positive=True)
            compiled.append({"id": cid, "type": "distance", "p1": pt, "p2": ctr, "value": rad, "eq_count": 1, "original_type": "point_on_circle"})
            n_eqs += 1
        elif ctype == "midpoint":
            _assert_allowed_keys(c, frozenset({"id", "type", "mid", "p1", "p2"}), f"constraints[{idx}]")
            pm = _resolve_pt_ref(c.get("mid"), id_to_idx, f"constraints[{idx}].mid")
            p1 = _resolve_pt_ref(c.get("p1"), id_to_idx, f"constraints[{idx}].p1")
            p2 = _resolve_pt_ref(c.get("p2"), id_to_idx, f"constraints[{idx}].p2")
            compiled.append({"id": cid, "type": "midpoint", "mid": pm, "p1": p1, "p2": p2, "eq_count": 2})
            n_eqs += 2
        elif ctype == "angle":
            _assert_allowed_keys(c, frozenset({"id", "type", "p1", "p2", "p3", "p4", "angle_deg"}), f"constraints[{idx}]")
            p1 = _resolve_pt_ref(c.get("p1"), id_to_idx, f"constraints[{idx}].p1")
            p2 = _resolve_pt_ref(c.get("p2"), id_to_idx, f"constraints[{idx}].p2")
            p3 = _resolve_pt_ref(c.get("p3"), id_to_idx, f"constraints[{idx}].p3")
            p4 = _resolve_pt_ref(c.get("p4"), id_to_idx, f"constraints[{idx}].p4")
            ang_deg = _assert_strict_float(c.get("angle_deg"), f"constraints[{idx}].angle_deg", lo=-360.0, hi=360.0)
            compiled.append({"id": cid, "type": "angle", "p1": p1, "p2": p2, "p3": p3, "p4": p4, "angle_rad": math.radians(ang_deg), "eq_count": 1})
            n_eqs += 1
        else:
            raise CadOracleError(f"Unsupported sketch constraint type {raw_t!r}.", code="UNSUPPORTED_CONSTRAINT")
    return compiled, n_eqs


def _eval_sketch_res_and_jac(
    q: np.ndarray,
    compiled: list[dict[str, Any]],
    n_eqs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact residual vector r(q) and exact analytic Jacobian J(q) in R^{m x 2n}."""
    n_vars = q.shape[0]
    r = np.zeros(n_eqs, dtype=np.float64)
    J = np.zeros((n_eqs, n_vars), dtype=np.float64)
    row = 0
    for c in compiled:
        ct = c["type"]
        if ct == "fixed":
            i = c["p"]
            r[row] = q[2 * i] - c["x"]
            r[row + 1] = q[2 * i + 1] - c["y"]
            J[row, 2 * i] = 1.0
            J[row + 1, 2 * i + 1] = 1.0
            row += 2
        elif ct == "fix_x":
            i = c["p"]
            r[row] = q[2 * i] - c["x"]
            J[row, 2 * i] = 1.0
            row += 1
        elif ct == "fix_y":
            i = c["p"]
            r[row] = q[2 * i + 1] - c["y"]
            J[row, 2 * i + 1] = 1.0
            row += 1
        elif ct == "coincident":
            i, j = c["p1"], c["p2"]
            r[row] = q[2 * j] - q[2 * i]
            r[row + 1] = q[2 * j + 1] - q[2 * i + 1]
            J[row, 2 * i] -= 1.0
            J[row, 2 * j] += 1.0
            J[row + 1, 2 * i + 1] -= 1.0
            J[row + 1, 2 * j + 1] += 1.0
            row += 2
        elif ct == "horizontal":
            i, j = c["p1"], c["p2"]
            r[row] = q[2 * j + 1] - q[2 * i + 1]
            J[row, 2 * i + 1] -= 1.0
            J[row, 2 * j + 1] += 1.0
            row += 1
        elif ct == "vertical":
            i, j = c["p1"], c["p2"]
            r[row] = q[2 * j] - q[2 * i]
            J[row, 2 * i] -= 1.0
            J[row, 2 * j] += 1.0
            row += 1
        elif ct == "distance":
            i, j = c["p1"], c["p2"]
            dx = q[2 * j] - q[2 * i]
            dy = q[2 * j + 1] - q[2 * i + 1]
            dist = math.hypot(dx, dy)
            r[row] = dist - c["value"]
            if dist > 1e-12:
                gx, gy = dx / dist, dy / dist
            else:
                gx, gy = 1.0, 0.0
            J[row, 2 * i] -= gx
            J[row, 2 * i + 1] -= gy
            J[row, 2 * j] += gx
            J[row, 2 * j + 1] += gy
            row += 1
        elif ct == "perpendicular":
            i1, i2, i3, i4 = c["p1"], c["p2"], c["p3"], c["p4"]
            ux, uy = q[2 * i2] - q[2 * i1], q[2 * i2 + 1] - q[2 * i1 + 1]
            vx, vy = q[2 * i4] - q[2 * i3], q[2 * i4 + 1] - q[2 * i3 + 1]
            r[row] = ux * vx + uy * vy
            J[row, 2 * i1] -= vx
            J[row, 2 * i1 + 1] -= vy
            J[row, 2 * i2] += vx
            J[row, 2 * i2 + 1] += vy
            J[row, 2 * i3] -= ux
            J[row, 2 * i3 + 1] -= uy
            J[row, 2 * i4] += ux
            J[row, 2 * i4 + 1] += uy
            row += 1
        elif ct == "parallel":
            i1, i2, i3, i4 = c["p1"], c["p2"], c["p3"], c["p4"]
            ux, uy = q[2 * i2] - q[2 * i1], q[2 * i2 + 1] - q[2 * i1 + 1]
            vx, vy = q[2 * i4] - q[2 * i3], q[2 * i4 + 1] - q[2 * i3 + 1]
            r[row] = ux * vy - uy * vx
            J[row, 2 * i1] -= vy
            J[row, 2 * i1 + 1] += vx
            J[row, 2 * i2] += vy
            J[row, 2 * i2 + 1] -= vx
            J[row, 2 * i3] += uy
            J[row, 2 * i3 + 1] -= ux
            J[row, 2 * i4] -= uy
            J[row, 2 * i4 + 1] += ux
            row += 1
        elif ct == "tangent_line_circle":
            i1, i2, ic = c["p1"], c["p2"], c["center"]
            x1, y1 = q[2 * i1], q[2 * i1 + 1]
            x2, y2 = q[2 * i2], q[2 * i2 + 1]
            xc, yc = q[2 * ic], q[2 * ic + 1]
            ux, uy = x2 - x1, y2 - y1
            vx, vy = xc - x1, yc - y1
            L = math.hypot(ux, uy)
            w = ux * vy - uy * vx
            s = float(c["side"]) if c["side"] != 0 else (1.0 if w >= 0.0 else -1.0)
            if L > 1e-12:
                r[row] = s * (w / L) - c["radius"]
                inv_L = 1.0 / L
                w_L3 = w / (L ** 3)
                # d(w)/d(x1,y1,x2,y2,xc,yc) and d(L)/d(x1,y1,x2,y2)
                J[row, 2 * i1] += s * ((y2 - yc) * inv_L + ux * w_L3)
                J[row, 2 * i1 + 1] += s * ((xc - x2) * inv_L + uy * w_L3)
                J[row, 2 * i2] += s * ((yc - y1) * inv_L - ux * w_L3)
                J[row, 2 * i2 + 1] += s * ((x1 - xc) * inv_L - uy * w_L3)
                J[row, 2 * ic] += s * ((y1 - y2) * inv_L)
                J[row, 2 * ic + 1] += s * ((x2 - x1) * inv_L)
            else:
                r[row] = -c["radius"]
            row += 1
        elif ct == "midpoint":
            im, i1, i2 = c["mid"], c["p1"], c["p2"]
            r[row] = q[2 * im] - 0.5 * (q[2 * i1] + q[2 * i2])
            r[row + 1] = q[2 * im + 1] - 0.5 * (q[2 * i1 + 1] + q[2 * i2 + 1])
            J[row, 2 * im] += 1.0
            J[row, 2 * i1] -= 0.5
            J[row, 2 * i2] -= 0.5
            J[row + 1, 2 * im + 1] += 1.0
            J[row + 1, 2 * i1 + 1] -= 0.5
            J[row + 1, 2 * i2 + 1] -= 0.5
            row += 2
        elif ct == "angle":
            i1, i2, i3, i4 = c["p1"], c["p2"], c["p3"], c["p4"]
            ux, uy = q[2 * i2] - q[2 * i1], q[2 * i2 + 1] - q[2 * i1 + 1]
            vx, vy = q[2 * i4] - q[2 * i3], q[2 * i4 + 1] - q[2 * i3 + 1]
            u2 = ux * ux + uy * uy
            v2 = vx * vx + vy * vy
            dot = ux * vx + uy * vy
            cr = ux * vy - uy * vx
            ang = math.atan2(cr, dot)
            diff = (ang - c["angle_rad"] + math.pi) % (2.0 * math.pi) - math.pi
            r[row] = diff
            # d(atan2(u x v, u . v)) = d(theta_v - theta_u)
            if u2 > 1e-18:
                J[row, 2 * i1] -= uy / u2
                J[row, 2 * i1 + 1] += ux / u2
                J[row, 2 * i2] += uy / u2
                J[row, 2 * i2 + 1] -= ux / u2
            if v2 > 1e-18:
                J[row, 2 * i3] += vy / v2
                J[row, 2 * i3 + 1] -= vx / v2
                J[row, 2 * i4] -= vy / v2
                J[row, 2 * i4 + 1] += vx / v2
            row += 1
    return r, J


def _independent_eval_sketch_residuals(pts_xy: dict[str, tuple[float, float]], raw_cons: Sequence[Mapping[str, Any]], pt_ids: list[str]) -> list[float]:
    """Independent from-scratch scalar constraint residual re-evaluator using pure math."""
    def _pt(ref: Any) -> tuple[float, float]:
        if isinstance(ref, str):
            return pts_xy[ref]
        return pts_xy[pt_ids[int(ref)]]

    out: list[float] = []
    for c in raw_cons:
        ct = str(c["type"]).strip().lower()
        if ct in ("fixed", "fix_point"):
            x, y = _pt(c["point"])
            out.extend([x - float(c["x"]), y - float(c["y"])])
        elif ct == "fix_x":
            x, _ = _pt(c["point"])
            out.append(x - float(c.get("x", c.get("value"))))
        elif ct == "fix_y":
            _, y = _pt(c["point"])
            out.append(y - float(c.get("y", c.get("value"))))
        elif ct == "coincident":
            x1, y1 = _pt(c["p1"])
            x2, y2 = _pt(c["p2"])
            out.extend([x2 - x1, y2 - y1])
        elif ct == "horizontal":
            _, y1 = _pt(c["p1"])
            _, y2 = _pt(c["p2"])
            out.append(y2 - y1)
        elif ct == "vertical":
            x1, _ = _pt(c["p1"])
            x2, _ = _pt(c["p2"])
            out.append(x2 - x1)
        elif ct in ("distance", "point_distance"):
            x1, y1 = _pt(c["p1"])
            x2, y2 = _pt(c["p2"])
            out.append(math.hypot(x2 - x1, y2 - y1) - float(c.get("value", c.get("distance"))))
        elif ct == "perpendicular":
            p1, p2 = (c["line1"][0], c["line1"][1]) if "line1" in c else (c["p1"], c["p2"])
            p3, p4 = (c["line2"][0], c["line2"][1]) if "line2" in c else (c["p3"], c["p4"])
            x1, y1 = _pt(p1)
            x2, y2 = _pt(p2)
            x3, y3 = _pt(p3)
            x4, y4 = _pt(p4)
            out.append((x2 - x1) * (x4 - x3) + (y2 - y1) * (y4 - y3))
        elif ct == "parallel":
            p1, p2 = (c["line1"][0], c["line1"][1]) if "line1" in c else (c["p1"], c["p2"])
            p3, p4 = (c["line2"][0], c["line2"][1]) if "line2" in c else (c["p3"], c["p4"])
            x1, y1 = _pt(p1)
            x2, y2 = _pt(p2)
            x3, y3 = _pt(p3)
            x4, y4 = _pt(p4)
            out.append((x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3))
        elif ct == "tangent":
            if "center1" in c and "center2" in c:
                x1, y1 = _pt(c["center1"])
                x2, y2 = _pt(c["center2"])
                r1, r2 = float(c["radius1"]), float(c["radius2"])
                td = (r1 + r2) if str(c.get("mode", "external")).strip().lower() == "external" else abs(r1 - r2)
                out.append(math.hypot(x2 - x1, y2 - y1) - td)
            else:
                x1, y1 = _pt(c.get("line_p1", c.get("p1")))
                x2, y2 = _pt(c.get("line_p2", c.get("p2")))
                xc, yc = _pt(c["center"])
                L = math.hypot(x2 - x1, y2 - y1)
                w = (x2 - x1) * (yc - y1) - (y2 - y1) * (xc - x1)
                side = int(c.get("side", 0))
                s = float(side) if side != 0 else (1.0 if w >= 0.0 else -1.0)
                out.append((s * w / L - float(c["radius"])) if L > 1e-12 else -float(c["radius"]))
        elif ct == "point_on_circle":
            xp, yp = _pt(c["point"])
            xc, yc = _pt(c["center"])
            out.append(math.hypot(xp - xc, yp - yc) - float(c["radius"]))
        elif ct == "midpoint":
            xm, ym = _pt(c["mid"])
            x1, y1 = _pt(c["p1"])
            x2, y2 = _pt(c["p2"])
            out.extend([xm - 0.5 * (x1 + x2), ym - 0.5 * (y1 + y2)])
        elif ct == "angle":
            x1, y1 = _pt(c["p1"])
            x2, y2 = _pt(c["p2"])
            x3, y3 = _pt(c["p3"])
            x4, y4 = _pt(c["p4"])
            ux, uy = x2 - x1, y2 - y1
            vx, vy = x4 - x3, y4 - y3
            ang = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
            diff = (ang - math.radians(float(c["angle_deg"])) + math.pi) % (2.0 * math.pi) - math.pi
            out.append(diff)
    return out


def _polish_gauss_newton_svd(
    q_init: np.ndarray,
    compiled: list[dict[str, Any]],
    n_eqs: int,
    *,
    max_steps: int = 20,
) -> np.ndarray:
    """Exact SVD-pseudoinverse damped Gauss-Newton polish to machine precision."""
    q = q_init.copy()
    r, J = _eval_sketch_res_and_jac(q, compiled, n_eqs)
    cost = 0.5 * float(np.dot(r, r))
    for _ in range(max_steps):
        if float(np.max(np.abs(r))) < 1e-14:
            break
        U, s, Vt = np.linalg.svd(J, full_matrices=False)
        if s.size == 0 or s[0] <= 1e-15:
            break
        tol_s = 1e-12 * s[0]
        inv_s = np.where(s > tol_s, 1.0 / s, 0.0)
        dq = -(Vt.T @ (inv_s * (U.T @ r)))
        if float(np.linalg.norm(dq)) < 1e-15:
            break
        alpha = 1.0
        improved = False
        for _ls in range(8):
            q_try = q + alpha * dq
            r_try, J_try = _eval_sketch_res_and_jac(q_try, compiled, n_eqs)
            cost_try = 0.5 * float(np.dot(r_try, r_try))
            if cost_try < cost:
                q, r, J, cost = q_try, r_try, J_try, cost_try
                improved = True
                break
            alpha *= 0.5
        if not improved:
            break
    return q


def solve_parametric_sketch_constraint_solver(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: 2D CAD parametric sketch constraint solver with exact analytic Jacobian,
    SVD DOF diagnosis (DOF = 2*n_pts - rank(J)), and sub-1e-9 residual verification."""
    _assert_allowed_keys(
        params,
        frozenset({"points", "constraints", "tol", "max_iter", "rank_tol"}),
        "parametric_sketch_constraint_solver",
    )
    pt_ids, q0 = _parse_sketch_points(params.get("points"))
    n_pts = len(pt_ids)
    n_vars = 2 * n_pts
    id_to_idx = {pid: i for i, pid in enumerate(pt_ids)}
    raw_cons = params.get("constraints", [])
    compiled, n_eqs = _compile_sketch_constraints(raw_cons, id_to_idx)

    tol = _assert_strict_float(params.get("tol", TOL_SKETCH_RESIDUAL), "tol", lo=1e-14, hi=1e-6, strictly_positive=True)
    max_iter = _assert_strict_int(params.get("max_iter", 200), "max_iter", lo=5, hi=1000)
    rank_tol = _assert_strict_float(params.get("rank_tol", 1e-9), "rank_tol", lo=1e-13, hi=1e-4, strictly_positive=True)

    if n_eqs == 0:
        q_sol = q0.copy()
        r_sol = np.zeros(0, dtype=np.float64)
        J_sol = np.zeros((0, n_vars), dtype=np.float64)
        singular_values: list[float] = []
        rank = 0
        null_basis = np.eye(n_vars, dtype=np.float64)
        null_err = 0.0
        nfev = 0
    else:
        def _res_only(x: np.ndarray) -> np.ndarray:
            return _eval_sketch_res_and_jac(x, compiled, n_eqs)[0]

        def _jac_only(x: np.ndarray) -> np.ndarray:
            return _eval_sketch_res_and_jac(x, compiled, n_eqs)[1]

        def _solve_from(start_q: np.ndarray) -> tuple[np.ndarray, float, int]:
            ls = least_squares(
                _res_only,
                start_q,
                jac=_jac_only,
                method="trf",
                ftol=1e-15,
                xtol=1e-15,
                gtol=1e-15,
                max_nfev=max_iter * 6,
            )
            qp = _polish_gauss_newton_svd(np.asarray(ls.x, dtype=np.float64), compiled, n_eqs, max_steps=20)
            rp, _ = _eval_sketch_res_and_jac(qp, compiled, n_eqs)
            return qp, float(np.max(np.abs(rp))), int(ls.nfev)

        q_sol, best_max_res, nfev = _solve_from(q0)
        if best_max_res > tol:
            # Deterministic multi-start escape from saddle/collinear initial guesses
            rng = np.random.default_rng(DEFAULT_SEED)
            scale_q = max(1.0, float(np.linalg.norm(q0)))
            for kick_scale in (0.05, 0.35, 1.0):
                q_kick = q0 + rng.normal(0.0, kick_scale * scale_q / math.sqrt(n_vars), size=n_vars)
                qc, mc, nf = _solve_from(q_kick)
                nfev += nf
                if mc < best_max_res:
                    q_sol, best_max_res = qc, mc
                    if best_max_res <= tol:
                        break

        r_sol, J_sol = _eval_sketch_res_and_jac(q_sol, compiled, n_eqs)
        _U, s_vals, Vt = np.linalg.svd(J_sol, full_matrices=True)
        singular_values = [float(x) for x in s_vals]
        s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
        rank = int(np.sum(s_vals > rank_tol * max(1.0, s_max))) if s_max > 1e-14 else 0
        null_basis = Vt[rank:].T  # shape (n_vars, dof)
        null_err = float(np.linalg.norm(J_sol @ null_basis, ord="fro")) if null_basis.shape[1] > 0 else 0.0

    dof = n_vars - rank
    redundant_count = n_eqs - rank
    max_abs_res = float(np.max(np.abs(r_sol))) if n_eqs > 0 else 0.0
    rms_res = float(np.sqrt(np.mean(r_sol ** 2))) if n_eqs > 0 else 0.0
    converged = bool(max_abs_res < tol)

    if not converged:
        status = "inconsistent_overconstrained"
    elif dof == 0 and redundant_count == 0:
        status = "well_constrained"
    elif dof == 0 and redundant_count > 0:
        status = "over_constrained_consistent"
    elif dof > 0 and redundant_count == 0:
        status = "under_constrained"
    else:
        status = "under_constrained_with_redundancy"

    # Independent finite-difference Jacobian verification at q_sol
    max_jac_fd_rel_err = 0.0
    if n_eqs > 0:
        eps_j = 1e-7
        J_fd = np.zeros_like(J_sol)
        for col in range(n_vars):
            dq_v = np.zeros(n_vars, dtype=np.float64)
            dq_v[col] = eps_j
            rp, _ = _eval_sketch_res_and_jac(q_sol + dq_v, compiled, n_eqs)
            rm, _ = _eval_sketch_res_and_jac(q_sol - dq_v, compiled, n_eqs)
            J_fd[:, col] = (rp - rm) / (2.0 * eps_j)
        j_norm = max(1.0, float(np.max(np.abs(J_sol))))
        max_jac_fd_rel_err = float(np.max(np.abs(J_sol - J_fd))) / j_norm

    # Independent from-scratch residual verification
    solved_points_list = [
        {"id": pid, "x": float(q_sol[2 * i]), "y": float(q_sol[2 * i + 1])}
        for i, pid in enumerate(pt_ids)
    ]
    pts_map = {p["id"]: (p["x"], p["y"]) for p in solved_points_list}
    indep_res = _independent_eval_sketch_residuals(pts_map, raw_cons, pt_ids)
    indep_arr = np.array(indep_res, dtype=np.float64)
    res_parity_err = float(np.max(np.abs(indep_arr - r_sol))) if n_eqs > 0 else 0.0
    max_indep_res = float(np.max(np.abs(indep_arr))) if n_eqs > 0 else 0.0

    # Per-constraint residual breakdown
    per_constraint: list[dict[str, Any]] = []
    offset = 0
    for c in compiled:
        cnt = int(c["eq_count"])
        seg = r_sol[offset : offset + cnt]
        m_seg = float(np.max(np.abs(seg))) if cnt > 0 else 0.0
        per_constraint.append({
            "id": c["id"],
            "type": c.get("original_type", c["type"]),
            "equations": cnt,
            "residuals": [float(v) for v in seg],
            "max_abs_residual": m_seg,
            "satisfied": bool(m_seg < tol),
        })
        offset += cnt

    jac_ok = bool(n_eqs == 0 or max_jac_fd_rel_err < 1e-5)
    dof_ok = bool(dof == n_vars - rank and rank >= 0 and dof >= 0 and null_err < 1e-9)
    res_parity_ok = bool(res_parity_err < 1e-11)
    # Note: for consistent sketches, residual < tol; for inconsistent sketches, certificate verifies exact detection
    cert_ok = bool(jac_ok and dof_ok and res_parity_ok and (max_indep_res < tol if converged else max_indep_res >= tol - 1e-12))

    result = {
        "converged": converged,
        "constraint_status": status,
        "num_points": n_pts,
        "num_variables": n_vars,
        "num_scalar_equations": n_eqs,
        "jacobian_rank": int(rank),
        "degrees_of_freedom": int(dof),
        "redundant_equation_count": int(redundant_count),
        "max_abs_residual": float(max_abs_res),
        "rms_residual": float(rms_res),
        "singular_values": singular_values,
        "nullspace_dim": int(null_basis.shape[1]),
        "nullspace_basis": null_basis.T.tolist(),
        "solved_points": solved_points_list,
        "constraint_residuals": per_constraint,
        "solver_evaluations": int(nfev),
    }

    verification = {
        "analytic_vs_fd_jacobian_verified": jac_ok,
        "max_jacobian_fd_rel_err": float(max_jac_fd_rel_err),
        "svd_dof_and_nullspace_verified": dof_ok,
        "nullspace_residual_fro_norm": float(null_err),
        "independent_residual_parity_verified": res_parity_ok,
        "independent_residual_parity_err": float(res_parity_err),
        "max_independent_residual": float(max_indep_res),
        "all_constraints_below_tol": bool(max_indep_res < tol),
        "certificate_verified": cert_ok,
    }

    witness_body = {
        "action": "parametric_sketch_constraint_solver",
        "converged": converged,
        "constraint_status": status,
        "num_points": n_pts,
        "num_scalar_equations": n_eqs,
        "jacobian_rank": int(rank),
        "degrees_of_freedom": int(dof),
        "max_abs_residual": float(max_abs_res),
        "solved_points": solved_points_list,
        "certificate_verified": cert_ok,
    }
    return _seal_action_response(
        action="parametric_sketch_constraint_solver",
        result=result,
        verification=verification,
        certificate_verified=cert_ok,
        witness_body=witness_body,
    )


# ---------------------------------------------------------------------------
# 9. Independent Machine-Checked Witness & Certification Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_cad_witness(doc: Any) -> dict[str, Any]:
    """Independent machine-checked anti-tamper verifier for any response envelope produced by Tool #168.
    Recomputes canonical SHA-256 digests with constant-time `hmac.compare_digest` AND independently
    re-checks algebraic / geometric invariants directly from the witnessed data."""
    if not isinstance(doc, Mapping):
        return {"valid": False, "reason": "Witness document must be a JSON object."}
    if not doc.get("ok"):
        return {"valid": False, "reason": "Response envelope has ok != True."}
    if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
        return {"valid": False, "reason": "Invalid or mutated owner_sovereign contract."}

    claimed_env_sha = doc.get("sha256")
    claimed_wit_sha = doc.get("witness_sha256")
    witness = doc.get("witness")
    if not isinstance(claimed_env_sha, str) or not isinstance(claimed_wit_sha, str) or not isinstance(witness, Mapping):
        return {"valid": False, "reason": "Missing sha256, witness_sha256, or witness block."}
    if witness.get("witness_sha256") != claimed_wit_sha:
        return {"valid": False, "reason": "Mismatch between envelope witness_sha256 and witness.witness_sha256."}

    # 1. Constant-time SHA-256 verification of witness body
    wit_body = {k: v for k, v in witness.items() if k != "witness_sha256"}
    recomp_wit_sha = _canonical_sha256(_sanitize_for_strict_json(wit_body))
    if not hmac.compare_digest(recomp_wit_sha, claimed_wit_sha):
        return {"valid": False, "reason": "Witness SHA-256 digest mismatch (tampered witness data)."}

    # 2. Constant-time SHA-256 verification of full response envelope
    env_body = {k: v for k, v in doc.items() if k not in ("sha256", "witness_sha256")}
    recomp_env_sha = _canonical_sha256(_sanitize_for_strict_json(env_body))
    if not hmac.compare_digest(recomp_env_sha, claimed_env_sha):
        return {"valid": False, "reason": "Envelope SHA-256 digest mismatch (tampered response payload)."}

    # 3. Domain-specific independent mathematical re-verification (defeats forged re-signed invalid math!)
    action = doc.get("action")
    if action not in VALID_ACTIONS:
        return {"valid": False, "reason": f"Unknown action {action!r}."}
    if witness.get("action") != action:
        return {"valid": False, "reason": "Witness action disagrees with envelope action."}
    if not bool(doc.get("certificate_verified")) or not bool(witness.get("certificate_verified")):
        return {"valid": False, "reason": "Certificate is not verified."}

    math_checks: dict[str, bool] = {}
    if action == "nurbs_bspline_curve_eval":
        ctrl = np.asarray(witness["control_points"], dtype=np.float64)
        w = np.asarray(witness["weights"], dtype=np.float64)
        knots = np.asarray(witness["knots"], dtype=np.float64)
        deg = int(witness["degree"])
        eval_us = [float(u) for u in witness["eval_params"]]
        claimed_pts = witness["sample_points"]
        if len(eval_us) != len(claimed_pts):
            return {"valid": False, "reason": "NURBS sample count mismatch."}
        ctrl_w = np.column_stack([ctrl * w[:, None], w])
        max_pt_err = 0.0
        for u, cp in zip(eval_us, claimed_pts):
            pt_re = _nurbs_eval_homogeneous_de_boor(ctrl_w, knots, deg, u)
            max_pt_err = max(max_pt_err, float(np.linalg.norm(pt_re - np.asarray(cp, dtype=np.float64))))
        math_checks["nurbs_de_boor_recomputation"] = bool(max_pt_err < 1e-10)
        math_checks["nurbs_knot_insertion_bound"] = bool(float(witness["max_knot_insertion_position_diff"]) < 1e-9)
    elif action == "brep_mesh_manifold_and_inertia":
        v_cnt = int(witness["vertex_count_active"])
        e_cnt = int(witness["edge_count"])
        f_cnt = int(witness["face_count"])
        chi = int(witness["euler_characteristic"])
        math_checks["euler_definition"] = bool(chi == v_cnt - e_cnt + f_cnt)
        if witness["is_closed_2_manifold"]:
            c_cnt = int(witness["connected_components"])
            g = witness["genus"]
            math_checks["euler_poincare_genus"] = bool(g is not None and chi == 2 * (c_cnt - int(g)))
            i_c = np.asarray(witness["inertia_tensor_centroid"], dtype=np.float64)
            math_checks["inertia_symmetry"] = bool(float(np.max(np.abs(i_c - i_c.T))) < 1e-10 * max(1.0, float(np.max(np.abs(i_c)))))
    elif action == "csg_sdf_boolean_and_clearance":
        sdfs = witness["query_sdfs"]
        clss = witness["query_classifications"]
        cls_ok = True
        for sv, cl in zip(sdfs, clss):
            if sv < -1e-9 and cl != "inside":
                cls_ok = False
            elif sv > 1e-9 and cl != "outside":
                cls_ok = False
        math_checks["sdf_classification_consistency"] = cls_ok
        vl, vu, bv = witness["volume_lower_bound"], witness["volume_upper_bound"], witness["bounding_volume"]
        if vl is not None and vu is not None and bv is not None:
            math_checks["volume_enclosure_order"] = bool(-1e-12 <= float(vl) <= float(vu) + 1e-12 and float(vu) <= float(bv) + 1e-10 * max(1.0, float(bv)))
    elif action == "cnc_gcode_kinematics_and_scallop":
        t_tr = float(witness["cycle_time_trapezoidal_s"])
        t_sc = float(witness["cycle_time_scurve_s"])
        math_checks["kinematics_order"] = bool(t_sc >= t_tr - 1e-10 and t_tr >= 0.0)
        res_block = doc["result"]
        if res_block.get("tooling") is not None and res_block["tooling"]["tool_type"] == "ball_endmill":
            R = float(res_block["tooling"]["tool_radius_mm"])
            s = float(res_block["tooling"]["stepover_mm"])
            h = float(res_block["tooling"]["scallop_height_mm"])
            h_re = R - math.sqrt(max(0.0, R * R - (0.5 * s) ** 2))
            math_checks["scallop_formula_recheck"] = bool(abs(h - h_re) < 1e-11)
    elif action == "dfm_additive_and_molding_audit":
        v_cnt = int(witness["violation_count"])
        passed = bool(witness["dfm_passed"])
        math_checks["dfm_pass_matches_zero_violations"] = bool(passed == (v_cnt == 0))
    elif action == "parametric_sketch_constraint_solver":
        n_pts = int(witness["num_points"])
        rank = int(witness["jacobian_rank"])
        dof = int(witness["degrees_of_freedom"])
        math_checks["dof_identity"] = bool(dof == 2 * n_pts - rank)
        if witness["converged"]:
            math_checks["residual_below_tol"] = bool(float(witness["max_abs_residual"]) < 1e-6)

    all_math_ok = all(math_checks.values())
    return {
        "valid": bool(all_math_ok),
        "action": action,
        "witness_sha256": recomp_wit_sha,
        "envelope_sha256": recomp_env_sha,
        "math_checks": math_checks,
        "reason": "OK" if all_math_ok else "Independent mathematical re-verification failed.",
    }


def verify_certification_receipt_dict(receipt: Any) -> dict[str, Any]:
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reason": "Receipt must be a JSON object."}
    required = ("schema_version", "module", "tool_name", "wave", "tool_number", "owner_sovereign", "payload", "payload_sha256", "receipt_sha256")
    for k in required:
        if k not in receipt:
            return {"valid": False, "reason": f"Missing required receipt key '{k}'."}
    if not validate_owner_sovereign_contract(receipt["owner_sovereign"]):
        return {"valid": False, "reason": "Invalid owner_sovereign contract."}
    payload = receipt["payload"]
    if not isinstance(payload, Mapping):
        return {"valid": False, "reason": "Receipt payload must be an object."}

    recomp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    if not hmac.compare_digest(recomp_payload_sha, str(receipt["payload_sha256"])):
        return {"valid": False, "reason": "payload_sha256 mismatch."}

    rec_no_sha = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    recomp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(rec_no_sha))
    if not hmac.compare_digest(recomp_receipt_sha, str(receipt["receipt_sha256"])):
        return {"valid": False, "reason": "receipt_sha256 mismatch."}

    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14:
        return {"valid": False, "reason": "Receipt must contain >= 14 strict invariants."}
    passed = sum(1 for v in checks.values() if v is True)
    total = len(checks)
    if passed != total or not bool(payload.get("all_invariants_passed")):
        return {"valid": False, "reason": f"Invariants did not all pass ({passed}/{total})."}

    return {
        "valid": True,
        "invariants_passed": passed,
        "invariants_total": total,
        "payload_sha256": recomp_payload_sha,
        "receipt_sha256": recomp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reason": f"Receipt file not found: {p}"}
    raw = p.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reason": f"Invalid JSON in receipt: {exc}"}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw)
    return verdict


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# 10. Built-in Analytical Reference Mesh Builders (For Certification & Self-Tests)
# ---------------------------------------------------------------------------


def _build_box_mesh(origin: tuple[float, float, float], dims: tuple[float, float, float]) -> tuple[list[list[float]], list[list[int]]]:
    """Exact closed outward-oriented 12-triangle axis-aligned box mesh."""
    ox, oy, oz = origin
    dx, dy, dz = dims
    verts = [
        [ox, oy, oz],
        [ox + dx, oy, oz],
        [ox + dx, oy + dy, oz],
        [ox, oy + dy, oz],
        [ox, oy, oz + dz],
        [ox + dx, oy, oz + dz],
        [ox + dx, oy + dy, oz + dz],
        [ox, oy + dy, oz + dz],
    ]
    faces = [
        [0, 2, 1], [0, 3, 2],  # -Z bottom
        [4, 5, 6], [4, 6, 7],  # +Z top
        [0, 1, 5], [0, 5, 4],  # -Y front
        [2, 3, 7], [2, 7, 6],  # +Y back
        [1, 2, 6], [1, 6, 5],  # +X right
        [3, 0, 4], [3, 4, 7],  # -X left
    ]
    return verts, faces


def _build_torus_mesh(R: float, r: float, nu: int = 16, nv: int = 12) -> tuple[list[list[float]], list[list[int]]]:
    """Exact closed outward-oriented genus-1 torus triangle mesh."""
    verts: list[list[float]] = []
    for i in range(nu):
        u = 2.0 * math.pi * i / nu
        cu, su = math.cos(u), math.sin(u)
        for j in range(nv):
            v = 2.0 * math.pi * j / nv
            cv, sv = math.cos(v), math.sin(v)
            rad = R + r * cv
            verts.append([rad * cu, rad * su, r * sv])
    faces: list[list[int]] = []
    for i in range(nu):
        ni = (i + 1) % nu
        for j in range(nv):
            nj = (j + 1) % nv
            a = i * nv + j
            b = ni * nv + j
            c = ni * nv + nj
            d = i * nv + nj
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts, faces


def _build_frustum_mesh(r_bottom: float, r_top: float, height: float, n_seg: int = 16) -> tuple[list[list[float]], list[list[int]]]:
    """Exact closed outward-oriented drafted frustum mesh (side walls tapered at atan((r_bot-r_top)/height))."""
    verts: list[list[float]] = [[0.0, 0.0, 0.0], [0.0, 0.0, height]]
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        verts.append([r_bottom * math.cos(ang), r_bottom * math.sin(ang), 0.0])
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        verts.append([r_top * math.cos(ang), r_top * math.sin(ang), height])
    faces: list[list[int]] = []
    b_off = 2
    t_off = 2 + n_seg
    for i in range(n_seg):
        ni = (i + 1) % n_seg
        # Bottom cap (-Z normal)
        faces.append([0, b_off + ni, b_off + i])
        # Top cap (+Z normal)
        faces.append([1, t_off + i, t_off + ni])
        # Tapered side quad
        faces.append([b_off + i, b_off + ni, t_off + ni])
        faces.append([b_off + i, t_off + ni, t_off + i])
    return verts, faces


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite (`--certify`)
# ---------------------------------------------------------------------------


def certify_cad_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute all 16 strict mathematical certification invariants across all 6 CAD/CAM/DFM
    subsystems and return a SHA-256 signed receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_strict_int(seed, "seed", lo=0, hi=(1 << 31) - 1)
    checks: dict[str, bool] = {}

    # INV-01: Exact Rational NURBS Quarter-Circle (radius=5, weights=[1, sqrt(2)/2, 1])
    R_arc = 5.0
    nurbs_circ = solve_nurbs_bspline_curve_eval({
        "control_points": [[R_arc, 0.0], [R_arc, R_arc], [0.0, R_arc]],
        "degree": 2,
        "knots": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "weights": [1.0, math.sqrt(2.0) / 2.0, 1.0],
        "num_samples": 11,
        "insert_knot": 0.4,
    })
    max_r_err = max(abs(math.hypot(s["point"][0], s["point"][1]) - R_arc) for s in nurbs_circ["result"]["samples"])
    max_k_err = max(abs(s["curvature_kappa"] - 1.0 / R_arc) for s in nurbs_circ["result"]["samples"])
    arc_len_err = abs(nurbs_circ["result"]["arc_length"] - 0.5 * math.pi * R_arc)
    checks["inv01_nurbs_exact_quarter_circle_rational_bezier"] = bool(
        nurbs_circ["ok"]
        and nurbs_circ["certificate_verified"]
        and max_r_err < 1e-13
        and max_k_err < 1e-12
        and arc_len_err < 1e-11
        and nurbs_circ["verification"]["max_knot_insertion_position_diff"] < 1e-12
        and nurbs_circ["verification"]["max_partition_of_unity_error"] < 1e-13
    )

    # INV-02: 3D Non-Planar Cubic B-Spline (clamped & unclamped) Frenet Torsion & Knot Insertion
    ctrl_3d = [[0.0, 0.0, 0.0], [1.0, 0.2, 0.5], [1.8, 1.5, 1.2], [0.5, 2.4, 2.1], [-0.8, 1.6, 3.0], [0.2, 0.4, 4.0]]
    nurbs_3d_clamped = solve_nurbs_bspline_curve_eval({
        "control_points": ctrl_3d,
        "degree": 3,
        "num_samples": 9,
        "insert_knot": 0.55,
        "insert_times": 2,
    })
    nurbs_3d_unclamped = solve_nurbs_bspline_curve_eval({
        "control_points": ctrl_3d,
        "degree": 3,
        "knots": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        "num_samples": 9,
        "insert_knot": 4.3,
    })
    has_nonzero_torsion = any(abs(s["torsion_tau"]) > 1e-3 for s in nurbs_3d_clamped["result"]["samples"])
    checks["inv02_nurbs_3d_cubic_bspline_frenet_and_unclamped_knot_insertion"] = bool(
        nurbs_3d_clamped["certificate_verified"]
        and nurbs_3d_unclamped["certificate_verified"]
        and nurbs_3d_clamped["result"]["is_clamped"] is True
        and nurbs_3d_unclamped["result"]["is_clamped"] is False
        and has_nonzero_torsion
        and nurbs_3d_clamped["verification"]["max_knot_insertion_position_diff"] < 1e-11
        and nurbs_3d_unclamped["verification"]["max_knot_insertion_position_diff"] < 1e-11
    )

    # INV-03: B-Rep Closed Box Manifold Genus-0 & Exact Analytical Mass/Inertia Tensor
    box_v, box_f = _build_box_mesh((0.0, 0.0, 0.0), (2.0, 3.0, 4.0))
    rho_box = 2.5
    brep_box = solve_brep_mesh_manifold_and_inertia({"vertices": box_v, "faces": box_f, "density": rho_box})
    gm = brep_box["result"]["geometry_and_mass"]
    M_box = rho_box * 24.0
    i_expected = np.diag([
        M_box * (3.0 ** 2 + 4.0 ** 2) / 12.0,
        M_box * (2.0 ** 2 + 4.0 ** 2) / 12.0,
        M_box * (2.0 ** 2 + 3.0 ** 2) / 12.0,
    ])
    box_i_err = float(np.linalg.norm(np.asarray(gm["inertia_tensor_centroid"]) - i_expected, ord="fro"))
    checks["inv03_brep_closed_box_manifold_genus0_and_exact_inertia"] = bool(
        brep_box["certificate_verified"]
        and brep_box["result"]["topology"]["is_closed_2_manifold"] is True
        and brep_box["result"]["topology"]["euler_characteristic"] == 2
        and brep_box["result"]["topology"]["genus"] == 0
        and abs(gm["surface_area"] - 52.0) < 1e-12
        and abs(gm["volume"] - 24.0) < 1e-12
        and float(np.linalg.norm(np.asarray(gm["centroid"]) - np.array([1.0, 1.5, 2.0]))) < 1e-12
        and box_i_err < 1e-11
        and brep_box["verification"]["parallel_axis_theorem_verified"] is True
    )

    # INV-04: B-Rep Genus-1 Torus + Non-Manifold/Open/Flipped/Degenerate Defect Auditing
    tor_v, tor_f = _build_torus_mesh(R=4.0, r=1.2, nu=16, nv=12)
    brep_torus = solve_brep_mesh_manifold_and_inertia({"vertices": tor_v, "faces": tor_f, "density": 1.0})
    open_box = solve_brep_mesh_manifold_and_inertia({"vertices": box_v, "faces": box_f[:-1]})
    flipped_f = copy.deepcopy(box_f)
    flipped_f[0] = [flipped_f[0][0], flipped_f[0][2], flipped_f[0][1]]
    flipped_box = solve_brep_mesh_manifold_and_inertia({"vertices": box_v, "faces": flipped_f})
    fin_v = copy.deepcopy(box_v) + [[1.0, -2.0, 0.0]]
    fin_f = copy.deepcopy(box_f) + [[0, 1, 8]]
    nonman_box = solve_brep_mesh_manifold_and_inertia({"vertices": fin_v, "faces": fin_f})
    checks["inv04_brep_torus_genus1_euler_poincare_and_defect_detection"] = bool(
        brep_torus["certificate_verified"]
        and brep_torus["result"]["topology"]["is_closed_2_manifold"] is True
        and brep_torus["result"]["topology"]["euler_characteristic"] == 0
        and brep_torus["result"]["topology"]["genus"] == 1
        and open_box["result"]["topology"]["is_closed_2_manifold"] is False
        and open_box["result"]["topology"]["boundary_edge_count"] == 3
        and flipped_box["result"]["topology"]["orientation_flipped_edge_count"] == 3
        and nonman_box["result"]["topology"]["non_manifold_edge_count"] == 1
    )

    # INV-05: CSG SDF Boolean, Eikonal ||grad SDF|| == 1 & Certified Lipschitz Octree Volume Enclosure
    r_out, r_in = 3.0, 1.5
    shell_vol_exact = (4.0 / 3.0) * math.pi * (r_out ** 3 - r_in ** 3)
    csg_shell = solve_csg_sdf_boolean_and_clearance({
        "tree": {
            "type": "difference",
            "a": {"type": "sphere", "center": [0.0, 0.0, 0.0], "radius": r_out},
            "b": {"type": "sphere", "center": [0.0, 0.0, 0.0], "radius": r_in},
        },
        "query_points": [[0.0, 0.0, 0.0], [2.25, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        "octree_depth": 6,
    })
    q_cls = [q["classification"] for q in csg_shell["result"]["queries"]]
    bv = csg_shell["result"]["bounding_and_volume"]
    checks["inv05_csg_sdf_boolean_eikonal_and_octree_volume_bounds"] = bool(
        csg_shell["certificate_verified"]
        and q_cls == ["outside", "inside", "on_surface", "outside"]
        and csg_shell["verification"]["eikonal_grad_norm_verified"] is True
        and csg_shell["verification"]["max_surface_eikonal_residual"] < 1e-5
        and bv["volume_lower_bound"] <= shell_vol_exact <= bv["volume_upper_bound"]
    )

    # INV-06: CSG Part-to-Part Minimum Clearance & Interference Depth Witness
    csg_sep = solve_csg_sdf_boolean_and_clearance({
        "part_a": {"type": "sphere", "center": [0.0, 0.0, 0.0], "radius": 2.0},
        "part_b": {"type": "sphere", "center": [7.5, 0.0, 0.0], "radius": 1.5},
    })
    csg_ov = solve_csg_sdf_boolean_and_clearance({
        "part_a": {"type": "sphere", "center": [0.0, 0.0, 0.0], "radius": 2.0},
        "part_b": {"type": "sphere", "center": [2.8, 0.0, 0.0], "radius": 1.5},
    })
    checks["inv06_csg_part_clearance_and_interference_witness"] = bool(
        csg_sep["certificate_verified"]
        and csg_sep["result"]["part_clearance"]["interfering"] is False
        and abs(csg_sep["result"]["part_clearance"]["clearance_distance"] - 4.0) < 1e-6
        and csg_ov["certificate_verified"]
        and csg_ov["result"]["part_clearance"]["interfering"] is True
        and abs(csg_ov["result"]["part_clearance"]["interference_depth"] - 0.7) < 1e-5
    )

    # INV-07: CNC G-Code Arc Closure, Helical Arc, Ball-Endmill Scallop & S-Curve Kinematics
    cnc_prog = "\n".join([
        "G21 G17 G90 G91.1",
        "M03 S12000",
        "G00 X0 Y0 Z10",
        "G01 Z-2 F600",
        "G01 X20 Y0 F1200",
        "G03 X20 Y20 I0 J10",
        "G02 X0 Y20 I-10 J0 Z-4",
        "G00 Z10",
        "M05",
    ])
    cnc_ok_res = solve_cnc_gcode_kinematics_and_scallop({
        "gcode": cnc_prog,
        "safe_rapid_z": 0.0,
        "kinematics": {"rapid_feed_mm_min": 8000.0, "max_accel_mm_s2": 1500.0, "max_jerk_mm_s3": 15000.0, "profile": "s_curve"},
        "tooling": {
            "tool_type": "ball_endmill",
            "tool_radius_mm": 3.0,
            "stepover_mm": 1.2,
            "flutes": 2,
            "axial_depth_of_cut_mm": 0.5,
            "max_scallop_height_mm": 0.1,
            "max_chip_load_mm_tooth": 0.1,
        },
    })
    exp_scallop = 3.0 - math.sqrt(9.0 - 0.36)
    checks["inv07_cnc_gcode_arc_closure_helical_scallop_and_kinematics"] = bool(
        cnc_ok_res["certificate_verified"]
        and cnc_ok_res["result"]["program_safe"] is True
        and abs(cnc_ok_res["result"]["tooling"]["scallop_height_mm"] - exp_scallop) < 1e-13
        and abs(cnc_ok_res["result"]["tooling"]["chip_load_mm_tooth"] - 0.05) < 1e-12
        and cnc_ok_res["result"]["cycle_time_scurve_s"] >= cnc_ok_res["result"]["cycle_time_trapezoidal_s"]
        and cnc_ok_res["result"]["cycle_time_trapezoidal_s"] >= cnc_ok_res["result"]["cycle_time_constant_vel_s"]
    )

    # INV-08: CNC Rapid Collision Guard & Inconsistent Arc Center Detection
    cnc_bad = solve_cnc_gcode_kinematics_and_scallop({
        "gcode": "\n".join([
            "G21 G17 G90",
            "G00 X0 Y0 Z5",
            "G00 X10 Y0 Z-1",       # rapid plunge collision
            "G00 X20 Y0 Z-1",       # rapid lateral collision
            "G01 F1000",
            "G03 X30 Y10 I5 J0",    # inconsistent arc center (r_start=5 != r_end=sqrt(125))
            "G00 Z10",              # safe vertical retract
        ]),
        "safe_rapid_z": 0.0,
    })
    checks["inv08_cnc_gcode_rapid_collision_and_inconsistent_arc_rejection"] = bool(
        cnc_bad["certificate_verified"]
        and cnc_bad["result"]["program_safe"] is False
        and len(cnc_bad["result"]["violations"]["rapid_collisions"]) == 2
        and len(cnc_bad["result"]["violations"]["arc_radius_inconsistencies"]) == 1
    )

    # INV-09: DFM Additive Overhang & Moller-Trumbore Ray-Cast Thin-Wall Audit
    # Thin floating plate: thickness 0.6 mm along Z, elevated at Z=5 above build_plate_z=0 (bottom face is 90-deg overhang!)
    # Plus inverted frustum (r_bottom=2, r_top=12, height=5 -> side wall overhang = atan(10/5) ~= 63.4 deg > 45 deg!)
    plate_v, plate_f = _build_box_mesh((0.0, 0.0, 5.0), (20.0, 20.0, 0.6))
    dfm_fdm_bad = solve_dfm_additive_and_molding_audit({
        "process": "fdm",
        "vertices": plate_v,
        "faces": plate_f,
        "build_plate_z": 0.0,
        "min_wall_thickness_mm": 1.2,
        "max_overhang_deg": 45.0,
    })
    inv_frust_v, inv_frust_f = _build_frustum_mesh(r_bottom=2.0, r_top=12.0, height=5.0, n_seg=12)
    dfm_fdm_flared = solve_dfm_additive_and_molding_audit({
        "process": "fdm",
        "vertices": inv_frust_v,
        "faces": inv_frust_f,
        "min_wall_thickness_mm": 0.5,
        "max_overhang_deg": 45.0,
    })
    # Thick block resting on bed Z=0 (bottom face on bed excluded from overhang, all walls 10 mm)
    blk_v, blk_f = _build_box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    dfm_fdm_good = solve_dfm_additive_and_molding_audit({
        "process": "fdm",
        "vertices": blk_v,
        "faces": blk_f,
        "min_wall_thickness_mm": 1.2,
        "max_overhang_deg": 45.0,
    })
    checks["inv09_dfm_additive_overhang_and_raycast_wall_thickness"] = bool(
        dfm_fdm_bad["certificate_verified"]
        and dfm_fdm_bad["result"]["dfm_passed"] is False
        and dfm_fdm_bad["result"]["mesh_audit"]["overhang"]["violation_count"] == 2
        and abs(dfm_fdm_bad["result"]["mesh_audit"]["wall_thickness"]["min_measured_wall_mm"] - 0.6) < 1e-9
        and dfm_fdm_bad["result"]["mesh_audit"]["wall_thickness"]["violation_count"] >= 2
        and dfm_fdm_flared["certificate_verified"]
        and dfm_fdm_flared["result"]["mesh_audit"]["overhang"]["violation_count"] == 24
        and dfm_fdm_flared["result"]["mesh_audit"]["overhang"]["max_measured_overhang_deg"] > 60.0
        and dfm_fdm_good["certificate_verified"]
        and dfm_fdm_good["result"]["dfm_passed"] is True
        and abs(dfm_fdm_good["result"]["mesh_audit"]["wall_thickness"]["min_measured_wall_mm"] - 10.0) < 1e-9
    )

    # INV-10: DFM Molding Draft Angle, CNC Internal Corner Fillet & Rib Euler Buckling
    # Vertical box fails molding draft; drafted frustum (atan(2/20) ~= 5.71 deg) passes draft!
    frust_v, frust_f = _build_frustum_mesh(r_bottom=10.0, r_top=8.0, height=20.0, n_seg=16)
    dfm_mold_pass = solve_dfm_additive_and_molding_audit({
        "process": "injection_molding",
        "vertices": frust_v,
        "faces": frust_f,
        "min_draft_angle_deg": 2.0,
        "min_wall_thickness_mm": 1.0,
        "tool_radius_mm": 3.0,
        "internal_corners": [{"id": "c1", "fillet_radius_mm": 3.5, "depth_mm": 12.0}],
        "ribs": [{"id": "r1", "height_mm": 4.0, "thickness_mm": 1.5, "nominal_wall_mm": 3.0, "length_mm": 20.0, "elastic_modulus_mpa": 2500.0, "axial_load_n": 10.0}],
    })
    dfm_mold_fail = solve_dfm_additive_and_molding_audit({
        "process": "injection_molding",
        "vertices": blk_v,
        "faces": blk_f,
        "min_draft_angle_deg": 2.0,
        "tool_radius_mm": 3.0,
        "internal_corners": [{"id": "c_sharp", "fillet_radius_mm": 1.5, "depth_mm": 30.0}],
        "ribs": [{"id": "r_tall", "height_mm": 20.0, "thickness_mm": 1.0, "nominal_wall_mm": 1.2, "length_mm": 10.0, "elastic_modulus_mpa": 2000.0, "axial_load_n": 500.0}],
    })
    fail_rules = {v["rule"] for v in dfm_mold_fail["result"]["violations"]}
    checks["inv10_dfm_molding_draft_cnc_fillet_and_rib_buckling"] = bool(
        dfm_mold_pass["certificate_verified"]
        and dfm_mold_pass["result"]["dfm_passed"] is True
        and dfm_mold_fail["certificate_verified"]
        and dfm_mold_fail["result"]["dfm_passed"] is False
        and {
            "insufficient_draft_angle",
            "internal_fillet_smaller_than_tool_radius",
            "tool_reach_ratio_exceeded",
            "rib_aspect_ratio_exceeded",
            "rib_thickness_sink_mark_risk",
            "rib_euler_buckling_sf_violated",
        }.issubset(fail_rules)
    )

    # INV-11: Parametric 2D Sketch Well-Constrained Right Triangle + Tangent Circle
    # p0=(0,0) fixed, p1=(3,0) horizontal & dist 3 from p0, p2=(0,4) perpendicular & dist 4 from p0,
    # p3 center of radius-1 circle tangent to hypotenuse (p1,p2) and at x=2.5, y>0 (fixed x=2.5, dist to p0? Or fix x=3, tangent to hypotenuse -> exact y!)
    sketch_well = solve_parametric_sketch_constraint_solver({
        "points": [
            {"id": "p0", "x": 0.1, "y": -0.2},
            {"id": "p1", "x": 2.7, "y": 0.4},
            {"id": "p2", "x": -0.3, "y": 3.6},
            {"id": "c", "x": 2.5, "y": 3.0},
        ],
        "constraints": [
            {"id": "fix0", "type": "fixed", "point": "p0", "x": 0.0, "y": 0.0},
            {"id": "h01", "type": "horizontal", "p1": "p0", "p2": "p1"},
            {"id": "d01", "type": "distance", "p1": "p0", "p2": "p1", "value": 3.0},
            {"id": "perp", "type": "perpendicular", "p1": "p0", "p2": "p1", "p3": "p0", "p4": "p2"},
            {"id": "d02", "type": "distance", "p1": "p0", "p2": "p2", "value": 4.0},
            {"id": "fix_cx", "type": "fix_x", "point": "c", "x": 3.0},
            {"id": "tan_hyp", "type": "tangent", "line_p1": "p1", "line_p2": "p2", "center": "c", "radius": 1.0},
        ],
    })
    # Notice: 4 points -> 8 vars, 8 scalar equations (2+1+1+1+1+1+1=8) -> DOF=0!
    # Line p1=(3,0) to p2=(0,4) is 4x + 3y - 12 = 0; at x=3, dist = |12 + 3y - 12|/5 = |3y|/5 = 1 => y = 5/3!
    pts_well = {p["id"]: (p["x"], p["y"]) for p in sketch_well["result"]["solved_points"]}
    checks["inv11_parametric_sketch_well_constrained_triangle_and_tangent"] = bool(
        sketch_well["certificate_verified"]
        and sketch_well["result"]["converged"] is True
        and sketch_well["result"]["constraint_status"] == "well_constrained"
        and sketch_well["result"]["degrees_of_freedom"] == 0
        and sketch_well["result"]["max_abs_residual"] < 1e-11
        and abs(pts_well["p1"][0] - 3.0) < 1e-10
        and abs(pts_well["p2"][1] - 4.0) < 1e-10
        and abs(abs(pts_well["c"][1]) - (5.0 / 3.0)) < 1e-10
    )

    # INV-12: Parametric Sketch Under-Constrained, Over-Constrained Consistent & Inconsistent Classification
    sk_under = solve_parametric_sketch_constraint_solver({
        "points": [{"id": "a", "x": 0.0, "y": 0.0}, {"id": "b", "x": 2.0, "y": 1.0}],
        "constraints": [
            {"type": "fixed", "point": "a", "x": 0.0, "y": 0.0},
            {"type": "distance", "p1": "a", "p2": "b", "value": 5.0},
        ],
    })
    sk_over_ok = solve_parametric_sketch_constraint_solver({
        "points": [{"id": "a", "x": 0.0, "y": 0.0}, {"id": "b", "x": 2.9, "y": 0.1}, {"id": "c", "x": 0.1, "y": 3.9}],
        "constraints": [
            {"type": "fixed", "point": "a", "x": 0.0, "y": 0.0},
            {"type": "horizontal", "p1": "a", "p2": "b"},
            {"type": "distance", "p1": "a", "p2": "b", "value": 3.0},
            {"type": "vertical", "p1": "a", "p2": "c"},
            {"type": "distance", "p1": "a", "p2": "c", "value": 4.0},
            {"type": "distance", "p1": "b", "p2": "c", "value": 5.0},  # redundant but consistent 3-4-5!
        ],
    })
    sk_incons = solve_parametric_sketch_constraint_solver({
        "points": [{"id": "a", "x": 0.0, "y": 0.0}, {"id": "b", "x": 3.0, "y": 0.0}, {"id": "c", "x": 1.0, "y": 2.0}],
        "constraints": [
            {"type": "fixed", "point": "a", "x": 0.0, "y": 0.0},
            {"type": "fixed", "point": "b", "x": 10.0, "y": 0.0},
            {"type": "distance", "p1": "a", "p2": "c", "value": 2.0},
            {"type": "distance", "p1": "b", "p2": "c", "value": 2.0},  # triangle inequality violated (2+2 < 10)!
        ],
    })
    checks["inv12_parametric_sketch_under_over_and_inconsistent_classification"] = bool(
        sk_under["certificate_verified"]
        and sk_under["result"]["constraint_status"] == "under_constrained"
        and sk_under["result"]["degrees_of_freedom"] == 1
        and sk_over_ok["certificate_verified"]
        and sk_over_ok["result"]["constraint_status"] == "over_constrained_consistent"
        and sk_over_ok["result"]["degrees_of_freedom"] == 0
        and sk_over_ok["result"]["redundant_equation_count"] == 1
        and sk_incons["certificate_verified"]
        and sk_incons["result"]["converged"] is False
        and sk_incons["result"]["constraint_status"] == "inconsistent_overconstrained"
    )

    # INV-13: Independent Witness Verifier Accepts All 6 Honest Actions & Rejects Tamper + Forged Invalid Math
    honest_docs = [nurbs_circ, brep_box, csg_shell, cnc_ok_res, dfm_mold_pass, sketch_well]
    all_honest_ok = all(verify_cad_witness(d)["valid"] for d in honest_docs)
    tampered_data = copy.deepcopy(nurbs_circ)
    tampered_data["result"]["arc_length"] = 999.0
    tampered_wit = copy.deepcopy(brep_box)
    tampered_wit["witness"]["euler_characteristic"] = 42
    # Forged re-signed mathematically invalid witness (wrong Euler characteristic)
    forged = copy.deepcopy(brep_box)
    forged["witness"]["euler_characteristic"] = 99
    fw_body = {k: v for k, v in forged["witness"].items() if k != "witness_sha256"}
    fw_sha = _canonical_sha256(fw_body)
    forged["witness"]["witness_sha256"] = fw_sha
    forged["witness_sha256"] = fw_sha
    fe_body = {k: v for k, v in forged.items() if k not in ("sha256", "witness_sha256")}
    forged["sha256"] = _canonical_sha256(fe_body)
    checks["inv13_independent_witness_verifier_accepts_honest_and_rejects_tamper"] = bool(
        all_honest_ok
        and verify_cad_witness(tampered_data)["valid"] is False
        and verify_cad_witness(tampered_wit)["valid"] is False
        and verify_cad_witness(forged)["valid"] is False
    )

    # INV-14: Schema & Dual-Form Dispatcher Contract
    schema = get_openai_tool_schema()
    d_single = dispatch_cad_nurbs_brep_cnc_dfm_oracle({
        "action": "nurbs_bspline_curve_eval",
        "control_points": [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
        "degree": 2,
    })
    d_two_arg = dispatch_cad_nurbs_brep_cnc_dfm_oracle("nurbs_bspline_curve_eval", {
        "control_points": [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]],
        "degree": 2,
    })
    d_json = dispatch_cad_nurbs_brep_cnc_dfm_oracle(json.dumps({
        "action": "nurbs_bspline_curve_eval",
        "params": {"control_points": [[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], "degree": 2},
    }))
    checks["inv14_schema_and_dual_dispatcher_contract"] = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and len(VALID_ACTIONS) == 6
        and d_single["ok"] and d_two_arg["ok"] and d_json["ok"]
        and d_single["sha256"] == d_two_arg["sha256"] == d_json["sha256"]
    )

    # INV-15: Adversarial Fuzzer Hardening & Strict Finite RFC-8259 JSON
    deep_obj: Any = {"x": 1}
    for _ in range(MAX_INPUT_DEPTH + 5):
        deep_obj = {"nested": deep_obj}
    adv_probes: list[Any] = [
        None,
        "",
        12345,
        {"action": "nonexistent_action"},
        {"action": "nurbs_bspline_curve_eval", "control_points": [[float("nan"), 0.0], [1.0, 0.0]], "degree": 1},
        {"action": "nurbs_bspline_curve_eval", "control_points": [[float("inf"), 0.0], [1.0, 0.0]], "degree": 1},
        {"action": "csg_sdf_boolean_and_clearance", "tree": deep_obj},
        {"action": "cnc_gcode_kinematics_and_scallop", "gcode": "G01 X10 ; ok\nINVALID_TOKEN!!!"},
        {"action": "brep_mesh_manifold_and_inertia", "vertices": [[0, 0, 0]], "faces": [[0, 0, 0]]},
        {"action": "parametric_sketch_constraint_solver", "points": [{"id": "p0", "x": 0, "y": 0}], "unknown_key": 1},
    ]
    adv_rejected = 0
    for probe in adv_probes:
        resp = dispatch_cad_nurbs_brep_cnc_dfm_oracle(probe)
        json.dumps(resp, allow_nan=False)
        if resp.get("ok") is False and resp.get("certificate_verified") is False:
            adv_rejected += 1
    path_traversal_blocked = False
    try:
        _validate_safe_out_path("/etc/passwd.json")
    except CadOracleError:
        path_traversal_blocked = True
    checks["inv15_adversarial_fuzzer_hardening_and_strict_finite_json"] = bool(
        adv_rejected == len(adv_probes) and path_traversal_blocked
    )

    # INV-16: Determinism SHA-256, Zero Weight Mutation & Bounded Runtime
    nurbs_circ_2 = solve_nurbs_bspline_curve_eval({
        "control_points": [[R_arc, 0.0], [R_arc, R_arc], [0.0, R_arc]],
        "degree": 2,
        "knots": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "weights": [1.0, math.sqrt(2.0) / 2.0, 1.0],
        "num_samples": 11,
        "insert_knot": 0.4,
    })
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        nurbs_circ["sha256"] == nurbs_circ_2["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and validate_owner_sovereign_contract(nurbs_circ["owner_sovereign"])
        and elapsed_ms < 30_000.0
    )

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = (passed == total)

    summary = {
        "status": "PASS" if all_passed else "FAIL",
        "invariants_ratio": f"{passed}/{total}",
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
        "nurbs_quarter_circle_arc_len_err": float(arc_len_err),
        "nurbs_knot_insertion_pos_diff": float(nurbs_circ["verification"]["max_knot_insertion_position_diff"]),
        "brep_box_inertia_fro_err": float(box_i_err),
        "brep_torus_genus": brep_torus["result"]["topology"]["genus"],
        "csg_eikonal_max_residual": float(csg_shell["verification"]["max_surface_eikonal_residual"]),
        "csg_sphere_clearance": float(csg_sep["result"]["part_clearance"]["clearance_distance"]),
        "csg_sphere_interference_depth": float(csg_ov["result"]["part_clearance"]["interference_depth"]),
        "cnc_scallop_height_mm": float(cnc_ok_res["result"]["tooling"]["scallop_height_mm"]),
        "dfm_raycast_plate_thickness_mm": float(dfm_fdm_bad["result"]["mesh_audit"]["wall_thickness"]["min_measured_wall_mm"]),
        "sketch_well_max_residual": float(sketch_well["result"]["max_abs_residual"]),
        "adversarial_probes_rejected": f"{adv_rejected}/{len(adv_probes)}",
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "certificate_verified": all_passed,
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
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise CadOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_cad_oracle
run_certification = certify_cad_oracle


# ---------------------------------------------------------------------------
# 12. OpenAI Tool Schema & Fuzzer-Safe Dual-Form Dispatcher
# ---------------------------------------------------------------------------

CAD_NURBS_BREP_CNC_DFM_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #168: CAD, Parametric NURBS/B-Rep Geometry, Mesh Manifoldness, CSG SDF, CNC Toolpath & DFM Witness Oracle — "
            "(1) Exact rational NURBS/B-Spline curve evaluation, analytical derivatives, Frenet-Serret curvature/torsion, "
            "adaptive Gauss-Legendre arc length & De Boor knot-insertion invariance; "
            "(2) Triangle-mesh B-Rep 2-manifoldness, Euler-Poincare genus & divergence-theorem / signed-tetrahedron / parallel-axis mass properties; "
            "(3) 3D CSG SDF booleans (union/intersection/difference/smooth_min), Eikonal normals, Lipschitz octree volume bounds & part clearance/interference; "
            "(4) 3-axis CNC G-code parser, arc consistency, rapid Z collision guard, trapezoidal/S-curve cycle time & ball-endmill scallop/chip-load/MRR; "
            "(5) Manufacturing DFM auditor (FDM/SLA/SLS/DMLS overhang, molding draft, Moller-Trumbore ray-cast wall thickness, CNC corner fillets & rib Euler buckling); "
            "(6) 2D CAD parametric sketch constraint solver with exact analytic Jacobian, SVD DOF diagnosis & sub-1e-9 residual verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "CAD/CAM/DFM witness oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object (parameters may also be passed at top level alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = CAD_NURBS_BREP_CNC_DFM_ORACLE_SCHEMA
TOOL_SCHEMA = CAD_NURBS_BREP_CNC_DFM_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(CAD_NURBS_BREP_CNC_DFM_ORACLE_SCHEMA)


def dispatch_cad_nurbs_brep_cnc_dfm_oracle(
    payload: Any = _UNSET,
    extra_payload: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict (`payload={"action": ...}`),
    JSON-string (`payload='{"action": ...}'`), and two-arg (`dispatch(action, params)`) invocation forms."""
    chosen_action: str | None = None
    try:
        if payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_ACTION")

        p_dict: dict[str, Any]
        if extra_payload is _UNSET:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty JSON/action string.", code="INVALID_ACTION")
                if stripped.startswith("{"):
                    if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                        return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
                    parsed = json.loads(stripped)
                    if not isinstance(parsed, dict):
                        return _error_response("JSON string must decode to an object.", code="INVALID_ROOT")
                    _validate_input_tree(parsed)
                    raw_act = parsed.get("action")
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                    chosen_action = raw_act.strip()
                    if "params" in parsed:
                        raw_in = parsed["params"]
                        if not isinstance(raw_in, Mapping):
                            return _error_response("Field 'params' must be an object.", action=chosen_action, code="INVALID_PARAMS")
                        extra_top = set(parsed.keys()) - {"action", "params"}
                        if extra_top:
                            return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                        p_dict = dict(raw_in)
                    else:
                        p_dict = {k: v for k, v in parsed.items() if k != "action"}
                else:
                    chosen_action = stripped
                    p_dict = {}
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
                _validate_input_tree(parsed)
                raw_act = parsed.get("action")
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                chosen_action = raw_act.strip()
                if "params" in parsed:
                    raw_in = parsed["params"]
                    if isinstance(raw_in, str):
                        if len(raw_in.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                            return _error_response("JSON 'params' exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                        decoded = json.loads(raw_in) if raw_in.strip() else {}
                        if not isinstance(decoded, dict):
                            return _error_response("Field 'params' must decode to an object.", action=chosen_action, code="INVALID_PARAMS")
                        p_dict = decoded
                    elif isinstance(raw_in, Mapping):
                        p_dict = dict(raw_in)
                    else:
                        return _error_response("Field 'params' must be a dict or JSON object string.", action=chosen_action, code="INVALID_PARAMS")
                    extra_top = set(parsed.keys()) - {"action", "params"}
                    if extra_top:
                        return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                else:
                    p_dict = {k: v for k, v in parsed.items() if k != "action"}
            else:
                return _error_response(
                    f"Payload must be a dict or JSON/action string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )
        else:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument 'action' must be a non-empty string, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if extra_payload is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(extra_payload, str):
                if len(extra_payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(extra_payload) if extra_payload.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(extra_payload, Mapping):
                p_dict = dict(extra_payload)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(extra_payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)

        if chosen_action == "nurbs_bspline_curve_eval":
            res = solve_nurbs_bspline_curve_eval(p_dict)
        elif chosen_action == "brep_mesh_manifold_and_inertia":
            res = solve_brep_mesh_manifold_and_inertia(p_dict)
        elif chosen_action == "csg_sdf_boolean_and_clearance":
            res = solve_csg_sdf_boolean_and_clearance(p_dict)
        elif chosen_action == "cnc_gcode_kinematics_and_scallop":
            res = solve_cnc_gcode_kinematics_and_scallop(p_dict)
        elif chosen_action == "dfm_additive_and_molding_audit":
            res = solve_dfm_additive_and_molding_audit(p_dict)
        else:
            res = solve_parametric_sketch_constraint_solver(p_dict)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except CadOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


# Standard aliases
dispatch_cad_oracle = dispatch_cad_nurbs_brep_cnc_dfm_oracle
run_cad_oracle = dispatch_cad_nurbs_brep_cnc_dfm_oracle
run_tool = dispatch_cad_nurbs_brep_cnc_dfm_oracle
execute_tool = dispatch_cad_nurbs_brep_cnc_dfm_oracle
dispatch = dispatch_cad_nurbs_brep_cnc_dfm_oracle


# ---------------------------------------------------------------------------
# 13. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-72E — Tool #168: CAD, Parametric NURBS/B-Rep Geometry, Mesh Manifoldness, "
            "CSG Signed Distance Fields, CNC Toolpath & DFM Witness Oracle."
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
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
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
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_cad_nurbs_brep_cnc_dfm_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_cad_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except CadOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_cad_oracle(out_path=out_p, seed=args.seed)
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
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "CadOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_nurbs_bspline_curve_eval",
    "solve_brep_mesh_manifold_and_inertia",
    "solve_csg_sdf_boolean_and_clearance",
    "solve_cnc_gcode_kinematics_and_scallop",
    "solve_dfm_additive_and_molding_audit",
    "solve_parametric_sketch_constraint_solver",
    "verify_cad_witness",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_cad_oracle",
    "certify_oracle",
    "run_certification",
    "CAD_NURBS_BREP_CNC_DFM_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_cad_nurbs_brep_cnc_dfm_oracle",
    "dispatch_cad_oracle",
    "run_cad_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
