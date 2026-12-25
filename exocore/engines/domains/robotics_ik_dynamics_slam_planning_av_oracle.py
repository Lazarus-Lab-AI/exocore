#!/usr/bin/env python3
"""Wave-75F — Tool #186: Robotics Inverse Kinematics, Euler-Lagrange Dynamics,
SE(2) Pose-Graph SLAM, Optimal Planning & Autonomous Vehicles Witness Oracle
(`robotics_ik_dynamics_slam_planning_av_oracle.py`).

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Robotics & Autonomous Vehicle Subsystems with Independent
Machine-Checked Physics/Geometry Witness Certificates:
  1. `manipulator_ik_and_manipulability`:
     - Exact Denavit-Hartenberg (Standard & Modified/Craig) forward kinematics on SE(3)
       supporting revolute & prismatic joints, base/tool transforms, and built-in presets
       (`puma560`, `ur5`, `planar_3r`, `planar_2r`, `scara_rrpr`) plus arbitrary custom DH tables.
     - Multi-start Active-Set Projected Levenberg-Marquardt / Damped-Least-Squares Inverse
       Kinematics (`IK`) for full 6-DOF SE(3), 3-DOF position, 3-DOF planar `(x, y, theta)`,
       and 2-DOF planar `(x, y)` targets with strict joint-limit compliance.
     - Exact geometric Jacobian `J(q)` (`6 x n`), Yoshikawa Manipulability Index
       `w = sqrt(det(J J^T))`, singular value spectrum, condition number & singularity
       proximity detection.
     - Independent witness verifying exact FK-of-IK pose residual
       (`||p(q*) - p_target|| < 1e-8`, `||log(R_target^T R(q*))|| < 1e-8`),
       central-difference Jacobian parity, joint-limit compliance, SO(3) orthogonality,
       and SVD-vs-determinant manipulability parity.

  2. `euler_lagrange_manipulator_dynamics`:
     - Exact analytical Euler-Lagrange manipulator equations
       `M(q) qdd + C(q, qd) qd + g(q) = tau` for `planar_2r`, `planar_3r`, and `spatial_3r`
       (3D anthropomorphic revolute) arms with exact analytical partial derivatives
       `dM/dq_k`, Christoffel symbols `Gamma_ijk`, Coriolis/centrifugal matrix `C(q, qd)`,
       gravity vector `g(q)`, inverse dynamics torques `tau`, and Cholesky forward dynamics
       `qdd = M(q)^{-1} (tau - C(q, qd) qd - g(q))`.
     - Independent witness verifying SPD mass matrix (`eig_min(M) > 0`), exact passivity
       skew-symmetry `||(M_dot - 2C) + (M_dot - 2C)^T||_F < 1e-10`, finite-difference
       derivative parity for `M_dot` and `g(q)`, forward/inverse dynamics closure,
       instantaneous mechanical power balance `dE/dt == qd^T tau`, AND exact zero-torque
       free-swing total mechanical energy conservation (`E(t) = 0.5 qd^T M qd + U(q) == const`)
       integrated via high-order DOP853.

  3. `pose_graph_slam_se2_gauss_newton`:
     - Exact 2D `SE(2)` Pose-Graph SLAM optimizer over poses `x_i = (p_x, p_y, theta_i)`
       with odometry & loop-closure relative-pose constraints and SPD `3x3` information
       matrices `Omega_ij`, plus exact gauge-fixing anchor elimination on the anchor node.
     - Builds exact analytical edge Jacobians `A_ij, B_ij` and solves sparse normal
       equations `(H_free + lambda D) dx_free = -b_free` via SciPy sparse LU/LM until
       `||dx|| < 1e-10` and `||b_free|| < 1e-9`.
     - Independent witness verifying strict monotonic chi-squared reduction
       (`chi2_after <= chi2_before`, strictly smaller whenever non-stationary),
       exact zero-gradient stationarity `||b_free|| < 1e-9`, anchor pose invariance,
       and analytical-vs-finite-difference edge Jacobian parity.

  4. `astar_and_minimum_snap_trajectory`:
     - Exact admissible A* 2D occupancy-grid (4- or 8-connected with optional anti-corner-
       cutting) and weighted-graph shortest-path planner, independently verified against
       exact Dijkstra (`cost_astar == cost_dijkstra`), zero obstacle collisions, and valid
       edge cost sum.
     - Exact normalized-time Minimum-Jerk (Quintic, degree 5, `C^2`/`C^4`) and Minimum-Snap
       (Septic, degree 7, `C^3`/`C^6`) piecewise polynomial trajectory generator across
       multi-waypoint corridors with peak velocity/acceleration/jerk bounds and time-scaling
       advisory.
     - Independent witness verifying exact boundary conditions & interior continuity
       residual `< 1e-11`, exact analytical KKT nullspace optimality `||P_ker(A)(Q c)|| < 1e-9`,
       and exact polynomial peak velocity/acceleration bounds.

  5. `autonomous_vehicle_bicycle_stanley_mpc`:
     - Exact kinematic & dynamic linear 2-DOF lateral bicycle model (`beta`, yaw rate,
       lateral acceleration, cornering stiffness `C_f, C_r`, understeer gradient `K_us`,
       characteristic/critical speed, eigenvalue lateral stability, steady-state Ackermann
       and dynamic turn radii).
     - Exact Pure-Pursuit (`kappa = 2*sin(alpha)/L_d`), Stanley
       (`delta = psi_e + atan(k*e_ct / (v + k_s))`), and receding-horizon discrete LQR/MPC
       closed-loop RK4 path-tracking simulation with crosstrack & heading error convergence.
     - Exact Mobileye RSS (Responsibility-Sensitive Safety) longitudinal minimum safe
       braking distance with analytical worst-case stopping kinematic gap witness.
     - Independent witness verifying exact yaw-rate gain `r_ss/delta == v_x / (L + K_us v_x^2)`,
       steady-state equilibrium & Ackermann radius, control law exactness, closed-loop
       crosstrack error convergence, and exact RSS safe braking distance closure.

  6. `hand_eye_ax_xb_calibration`:
     - Exact sensor extrinsic Hand-Eye Calibration (`A_i X = X B_i` on `SE(3)`) from
       `>= 3` non-parallel rigid-motion pairs (or eye-in-hand absolute pose sequences)
       via Kronecker-SVD, Park-Martin Lie-algebra `so(3)` SVD, and Tsai-Lenz modified
       Rodrigues solvers plus exact SVD least-squares translation solve
       `(R_{A_i} - I) t_X = R_X t_{B_i} - t_{A_i}`.
     - Independent witness verifying `SE(3)` orthogonality (`||R_X^T R_X - I||_F < 1e-12`,
       `|det(R_X) - 1| < 1e-12`), full matrix residual `max_i ||A_i X - X B_i||_F < 1e-10`,
       normal-equation translation optimality, and cross-method rotational agreement.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "robotics_ik_dynamics_slam_planning_av_oracle"`
  - `TOOL_NUMBER = 186`, `WAVE_TAG = "Wave-75F"`
  - `get_openai_tool_schema()`
  - `dispatch_robotics_ik_slam_planning_av_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_robotics_ik_slam_planning_av_oracle(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import cho_factor, cho_solve, solve_discrete_are
from scipy.sparse import csc_matrix, diags, eye as sp_eye
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Constants & Security Guards
# ---------------------------------------------------------------------------

TOOL_NAME = "robotics_ik_dynamics_slam_planning_av_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-75F"
TOOL_NUMBER = 186
SCHEMA_VERSION = "exocore.robotics_ik_dynamics_slam_planning_av_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.robotics_ik_dynamics_slam_planning_av_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "robotics_ik_dynamics_slam_planning_av_cert.json"
DEFAULT_SEED = 202675186

VALID_ACTIONS: tuple[str, ...] = (
    "manipulator_ik_and_manipulability",
    "euler_lagrange_manipulator_dynamics",
    "pose_graph_slam_se2_gauss_newton",
    "astar_and_minimum_snap_trajectory",
    "autonomous_vehicle_bicycle_stanley_mpc",
    "hand_eye_ax_xb_calibration",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 4_096
MAX_DOF = 12
MAX_IK_STARTS = 64
MAX_IK_ITERS = 300
MAX_SLAM_NODES = 300
MAX_SLAM_EDGES = 2_000
MAX_SLAM_ITERS = 150
MAX_GRID_DIM = 128
MAX_GRAPH_NODES = 1_000
MAX_TRAJ_WAYPOINTS = 40
MAX_SIM_STEPS = 4_000
MAX_HAND_EYE_PAIRS = 200

STANDARD_GRAVITY_MPS2 = 9.80665

_UNSET = object()


class RoboticsOracleError(ValueError):
    """Fail-closed domain & input validation error with structured code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Input Validation & Lie Group Primitives
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise RoboticsOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise RoboticsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise RoboticsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise RoboticsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise RoboticsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise RoboticsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise RoboticsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise RoboticsOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise RoboticsOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise RoboticsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise RoboticsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise RoboticsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return bool(val)


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise RoboticsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise RoboticsOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise RoboticsOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
    return iv


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise RoboticsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise RoboticsOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise RoboticsOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise RoboticsOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise RoboticsOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise RoboticsOracleError(
            f"Parameter '{name}' must be < {strictly_lt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise RoboticsOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise RoboticsOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _assert_float_vector(
    val: Any,
    name: str,
    *,
    length: int | None = None,
    min_len: int | None = None,
    max_len: int | None = None,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
) -> list[float]:
    if not isinstance(val, (list, tuple)):
        raise RoboticsOracleError(f"Parameter '{name}' must be a list of numbers.", code="INVALID_TYPE")
    n = len(val)
    if length is not None and n != length:
        raise RoboticsOracleError(f"Parameter '{name}' must have length {length}, got {n}.", code="INVALID_SHAPE")
    if min_len is not None and n < min_len:
        raise RoboticsOracleError(f"Parameter '{name}' must have length >= {min_len}, got {n}.", code="INVALID_SHAPE")
    if max_len is not None and n > max_len:
        raise RoboticsOracleError(f"Parameter '{name}' must have length <= {max_len}, got {n}.", code="INVALID_SHAPE")
    return [
        _assert_strict_float(item, f"{name}[{i}]", lo=lo, hi=hi, strictly_gt=strictly_gt)
        for i, item in enumerate(val)
    ]


def _assert_float_matrix(
    val: Any,
    name: str,
    rows: int,
    cols: int,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != rows:
        raise RoboticsOracleError(
            f"Parameter '{name}' must be a {rows}x{cols} matrix.",
            code="INVALID_SHAPE",
        )
    out = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        row = val[r]
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise RoboticsOracleError(
                f"Parameter '{name}[{r}]' must have length {cols}.",
                code="INVALID_SHAPE",
            )
        for c in range(cols):
            out[r, c] = _assert_strict_float(row[c], f"{name}[{r}][{c}]")
    return out


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise RoboticsOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise RoboticsOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise RoboticsOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise RoboticsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise RoboticsOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_for_strict_json(resp)
    _strict_dumps(clean)
    return clean


def _seal_action_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    checks: dict[str, bool],
    residuals: dict[str, float],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())
    if not all_passed:
        failed = [k for k, v in clean_checks.items() if not v]
        raise RoboticsOracleError(
            f"Independent physics/geometry witness verification failed for {action}: {failed}.",
            code="WITNESS_VERIFICATION_FAILED",
        )
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": True,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = {
        **seal_body,
        "certificate_verified": True,
        "sha256": cert_sha,
    }
    resp = {
        "ok": True,
        "certificate_verified": True,
        "verified": True,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "sha256": cert_sha,
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_for_strict_json(resp)
    _strict_dumps(clean)
    return clean


# --- Exact SO(3), SE(3) & SE(2) Lie Group Primitives ---


def _wrap_angle(theta: float) -> float:
    """Wrap angle exactly into (-pi, pi]."""
    w = math.atan2(math.sin(theta), math.cos(theta))
    return 0.0 if w == 0.0 else w


def _so3_hat(omega: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    return np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=np.float64,
    )


def _so3_vee(S: np.ndarray) -> np.ndarray:
    return np.array(
        [
            0.5 * (S[2, 1] - S[1, 2]),
            0.5 * (S[0, 2] - S[2, 0]),
            0.5 * (S[1, 0] - S[0, 1]),
        ],
        dtype=np.float64,
    )


def _so3_exp(omega: np.ndarray) -> np.ndarray:
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    K = _so3_hat(w)
    if theta < 1.0e-7:
        t2 = theta * theta
        a = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        b = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def _so3_log(R: np.ndarray) -> np.ndarray:
    """Exact SO(3) -> so(3) logarithm accurate across [0, pi] including small angles and pi."""
    R_mat = np.asarray(R, dtype=np.float64).reshape(3, 3)
    skew = 0.5 * (R_mat - R_mat.T)
    vee = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
    sin_theta = float(np.linalg.norm(vee))
    cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_mat)) - 1.0)))
    theta = math.atan2(sin_theta, cos_theta)

    if theta < 1.0e-7:
        t2 = theta * theta
        scale = 1.0 + t2 / 6.0 + 7.0 * (t2 * t2) / 360.0
        return scale * vee

    if math.pi - theta < 1.0e-4:
        # Near pi: symmetrizing kills sin(theta)*[u]_x identically, yielding exact u*u^T to 1e-16
        R_sym = 0.5 * (R_mat + R_mat.T)
        denom = max(1.0 - cos_theta, 1.0e-12)
        M = (R_sym - cos_theta * np.eye(3, dtype=np.float64)) / denom
        diag = np.maximum(np.diag(M), 0.0)
        idx = int(np.argmax(diag))
        col = M[:, idx].copy()
        nrm = float(np.linalg.norm(col))
        if nrm > 1.0e-12:
            axis = col / nrm
        else:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # Disambiguate sign against skew part when sin_theta > 0
        if sin_theta > 1.0e-12:
            if float(np.dot(axis, vee)) < 0.0:
                axis = -axis
        else:
            # Canonical deterministic sign at exact pi
            for comp in axis:
                if abs(comp) > 1.0e-9:
                    if comp < 0.0:
                        axis = -axis
                    break
        return theta * axis

    return (theta / sin_theta) * vee


def _project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64).reshape(3, 3))
    d = float(np.linalg.det(U @ Vt))
    S = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return U @ S @ Vt


def _se3_from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def _se3_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ t)
    return T_inv


def _rot_from_rpy_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _rpy_zyx_from_rot(R: np.ndarray) -> list[float]:
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) < 1.0e-12:
        roll = 0.0
        yaw = math.atan2(-float(R[0, 1]), float(R[1, 1]))
    else:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [roll, pitch, yaw]


def _validate_so3_matrix(R: np.ndarray, name: str, tol: float = 1.0e-6) -> np.ndarray:
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    det_val = float(np.linalg.det(R))
    if ortho_err > tol or abs(det_val - 1.0) > tol:
        raise RoboticsOracleError(
            f"Matrix '{name}' is not a valid SO(3) rotation (||R^T R - I||_F={ortho_err:.3e}, det={det_val:.6f}).",
            code="INVALID_SO3",
        )
    return R


def _validate_se3_matrix(T: np.ndarray, name: str, tol: float = 1.0e-6) -> np.ndarray:
    _validate_so3_matrix(T[:3, :3], f"{name}[:3,:3]", tol=tol)
    bot_err = float(np.linalg.norm(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))
    if bot_err > tol:
        raise RoboticsOracleError(
            f"Matrix '{name}' bottom row must be [0, 0, 0, 1] (err={bot_err:.3e}).",
            code="INVALID_SE3",
        )
    return T


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Manipulator DH Forward Kinematics, Multi-Start LM/DLS IK
#    & Yoshikawa Manipulability
# ---------------------------------------------------------------------------


_ROBOT_DH_PRESETS: dict[str, dict[str, Any]] = {
    "puma560": {
        "dh_convention": "standard",
        "default_pose_mode": "full_se3",
        "dh_table": [
            {"a": 0.0, "alpha": -math.pi / 2.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -2.79, "q_max": 2.79},
            {"a": 0.4318, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -3.14, "q_max": 3.14},
            {"a": 0.0203, "alpha": math.pi / 2.0, "d": 0.15005, "theta_offset": 0.0, "joint_type": "R", "q_min": -3.14, "q_max": 3.14},
            {"a": 0.0, "alpha": -math.pi / 2.0, "d": 0.4318, "theta_offset": 0.0, "joint_type": "R", "q_min": -3.14, "q_max": 3.14},
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -2.0, "q_max": 2.0},
            {"a": 0.0, "alpha": 0.0, "d": 0.05625, "theta_offset": 0.0, "joint_type": "R", "q_min": -3.14, "q_max": 3.14},
        ],
    },
    "ur5": {
        "dh_convention": "standard",
        "default_pose_mode": "full_se3",
        "dh_table": [
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.089159, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": -0.425, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": -0.39225, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": 0.0, "alpha": math.pi / 2.0, "d": 0.10915, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": 0.0, "alpha": -math.pi / 2.0, "d": 0.09465, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": 0.0, "alpha": 0.0, "d": 0.0823, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
        ],
    },
    "planar_3r": {
        "dh_convention": "standard",
        "default_pose_mode": "planar_xy_theta",
        "dh_table": [
            {"a": 0.5, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": 0.4, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": 0.3, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
        ],
    },
    "planar_2r": {
        "dh_convention": "standard",
        "default_pose_mode": "planar_xy",
        "dh_table": [
            {"a": 1.0, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
            {"a": 0.8, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
        ],
    },
    "scara_rrpr": {
        "dh_convention": "standard",
        "default_pose_mode": "position",
        "dh_table": [
            {"a": 0.45, "alpha": 0.0, "d": 0.30, "theta_offset": 0.0, "joint_type": "R", "q_min": -2.5, "q_max": 2.5},
            {"a": 0.35, "alpha": math.pi, "d": 0.0, "theta_offset": 0.0, "joint_type": "R", "q_min": -2.6, "q_max": 2.6},
            {"a": 0.0, "alpha": 0.0, "d": 0.0, "theta_offset": 0.0, "joint_type": "P", "q_min": 0.0, "q_max": 0.25},
            {"a": 0.0, "alpha": 0.0, "d": 0.05, "theta_offset": 0.0, "joint_type": "R", "q_min": -math.pi, "q_max": math.pi},
        ],
    },
}


def _dh_transform_standard(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _dh_transform_modified(a_prev: float, alpha_prev: float, d: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (T_link_pre_joint = Rx(alpha)*Tx(a), T_joint = Rz(theta)*Tz(d))."""
    ca, sa = math.cos(alpha_prev), math.sin(alpha_prev)
    ct, st = math.cos(theta), math.sin(theta)
    T_pre = np.array(
        [
            [1.0, 0.0, 0.0, a_prev],
            [0.0, ca, -sa, 0.0],
            [0.0, sa, ca, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T_jnt = np.array(
        [
            [ct, -st, 0.0, 0.0],
            [st, ct, 0.0, 0.0],
            [0.0, 0.0, 1.0, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_pre, T_jnt


def _dh_fk_and_jacobian(
    dh_table: Sequence[Mapping[str, Any]],
    q: np.ndarray,
    dh_convention: str,
    T_base: np.ndarray,
    T_tool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute exact SE(3) forward kinematics, frame list, and 6xn geometric Jacobian in base frame."""
    n = len(dh_table)
    T_cur = T_base.copy()
    joint_axes: list[np.ndarray] = []
    joint_origins: list[np.ndarray] = []
    joint_types: list[str] = []
    frames: list[np.ndarray] = [T_cur.copy()]

    for i in range(n):
        row = dh_table[i]
        jt = str(row["joint_type"])
        a = float(row["a"])
        alpha = float(row["alpha"])
        d_base = float(row["d"])
        th_off = float(row["theta_offset"])
        qi = float(q[i])
        theta = (qi + th_off) if jt == "R" else th_off
        d = (qi + d_base) if jt == "P" else d_base

        if dh_convention == "standard":
            joint_axes.append(T_cur[:3, 2].copy())
            joint_origins.append(T_cur[:3, 3].copy())
            joint_types.append(jt)
            T_cur = T_cur @ _dh_transform_standard(a, alpha, d, theta)
        else:
            T_pre, T_jnt = _dh_transform_modified(a, alpha, d, theta)
            T_mid = T_cur @ T_pre
            joint_axes.append(T_mid[:3, 2].copy())
            joint_origins.append(T_mid[:3, 3].copy())
            joint_types.append(jt)
            T_cur = T_mid @ T_jnt
        frames.append(T_cur.copy())

    T_ee = T_cur @ T_tool
    p_ee = T_ee[:3, 3]
    J = np.zeros((6, n), dtype=np.float64)
    for i in range(n):
        zi = joint_axes[i]
        oi = joint_origins[i]
        if joint_types[i] == "R":
            J[:3, i] = np.cross(zi, p_ee - oi)
            J[3:, i] = zi
        else:
            J[:3, i] = zi
            J[3:, i] = 0.0
    return T_ee, J, frames


def _dh_fd_jacobian(
    dh_table: Sequence[Mapping[str, Any]],
    q: np.ndarray,
    dh_convention: str,
    T_base: np.ndarray,
    T_tool: np.ndarray,
    eps: float = 1.0e-7,
) -> np.ndarray:
    """Independent central-difference 6xn geometric Jacobian for exact parity verification."""
    n = len(dh_table)
    J_fd = np.zeros((6, n), dtype=np.float64)
    for j in range(n):
        q_p = q.copy()
        q_m = q.copy()
        q_p[j] += eps
        q_m[j] -= eps
        Tp, _, _ = _dh_fk_and_jacobian(dh_table, q_p, dh_convention, T_base, T_tool)
        Tm, _, _ = _dh_fk_and_jacobian(dh_table, q_m, dh_convention, T_base, T_tool)
        J_fd[:3, j] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
        # Spatial angular velocity: R_p R_m^T = exp(2*eps*[omega_j]_x)
        dR = Tp[:3, :3] @ Tm[:3, :3].T
        J_fd[3:, j] = _so3_log(dR) / (2.0 * eps)
    return J_fd


def _task_error_and_jacobian(
    T_cur: np.ndarray,
    J6: np.ndarray,
    pose_mode: str,
    p_target: np.ndarray,
    R_target: np.ndarray | None,
    theta_target: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    if pose_mode == "full_se3":
        assert R_target is not None
        e_p = p_target - T_cur[:3, 3]
        e_r = _so3_log(R_target @ T_cur[:3, :3].T)
        return np.concatenate([e_p, e_r]), J6
    if pose_mode == "position":
        return p_target - T_cur[:3, 3], J6[:3, :]
    if pose_mode == "planar_xy":
        return p_target[:2] - T_cur[:2, 3], J6[:2, :]
    if pose_mode == "planar_xy_theta":
        assert theta_target is not None
        cur_th = math.atan2(float(T_cur[1, 0]), float(T_cur[0, 0]))
        e_th = _wrap_angle(theta_target - cur_th)
        err = np.array([p_target[0] - T_cur[0, 3], p_target[1] - T_cur[1, 3], e_th], dtype=np.float64)
        J_task = np.vstack([J6[0:2, :], J6[5:6, :]])
        return err, J_task
    raise RoboticsOracleError(f"Unsupported pose_mode: {pose_mode!r}.", code="INVALID_CHOICE")


def _compute_manipulability_metrics(
    J6: np.ndarray,
    J_task: np.ndarray,
    singularity_tol: float,
) -> dict[str, Any]:
    s_task = np.linalg.svd(J_task, compute_uv=False)
    m_task, n_dof = J_task.shape
    gram_task = J_task @ J_task.T
    det_task = float(np.linalg.det(gram_task))
    w_task_det = math.sqrt(max(det_task, 0.0)) if n_dof >= m_task else 0.0
    w_task = float(np.prod(s_task)) if len(s_task) == m_task and n_dof >= m_task else 0.0

    s_full = np.linalg.svd(J6, compute_uv=False)
    det_full = float(np.linalg.det(J6 @ J6.T))
    w_full = float(np.prod(s_full)) if len(s_full) == 6 and n_dof >= 6 else 0.0

    J_pos = J6[:3, :]
    s_pos = np.linalg.svd(J_pos, compute_uv=False)
    w_pos = float(np.prod(s_pos)) if len(s_pos) == 3 and n_dof >= 3 else 0.0

    s_max = float(s_task[0]) if len(s_task) > 0 else 0.0
    s_min = float(s_task[-1]) if len(s_task) == m_task else 0.0
    is_singular = bool(s_min < singularity_tol or s_max < 1.0e-15)
    rcond = (s_min / s_max) if s_max > 1.0e-15 else 0.0
    cond_num: float | None = (s_max / s_min) if (s_min > 1.0e-15 and s_max > 1.0e-15) else None

    return {
        "task_dim": m_task,
        "dof": n_dof,
        "yoshikawa_manipulability": w_task,
        "yoshikawa_manipulability_det": w_task_det,
        "full_6dof_manipulability": w_full,
        "translational_manipulability": w_pos,
        "det_JJt_task": det_task,
        "singular_values_task": s_task.tolist(),
        "singular_values_6dof": s_full.tolist(),
        "sigma_max": s_max,
        "sigma_min": s_min,
        "condition_number": cond_num,
        "reciprocal_condition_number": rcond,
        "singularity_tol": singularity_tol,
        "near_singular": is_singular,
        "ellipsoid_isotropy_index": rcond,
    }


def _solve_ik_single_start(
    dh_table: Sequence[Mapping[str, Any]],
    dh_convention: str,
    T_base: np.ndarray,
    T_tool: np.ndarray,
    pose_mode: str,
    p_target: np.ndarray,
    R_target: np.ndarray | None,
    theta_target: float | None,
    q0: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    max_iters: int,
    pos_tol: float,
    ori_tol: float,
) -> tuple[np.ndarray, float, float, float, int, bool]:
    """Active-set projected Levenberg-Marquardt / Damped-Least-Squares IK from one seed."""
    n = len(dh_table)
    q = np.clip(q0.astype(np.float64), q_min, q_max)
    lam = 1.0e-3
    T_cur, J6, _ = _dh_fk_and_jacobian(dh_table, q, dh_convention, T_base, T_tool)
    err, Jt = _task_error_and_jacobian(T_cur, J6, pose_mode, p_target, R_target, theta_target)
    cost = 0.5 * float(np.dot(err, err))

    def _check_tol(e_vec: np.ndarray) -> tuple[float, float, bool]:
        if pose_mode == "full_se3":
            pe = float(np.linalg.norm(e_vec[:3]))
            oe = float(np.linalg.norm(e_vec[3:]))
            return pe, oe, (pe < pos_tol and oe < ori_tol)
        if pose_mode == "position":
            pe = float(np.linalg.norm(e_vec[:3]))
            return pe, 0.0, (pe < pos_tol)
        if pose_mode == "planar_xy":
            pe = float(np.linalg.norm(e_vec[:2]))
            return pe, 0.0, (pe < pos_tol)
        pe = float(np.linalg.norm(e_vec[:2]))
        oe = abs(float(e_vec[2]))
        return pe, oe, (pe < pos_tol and oe < ori_tol)

    pe, oe, conv = _check_tol(err)
    if conv:
        return q, cost, pe, oe, 0, True

    iters_used = 0
    for it in range(1, max_iters + 1):
        iters_used = it
        grad = Jt.T @ err  # ascent direction for -cost, i.e., descent direction for cost is +grad? Wait: e = target - f(q), dc/dq = -J^T e, so -grad_cost = J^T e!
        # Identify free variables (active-set projection at box bounds)
        free = np.ones(n, dtype=bool)
        for j in range(n):
            if q[j] <= q_min[j] + 1.0e-14 and grad[j] < 0.0:
                free[j] = False
            elif q[j] >= q_max[j] - 1.0e-14 and grad[j] > 0.0:
                free[j] = False
        if not np.any(free):
            break

        Jf = Jt[:, free]
        gf = grad[free]
        Hf = Jf.T @ Jf
        nf = int(np.sum(free))

        accepted = False
        for _ in range(16):
            A = Hf + lam * np.eye(nf, dtype=np.float64)
            try:
                dq_f = np.linalg.solve(A, gf)
            except np.linalg.LinAlgError:
                dq_f = np.linalg.lstsq(A, gf, rcond=None)[0]
            # Limit single step size so linearization stays reliable
            step_nrm = float(np.linalg.norm(dq_f))
            if step_nrm > 0.8:
                dq_f = dq_f * (0.8 / step_nrm)

            q_cand = q.copy()
            q_cand[free] = np.clip(q[free] + dq_f, q_min[free], q_max[free])
            T_c, J6_c, _ = _dh_fk_and_jacobian(dh_table, q_cand, dh_convention, T_base, T_tool)
            err_c, Jt_c = _task_error_and_jacobian(T_c, J6_c, pose_mode, p_target, R_target, theta_target)
            cost_c = 0.5 * float(np.dot(err_c, err_c))
            if cost_c < cost:
                q = q_cand
                T_cur, J6, err, Jt, cost = T_c, J6_c, err_c, Jt_c, cost_c
                lam = max(lam * 0.25, 1.0e-12)
                accepted = True
                break
            lam = min(lam * 5.0, 1.0e6)

        pe, oe, conv = _check_tol(err)
        if conv:
            return q, cost, pe, oe, iters_used, True
        if not accepted or float(np.linalg.norm(gf)) < 1.0e-14:
            break

    pe, oe, conv = _check_tol(err)
    return q, cost, pe, oe, iters_used, conv


def _verify_manipulator_ik_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    dh_table = inputs["dh_table"]
    dh_conv = str(inputs["dh_convention"])
    T_base = np.asarray(inputs["base_transform"], dtype=np.float64)
    T_tool = np.asarray(inputs["tool_transform"], dtype=np.float64)
    pose_mode = str(inputs["pose_mode"])
    mode = str(inputs["mode"])
    q_sol = np.asarray(result["joint_solution"], dtype=np.float64)
    q_min = np.array([float(r["q_min"]) for r in dh_table], dtype=np.float64)
    q_max = np.array([float(r["q_max"]) for r in dh_table], dtype=np.float64)

    # 1. Recompute FK & exact analytical Jacobian + independent FD Jacobian
    T_fk, J6_fk, _ = _dh_fk_and_jacobian(dh_table, q_sol, dh_conv, T_base, T_tool)
    J6_fd = _dh_fd_jacobian(dh_table, q_sol, dh_conv, T_base, T_tool, eps=1.0e-7)

    T_rep = np.asarray(result["end_effector_pose"]["transform_4x4"], dtype=np.float64)
    J_rep = np.asarray(result["jacobian_6xn"], dtype=np.float64)

    fk_mat_err = float(np.linalg.norm(T_fk - T_rep, ord="fro"))
    so3_ortho_err = float(np.linalg.norm(T_fk[:3, :3].T @ T_fk[:3, :3] - np.eye(3), ord="fro"))
    so3_det_err = abs(float(np.linalg.det(T_fk[:3, :3])) - 1.0)
    jac_rep_err = float(np.linalg.norm(J6_fk - J_rep, ord="fro"))
    jac_fd_err = float(np.linalg.norm(J6_fk - J6_fd, ord="fro"))
    jlim_viol = float(max(0.0, float(np.max(q_min - q_sol)), float(np.max(q_sol - q_max))))

    # 2. Manipulability SVD-vs-det parity
    if pose_mode == "full_se3":
        J_task = J6_fk
    elif pose_mode == "position":
        J_task = J6_fk[:3, :]
    elif pose_mode == "planar_xy":
        J_task = J6_fk[:2, :]
    else:
        J_task = np.vstack([J6_fk[0:2, :], J6_fk[5:6, :]])
    m_task, n_dof = J_task.shape
    s_task = np.linalg.svd(J_task, compute_uv=False)
    det_gram = float(np.linalg.det(J_task @ J_task.T))
    w_svd = float(np.prod(s_task)) if len(s_task) == m_task and n_dof >= m_task else 0.0
    w_rep = float(result["manipulability"]["yoshikawa_manipulability"])
    gram_scale = max(1.0, abs(det_gram), (float(s_task[0]) ** (2 * m_task)) if len(s_task) > 0 else 1.0)
    det_sq_parity_err = abs((w_svd * w_svd) - det_gram) / gram_scale if n_dof >= m_task else 0.0
    w_rep_err = abs(w_svd - w_rep)
    manip_parity_err = max(det_sq_parity_err, w_rep_err)

    checks: dict[str, bool] = {
        "fk_transform_parity": fk_mat_err < 1.0e-11,
        "se3_rotation_orthogonality": so3_ortho_err < 1.0e-12 and so3_det_err < 1.0e-12,
        "jacobian_analytical_vs_reported": jac_rep_err < 1.0e-11,
        "jacobian_analytical_vs_fd_parity": jac_fd_err < 1.0e-6,
        "joint_limits_compliant": jlim_viol <= 1.0e-12,
        "yoshikawa_manipulability_svd_det_parity": det_sq_parity_err < 1.0e-11 and w_rep_err < 1.0e-11,
    }
    residuals: dict[str, float] = {
        "fk_transform_frob_err": fk_mat_err,
        "so3_orthogonality_err": so3_ortho_err,
        "so3_det_err": so3_det_err,
        "jacobian_fd_frob_err": jac_fd_err,
        "joint_limit_violation": jlim_viol,
        "manipulability_svd_det_err": manip_parity_err,
    }

    if mode == "ik":
        p_t = np.asarray(inputs["target_position"], dtype=np.float64)
        pos_tol = float(inputs["pos_tol"])
        ori_tol = float(inputs["ori_tol"])
        if pose_mode in ("planar_xy", "planar_xy_theta"):
            pos_res = float(np.linalg.norm(T_fk[:2, 3] - p_t[:2]))
        else:
            pos_res = float(np.linalg.norm(T_fk[:3, 3] - p_t))
        if pose_mode == "full_se3":
            R_t = np.asarray(inputs["target_rotation"], dtype=np.float64)
            ori_res = float(np.linalg.norm(_so3_log(R_t.T @ T_fk[:3, :3])))
        elif pose_mode == "planar_xy_theta":
            th_t = float(inputs["target_theta"])
            cur_th = math.atan2(float(T_fk[1, 0]), float(T_fk[0, 0]))
            ori_res = abs(_wrap_angle(cur_th - th_t))
        else:
            ori_res = 0.0

        rep_pos_res = float(result["ik_diagnostics"]["position_residual_m"])
        rep_ori_res = float(result["ik_diagnostics"]["orientation_residual_rad"])
        residuals["ik_position_residual_m"] = pos_res
        residuals["ik_orientation_residual_rad"] = ori_res
        residuals["ik_residual_report_parity"] = max(abs(pos_res - rep_pos_res), abs(ori_res - rep_ori_res))

        checks["ik_residual_report_parity"] = residuals["ik_residual_report_parity"] < 1.0e-11
        if bool(result["ik_diagnostics"]["converged"]):
            checks["ik_fk_position_closure"] = pos_res < pos_tol
            checks["ik_fk_orientation_closure"] = ori_res < ori_tol
        elif bool(inputs["require_convergence"]):
            checks["ik_convergence_required"] = False

    return checks, residuals


def solve_manipulator_ik_and_manipulability(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: Exact DH FK, Multi-Start LM/DLS IK, Geometric Jacobian & Manipulability."""
    allowed = frozenset(
        {
            "mode",
            "robot_preset",
            "dh_table",
            "dh_convention",
            "base_transform",
            "tool_transform",
            "pose_mode",
            "q",
            "q_init",
            "target_transform",
            "target_position",
            "target_rotation",
            "target_rpy",
            "target_theta",
            "pos_tol",
            "ori_tol",
            "num_starts",
            "max_iters",
            "singularity_tol",
            "require_convergence",
            "seed",
        }
    )
    _assert_allowed_keys(params, allowed, "manipulator_ik_and_manipulability")

    mode = _assert_strict_str(params.get("mode", "ik"), "mode", choices=("ik", "fk"), lower=True)
    seed = _assert_strict_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=2**31 - 1)

    if "dh_table" in params and params["dh_table"] is not None:
        raw_table = params["dh_table"]
        if not isinstance(raw_table, (list, tuple)) or not (1 <= len(raw_table) <= MAX_DOF):
            raise RoboticsOracleError(
                f"Parameter 'dh_table' must have between 1 and {MAX_DOF} links.",
                code="INVALID_SHAPE",
            )
        dh_table: list[dict[str, Any]] = []
        row_allowed = frozenset({"a", "alpha", "d", "theta_offset", "joint_type", "q_min", "q_max"})
        for idx, row in enumerate(raw_table):
            if not isinstance(row, Mapping):
                raise RoboticsOracleError(f"dh_table[{idx}] must be a dict.", code="INVALID_TYPE")
            _assert_allowed_keys(row, row_allowed, f"dh_table[{idx}]")
            jt = _assert_strict_str(row.get("joint_type", "R"), f"dh_table[{idx}].joint_type", choices=("R", "P"))
            a = _assert_strict_float(row.get("a", 0.0), f"dh_table[{idx}].a", lo=-100.0, hi=100.0)
            alpha = _assert_strict_float(row.get("alpha", 0.0), f"dh_table[{idx}].alpha", lo=-2.0 * math.pi, hi=2.0 * math.pi)
            d = _assert_strict_float(row.get("d", 0.0), f"dh_table[{idx}].d", lo=-100.0, hi=100.0)
            th_off = _assert_strict_float(row.get("theta_offset", 0.0), f"dh_table[{idx}].theta_offset", lo=-2.0 * math.pi, hi=2.0 * math.pi)
            default_lo, default_hi = (-math.pi, math.pi) if jt == "R" else (-5.0, 5.0)
            q_min = _assert_strict_float(row.get("q_min", default_lo), f"dh_table[{idx}].q_min")
            q_max = _assert_strict_float(row.get("q_max", default_hi), f"dh_table[{idx}].q_max")
            if q_min >= q_max:
                raise RoboticsOracleError(f"dh_table[{idx}] requires q_min < q_max.", code="OUT_OF_RANGE")
            dh_table.append(
                {
                    "a": a,
                    "alpha": alpha,
                    "d": d,
                    "theta_offset": th_off,
                    "joint_type": jt,
                    "q_min": q_min,
                    "q_max": q_max,
                }
            )
        default_conv = "standard"
        default_pmode = "full_se3" if len(dh_table) >= 6 else ("position" if len(dh_table) >= 3 else "planar_xy")
        preset_used = "custom"
    else:
        preset_used = _assert_strict_str(
            params.get("robot_preset", "puma560"),
            "robot_preset",
            choices=tuple(_ROBOT_DH_PRESETS.keys()),
            lower=True,
        )
        preset = _ROBOT_DH_PRESETS[preset_used]
        dh_table = copy.deepcopy(preset["dh_table"])
        default_conv = str(preset["dh_convention"])
        default_pmode = str(preset["default_pose_mode"])

    n_dof = len(dh_table)
    dh_convention = _assert_strict_str(
        params.get("dh_convention", default_conv),
        "dh_convention",
        choices=("standard", "modified"),
        lower=True,
    )
    pose_mode = _assert_strict_str(
        params.get("pose_mode", default_pmode),
        "pose_mode",
        choices=("full_se3", "position", "planar_xy", "planar_xy_theta"),
        lower=True,
    )

    T_base = (
        _validate_se3_matrix(_assert_float_matrix(params["base_transform"], "base_transform", 4, 4), "base_transform")
        if params.get("base_transform") is not None
        else np.eye(4, dtype=np.float64)
    )
    T_tool = (
        _validate_se3_matrix(_assert_float_matrix(params["tool_transform"], "tool_transform", 4, 4), "tool_transform")
        if params.get("tool_transform") is not None
        else np.eye(4, dtype=np.float64)
    )

    pos_tol = _assert_strict_float(params.get("pos_tol", 1.0e-8), "pos_tol", strictly_gt=0.0, hi=1.0e-2)
    ori_tol = _assert_strict_float(params.get("ori_tol", 1.0e-8), "ori_tol", strictly_gt=0.0, hi=1.0e-2)
    singularity_tol = _assert_strict_float(params.get("singularity_tol", 1.0e-3), "singularity_tol", strictly_gt=0.0, hi=1.0)
    num_starts = _assert_strict_int(params.get("num_starts", 16), "num_starts", lo=1, hi=MAX_IK_STARTS)
    max_iters = _assert_strict_int(params.get("max_iters", 150), "max_iters", lo=5, hi=MAX_IK_ITERS)
    require_convergence = _assert_strict_bool(params.get("require_convergence", True), "require_convergence")

    q_min = np.array([float(r["q_min"]) for r in dh_table], dtype=np.float64)
    q_max = np.array([float(r["q_max"]) for r in dh_table], dtype=np.float64)

    normalized_inputs: dict[str, Any] = {
        "mode": mode,
        "robot_preset": preset_used,
        "dh_convention": dh_convention,
        "dh_table": dh_table,
        "base_transform": T_base.tolist(),
        "tool_transform": T_tool.tolist(),
        "pose_mode": pose_mode,
        "pos_tol": pos_tol,
        "ori_tol": ori_tol,
        "singularity_tol": singularity_tol,
        "require_convergence": require_convergence,
        "seed": seed,
    }

    if mode == "fk":
        if params.get("q") is None:
            raise RoboticsOracleError("Mode 'fk' requires joint vector 'q'.", code="MISSING_PARAMETER")
        q_in = np.array(_assert_float_vector(params["q"], "q", length=n_dof), dtype=np.float64)
        if np.any(q_in < q_min - 1.0e-12) or np.any(q_in > q_max + 1.0e-12):
            raise RoboticsOracleError("Joint vector 'q' violates joint limits [q_min, q_max].", code="JOINT_LIMIT_VIOLATION")
        q_sol = np.clip(q_in, q_min, q_max)
        normalized_inputs["q"] = q_sol.tolist()
        T_ee, J6, frames = _dh_fk_and_jacobian(dh_table, q_sol, dh_convention, T_base, T_tool)
        if pose_mode == "full_se3":
            J_task = J6
        elif pose_mode == "position":
            J_task = J6[:3, :]
        elif pose_mode == "planar_xy":
            J_task = J6[:2, :]
        else:
            J_task = np.vstack([J6[0:2, :], J6[5:6, :]])
        manip = _compute_manipulability_metrics(J6, J_task, singularity_tol)
        result: dict[str, Any] = {
            "mode": "fk",
            "dof": n_dof,
            "joint_solution": q_sol.tolist(),
            "end_effector_pose": {
                "transform_4x4": T_ee.tolist(),
                "position": T_ee[:3, 3].tolist(),
                "rotation_3x3": T_ee[:3, :3].tolist(),
                "rpy_zyx_rad": _rpy_zyx_from_rot(T_ee[:3, :3]),
                "planar_theta_rad": math.atan2(float(T_ee[1, 0]), float(T_ee[0, 0])),
            },
            "link_origins": [f[:3, 3].tolist() for f in frames],
            "jacobian_6xn": J6.tolist(),
            "manipulability": manip,
        }
        checks, residuals = _verify_manipulator_ik_witness(normalized_inputs, result)
        return _seal_action_response("manipulator_ik_and_manipulability", normalized_inputs, result, checks, residuals)

    # IK mode: parse target pose
    p_target: np.ndarray
    R_target: np.ndarray | None = None
    theta_target: float | None = None

    if params.get("target_transform") is not None:
        T_tgt = _validate_se3_matrix(
            _assert_float_matrix(params["target_transform"], "target_transform", 4, 4),
            "target_transform",
        )
        p_target = T_tgt[:3, 3].copy()
        R_target = T_tgt[:3, :3].copy()
        theta_target = math.atan2(float(R_target[1, 0]), float(R_target[0, 0]))
    else:
        if params.get("target_position") is None:
            raise RoboticsOracleError(
                "Mode 'ik' requires 'target_transform' or 'target_position'.",
                code="MISSING_PARAMETER",
            )
        raw_p = params["target_position"]
        if pose_mode in ("planar_xy", "planar_xy_theta") and isinstance(raw_p, (list, tuple)) and len(raw_p) == 2:
            p2 = _assert_float_vector(raw_p, "target_position", length=2)
            p_target = np.array([p2[0], p2[1], 0.0], dtype=np.float64)
        else:
            p_target = np.array(_assert_float_vector(raw_p, "target_position", length=3), dtype=np.float64)

        if pose_mode == "full_se3":
            if params.get("target_rotation") is not None:
                R_target = _validate_so3_matrix(
                    _assert_float_matrix(params["target_rotation"], "target_rotation", 3, 3),
                    "target_rotation",
                )
            elif params.get("target_rpy") is not None:
                rpy = _assert_float_vector(params["target_rpy"], "target_rpy", length=3)
                R_target = _rot_from_rpy_zyx(rpy[0], rpy[1], rpy[2])
            else:
                raise RoboticsOracleError(
                    "pose_mode='full_se3' requires 'target_transform', 'target_rotation', or 'target_rpy'.",
                    code="MISSING_PARAMETER",
                )
        elif pose_mode == "planar_xy_theta":
            if params.get("target_theta") is not None:
                theta_target = _assert_strict_float(params["target_theta"], "target_theta")
            elif params.get("target_rpy") is not None:
                rpy = _assert_float_vector(params["target_rpy"], "target_rpy", length=3)
                theta_target = rpy[2]
            else:
                raise RoboticsOracleError(
                    "pose_mode='planar_xy_theta' requires 'target_theta' (or 'target_transform'/'target_rpy').",
                    code="MISSING_PARAMETER",
                )

    normalized_inputs["target_position"] = p_target.tolist()
    if R_target is not None:
        normalized_inputs["target_rotation"] = R_target.tolist()
    if theta_target is not None:
        normalized_inputs["target_theta"] = theta_target

    # Build deterministic multi-start seeds
    starts: list[np.ndarray] = []
    if params.get("q_init") is not None:
        q_init = np.array(_assert_float_vector(params["q_init"], "q_init", length=n_dof), dtype=np.float64)
        q_init = np.clip(q_init, q_min, q_max)
        starts.append(q_init)
        normalized_inputs["q_init"] = q_init.tolist()

    q_mid = 0.5 * (q_min + q_max)
    q_zero = np.clip(np.zeros(n_dof, dtype=np.float64), q_min, q_max)
    starts.append(q_mid)
    if float(np.linalg.norm(q_zero - q_mid)) > 1.0e-6:
        starts.append(q_zero)

    rng = np.random.default_rng(seed)
    while len(starts) < num_starts:
        u = rng.uniform(0.08, 0.92, size=n_dof)
        starts.append(q_min + u * (q_max - q_min))
    starts = starts[:num_starts]

    best_q = starts[0]
    best_cost = float("inf")
    best_pe = float("inf")
    best_oe = float("inf")
    best_iters = 0
    best_conv = False
    starts_tried = 0
    converged_starts = 0

    for q0 in starts:
        starts_tried += 1
        q_c, c_c, pe_c, oe_c, it_c, conv_c = _solve_ik_single_start(
            dh_table,
            dh_convention,
            T_base,
            T_tool,
            pose_mode,
            p_target,
            R_target,
            theta_target,
            q0,
            q_min,
            q_max,
            max_iters,
            pos_tol,
            ori_tol,
        )
        if conv_c:
            converged_starts += 1
        if (conv_c and not best_conv) or (conv_c == best_conv and c_c < best_cost):
            best_q, best_cost, best_pe, best_oe, best_iters, best_conv = q_c, c_c, pe_c, oe_c, it_c, conv_c
        if best_conv and best_pe < 1.0e-12 and best_oe < 1.0e-12:
            break

    if not best_conv and require_convergence:
        raise RoboticsOracleError(
            f"IK did not converge within tolerances (pos_err={best_pe:.3e} m, ori_err={best_oe:.3e} rad; target may be unreachable or blocked by joint limits).",
            code="IK_TARGET_UNREACHABLE",
        )

    T_ee, J6, frames = _dh_fk_and_jacobian(dh_table, best_q, dh_convention, T_base, T_tool)
    _, J_task = _task_error_and_jacobian(T_ee, J6, pose_mode, p_target, R_target, theta_target)
    manip = _compute_manipulability_metrics(J6, J_task, singularity_tol)

    result = {
        "mode": "ik",
        "dof": n_dof,
        "joint_solution": best_q.tolist(),
        "end_effector_pose": {
            "transform_4x4": T_ee.tolist(),
            "position": T_ee[:3, 3].tolist(),
            "rotation_3x3": T_ee[:3, :3].tolist(),
            "rpy_zyx_rad": _rpy_zyx_from_rot(T_ee[:3, :3]),
            "planar_theta_rad": math.atan2(float(T_ee[1, 0]), float(T_ee[0, 0])),
        },
        "link_origins": [f[:3, 3].tolist() for f in frames],
        "jacobian_6xn": J6.tolist(),
        "manipulability": manip,
        "ik_diagnostics": {
            "converged": best_conv,
            "position_residual_m": best_pe,
            "orientation_residual_rad": best_oe,
            "cost": best_cost,
            "iterations": best_iters,
            "starts_tried": starts_tried,
            "converged_starts": converged_starts,
            "joint_limit_margin_min": float(min(np.min(best_q - q_min), np.min(q_max - best_q))),
        },
    }
    checks, residuals = _verify_manipulator_ik_witness(normalized_inputs, result)
    return _seal_action_response("manipulator_ik_and_manipulability", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Exact Analytical Euler-Lagrange Manipulator Dynamics
# ---------------------------------------------------------------------------


def _planar_n_arm_M_dM_U_g(
    q: np.ndarray,
    links: Sequence[Mapping[str, float]],
    gravity: float,
) -> tuple[np.ndarray, list[np.ndarray], float, np.ndarray]:
    """Exact analytical M(q), [dM/dq_k], potential energy U(q), and gravity vector g(q)
    for an n-DOF planar revolute arm (n=2 or n=3) with gravity along -y."""
    n = len(links)
    phi = np.cumsum(q)
    c_phi = np.cos(phi)
    s_phi = np.sin(phi)
    L = np.array([float(lk["length"]) for lk in links], dtype=np.float64)
    Lc = np.array([float(lk["com"]) for lk in links], dtype=np.float64)
    m = np.array([float(lk["mass"]) for lk in links], dtype=np.float64)
    I_zz = np.array([float(lk["inertia"]) for lk in links], dtype=np.float64)

    M = np.zeros((n, n), dtype=np.float64)
    dM = [np.zeros((n, n), dtype=np.float64) for _ in range(n)]
    U = 0.0
    g_vec = np.zeros(n, dtype=np.float64)

    for i in range(n):
        # CoM of link i: p_ci = sum_{a=0}^{i-1} L[a]*[c_a, s_a] + Lc[i]*[c_i, s_i]
        # Let coeff[a] = L[a] for a < i, Lc[i] for a == i, 0 for a > i.
        coeff = np.zeros(n, dtype=np.float64)
        for a in range(i):
            coeff[a] = L[a]
        coeff[i] = Lc[i]

        # Potential energy U_i = m[i] * g * y_ci
        y_ci = float(np.dot(coeff[: i + 1], s_phi[: i + 1]))
        U += m[i] * gravity * y_ci

        # Linear velocity Jacobian Jv_i (2 x n): column j is sum_{a=j}^{i} coeff[a] * [-s_a, c_a]^T
        Jv = np.zeros((2, n), dtype=np.float64)
        for j in range(i + 1):
            Jv[0, j] = -float(np.dot(coeff[j : i + 1], s_phi[j : i + 1]))
            Jv[1, j] = float(np.dot(coeff[j : i + 1], c_phi[j : i + 1]))
            g_vec[j] += m[i] * gravity * Jv[1, j]

        # Rotational Jacobian Jw_i (1 x n): 1 for j <= i
        Jw = np.zeros(n, dtype=np.float64)
        Jw[: i + 1] = 1.0

        M += m[i] * (Jv.T @ Jv) + I_zz[i] * np.outer(Jw, Jw)

        # Exact derivative d(Jv)/dq_k: column j of d(Jv)/dq_k is sum_{a=max(j,k)}^{i} coeff[a] * [-c_a, -s_a]^T
        for k in range(i + 1):
            dJv = np.zeros((2, n), dtype=np.float64)
            for j in range(i + 1):
                a_start = max(j, k)
                dJv[0, j] = -float(np.dot(coeff[a_start : i + 1], c_phi[a_start : i + 1]))
                dJv[1, j] = -float(np.dot(coeff[a_start : i + 1], s_phi[a_start : i + 1]))
            dM[k] += m[i] * (dJv.T @ Jv + Jv.T @ dJv)

    # Enforce exact floating-point symmetry
    M = 0.5 * (M + M.T)
    dM = [0.5 * (A + A.T) for A in dM]
    return M, dM, U, g_vec


def _spatial_3r_M_dM_U_g(
    q: np.ndarray,
    links: Sequence[Mapping[str, float]],
    gravity: float,
) -> tuple[np.ndarray, list[np.ndarray], float, np.ndarray]:
    """Exact analytical M(q), [dM/dq_k], U(q), g(q) for a 3-DOF spatial anthropomorphic arm:
    q1 = base yaw about +z, q2 = shoulder pitch, q3 = elbow pitch; gravity along -z."""
    q2 = float(q[1])
    q3 = float(q[2])
    a3 = q2 + q3

    d1 = float(links[0]["length"])
    dc1 = float(links[0]["com"])
    m1 = float(links[0]["mass"])
    Izz1 = float(links[0]["inertia_zz"])

    l2 = float(links[1]["length"])
    lc2 = float(links[1]["com"])
    m2 = float(links[1]["mass"])
    Ixx2 = float(links[1]["inertia_xx"])
    Iyy2 = float(links[1]["inertia_yy"])
    Izz2 = float(links[1]["inertia_zz"])

    lc3 = float(links[2]["com"])
    m3 = float(links[2]["mass"])
    Ixx3 = float(links[2]["inertia_xx"])
    Iyy3 = float(links[2]["inertia_yy"])
    Izz3 = float(links[2]["inertia_zz"])

    c2, s2 = math.cos(q2), math.sin(q2)
    c3, s3 = math.cos(q3), math.sin(q3)
    c23, s23 = math.cos(a3), math.sin(a3)

    rc2 = lc2 * c2
    rc3 = l2 * c2 + lc3 * c23
    drc2_dq2 = -lc2 * s2
    drc3_dq2 = -l2 * s2 - lc3 * s23
    drc3_dq3 = -lc3 * s23

    M11 = (
        Izz1
        + m2 * (rc2 * rc2)
        + Ixx2 * (s2 * s2)
        + Izz2 * (c2 * c2)
        + m3 * (rc3 * rc3)
        + Ixx3 * (s23 * s23)
        + Izz3 * (c23 * c23)
    )
    M22 = Iyy2 + m2 * (lc2 * lc2) + Iyy3 + m3 * (l2 * l2 + lc3 * lc3 + 2.0 * l2 * lc3 * c3)
    M23 = Iyy3 + m3 * (lc3 * lc3 + l2 * lc3 * c3)
    M33 = Iyy3 + m3 * (lc3 * lc3)

    M = np.array(
        [
            [M11, 0.0, 0.0],
            [0.0, M22, M23],
            [0.0, M23, M33],
        ],
        dtype=np.float64,
    )

    dM11_dq2 = (
        2.0 * m2 * rc2 * drc2_dq2
        + (Ixx2 - Izz2) * math.sin(2.0 * q2)
        + 2.0 * m3 * rc3 * drc3_dq2
        + (Ixx3 - Izz3) * math.sin(2.0 * a3)
    )
    dM11_dq3 = 2.0 * m3 * rc3 * drc3_dq3 + (Ixx3 - Izz3) * math.sin(2.0 * a3)
    dM22_dq3 = -2.0 * m3 * l2 * lc3 * s3
    dM23_dq3 = -m3 * l2 * lc3 * s3

    dM0 = np.zeros((3, 3), dtype=np.float64)
    dM1 = np.array(
        [
            [dM11_dq2, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    dM2 = np.array(
        [
            [dM11_dq3, 0.0, 0.0],
            [0.0, dM22_dq3, dM23_dq3],
            [0.0, dM23_dq3, 0.0],
        ],
        dtype=np.float64,
    )

    U = (
        m1 * gravity * dc1
        + m2 * gravity * (d1 + lc2 * s2)
        + m3 * gravity * (d1 + l2 * s2 + lc3 * s23)
    )
    g_vec = np.array(
        [
            0.0,
            (m2 * lc2 + m3 * l2) * gravity * c2 + m3 * lc3 * gravity * c23,
            m3 * lc3 * gravity * c23,
        ],
        dtype=np.float64,
    )
    return M, [dM0, dM1, dM2], U, g_vec


def _manipulator_dynamics_matrices(
    model_type: str,
    links: Sequence[Mapping[str, float]],
    gravity: float,
    q: np.ndarray,
    qd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Compute exact (M, M_dot, C, g, U, christoffel_tensor) from analytical Lagrangian."""
    if model_type in ("planar_2r", "planar_3r"):
        M, dM, U, g_vec = _planar_n_arm_M_dM_U_g(q, links, gravity)
    elif model_type == "spatial_3r":
        M, dM, U, g_vec = _spatial_3r_M_dM_U_g(q, links, gravity)
    else:
        raise RoboticsOracleError(f"Unsupported dynamics model_type: {model_type!r}.", code="INVALID_CHOICE")

    n = len(q)
    M_dot = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        M_dot += dM[k] * float(qd[k])

    # Christoffel symbols of the first kind: Gamma_{ijk} = 0.5*(dM_{ij}/dq_k + dM_{ik}/dq_j - dM_{jk}/dq_i)
    gamma = np.zeros((n, n, n), dtype=np.float64)
    C = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            c_ij = 0.0
            for k in range(n):
                g_ijk = 0.5 * (dM[k][i, j] + dM[j][i, k] - dM[i][j, k])
                gamma[i, j, k] = g_ijk
                c_ij += g_ijk * float(qd[k])
            C[i, j] = c_ij
    return M, M_dot, C, g_vec, U, gamma


def _integrate_free_swing(
    model_type: str,
    links: Sequence[Mapping[str, float]],
    gravity: float,
    q0: np.ndarray,
    qd0: np.ndarray,
    duration_s: float,
    num_samples: int,
) -> dict[str, Any]:
    """Integrate exact zero-torque conservative free-swing ODE with DOP853."""
    n = len(q0)
    y0 = np.concatenate([q0, qd0])
    t_eval = np.linspace(0.0, duration_s, num_samples)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        q_c = y[:n]
        qd_c = y[n:]
        M_c, _, C_c, g_c, _, _ = _manipulator_dynamics_matrices(model_type, links, gravity, q_c, qd_c)
        c_fac = cho_factor(M_c, lower=True, check_finite=False)
        qdd_c = cho_solve(c_fac, -(C_c @ qd_c + g_c), check_finite=False)
        return np.concatenate([qd_c, qdd_c])

    sol = solve_ivp(rhs, (0.0, duration_s), y0, method="DOP853", t_eval=t_eval, rtol=1.0e-12, atol=1.0e-13)
    if not sol.success:
        raise RoboticsOracleError(f"Free-swing ODE integration failed: {sol.message}", code="INTEGRATION_FAILED")

    energies: list[float] = []
    ke_list: list[float] = []
    pe_list: list[float] = []
    for k in range(sol.y.shape[1]):
        qk = sol.y[:n, k]
        qdk = sol.y[n:, k]
        Mk, _, _, _, Uk, _ = _manipulator_dynamics_matrices(model_type, links, gravity, qk, qdk)
        Tk = 0.5 * float(qdk @ (Mk @ qdk))
        ke_list.append(Tk)
        pe_list.append(Uk)
        energies.append(Tk + Uk)

    E0 = energies[0]
    abs_drifts = [abs(e - E0) for e in energies]
    max_abs_drift = max(abs_drifts)
    energy_scale = max(1.0, abs(E0), max(abs(e) for e in energies))
    max_rel_drift = max_abs_drift / energy_scale

    return {
        "duration_s": duration_s,
        "num_samples": num_samples,
        "initial_energy_J": E0,
        "final_energy_J": energies[-1],
        "final_q": sol.y[:n, -1].tolist(),
        "final_qd": sol.y[n:, -1].tolist(),
        "min_kinetic_energy_J": min(ke_list),
        "max_kinetic_energy_J": max(ke_list),
        "min_potential_energy_J": min(pe_list),
        "max_potential_energy_J": max(pe_list),
        "max_abs_energy_drift_J": max_abs_drift,
        "max_rel_energy_drift": max_rel_drift,
    }


def _verify_euler_lagrange_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    model_type = str(inputs["model_type"])
    links = inputs["links"]
    gravity = float(inputs["gravity"])
    q = np.asarray(inputs["q"], dtype=np.float64)
    qd = np.asarray(inputs["qd"], dtype=np.float64)
    qdd_des = np.asarray(inputs["qdd_desired"], dtype=np.float64)
    tau_app = np.asarray(inputs["tau_applied"], dtype=np.float64)
    n = len(q)

    M, M_dot, C, g_vec, U, _ = _manipulator_dynamics_matrices(model_type, links, gravity, q, qd)

    M_rep = np.asarray(result["mass_matrix_M"], dtype=np.float64)
    C_rep = np.asarray(result["coriolis_matrix_C"], dtype=np.float64)
    g_rep = np.asarray(result["gravity_vector_g"], dtype=np.float64)
    M_dot_rep = np.asarray(result["mass_matrix_dot"], dtype=np.float64)
    tau_inv_rep = np.asarray(result["inverse_dynamics_tau"], dtype=np.float64)
    qdd_fwd_rep = np.asarray(result["forward_dynamics_qdd"], dtype=np.float64)

    # 1. Exact matrix parity against recomputation
    mat_parity = max(
        float(np.linalg.norm(M - M_rep, ord="fro")),
        float(np.linalg.norm(C - C_rep, ord="fro")),
        float(np.linalg.norm(g_vec - g_rep)),
        float(np.linalg.norm(M_dot - M_dot_rep, ord="fro")),
    )

    # 2. SPD & symmetry of M(q)
    sym_err = float(np.linalg.norm(M_rep - M_rep.T, ord="fro"))
    eigs = np.linalg.eigvalsh(0.5 * (M_rep + M_rep.T))
    eig_min = float(eigs[0])

    # 3. Passivity skew-symmetry: (M_dot - 2C) + (M_dot - 2C)^T == 0
    N_pass = M_dot_rep - 2.0 * C_rep
    skew_err = float(np.linalg.norm(N_pass + N_pass.T, ord="fro"))
    quad_pass_err = abs(float(qd @ (N_pass @ qd)))

    # 4. Independent finite-difference verification of M_dot and g(q) = dU/dq
    eps = 1.0e-7
    M_dot_fd = np.zeros((n, n), dtype=np.float64)
    g_fd = np.zeros(n, dtype=np.float64)
    for k in range(n):
        qp = q.copy()
        qm = q.copy()
        qp[k] += eps
        qm[k] -= eps
        Mp, _, _, _, Up, _ = _manipulator_dynamics_matrices(model_type, links, gravity, qp, qd)
        Mm, _, _, _, Um, _ = _manipulator_dynamics_matrices(model_type, links, gravity, qm, qd)
        M_dot_fd += ((Mp - Mm) / (2.0 * eps)) * float(qd[k])
        g_fd[k] = (Up - Um) / (2.0 * eps)
    mdot_fd_err = float(np.linalg.norm(M_dot_rep - M_dot_fd, ord="fro"))
    g_fd_err = float(np.linalg.norm(g_rep - g_fd))

    # 5. Inverse & Forward dynamics exact closure + power balance
    tau_expected = M_rep @ qdd_des + C_rep @ qd + g_rep
    inv_dyn_err = float(np.linalg.norm(tau_inv_rep - tau_expected))
    fwd_dyn_res = float(np.linalg.norm(M_rep @ qdd_fwd_rep + C_rep @ qd + g_rep - tau_app))

    # Instantaneous power balance: dE/dt = qd^T M qdd + 0.5 qd^T M_dot qd + qd^T g == qd^T tau
    dE_dt = float(qd @ (M_rep @ qdd_fwd_rep) + 0.5 * (qd @ (M_dot_rep @ qd)) + qd @ g_rep)
    power_in = float(qd @ tau_app)
    power_err = abs(dE_dt - power_in)

    # 6. Independent free-swing energy conservation verification
    fs_dur = float(inputs["free_swing_duration_s"])
    fs_samples = int(inputs["free_swing_samples"])
    fs_re = _integrate_free_swing(model_type, links, gravity, q, qd, fs_dur, fs_samples)
    fs_rep = result["free_swing_energy_conservation"]
    fs_drift_abs = float(fs_re["max_abs_energy_drift_J"])
    fs_drift_rel = float(fs_re["max_rel_energy_drift"])
    fs_final_err = abs(float(fs_re["final_energy_J"]) - float(fs_rep["final_energy_J"]))

    checks = {
        "matrix_recomputation_parity": mat_parity < 1.0e-12,
        "mass_matrix_symmetric_positive_definite": sym_err < 1.0e-13 and eig_min > 0.0,
        "passivity_skew_symmetry_mdot_minus_2c": skew_err < 1.0e-10 and quad_pass_err < 1.0e-10,
        "mdot_and_gravity_fd_derivative_parity": mdot_fd_err < 1.0e-6 and g_fd_err < 1.0e-6,
        "inverse_dynamics_closure": inv_dyn_err < 1.0e-11,
        "forward_dynamics_closure": fwd_dyn_res < 1.0e-11,
        "mechanical_power_balance": power_err < 1.0e-11,
        "free_swing_energy_conservation": fs_drift_rel < 1.0e-9 and fs_final_err < 1.0e-10,
    }
    residuals = {
        "matrix_parity_err": mat_parity,
        "mass_matrix_sym_err": sym_err,
        "mass_matrix_eig_min": eig_min,
        "passivity_skew_symmetry_frob_err": skew_err,
        "mdot_fd_frob_err": mdot_fd_err,
        "gravity_fd_err": g_fd_err,
        "inverse_dynamics_err": inv_dyn_err,
        "forward_dynamics_residual": fwd_dyn_res,
        "mechanical_power_balance_err": power_err,
        "free_swing_max_abs_energy_drift_J": fs_drift_abs,
        "free_swing_max_rel_energy_drift": fs_drift_rel,
    }
    return checks, residuals


def _default_dynamics_links(model_type: str) -> list[dict[str, float]]:
    if model_type == "planar_2r":
        return [
            {"mass": 2.0, "length": 1.0, "com": 0.5, "inertia": 0.16666666666666666},
            {"mass": 1.5, "length": 0.8, "com": 0.4, "inertia": 0.08},
        ]
    if model_type == "planar_3r":
        return [
            {"mass": 2.5, "length": 0.9, "com": 0.45, "inertia": 0.18},
            {"mass": 1.8, "length": 0.7, "com": 0.35, "inertia": 0.09},
            {"mass": 1.0, "length": 0.5, "com": 0.25, "inertia": 0.03},
        ]
    return [
        {"mass": 3.0, "length": 0.4, "com": 0.2, "inertia_xx": 0.05, "inertia_yy": 0.05, "inertia_zz": 0.08},
        {"mass": 2.2, "length": 0.8, "com": 0.4, "inertia_xx": 0.02, "inertia_yy": 0.14, "inertia_zz": 0.14},
        {"mass": 1.4, "length": 0.6, "com": 0.3, "inertia_xx": 0.015, "inertia_yy": 0.06, "inertia_zz": 0.06},
    ]


def solve_euler_lagrange_manipulator_dynamics(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Analytical Euler-Lagrange Manipulator Dynamics (2-DOF & 3-DOF)."""
    allowed = frozenset(
        {
            "model_type",
            "links",
            "gravity",
            "q",
            "qd",
            "qdd_desired",
            "tau_applied",
            "free_swing_duration_s",
            "free_swing_samples",
        }
    )
    _assert_allowed_keys(params, allowed, "euler_lagrange_manipulator_dynamics")

    model_type = _assert_strict_str(
        params.get("model_type", "planar_2r"),
        "model_type",
        choices=("planar_2r", "planar_3r", "spatial_3r"),
        lower=True,
    )
    n_dof = 2 if model_type == "planar_2r" else 3
    gravity = _assert_strict_float(params.get("gravity", STANDARD_GRAVITY_MPS2), "gravity", lo=0.0, hi=100.0)
    fs_dur = _assert_strict_float(params.get("free_swing_duration_s", 1.0), "free_swing_duration_s", strictly_gt=0.0, hi=20.0)
    fs_samples = _assert_strict_int(params.get("free_swing_samples", 51), "free_swing_samples", lo=5, hi=501)

    if params.get("links") is not None:
        raw_links = params["links"]
        if not isinstance(raw_links, (list, tuple)) or len(raw_links) != n_dof:
            raise RoboticsOracleError(f"Model '{model_type}' requires exactly {n_dof} links.", code="INVALID_SHAPE")
        links: list[dict[str, float]] = []
        for idx, lk in enumerate(raw_links):
            if not isinstance(lk, Mapping):
                raise RoboticsOracleError(f"links[{idx}] must be a dict.", code="INVALID_TYPE")
            if model_type == "spatial_3r":
                _assert_allowed_keys(
                    lk,
                    frozenset({"mass", "length", "com", "inertia", "inertia_xx", "inertia_yy", "inertia_zz"}),
                    f"links[{idx}]",
                )
                mass = _assert_strict_float(lk["mass"], f"links[{idx}].mass", strictly_gt=0.0, hi=10_000.0) if "mass" in lk else _assert_strict_float(None, f"links[{idx}].mass")
                length = _assert_strict_float(lk["length"], f"links[{idx}].length", strictly_gt=0.0, hi=50.0) if "length" in lk else _assert_strict_float(None, f"links[{idx}].length")
                com = _assert_strict_float(lk.get("com", 0.5 * length), f"links[{idx}].com", lo=0.0, hi=length)
                base_I = _assert_strict_float(lk.get("inertia", mass * length * length / 12.0), f"links[{idx}].inertia", strictly_gt=0.0, hi=10_000.0)
                Ixx = _assert_strict_float(lk.get("inertia_xx", base_I), f"links[{idx}].inertia_xx", strictly_gt=0.0, hi=10_000.0)
                Iyy = _assert_strict_float(lk.get("inertia_yy", base_I), f"links[{idx}].inertia_yy", strictly_gt=0.0, hi=10_000.0)
                Izz = _assert_strict_float(lk.get("inertia_zz", base_I), f"links[{idx}].inertia_zz", strictly_gt=0.0, hi=10_000.0)
                links.append({"mass": mass, "length": length, "com": com, "inertia_xx": Ixx, "inertia_yy": Iyy, "inertia_zz": Izz})
            else:
                _assert_allowed_keys(lk, frozenset({"mass", "length", "com", "inertia"}), f"links[{idx}]")
                mass = _assert_strict_float(lk["mass"], f"links[{idx}].mass", strictly_gt=0.0, hi=10_000.0) if "mass" in lk else _assert_strict_float(None, f"links[{idx}].mass")
                length = _assert_strict_float(lk["length"], f"links[{idx}].length", strictly_gt=0.0, hi=50.0) if "length" in lk else _assert_strict_float(None, f"links[{idx}].length")
                com = _assert_strict_float(lk.get("com", 0.5 * length), f"links[{idx}].com", lo=0.0, hi=length)
                inertia = _assert_strict_float(lk.get("inertia", mass * length * length / 12.0), f"links[{idx}].inertia", strictly_gt=0.0, hi=10_000.0)
                links.append({"mass": mass, "length": length, "com": com, "inertia": inertia})
    else:
        links = _default_dynamics_links(model_type)

    default_q = [0.6, -0.8] if n_dof == 2 else [0.5, 0.4, -0.7]
    default_qd = [0.7, -0.5] if n_dof == 2 else [0.8, -0.4, 0.6]
    default_qdd = [0.2, 0.3] if n_dof == 2 else [0.2, -0.3, 0.4]
    default_tau = [5.0, 2.0] if n_dof == 2 else [4.0, 12.0, 3.0]

    q = np.array(_assert_float_vector(params.get("q", default_q), "q", length=n_dof), dtype=np.float64)
    qd = np.array(_assert_float_vector(params.get("qd", default_qd), "qd", length=n_dof), dtype=np.float64)
    qdd_des = np.array(_assert_float_vector(params.get("qdd_desired", default_qdd), "qdd_desired", length=n_dof), dtype=np.float64)
    tau_app = np.array(_assert_float_vector(params.get("tau_applied", default_tau), "tau_applied", length=n_dof), dtype=np.float64)

    M, M_dot, C, g_vec, U, _ = _manipulator_dynamics_matrices(model_type, links, gravity, q, qd)
    eigs = np.linalg.eigvalsh(M)
    if float(eigs[0]) <= 0.0:
        raise RoboticsOracleError("Computed mass matrix M(q) is not positive definite.", code="NON_SPD_MASS_MATRIX")

    c_fac = cho_factor(M, lower=True, check_finite=False)
    coriolis_vec = C @ qd
    tau_inv = M @ qdd_des + coriolis_vec + g_vec
    qdd_fwd = cho_solve(c_fac, tau_app - coriolis_vec - g_vec, check_finite=False)

    T_ke = 0.5 * float(qd @ (M @ qd))
    E_tot = T_ke + U
    N_pass = M_dot - 2.0 * C
    skew_err = float(np.linalg.norm(N_pass + N_pass.T, ord="fro"))

    free_swing = _integrate_free_swing(model_type, links, gravity, q, qd, fs_dur, fs_samples)

    normalized_inputs: dict[str, Any] = {
        "model_type": model_type,
        "links": links,
        "gravity": gravity,
        "q": q.tolist(),
        "qd": qd.tolist(),
        "qdd_desired": qdd_des.tolist(),
        "tau_applied": tau_app.tolist(),
        "free_swing_duration_s": fs_dur,
        "free_swing_samples": fs_samples,
    }
    result: dict[str, Any] = {
        "model_type": model_type,
        "dof": n_dof,
        "mass_matrix_M": M.tolist(),
        "mass_matrix_eigenvalues": eigs.tolist(),
        "mass_matrix_eig_min": float(eigs[0]),
        "mass_matrix_condition_number": float(eigs[-1] / eigs[0]),
        "mass_matrix_dot": M_dot.tolist(),
        "coriolis_matrix_C": C.tolist(),
        "coriolis_centrifugal_vector": coriolis_vec.tolist(),
        "gravity_vector_g": g_vec.tolist(),
        "passivity_matrix_Mdot_minus_2C": N_pass.tolist(),
        "passivity_skew_symmetry_frob_err": skew_err,
        "kinetic_energy_J": T_ke,
        "potential_energy_J": U,
        "total_energy_J": E_tot,
        "inverse_dynamics_tau": tau_inv.tolist(),
        "forward_dynamics_qdd": qdd_fwd.tolist(),
        "free_swing_energy_conservation": free_swing,
    }
    checks, residuals = _verify_euler_lagrange_witness(normalized_inputs, result)
    return _seal_action_response("euler_lagrange_manipulator_dynamics", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Exact 2D SE(2) Pose-Graph SLAM (Sparse Gauss-Newton / LM)
# ---------------------------------------------------------------------------


def _rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _se2_edge_error_and_jacobians(
    xi: np.ndarray,
    xj: np.ndarray,
    z_ij: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact g2o SE(2) relative-pose edge error e_ij and analytical Jacobians (A_ij, B_ij)."""
    ti = xi[:2]
    tj = xj[:2]
    th_i = float(xi[2])
    th_j = float(xj[2])

    t_ij = z_ij[:2]
    th_ij = float(z_ij[2])

    ci, si = math.cos(th_i), math.sin(th_i)
    Ri_T = np.array([[ci, si], [-si, ci]], dtype=np.float64)
    dRi_T_dth = np.array([[-si, ci], [-ci, -si]], dtype=np.float64)
    Rij_T = _rot2d(-th_ij)

    dt = tj - ti
    e_p = Rij_T @ (Ri_T @ dt - t_ij)
    e_th = _wrap_angle(th_j - th_i - th_ij)
    e = np.array([e_p[0], e_p[1], e_th], dtype=np.float64)

    R_comb = Rij_T @ Ri_T
    A = np.zeros((3, 3), dtype=np.float64)
    A[:2, :2] = -R_comb
    A[:2, 2] = Rij_T @ (dRi_T_dth @ dt)
    A[2, 2] = -1.0

    B = np.zeros((3, 3), dtype=np.float64)
    B[:2, :2] = R_comb
    B[2, 2] = 1.0
    return e, A, B


def _slam_assemble_normal_equations(
    poses: np.ndarray,
    edges: Sequence[Mapping[str, Any]],
    anchor_node: int,
) -> tuple[float, csc_matrix, np.ndarray, float]:
    """Assemble chi2, sparse H_free, b_free, and max individual edge error norm."""
    n_nodes = poses.shape[0]
    free_map: dict[int, int] = {}
    idx_counter = 0
    for nid in range(n_nodes):
        if nid != anchor_node:
            free_map[nid] = idx_counter
            idx_counter += 1
    n_free = 3 * (n_nodes - 1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_free = np.zeros(n_free, dtype=np.float64)
    chi2 = 0.0
    max_e_norm = 0.0

    def _add_block(bi: int, bj: int, mat: np.ndarray) -> None:
        r0 = 3 * bi
        c0 = 3 * bj
        for r in range(3):
            for c in range(3):
                v = float(mat[r, c])
                if v != 0.0:
                    rows.append(r0 + r)
                    cols.append(c0 + c)
                    vals.append(v)

    for edge in edges:
        i = int(edge["i"])
        j = int(edge["j"])
        z = np.asarray(edge["measurement"], dtype=np.float64)
        Om = np.asarray(edge["information"], dtype=np.float64)
        e, A, B = _se2_edge_error_and_jacobians(poses[i], poses[j], z)
        chi2 += float(e @ (Om @ e))
        en = float(np.linalg.norm(e))
        if en > max_e_norm:
            max_e_norm = en

        Om_e = Om @ e
        if i in free_map:
            fi = free_map[i]
            _add_block(fi, fi, A.T @ Om @ A)
            b_free[3 * fi : 3 * fi + 3] += A.T @ Om_e
        if j in free_map:
            fj = free_map[j]
            _add_block(fj, fj, B.T @ Om @ B)
            b_free[3 * fj : 3 * fj + 3] += B.T @ Om_e
        if i in free_map and j in free_map:
            fi = free_map[i]
            fj = free_map[j]
            H_ij = A.T @ Om @ B
            _add_block(fi, fj, H_ij)
            _add_block(fj, fi, H_ij.T)

    H_free = csc_matrix((vals, (rows, cols)), shape=(n_free, n_free), dtype=np.float64)
    return chi2, H_free, b_free, max_e_norm


def _verify_slam_se2_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    init_poses = np.asarray(inputs["initial_poses"], dtype=np.float64)
    opt_poses = np.asarray(result["optimized_poses"], dtype=np.float64)
    edges = inputs["edges"]
    anchor = int(inputs["anchor_node"])

    chi2_0, _, b0_free, _ = _slam_assemble_normal_equations(init_poses, edges, anchor)
    chi2_opt, _, b_opt_free, _ = _slam_assemble_normal_equations(opt_poses, edges, anchor)

    b0_norm = float(np.linalg.norm(b0_free))
    b_opt_norm = float(np.linalg.norm(b_opt_free))
    anchor_err = float(np.linalg.norm(opt_poses[anchor] - init_poses[anchor]))
    chi2_parity = max(
        abs(chi2_0 - float(result["chi2_before"])),
        abs(chi2_opt - float(result["chi2_after"])),
    )

    # Independent finite-difference edge Jacobian check (sample up to 16 edges)
    eps = 1.0e-7
    max_jac_fd_err = 0.0
    step_e = max(1, len(edges) // 16)
    for edge in edges[::step_e]:
        i = int(edge["i"])
        j = int(edge["j"])
        z = np.asarray(edge["measurement"], dtype=np.float64)
        _, A_an, B_an = _se2_edge_error_and_jacobians(opt_poses[i], opt_poses[j], z)
        A_fd = np.zeros((3, 3), dtype=np.float64)
        B_fd = np.zeros((3, 3), dtype=np.float64)
        for k in range(3):
            xip, xim = opt_poses[i].copy(), opt_poses[i].copy()
            xip[k] += eps
            xim[k] -= eps
            ep, _, _ = _se2_edge_error_and_jacobians(xip, opt_poses[j], z)
            em, _, _ = _se2_edge_error_and_jacobians(xim, opt_poses[j], z)
            diff_a = ep - em
            diff_a[2] = _wrap_angle(diff_a[2])
            A_fd[:, k] = diff_a / (2.0 * eps)

            xjp, xjm = opt_poses[j].copy(), opt_poses[j].copy()
            xjp[k] += eps
            xjm[k] -= eps
            ep2, _, _ = _se2_edge_error_and_jacobians(opt_poses[i], xjp, z)
            em2, _, _ = _se2_edge_error_and_jacobians(opt_poses[i], xjm, z)
            diff_b = ep2 - em2
            diff_b[2] = _wrap_angle(diff_b[2])
            B_fd[:, k] = diff_b / (2.0 * eps)

        err_e = max(
            float(np.linalg.norm(A_an - A_fd, ord="fro")),
            float(np.linalg.norm(B_an - B_fd, ord="fro")),
        )
        if err_e > max_jac_fd_err:
            max_jac_fd_err = err_e

    hist = [float(v) for v in result["chi2_history"]]
    monotonic = all(hist[k + 1] <= hist[k] + 1.0e-12 for k in range(len(hist) - 1))
    strict_reduction = (chi2_opt < chi2_0) if b0_norm > 1.0e-8 else (chi2_opt <= chi2_0 + 1.0e-12)

    checks = {
        "chi2_recomputation_parity": chi2_parity < 1.0e-10,
        "monotonic_chi2_reduction": monotonic and strict_reduction,
        "zero_gradient_stationarity": b_opt_norm < 1.0e-9,
        "anchor_pose_fixed": anchor_err < 1.0e-14,
        "edge_jacobian_fd_parity": max_jac_fd_err < 1.0e-6,
    }
    residuals = {
        "chi2_before": chi2_0,
        "chi2_after": chi2_opt,
        "chi2_parity_err": chi2_parity,
        "b_free_initial_norm": b0_norm,
        "b_free_final_norm": b_opt_norm,
        "anchor_pose_err": anchor_err,
        "edge_jacobian_fd_max_err": max_jac_fd_err,
    }
    return checks, residuals


def solve_pose_graph_slam_se2_gauss_newton(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: 2D SE(2) Pose-Graph SLAM with Sparse Damped Gauss-Newton / LM."""
    allowed = frozenset({"poses", "edges", "anchor_node", "max_iters", "step_tol", "grad_tol"})
    _assert_allowed_keys(params, allowed, "pose_graph_slam_se2_gauss_newton")

    raw_poses = params.get("poses")
    if not isinstance(raw_poses, (list, tuple)) or not (2 <= len(raw_poses) <= MAX_SLAM_NODES):
        raise RoboticsOracleError(
            f"Parameter 'poses' must contain between 2 and {MAX_SLAM_NODES} 2D poses [x, y, theta].",
            code="INVALID_SHAPE",
        )
    n_nodes = len(raw_poses)
    init_poses = np.zeros((n_nodes, 3), dtype=np.float64)
    for idx, p in enumerate(raw_poses):
        pv = _assert_float_vector(p, f"poses[{idx}]", length=3)
        init_poses[idx, 0] = pv[0]
        init_poses[idx, 1] = pv[1]
        init_poses[idx, 2] = _wrap_angle(pv[2])

    anchor_node = _assert_strict_int(params.get("anchor_node", 0), "anchor_node", lo=0, hi=n_nodes - 1)
    max_iters = _assert_strict_int(params.get("max_iters", 80), "max_iters", lo=1, hi=MAX_SLAM_ITERS)
    step_tol = _assert_strict_float(params.get("step_tol", 1.0e-10), "step_tol", strictly_gt=0.0, hi=1.0e-3)
    grad_tol = _assert_strict_float(params.get("grad_tol", 1.0e-10), "grad_tol", strictly_gt=0.0, hi=1.0e-4)

    raw_edges = params.get("edges")
    if not isinstance(raw_edges, (list, tuple)) or not (n_nodes - 1 <= len(raw_edges) <= MAX_SLAM_EDGES):
        raise RoboticsOracleError(
            f"Parameter 'edges' must contain between {n_nodes - 1} and {MAX_SLAM_EDGES} constraints.",
            code="INVALID_SHAPE",
        )

    edge_allowed = frozenset({"i", "j", "measurement", "information", "info_diag", "kind"})
    edges: list[dict[str, Any]] = []
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for e_idx, raw_e in enumerate(raw_edges):
        if not isinstance(raw_e, Mapping):
            raise RoboticsOracleError(f"edges[{e_idx}] must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_e, edge_allowed, f"edges[{e_idx}]")
        ni = _assert_strict_int(raw_e.get("i"), f"edges[{e_idx}].i", lo=0, hi=n_nodes - 1)
        nj = _assert_strict_int(raw_e.get("j"), f"edges[{e_idx}].j", lo=0, hi=n_nodes - 1)
        if ni == nj:
            raise RoboticsOracleError(f"edges[{e_idx}] self-loop (i == j == {ni}) rejected.", code="INVALID_EDGE")
        z = _assert_float_vector(raw_e.get("measurement"), f"edges[{e_idx}].measurement", length=3)
        z[2] = _wrap_angle(z[2])
        if raw_e.get("information") is not None:
            Om = _assert_float_matrix(raw_e["information"], f"edges[{e_idx}].information", 3, 3)
            if float(np.linalg.norm(Om - Om.T, ord="fro")) > 1.0e-9:
                raise RoboticsOracleError(f"edges[{e_idx}].information must be symmetric.", code="NON_SPD_INFORMATION")
            Om = 0.5 * (Om + Om.T)
            if float(np.linalg.eigvalsh(Om)[0]) <= 0.0:
                raise RoboticsOracleError(f"edges[{e_idx}].information must be positive definite.", code="NON_SPD_INFORMATION")
        elif raw_e.get("info_diag") is not None:
            d = _assert_float_vector(raw_e["info_diag"], f"edges[{e_idx}].info_diag", length=3, strictly_gt=0.0)
            Om = np.diag(d)
        else:
            Om = np.eye(3, dtype=np.float64)
        kind = _assert_strict_str(raw_e.get("kind", "odometry" if abs(nj - ni) == 1 else "loop_closure"), f"edges[{e_idx}].kind")
        edges.append({"i": ni, "j": nj, "measurement": z, "information": Om.tolist(), "kind": kind})
        adj[ni].append(nj)
        adj[nj].append(ni)

    # Check graph connectivity from anchor_node (prevents gauge singularity)
    visited = {anchor_node}
    stack = [anchor_node]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                stack.append(v)
    if len(visited) != n_nodes:
        raise RoboticsOracleError(
            f"Pose graph is disconnected: only {len(visited)}/{n_nodes} nodes reachable from anchor {anchor_node}.",
            code="DISCONNECTED_POSE_GRAPH",
        )

    free_indices = [nid for nid in range(n_nodes) if nid != anchor_node]
    n_free = 3 * len(free_indices)

    poses = init_poses.copy()
    chi2_cur, H_free, b_free, max_e_cur = _slam_assemble_normal_equations(poses, edges, anchor_node)
    chi2_before = chi2_cur
    chi2_hist = [chi2_cur]
    lam = 1.0e-6
    last_dx_norm = 0.0
    iters_done = 0
    converged = float(np.linalg.norm(b_free)) < grad_tol

    if not converged:
        I_sp = sp_eye(n_free, format="csc", dtype=np.float64)
        for it in range(1, max_iters + 1):
            iters_done = it
            diag_h = np.maximum(H_free.diagonal(), 1.0e-6)
            D_sp = diags(diag_h, format="csc", dtype=np.float64)
            accepted = False
            for _ in range(20):
                H_damp = H_free + lam * D_sp + 1.0e-12 * I_sp
                try:
                    dx = spsolve(H_damp, -b_free)
                except Exception:
                    lam = min(lam * 10.0, 1.0e8)
                    continue
                if not np.all(np.isfinite(dx)):
                    lam = min(lam * 10.0, 1.0e8)
                    continue

                cand = poses.copy()
                for k, nid in enumerate(free_indices):
                    cand[nid, 0] += float(dx[3 * k])
                    cand[nid, 1] += float(dx[3 * k + 1])
                    cand[nid, 2] = _wrap_angle(float(cand[nid, 2]) + float(dx[3 * k + 2]))

                chi2_cand, H_cand, b_cand, max_e_cand = _slam_assemble_normal_equations(cand, edges, anchor_node)
                if chi2_cand <= chi2_cur + 1.0e-14:
                    poses = cand
                    chi2_cur, H_free, b_free, max_e_cur = chi2_cand, H_cand, b_cand, max_e_cand
                    chi2_hist.append(chi2_cur)
                    last_dx_norm = float(np.linalg.norm(dx))
                    lam = max(lam * 0.1, 1.0e-12)
                    accepted = True
                    break
                lam = min(lam * 8.0, 1.0e8)

            b_norm = float(np.linalg.norm(b_free))
            if b_norm < grad_tol and last_dx_norm < step_tol:
                converged = True
                break
            if b_norm < 1.0e-11:
                converged = True
                break
            if not accepted:
                break

    b_final_norm = float(np.linalg.norm(b_free))
    if not converged and b_final_norm < 1.0e-9:
        converged = True
    if not converged:
        raise RoboticsOracleError(
            f"SE(2) Pose-Graph SLAM failed to reach stationarity (||b_free||={b_final_norm:.3e}, ||dx||={last_dx_norm:.3e}).",
            code="SLAM_CONVERGENCE_FAILED",
        )

    reduction_ratio = (chi2_cur / chi2_before) if chi2_before > 1.0e-15 else 0.0
    n_loop = sum(1 for e in edges if e["kind"] != "odometry")

    normalized_inputs: dict[str, Any] = {
        "initial_poses": init_poses.tolist(),
        "edges": edges,
        "anchor_node": anchor_node,
        "max_iters": max_iters,
        "step_tol": step_tol,
        "grad_tol": grad_tol,
    }
    result: dict[str, Any] = {
        "num_nodes": n_nodes,
        "num_edges": len(edges),
        "num_loop_closures": n_loop,
        "anchor_node": anchor_node,
        "optimized_poses": poses.tolist(),
        "chi2_before": chi2_before,
        "chi2_after": chi2_cur,
        "chi2_reduction_ratio": reduction_ratio,
        "chi2_history": chi2_hist,
        "iterations": iters_done,
        "final_step_norm": last_dx_norm,
        "final_gradient_norm": b_final_norm,
        "max_edge_error_norm": max_e_cur,
        "converged": converged,
    }
    checks, residuals = _verify_slam_se2_witness(normalized_inputs, result)
    return _seal_action_response("pose_graph_slam_se2_gauss_newton", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Admissible A* Grid/Graph Planner & Minimum-Jerk / Minimum-Snap
#    Piecewise Polynomial Trajectory Generator
# ---------------------------------------------------------------------------


def _grid_neighbors(
    grid: list[list[int]],
    r: int,
    c: int,
    connectivity: int,
    allow_corner_cutting: bool,
) -> list[tuple[tuple[int, int], float]]:
    rows = len(grid)
    cols = len(grid[0])
    out: list[tuple[tuple[int, int], float]] = []
    # 4-connected orthogonal moves
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
            out.append(((nr, nc), 1.0))
    if connectivity == 8:
        sq2 = math.sqrt(2.0)
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                if allow_corner_cutting or (grid[r + dr][c] == 0 and grid[r][c + dc] == 0):
                    out.append(((nr, nc), sq2))
    return out


def _grid_heuristic(a: tuple[int, int], b: tuple[int, int], connectivity: int) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if connectivity == 4:
        return float(dr + dc)
    # Exact octile distance: tightest admissible & consistent heuristic for 8-connected grid
    return float(max(dr, dc)) + (math.sqrt(2.0) - 1.0) * float(min(dr, dc))


def _run_grid_search(
    grid: list[list[int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    connectivity: int,
    allow_corner_cutting: bool,
    *,
    use_heuristic: bool,
) -> dict[str, Any]:
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()
    h0 = _grid_heuristic(start, goal, connectivity) if use_heuristic else 0.0
    pq: list[tuple[float, float, tuple[int, int]]] = [(h0, 0.0, start)]
    expanded = 0

    while pq:
        _, g_cur, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == goal:
            path: list[list[int]] = []
            cur = goal
            while True:
                path.append([cur[0], cur[1]])
                if cur == start:
                    break
                cur = parent[cur]
            path.reverse()
            return {
                "path_found": True,
                "path_cells": path,
                "cost_cells": g_cur,
                "nodes_expanded": expanded,
            }
        for v, w in _grid_neighbors(grid, u[0], u[1], connectivity, allow_corner_cutting):
            if v in closed:
                continue
            cand = g_cur + w
            if cand < g_score.get(v, float("inf")) - 1.0e-15:
                g_score[v] = cand
                parent[v] = u
                h = _grid_heuristic(v, goal, connectivity) if use_heuristic else 0.0
                heapq.heappush(pq, (cand + h, cand, v))

    return {
        "path_found": False,
        "path_cells": [],
        "cost_cells": None,
        "nodes_expanded": expanded,
    }


def _run_graph_search(
    coords: dict[str, tuple[float, float]],
    adj: dict[str, list[tuple[str, float]]],
    start: str,
    goal: str,
    *,
    use_heuristic: bool,
) -> dict[str, Any]:
    def h_fn(u: str) -> float:
        if not use_heuristic:
            return 0.0
        ux, uy = coords[u]
        gx, gy = coords[goal]
        return math.hypot(ux - gx, uy - gy)

    g_score: dict[str, float] = {start: 0.0}
    parent: dict[str, str] = {}
    closed: set[str] = set()
    pq: list[tuple[float, float, str]] = [(h_fn(start), 0.0, start)]
    expanded = 0

    while pq:
        _, g_cur, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == goal:
            path: list[str] = []
            cur = goal
            while True:
                path.append(cur)
                if cur == start:
                    break
                cur = parent[cur]
            path.reverse()
            return {
                "path_found": True,
                "path_nodes": path,
                "cost": g_cur,
                "nodes_expanded": expanded,
            }
        for v, w in adj[u]:
            if v in closed:
                continue
            cand = g_cur + w
            if cand < g_score.get(v, float("inf")) - 1.0e-15:
                g_score[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand + h_fn(v), cand, v))

    return {
        "path_found": False,
        "path_nodes": [],
        "cost": None,
        "nodes_expanded": expanded,
    }


def _poly_deriv_basis(u: float, degree: int, deriv_order: int, T_seg: float) -> np.ndarray:
    """Evaluate d^m/dt^m [1, u, u^2, ..., u^degree] where u = t / T_seg."""
    row = np.zeros(degree + 1, dtype=np.float64)
    scale = 1.0 / (T_seg ** deriv_order) if deriv_order > 0 else 1.0
    for p in range(deriv_order, degree + 1):
        coeff = 1.0
        for j in range(deriv_order):
            coeff *= float(p - j)
        row[p] = coeff * (u ** (p - deriv_order)) * scale
    return row


def _poly_hessian_segment(degree: int, r: int, T_seg: float) -> np.ndarray:
    """Exact integral Q_k = int_0^{T_k} (d^r p / dt^r)^2 dt in normalized basis u = t / T_k."""
    n_c = degree + 1
    Q = np.zeros((n_c, n_c), dtype=np.float64)
    scale = 1.0 / (T_seg ** (2 * r - 1))
    for i in range(r, n_c):
        ci = 1.0
        for m in range(r):
            ci *= float(i - m)
        for j in range(r, n_c):
            cj = 1.0
            for m in range(r):
                cj *= float(j - m)
            power = (i - r) + (j - r) + 1
            Q[i, j] = ci * cj * scale / float(power)
    return Q


def _solve_min_deriv_1d(
    waypoints_1d: np.ndarray,
    segment_times: np.ndarray,
    r: int,
    start_derivs: np.ndarray,
    end_derivs: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Solve exact normalized-time 2r*M linear BVP for minimum r-th derivative piecewise polynomial
    (r=3 -> quintic minimum-jerk C^4; r=4 -> septic minimum-snap C^6)."""
    M = len(segment_times)
    n_c = 2 * r
    deg = n_c - 1
    N_tot = M * n_c
    A = np.zeros((N_tot, N_tot), dtype=np.float64)
    b = np.zeros(N_tot, dtype=np.float64)
    row_idx = 0

    # 1. Start boundary conditions: derivatives 0 .. r-1 at u=0 of segment 0
    A[row_idx, 0:n_c] = _poly_deriv_basis(0.0, deg, 0, float(segment_times[0]))
    b[row_idx] = float(waypoints_1d[0])
    row_idx += 1
    for d_ord in range(1, r):
        A[row_idx, 0:n_c] = _poly_deriv_basis(0.0, deg, d_ord, float(segment_times[0]))
        b[row_idx] = float(start_derivs[d_ord - 1])
        row_idx += 1

    # 2. End boundary conditions: derivatives 0 .. r-1 at u=1 of segment M-1
    off_last = (M - 1) * n_c
    A[row_idx, off_last : off_last + n_c] = _poly_deriv_basis(1.0, deg, 0, float(segment_times[M - 1]))
    b[row_idx] = float(waypoints_1d[M])
    row_idx += 1
    for d_ord in range(1, r):
        A[row_idx, off_last : off_last + n_c] = _poly_deriv_basis(1.0, deg, d_ord, float(segment_times[M - 1]))
        b[row_idx] = float(end_derivs[d_ord - 1])
        row_idx += 1

    # 3. Interior waypoints k = 1 .. M-1: pinned positions + C^{2r-2} continuity
    for k in range(1, M):
        off_l = (k - 1) * n_c
        off_r = k * n_c
        Tl = float(segment_times[k - 1])
        Tr = float(segment_times[k])
        # Position on both sides
        A[row_idx, off_l : off_l + n_c] = _poly_deriv_basis(1.0, deg, 0, Tl)
        b[row_idx] = float(waypoints_1d[k])
        row_idx += 1
        A[row_idx, off_r : off_r + n_c] = _poly_deriv_basis(0.0, deg, 0, Tr)
        b[row_idx] = float(waypoints_1d[k])
        row_idx += 1
        # Continuity of derivatives 1 .. 2r-2 (yields exact KKT global optimum!)
        for d_ord in range(1, 2 * r - 1):
            A[row_idx, off_l : off_l + n_c] = _poly_deriv_basis(1.0, deg, d_ord, Tl)
            A[row_idx, off_r : off_r + n_c] = -_poly_deriv_basis(0.0, deg, d_ord, Tr)
            b[row_idx] = 0.0
            row_idx += 1

    # Row-equilibrated solve + 1-step iterative refinement for full float64 precision
    row_norms = np.maximum(np.linalg.norm(A, axis=1), 1.0e-15)
    A_eq = A / row_norms[:, None]
    b_eq = b / row_norms
    c_norm = np.linalg.solve(A_eq, b_eq)
    res_eq = b_eq - A_eq @ c_norm
    c_norm = c_norm + np.linalg.solve(A_eq, res_eq)
    # Compute exact integrated squared r-th derivative cost
    cost = 0.0
    for k in range(M):
        ck = c_norm[k * n_c : (k + 1) * n_c]
        Qk = _poly_hessian_segment(deg, r, float(segment_times[k]))
        cost += float(ck @ (Qk @ ck))
    return c_norm.reshape(M, n_c), cost


def _eval_piecewise_poly_deriv(
    coeffs_norm: np.ndarray,
    segment_times: np.ndarray,
    seg_idx: int,
    tau: float,
    deriv_order: int,
) -> np.ndarray:
    """Evaluate deriv_order-th time derivative across all spatial dims at local time tau in segment seg_idx."""
    # coeffs_norm shape: (dim, M, n_c)
    deg = coeffs_norm.shape[2] - 1
    T_k = float(segment_times[seg_idx])
    u = tau / T_k
    basis = _poly_deriv_basis(u, deg, deriv_order, T_k)
    return coeffs_norm[:, seg_idx, :] @ basis


def _trajectory_peak_bounds(
    coeffs_norm: np.ndarray,
    segment_times: np.ndarray,
    samples_per_seg: int = 200,
) -> dict[str, Any]:
    """Compute exact peak speed, acceleration, jerk across all segments (dense sampling + exact 1D roots)."""
    dim, M, n_c = coeffs_norm.shape
    deg = n_c - 1
    max_vel = 0.0
    max_acc = 0.0
    max_jerk = 0.0
    t_vel = 0.0
    t_acc = 0.0
    t_cum = 0.0

    for k in range(M):
        Tk = float(segment_times[k])
        us = list(np.linspace(0.0, 1.0, samples_per_seg + 1))
        # Also include exact stationary points of each coordinate's v(u), a(u) via polynomial roots
        for d_idx in range(dim):
            c = coeffs_norm[d_idx, k, :]
            # d/du of velocity -> 2nd derivative in u; d/du of accel -> 3rd derivative in u
            for drv in (2, 3):
                if deg >= drv:
                    p_drv = np.array(
                        [c[p] * math.prod(range(p, p - drv, -1)) for p in range(drv, deg + 1)],
                        dtype=np.float64,
                    )[::-1]
                    if np.max(np.abs(p_drv)) > 1.0e-15:
                        roots = np.roots(p_drv)
                        for rt in roots:
                            if abs(rt.imag) < 1.0e-9 and 0.0 <= rt.real <= 1.0:
                                us.append(float(rt.real))

        for u in us:
            tau = u * Tk
            v = _eval_piecewise_poly_deriv(coeffs_norm, segment_times, k, tau, 1)
            a = _eval_piecewise_poly_deriv(coeffs_norm, segment_times, k, tau, 2)
            j = _eval_piecewise_poly_deriv(coeffs_norm, segment_times, k, tau, 3)
            vn = float(np.linalg.norm(v))
            an = float(np.linalg.norm(a))
            jn = float(np.linalg.norm(j))
            if vn > max_vel:
                max_vel = vn
                t_vel = t_cum + tau
            if an > max_acc:
                max_acc = an
                t_acc = t_cum + tau
            if jn > max_jerk:
                max_jerk = jn
        t_cum += Tk

    return {
        "max_velocity": max_vel,
        "time_of_max_velocity_s": t_vel,
        "max_acceleration": max_acc,
        "time_of_max_acceleration_s": t_acc,
        "max_jerk": max_jerk,
    }


def _verify_astar_and_trajectory_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # Part A: A* vs Dijkstra optimality & zero obstacle collision
    if "grid" in inputs:
        grid = inputs["grid"]
        start = (int(inputs["start"][0]), int(inputs["start"][1]))
        goal = (int(inputs["goal"][0]), int(inputs["goal"][1]))
        conn = int(inputs["connectivity"])
        cut = bool(inputs["allow_corner_cutting"])
        res_m = float(inputs["resolution_m"])
        dijk = _run_grid_search(grid, start, goal, conn, cut, use_heuristic=False)
        pl = result["path_planning"]

        found_parity = bool(pl["path_found"]) == bool(dijk["path_found"])
        checks["astar_reachability_matches_dijkstra"] = found_parity
        if pl["path_found"] and dijk["path_found"]:
            cells = pl["path_cells"]
            collision_free = all(grid[r][c] == 0 for r, c in cells)
            endpoints_ok = (cells[0] == [start[0], start[1]]) and (cells[-1] == [goal[0], goal[1]])
            edge_sum = 0.0
            steps_valid = True
            for k in range(len(cells) - 1):
                r0, c0 = cells[k]
                r1, c1 = cells[k + 1]
                dr, dc = abs(r1 - r0), abs(c1 - c0)
                if conn == 4 and (dr + dc != 1):
                    steps_valid = False
                    break
                if conn == 8 and (max(dr, dc) != 1):
                    steps_valid = False
                    break
                if dr == 1 and dc == 1 and not cut:
                    if grid[r1][c0] != 0 or grid[r0][c1] != 0:
                        steps_valid = False
                        break
                edge_sum += math.hypot(dr, dc)
            cost_err = abs(float(pl["cost_astar"]) - float(dijk["cost_cells"]) * res_m)
            sum_err = abs(float(pl["cost_astar"]) - edge_sum * res_m)
            checks["astar_equals_dijkstra_optimal_cost"] = cost_err < 1.0e-11
            checks["astar_path_collision_free_and_valid_steps"] = collision_free and endpoints_ok and steps_valid and sum_err < 1.0e-11
            residuals["astar_vs_dijkstra_cost_err"] = cost_err
            residuals["astar_edge_sum_err"] = sum_err

    elif "graph" in inputs:
        g_in = inputs["graph"]
        coords = {str(k): (float(v[0]), float(v[1])) for k, v in g_in["nodes"].items()}
        adj: dict[str, list[tuple[str, float]]] = {k: [] for k in coords}
        edge_map: dict[tuple[str, str], float] = {}
        for e in g_in["edges"]:
            u, v, w = str(e["u"]), str(e["v"]), float(e["cost"])
            adj[u].append((v, w))
            edge_map[(u, v)] = min(edge_map.get((u, v), float("inf")), w)
            if not bool(g_in["directed"]):
                adj[v].append((u, w))
                edge_map[(v, u)] = min(edge_map.get((v, u), float("inf")), w)
        dijk = _run_graph_search(coords, adj, str(g_in["start"]), str(g_in["goal"]), use_heuristic=False)
        pl = result["path_planning"]
        found_parity = bool(pl["path_found"]) == bool(dijk["path_found"])
        checks["astar_reachability_matches_dijkstra"] = found_parity
        if pl["path_found"] and dijk["path_found"]:
            nodes_p = pl["path_nodes"]
            endpoints_ok = nodes_p[0] == g_in["start"] and nodes_p[-1] == g_in["goal"]
            edge_sum = 0.0
            steps_valid = True
            for k in range(len(nodes_p) - 1):
                key = (nodes_p[k], nodes_p[k + 1])
                if key not in edge_map:
                    steps_valid = False
                    break
                edge_sum += edge_map[key]
            cost_err = abs(float(pl["cost_astar"]) - float(dijk["cost"]))
            sum_err = abs(float(pl["cost_astar"]) - edge_sum)
            checks["astar_equals_dijkstra_optimal_cost"] = cost_err < 1.0e-11
            checks["astar_graph_path_valid"] = endpoints_ok and steps_valid and sum_err < 1.0e-11
            residuals["astar_vs_dijkstra_cost_err"] = cost_err
            residuals["astar_edge_sum_err"] = sum_err

    # Part B: Minimum-Jerk / Minimum-Snap polynomial witness
    if "trajectory" in result and result["trajectory"] is not None:
        tr = result["trajectory"]
        r = int(tr["derivative_order_r"])
        n_c = 2 * r
        deg = n_c - 1
        wps = np.asarray(tr["waypoints"], dtype=np.float64)  # (M+1, dim)
        seg_t = np.asarray(tr["segment_times"], dtype=np.float64)  # (M,)
        coeffs = np.asarray(tr["coefficients_normalized"], dtype=np.float64)  # (dim, M, n_c)
        M = len(seg_t)
        dim = wps.shape[1]

        t_in = inputs["trajectory_spec"]
        start_d = np.asarray(t_in["start_derivatives"], dtype=np.float64)  # (r-1, dim)
        end_d = np.asarray(t_in["end_derivatives"], dtype=np.float64)  # (r-1, dim)

        max_bc_err = 0.0
        max_cont_err = 0.0
        max_kkt_err = 0.0

        # Check start/end position & derivative BCs
        p0 = _eval_piecewise_poly_deriv(coeffs, seg_t, 0, 0.0, 0)
        pM = _eval_piecewise_poly_deriv(coeffs, seg_t, M - 1, float(seg_t[M - 1]), 0)
        max_bc_err = max(max_bc_err, float(np.linalg.norm(p0 - wps[0])), float(np.linalg.norm(pM - wps[M])))
        for d_ord in range(1, r):
            d0 = _eval_piecewise_poly_deriv(coeffs, seg_t, 0, 0.0, d_ord)
            dM = _eval_piecewise_poly_deriv(coeffs, seg_t, M - 1, float(seg_t[M - 1]), d_ord)
            max_bc_err = max(
                max_bc_err,
                float(np.linalg.norm(d0 - start_d[d_ord - 1])),
                float(np.linalg.norm(dM - end_d[d_ord - 1])),
            )

        # Check interior waypoint pinning & C^{2r-2} continuity
        for k in range(1, M):
            pl_k = _eval_piecewise_poly_deriv(coeffs, seg_t, k - 1, float(seg_t[k - 1]), 0)
            pr_k = _eval_piecewise_poly_deriv(coeffs, seg_t, k, 0.0, 0)
            max_bc_err = max(max_bc_err, float(np.linalg.norm(pl_k - wps[k])), float(np.linalg.norm(pr_k - wps[k])))
            for d_ord in range(1, 2 * r - 1):
                dl = _eval_piecewise_poly_deriv(coeffs, seg_t, k - 1, float(seg_t[k - 1]), d_ord)
                dr = _eval_piecewise_poly_deriv(coeffs, seg_t, k, 0.0, d_ord)
                max_cont_err = max(max_cont_err, float(np.linalg.norm(dl - dr)))

        # Independent KKT nullspace optimality witness for min c^T Q c s.t. A_eq c = b_eq
        # Equality constraints: start BCs (r), end BCs (r), interior positions (2*(M-1)), interior C^{r-1} continuity ((r-1)*(M-1))
        N_tot = M * n_c
        Q_big = np.zeros((N_tot, N_tot), dtype=np.float64)
        for k in range(M):
            Q_big[k * n_c : (k + 1) * n_c, k * n_c : (k + 1) * n_c] = _poly_hessian_segment(deg, r, float(seg_t[k]))

        n_eq = 2 * r + (M - 1) * (r + 1)
        A_eq = np.zeros((n_eq, N_tot), dtype=np.float64)
        rr = 0
        for d_ord in range(r):
            A_eq[rr, 0:n_c] = _poly_deriv_basis(0.0, deg, d_ord, float(seg_t[0]))
            rr += 1
        off_last = (M - 1) * n_c
        for d_ord in range(r):
            A_eq[rr, off_last : off_last + n_c] = _poly_deriv_basis(1.0, deg, d_ord, float(seg_t[M - 1]))
            rr += 1
        for k in range(1, M):
            off_l = (k - 1) * n_c
            off_r = k * n_c
            Tl, Tr = float(seg_t[k - 1]), float(seg_t[k])
            A_eq[rr, off_l : off_l + n_c] = _poly_deriv_basis(1.0, deg, 0, Tl)
            rr += 1
            A_eq[rr, off_r : off_r + n_c] = _poly_deriv_basis(0.0, deg, 0, Tr)
            rr += 1
            for d_ord in range(1, r):
                A_eq[rr, off_l : off_l + n_c] = _poly_deriv_basis(1.0, deg, d_ord, Tl)
                A_eq[rr, off_r : off_r + n_c] = -_poly_deriv_basis(0.0, deg, d_ord, Tr)
                rr += 1

        # Nullspace of A_eq via SVD
        _, s_eq, Vt_eq = np.linalg.svd(A_eq, full_matrices=True)
        rank_eq = int(np.sum(s_eq > 1.0e-12 * max(1.0, float(s_eq[0]))))
        Z = Vt_eq[rank_eq:, :].T  # N_tot x null_dim
        recomp_cost = 0.0
        for d_idx in range(dim):
            c_vec = coeffs[d_idx].reshape(N_tot)
            grad_q = Q_big @ c_vec
            recomp_cost += float(c_vec @ grad_q)
            if Z.shape[1] > 0:
                proj = Z.T @ grad_q
                rel = float(np.linalg.norm(proj)) / max(1.0, float(np.linalg.norm(grad_q)))
                if rel > max_kkt_err:
                    max_kkt_err = rel

        cost_parity_err = abs(recomp_cost - float(tr["objective_cost"])) / max(1.0, abs(recomp_cost))
        peaks_re = _trajectory_peak_bounds(coeffs, seg_t, samples_per_seg=100)
        peak_vel_parity = abs(peaks_re["max_velocity"] - float(tr["peaks"]["max_velocity"])) / max(1.0, peaks_re["max_velocity"])

        checks["trajectory_boundary_conditions_exact"] = max_bc_err < 1.0e-11
        checks["trajectory_continuity_exact"] = max_cont_err < 1.0e-11
        checks["trajectory_kkt_optimality_exact"] = max_kkt_err < 1.0e-9
        checks["trajectory_cost_and_peak_parity"] = cost_parity_err < 1.0e-11 and peak_vel_parity < 1.0e-3

        residuals["trajectory_bc_max_err"] = max_bc_err
        residuals["trajectory_continuity_max_err"] = max_cont_err
        residuals["trajectory_kkt_nullspace_rel_err"] = max_kkt_err
        residuals["trajectory_cost_rel_err"] = cost_parity_err

    return checks, residuals


def _simplify_collinear_waypoints(pts: list[list[float]]) -> list[list[float]]:
    """Remove strictly collinear intermediate grid cells before polynomial fitting."""
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for k in range(1, len(pts) - 1):
        v1 = (pts[k][0] - out[-1][0], pts[k][1] - out[-1][1])
        v2 = (pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1])
        cross = abs(v1[0] * v2[1] - v1[1] * v2[0])
        if cross > 1.0e-12:
            out.append(pts[k])
    out.append(pts[-1])
    return out


def solve_astar_and_minimum_snap_trajectory(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Exact Admissible A* Grid/Graph Planner & Minimum-Jerk/Snap Trajectory."""
    allowed = frozenset(
        {
            "grid",
            "start",
            "goal",
            "connectivity",
            "allow_corner_cutting",
            "resolution_m",
            "graph",
            "trajectory",
            "waypoints",
            "segment_times",
            "total_time_s",
            "order",
            "start_velocity",
            "end_velocity",
            "start_acceleration",
            "end_acceleration",
            "start_jerk",
            "end_jerk",
            "max_velocity",
            "max_acceleration",
            "fit_trajectory_to_astar",
        }
    )
    _assert_allowed_keys(params, allowed, "astar_and_minimum_snap_trajectory")

    has_grid = params.get("grid") is not None
    has_graph = params.get("graph") is not None
    has_traj_sub = params.get("trajectory") is not None
    has_waypoints = params.get("waypoints") is not None

    if has_grid and has_graph:
        raise RoboticsOracleError("Provide either 'grid' or 'graph', not both.", code="CONFLICTING_PARAMETERS")
    if not (has_grid or has_graph or has_traj_sub or has_waypoints):
        raise RoboticsOracleError(
            "Provide at least one of 'grid', 'graph', 'waypoints', or 'trajectory'.",
            code="MISSING_PARAMETER",
        )

    normalized_inputs: dict[str, Any] = {}
    path_res: dict[str, Any] | None = None
    derived_waypoints: list[list[float]] | None = None

    # --- Part A: A* Planning ---
    if has_grid:
        raw_grid = params["grid"]
        if not isinstance(raw_grid, (list, tuple)) or not (1 <= len(raw_grid) <= MAX_GRID_DIM):
            raise RoboticsOracleError(f"'grid' rows must be in [1, {MAX_GRID_DIM}].", code="INVALID_SHAPE")
        rows = len(raw_grid)
        first_row = raw_grid[0]
        if not isinstance(first_row, (list, tuple)) or not (1 <= len(first_row) <= MAX_GRID_DIM):
            raise RoboticsOracleError(f"'grid' cols must be in [1, {MAX_GRID_DIM}].", code="INVALID_SHAPE")
        cols = len(first_row)
        grid: list[list[int]] = []
        for r_idx, row in enumerate(raw_grid):
            if not isinstance(row, (list, tuple)) or len(row) != cols:
                raise RoboticsOracleError(f"grid[{r_idx}] must have length {cols}.", code="INVALID_SHAPE")
            grid.append([_assert_strict_int(v, f"grid[{r_idx}][{c_idx}]", lo=0, hi=1) for c_idx, v in enumerate(row)])

        raw_start = params.get("start")
        raw_goal = params.get("goal")
        if not isinstance(raw_start, (list, tuple)) or len(raw_start) != 2:
            raise RoboticsOracleError("'start' must be [row, col].", code="MISSING_PARAMETER")
        if not isinstance(raw_goal, (list, tuple)) or len(raw_goal) != 2:
            raise RoboticsOracleError("'goal' must be [row, col].", code="MISSING_PARAMETER")
        sr = _assert_strict_int(raw_start[0], "start[0]", lo=0, hi=rows - 1)
        sc = _assert_strict_int(raw_start[1], "start[1]", lo=0, hi=cols - 1)
        gr = _assert_strict_int(raw_goal[0], "goal[0]", lo=0, hi=rows - 1)
        gc = _assert_strict_int(raw_goal[1], "goal[1]", lo=0, hi=cols - 1)
        if grid[sr][sc] != 0:
            raise RoboticsOracleError("Start cell is occupied by an obstacle.", code="START_IN_OBSTACLE")
        if grid[gr][gc] != 0:
            raise RoboticsOracleError("Goal cell is occupied by an obstacle.", code="GOAL_IN_OBSTACLE")

        conn = _assert_strict_int(params.get("connectivity", 8), "connectivity")
        if conn not in (4, 8):
            raise RoboticsOracleError("Parameter 'connectivity' must be 4 or 8.", code="INVALID_CHOICE")
        cut = _assert_strict_bool(params.get("allow_corner_cutting", False), "allow_corner_cutting")
        res_m = _assert_strict_float(params.get("resolution_m", 1.0), "resolution_m", strictly_gt=0.0, hi=1000.0)

        astar_out = _run_grid_search(grid, (sr, sc), (gr, gc), conn, cut, use_heuristic=True)
        dijk_out = _run_grid_search(grid, (sr, sc), (gr, gc), conn, cut, use_heuristic=False)

        world_pts = [[float(c) * res_m, float(r) * res_m] for r, c in astar_out["path_cells"]]
        cost_astar = float(astar_out["cost_cells"]) * res_m if astar_out["path_found"] else None
        cost_dijk = float(dijk_out["cost_cells"]) * res_m if dijk_out["path_found"] else None

        normalized_inputs["grid"] = grid
        normalized_inputs["start"] = [sr, sc]
        normalized_inputs["goal"] = [gr, gc]
        normalized_inputs["connectivity"] = conn
        normalized_inputs["allow_corner_cutting"] = cut
        normalized_inputs["resolution_m"] = res_m

        path_res = {
            "planner_type": "grid_2d",
            "connectivity": conn,
            "allow_corner_cutting": cut,
            "resolution_m": res_m,
            "path_found": astar_out["path_found"],
            "path_cells": astar_out["path_cells"],
            "path_world_xy": world_pts,
            "cost_astar": cost_astar,
            "cost_dijkstra": cost_dijk,
            "nodes_expanded_astar": astar_out["nodes_expanded"],
            "nodes_expanded_dijkstra": dijk_out["nodes_expanded"],
            "zero_obstacle_collisions": True,
        }
        if astar_out["path_found"] and len(world_pts) >= 2:
            derived_waypoints = _simplify_collinear_waypoints(world_pts)

    elif has_graph:
        g = params["graph"]
        if not isinstance(g, Mapping):
            raise RoboticsOracleError("'graph' must be a dict.", code="INVALID_TYPE")
        _assert_allowed_keys(g, frozenset({"nodes", "edges", "start", "goal", "directed"}), "graph")
        raw_nodes = g.get("nodes")
        if not isinstance(raw_nodes, Mapping) or not (2 <= len(raw_nodes) <= MAX_GRAPH_NODES):
            raise RoboticsOracleError(f"graph.nodes must have 2..{MAX_GRAPH_NODES} nodes.", code="INVALID_SHAPE")
        coords: dict[str, tuple[float, float]] = {}
        nodes_norm: dict[str, list[float]] = {}
        for k, v in raw_nodes.items():
            name = _assert_strict_str(k, "graph.nodes key")
            xy = _assert_float_vector(v, f"graph.nodes[{name}]", length=2)
            coords[name] = (xy[0], xy[1])
            nodes_norm[name] = xy

        directed = _assert_strict_bool(g.get("directed", False), "graph.directed")
        start_n = _assert_strict_str(g.get("start"), "graph.start")
        goal_n = _assert_strict_str(g.get("goal"), "graph.goal")
        if start_n not in coords or goal_n not in coords:
            raise RoboticsOracleError("graph.start and graph.goal must exist in graph.nodes.", code="INVALID_CHOICE")

        raw_edges = g.get("edges")
        if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) == 0:
            raise RoboticsOracleError("graph.edges must be a non-empty list.", code="INVALID_SHAPE")
        adj: dict[str, list[tuple[str, float]]] = {k: [] for k in coords}
        edges_norm: list[dict[str, Any]] = []
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, Mapping):
                raise RoboticsOracleError(f"graph.edges[{idx}] must be a dict.", code="INVALID_TYPE")
            _assert_allowed_keys(e, frozenset({"u", "v", "cost"}), f"graph.edges[{idx}]")
            u = _assert_strict_str(e.get("u"), f"graph.edges[{idx}].u")
            v = _assert_strict_str(e.get("v"), f"graph.edges[{idx}].v")
            if u not in coords or v not in coords:
                raise RoboticsOracleError(f"graph.edges[{idx}] references unknown node.", code="INVALID_EDGE")
            dist_uv = math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1])
            cost = _assert_strict_float(e.get("cost", dist_uv), f"graph.edges[{idx}].cost", strictly_gt=0.0)
            if cost < dist_uv - 1.0e-12:
                raise RoboticsOracleError(
                    f"graph.edges[{idx}] cost ({cost}) < Euclidean distance ({dist_uv}); violates heuristic admissibility.",
                    code="INADMISSIBLE_EDGE_COST",
                )
            adj[u].append((v, cost))
            if not directed:
                adj[v].append((u, cost))
            edges_norm.append({"u": u, "v": v, "cost": cost})

        astar_out = _run_graph_search(coords, adj, start_n, goal_n, use_heuristic=True)
        dijk_out = _run_graph_search(coords, adj, start_n, goal_n, use_heuristic=False)

        normalized_inputs["graph"] = {
            "nodes": nodes_norm,
            "edges": edges_norm,
            "start": start_n,
            "goal": goal_n,
            "directed": directed,
        }
        world_pts = [nodes_norm[nid] for nid in astar_out["path_nodes"]]
        path_res = {
            "planner_type": "weighted_graph",
            "directed": directed,
            "path_found": astar_out["path_found"],
            "path_nodes": astar_out["path_nodes"],
            "path_world_xy": world_pts,
            "cost_astar": astar_out["cost"],
            "cost_dijkstra": dijk_out["cost"],
            "nodes_expanded_astar": astar_out["nodes_expanded"],
            "nodes_expanded_dijkstra": dijk_out["nodes_expanded"],
        }
        if astar_out["path_found"] and len(world_pts) >= 2:
            derived_waypoints = _simplify_collinear_waypoints(world_pts)

    # --- Part B: Minimum-Jerk / Minimum-Snap Trajectory ---
    fit_to_astar = _assert_strict_bool(params.get("fit_trajectory_to_astar", False), "fit_trajectory_to_astar")
    traj_res: dict[str, Any] | None = None

    if has_traj_sub or has_waypoints or (fit_to_astar and derived_waypoints is not None):
        tsrc: Mapping[str, Any] = params["trajectory"] if has_traj_sub else params
        if not isinstance(tsrc, Mapping):
            raise RoboticsOracleError("'trajectory' must be a dict.", code="INVALID_TYPE")
        if has_traj_sub:
            _assert_allowed_keys(
                tsrc,
                frozenset(
                    {
                        "waypoints",
                        "segment_times",
                        "total_time_s",
                        "order",
                        "start_velocity",
                        "end_velocity",
                        "start_acceleration",
                        "end_acceleration",
                        "start_jerk",
                        "end_jerk",
                        "max_velocity",
                        "max_acceleration",
                    }
                ),
                "trajectory",
            )

        raw_wps = tsrc.get("waypoints") if tsrc.get("waypoints") is not None else derived_waypoints
        if not isinstance(raw_wps, (list, tuple)) or not (2 <= len(raw_wps) <= MAX_TRAJ_WAYPOINTS):
            raise RoboticsOracleError(
                f"Trajectory requires between 2 and {MAX_TRAJ_WAYPOINTS} waypoints.",
                code="INVALID_SHAPE",
            )
        dim = len(raw_wps[0]) if isinstance(raw_wps[0], (list, tuple)) else 0
        if dim not in (1, 2, 3):
            raise RoboticsOracleError("Each trajectory waypoint must have dimension 1, 2, or 3.", code="INVALID_SHAPE")
        wps = np.array(
            [_assert_float_vector(w, f"waypoints[{i}]", length=dim) for i, w in enumerate(raw_wps)],
            dtype=np.float64,
        )
        M = wps.shape[0] - 1

        order = _assert_strict_str(
            tsrc.get("order", "min_snap"),
            "order",
            choices=("min_jerk", "min_snap"),
            lower=True,
        )
        r = 3 if order == "min_jerk" else 4
        deg = 2 * r - 1

        if tsrc.get("segment_times") is not None:
            seg_t = np.array(
                _assert_float_vector(tsrc["segment_times"], "segment_times", length=M, strictly_gt=0.0, hi=1000.0),
                dtype=np.float64,
            )
        else:
            total_T = _assert_strict_float(tsrc.get("total_time_s", float(M) * 2.0), "total_time_s", strictly_gt=0.0, hi=10_000.0)
            chords = np.linalg.norm(np.diff(wps, axis=0), axis=1)
            chord_sum = float(np.sum(chords))
            if chord_sum > 1.0e-12:
                # Ensure every segment gets positive duration even if two waypoints coincide
                weights = np.maximum(chords, 0.05 * chord_sum / M)
                seg_t = total_T * (weights / float(np.sum(weights)))
            else:
                seg_t = np.full(M, total_T / float(M), dtype=np.float64)

        zeros = [0.0] * dim
        v0 = _assert_float_vector(tsrc.get("start_velocity", zeros), "start_velocity", length=dim)
        vM = _assert_float_vector(tsrc.get("end_velocity", zeros), "end_velocity", length=dim)
        a0 = _assert_float_vector(tsrc.get("start_acceleration", zeros), "start_acceleration", length=dim)
        aM = _assert_float_vector(tsrc.get("end_acceleration", zeros), "end_acceleration", length=dim)
        start_derivs = [v0, a0]
        end_derivs = [vM, aM]
        if r == 4:
            j0 = _assert_float_vector(tsrc.get("start_jerk", zeros), "start_jerk", length=dim)
            jM = _assert_float_vector(tsrc.get("end_jerk", zeros), "end_jerk", length=dim)
            start_derivs.append(j0)
            end_derivs.append(jM)

        sd_arr = np.array(start_derivs, dtype=np.float64)  # (r-1, dim)
        ed_arr = np.array(end_derivs, dtype=np.float64)  # (r-1, dim)

        coeffs_all = np.zeros((dim, M, 2 * r), dtype=np.float64)
        total_cost = 0.0
        for d_idx in range(dim):
            c_d, cost_d = _solve_min_deriv_1d(wps[:, d_idx], seg_t, r, sd_arr[:, d_idx], ed_arr[:, d_idx])
            coeffs_all[d_idx] = c_d
            total_cost += cost_d

        peaks = _trajectory_peak_bounds(coeffs_all, seg_t, samples_per_seg=200)
        max_v_lim = (
            _assert_strict_float(tsrc["max_velocity"], "max_velocity", strictly_gt=0.0)
            if tsrc.get("max_velocity") is not None
            else None
        )
        max_a_lim = (
            _assert_strict_float(tsrc["max_acceleration"], "max_acceleration", strictly_gt=0.0)
            if tsrc.get("max_acceleration") is not None
            else None
        )

        scale_v = (peaks["max_velocity"] / max_v_lim) if (max_v_lim is not None and peaks["max_velocity"] > max_v_lim) else 1.0
        scale_a = math.sqrt(peaks["max_acceleration"] / max_a_lim) if (max_a_lim is not None and peaks["max_acceleration"] > max_a_lim) else 1.0
        recommended_scale = max(1.0, scale_v, scale_a)
        bounds_satisfied = (
            (max_v_lim is None or peaks["max_velocity"] <= max_v_lim + 1.0e-12)
            and (max_a_lim is None or peaks["max_acceleration"] <= max_a_lim + 1.0e-12)
        )

        # Also convert normalized coefficients u=tau/T_k into physical time powers tau^p for caller convenience
        coeffs_phys = np.zeros_like(coeffs_all)
        for k in range(M):
            Tk = float(seg_t[k])
            for p in range(2 * r):
                coeffs_phys[:, k, p] = coeffs_all[:, k, p] / (Tk ** p)

        normalized_inputs["trajectory_spec"] = {
            "order": order,
            "waypoints": wps.tolist(),
            "segment_times": seg_t.tolist(),
            "start_derivatives": sd_arr.tolist(),
            "end_derivatives": ed_arr.tolist(),
        }
        traj_res = {
            "order": order,
            "polynomial_degree": deg,
            "derivative_order_r": r,
            "continuity_class": f"C^{2 * r - 2}",
            "spatial_dim": dim,
            "num_segments": M,
            "total_duration_s": float(np.sum(seg_t)),
            "waypoints": wps.tolist(),
            "segment_times": seg_t.tolist(),
            "coefficients_normalized": coeffs_all.tolist(),
            "coefficients_physical_time": coeffs_phys.tolist(),
            "objective_cost": total_cost,
            "peaks": peaks,
            "kinodynamic_bounds": {
                "max_velocity_limit": max_v_lim,
                "max_acceleration_limit": max_a_lim,
                "bounds_satisfied": bounds_satisfied,
                "recommended_uniform_time_scale": recommended_scale,
            },
        }

    result: dict[str, Any] = {
        "path_planning": path_res,
        "trajectory": traj_res,
    }
    checks, residuals = _verify_astar_and_trajectory_witness(normalized_inputs, result)
    return _seal_action_response("astar_and_minimum_snap_trajectory", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Autonomous Vehicle Bicycle Model, Pure-Pursuit, Stanley,
#    Discrete LQR/MPC & Mobileye RSS Longitudinal Safe Distance
# ---------------------------------------------------------------------------


def _bicycle_dynamics_analysis(
    L_f: float,
    L_r: float,
    mass: float,
    I_z: float,
    C_f: float,
    C_r: float,
    v_x: float,
    steer_rad: float,
) -> dict[str, Any]:
    L = L_f + L_r
    # Kinematic steady-state Ackermann geometry
    beta_kin = math.atan((L_r / L) * math.tan(steer_rad))
    yaw_rate_kin = (v_x * math.cos(beta_kin) / L) * math.tan(steer_rad)
    tan_d = math.tan(steer_rad)
    R_rear_ackermann: float | None = (L / abs(tan_d)) if abs(tan_d) > 1.0e-12 else None
    R_cg_kin: float | None = (L / abs(tan_d * math.cos(beta_kin))) if abs(tan_d) > 1.0e-12 else None

    # Exact linear 2-DOF dynamic lateral bicycle model
    A_lat = np.array(
        [
            [-(C_f + C_r) / (mass * v_x), (L_r * C_r - L_f * C_f) / (mass * v_x) - v_x],
            [(L_r * C_r - L_f * C_f) / (I_z * v_x), -(L_f * L_f * C_f + L_r * L_r * C_r) / (I_z * v_x)],
        ],
        dtype=np.float64,
    )
    B_lat = np.array([C_f / mass, (L_f * C_f) / I_z], dtype=np.float64)

    # Understeer gradient K_us [rad / (m/s^2)]
    K_us = (mass / L) * (L_r / C_f - L_f / C_r)
    K_us_rad_per_g = K_us * STANDARD_GRAVITY_MPS2
    K_us_deg_per_g = math.degrees(K_us_rad_per_g)

    if K_us > 1.0e-12:
        steer_regime = "understeer"
        v_char: float | None = math.sqrt(L / K_us)
        v_crit: float | None = None
    elif K_us < -1.0e-12:
        steer_regime = "oversteer"
        v_char = None
        v_crit = math.sqrt(-L / K_us)
    else:
        steer_regime = "neutral_steer"
        v_char = None
        v_crit = None

    eigvals = np.linalg.eigvals(A_lat)
    max_real_eig = float(np.max(np.real(eigvals)))
    dynamically_stable = bool(max_real_eig < -1.0e-12)
    eig_list = [{"real": float(ev.real), "imag": float(ev.imag)} for ev in eigvals]

    denom_ss = L + K_us * (v_x * v_x)
    if abs(denom_ss) > 1.0e-12:
        x_ss = np.linalg.solve(A_lat, -B_lat * steer_rad)
        v_y_ss = float(x_ss[0])
        r_ss = float(x_ss[1])
        beta_ss = v_y_ss / v_x
        ay_ss = v_x * r_ss
        yaw_rate_gain = v_x / denom_ss
        R_dyn: float | None = (v_x / abs(r_ss)) if abs(r_ss) > 1.0e-12 else None
        ss_singular = False
    else:
        v_y_ss = 0.0
        r_ss = 0.0
        beta_ss = 0.0
        ay_ss = 0.0
        yaw_rate_gain = 0.0
        R_dyn = None
        ss_singular = True

    return {
        "wheelbase_m": L,
        "kinematic": {
            "steering_rad": steer_rad,
            "slip_angle_beta_rad": beta_kin,
            "yaw_rate_rad_s": yaw_rate_kin,
            "lateral_acc_mps2": v_x * yaw_rate_kin,
            "ackermann_rear_turn_radius_m": R_rear_ackermann,
            "ackermann_cg_turn_radius_m": R_cg_kin,
        },
        "dynamic": {
            "A_lat": A_lat.tolist(),
            "B_lat": B_lat.tolist(),
            "eigenvalues": eig_list,
            "max_real_eigenvalue": max_real_eig,
            "dynamically_stable": dynamically_stable,
            "understeer_gradient_rad_per_mps2": K_us,
            "understeer_gradient_rad_per_g": K_us_rad_per_g,
            "understeer_gradient_deg_per_g": K_us_deg_per_g,
            "steer_regime": steer_regime,
            "characteristic_speed_mps": v_char,
            "critical_speed_mps": v_crit,
            "steady_state_singular": ss_singular,
            "steady_state_vy_mps": v_y_ss,
            "steady_state_beta_rad": beta_ss,
            "steady_state_yaw_rate_rad_s": r_ss,
            "steady_state_lateral_acc_mps2": ay_ss,
            "steady_state_yaw_rate_gain_per_s": yaw_rate_gain,
            "steady_state_turn_radius_m": R_dyn,
        },
    }


def _build_reference_path(path_spec: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dense (pts [N,2], headings [N], arc_lengths [N]) for reference tracking."""
    kind = str(path_spec["kind"])
    if kind == "straight":
        length = float(path_spec["length_m"])
        heading = float(path_spec["heading_rad"])
        x0 = float(path_spec["x0"])
        y0 = float(path_spec["y0"])
        n = 401
        s = np.linspace(0.0, length, n)
        pts = np.column_stack([x0 + s * math.cos(heading), y0 + s * math.sin(heading)])
        hdgs = np.full(n, _wrap_angle(heading), dtype=np.float64)
        return pts, hdgs, s
    if kind == "circle":
        R = float(path_spec["radius_m"])
        arc = float(path_spec["arc_angle_rad"])
        cx = float(path_spec["center_x"])
        cy = float(path_spec["center_y"])
        n = 601
        phi = np.linspace(-math.pi / 2.0, -math.pi / 2.0 + arc, n)
        pts = np.column_stack([cx + R * np.cos(phi), cy + R * np.sin(phi)])
        sign_dir = 1.0 if arc >= 0.0 else -1.0
        hdgs = np.array([_wrap_angle(float(p) + sign_dir * math.pi / 2.0) for p in phi], dtype=np.float64)
        s = np.abs(phi - phi[0]) * R
        return pts, hdgs, s
    # Arbitrary polyline
    raw_pts = np.asarray(path_spec["points"], dtype=np.float64)
    # Resample finely along polyline segments so projection is smooth
    seg_vecs = np.diff(raw_pts, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    pts_list = [raw_pts[0]]
    hdg_list: list[float] = []
    for k in range(len(seg_lens)):
        sl = float(seg_lens[k])
        if sl < 1.0e-12:
            continue
        ang = math.atan2(float(seg_vecs[k, 1]), float(seg_vecs[k, 0]))
        n_sub = max(10, int(math.ceil(sl / 0.25)))
        for j in range(1, n_sub + 1):
            frac = j / n_sub
            pts_list.append(raw_pts[k] + frac * seg_vecs[k])
            hdg_list.append(_wrap_angle(ang))
    pts = np.array(pts_list, dtype=np.float64)
    if not hdg_list:
        hdg_list = [0.0]
    hdgs = np.array([hdg_list[0]] + hdg_list, dtype=np.float64)
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(diffs)])
    return pts, hdgs, s


def _nearest_path_projection(
    px: float,
    py: float,
    pts: np.ndarray,
    hdgs: np.ndarray,
    s_arr: np.ndarray,
) -> tuple[int, float, float, float, float]:
    """Project (px, py) onto closest segment of reference path.
    Returns (seg_idx, path_s, psi_path, e_ct_corrective, dist_abs)."""
    diffs = pts - np.array([px, py], dtype=np.float64)
    d2 = np.sum(diffs * diffs, axis=1)
    idx = int(np.argmin(d2))
    # Refine projection on adjacent segments [idx-1, idx] and [idx, idx+1]
    best_dist2 = float(d2[idx])
    best_pt = pts[idx]
    best_s = float(s_arr[idx])
    best_psi = float(hdgs[idx])
    best_idx = idx
    n = pts.shape[0]
    for a_i in (idx - 1, idx):
        if 0 <= a_i < n - 1:
            p0 = pts[a_i]
            p1 = pts[a_i + 1]
            v = p1 - p0
            L2 = float(np.dot(v, v))
            if L2 > 1.0e-18:
                t = max(0.0, min(1.0, float(np.dot(np.array([px, py]) - p0, v)) / L2))
                proj = p0 + t * v
                cur_d2 = float(np.sum((np.array([px, py]) - proj) ** 2))
                if cur_d2 <= best_dist2 + 1.0e-15:
                    best_dist2 = cur_d2
                    best_pt = proj
                    best_s = float(s_arr[a_i]) + t * math.sqrt(L2)
                    best_psi = math.atan2(float(v[1]), float(v[0]))
                    best_idx = a_i

    # Path left normal n_hat = (-sin(psi), cos(psi))
    # Corrective e_ct = (p_ref - p_veh) . n_hat -> positive when vehicle is right of path (steer left > 0)
    n_hat = np.array([-math.sin(best_psi), math.cos(best_psi)], dtype=np.float64)
    e_ct = float(np.dot(best_pt - np.array([px, py], dtype=np.float64), n_hat))
    return best_idx, best_s, _wrap_angle(best_psi), e_ct, math.sqrt(max(best_dist2, 0.0))


def _lookahead_point(
    s_cur: float,
    L_d: float,
    pts: np.ndarray,
    s_arr: np.ndarray,
) -> np.ndarray:
    s_target = min(float(s_arr[-1]), s_cur + L_d)
    idx = int(np.searchsorted(s_arr, s_target))
    if idx <= 0:
        return pts[0].copy()
    if idx >= len(s_arr):
        return pts[-1].copy()
    s0, s1 = float(s_arr[idx - 1]), float(s_arr[idx])
    frac = (s_target - s0) / max(s1 - s0, 1.0e-15)
    return pts[idx - 1] + frac * (pts[idx] - pts[idx - 1])


def _simulate_path_tracker(
    controller: str,
    L: float,
    v_x: float,
    max_steer: float,
    dt: float,
    steps: int,
    init_state: tuple[float, float, float],
    pts: np.ndarray,
    hdgs: np.ndarray,
    s_arr: np.ndarray,
    *,
    stanley_k: float,
    stanley_ks: float,
    lookahead_m: float,
    mpc_q_y: float,
    mpc_q_psi: float,
    mpc_r_delta: float,
) -> dict[str, Any]:
    """Closed-loop RK4 kinematic bicycle path tracking for Stanley, Pure-Pursuit, or Discrete LQR/MPC."""
    x, y, psi = init_state

    # Precompute discrete-time Riccati gain for LQR/MPC on error state [e_lat, e_psi]
    # Note: d(e_lat)/dt = v * e_psi_veh, d(e_psi_veh)/dt = (v / L) * delta -> exact discrete (A_d, B_d)
    # Using corrective variables [e_ct = -e_lat, psi_e = psi_path - psi]:
    # d(e_ct)/dt = v * psi_e, d(psi_e)/dt = -(v / L) * delta
    K_mpc = np.zeros(2, dtype=np.float64)
    if controller == "mpc":
        A_d = np.array([[1.0, v_x * dt], [0.0, 1.0]], dtype=np.float64)
        B_d = np.array([[-0.5 * (v_x * v_x / L) * (dt * dt)], [-(v_x / L) * dt]], dtype=np.float64)
        Q_d = np.diag([mpc_q_y, mpc_q_psi])
        R_d = np.array([[mpc_r_delta]], dtype=np.float64)
        P_d = solve_discrete_are(A_d, B_d, Q_d, R_d)
        K_mat = np.linalg.solve(R_d + B_d.T @ P_d @ B_d, B_d.T @ P_d @ A_d)
        # Optimal feedback u = -K_mat @ [e_ct, psi_e]^T
        K_mpc = K_mat.reshape(2)

    def _compute_ctrl(cx: float, cy: float, cpsi: float) -> tuple[float, float, float, float, float, float]:
        # Rear axle at (cx, cy), front axle at (cx + L*cos(cpsi), cy + L*sin(cpsi))
        fx = cx + L * math.cos(cpsi)
        fy = cy + L * math.sin(cpsi)
        _, s_f, psi_p_f, e_ct_f, _ = _nearest_path_projection(fx, fy, pts, hdgs, s_arr)
        _, s_r, psi_p_r, e_ct_r, _ = _nearest_path_projection(cx, cy, pts, hdgs, s_arr)
        psi_e_f = _wrap_angle(psi_p_f - cpsi)
        psi_e_r = _wrap_angle(psi_p_r - cpsi)

        if controller == "stanley":
            raw_delta = psi_e_f + math.atan((stanley_k * e_ct_f) / (v_x + stanley_ks))
            delta = max(-max_steer, min(max_steer, raw_delta))
            return delta, e_ct_f, psi_e_f, 0.0, 0.0, s_f
        if controller == "pure_pursuit":
            la_pt = _lookahead_point(s_r, lookahead_m, pts, s_arr)
            dx_la = float(la_pt[0]) - cx
            dy_la = float(la_pt[1]) - cy
            actual_Ld = max(1.0e-6, math.hypot(dx_la, dy_la))
            alpha = _wrap_angle(math.atan2(dy_la, dx_la) - cpsi)
            kappa = (2.0 * math.sin(alpha)) / actual_Ld
            raw_delta = math.atan(L * kappa)
            delta = max(-max_steer, min(max_steer, raw_delta))
            return delta, e_ct_r, psi_e_r, kappa, alpha, s_r
        # Discrete LQR/MPC controller on [e_ct_r, psi_e_r]
        raw_delta = -float(K_mpc[0] * e_ct_r + K_mpc[1] * psi_e_r)
        delta = max(-max_steer, min(max_steer, raw_delta))
        return delta, e_ct_r, psi_e_r, math.tan(delta) / L, 0.0, s_r

    def _rk4_step(sx: float, sy: float, spsi: float, delta: float) -> tuple[float, float, float]:
        def f(p_psi: float) -> tuple[float, float, float]:
            return (v_x * math.cos(p_psi), v_x * math.sin(p_psi), (v_x / L) * math.tan(delta))

        k1 = f(spsi)
        k2 = f(spsi + 0.5 * dt * k1[2])
        k3 = f(spsi + 0.5 * dt * k2[2])
        k4 = f(spsi + dt * k3[2])
        nx = sx + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        ny = sy + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        npsi = _wrap_angle(spsi + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]))
        return nx, ny, npsi

    init_delta, init_ect, init_psie, init_kappa, init_alpha, _ = _compute_ctrl(x, y, psi)
    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0,
            "t_s": 0.0,
            "x": x,
            "y": y,
            "psi_rad": psi,
            "delta_rad": init_delta,
            "crosstrack_error_m": init_ect,
            "heading_error_rad": init_psie,
            "curvature_1_per_m": init_kappa,
            "lookahead_alpha_rad": init_alpha,
        }
    ]
    abs_ect_hist = [abs(init_ect)]
    max_abs_delta = abs(init_delta)
    stride = max(1, steps // 10)

    for st in range(1, steps + 1):
        delta, _, _, _, _, s_cur = _compute_ctrl(x, y, psi)
        x, y, psi = _rk4_step(x, y, psi, delta)
        d_next, ect_next, psie_next, kappa_next, alpha_next, s_next = _compute_ctrl(x, y, psi)
        abs_ect_hist.append(abs(ect_next))
        if abs(delta) > max_abs_delta:
            max_abs_delta = abs(delta)
        if st % stride == 0 or st == steps:
            checkpoints.append(
                {
                    "step": st,
                    "t_s": st * dt,
                    "x": x,
                    "y": y,
                    "psi_rad": psi,
                    "delta_rad": d_next,
                    "crosstrack_error_m": ect_next,
                    "heading_error_rad": psie_next,
                    "curvature_1_per_m": kappa_next,
                    "lookahead_alpha_rad": alpha_next,
                }
            )
        if s_next >= float(s_arr[-1]) - 0.1:
            break

    final_cp = checkpoints[-1]
    rms_ect = math.sqrt(sum(v * v for v in abs_ect_hist) / float(len(abs_ect_hist)))
    out: dict[str, Any] = {
        "controller": controller,
        "steps_executed": int(final_cp["step"]),
        "duration_s": float(final_cp["t_s"]),
        "initial_abs_crosstrack_m": abs(init_ect),
        "final_abs_crosstrack_m": abs(float(final_cp["crosstrack_error_m"])),
        "final_abs_heading_error_rad": abs(float(final_cp["heading_error_rad"])),
        "rms_crosstrack_m": rms_ect,
        "max_abs_crosstrack_m": max(abs_ect_hist),
        "max_abs_steering_rad": max_abs_delta,
        "final_pose": [x, y, psi],
        "checkpoints": checkpoints,
    }
    if controller == "mpc":
        out["lqr_mpc_gain_K"] = K_mpc.tolist()
    return out


def _compute_rss_longitudinal(
    v_r: float,
    v_f: float,
    rho: float,
    a_max_accel: float,
    a_min_brake: float,
    a_max_brake: float,
) -> dict[str, Any]:
    """Exact Mobileye RSS longitudinal minimum safe distance & kinematic worst-case trajectory witness."""
    v_r_peak = v_r + rho * a_max_accel
    d_react = v_r * rho + 0.5 * a_max_accel * (rho * rho)
    d_brake_rear = (v_r_peak * v_r_peak) / (2.0 * a_min_brake)
    d_brake_front = (v_f * v_f) / (2.0 * a_max_brake)
    d_raw = d_react + d_brake_rear - d_brake_front
    d_min_rss = max(0.0, d_raw)

    # Exact kinematic stopping positions for rear & front vehicles starting at x_r(0)=0, x_f(0)=d_min_rss
    t_stop_r = rho + v_r_peak / a_min_brake
    t_stop_f = v_f / a_max_brake
    t_max = max(t_stop_r, t_stop_f)

    def x_r(t: float) -> float:
        if t <= rho:
            return v_r * t + 0.5 * a_max_accel * t * t
        if t <= t_stop_r:
            dt_b = t - rho
            return d_react + v_r_peak * dt_b - 0.5 * a_min_brake * dt_b * dt_b
        return d_react + d_brake_rear

    def x_f(t: float) -> float:
        if t <= t_stop_f:
            return d_min_rss + v_f * t - 0.5 * a_max_brake * t * t
        return d_min_rss + d_brake_front

    # Evaluate exact minimum gap over critical timestamps (0, rho, t_stop_f, t_stop_r, plus speed-equalization roots)
    crit_ts = [0.0, rho, t_stop_f, t_stop_r, t_max]
    # Phase 1 [0, min(rho, t_stop_f)]: v_r + a_max_accel*t = v_f - a_max_brake*t
    if a_max_accel + a_max_brake > 1.0e-12:
        t_eq1 = (v_f - v_r) / (a_max_accel + a_max_brake)
        if 0.0 <= t_eq1 <= min(rho, t_stop_f):
            crit_ts.append(t_eq1)
    # Phase 2 [rho, min(t_stop_r, t_stop_f)]: v_r_peak - a_min_brake*(t - rho) = v_f - a_max_brake*t
    if abs(a_max_brake - a_min_brake) > 1.0e-12:
        t_eq2 = (v_f - v_r_peak - a_min_brake * rho) / (a_max_brake - a_min_brake)
        if rho <= t_eq2 <= min(t_stop_r, t_stop_f):
            crit_ts.append(t_eq2)

    gaps = [x_f(t) - x_r(t) for t in crit_ts]
    min_gap = min(gaps)
    final_gap = x_f(t_max) - x_r(t_max)

    return {
        "d_min_rss_m": d_min_rss,
        "d_raw_unclamped_m": d_raw,
        "rear_reaction_distance_m": d_react,
        "rear_peak_speed_mps": v_r_peak,
        "rear_braking_distance_m": d_brake_rear,
        "front_braking_distance_m": d_brake_front,
        "rear_total_stopping_distance_m": d_react + d_brake_rear,
        "rear_stop_time_s": t_stop_r,
        "front_stop_time_s": t_stop_f,
        "worst_case_min_gap_at_d_min_m": min_gap,
        "worst_case_final_gap_at_d_min_m": final_gap,
        "collision_free_at_d_min": bool(min_gap >= -1.0e-11),
    }


def _verify_av_bicycle_stanley_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    veh = inputs["vehicle"]
    L_f = float(veh["l_f"])
    L_r = float(veh["l_r"])
    L = L_f + L_r
    m = float(veh["mass_kg"])
    Iz = float(veh["I_z_kg_m2"])
    Cf = float(veh["C_f_N_per_rad"])
    Cr = float(veh["C_r_N_per_rad"])
    vx = float(inputs["v_x_mps"])
    delta_ss = float(inputs["steady_steer_rad"])

    bic = result["bicycle_model"]
    dyn = bic["dynamic"]
    kin = bic["kinematic"]

    # 1. Verify understeer gradient, steady-state yaw-rate gain & linear equilibrium
    K_us_re = (m / L) * (L_r / Cf - L_f / Cr)
    kus_err = abs(K_us_re - float(dyn["understeer_gradient_rad_per_mps2"]))
    A_lat = np.asarray(dyn["A_lat"], dtype=np.float64)
    B_lat = np.asarray(dyn["B_lat"], dtype=np.float64)
    denom = L + K_us_re * vx * vx
    if abs(denom) > 1.0e-12:
        x_ss = np.array([float(dyn["steady_state_vy_mps"]), float(dyn["steady_state_yaw_rate_rad_s"])], dtype=np.float64)
        ss_eq_err = float(np.linalg.norm(A_lat @ x_ss + B_lat * delta_ss))
        r_formula = (vx / denom) * delta_ss
        yaw_gain_err = abs(float(dyn["steady_state_yaw_rate_rad_s"]) - r_formula)
    else:
        ss_eq_err = 0.0
        yaw_gain_err = 0.0

    # Ackermann radius check when steering non-zero
    ack_err = 0.0
    if abs(math.tan(delta_ss)) > 1.0e-12:
        R_ack_exp = L / abs(math.tan(delta_ss))
        ack_err = abs(R_ack_exp - float(kin["ackermann_rear_turn_radius_m"]))

    # 2. Verify RSS exact formula closure
    rss_in = inputs["rss"]
    rss_re = _compute_rss_longitudinal(
        float(rss_in["v_rear_mps"]),
        float(rss_in["v_front_mps"]),
        float(rss_in["response_time_s"]),
        float(rss_in["a_max_accel_mps2"]),
        float(rss_in["a_min_brake_mps2"]),
        float(rss_in["a_max_brake_mps2"]),
    )
    rss_err = abs(rss_re["d_min_rss_m"] - float(result["rss_longitudinal"]["d_min_rss_m"]))
    rss_safe = bool(rss_re["collision_free_at_d_min"])

    # 3. Verify closed-loop tracking control law exactness & crosstrack convergence
    ctrl_spec = inputs["tracking"]
    pts, hdgs, s_arr = _build_reference_path(ctrl_spec["reference_path"])
    max_steer = float(veh["max_steer_rad"])
    k_st = float(ctrl_spec["stanley_k"])
    ks_st = float(ctrl_spec["stanley_ks"])
    Ld_cfg = float(ctrl_spec["lookahead_m"])

    ctrl_law_err = 0.0
    conv_ok = True
    for cname, sim in result["path_tracking"].items():
        # Check exact control law at reported checkpoints
        for cp in sim["checkpoints"]:
            cx, cy, cpsi = float(cp["x"]), float(cp["y"]), float(cp["psi_rad"])
            if cname == "stanley":
                fx = cx + L * math.cos(cpsi)
                fy = cy + L * math.sin(cpsi)
                _, _, psi_p, ect, _ = _nearest_path_projection(fx, fy, pts, hdgs, s_arr)
                psie = _wrap_angle(psi_p - cpsi)
                d_exp = max(-max_steer, min(max_steer, psie + math.atan((k_st * ect) / (vx + ks_st))))
                ctrl_law_err = max(ctrl_law_err, abs(d_exp - float(cp["delta_rad"])))
            elif cname == "pure_pursuit":
                _, sr, _, _, _ = _nearest_path_projection(cx, cy, pts, hdgs, s_arr)
                la_pt = _lookahead_point(sr, Ld_cfg, pts, s_arr)
                d_la = max(1.0e-6, math.hypot(float(la_pt[0]) - cx, float(la_pt[1]) - cy))
                alpha = _wrap_angle(math.atan2(float(la_pt[1]) - cy, float(la_pt[0]) - cx) - cpsi)
                kappa_exp = 2.0 * math.sin(alpha) / d_la
                d_exp = max(-max_steer, min(max_steer, math.atan(L * kappa_exp)))
                ctrl_law_err = max(
                    ctrl_law_err,
                    abs(kappa_exp - float(cp["curvature_1_per_m"])),
                    abs(d_exp - float(cp["delta_rad"])),
                )
        # Re-run simulation independently and verify terminal pose parity
        sim_re = _simulate_path_tracker(
            cname,
            L,
            vx,
            max_steer,
            float(ctrl_spec["dt_s"]),
            int(ctrl_spec["steps"]),
            (
                float(ctrl_spec["initial_pose"][0]),
                float(ctrl_spec["initial_pose"][1]),
                float(ctrl_spec["initial_pose"][2]),
            ),
            pts,
            hdgs,
            s_arr,
            stanley_k=k_st,
            stanley_ks=ks_st,
            lookahead_m=Ld_cfg,
            mpc_q_y=float(ctrl_spec["mpc_q_y"]),
            mpc_q_psi=float(ctrl_spec["mpc_q_psi"]),
            mpc_r_delta=float(ctrl_spec["mpc_r_delta"]),
        )
        pose_err = float(np.linalg.norm(np.asarray(sim_re["final_pose"]) - np.asarray(sim["final_pose"])))
        ctrl_law_err = max(ctrl_law_err, pose_err)
        if bool(ctrl_spec["require_convergence"]):
            init_e = float(sim["initial_abs_crosstrack_m"])
            fin_e = float(sim["final_abs_crosstrack_m"])
            if init_e > 0.05 and not (fin_e < init_e):
                conv_ok = False

    checks = {
        "understeer_gradient_exact": kus_err < 1.0e-12,
        "dynamic_bicycle_steady_state_and_yaw_gain": ss_eq_err < 1.0e-11 and yaw_gain_err < 1.0e-11,
        "ackermann_turn_radius_exact": ack_err < 1.0e-11,
        "control_law_and_rk4_simulation_parity": ctrl_law_err < 1.0e-10,
        "closed_loop_crosstrack_convergence": conv_ok,
        "rss_longitudinal_safe_distance_exact": rss_err < 1.0e-12 and rss_safe,
    }
    residuals = {
        "understeer_gradient_err": kus_err,
        "dynamic_ss_equilibrium_err": ss_eq_err,
        "yaw_rate_gain_err": yaw_gain_err,
        "ackermann_radius_err": ack_err,
        "control_law_and_sim_err": ctrl_law_err,
        "rss_distance_err": rss_err,
    }
    return checks, residuals


def solve_autonomous_vehicle_bicycle_stanley_mpc(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Autonomous Vehicle Bicycle Dynamics, Stanley/Pure-Pursuit/MPC & RSS."""
    allowed = frozenset(
        {
            "vehicle",
            "v_x_mps",
            "steady_steer_rad",
            "controller",
            "reference_path",
            "initial_pose",
            "dt_s",
            "horizon_s",
            "stanley_k",
            "stanley_ks",
            "lookahead_m",
            "mpc_q_y",
            "mpc_q_psi",
            "mpc_r_delta",
            "require_convergence",
            "rss",
        }
    )
    _assert_allowed_keys(params, allowed, "autonomous_vehicle_bicycle_stanley_mpc")

    raw_veh = params.get("vehicle", {})
    if not isinstance(raw_veh, Mapping):
        raise RoboticsOracleError("'vehicle' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_veh,
        frozenset({"l_f", "l_r", "mass_kg", "I_z_kg_m2", "C_f_N_per_rad", "C_r_N_per_rad", "max_steer_rad"}),
        "vehicle",
    )
    L_f = _assert_strict_float(raw_veh.get("l_f", 1.2), "vehicle.l_f", strictly_gt=0.0, hi=20.0)
    L_r = _assert_strict_float(raw_veh.get("l_r", 1.6), "vehicle.l_r", strictly_gt=0.0, hi=20.0)
    mass = _assert_strict_float(raw_veh.get("mass_kg", 1600.0), "vehicle.mass_kg", strictly_gt=0.0, hi=100_000.0)
    I_z = _assert_strict_float(raw_veh.get("I_z_kg_m2", 2800.0), "vehicle.I_z_kg_m2", strictly_gt=0.0, hi=500_000.0)
    C_f = _assert_strict_float(raw_veh.get("C_f_N_per_rad", 80_000.0), "vehicle.C_f_N_per_rad", strictly_gt=0.0, hi=2_000_000.0)
    C_r = _assert_strict_float(raw_veh.get("C_r_N_per_rad", 95_000.0), "vehicle.C_r_N_per_rad", strictly_gt=0.0, hi=2_000_000.0)
    max_steer = _assert_strict_float(raw_veh.get("max_steer_rad", 0.6), "vehicle.max_steer_rad", strictly_gt=0.0, hi=1.35)

    v_x = _assert_strict_float(params.get("v_x_mps", 15.0), "v_x_mps", strictly_gt=0.0, hi=120.0)
    steady_steer = _assert_strict_float(params.get("steady_steer_rad", 0.05), "steady_steer_rad", lo=-max_steer, hi=max_steer)

    ctrl_choice = _assert_strict_str(
        params.get("controller", "both"),
        "controller",
        choices=("stanley", "pure_pursuit", "mpc", "both", "all"),
        lower=True,
    )
    dt = _assert_strict_float(params.get("dt_s", 0.02), "dt_s", strictly_gt=0.0, hi=0.5)
    horizon_s = _assert_strict_float(params.get("horizon_s", 8.0), "horizon_s", strictly_gt=0.0, hi=120.0)
    steps = max(1, int(round(horizon_s / dt)))
    if steps > MAX_SIM_STEPS:
        raise RoboticsOracleError(f"Simulation steps ({steps}) exceed cap ({MAX_SIM_STEPS}).", code="OUT_OF_RANGE")

    stanley_k = _assert_strict_float(params.get("stanley_k", 1.8), "stanley_k", strictly_gt=0.0, hi=50.0)
    stanley_ks = _assert_strict_float(params.get("stanley_ks", 1.0), "stanley_ks", lo=0.0, hi=50.0)
    lookahead_m = _assert_strict_float(params.get("lookahead_m", max(4.0, 0.5 * v_x)), "lookahead_m", strictly_gt=0.1, hi=200.0)
    mpc_q_y = _assert_strict_float(params.get("mpc_q_y", 2.0), "mpc_q_y", strictly_gt=0.0, hi=1e6)
    mpc_q_psi = _assert_strict_float(params.get("mpc_q_psi", 4.0), "mpc_q_psi", strictly_gt=0.0, hi=1e6)
    mpc_r_delta = _assert_strict_float(params.get("mpc_r_delta", 1.0), "mpc_r_delta", strictly_gt=0.0, hi=1e6)
    req_conv = _assert_strict_bool(params.get("require_convergence", True), "require_convergence")

    # Reference path specification
    raw_path = params.get("reference_path")
    if raw_path is None:
        path_norm: dict[str, Any] = {"kind": "straight", "length_m": max(150.0, v_x * horizon_s + 40.0), "heading_rad": 0.0, "x0": 0.0, "y0": 0.0}
    elif isinstance(raw_path, Mapping):
        kind = _assert_strict_str(raw_path.get("kind", "straight"), "reference_path.kind", choices=("straight", "circle", "polyline"), lower=True)
        if kind == "straight":
            _assert_allowed_keys(raw_path, frozenset({"kind", "length_m", "heading_rad", "x0", "y0"}), "reference_path")
            path_norm = {
                "kind": "straight",
                "length_m": _assert_strict_float(raw_path.get("length_m", 200.0), "reference_path.length_m", strictly_gt=1.0, hi=10_000.0),
                "heading_rad": _wrap_angle(_assert_strict_float(raw_path.get("heading_rad", 0.0), "reference_path.heading_rad")),
                "x0": _assert_strict_float(raw_path.get("x0", 0.0), "reference_path.x0"),
                "y0": _assert_strict_float(raw_path.get("y0", 0.0), "reference_path.y0"),
            }
        elif kind == "circle":
            _assert_allowed_keys(raw_path, frozenset({"kind", "radius_m", "arc_angle_rad", "center_x", "center_y"}), "reference_path")
            rad = _assert_strict_float(raw_path.get("radius_m", 40.0), "reference_path.radius_m", strictly_gt=2.0, hi=5000.0)
            path_norm = {
                "kind": "circle",
                "radius_m": rad,
                "arc_angle_rad": _assert_strict_float(raw_path.get("arc_angle_rad", math.pi), "reference_path.arc_angle_rad", lo=-4.0 * math.pi, hi=4.0 * math.pi),
                "center_x": _assert_strict_float(raw_path.get("center_x", 0.0), "reference_path.center_x"),
                "center_y": _assert_strict_float(raw_path.get("center_y", rad), "reference_path.center_y"),
            }
            if abs(path_norm["arc_angle_rad"]) < 1.0e-3:
                raise RoboticsOracleError("reference_path.arc_angle_rad must be non-zero.", code="OUT_OF_RANGE")
        else:
            _assert_allowed_keys(raw_path, frozenset({"kind", "points"}), "reference_path")
            pts_raw = raw_path.get("points")
            if not isinstance(pts_raw, (list, tuple)) or not (2 <= len(pts_raw) <= 500):
                raise RoboticsOracleError("reference_path.points must have 2..500 2D points.", code="INVALID_SHAPE")
            path_norm = {
                "kind": "polyline",
                "points": [_assert_float_vector(pt, f"reference_path.points[{i}]", length=2) for i, pt in enumerate(pts_raw)],
            }
    else:
        raise RoboticsOracleError("'reference_path' must be a dict.", code="INVALID_TYPE")

    init_pose = _assert_float_vector(params.get("initial_pose", [0.0, 2.0, 0.1]), "initial_pose", length=3)
    init_pose[2] = _wrap_angle(init_pose[2])

    raw_rss = params.get("rss", {})
    if not isinstance(raw_rss, Mapping):
        raise RoboticsOracleError("'rss' must be a dict.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_rss,
        frozenset({"v_rear_mps", "v_front_mps", "response_time_s", "a_max_accel_mps2", "a_min_brake_mps2", "a_max_brake_mps2"}),
        "rss",
    )
    rss_norm = {
        "v_rear_mps": _assert_strict_float(raw_rss.get("v_rear_mps", v_x), "rss.v_rear_mps", lo=0.0, hi=120.0),
        "v_front_mps": _assert_strict_float(raw_rss.get("v_front_mps", v_x), "rss.v_front_mps", lo=0.0, hi=120.0),
        "response_time_s": _assert_strict_float(raw_rss.get("response_time_s", 0.5), "rss.response_time_s", strictly_gt=0.0, hi=10.0),
        "a_max_accel_mps2": _assert_strict_float(raw_rss.get("a_max_accel_mps2", 3.0), "rss.a_max_accel_mps2", lo=0.0, hi=20.0),
        "a_min_brake_mps2": _assert_strict_float(raw_rss.get("a_min_brake_mps2", 4.0), "rss.a_min_brake_mps2", strictly_gt=0.0, hi=30.0),
        "a_max_brake_mps2": _assert_strict_float(raw_rss.get("a_max_brake_mps2", 8.0), "rss.a_max_brake_mps2", strictly_gt=0.0, hi=30.0),
    }

    bicycle_res = _bicycle_dynamics_analysis(L_f, L_r, mass, I_z, C_f, C_r, v_x, steady_steer)
    pts, hdgs, s_arr = _build_reference_path(path_norm)
    L = L_f + L_r

    if ctrl_choice == "both":
        ctrls = ("stanley", "pure_pursuit")
    elif ctrl_choice == "all":
        ctrls = ("stanley", "pure_pursuit", "mpc")
    else:
        ctrls = (ctrl_choice,)

    tracking_results: dict[str, Any] = {}
    for cname in ctrls:
        tracking_results[cname] = _simulate_path_tracker(
            cname,
            L,
            v_x,
            max_steer,
            dt,
            steps,
            (init_pose[0], init_pose[1], init_pose[2]),
            pts,
            hdgs,
            s_arr,
            stanley_k=stanley_k,
            stanley_ks=stanley_ks,
            lookahead_m=lookahead_m,
            mpc_q_y=mpc_q_y,
            mpc_q_psi=mpc_q_psi,
            mpc_r_delta=mpc_r_delta,
        )

    rss_res = _compute_rss_longitudinal(
        rss_norm["v_rear_mps"],
        rss_norm["v_front_mps"],
        rss_norm["response_time_s"],
        rss_norm["a_max_accel_mps2"],
        rss_norm["a_min_brake_mps2"],
        rss_norm["a_max_brake_mps2"],
    )

    normalized_inputs: dict[str, Any] = {
        "vehicle": {
            "l_f": L_f,
            "l_r": L_r,
            "mass_kg": mass,
            "I_z_kg_m2": I_z,
            "C_f_N_per_rad": C_f,
            "C_r_N_per_rad": C_r,
            "max_steer_rad": max_steer,
        },
        "v_x_mps": v_x,
        "steady_steer_rad": steady_steer,
        "tracking": {
            "controller": ctrl_choice,
            "reference_path": path_norm,
            "initial_pose": init_pose,
            "dt_s": dt,
            "steps": steps,
            "stanley_k": stanley_k,
            "stanley_ks": stanley_ks,
            "lookahead_m": lookahead_m,
            "mpc_q_y": mpc_q_y,
            "mpc_q_psi": mpc_q_psi,
            "mpc_r_delta": mpc_r_delta,
            "require_convergence": req_conv,
        },
        "rss": rss_norm,
    }
    result: dict[str, Any] = {
        "bicycle_model": bicycle_res,
        "path_tracking": tracking_results,
        "rss_longitudinal": rss_res,
    }
    checks, residuals = _verify_av_bicycle_stanley_witness(normalized_inputs, result)
    return _seal_action_response("autonomous_vehicle_bicycle_stanley_mpc", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Sensor Extrinsic Hand-Eye Calibration (A_i X = X B_i on SE(3))
# ---------------------------------------------------------------------------


def _hand_eye_rot_park_martin(A_list: list[np.ndarray], B_list: list[np.ndarray]) -> np.ndarray:
    """Park-Martin (1994) Lie-algebra so(3) exact closed-form SVD rotation solve."""
    M = np.zeros((3, 3), dtype=np.float64)
    for A, B in zip(A_list, B_list):
        alpha = _so3_log(A[:3, :3])
        beta = _so3_log(B[:3, :3])
        M += np.outer(beta, alpha)
    U, _, Vt = np.linalg.svd(M)
    V = Vt.T
    d = float(np.linalg.det(V @ U.T))
    S = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return V @ S @ U.T


def _hand_eye_rot_kronecker_svd(A_list: list[np.ndarray], B_list: list[np.ndarray]) -> np.ndarray:
    """Exact Kronecker-SVD solver for R_{A_i} R_X - R_X R_{B_i} = 0 (singularity-free even at theta=pi)."""
    I3 = np.eye(3, dtype=np.float64)
    blocks = [np.kron(A[:3, :3], I3) - np.kron(I3, B[:3, :3].T) for A, B in zip(A_list, B_list)]
    K_mat = np.vstack(blocks)
    _, _, Vt = np.linalg.svd(K_mat, full_matrices=False)
    v_min = Vt[-1, :].reshape(3, 3)
    if float(np.linalg.det(v_min)) < 0.0:
        v_min = -v_min
    return _project_so3(v_min)


def _hand_eye_rot_tsai_lenz(A_list: list[np.ndarray], B_list: list[np.ndarray]) -> np.ndarray:
    """Tsai-Lenz (1989) modified Rodrigues vector linear least-squares rotation solve."""
    rows_M: list[np.ndarray] = []
    rows_b: list[np.ndarray] = []
    for A, B in zip(A_list, B_list):
        wa = _so3_log(A[:3, :3])
        wb = _so3_log(B[:3, :3])
        ta = float(np.linalg.norm(wa))
        tb = float(np.linalg.norm(wb))
        if ta < 1.0e-12 or tb < 1.0e-12:
            continue
        pa = (2.0 * math.sin(0.5 * ta) / ta) * wa
        pb = (2.0 * math.sin(0.5 * tb) / tb) * wb
        rows_M.append(_so3_hat(pa + pb))
        rows_b.append(pb - pa)
    if len(rows_M) < 2:
        raise RoboticsOracleError("Tsai-Lenz requires >= 2 non-trivial rotation pairs.", code="DEGENERATE_MOTION_AXES")
    M_tl = np.vstack(rows_M)
    b_tl = np.concatenate(rows_b)
    p_prime, _, _, _ = np.linalg.lstsq(M_tl, b_tl, rcond=None)
    n2 = float(np.dot(p_prime, p_prime))
    # Recover unit quaternion q = (w, v) with w = 1/sqrt(1 + ||p'||^2), v = p' * w -> rotation angle = 2*atan(||p'||)
    p_nrm = math.sqrt(n2)
    if p_nrm < 1.0e-14:
        return np.eye(3, dtype=np.float64)
    theta_x = 2.0 * math.atan(p_nrm)
    axis_x = p_prime / p_nrm
    return _so3_exp(theta_x * axis_x)


def _hand_eye_solve_translation(
    A_list: list[np.ndarray],
    B_list: list[np.ndarray],
    R_X: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Exact least-squares solve for (R_{A_i} - I) t_X = R_X t_{B_i} - t_{A_i}."""
    I3 = np.eye(3, dtype=np.float64)
    C_blocks = [A[:3, :3] - I3 for A in A_list]
    d_blocks = [R_X @ B[:3, 3] - A[:3, 3] for A, B in zip(A_list, B_list)]
    C = np.vstack(C_blocks)
    d = np.concatenate(d_blocks)
    s_vals = np.linalg.svd(C, compute_uv=False)
    s_min = float(s_vals[-1])
    if s_min < 1.0e-8:
        raise RoboticsOracleError(
            f"Translation linear system (R_A - I) t_X = R_X t_B - t_A is rank-deficient (sigma_min={s_min:.3e}); provide >= 2 non-parallel rotation axes.",
            code="DEGENERATE_MOTION_AXES",
        )
    t_X, _, _, _ = np.linalg.lstsq(C, d, rcond=None)
    normal_res = float(np.linalg.norm(C.T @ (C @ t_X - d)))
    return t_X, s_min, normal_res


def _verify_hand_eye_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    pairs = inputs["pairs"]
    A_list = [np.asarray(p["A"], dtype=np.float64) for p in pairs]
    B_list = [np.asarray(p["B"], dtype=np.float64) for p in pairs]
    res_tol = float(inputs["residual_tol"])

    X_rep = np.asarray(result["X_transform_4x4"], dtype=np.float64)
    R_X = X_rep[:3, :3]
    t_X = X_rep[:3, 3]

    # 1. Exact SE(3) / SO(3) orthogonality & determinant
    ortho_err = float(np.linalg.norm(R_X.T @ R_X - np.eye(3), ord="fro"))
    det_err = abs(float(np.linalg.det(R_X)) - 1.0)
    bot_err = float(np.linalg.norm(X_rep[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))

    # 2. Full SE(3) matrix residuals max_i ||A_i X - X B_i||_F
    frob_res: list[float] = []
    rot_res: list[float] = []
    trans_res: list[float] = []
    I3 = np.eye(3, dtype=np.float64)
    C_blocks = []
    d_blocks = []
    for A, B in zip(A_list, B_list):
        frob_res.append(float(np.linalg.norm(A @ X_rep - X_rep @ B, ord="fro")))
        rot_res.append(float(np.linalg.norm(_so3_log((A[:3, :3] @ R_X).T @ (R_X @ B[:3, :3])))))
        lhs_t = (A[:3, :3] - I3) @ t_X
        rhs_t = R_X @ B[:3, 3] - A[:3, 3]
        trans_res.append(float(np.linalg.norm(lhs_t - rhs_t)))
        C_blocks.append(A[:3, :3] - I3)
        d_blocks.append(rhs_t)

    max_frob = max(frob_res)
    max_rot = max(rot_res)
    max_trans = max(trans_res)
    C_all = np.vstack(C_blocks)
    d_all = np.concatenate(d_blocks)
    ls_normal_res = float(np.linalg.norm(C_all.T @ (C_all @ t_X - d_all)))
    rep_parity = abs(max_frob - float(result["residuals"]["max_se3_frobenius"]))

    checks = {
        "so3_orthogonality_and_det": ortho_err < 1.0e-12 and det_err < 1.0e-12 and bot_err < 1.0e-14,
        "ax_xb_full_se3_residual_within_tol": max_frob < res_tol,
        "translation_least_squares_normal_eq_exact": ls_normal_res < 1.0e-9,
        "residual_report_parity": rep_parity < 1.0e-12,
    }
    residuals = {
        "so3_orthogonality_err": ortho_err,
        "so3_det_err": det_err,
        "max_ax_xb_frobenius": max_frob,
        "max_rotation_residual_rad": max_rot,
        "max_translation_residual_m": max_trans,
        "translation_normal_eq_err": ls_normal_res,
    }
    return checks, residuals


def solve_hand_eye_ax_xb_calibration(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 6: Sensor Extrinsic Hand-Eye Calibration (A_i X = X B_i on SE(3))."""
    allowed = frozenset(
        {
            "pairs",
            "robot_poses",
            "sensor_poses",
            "mounting",
            "method",
            "residual_tol",
        }
    )
    _assert_allowed_keys(params, allowed, "hand_eye_ax_xb_calibration")

    method = _assert_strict_str(
        params.get("method", "kronecker_svd"),
        "method",
        choices=("kronecker_svd", "park_martin", "tsai_lenz"),
        lower=True,
    )
    residual_tol = _assert_strict_float(params.get("residual_tol", 1.0e-10), "residual_tol", strictly_gt=0.0, hi=1.0)

    A_list: list[np.ndarray] = []
    B_list: list[np.ndarray] = []
    input_mode = "relative_pairs"

    if params.get("pairs") is not None:
        if params.get("robot_poses") is not None or params.get("sensor_poses") is not None:
            raise RoboticsOracleError("Provide either 'pairs' or ('robot_poses', 'sensor_poses'), not both.", code="CONFLICTING_PARAMETERS")
        raw_pairs = params["pairs"]
        if not isinstance(raw_pairs, (list, tuple)) or not (3 <= len(raw_pairs) <= MAX_HAND_EYE_PAIRS):
            raise RoboticsOracleError(
                f"Hand-eye calibration requires between 3 and {MAX_HAND_EYE_PAIRS} rigid-motion pairs.",
                code="INSUFFICIENT_PAIRS",
            )
        for idx, pr in enumerate(raw_pairs):
            if not isinstance(pr, Mapping):
                raise RoboticsOracleError(f"pairs[{idx}] must be a dict with 'A' and 'B'.", code="INVALID_TYPE")
            _assert_allowed_keys(pr, frozenset({"A", "B"}), f"pairs[{idx}]")
            A_m = _validate_se3_matrix(_assert_float_matrix(pr.get("A"), f"pairs[{idx}].A", 4, 4), f"pairs[{idx}].A")
            B_m = _validate_se3_matrix(_assert_float_matrix(pr.get("B"), f"pairs[{idx}].B", 4, 4), f"pairs[{idx}].B")
            A_list.append(A_m)
            B_list.append(B_m)
    elif params.get("robot_poses") is not None and params.get("sensor_poses") is not None:
        input_mode = "absolute_poses"
        mounting = _assert_strict_str(params.get("mounting", "eye_in_hand"), "mounting", choices=("eye_in_hand", "eye_to_hand"), lower=True)
        raw_r = params["robot_poses"]
        raw_s = params["sensor_poses"]
        if not isinstance(raw_r, (list, tuple)) or not isinstance(raw_s, (list, tuple)):
            raise RoboticsOracleError("'robot_poses' and 'sensor_poses' must be lists of 4x4 SE(3) matrices.", code="INVALID_TYPE")
        if len(raw_r) != len(raw_s) or not (4 <= len(raw_r) <= MAX_HAND_EYE_PAIRS + 1):
            raise RoboticsOracleError(
                f"'robot_poses' and 'sensor_poses' must have equal length in [4, {MAX_HAND_EYE_PAIRS + 1}] to form >= 3 relative motions.",
                code="INSUFFICIENT_PAIRS",
            )
        T_r = [_validate_se3_matrix(_assert_float_matrix(m, f"robot_poses[{i}]", 4, 4), f"robot_poses[{i}]") for i, m in enumerate(raw_r)]
        T_s = [_validate_se3_matrix(_assert_float_matrix(m, f"sensor_poses[{i}]", 4, 4), f"sensor_poses[{i}]") for i, m in enumerate(raw_s)]
        for k in range(len(T_r) - 1):
            if mounting == "eye_in_hand":
                # T_r[k] X T_s[k] = T_r[k+1] X T_s[k+1] => (T_r[k]^{-1} T_r[k+1]) X = X (T_s[k] T_s[k+1]^{-1})
                A_list.append(_se3_inv(T_r[k]) @ T_r[k + 1])
                B_list.append(T_s[k] @ _se3_inv(T_s[k + 1]))
            else:
                # Eye-to-hand: T_r[k]^{-1} X T_s[k] = const => (T_r[k] T_r[k+1]^{-1}) X = X (T_s[k] T_s[k+1]^{-1})
                A_list.append(T_r[k] @ _se3_inv(T_r[k + 1]))
                B_list.append(T_s[k] @ _se3_inv(T_s[k + 1]))
    else:
        raise RoboticsOracleError(
            "Provide 'pairs' (>= 3 A_i, B_i SE(3) dicts) or ('robot_poses', 'sensor_poses').",
            code="MISSING_PARAMETER",
        )

    # Verify non-parallel rotation axes (rank >= 2 among rotation axes of A_i)
    axes_A = []
    for A in A_list:
        w = _so3_log(A[:3, :3])
        nw = float(np.linalg.norm(w))
        if nw > 1.0e-8:
            axes_A.append(w / nw)
    if len(axes_A) < 2:
        raise RoboticsOracleError(
            "At least 2 motion pairs must have non-zero rotation.",
            code="DEGENERATE_MOTION_AXES",
        )
    s_axes = np.linalg.svd(np.array(axes_A, dtype=np.float64), compute_uv=False)
    if len(s_axes) < 2 or float(s_axes[1]) < 1.0e-6:
        raise RoboticsOracleError(
            f"Motion rotation axes are parallel/collinear (sigma_2={float(s_axes[1]) if len(s_axes) >= 2 else 0.0:.3e}); non-parallel axes required.",
            code="DEGENERATE_MOTION_AXES",
        )

    # Compute rotation via selected method + cross-check with Kronecker-SVD & Park-Martin
    R_kron = _hand_eye_rot_kronecker_svd(A_list, B_list)
    R_pm = _hand_eye_rot_park_martin(A_list, B_list)

    if method == "kronecker_svd":
        R_X = R_kron
    elif method == "park_martin":
        R_X = R_pm
    else:
        R_X = _hand_eye_rot_tsai_lenz(A_list, B_list)

    t_X, trans_sigma_min, trans_normal_err = _hand_eye_solve_translation(A_list, B_list, R_X)
    X = _se3_from_Rt(R_X, t_X)

    # Per-pair residuals
    per_pair: list[dict[str, float]] = []
    for idx, (A, B) in enumerate(zip(A_list, B_list)):
        frob = float(np.linalg.norm(A @ X - X @ B, ord="fro"))
        rot_e = float(np.linalg.norm(_so3_log((A[:3, :3] @ R_X).T @ (R_X @ B[:3, :3]))))
        trans_e = float(np.linalg.norm((A[:3, :3] - np.eye(3)) @ t_X - (R_X @ B[:3, 3] - A[:3, 3])))
        per_pair.append(
            {
                "pair_index": float(idx),
                "se3_frobenius": frob,
                "rotation_err_rad": rot_e,
                "translation_err_m": trans_e,
            }
        )

    max_frob = max(p["se3_frobenius"] for p in per_pair)
    rms_frob = math.sqrt(sum(p["se3_frobenius"] ** 2 for p in per_pair) / float(len(per_pair)))
    max_rot = max(p["rotation_err_rad"] for p in per_pair)
    max_trans = max(p["translation_err_m"] for p in per_pair)
    cross_method_rad = float(np.linalg.norm(_so3_log(R_kron.T @ R_pm)))

    normalized_inputs: dict[str, Any] = {
        "input_mode": input_mode,
        "method": method,
        "residual_tol": residual_tol,
        "pairs": [{"A": A.tolist(), "B": B.tolist()} for A, B in zip(A_list, B_list)],
    }
    result: dict[str, Any] = {
        "method": method,
        "num_pairs": len(A_list),
        "rotation_axis_sigma_2": float(s_axes[1]),
        "translation_system_sigma_min": trans_sigma_min,
        "X_transform_4x4": X.tolist(),
        "R_X_3x3": R_X.tolist(),
        "t_X": t_X.tolist(),
        "rpy_zyx_rad": _rpy_zyx_from_rot(R_X),
        "so3_orthogonality_err": float(np.linalg.norm(R_X.T @ R_X - np.eye(3), ord="fro")),
        "so3_det": float(np.linalg.det(R_X)),
        "cross_method_kron_vs_pm_rad": cross_method_rad,
        "residuals": {
            "max_se3_frobenius": max_frob,
            "rms_se3_frobenius": rms_frob,
            "max_rotation_err_rad": max_rot,
            "max_translation_err_m": max_trans,
            "translation_normal_eq_err": trans_normal_err,
        },
        "per_pair_residuals": per_pair,
    }
    checks, residuals = _verify_hand_eye_witness(normalized_inputs, result)
    return _seal_action_response("hand_eye_ax_xb_calibration", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Resistant Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "manipulator_ik_and_manipulability": _verify_manipulator_ik_witness,
    "euler_lagrange_manipulator_dynamics": _verify_euler_lagrange_witness,
    "pose_graph_slam_se2_gauss_newton": _verify_slam_se2_witness,
    "astar_and_minimum_snap_trajectory": _verify_astar_and_trajectory_witness,
    "autonomous_vehicle_bicycle_stanley_mpc": _verify_av_bicycle_stanley_witness,
    "hand_eye_ax_xb_calibration": _verify_hand_eye_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 sealing integrity AND re-run from-scratch independent physics/geometry witnesses."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a mapping."]}
    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        return {"valid": False, "reasons": ["Response is not marked ok=True and certificate_verified=True."]}

    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {act!r}."]}

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "reasons": ["Missing required 'inputs', 'result', or 'certificate' mappings."]}

    # 1. Verify cryptographic SHA-256 chain
    exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
    exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    got_in_sha = str(cert.get("inputs_sha256", ""))
    got_res_sha = str(cert.get("result_sha256", ""))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))

    if not hmac.compare_digest(exp_in_sha, got_in_sha):
        reasons.append("inputs_sha256 mismatch (inputs tampered).")
    if not hmac.compare_digest(exp_res_sha, got_res_sha):
        reasons.append("result_sha256 mismatch (result tampered).")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")

    # 2. Independent from-scratch physical/geometric re-verification
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](inputs, result)
    except Exception as exc:
        reasons.append(f"Independent physics re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent physics check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Fuzzer-Safe Canonical Dispatcher
# ---------------------------------------------------------------------------

ROBOTICS_IK_SLAM_PLANNING_AV_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #186: Robotics Inverse Kinematics, Euler-Lagrange Dynamics, SE(2) Pose-Graph SLAM, "
            "Optimal Planning & Autonomous Vehicles Machine-Checked Witness Oracle — Exact Standard/Modified "
            "DH Forward Kinematics & Multi-Start Levenberg-Marquardt/DLS Inverse Kinematics with Geometric "
            "Jacobian, Yoshikawa Manipulability & Singularity Detection; Exact Analytical 2-DOF/3-DOF Planar "
            "& Spatial Euler-Lagrange Manipulator Dynamics (M, C, g, inverse/forward dynamics, passivity "
            "skew-symmetry M_dot - 2C, DOP853 free-swing energy conservation); Exact 2D SE(2) Pose-Graph SLAM "
            "Sparse Gauss-Newton/LM Optimizer with Analytical Edge Jacobians & Zero-Gradient Stationarity; "
            "Admissible A* Grid/Graph Planner (verified against Dijkstra) & Minimum-Jerk/Minimum-Snap Piecewise "
            "Polynomial Trajectory Generator with KKT Optimality Witness; Autonomous Vehicle Kinematic/Dynamic "
            "Bicycle Model (K_us, critical speed, steady-state yaw gain), Pure-Pursuit/Stanley/LQR-MPC Closed-"
            "Loop Path Tracking & Mobileye RSS Longitudinal Safe Distance; and SE(3) Hand-Eye AX=XB Calibration "
            "(Kronecker-SVD, Park-Martin so(3) SVD, Tsai-Lenz + Least-Squares Translation)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Robotics / SLAM / Planning / AV oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific robotics parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = ROBOTICS_IK_SLAM_PLANNING_AV_ORACLE_SCHEMA
TOOL_SCHEMA = ROBOTICS_IK_SLAM_PLANNING_AV_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ROBOTICS_IK_SLAM_PLANNING_AV_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "manipulator_ik_and_manipulability": solve_manipulator_ik_and_manipulability,
    "euler_lagrange_manipulator_dynamics": solve_euler_lagrange_manipulator_dynamics,
    "pose_graph_slam_se2_gauss_newton": solve_pose_graph_slam_se2_gauss_newton,
    "astar_and_minimum_snap_trajectory": solve_astar_and_minimum_snap_trajectory,
    "autonomous_vehicle_bicycle_stanley_mpc": solve_autonomous_vehicle_bicycle_stanley_mpc,
    "hand_eye_ax_xb_calibration": solve_hand_eye_ax_xb_calibration,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise RoboticsOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise RoboticsOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_robotics_ik_slam_planning_av_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict `dispatch(payload)`,
    dual-arg `dispatch(action, params)`, keyword `dispatch(action=..., payload=...)`,
    and JSON-string invocations. Strictly fail-closed with finite RFC-8259 JSON."""
    chosen_action: str | None = None
    try:
        p_dict: dict[str, Any]
        if action is not _UNSET:
            if not isinstance(action, str) or not action.strip():
                return _error_response("Keyword 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = action.strip()
            src = payload if payload is not _UNSET else params
            if src is _UNSET:
                p_dict = {}
            elif src is None:
                return _error_response("Payload cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            elif isinstance(src, str):
                p_dict = _decode_json_object_str(src, "payload")
            elif isinstance(src, Mapping):
                p_dict = dict(src)
            else:
                return _error_response(
                    f"Payload must be a mapping or JSON string, got {type(src).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_PAYLOAD")
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument must be a non-empty action string when two arguments are passed, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty payload string.", code="INVALID_PAYLOAD")
                if not stripped.startswith("{"):
                    return _error_response(
                        "Single string payload must be a JSON object containing 'action'.",
                        code="INVALID_PAYLOAD",
                    )
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )

            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except RoboticsOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_robotics_ik_dynamics_slam_planning_av_oracle = dispatch_robotics_ik_slam_planning_av_oracle
run_robotics_ik_slam_planning_av_oracle = dispatch_robotics_ik_slam_planning_av_oracle
run_tool = dispatch_robotics_ik_slam_planning_av_oracle
execute_tool = dispatch_robotics_ik_slam_planning_av_oracle
dispatch = dispatch_robotics_ik_slam_planning_av_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite & Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete or contains failing invariant.")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha, "file_bytes": len(raw_bytes)}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def _build_cert_slam_square_payload() -> dict[str, Any]:
    """Construct a noisy 8-node closed-loop SE(2) pose graph with exact ground-truth loop closure."""
    true_poses = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, math.pi / 2.0],
        [4.0, 2.0, math.pi / 2.0],
        [4.0, 4.0, math.pi],
        [2.0, 4.0, math.pi],
        [0.0, 4.0, -math.pi / 2.0],
        [0.0, 2.0, -math.pi / 2.0],
    ]
    n = len(true_poses)

    def rel(a: list[float], b: list[float]) -> list[float]:
        Ra_T = _rot2d(-a[2])
        dt = Ra_T @ np.array([b[0] - a[0], b[1] - a[1]], dtype=np.float64)
        return [float(dt[0]), float(dt[1]), _wrap_angle(b[2] - a[2])]

    edges: list[dict[str, Any]] = []
    for k in range(n - 1):
        edges.append({"i": k, "j": k + 1, "measurement": rel(true_poses[k], true_poses[k + 1]), "info_diag": [50.0, 50.0, 200.0], "kind": "odometry"})
    # Loop closures
    edges.append({"i": 7, "j": 0, "measurement": rel(true_poses[7], true_poses[0]), "info_diag": [80.0, 80.0, 300.0], "kind": "loop_closure"})
    edges.append({"i": 6, "j": 1, "measurement": rel(true_poses[6], true_poses[1]), "info_diag": [40.0, 40.0, 120.0], "kind": "loop_closure"})

    # Corrupt initial poses (keep node 0 anchored)
    init_poses = [list(true_poses[0])]
    for k in range(1, n):
        init_poses.append(
            [
                true_poses[k][0] + 0.18 * math.sin(k * 1.1) + 0.06 * k,
                true_poses[k][1] - 0.15 * math.cos(k * 0.9) - 0.04 * k,
                _wrap_angle(true_poses[k][2] + 0.07 * ((-1) ** k)),
            ]
        )
    return {"action": "pose_graph_slam_se2_gauss_newton", "poses": init_poses, "edges": edges, "anchor_node": 0}


def _build_cert_hand_eye_payload() -> tuple[dict[str, Any], np.ndarray]:
    """Build exact 5-pair SE(3) Hand-Eye AX = XB problem with known ground truth X_true."""
    R_true = _rot_from_rpy_zyx(0.35, -0.42, 0.78)
    t_true = np.array([0.12, -0.08, 0.25], dtype=np.float64)
    X_true = _se3_from_Rt(R_true, t_true)
    X_inv = _se3_inv(X_true)

    motion_specs = [
        ([0.45, 0.10, -0.20], [0.25, -0.10, 0.15]),
        ([-0.15, 0.60, 0.25], [-0.18, 0.30, -0.05]),
        ([0.20, -0.35, 0.70], [0.10, 0.22, 0.35]),
        ([-0.55, -0.25, 0.15], [-0.30, -0.15, 0.20]),
        ([0.30, 0.40, -0.50], [0.14, -0.28, -0.12]),
    ]
    pairs = []
    for w_a, t_a in motion_specs:
        A = _se3_from_Rt(_so3_exp(np.array(w_a, dtype=np.float64)), np.array(t_a, dtype=np.float64))
        B = X_inv @ A @ X_true
        pairs.append({"A": A.tolist(), "B": B.tolist()})
    return {"action": "hand_eye_ax_xb_calibration", "pairs": pairs, "method": "kronecker_svd"}, X_true


def certify_robotics_ik_slam_planning_av_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end robotics/SLAM/planning/AV invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: PUMA-560 6-DOF full SE(3) IK + exact FK closure + FD Jacobian parity + Yoshikawa manipulability
    q_ref_puma = [0.45, -0.60, 0.85, -0.35, 0.70, -0.50]
    r_fk_puma = dispatch_robotics_ik_slam_planning_av_oracle(
        {"action": "manipulator_ik_and_manipulability", "mode": "fk", "robot_preset": "puma560", "q": q_ref_puma}
    )
    T_tgt_puma = r_fk_puma["result"]["end_effector_pose"]["transform_4x4"]
    r_ik_puma = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "manipulator_ik_and_manipulability",
            "mode": "ik",
            "robot_preset": "puma560",
            "target_transform": T_tgt_puma,
            "q_init": [0.1, -0.2, 0.3, 0.0, 0.2, 0.0],
            "seed": seed,
        }
    )
    checks["inv01_puma560_6dof_se3_ik_fk_closure_jacobian_and_manipulability"] = bool(
        r_fk_puma.get("ok")
        and r_ik_puma.get("ok")
        and r_ik_puma.get("certificate_verified")
        and r_ik_puma["result"]["ik_diagnostics"]["position_residual_m"] < 1.0e-8
        and r_ik_puma["result"]["ik_diagnostics"]["orientation_residual_rad"] < 1.0e-8
        and r_ik_puma["certificate"]["residuals"]["jacobian_fd_frob_err"] < 1.0e-6
        and r_ik_puma["result"]["manipulability"]["yoshikawa_manipulability"] > 1.0e-3
    )

    # Inv 02: Planar 2R singularity detection (elbow straight q2=0 -> w==0) & SCARA prismatic joint IK
    r_sing = dispatch_robotics_ik_slam_planning_av_oracle(
        {"action": "manipulator_ik_and_manipulability", "mode": "fk", "robot_preset": "planar_2r", "q": [0.4, 0.0]}
    )
    r_scara_fk = dispatch_robotics_ik_slam_planning_av_oracle(
        {"action": "manipulator_ik_and_manipulability", "mode": "fk", "robot_preset": "scara_rrpr", "q": [0.5, -0.9, 0.14, 0.3]}
    )
    r_scara_ik = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "manipulator_ik_and_manipulability",
            "mode": "ik",
            "robot_preset": "scara_rrpr",
            "pose_mode": "position",
            "target_position": r_scara_fk["result"]["end_effector_pose"]["position"],
            "seed": seed,
        }
    )
    checks["inv02_singularity_detection_and_scara_prismatic_ik"] = bool(
        r_sing.get("ok")
        and r_sing["result"]["manipulability"]["near_singular"] is True
        and r_sing["result"]["manipulability"]["yoshikawa_manipulability"] < 1.0e-12
        and r_scara_ik.get("ok")
        and r_scara_ik.get("certificate_verified")
        and r_scara_ik["result"]["ik_diagnostics"]["position_residual_m"] < 1.0e-8
    )

    # Inv 03: 2-DOF Planar Euler-Lagrange dynamics (SPD M, passivity M_dot-2C skew-symmetric, free-swing energy)
    r_dyn_2r = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "euler_lagrange_manipulator_dynamics",
            "model_type": "planar_2r",
            "q": [0.7, -0.9],
            "qd": [1.1, -0.8],
            "qdd_desired": [0.4, -0.5],
            "tau_applied": [8.0, -2.5],
            "free_swing_duration_s": 1.2,
        }
    )
    checks["inv03_euler_lagrange_2dof_passivity_and_energy_conservation"] = bool(
        r_dyn_2r.get("ok")
        and r_dyn_2r.get("certificate_verified")
        and r_dyn_2r["result"]["mass_matrix_eig_min"] > 0.0
        and r_dyn_2r["result"]["passivity_skew_symmetry_frob_err"] < 1.0e-12
        and r_dyn_2r["result"]["free_swing_energy_conservation"]["max_rel_energy_drift"] < 1.0e-10
    )

    # Inv 04: 3-DOF Planar & 3-DOF Spatial Euler-Lagrange dynamics
    r_dyn_3p = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "euler_lagrange_manipulator_dynamics",
            "model_type": "planar_3r",
            "q": [0.4, -0.6, 0.8],
            "qd": [0.6, -0.9, 0.5],
            "free_swing_duration_s": 0.8,
        }
    )
    r_dyn_3s = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "euler_lagrange_manipulator_dynamics",
            "model_type": "spatial_3r",
            "q": [0.5, 0.35, -0.75],
            "qd": [1.2, -0.6, 0.9],
            "free_swing_duration_s": 0.8,
        }
    )
    checks["inv04_euler_lagrange_3dof_planar_and_spatial_passivity_energy"] = bool(
        r_dyn_3p.get("ok")
        and r_dyn_3p.get("certificate_verified")
        and r_dyn_3s.get("ok")
        and r_dyn_3s.get("certificate_verified")
        and r_dyn_3p["result"]["passivity_skew_symmetry_frob_err"] < 1.0e-12
        and r_dyn_3s["result"]["passivity_skew_symmetry_frob_err"] < 1.0e-12
        and r_dyn_3s["result"]["free_swing_energy_conservation"]["max_rel_energy_drift"] < 1.0e-10
    )

    # Inv 05: SE(2) Pose-Graph SLAM exact loop closure recovery & zero-gradient stationarity
    slam_pay = _build_cert_slam_square_payload()
    r_slam = dispatch_robotics_ik_slam_planning_av_oracle(slam_pay)
    checks["inv05_se2_pose_graph_slam_loop_closure_chi2_and_stationarity"] = bool(
        r_slam.get("ok")
        and r_slam.get("certificate_verified")
        and r_slam["result"]["chi2_before"] > 1.0
        and r_slam["result"]["chi2_after"] < 1.0e-18
        and r_slam["result"]["final_gradient_norm"] < 1.0e-9
    )

    # Inv 06: SE(2) Pose-Graph SLAM with inconsistent noisy loop closure still reaches exact stationarity
    slam_noisy = copy.deepcopy(slam_pay)
    slam_noisy["edges"][-1]["measurement"][0] += 0.12
    slam_noisy["edges"][-1]["measurement"][2] = _wrap_angle(slam_noisy["edges"][-1]["measurement"][2] - 0.04)
    r_slam_noisy = dispatch_robotics_ik_slam_planning_av_oracle(slam_noisy)
    checks["inv06_se2_pose_graph_slam_noisy_inconsistent_loop_stationarity"] = bool(
        r_slam_noisy.get("ok")
        and r_slam_noisy.get("certificate_verified")
        and r_slam_noisy["result"]["chi2_after"] < r_slam_noisy["result"]["chi2_before"]
        and r_slam_noisy["result"]["final_gradient_norm"] < 1.0e-9
    )

    # Inv 07: A* 2D occupancy grid (8-connected obstacle maze) == Dijkstra + chained Minimum-Snap trajectory
    grid_maze = [
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0, 0, 0, 1],
        [0, 0, 0, 1, 0, 1, 0, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
    ]
    r_astar_snap = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "astar_and_minimum_snap_trajectory",
            "grid": grid_maze,
            "start": [0, 0],
            "goal": [6, 7],
            "connectivity": 8,
            "allow_corner_cutting": False,
            "resolution_m": 0.5,
            "fit_trajectory_to_astar": True,
            "order": "min_snap",
            "total_time_s": 12.0,
        }
    )
    checks["inv07_astar_grid_dijkstra_parity_and_chained_min_snap"] = bool(
        r_astar_snap.get("ok")
        and r_astar_snap.get("certificate_verified")
        and r_astar_snap["result"]["path_planning"]["path_found"] is True
        and abs(r_astar_snap["result"]["path_planning"]["cost_astar"] - r_astar_snap["result"]["path_planning"]["cost_dijkstra"]) < 1.0e-12
        and r_astar_snap["certificate"]["residuals"]["trajectory_bc_max_err"] < 1.0e-11
        and r_astar_snap["certificate"]["residuals"]["trajectory_continuity_max_err"] < 1.0e-11
        and r_astar_snap["certificate"]["residuals"]["trajectory_kkt_nullspace_rel_err"] < 1.0e-9
    )

    # Inv 08: Standalone 3D Minimum-Jerk (quintic) & Minimum-Snap (septic) multi-waypoint corridor
    r_min_jerk = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "astar_and_minimum_snap_trajectory",
            "waypoints": [[0.0, 0.0, 0.0], [2.0, 1.5, 1.0], [5.0, -0.5, 2.5], [7.0, 2.0, 1.0]],
            "segment_times": [2.0, 2.5, 2.0],
            "order": "min_jerk",
            "start_velocity": [0.5, 0.0, 0.0],
            "end_velocity": [0.0, 0.0, 0.0],
            "max_velocity": 5.0,
            "max_acceleration": 8.0,
        }
    )
    checks["inv08_min_jerk_3d_quintic_bvp_continuity_and_kkt"] = bool(
        r_min_jerk.get("ok")
        and r_min_jerk.get("certificate_verified")
        and r_min_jerk["result"]["trajectory"]["polynomial_degree"] == 5
        and r_min_jerk["certificate"]["residuals"]["trajectory_bc_max_err"] < 1.0e-11
        and r_min_jerk["certificate"]["residuals"]["trajectory_kkt_nullspace_rel_err"] < 1.0e-9
    )

    # Inv 09: AV Bicycle model (understeer + oversteer critical speed), Stanley, Pure-Pursuit & LQR/MPC convergence
    r_av_all = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "autonomous_vehicle_bicycle_stanley_mpc",
            "v_x_mps": 15.0,
            "steady_steer_rad": 0.05,
            "controller": "all",
            "initial_pose": [0.0, 2.5, 0.12],
            "horizon_s": 8.0,
            "dt_s": 0.02,
            "rss": {
                "v_rear_mps": 25.0,
                "v_front_mps": 20.0,
                "response_time_s": 0.6,
                "a_max_accel_mps2": 2.5,
                "a_min_brake_mps2": 4.0,
                "a_max_brake_mps2": 8.0,
            },
        }
    )
    checks["inv09_av_bicycle_stanley_pure_pursuit_mpc_and_rss"] = bool(
        r_av_all.get("ok")
        and r_av_all.get("certificate_verified")
        and r_av_all["result"]["bicycle_model"]["dynamic"]["steer_regime"] == "understeer"
        and r_av_all["result"]["bicycle_model"]["dynamic"]["dynamically_stable"] is True
        and r_av_all["result"]["path_tracking"]["stanley"]["final_abs_crosstrack_m"] < 0.05
        and r_av_all["result"]["path_tracking"]["pure_pursuit"]["final_abs_crosstrack_m"] < 0.05
        and r_av_all["result"]["path_tracking"]["mpc"]["final_abs_crosstrack_m"] < 0.05
        and r_av_all["result"]["rss_longitudinal"]["collision_free_at_d_min"] is True
    )

    # Inv 10: Oversteer critical-speed instability witness & circular path tracking
    r_av_over = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "autonomous_vehicle_bicycle_stanley_mpc",
            "vehicle": {"l_f": 1.6, "l_r": 1.1, "mass_kg": 1500.0, "I_z_kg_m2": 2400.0, "C_f_N_per_rad": 110_000.0, "C_r_N_per_rad": 55_000.0},
            "v_x_mps": 12.0,
            "steady_steer_rad": 0.04,
            "controller": "stanley",
            "reference_path": {"kind": "circle", "radius_m": 35.0, "arc_angle_rad": math.pi / 2.0, "center_x": 0.0, "center_y": 35.0},
            "initial_pose": [0.0, 1.5, 0.0],
            "horizon_s": 5.0,
        }
    )
    v_crit_over = r_av_over["result"]["bicycle_model"]["dynamic"]["critical_speed_mps"]
    r_av_above_crit = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "autonomous_vehicle_bicycle_stanley_mpc",
            "vehicle": {"l_f": 1.6, "l_r": 1.1, "mass_kg": 1500.0, "I_z_kg_m2": 2400.0, "C_f_N_per_rad": 110_000.0, "C_r_N_per_rad": 55_000.0},
            "v_x_mps": float(v_crit_over) + 5.0,
            "steady_steer_rad": 0.02,
            "controller": "stanley",
            "horizon_s": 4.0,
        }
    )
    checks["inv10_oversteer_critical_speed_stability_flip_and_circle_tracking"] = bool(
        r_av_over.get("ok")
        and r_av_over["result"]["bicycle_model"]["dynamic"]["steer_regime"] == "oversteer"
        and r_av_over["result"]["bicycle_model"]["dynamic"]["dynamically_stable"] is True
        and r_av_above_crit.get("ok")
        and r_av_above_crit["result"]["bicycle_model"]["dynamic"]["dynamically_stable"] is False
    )

    # Inv 11: Hand-Eye Calibration AX=XB exact SE(3) recovery via Kronecker-SVD, Park-Martin & Tsai-Lenz
    he_pay, X_true = _build_cert_hand_eye_payload()
    r_he_kron = dispatch_robotics_ik_slam_planning_av_oracle(he_pay)
    he_pm = copy.deepcopy(he_pay)
    he_pm["method"] = "park_martin"
    r_he_pm = dispatch_robotics_ik_slam_planning_av_oracle(he_pm)
    he_tl = copy.deepcopy(he_pay)
    he_tl["method"] = "tsai_lenz"
    r_he_tl = dispatch_robotics_ik_slam_planning_av_oracle(he_tl)
    err_kron = float(np.linalg.norm(np.asarray(r_he_kron["result"]["X_transform_4x4"]) - X_true, ord="fro"))
    err_pm = float(np.linalg.norm(np.asarray(r_he_pm["result"]["X_transform_4x4"]) - X_true, ord="fro"))
    err_tl = float(np.linalg.norm(np.asarray(r_he_tl["result"]["X_transform_4x4"]) - X_true, ord="fro"))
    checks["inv11_hand_eye_ax_xb_exact_se3_recovery_three_solvers"] = bool(
        r_he_kron.get("ok")
        and r_he_kron.get("certificate_verified")
        and r_he_pm.get("ok")
        and r_he_tl.get("ok")
        and err_kron < 1.0e-12
        and err_pm < 1.0e-12
        and err_tl < 1.0e-11
        and r_he_kron["result"]["so3_orthogonality_err"] < 1.0e-12
        and r_he_kron["result"]["residuals"]["max_se3_frobenius"] < 1.0e-12
    )

    # Inv 12: Eye-in-hand absolute pose trajectory calibration & parallel-axis degeneracy rejection
    T_target_world = _se3_from_Rt(_rot_from_rpy_zyx(0.2, 0.3, -0.4), np.array([1.2, -0.5, 0.8], dtype=np.float64))
    robot_abs = [
        _se3_from_Rt(_rot_from_rpy_zyx(0.1, 0.0, 0.0), np.array([0.3, 0.1, 0.5])),
        _se3_from_Rt(_rot_from_rpy_zyx(0.5, -0.3, 0.4), np.array([0.5, -0.2, 0.6])),
        _se3_from_Rt(_rot_from_rpy_zyx(-0.2, 0.6, -0.5), np.array([0.2, 0.4, 0.7])),
        _se3_from_Rt(_rot_from_rpy_zyx(0.3, 0.2, 0.9), np.array([0.6, 0.3, 0.4])),
        _se3_from_Rt(_rot_from_rpy_zyx(-0.6, -0.4, 0.2), np.array([0.4, -0.4, 0.8])),
    ]
    sensor_abs = [_se3_inv(Tr @ X_true) @ T_target_world for Tr in robot_abs]
    r_he_abs = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "hand_eye_ax_xb_calibration",
            "robot_poses": [m.tolist() for m in robot_abs],
            "sensor_poses": [m.tolist() for m in sensor_abs],
            "mounting": "eye_in_hand",
        }
    )
    err_abs = float(np.linalg.norm(np.asarray(r_he_abs["result"]["X_transform_4x4"]) - X_true, ord="fro"))
    # Parallel rotation axes must fail closed
    par_pairs = []
    for ang in (0.3, 0.7, 1.1):
        A_p = _se3_from_Rt(_so3_exp(np.array([0.0, 0.0, ang])), np.array([0.1, 0.2, 0.0]))
        B_p = _se3_inv(X_true) @ A_p @ X_true
        par_pairs.append({"A": A_p.tolist(), "B": B_p.tolist()})
    r_he_par = dispatch_robotics_ik_slam_planning_av_oracle({"action": "hand_eye_ax_xb_calibration", "pairs": par_pairs})
    checks["inv12_hand_eye_eye_in_hand_abs_poses_and_parallel_axis_rejection"] = bool(
        r_he_abs.get("ok")
        and r_he_abs.get("certificate_verified")
        and err_abs < 1.0e-12
        and r_he_par.get("ok") is False
        and r_he_par.get("error_code") == "DEGENERATE_MOTION_AXES"
    )

    # Inv 13: Anti-tamper verifier accepts honest certs & rejects mutated + re-signed forged physics across ALL 6 actions
    honest_6 = [r_ik_puma, r_dyn_2r, r_slam, r_astar_snap, r_av_all, r_he_kron]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_6)
    mutations = [
        lambda r: r["result"]["joint_solution"].__setitem__(0, r["result"]["joint_solution"][0] + 0.05),
        lambda r: r["result"]["inverse_dynamics_tau"].__setitem__(0, r["result"]["inverse_dynamics_tau"][0] + 1.5),
        lambda r: r["result"]["optimized_poses"][1].__setitem__(0, r["result"]["optimized_poses"][1][0] + 0.2),
        lambda r: r["result"]["path_planning"].__setitem__("cost_astar", r["result"]["path_planning"]["cost_astar"] - 0.5),
        lambda r: r["result"]["rss_longitudinal"].__setitem__("d_min_rss_m", r["result"]["rss_longitudinal"]["d_min_rss_m"] - 2.0),
        lambda r: r["result"]["X_transform_4x4"][0].__setitem__(3, r["result"]["X_transform_4x4"][0][3] + 0.05),
    ]
    forged_all_rejected = True
    for r_orig, mutate in zip(honest_6, mutations):
        forged = copy.deepcopy(r_orig)
        mutate(forged)
        # Re-sign every SHA-256 over the forged result to prove physics verifier cannot be fooled by hash re-signing
        forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
        sb = {
            "action": forged["certificate"]["action"],
            "verifier_version": forged["certificate"]["verifier_version"],
            "inputs_sha256": forged["certificate"]["inputs_sha256"],
            "result_sha256": forged["certificate"]["result_sha256"],
            "checks": forged["certificate"]["checks"],
            "residuals": forged["certificate"]["residuals"],
            "all_checks_passed": True,
        }
        fsha = _canonical_sha256(sb)
        forged["certificate"]["sha256"] = fsha
        forged["sha256"] = fsha
        if verify_oracle_response_certificate(forged)["valid"] is not False:
            forged_all_rejected = False
            break
    checks["inv13_anti_tamper_rejects_forged_physics_all_six_actions"] = bool(honest_ok and forged_all_rejected)

    # Inv 14: OpenAI tool schema & 5-form dispatcher equivalence
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    dyn_p = {"model_type": "planar_2r", "q": [0.5, -0.4], "qd": [0.3, 0.2], "free_swing_duration_s": 0.4}
    d1 = dispatch_robotics_ik_slam_planning_av_oracle({"action": "euler_lagrange_manipulator_dynamics", **dyn_p})
    d2 = dispatch_robotics_ik_slam_planning_av_oracle("euler_lagrange_manipulator_dynamics", dyn_p)
    d3 = dispatch_robotics_ik_slam_planning_av_oracle(action="euler_lagrange_manipulator_dynamics", payload=dyn_p)
    d4 = dispatch_robotics_ik_slam_planning_av_oracle({"action": "euler_lagrange_manipulator_dynamics", "params": dyn_p})
    d5 = dispatch_robotics_ik_slam_planning_av_oracle(_strict_dumps({"action": "euler_lagrange_manipulator_dynamics", **dyn_p}))
    checks["inv14_openai_tool_schema_and_five_form_dispatcher_equivalence"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON + path traversal rejected
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    bad_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_robotics_action"},
        {"action": "euler_lagrange_manipulator_dynamics", "gravity": float("nan")},
        {"action": "euler_lagrange_manipulator_dynamics", "gravity": float("inf")},
        {"action": "euler_lagrange_manipulator_dynamics", "gravity": True},
        {"action": "manipulator_ik_and_manipulability", "robot_preset": "planar_2r", "target_position": [5.0, 0.0]},
        {"action": "pose_graph_slam_se2_gauss_newton", "poses": [[0, 0, 0], [1, 0, 0], [2, 0, 0]], "edges": [{"i": 0, "j": 1, "measurement": [1, 0, 0]}]},
        {"action": "hand_eye_ax_xb_calibration", "pairs": []},
        {"action": "euler_lagrange_manipulator_dynamics", "params": deep_obj},
        "{not-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in bad_cases:
        rb = dispatch_robotics_ik_slam_planning_av_oracle(bad)
        s_bad = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not s_bad:
            adv_ok = False
            break
    pt_rej = False
    try:
        _validate_safe_out_path("../escape.json")
    except RoboticsOracleError:
        pt_rej = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and pt_rej)

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_ik_repeat = dispatch_robotics_ik_slam_planning_av_oracle(
        {
            "action": "manipulator_ik_and_manipulability",
            "mode": "ik",
            "robot_preset": "puma560",
            "target_transform": T_tgt_puma,
            "q_init": [0.1, -0.2, 0.3, 0.0, 0.2, 0.0],
            "seed": seed,
        }
    )
    r_he_repeat = dispatch_robotics_ik_slam_planning_av_oracle(he_pay)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_ik_puma["sha256"] == r_ik_repeat["sha256"]
        and r_he_kron["sha256"] == r_he_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "puma560_ik_pos_residual_m": r_ik_puma["result"]["ik_diagnostics"]["position_residual_m"],
        "puma560_ik_ori_residual_rad": r_ik_puma["result"]["ik_diagnostics"]["orientation_residual_rad"],
        "puma560_yoshikawa_w": r_ik_puma["result"]["manipulability"]["yoshikawa_manipulability"],
        "dyn_2dof_passivity_skew_err": r_dyn_2r["result"]["passivity_skew_symmetry_frob_err"],
        "dyn_2dof_free_swing_rel_drift": r_dyn_2r["result"]["free_swing_energy_conservation"]["max_rel_energy_drift"],
        "dyn_spatial3r_free_swing_rel_drift": r_dyn_3s["result"]["free_swing_energy_conservation"]["max_rel_energy_drift"],
        "slam_chi2_before": r_slam["result"]["chi2_before"],
        "slam_chi2_after": r_slam["result"]["chi2_after"],
        "slam_final_grad_norm": r_slam["result"]["final_gradient_norm"],
        "astar_optimal_cost_m": r_astar_snap["result"]["path_planning"]["cost_astar"],
        "min_snap_bc_max_err": r_astar_snap["certificate"]["residuals"]["trajectory_bc_max_err"],
        "min_snap_kkt_rel_err": r_astar_snap["certificate"]["residuals"]["trajectory_kkt_nullspace_rel_err"],
        "av_stanley_final_crosstrack_m": r_av_all["result"]["path_tracking"]["stanley"]["final_abs_crosstrack_m"],
        "av_rss_d_min_m": r_av_all["result"]["rss_longitudinal"]["d_min_rss_m"],
        "av_oversteer_v_crit_mps": v_crit_over,
        "hand_eye_max_ax_xb_frob": r_he_kron["result"]["residuals"]["max_se3_frobenius"],
        "hand_eye_so3_ortho_err": r_he_kron["result"]["so3_orthogonality_err"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": summary,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise RoboticsOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_robotics_ik_slam_planning_av_oracle
run_certification = certify_robotics_ik_slam_planning_av_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-75F — Tool #186: Robotics Inverse Kinematics, Euler-Lagrange Dynamics, "
            "SE(2) Pose-Graph SLAM, Optimal Planning & Autonomous Vehicles Witness Oracle."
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
    parser.add_argument("--demo", action="store_true", help="Run live verification demo without disk write.")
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
        res = dispatch_robotics_ik_slam_planning_av_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_robotics_ik_slam_planning_av_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except RoboticsOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_robotics_ik_slam_planning_av_oracle(out_path=out_p, seed=args.seed)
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
    "RoboticsOracleError",
    "owner_sovereign_contract",
    "solve_manipulator_ik_and_manipulability",
    "solve_euler_lagrange_manipulator_dynamics",
    "solve_pose_graph_slam_se2_gauss_newton",
    "solve_astar_and_minimum_snap_trajectory",
    "solve_autonomous_vehicle_bicycle_stanley_mpc",
    "solve_hand_eye_ax_xb_calibration",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_robotics_ik_slam_planning_av_oracle",
    "certify_oracle",
    "run_certification",
    "ROBOTICS_IK_SLAM_PLANNING_AV_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_robotics_ik_slam_planning_av_oracle",
    "dispatch_robotics_ik_dynamics_slam_planning_av_oracle",
    "run_robotics_ik_slam_planning_av_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
