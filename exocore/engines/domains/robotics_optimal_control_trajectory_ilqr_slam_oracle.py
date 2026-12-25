#!/usr/bin/env python3
"""Wave-37J Tool #111 / Super-Engine #65:
Nonlinear Optimal Control (iLQR), SE(2) Factor-Graph Pose-Graph SLAM (Lie-Manifold
Gauss-Newton / Levenberg-Marquardt), Constrained Receding-Horizon Linear MPC &
C^4 Minimum-Snap 7th-Order Piecewise Polynomial Trajectory Super-Engine
(`robotics_optimal_control_trajectory_ilqr_slam_oracle.py`).

100% deterministic, zero-fabrication robotics optimal control & estimation super-engine
built purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch,
ZERO eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
guaranteed strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path; Owner-Sovereign `base_weight_mutation == 0.0`).

Five Deterministic Actions (Zero Stubs):
  1. `solve_ilqr_trajectory`:
     - Nonlinear Iterative LQR (Backward-Forward Riccati with Tassa-2012 Levenberg-Marquardt
       regularization & Armijo backtracking line search) using exact variational RK4
       discretization Jacobians (f_x, f_u) cross-checked against central finite differences.
     - Supports `unicycle` (nonholonomic parking), `diff_drive` (two-wheel differential drive),
       `pendulum` (nonlinear inverted-pendulum swing-up from theta=0 to theta=pi), and
       `double_integrator` (exact 1-iteration discrete Riccati LQR parity benchmark).
     - Proves strictly decreasing accepted quadratic cost, terminal goal error < 1e-3, and
       strict Bellman backward-pass positive-definite Q_uu regularization on every pass.

  2. `solve_se2_pose_graph_slam`:
     - 2D SE(2) Lie-Manifold Factor-Graph Pose-Graph SLAM solver (Gauss-Newton /
       Levenberg-Marquardt) with exact SE(2) exponential, logarithm, adjoint Ad(T), and
       exact closed-form inverse right Jacobian J_r^{-1}(e).
     - Exact relative-pose residual e_ij = log(Z_ij^{-1} T_i^{-1} T_j)^vee and exact
       analytical Jacobians J_j = J_r^{-1}(e_ij), J_i = -J_r^{-1}(e_ij) Ad(T_j^{-1} T_i)
       cross-checked against on-manifold central finite differences.
     - Solves built-in multi-loop closed-loop trajectories (24-40 poses with noisy odometry
       and loop closures) or custom pose graphs, proving > 90% ATE and chi^2 residual
       reduction while preserving anchored origin pose T_0 = I identically.

  3. `run_constrained_mpc`:
     - Receding-horizon constrained discrete-time Linear MPC on `double_integrator`,
       `spring_mass` (exact matrix-exponential ZOH discretization), or custom LTI plants
       with hard box actuator saturation |u_k| <= u_max.
     - Computes exact infinite-horizon DARE terminal cost P for provable closed-loop
       Lyapunov stability, condenses the strictly convex QP over horizon H, and solves to
       machine-precision KKT optimality via Primal-Dual Active-Set + safeguarded FISTA
       projected gradient.
     - Proves 100% constraint satisfaction across all steps (with genuinely active saturation),
       strict Lyapunov value-function descent, asymptotic convergence to origin, and exact
       unconstrained parity with DARE LQR.

  4. `plan_min_snap_trajectory`:
     - Exact C^4 minimum-snap 7th-order piecewise polynomial multi-segment waypoint
       trajectory generator minimizing integral (d^4 x / dt^4)^2 dt via exact Richter-Bry-Roy
       reduced SPD block-tridiagonal / linear KKT solve in normalized segment time.
     - Verifies exact waypoint interpolation (< 1e-11), exact C^0, C^1, C^2, C^3, C^4 (plus
       natural KKT C^5, C^6) continuity across every internal knot (< 1e-10), and strictly
       lower snap energy than BOTH clamped cubic splines and smooth minimum-jerk splines.

  5. `certify_robotics_control_suite`:
     - End-to-end deterministic certification across all 4 engines verifying >= 12
       quantitative invariants and sealing a tamper-evident SHA-256 receipt.
"""
from __future__ import annotations

import argparse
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
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "robotics_optimal_control_trajectory_ilqr_slam_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 111
SUPER_ENGINE_NUMBER = 65
WAVE_TAG = "Wave-37J"
SCHEMA_VERSION = "exocore.robotics_optimal_control_trajectory_ilqr_slam_oracle.v1"
RECEIPT_SCHEMA_VERSION = (
    "exocore.robotics_optimal_control_trajectory_ilqr_slam_oracle_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/robotics_ilqr_slam_mpc_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "solve_ilqr_trajectory",
    "solve_se2_pose_graph_slam",
    "run_constrained_mpc",
    "plan_min_snap_trajectory",
    "certify_robotics_control_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1_000_000_000

# Per-engine numerical caps
MAX_ILQR_HORIZON = 400
MAX_ILQR_ITERS = 300
MAX_SLAM_POSES = 120
MAX_SLAM_EDGES = 600
MAX_SLAM_ITERS = 100
MAX_MPC_HORIZON = 40
MAX_MPC_SIM_STEPS = 400
MAX_MPC_STATE_DIM = 8
MAX_MPC_INPUT_DIM = 4
MAX_SNAP_WAYPOINTS = 40
MAX_SNAP_DIMS = 6
MAX_SNAP_SAMPLES = 4_000

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "builtins.",
    "open('/etc/",
    'open("/etc/',
    "../etc/passwd",
    "/etc/passwd",
    "169.254.169.254",
    "8.8.8.8",
    "attach database",
    "detach database",
    "load_extension",
    "pragma ",
    "$(printf",
    "$(",
)

_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "horizon": (2, MAX_ILQR_HORIZON),
    "max_iters": (1, MAX_ILQR_ITERS),
    "num_poses": (4, MAX_SLAM_POSES),
    "sim_steps": (1, MAX_MPC_SIM_STEPS),
    "mpc_horizon": (1, MAX_MPC_HORIZON),
    "samples_per_segment": (4, 500),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-37J Tool #111 / Super-Engine #65: "
            "Nonlinear Optimal Control (iLQR), SE(2) Factor-Graph Pose-Graph SLAM "
            "(Lie-Manifold Gauss-Newton / LM), Constrained Receding-Horizon Linear MPC & "
            "C^4 Minimum-Snap 7th-Order Piecewise Polynomial Trajectory Super-Engine "
            "(pure stdlib + NumPy ONLY; zero scipy/eval/exec/compile/shell=True/pickle/yaml/"
            "network; strict finite JSON on every return path; Owner-Sovereign). "
            "Actions: "
            "`solve_ilqr_trajectory` (nonlinear iLQR backward-forward Riccati with LM Q_uu "
            "PD regularization & Armijo line search for unicycle/diff-drive parking, inverted "
            "pendulum swing-up, and linear LQR parity, proving strictly decreasing cost & "
            "terminal error < 1e-3); "
            "`solve_se2_pose_graph_slam` (exact SE(2) Lie-manifold Gauss-Newton/LM factor-graph "
            "SLAM with exact e_ij = log(Z_ij^{-1} T_i^{-1} T_j) and analytical Jacobians J_i, J_j "
            "over multi-loop 24-40 pose trajectories, proving > 90% ATE & chi^2 reduction with "
            "anchored T_0 = I); "
            "`run_constrained_mpc` (exact DARE-stabilized constrained discrete-time MPC via "
            "Primal-Dual Active-Set + projected gradient QP on double-integrator / spring-mass "
            "with hard |u_k| <= u_max saturation, proving 100% constraint satisfaction & "
            "asymptotic convergence to origin); "
            "`plan_min_snap_trajectory` (exact C^4 minimum-snap 7th-order piecewise polynomial "
            "trajectory minimizing integral (d^4 x / dt^4)^2 dt, verifying < 1e-11 waypoint "
            "interpolation, < 1e-10 C^0..C^4 continuity, and strictly lower snap energy than "
            "cubic splines); "
            "`certify_robotics_control_suite` (full certification across all 4 engines with "
            ">= 12 verified invariants, base_weight_mutation == 0.0, and SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Super-engine action to execute (alias: `mode`).",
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
                        "`solve_ilqr_trajectory` -> {system?, x0?, x_goal?, horizon?, dt?, "
                        "Q_diag?, R_diag?, Qf_diag?, max_iters?, init_reg?, u_init?, "
                        "plant_params?, tol?, return_trajectory?}; "
                        "`solve_se2_pose_graph_slam` -> {scenario?, num_poses?, seed?, "
                        "odom_trans_std?, odom_rot_std?, loop_trans_std?, loop_rot_std?, "
                        "max_iters?, init_lambda?, init_poses?, edges?, ground_truth_poses?, "
                        "return_trajectory?}; "
                        "`run_constrained_mpc` -> {plant?, x0?, u_max?, u_min?, dt?, "
                        "mpc_horizon?, sim_steps?, Q_diag?, R_diag?, A?, B?, plant_params?, "
                        "return_trajectory?}; "
                        "`plan_min_snap_trajectory` -> {waypoints?, segment_times?, "
                        "start_vel?, start_acc?, start_jerk?, end_vel?, end_acc?, end_jerk?, "
                        "samples_per_segment?, return_samples?}; "
                        "`certify_robotics_control_suite` -> {write_cert?, out_path?}."
                    ),
                },
            },
            "required": ["params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
ROBOTICS_ILQR_SLAM_MPC_TOOL_SCHEMA = TOOL_SCHEMA
ROBOTICS_OPTIMAL_CONTROL_TRAJECTORY_ILQR_SLAM_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_ROBOTICS_ILQR_SLAM_MPC_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization, SHA-256 Receipts & Fail-Closed Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 8:
        raise ValueError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered in output: {fv!r}")
        if fv == 0.0:
            return 0.0
        return fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 32_768:
            raise ValueError(f"Output numpy array too large to serialize ({obj.size} elements)")
        if np.iscomplexobj(obj):
            raise ValueError("Complex numpy array must be decomposed to real/imag before JSON")
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    raise ValueError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(
    error: str,
    *,
    mode: str | None = None,
    error_code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
        payload["action"] = str(mode)
    return _finalize_result(payload)


def _owner_sovereign_block() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "strict_finite_json": True,
    }


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": _owner_sovereign_block(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt_bytes = _strict_dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    return _finalize_result(receipt)


def verify_robotics_control_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_bytes = p.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            file_bytes = len(raw_bytes)
            data = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
            file_sha = None
            file_bytes = None
        else:
            return _finalize_result({"valid": False, "error": "Receipt must be a mapping or path"})

        if not isinstance(data, dict):
            return _finalize_result({"valid": False, "error": "Receipt JSON must decode to an object"})

        stored_payload_sha = data.get("payload_sha256")
        stored_receipt_sha = data.get("receipt_sha256")
        payload = data.get("payload")
        if (
            not isinstance(stored_payload_sha, str)
            or not isinstance(stored_receipt_sha, str)
            or not isinstance(payload, dict)
        ):
            return _finalize_result({"valid": False, "error": "Missing required SHA-256 receipt fields"})

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(payload), sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(envelope), sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        base_mut = data.get("owner_sovereign", {}).get("base_weight_mutation")
        sovereign_ok = base_mut == 0.0
        all_verified = bool(payload.get("all_verified") is True)

        out: dict[str, Any] = {
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "all_verified": all_verified,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": sovereign_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        }
        if file_sha is not None and file_bytes is not None:
            out["file_sha256"] = file_sha
            out["file_bytes"] = int(file_bytes)
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result({"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")})


verify_receipt = verify_robotics_control_receipt


def _check_input_tree(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iterative fail-closed pre-validator blocking deep nesting, NaN/Inf, huge strings & injections."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise ValueError(f"Input payload exceeded maximum element count ({MAX_TOTAL_PARAM_NODES})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeded maximum allowed ({max_depth})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ValueError(f"Integer magnitude exceeds safe cap ({MAX_SAFE_INT})")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur) or abs(cur) > MAX_SAFE_MAGNITUDE:
                raise ValueError(f"Non-finite or out-of-range float value: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(f"String argument exceeds maximum length ({MAX_STRING_LEN})")
            low = cur.lower()
            for pat in _FORBIDDEN_SUBSTRINGS:
                if pat in low:
                    raise ValueError(f"Rejected disallowed injection or traversal pattern: {pat!r}")
            continue
        if isinstance(cur, dict):
            if len(cur) > 256:
                raise ValueError("Input dict exceeds maximum key count (256)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ValueError("All dict keys must be short strings")
                low_k = k.lower()
                for pat in _FORBIDDEN_SUBSTRINGS:
                    if pat in low_k:
                        raise ValueError(f"Rejected disallowed key pattern: {pat!r}")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > 4_096:
                raise ValueError("Input sequence exceeds maximum length (4096)")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ValueError(f"Unsupported input type: {type(cur).__name__}")


def _validate_generic_caps(params: Mapping[str, Any]) -> None:
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}"
                )
            if val < lo or val > hi:
                raise ValueError(f"Parameter '{key}'={val} outside allowed range [{lo}, {hi}]")


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ValueError(f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]")
    return int(val)


def _as_float(
    val: Any,
    name: str,
    *,
    min_val: float,
    max_val: float,
    allow_equal_min: bool = True,
    allow_equal_max: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if (fv < min_val) or (not allow_equal_min and fv <= min_val):
        raise ValueError(f"Parameter '{name}'={fv} below allowed minimum {min_val}")
    if (fv > max_val) or (not allow_equal_max and fv >= max_val):
        raise ValueError(f"Parameter '{name}'={fv} above allowed maximum {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _as_float_vec(
    val: Any,
    name: str,
    expected_len: int | None = None,
    *,
    min_len: int = 1,
    max_len: int = 64,
    min_val: float = -1e6,
    max_val: float = 1e6,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of finite numbers")
    if expected_len is not None and len(val) != expected_len:
        raise ValueError(f"Parameter '{name}' must have length {expected_len}, got {len(val)}")
    if len(val) < min_len or len(val) > max_len:
        raise ValueError(f"Parameter '{name}' length {len(val)} outside [{min_len}, {max_len}]")
    out = np.empty(len(val), dtype=np.float64)
    for i, item in enumerate(val):
        out[i] = _as_float(item, f"{name}[{i}]", min_val=min_val, max_val=max_val)
    return out


def _as_float_matrix(
    val: Any,
    name: str,
    *,
    rows: int | None = None,
    cols: int | None = None,
    min_rows: int = 1,
    max_rows: int = 128,
    min_cols: int = 1,
    max_cols: int = 128,
    min_val: float = -1e6,
    max_val: float = 1e6,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        raise ValueError(f"Parameter '{name}' must be a non-empty 2D list of finite numbers")
    nr = len(val)
    if rows is not None and nr != rows:
        raise ValueError(f"Parameter '{name}' must have {rows} rows, got {nr}")
    if nr < min_rows or nr > max_rows:
        raise ValueError(f"Parameter '{name}' row count {nr} outside [{min_rows}, {max_rows}]")
    first = val[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise ValueError(f"Parameter '{name}' rows must be non-empty lists")
    nc = len(first)
    if cols is not None and nc != cols:
        raise ValueError(f"Parameter '{name}' must have {cols} columns, got {nc}")
    if nc < min_cols or nc > max_cols:
        raise ValueError(f"Parameter '{name}' col count {nc} outside [{min_cols}, {max_cols}]")
    mat = np.empty((nr, nc), dtype=np.float64)
    for r, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != nc:
            raise ValueError(f"Parameter '{name}' row {r} must have length {nc}")
        for c, item in enumerate(row):
            mat[r, c] = _as_float(item, f"{name}[{r}][{c}]", min_val=min_val, max_val=max_val)
    return mat


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "robotics_ilqr_slam_mpc_cert.json"
    if not isinstance(raw_path, str):
        raise ValueError("Parameter 'out_path' must be a string")
    if ".." in raw_path or "\x00" in raw_path:
        raise ValueError("Path traversal rejected in 'out_path'")
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = (LAB_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    try:
        cand.relative_to(audits_root)
    except ValueError as exc:
        raise ValueError(f"Output path must reside inside {audits_root}") from exc
    if cand.suffix.lower() != ".json":
        raise ValueError("Output certificate path must end with '.json'")
    return cand


def _wrap_angle(theta: float) -> float:
    """Wrap angle strictly into (-pi, pi]."""
    w = (theta + math.pi) % (2.0 * math.pi) - math.pi
    if w <= -math.pi:
        return math.pi
    return float(w)


def _matrix_exp_pade(M: np.ndarray) -> np.ndarray:
    """Exact matrix exponential exp(M) in pure NumPy via scaling-and-squaring Pade [13/13]."""
    n = M.shape[0]
    eye = np.eye(n, dtype=np.float64)
    norm1 = float(np.linalg.norm(M, ord=1))
    theta13 = 5.371920351148152
    s = max(0, int(math.ceil(math.log2(norm1 / theta13)))) if norm1 > theta13 else 0
    A = M / (2.0**s)

    b = (
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    )
    A2 = A @ A
    A4 = A2 @ A2
    A6 = A4 @ A2
    U = A @ (
        A6 @ (b[13] * A6 + b[11] * A4 + b[9] * A2)
        + b[7] * A6
        + b[5] * A4
        + b[3] * A2
        + b[1] * eye
    )
    V = (
        A6 @ (b[12] * A6 + b[10] * A4 + b[8] * A2)
        + b[6] * A6
        + b[4] * A4
        + b[2] * A2
        + b[0] * eye
    )
    X = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        X = X @ X
    return X


# ===========================================================================
# ENGINE 1: Nonlinear Iterative LQR (iLQR) with Exact Variational RK4,
#           Tassa-2012 LM Regularization & Armijo Backtracking Line Search
# ===========================================================================
class _PlantModel:
    """Continuous nonlinear plant with exact analytical Jacobians and variational RK4 step."""

    def __init__(
        self,
        name: str,
        state_dim: int,
        control_dim: int,
        cont_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
        default_x0: np.ndarray,
        default_xg: np.ndarray,
        default_Q: np.ndarray,
        default_R: np.ndarray,
        default_Qf: np.ndarray,
        default_dt: float,
        default_horizon: int,
    ) -> None:
        self.name = name
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.cont_fn = cont_fn
        self.default_x0 = default_x0
        self.default_xg = default_xg
        self.default_Q = default_Q
        self.default_R = default_R
        self.default_Qf = default_Qf
        self.default_dt = default_dt
        self.default_horizon = default_horizon

    def step_rk4(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        k1, _, _ = self.cont_fn(x, u)
        k2, _, _ = self.cont_fn(x + 0.5 * dt * k1, u)
        k3, _, _ = self.cont_fn(x + 0.5 * dt * k2, u)
        k4, _, _ = self.cont_fn(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step_rk4_with_jacobians(
        self, x: np.ndarray, u: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact variational RK4 step returning (x_next, df/dx, df/du)."""
        n = self.state_dim
        eye_n = np.eye(n, dtype=np.float64)

        k1, A1, B1 = self.cont_fn(x, u)
        K1x = A1
        K1u = B1

        x2 = x + 0.5 * dt * k1
        k2, A2, B2 = self.cont_fn(x2, u)
        K2x = A2 @ (eye_n + 0.5 * dt * K1x)
        K2u = A2 @ (0.5 * dt * K1u) + B2

        x3 = x + 0.5 * dt * k2
        k3, A3, B3 = self.cont_fn(x3, u)
        K3x = A3 @ (eye_n + 0.5 * dt * K2x)
        K3u = A3 @ (0.5 * dt * K2u) + B3

        x4 = x + dt * k3
        k4, A4, B4 = self.cont_fn(x4, u)
        K4x = A4 @ (eye_n + dt * K3x)
        K4u = A4 @ (dt * K3u) + B4

        x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        fx = eye_n + (dt / 6.0) * (K1x + 2.0 * K2x + 2.0 * K3x + K4x)
        fu = (dt / 6.0) * (K1u + 2.0 * K2u + 2.0 * K3u + K4u)
        return x_next, fx, fu


def _build_ilqr_plant(system: str, plant_params: Mapping[str, Any] | None = None) -> _PlantModel:
    pp = dict(plant_params) if plant_params is not None else {}
    sys_name = system.strip().lower()

    if sys_name == "unicycle":
        def unicycle_cont(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            th = float(x[2])
            v = float(u[0])
            w = float(u[1])
            c, s = math.cos(th), math.sin(th)
            xdot = np.array([v * c, v * s, w], dtype=np.float64)
            A = np.array(
                [[0.0, 0.0, -v * s], [0.0, 0.0, v * c], [0.0, 0.0, 0.0]],
                dtype=np.float64,
            )
            B = np.array([[c, 0.0], [s, 0.0], [0.0, 1.0]], dtype=np.float64)
            return xdot, A, B

        return _PlantModel(
            name="unicycle",
            state_dim=3,
            control_dim=2,
            cont_fn=unicycle_cont,
            default_x0=np.array([-2.0, -1.5, 0.8], dtype=np.float64),
            default_xg=np.array([0.0, 0.0, 0.0], dtype=np.float64),
            default_Q=np.array([1.0, 1.0, 0.5], dtype=np.float64),
            default_R=np.array([0.01, 0.01], dtype=np.float64),
            default_Qf=np.array([1.0e4, 1.0e4, 1.0e4], dtype=np.float64),
            default_dt=0.05,
            default_horizon=80,
        )

    if sys_name in ("diff_drive", "differential_drive"):
        track_width = _as_float(pp.get("track_width", 0.5), "plant_params.track_width", min_val=0.05, max_val=5.0)
        inv_L = 1.0 / track_width

        def diff_drive_cont(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            th = float(x[2])
            vL = float(u[0])
            vR = float(u[1])
            v = 0.5 * (vL + vR)
            w = (vR - vL) * inv_L
            c, s = math.cos(th), math.sin(th)
            xdot = np.array([v * c, v * s, w], dtype=np.float64)
            A = np.array(
                [[0.0, 0.0, -v * s], [0.0, 0.0, v * c], [0.0, 0.0, 0.0]],
                dtype=np.float64,
            )
            B = np.array(
                [[0.5 * c, 0.5 * c], [0.5 * s, 0.5 * s], [-inv_L, inv_L]],
                dtype=np.float64,
            )
            return xdot, A, B

        return _PlantModel(
            name="diff_drive",
            state_dim=3,
            control_dim=2,
            cont_fn=diff_drive_cont,
            default_x0=np.array([-1.8, 1.2, -0.6], dtype=np.float64),
            default_xg=np.array([0.0, 0.0, 0.0], dtype=np.float64),
            default_Q=np.array([1.0, 1.0, 0.5], dtype=np.float64),
            default_R=np.array([0.01, 0.01], dtype=np.float64),
            default_Qf=np.array([1.0e4, 1.0e4, 1.0e4], dtype=np.float64),
            default_dt=0.05,
            default_horizon=80,
        )

    if sys_name in ("pendulum", "inverted_pendulum"):
        mass = _as_float(pp.get("mass", 1.0), "plant_params.mass", min_val=0.05, max_val=50.0)
        length = _as_float(pp.get("length", 1.0), "plant_params.length", min_val=0.05, max_val=20.0)
        gravity = _as_float(pp.get("gravity", 9.81), "plant_params.gravity", min_val=0.1, max_val=50.0)
        damping = _as_float(pp.get("damping", 0.05), "plant_params.damping", min_val=0.0, max_val=10.0)
        inertia = mass * length * length
        g_over_l = gravity / length
        b_over_I = damping / inertia
        inv_I = 1.0 / inertia

        # Convention: theta=0 is stable downward hanging, theta=pi is unstable upright equilibrium.
        def pendulum_cont(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            th = float(x[0])
            om = float(x[1])
            tau = float(u[0])
            xdot = np.array(
                [om, -g_over_l * math.sin(th) - b_over_I * om + inv_I * tau],
                dtype=np.float64,
            )
            A = np.array(
                [[0.0, 1.0], [-g_over_l * math.cos(th), -b_over_I]],
                dtype=np.float64,
            )
            B = np.array([[0.0], [inv_I]], dtype=np.float64)
            return xdot, A, B

        return _PlantModel(
            name="pendulum",
            state_dim=2,
            control_dim=1,
            cont_fn=pendulum_cont,
            default_x0=np.array([0.0, 0.0], dtype=np.float64),
            default_xg=np.array([math.pi, 0.0], dtype=np.float64),
            default_Q=np.array([1.0, 0.1], dtype=np.float64),
            default_R=np.array([0.005], dtype=np.float64),
            default_Qf=np.array([2.0e4, 2.0e3], dtype=np.float64),
            default_dt=0.03,
            default_horizon=100,
        )

    if sys_name == "double_integrator":
        def di_cont(x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            xdot = np.array([float(x[1]), float(u[0])], dtype=np.float64)
            A = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
            B = np.array([[0.0], [1.0]], dtype=np.float64)
            return xdot, A, B

        return _PlantModel(
            name="double_integrator",
            state_dim=2,
            control_dim=1,
            cont_fn=di_cont,
            default_x0=np.array([2.0, -0.5], dtype=np.float64),
            default_xg=np.array([0.0, 0.0], dtype=np.float64),
            default_Q=np.array([2.0, 0.5], dtype=np.float64),
            default_R=np.array([0.1], dtype=np.float64),
            default_Qf=np.array([100.0, 20.0], dtype=np.float64),
            default_dt=0.1,
            default_horizon=40,
        )

    raise ValueError(
        f"Unknown iLQR system {system!r}; supported systems: "
        "['unicycle', 'diff_drive', 'pendulum', 'double_integrator']"
    )


def _default_ilqr_init_controls(
    plant: _PlantModel,
    x0: np.ndarray,
    xg: np.ndarray,
    horizon: int,
    dt: float,
) -> np.ndarray:
    """Deterministic controllable nominal control schedule preventing nonholonomic degeneracy."""
    U = np.zeros((horizon, plant.control_dim), dtype=np.float64)
    T_total = max(horizon * dt, 1e-3)
    k_grid = np.arange(horizon, dtype=np.float64)
    phase = 2.0 * math.pi * k_grid / float(horizon)

    if plant.name in ("unicycle", "diff_drive"):
        dx = float(xg[0] - x0[0])
        dy = float(xg[1] - x0[1])
        dist = math.hypot(dx, dy)
        th0 = float(x0[2])
        # Compute gentle forward/steering excitation; if purely lateral (parallel parking),
        # use an S-curve excitation so v_k != 0 along the nominal trajectory (full controllability).
        if dist > 1e-6:
            bearing = math.atan2(dy, dx)
            align = math.cos(bearing - th0)
            v_nom = float(np.clip(0.6 * dist / T_total, 0.2, 1.5))
            if abs(align) < 0.35:
                v_seq = 0.55 * np.sin(phase) + 0.15
                w_seq = 0.45 * np.cos(phase)
            else:
                v_seq = np.full(horizon, v_nom * (1.0 if align >= 0.0 else -1.0), dtype=np.float64)
                dth = _wrap_angle(float(xg[2]) - th0)
                w_seq = np.full(horizon, 0.5 * dth / T_total, dtype=np.float64) + 0.15 * np.sin(phase)
        else:
            dth = _wrap_angle(float(xg[2]) - th0)
            v_seq = 0.25 * np.sin(phase)
            w_seq = np.full(horizon, dth / T_total, dtype=np.float64)

        if plant.name == "unicycle":
            U[:, 0] = v_seq
            U[:, 1] = w_seq
        else:
            # Convert (v, w) roughly to (vL, vR) with nominal track 0.5
            U[:, 0] = v_seq - 0.25 * w_seq
            U[:, 1] = v_seq + 0.25 * w_seq
    elif plant.name == "pendulum":
        # Smooth energy-pumping seed (keeps swing-up strictly inside valid basin)
        U[:, 0] = 0.5 * np.sin(phase) + 0.25 * np.cos(0.5 * phase)
    return U


def _ilqr_rollout_and_cost(
    plant: _PlantModel,
    x0: np.ndarray,
    xg: np.ndarray,
    U: np.ndarray,
    dt: float,
    Q: np.ndarray,
    R: np.ndarray,
    Qf: np.ndarray,
) -> tuple[np.ndarray, float]:
    N = U.shape[0]
    X = np.empty((N + 1, plant.state_dim), dtype=np.float64)
    X[0] = x0
    cost = 0.0
    for k in range(N):
        dx = X[k] - xg
        uk = U[k]
        cost += 0.5 * float(dx @ Q @ dx + uk @ R @ uk)
        X[k + 1] = plant.step_rk4(X[k], uk, dt)
        if not np.all(np.isfinite(X[k + 1])) or float(np.max(np.abs(X[k + 1]))) > 1e6:
            return X, float("inf")
    dxN = X[N] - xg
    cost += 0.5 * float(dxN @ Qf @ dxN)
    return X, float(cost)


def _ilqr_backward_pass(
    fx_list: list[np.ndarray],
    fu_list: list[np.ndarray],
    X: np.ndarray,
    U: np.ndarray,
    xg: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    Qf: np.ndarray,
    reg_mu: float,
    pd_eps: float = 1e-11,
) -> tuple[bool, list[np.ndarray], list[np.ndarray], float, float, float]:
    """Exact Tassa-2012 Bellman backward Riccati pass with strict Cholesky PD check on Q_uu."""
    N = U.shape[0]
    nx = X.shape[1]
    nu = U.shape[1]
    eye_x = np.eye(nx, dtype=np.float64)
    eye_u = np.eye(nu, dtype=np.float64)

    Vx = Qf @ (X[N] - xg)
    Vxx = Qf.copy()

    k_list: list[np.ndarray] = [np.zeros(nu, dtype=np.float64) for _ in range(N)]
    K_list: list[np.ndarray] = [np.zeros((nu, nx), dtype=np.float64) for _ in range(N)]
    dV1 = 0.0
    dV2 = 0.0
    min_quu_eig = float("inf")

    for k in range(N - 1, -1, -1):
        fx = fx_list[k]
        fu = fu_list[k]
        lx = Q @ (X[k] - xg)
        lu = R @ U[k]

        Qx = lx + fx.T @ Vx
        Qu = lu + fu.T @ Vx
        Qxx = Q + fx.T @ Vxx @ fx
        Qux = fu.T @ Vxx @ fx
        Quu = R + fu.T @ Vxx @ fu

        # State-space + direct control-Hessian Levenberg-Marquardt regularization
        Vxx_reg = Vxx + reg_mu * eye_x
        Qux_reg = fu.T @ Vxx_reg @ fx
        Quu_reg = R + fu.T @ Vxx_reg @ fu + reg_mu * eye_u
        Quu_reg = 0.5 * (Quu_reg + Quu_reg.T)

        eigs = np.linalg.eigvalsh(Quu_reg)
        lam_min = float(eigs[0])
        if not math.isfinite(lam_min) or lam_min <= pd_eps:
            return False, k_list, K_list, 0.0, 0.0, lam_min
        if lam_min < min_quu_eig:
            min_quu_eig = lam_min

        try:
            L = np.linalg.cholesky(Quu_reg)
        except np.linalg.LinAlgError:
            return False, k_list, K_list, 0.0, 0.0, lam_min

        # Solve Quu_reg * [k_k, K_k] = -[Qu, Qux_reg] via Cholesky
        rhs = np.column_stack((-Qu, -Qux_reg))
        Y = np.linalg.solve(L, rhs)
        sol = np.linalg.solve(L.T, Y)
        kk = sol[:, 0]
        Kk = sol[:, 1:]

        k_list[k] = kk
        K_list[k] = Kk

        # Exact Tassa-2012 value-function update under regularized feedback policy
        dV1 += float(kk @ Qu)
        dV2 += 0.5 * float(kk @ Quu @ kk)
        Vx = Qx + Kk.T @ (Quu @ kk) + Kk.T @ Qu + Qux.T @ kk
        Vxx = Qxx + Kk.T @ Quu @ Kk + Kk.T @ Qux + Qux.T @ Kk
        Vxx = 0.5 * (Vxx + Vxx.T)

    return True, k_list, K_list, float(dV1), float(dV2), float(min_quu_eig)


def _check_ilqr_jacobian_vs_fd(
    plant: _PlantModel, x: np.ndarray, u: np.ndarray, dt: float, eps: float = 1e-6
) -> float:
    """Verify exact variational RK4 Jacobians against central finite differences."""
    _, fx, fu = plant.step_rk4_with_jacobians(x, u, dt)
    fx_fd = np.zeros_like(fx)
    for i in range(plant.state_dim):
        dx = np.zeros(plant.state_dim, dtype=np.float64)
        dx[i] = eps
        xp = plant.step_rk4(x + dx, u, dt)
        xm = plant.step_rk4(x - dx, u, dt)
        fx_fd[:, i] = (xp - xm) / (2.0 * eps)
    fu_fd = np.zeros_like(fu)
    for j in range(plant.control_dim):
        du = np.zeros(plant.control_dim, dtype=np.float64)
        du[j] = eps
        xp = plant.step_rk4(x, u + du, dt)
        xm = plant.step_rk4(x, u - du, dt)
        fu_fd[:, j] = (xp - xm) / (2.0 * eps)
    return float(max(np.max(np.abs(fx - fx_fd)), np.max(np.abs(fu - fu_fd))))


def _verify_ilqr_regularization_recovery() -> dict[str, Any]:
    """Explicitly test Bellman backward-pass Q_uu PD regularization when V_xx has negative curvature."""
    fx = [np.eye(2, dtype=np.float64)]
    fu = [np.array([[0.0], [1.0]], dtype=np.float64)]
    X = np.array([[1.0, 0.5], [0.5, 0.25]], dtype=np.float64)
    U = np.array([[0.1]], dtype=np.float64)
    xg = np.zeros(2, dtype=np.float64)
    Q = np.eye(2, dtype=np.float64)
    R = np.array([[0.5]], dtype=np.float64)
    # Intentionally indefinite terminal Hessian so raw Q_uu = 0.5 + (-2.0) = -1.5 < 0
    Qf_indef = np.diag([1.0, -2.0])

    ok_unreg, _, _, _, _, eig_unreg = _ilqr_backward_pass(
        fx, fu, X, U, xg, Q, R, Qf_indef, reg_mu=0.0
    )
    reg_mu = 1e-2
    ok_reg = False
    eig_reg = eig_unreg
    increases = 0
    while not ok_reg and reg_mu <= 1e6:
        ok_reg, _, _, _, _, eig_reg = _ilqr_backward_pass(
            fx, fu, X, U, xg, Q, R, Qf_indef, reg_mu=reg_mu
        )
        if not ok_reg:
            reg_mu *= 2.0
            increases += 1
    return {
        "unregularized_rejected": bool(not ok_unreg and eig_unreg < 0.0),
        "unregularized_min_eig": float(eig_unreg),
        "regularized_accepted": bool(ok_reg and eig_reg > 0.0),
        "regularized_min_eig": float(eig_reg),
        "regularization_mu_used": float(reg_mu),
        "regularization_increases": int(increases),
    }


def _finite_horizon_discrete_lqr_reference(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    Qf: np.ndarray,
    x0: np.ndarray,
    xg: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact textbook discrete-time finite-horizon Riccati LQR for 1-step parity verification."""
    P = Qf.copy()
    K_list: list[np.ndarray] = [np.zeros((B.shape[1], A.shape[0]), dtype=np.float64) for _ in range(horizon)]
    for k in range(horizon - 1, -1, -1):
        S = R + B.T @ P @ B
        K = -np.linalg.solve(S, B.T @ P @ A)
        K_list[k] = K
        P = Q + A.T @ P @ A + A.T @ P @ B @ K
        P = 0.5 * (P + P.T)
    X = np.empty((horizon + 1, A.shape[0]), dtype=np.float64)
    U = np.empty((horizon, B.shape[1]), dtype=np.float64)
    X[0] = x0
    cost = 0.0
    for k in range(horizon):
        dx = X[k] - xg
        U[k] = K_list[k] @ dx
        cost += 0.5 * float(dx @ Q @ dx + U[k] @ R @ U[k])
        X[k + 1] = A @ X[k] + B @ U[k]
    dxN = X[horizon] - xg
    cost += 0.5 * float(dxN @ Qf @ dxN)
    return X, U, float(cost)


def solve_ilqr_trajectory(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Nonlinear Iterative LQR (iLQR) with LM regularization & Armijo line search."""
    t0 = time.perf_counter()
    system = str(params.get("system", "unicycle")).strip().lower()
    plant_params = params.get("plant_params", None)
    if plant_params is not None and not isinstance(plant_params, Mapping):
        raise ValueError("Parameter 'plant_params' must be a JSON object")
    plant = _build_ilqr_plant(system, plant_params)

    horizon = _as_int(params.get("horizon", plant.default_horizon), "horizon", min_val=4, max_val=MAX_ILQR_HORIZON)
    dt = _as_float(params.get("dt", plant.default_dt), "dt", min_val=1e-4, max_val=0.5)
    max_iters = _as_int(params.get("max_iters", 120), "max_iters", min_val=1, max_val=MAX_ILQR_ITERS)
    init_reg = _as_float(params.get("init_reg", 1e-6), "init_reg", min_val=0.0, max_val=1e3)
    tol = _as_float(params.get("tol", 1e-10), "tol", min_val=1e-14, max_val=1e-2)
    return_traj = _as_bool(params.get("return_trajectory", False), "return_trajectory")

    x0 = (
        _as_float_vec(params["x0"], "x0", expected_len=plant.state_dim, min_val=-1e3, max_val=1e3)
        if "x0" in params
        else plant.default_x0.copy()
    )
    xg = (
        _as_float_vec(params["x_goal"], "x_goal", expected_len=plant.state_dim, min_val=-1e3, max_val=1e3)
        if "x_goal" in params
        else plant.default_xg.copy()
    )
    Q_diag = (
        _as_float_vec(params["Q_diag"], "Q_diag", expected_len=plant.state_dim, min_val=0.0, max_val=1e6)
        if "Q_diag" in params
        else plant.default_Q.copy()
    )
    R_diag = (
        _as_float_vec(params["R_diag"], "R_diag", expected_len=plant.control_dim, min_val=1e-8, max_val=1e6)
        if "R_diag" in params
        else plant.default_R.copy()
    )
    Qf_diag = (
        _as_float_vec(params["Qf_diag"], "Qf_diag", expected_len=plant.state_dim, min_val=0.0, max_val=1e8)
        if "Qf_diag" in params
        else plant.default_Qf.copy()
    )

    Q = np.diag(Q_diag)
    R = np.diag(R_diag)
    Qf = np.diag(Qf_diag)

    if "u_init" in params:
        U = _as_float_matrix(
            params["u_init"], "u_init", rows=horizon, cols=plant.control_dim, min_val=-1e3, max_val=1e3
        )
    else:
        U = _default_ilqr_init_controls(plant, x0, xg, horizon, dt)

    X, cost = _ilqr_rollout_and_cost(plant, x0, xg, U, dt, Q, R, Qf)
    if not math.isfinite(cost):
        raise ValueError("Initial nominal rollout diverged to non-finite cost")

    initial_cost = float(cost)
    initial_terminal_err = float(np.linalg.norm(X[-1] - xg))

    cost_history: list[float] = [initial_cost]
    min_quu_eig_history: list[float] = []
    alpha_history: list[float] = []
    reg_history: list[float] = []

    reg_mu = float(init_reg)
    reg_delta = 1.0
    delta_0 = 2.0
    mu_min = 1e-10
    mu_max = 1e8
    armijo_c1 = 1e-4

    alphas = tuple(0.5**p for p in range(15))
    converged = False
    accepted_iters = 0
    reg_increases_total = 0

    for _it in range(max_iters):
        # Compute exact variational RK4 Jacobians along nominal trajectory
        fx_list: list[np.ndarray] = []
        fu_list: list[np.ndarray] = []
        for k in range(horizon):
            _, fx_k, fu_k = plant.step_rk4_with_jacobians(X[k], U[k], dt)
            fx_list.append(fx_k)
            fu_list.append(fu_k)

        # Backward pass with automatic LM regularization recovery
        bp_ok = False
        k_list: list[np.ndarray] = []
        K_list: list[np.ndarray] = []
        dV1 = 0.0
        dV2 = 0.0
        min_quu_eig = 0.0

        while not bp_ok:
            bp_ok, k_list, K_list, dV1, dV2, min_quu_eig = _ilqr_backward_pass(
                fx_list, fu_list, X, U, xg, Q, R, Qf, reg_mu=reg_mu
            )
            if not bp_ok:
                reg_delta = max(delta_0, reg_delta * delta_0)
                reg_mu = max(mu_min, reg_mu * reg_delta)
                reg_increases_total += 1
                if reg_mu > mu_max:
                    break

        if not bp_ok:
            break

        min_quu_eig_history.append(min_quu_eig)

        # Check feedforward gradient norm for convergence
        max_k_norm = max(float(np.max(np.abs(kk))) for kk in k_list)
        if max_k_norm < tol and abs(dV1) < tol:
            converged = True
            break

        # Forward pass with Armijo backtracking line search
        accepted = False
        best_X = X
        best_U = U
        best_cost = cost
        chosen_alpha = 0.0

        for alpha in alphas:
            X_new = np.empty_like(X)
            U_new = np.empty_like(U)
            X_new[0] = x0
            c_new = 0.0
            valid_rollout = True
            for k in range(horizon):
                u_k = U[k] + alpha * k_list[k] + K_list[k] @ (X_new[k] - X[k])
                U_new[k] = u_k
                dx = X_new[k] - xg
                c_new += 0.5 * float(dx @ Q @ dx + u_k @ R @ u_k)
                X_new[k + 1] = plant.step_rk4(X_new[k], u_k, dt)
                if not np.all(np.isfinite(X_new[k + 1])) or float(np.max(np.abs(X_new[k + 1]))) > 1e6:
                    valid_rollout = False
                    break
            if not valid_rollout:
                continue
            dxN = X_new[horizon] - xg
            c_new += 0.5 * float(dxN @ Qf @ dxN)
            if not math.isfinite(c_new):
                continue

            actual_dec = cost - c_new
            expected_dec = -(alpha * dV1 + alpha * alpha * dV2)
            if actual_dec > 0.0 and (
                expected_dec <= 0.0
                or actual_dec >= armijo_c1 * expected_dec
                or actual_dec <= 1e-12 * max(1.0, cost)
            ):
                best_X = X_new
                best_U = U_new
                best_cost = c_new
                chosen_alpha = alpha
                accepted = True
                break

        if accepted:
            rel_dec = (cost - best_cost) / max(1.0, abs(cost))
            X = best_X
            U = best_U
            cost = best_cost
            accepted_iters += 1
            cost_history.append(cost)
            alpha_history.append(chosen_alpha)
            reg_history.append(reg_mu)
            # Decrease LM regularization on accepted step
            reg_delta = min(1.0 / delta_0, reg_delta / delta_0)
            reg_mu = reg_mu * reg_delta if reg_mu * reg_delta > mu_min else 0.0
            if rel_dec < tol and max_k_norm < math.sqrt(tol):
                converged = True
                break
        else:
            # Increase LM regularization and retry
            reg_delta = max(delta_0, reg_delta * delta_0)
            reg_mu = max(mu_min, reg_mu * reg_delta)
            reg_increases_total += 1
            if reg_mu > mu_max:
                if abs(dV1) < 1e-6 or max_k_norm < 1e-5:
                    converged = True
                break

    final_cost = float(cost)
    final_terminal_err = float(np.linalg.norm(X[-1] - xg))
    final_state_diff = (X[-1] - xg).tolist()

    # Check exact strict monotonic decrease across all accepted iterations
    strictly_decreasing = (
        len(cost_history) >= 2
        and all(cost_history[i + 1] < cost_history[i] for i in range(len(cost_history) - 1))
    ) or (final_terminal_err < 1e-9 and final_cost <= initial_cost)

    all_quu_pd = len(min_quu_eig_history) > 0 and all(ev > 0.0 for ev in min_quu_eig_history)
    global_min_quu_eig = min(min_quu_eig_history) if min_quu_eig_history else 0.0

    # Cross-check exact variational RK4 Jacobians against central finite differences at midpoint
    mid_k = horizon // 2
    jac_fd_err = _check_ilqr_jacobian_vs_fd(plant, X[mid_k], U[mid_k], dt)

    # For linear double_integrator, also compare against exact closed-form discrete Riccati LQR
    lqr_parity: dict[str, Any] | None = None
    if plant.name == "double_integrator":
        _, A_d, B_d = plant.step_rk4_with_jacobians(np.zeros(2), np.zeros(1), dt)
        X_ref, U_ref, J_ref = _finite_horizon_discrete_lqr_reference(A_d, B_d, Q, R, Qf, x0, xg, horizon)
        lqr_parity = {
            "max_state_diff": float(np.max(np.abs(X - X_ref))),
            "max_control_diff": float(np.max(np.abs(U - U_ref))),
            "cost_abs_diff": float(abs(final_cost - J_ref)),
            "reference_cost": float(J_ref),
        }

    goal_ok = final_terminal_err < 1e-3 if plant.name != "double_integrator" else (
        lqr_parity is not None and lqr_parity["cost_abs_diff"] < 1e-10
    )
    verified = bool(
        strictly_decreasing
        and all_quu_pd
        and jac_fd_err < 1e-7
        and goal_ok
    )

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "solve_ilqr_trajectory",
        "action": "solve_ilqr_trajectory",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "system": plant.name,
        "horizon": horizon,
        "dt": dt,
        "x0": x0.tolist(),
        "x_goal": xg.tolist(),
        "x_final": X[-1].tolist(),
        "terminal_state_diff": final_state_diff,
        "initial_terminal_error": initial_terminal_err,
        "terminal_error_norm": final_terminal_err,
        "initial_cost": initial_cost,
        "final_cost": final_cost,
        "cost_reduction_ratio": float((initial_cost - final_cost) / max(initial_cost, 1e-15)),
        "strictly_decreasing_cost": strictly_decreasing,
        "accepted_iterations": accepted_iters,
        "converged": converged,
        "all_backward_Quu_positive_definite": all_quu_pd,
        "min_Quu_eigenvalue": global_min_quu_eig,
        "regularization_increases": reg_increases_total,
        "jacobian_max_fd_err": jac_fd_err,
        "max_control_abs": float(np.max(np.abs(U))),
        "cost_history": cost_history[:60],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if lqr_parity is not None:
        out["exact_lqr_parity"] = lqr_parity
    if return_traj:
        out["states"] = X.tolist()
        out["controls"] = U.tolist()
    return _finalize_result(out)


# ===========================================================================
# ENGINE 2: 2D SE(2) Factor-Graph Pose-Graph SLAM Solver
#           (Exact Lie-Manifold Exponential/Logarithm/Adjoint/J_r^{-1} + LM)
# ===========================================================================
def se2_from_pose(pose: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert (x, y, theta) pose vector to 3x3 SE(2) homogeneous matrix."""
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], dtype=np.float64)


def se2_to_pose(T: np.ndarray) -> np.ndarray:
    """Extract (x, y, theta) pose vector from 3x3 SE(2) matrix."""
    return np.array([float(T[0, 2]), float(T[1, 2]), math.atan2(float(T[1, 0]), float(T[0, 0]))], dtype=np.float64)


def se2_inv(T: np.ndarray) -> np.ndarray:
    """Exact analytical inverse of 3x3 SE(2) matrix."""
    R_T = T[:2, :2].T
    t_inv = -(R_T @ T[:2, 2])
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = R_T
    out[:2, 2] = t_inv
    return out


def se2_exp(xi: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact SE(2) Lie-algebra exponential map exp(xi^wedge) for xi = (vx, vy, omega)."""
    vx, vy, w = float(xi[0]), float(xi[1]), float(xi[2])
    w2 = w * w
    if abs(w) < 1e-6:
        A = 1.0 - w2 / 6.0 + (w2 * w2) / 120.0 - (w2 * w2 * w2) / 5040.0
        B = 0.5 * w - (w * w2) / 24.0 + (w * w2 * w2) / 720.0 - (w * w2 * w2 * w2) / 40320.0
    else:
        A = math.sin(w) / w
        B = (1.0 - math.cos(w)) / w
    c, s = math.cos(w), math.sin(w)
    tx = A * vx - B * vy
    ty = B * vx + A * vy
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def se2_log(T: np.ndarray) -> np.ndarray:
    """Exact SE(2) Lie-group logarithm map log(T)^vee = (vx, vy, omega)."""
    w = math.atan2(float(T[1, 0]), float(T[0, 0]))
    tx, ty = float(T[0, 2]), float(T[1, 2])
    if abs(w) < 1e-6:
        w2 = w * w
        alpha = 1.0 - w2 / 12.0 - (w2 * w2) / 720.0 - (w2 * w2 * w2) / 30240.0
    else:
        half_w = 0.5 * w
        alpha = half_w * math.cos(half_w) / math.sin(half_w)
    vx = alpha * tx + 0.5 * w * ty
    vy = -0.5 * w * tx + alpha * ty
    return np.array([vx, vy, w], dtype=np.float64)


def se2_adjoint(T: np.ndarray) -> np.ndarray:
    """Exact 3x3 SE(2) adjoint representation Ad(T) satisfying T xi^ T^{-1} = (Ad(T) xi)^."""
    c = float(T[0, 0])
    s = float(T[1, 0])
    x = float(T[0, 2])
    y = float(T[1, 2])
    return np.array([[c, -s, y], [s, c, -x], [0.0, 0.0, 1.0]], dtype=np.float64)


def se2_left_jacobian(xi: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact 3x3 SE(2) left Jacobian J_l(xi)."""
    vx, vy, w = float(xi[0]), float(xi[1]), float(xi[2])
    w2 = w * w
    if abs(w) < 1e-6:
        A = 1.0 - w2 / 6.0 + (w2 * w2) / 120.0
        B = 0.5 * w - (w * w2) / 24.0 + (w * w2 * w2) / 720.0
        p = w / 6.0 - (w * w2) / 120.0 + (w * w2 * w2) / 5040.0
        q = 0.5 - w2 / 24.0 + (w2 * w2) / 720.0
    else:
        s = math.sin(w)
        c = math.cos(w)
        A = s / w
        B = (1.0 - c) / w
        p = (w - s) / w2
        q = (1.0 - c) / w2
    c0 = p * vx + q * vy
    c1 = -q * vx + p * vy
    return np.array([[A, -B, c0], [B, A, c1], [0.0, 0.0, 1.0]], dtype=np.float64)


def se2_right_jacobian_inv(xi: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exact closed-form 3x3 SE(2) inverse right Jacobian J_r^{-1}(xi) = J_l(-xi)^{-1}."""
    vx, vy, w = float(xi[0]), float(xi[1]), float(xi[2])
    # J_r(xi) = J_l(-xi) = [[V(-w), c_r], [0, 1]]
    J_r = se2_left_jacobian((-vx, -vy, -w))
    c_r = J_r[:2, 2]
    # V(-w)^{-1} with omega_neg = -w
    wn = -w
    if abs(wn) < 1e-6:
        wn2 = wn * wn
        alpha = 1.0 - wn2 / 12.0 - (wn2 * wn2) / 720.0 - (wn2 * wn2 * wn2) / 30240.0
    else:
        half_wn = 0.5 * wn
        alpha = half_wn * math.cos(half_wn) / math.sin(half_wn)
    V_inv = np.array([[alpha, 0.5 * wn], [-0.5 * wn, alpha]], dtype=np.float64)
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = V_inv
    out[:2, 2] = -(V_inv @ c_r)
    return out


def se2_edge_residual_and_jacobians(
    Ti: np.ndarray, Tj: np.ndarray, Zij: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact SE(2) factor residual e_ij = log(Z_ij^{-1} T_i^{-1} T_j) and exact analytical (J_i, J_j)."""
    Ti_inv = se2_inv(Ti)
    Tij = Ti_inv @ Tj
    Eij = se2_inv(Zij) @ Tij
    eij = se2_log(Eij)
    Jr_inv = se2_right_jacobian_inv(eij)
    J_j = Jr_inv
    J_i = -(Jr_inv @ se2_adjoint(se2_inv(Tij)))
    return eij, J_i, J_j


def _verify_se2_edge_jacobians_fd(
    Ti: np.ndarray, Tj: np.ndarray, Zij: np.ndarray, eps: float = 1e-6
) -> float:
    """Cross-check exact analytical SE(2) Jacobians J_i, J_j against on-manifold central FD."""
    _, J_i, J_j = se2_edge_residual_and_jacobians(Ti, Tj, Zij)
    Z_inv = se2_inv(Zij)
    Ji_fd = np.zeros((3, 3), dtype=np.float64)
    Jj_fd = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        d = np.zeros(3, dtype=np.float64)
        d[a] = eps
        ep_i = se2_log(Z_inv @ se2_inv(Ti @ se2_exp(d)) @ Tj)
        em_i = se2_log(Z_inv @ se2_inv(Ti @ se2_exp(-d)) @ Tj)
        Ji_fd[:, a] = (ep_i - em_i) / (2.0 * eps)

        ep_j = se2_log(Z_inv @ se2_inv(Ti) @ (Tj @ se2_exp(d)))
        em_j = se2_log(Z_inv @ se2_inv(Ti) @ (Tj @ se2_exp(-d)))
        Jj_fd[:, a] = (ep_j - em_j) / (2.0 * eps)
    return float(max(np.max(np.abs(J_i - Ji_fd)), np.max(np.abs(J_j - Jj_fd))))


def _generate_multiloop_slam_benchmark(
    scenario: str,
    num_poses: int,
    seed: int,
    odom_trans_std: float,
    odom_rot_std: float,
    loop_trans_std: float,
    loop_rot_std: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[dict[str, Any]]]:
    """Generate deterministic multi-loop 2D SE(2) trajectory (24-40+ poses) with noisy odometry & loop closures."""
    rng = np.random.default_rng(seed)
    gt_poses: list[np.ndarray] = []

    if scenario in ("figure8_multiloop", "figure8"):
        # Two full figure-8 laps (4 closed loops passing through the anchored origin)
        denom = float(max(num_poses - 1, 1))
        for k in range(num_poses):
            s = 4.0 * math.pi * k / denom
            x = 3.0 * math.sin(s)
            y = 1.8 * math.sin(2.0 * s)
            dx = 3.0 * math.cos(s)
            dy = 3.6 * math.cos(2.0 * s)
            th = math.atan2(dy, dx)
            gt_poses.append(se2_from_pose((x, y, th)))
        loop_radius = 1.25
    elif scenario in ("manhattan_multiloop", "manhattan", "dual_loop_corridor", "corridor", "double_loop"):
        # Multi-loop 4-room Manhattan corridor patrol returning repeatedly through central junctions & origin
        # Waypoints trace 2 full symmetric wings (SW->NW->NE->SE) closing back to (0,0)
        poly = np.array(
            [
                [0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0], [0.0, 0.0],
                [0.0, 3.0], [3.0, 3.0], [3.0, 0.0], [0.0, 0.0],
                [0.0, -3.0], [3.0, -3.0], [3.0, 0.0], [0.0, 0.0],
                [3.0, 0.0], [3.0, -3.0], [0.0, -3.0], [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        seg_lens = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_len[-1])
        s_grid = np.linspace(0.0, total_len, num_poses)
        pts = np.empty((num_poses, 2), dtype=np.float64)
        for idx, sv in enumerate(s_grid):
            seg = int(np.searchsorted(cum_len, sv, side="right") - 1)
            seg = max(0, min(len(seg_lens) - 1, seg))
            u = (sv - float(cum_len[seg])) / max(float(seg_lens[seg]), 1e-12)
            pts[idx] = (1.0 - u) * poly[seg] + u * poly[seg + 1]
        for k in range(num_poses):
            if k + 1 < num_poses:
                dp = pts[k + 1] - pts[k]
            else:
                dp = pts[k] - pts[k - 1]
            th = math.atan2(float(dp[1]), float(dp[0]))
            gt_poses.append(se2_from_pose((float(pts[k, 0]), float(pts[k, 1]), th)))
        loop_radius = 1.6
    else:
        raise ValueError(
            f"Unknown SLAM scenario {scenario!r}; supported scenarios: "
            "['manhattan_multiloop', 'figure8_multiloop', 'dual_loop_corridor']"
        )

    # Shift frame rigidly so exact ground-truth origin satisfies T_0 == I
    T0_inv = se2_inv(gt_poses[0])
    gt_poses = [T0_inv @ T for T in gt_poses]
    gt_poses[0] = np.eye(3, dtype=np.float64)

    odom_info = np.diag([1.0 / (odom_trans_std**2), 1.0 / (odom_trans_std**2), 1.0 / (odom_rot_std**2)])
    loop_info = np.diag([1.0 / (loop_trans_std**2), 1.0 / (loop_trans_std**2), 1.0 / (loop_rot_std**2)])

    edges: list[dict[str, Any]] = []
    # Sequential zero-mean Gaussian odometry edges (unbiased MAP noise model)
    for k in range(num_poses - 1):
        Z_true = se2_inv(gt_poses[k]) @ gt_poses[k + 1]
        noise = np.array(
            [
                float(rng.normal(0.0, odom_trans_std)),
                float(rng.normal(0.0, odom_trans_std)),
                float(rng.normal(0.0, odom_rot_std)),
            ],
            dtype=np.float64,
        )
        Z_meas = Z_true @ se2_exp(noise)
        edges.append({"i": k, "j": k + 1, "Z": Z_meas, "omega": odom_info, "kind": "odometry"})

    # Dead-reckoning initial trajectory anchored strictly at T_0 = I
    init_poses: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
    for k in range(num_poses - 1):
        init_poses.append(init_poses[-1] @ edges[k]["Z"])

    # Multi-loop closures: connect non-adjacent revisited poses within sensor range
    loop_pairs: list[tuple[int, int]] = []
    min_sep = max(4, num_poses // 8)
    for i in range(num_poses):
        pi = gt_poses[i][:2, 2]
        for j in range(i + min_sep, num_poses):
            pj = gt_poses[j][:2, 2]
            if float(np.linalg.norm(pi - pj)) <= loop_radius:
                loop_pairs.append((i, j))

    # Cap total loop closures defensively for large num_poses while keeping origin closures
    if len(loop_pairs) > MAX_SLAM_EDGES - num_poses:
        step = max(1, len(loop_pairs) // (MAX_SLAM_EDGES - num_poses))
        loop_pairs = loop_pairs[::step]

    for i, j in loop_pairs:
        Z_true = se2_inv(gt_poses[i]) @ gt_poses[j]
        noise = np.array(
            [
                float(rng.normal(0.0, loop_trans_std)),
                float(rng.normal(0.0, loop_trans_std)),
                float(rng.normal(0.0, loop_rot_std)),
            ],
            dtype=np.float64,
        )
        Z_meas = Z_true @ se2_exp(noise)
        edges.append({"i": i, "j": j, "Z": Z_meas, "omega": loop_info, "kind": "loop_closure"})

    return gt_poses, init_poses, edges


def _compute_slam_chi2(poses: Sequence[np.ndarray], edges: Sequence[Mapping[str, Any]]) -> float:
    total = 0.0
    for edge in edges:
        i = int(edge["i"])
        j = int(edge["j"])
        eij = se2_log(se2_inv(edge["Z"]) @ se2_inv(poses[i]) @ poses[j])
        total += float(eij @ edge["omega"] @ eij)
    return float(total)


def _compute_slam_ate(
    est_poses: Sequence[np.ndarray], gt_poses: Sequence[np.ndarray]
) -> tuple[float, float]:
    """Compute translation ATE RMSE and angular RMSE against ground truth."""
    n = len(gt_poses)
    trans_sq = 0.0
    rot_sq = 0.0
    for est, gt in zip(est_poses, gt_poses):
        dp = est[:2, 2] - gt[:2, 2]
        trans_sq += float(dp @ dp)
        dth = _wrap_angle(math.atan2(float(est[1, 0]), float(est[0, 0])) - math.atan2(float(gt[1, 0]), float(gt[0, 0])))
        rot_sq += dth * dth
    return math.sqrt(trans_sq / n), math.sqrt(rot_sq / n)


def solve_se2_pose_graph_slam(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact SE(2) Lie-Manifold Factor-Graph Pose-Graph SLAM (Gauss-Newton / LM)."""
    t0 = time.perf_counter()
    max_iters = _as_int(params.get("max_iters", 40), "max_iters", min_val=1, max_val=MAX_SLAM_ITERS)
    init_lambda = _as_float(params.get("init_lambda", 1e-4), "init_lambda", min_val=0.0, max_val=1e4)
    return_traj = _as_bool(params.get("return_trajectory", False), "return_trajectory")

    gt_poses: list[np.ndarray] | None = None
    if "init_poses" in params and "edges" in params:
        raw_poses = _as_float_matrix(
            params["init_poses"], "init_poses", min_rows=3, max_rows=MAX_SLAM_POSES, cols=3
        )
        poses = [se2_from_pose(row) for row in raw_poses]
        poses[0] = np.eye(3, dtype=np.float64)  # strictly enforce anchored origin T_0 = I
        num_poses = len(poses)

        raw_edges = params["edges"]
        if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) == 0 or len(raw_edges) > MAX_SLAM_EDGES:
            raise ValueError(f"Parameter 'edges' must be a list with 1..{MAX_SLAM_EDGES} entries")
        edges: list[dict[str, Any]] = []
        for idx, re_item in enumerate(raw_edges):
            if not isinstance(re_item, Mapping):
                raise ValueError(f"edges[{idx}] must be an object")
            ei = _as_int(re_item.get("i"), f"edges[{idx}].i", min_val=0, max_val=num_poses - 1)
            ej = _as_int(re_item.get("j"), f"edges[{idx}].j", min_val=0, max_val=num_poses - 1)
            if ei == ej:
                raise ValueError(f"edges[{idx}] self-loop i==j={ei} is not allowed")
            z_vec = _as_float_vec(re_item.get("measurement"), f"edges[{idx}].measurement", expected_len=3)
            if "information" in re_item:
                info_raw = re_item["information"]
                if isinstance(info_raw, (list, tuple)) and len(info_raw) == 3 and isinstance(info_raw[0], (int, float)):
                    info_diag = _as_float_vec(info_raw, f"edges[{idx}].information", expected_len=3, min_val=1e-6, max_val=1e8)
                    omega = np.diag(info_diag)
                else:
                    omega = _as_float_matrix(info_raw, f"edges[{idx}].information", rows=3, cols=3, min_val=-1e8, max_val=1e8)
                    omega = 0.5 * (omega + omega.T)
                    if float(np.linalg.eigvalsh(omega)[0]) <= 0.0:
                        raise ValueError(f"edges[{idx}].information must be symmetric positive definite")
            else:
                omega = np.diag([100.0, 100.0, 400.0])
            edges.append({
                "i": ei,
                "j": ej,
                "Z": se2_from_pose(z_vec),
                "omega": omega,
                "kind": str(re_item.get("kind", "loop_closure" if abs(ej - ei) > 1 else "odometry")),
            })
        if "ground_truth_poses" in params:
            raw_gt = _as_float_matrix(
                params["ground_truth_poses"], "ground_truth_poses", rows=num_poses, cols=3
            )
            gt_poses = [se2_from_pose(row) for row in raw_gt]
        scenario = "custom"
    else:
        scenario = str(params.get("scenario", "manhattan_multiloop")).strip().lower()
        num_poses = _as_int(params.get("num_poses", 32), "num_poses", min_val=6, max_val=MAX_SLAM_POSES)
        seed = _as_int(params.get("seed", 20263701), "seed", min_val=0, max_val=MAX_SAFE_INT)
        odom_trans_std = _as_float(params.get("odom_trans_std", 0.08), "odom_trans_std", min_val=1e-4, max_val=2.0)
        odom_rot_std = _as_float(params.get("odom_rot_std", 0.06), "odom_rot_std", min_val=1e-4, max_val=0.5)
        loop_trans_std = _as_float(params.get("loop_trans_std", 0.008), "loop_trans_std", min_val=1e-4, max_val=1.0)
        loop_rot_std = _as_float(params.get("loop_rot_std", 0.004), "loop_rot_std", min_val=1e-4, max_val=0.3)
        gt_poses, poses, edges = _generate_multiloop_slam_benchmark(
            scenario, num_poses, seed, odom_trans_std, odom_rot_std, loop_trans_std, loop_rot_std
        )

    num_poses = len(poses)
    num_edges = len(edges)
    num_loop_closures = sum(1 for e in edges if e["kind"] == "loop_closure" or abs(e["j"] - e["i"]) > 1)

    # Verify SE(2) algebraic & analytical Jacobian identities on actual graph edge
    eye3 = np.eye(3, dtype=np.float64)
    sample_edge = edges[-1]
    jac_fd_err = _verify_se2_edge_jacobians_fd(
        poses[sample_edge["i"]], poses[sample_edge["j"]], sample_edge["Z"]
    )
    sample_T = poses[min(5, num_poses - 1)]
    exp_log_err = float(np.max(np.abs(se2_exp(se2_log(sample_T)) - sample_T)))
    adj_inv_err = float(np.max(np.abs(se2_adjoint(sample_T) @ se2_adjoint(se2_inv(sample_T)) - eye3)))

    chi2_initial = _compute_slam_chi2(poses, edges)
    ate_initial: float | None = None
    rot_err_initial: float | None = None
    if gt_poses is not None:
        ate_initial, rot_err_initial = _compute_slam_ate(poses, gt_poses)

    # Lie-manifold Levenberg-Marquardt optimization over free poses 1..(M-1); pose 0 anchored at I
    free_dim = 3 * (num_poses - 1)
    lam = float(init_lambda)
    chi2 = chi2_initial
    chi2_history: list[float] = [chi2_initial]
    accepted_iters = 0
    converged = False
    last_step_norm = 0.0

    for _it in range(max_iters):
        H = np.zeros((free_dim, free_dim), dtype=np.float64)
        b = np.zeros(free_dim, dtype=np.float64)

        for edge in edges:
            i = int(edge["i"])
            j = int(edge["j"])
            omega = edge["omega"]
            eij, Ji, Jj = se2_edge_residual_and_jacobians(poses[i], poses[j], edge["Z"])

            if i > 0:
                si = slice(3 * (i - 1), 3 * i)
                JiT_O = Ji.T @ omega
                H[si, si] += JiT_O @ Ji
                b[si] += JiT_O @ eij
            if j > 0:
                sj = slice(3 * (j - 1), 3 * j)
                JjT_O = Jj.T @ omega
                H[sj, sj] += JjT_O @ Jj
                b[sj] += JjT_O @ eij
            if i > 0 and j > 0:
                si = slice(3 * (i - 1), 3 * i)
                sj = slice(3 * (j - 1), 3 * j)
                Hij = Ji.T @ omega @ Jj
                H[si, sj] += Hij
                H[sj, si] += Hij.T

        H = 0.5 * (H + H.T)
        grad_inf = float(np.max(np.abs(b)))
        if grad_inf < 1e-11:
            converged = True
            break

        diag_scale = np.maximum(np.diag(H), 1e-6)
        step_accepted = False
        for _lm_try in range(18):
            H_damped = H + lam * np.diag(diag_scale)
            try:
                dx = -np.linalg.solve(H_damped, b)
            except np.linalg.LinAlgError:
                lam = max(lam * 10.0, 1e-8)
                continue
            step_norm = float(np.max(np.abs(dx)))
            if not math.isfinite(step_norm):
                lam = max(lam * 10.0, 1e-8)
                continue

            trial_poses: list[np.ndarray] = [eye3.copy()]  # T_0 = I strictly anchored
            for k in range(1, num_poses):
                dxi = dx[3 * (k - 1) : 3 * k]
                trial_poses.append(poses[k] @ se2_exp(dxi))

            chi2_trial = _compute_slam_chi2(trial_poses, edges)
            if chi2_trial < chi2:
                rel_red = (chi2 - chi2_trial) / max(1.0, chi2)
                poses = trial_poses
                chi2 = chi2_trial
                last_step_norm = step_norm
                chi2_history.append(chi2)
                accepted_iters += 1
                lam = max(lam * 0.25, 1e-12)
                step_accepted = True
                if step_norm < 1e-10 or rel_red < 1e-12:
                    converged = True
                break
            else:
                lam = min(max(lam * 10.0, 1e-10), 1e9)

        if converged or not step_accepted:
            if last_step_norm < 1e-7 or grad_inf < 1e-6:
                converged = True
            break

    chi2_final = float(chi2)
    chi2_reduction_pct = float(100.0 * (chi2_initial - chi2_final) / max(chi2_initial, 1e-15))
    anchor_err = float(np.max(np.abs(poses[0] - eye3)))

    ate_final: float | None = None
    rot_err_final: float | None = None
    ate_reduction_pct: float | None = None
    if gt_poses is not None and ate_initial is not None:
        ate_final, rot_err_final = _compute_slam_ate(poses, gt_poses)
        ate_reduction_pct = float(100.0 * (ate_initial - ate_final) / max(ate_initial, 1e-15))

    monotone_chi2 = all(chi2_history[i + 1] < chi2_history[i] for i in range(len(chi2_history) - 1))
    ate_ok = True if ate_reduction_pct is None else (ate_reduction_pct > 90.0)
    verified = bool(
        monotone_chi2
        and anchor_err == 0.0
        and exp_log_err < 1e-12
        and adj_inv_err < 1e-12
        and jac_fd_err < 1e-7
        and chi2_reduction_pct > 90.0
        and ate_ok
    )

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "solve_se2_pose_graph_slam",
        "action": "solve_se2_pose_graph_slam",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "num_poses": num_poses,
        "num_edges": num_edges,
        "num_loop_closures": num_loop_closures,
        "chi2_initial": chi2_initial,
        "chi2_final": chi2_final,
        "chi2_reduction_pct": chi2_reduction_pct,
        "monotone_chi2_descent": monotone_chi2,
        "accepted_iterations": accepted_iters,
        "converged": converged,
        "anchor_origin_err": anchor_err,
        "se2_exp_log_err": exp_log_err,
        "se2_adjoint_inv_err": adj_inv_err,
        "analytical_jacobian_max_fd_err": jac_fd_err,
        "chi2_history": chi2_history[:40],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if ate_initial is not None and ate_final is not None and ate_reduction_pct is not None:
        out["ate_initial_rmse"] = ate_initial
        out["ate_final_rmse"] = ate_final
        out["ate_reduction_pct"] = ate_reduction_pct
        out["rot_error_initial_rmse"] = rot_err_initial
        out["rot_error_final_rmse"] = rot_err_final
    if return_traj:
        out["optimized_poses"] = [se2_to_pose(T).tolist() for T in poses]
    return _finalize_result(out)


# ===========================================================================
# ENGINE 3: Constrained Receding-Horizon Linear MPC (DARE Terminal Cost +
#           Exact Primal-Dual Active-Set / Projected-Gradient Box-QP)
# ===========================================================================
def solve_dare(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, *, max_iters: int = 2000, tol: float = 1e-13
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve Discrete Algebraic Riccati Equation P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q."""
    P = Q.copy()
    for _ in range(max_iters):
        BT_P = B.T @ P
        S = R + BT_P @ B
        K = -np.linalg.solve(S, BT_P @ A)
        P_next = Q + A.T @ P @ A + A.T @ P @ B @ K
        P_next = 0.5 * (P_next + P_next.T)
        diff = float(np.max(np.abs(P_next - P)))
        P = P_next
        if diff < tol:
            break
    BT_P = B.T @ P
    S = R + BT_P @ B
    K = -np.linalg.solve(S, BT_P @ A)
    res_mat = Q + A.T @ P @ A + A.T @ P @ B @ K - P
    dare_res = float(np.max(np.abs(res_mat)))
    return P, K, dare_res


def solve_box_qp(
    H: np.ndarray,
    g: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    u_warm: np.ndarray | None = None,
    max_pdas_iters: int = 40,
    max_pg_iters: int = 4000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, float, int, str]:
    """Exact solver for strictly convex box-constrained QP: min_{lb <= u <= ub} 0.5 u^T H u + g^T u.

    Uses Primal-Dual Active-Set (Hintermuller-Ito-Kunisch) for exact finite-step convergence,
    with Nesterov-accelerated Projected Gradient (FISTA) + adaptive restart fallback if needed.
    Returns (u_opt, kkt_residual_inf, iterations, method_used).
    """
    H = 0.5 * (H + H.T)
    d = H.shape[0]
    eigs = np.linalg.eigvalsh(H)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    if lam_min <= 0.0:
        raise ValueError(f"Box QP Hessian must be strictly positive definite (min eig = {lam_min})")

    def kkt_res(u_vec: np.ndarray) -> float:
        grad = H @ u_vec + g
        proj = np.clip(u_vec - grad / lam_max, lb, ub)
        return float(np.max(np.abs(u_vec - proj))) * lam_max

    # Fast path: unconstrained solution feasible
    u_unc = -np.linalg.solve(H, g)
    if bool(np.all(u_unc >= lb - 1e-14) and np.all(u_unc <= ub + 1e-14)):
        u_opt = np.clip(u_unc, lb, ub)
        return u_opt, kkt_res(u_opt), 1, "unconstrained_exact"

    # Primal-Dual Active-Set (PDAS)
    u = np.clip(u_warm if u_warm is not None else u_unc, lb, ub)
    c_scale = lam_max
    seen_sets: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    for it in range(1, max_pdas_iters + 1):
        grad = H @ u + g
        z = u - grad / c_scale
        act_lo = z < lb
        act_hi = z > ub
        free = ~(act_lo | act_hi)
        key = (tuple(np.flatnonzero(act_lo).tolist()), tuple(np.flatnonzero(act_hi).tolist()))

        u_new = np.empty(d, dtype=np.float64)
        u_new[act_lo] = lb[act_lo]
        u_new[act_hi] = ub[act_hi]

        free_idx = np.flatnonzero(free)
        if free_idx.size > 0:
            act_idx = np.flatnonzero(~free)
            rhs = -g[free_idx]
            if act_idx.size > 0:
                rhs = rhs - H[np.ix_(free_idx, act_idx)] @ u_new[act_idx]
            u_new[free_idx] = np.linalg.solve(H[np.ix_(free_idx, free_idx)], rhs)

        if bool(np.all(u_new >= lb - 1e-12) and np.all(u_new <= ub + 1e-12)):
            u_cand = np.clip(u_new, lb, ub)
            res = kkt_res(u_cand)
            if res <= tol:
                return u_cand, res, it, "primal_dual_active_set"
            u = u_cand
        else:
            u = np.clip(u_new, lb, ub)

        if key in seen_sets:
            break
        seen_sets.add(key)

    # Safeguarded Projected Gradient with Nesterov Momentum & Gradient Restart (FISTA)
    step = 1.0 / lam_max
    y = u.copy()
    t_nesterov = 1.0
    for it_pg in range(1, max_pg_iters + 1):
        grad_y = H @ y + g
        u_next = np.clip(y - step * grad_y, lb, ub)
        # Adaptive restart (O'Donoghue & Candes 2015) whenever momentum opposes descent
        if float(np.dot(y - u_next, u_next - u)) > 0.0:
            t_nesterov = 1.0
            y = u_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nesterov * t_nesterov))
            y = u_next + ((t_nesterov - 1.0) / t_next) * (u_next - u)
            t_nesterov = t_next
        u = u_next
        if it_pg % 25 == 0:
            res = kkt_res(u)
            if res <= tol:
                return u, res, it_pg, "fista_projected_gradient"

    u = np.clip(u, lb, ub)
    return u, kkt_res(u), max_pg_iters, "fista_projected_gradient"


def _build_mpc_plant(
    plant_name: str, dt: float, plant_params: Mapping[str, Any] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pp = dict(plant_params) if plant_params is not None else {}
    pname = plant_name.strip().lower()

    if pname == "double_integrator":
        A = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        B = np.array([[0.5 * dt * dt], [dt]], dtype=np.float64)
        x0 = np.array([4.0, 0.5], dtype=np.float64)
        Q_diag = np.array([10.0, 1.0], dtype=np.float64)
        R_diag = np.array([0.2], dtype=np.float64)
        return A, B, x0, Q_diag, R_diag

    if pname in ("spring_mass", "spring_mass_damper"):
        mass = _as_float(pp.get("mass", 1.0), "plant_params.mass", min_val=0.05, max_val=100.0)
        stiffness = _as_float(pp.get("stiffness", 2.0), "plant_params.stiffness", min_val=0.0, max_val=1000.0)
        damping = _as_float(pp.get("damping", 0.15), "plant_params.damping", min_val=0.0, max_val=100.0)
        Ac = np.array([[0.0, 1.0], [-stiffness / mass, -damping / mass]], dtype=np.float64)
        Bc = np.array([[0.0], [1.0 / mass]], dtype=np.float64)
        aug = np.zeros((3, 3), dtype=np.float64)
        aug[:2, :2] = Ac * dt
        aug[:2, 2:3] = Bc * dt
        M = _matrix_exp_pade(aug)
        A = M[:2, :2]
        B = M[:2, 2:3]
        x0 = np.array([3.5, -1.0], dtype=np.float64)
        Q_diag = np.array([12.0, 1.5], dtype=np.float64)
        R_diag = np.array([0.25], dtype=np.float64)
        return A, B, x0, Q_diag, R_diag

    raise ValueError(
        f"Unknown MPC plant {plant_name!r}; supported plants: ['double_integrator', 'spring_mass', 'custom']"
    )


def _condense_mpc_matrices(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, P: np.ndarray, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact condensed prediction matrices (Phi, Gamma) and QP Hessian H_qp, G_x."""
    n = A.shape[0]
    m = B.shape[1]
    Phi = np.zeros((horizon * n, n), dtype=np.float64)
    Gamma = np.zeros((horizon * n, horizon * m), dtype=np.float64)

    A_pows = [np.eye(n, dtype=np.float64)]
    for _ in range(horizon):
        A_pows.append(A_pows[-1] @ A)

    for i in range(horizon):
        Phi[i * n : (i + 1) * n, :] = A_pows[i + 1]
        for j in range(i + 1):
            Gamma[i * n : (i + 1) * n, j * m : (j + 1) * m] = A_pows[i - j] @ B

    Q_bar = np.zeros((horizon * n, horizon * n), dtype=np.float64)
    for i in range(horizon - 1):
        Q_bar[i * n : (i + 1) * n, i * n : (i + 1) * n] = Q
    Q_bar[(horizon - 1) * n :, (horizon - 1) * n :] = P

    R_bar = np.kron(np.eye(horizon, dtype=np.float64), R)
    H_qp = Gamma.T @ Q_bar @ Gamma + R_bar
    H_qp = 0.5 * (H_qp + H_qp.T)
    G_x = Gamma.T @ Q_bar @ Phi
    Q_x = Q + Phi.T @ Q_bar @ Phi
    Q_x = 0.5 * (Q_x + Q_x.T)
    return H_qp, G_x, Q_x, Gamma


def run_constrained_mpc(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Constrained Receding-Horizon Linear MPC with hard actuator saturation."""
    t0 = time.perf_counter()
    plant_name = str(params.get("plant", "double_integrator")).strip().lower()
    dt = _as_float(params.get("dt", 0.1), "dt", min_val=1e-3, max_val=1.0)
    mpc_horizon = _as_int(params.get("mpc_horizon", 15), "mpc_horizon", min_val=2, max_val=MAX_MPC_HORIZON)
    sim_steps = _as_int(params.get("sim_steps", 100), "sim_steps", min_val=5, max_val=MAX_MPC_SIM_STEPS)
    return_traj = _as_bool(params.get("return_trajectory", False), "return_trajectory")

    if plant_name == "custom":
        if "A" not in params or "B" not in params:
            raise ValueError("Custom MPC plant requires matrices 'A' and 'B'")
        A = _as_float_matrix(params["A"], "A", min_rows=1, max_rows=MAX_MPC_STATE_DIM, min_cols=1, max_cols=MAX_MPC_STATE_DIM)
        if A.shape[0] != A.shape[1]:
            raise ValueError("Custom MPC matrix 'A' must be square")
        n = A.shape[0]
        B = _as_float_matrix(params["B"], "B", rows=n, min_cols=1, max_cols=MAX_MPC_INPUT_DIM)
        m = B.shape[1]
        def_x0 = np.ones(n, dtype=np.float64)
        def_Q = np.ones(n, dtype=np.float64)
        def_R = np.full(m, 0.2, dtype=np.float64)
    else:
        plant_params = params.get("plant_params", None)
        if plant_params is not None and not isinstance(plant_params, Mapping):
            raise ValueError("Parameter 'plant_params' must be a JSON object")
        A, B, def_x0, def_Q, def_R = _build_mpc_plant(plant_name, dt, plant_params)
        n, m = A.shape[0], B.shape[1]

    x0 = (
        _as_float_vec(params["x0"], "x0", expected_len=n, min_val=-1e3, max_val=1e3)
        if "x0" in params
        else def_x0
    )
    Q_diag = (
        _as_float_vec(params["Q_diag"], "Q_diag", expected_len=n, min_val=1e-6, max_val=1e6)
        if "Q_diag" in params
        else def_Q
    )
    R_diag = (
        _as_float_vec(params["R_diag"], "R_diag", expected_len=m, min_val=1e-6, max_val=1e6)
        if "R_diag" in params
        else def_R
    )

    u_max_raw = params.get("u_max", 1.0)
    if isinstance(u_max_raw, (int, float)) and not isinstance(u_max_raw, bool):
        u_max_val = _as_float(u_max_raw, "u_max", min_val=1e-4, max_val=1e6)
        u_max_vec = np.full(m, u_max_val, dtype=np.float64)
    else:
        u_max_vec = _as_float_vec(u_max_raw, "u_max", expected_len=m, min_val=1e-4, max_val=1e6)

    if "u_min" in params:
        u_min_raw = params["u_min"]
        if isinstance(u_min_raw, (int, float)) and not isinstance(u_min_raw, bool):
            u_min_val = _as_float(u_min_raw, "u_min", min_val=-1e6, max_val=1e6)
            u_min_vec = np.full(m, u_min_val, dtype=np.float64)
        else:
            u_min_vec = _as_float_vec(u_min_raw, "u_min", expected_len=m, min_val=-1e6, max_val=1e6)
    else:
        u_min_vec = -u_max_vec

    if bool(np.any(u_min_vec >= u_max_vec)):
        raise ValueError("Every component of u_min must be strictly less than u_max")

    Q = np.diag(Q_diag)
    R = np.diag(R_diag)
    P, K_lqr, dare_res = solve_dare(A, B, Q, R)
    cl_eigs = np.linalg.eigvals(A + B @ K_lqr)
    lqr_spectral_radius = float(np.max(np.abs(cl_eigs)))

    H_qp, G_x, Q_x, _ = _condense_mpc_matrices(A, B, Q, R, P, mpc_horizon)
    lb = np.tile(u_min_vec, mpc_horizon)
    ub = np.tile(u_max_vec, mpc_horizon)

    X_hist = np.empty((sim_steps + 1, n), dtype=np.float64)
    U_hist = np.empty((sim_steps, m), dtype=np.float64)
    V_hist = np.empty(sim_steps, dtype=np.float64)
    X_hist[0] = x0

    max_kkt = 0.0
    max_violation = 0.0
    saturated_steps = 0
    total_qp_iters = 0
    u_warm: np.ndarray | None = None
    unconstrained_u0 = K_lqr @ x0

    for k in range(sim_steps):
        xk = X_hist[k]
        g = G_x @ xk
        U_opt, kkt_r, qp_iters, _ = solve_box_qp(H_qp, g, lb, ub, u_warm=u_warm)
        total_qp_iters += qp_iters
        if kkt_r > max_kkt:
            max_kkt = kkt_r

        # Optimal MPC value function V*(x_k) = 0.5*(x_k^T Q_x x_k + U^T H_qp U + 2 g^T U)
        vk = 0.5 * float(xk @ Q_x @ xk + U_opt @ H_qp @ U_opt + 2.0 * (g @ U_opt))
        V_hist[k] = vk

        uk = U_opt[:m]
        U_hist[k] = uk

        viol = float(max(np.max(uk - u_max_vec), np.max(u_min_vec - uk), 0.0))
        if viol > max_violation:
            max_violation = viol
        if bool(np.any(np.abs(uk - u_max_vec) < 1e-7) or np.any(np.abs(uk - u_min_vec) < 1e-7)):
            saturated_steps += 1

        X_hist[k + 1] = A @ xk + B @ uk
        # Shift warm start using terminal LQR control law
        u_warm = np.empty_like(U_opt)
        u_warm[:-m] = U_opt[m:]
        u_warm[-m:] = np.clip(K_lqr @ X_hist[k + 1], u_min_vec, u_max_vec)

    # Check exact Lyapunov descent V*(x_{k+1}) <= V*(x_k) + tiny numeric tol
    v_diffs = np.diff(V_hist)
    lyapunov_monotone = bool(np.all(v_diffs <= 1e-9))

    # Check exact unconstrained MPC vs DARE LQR parity on x0 when constraints inactive
    U_unc_mpc = -np.linalg.solve(H_qp, G_x @ x0)
    unconstrained_lqr_parity_err = float(np.max(np.abs(U_unc_mpc[:m] - unconstrained_u0)))

    init_norm = float(np.linalg.norm(X_hist[0]))
    final_norm = float(np.linalg.norm(X_hist[-1]))
    steps_satisfied = int(
        np.sum(np.all((U_hist >= u_min_vec - 1e-12) & (U_hist <= u_max_vec + 1e-12), axis=1))
    )
    satisfaction_rate = float(steps_satisfied / sim_steps)

    verified = bool(
        dare_res < 1e-10
        and lqr_spectral_radius < 1.0
        and satisfaction_rate == 1.0
        and max_violation <= 1e-12
        and max_kkt < 1e-9
        and lyapunov_monotone
        and final_norm < max(1e-3, 1e-3 * init_norm)
        and unconstrained_lqr_parity_err < 1e-10
    )

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "run_constrained_mpc",
        "action": "run_constrained_mpc",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "plant": plant_name,
        "dt": dt,
        "mpc_horizon": mpc_horizon,
        "sim_steps": sim_steps,
        "x0": x0.tolist(),
        "x_final": X_hist[-1].tolist(),
        "u_min": u_min_vec.tolist(),
        "u_max": u_max_vec.tolist(),
        "initial_state_norm": init_norm,
        "final_state_norm": final_norm,
        "convergence_ratio": float(final_norm / max(init_norm, 1e-15)),
        "constraint_satisfaction_rate": satisfaction_rate,
        "steps_satisfied": steps_satisfied,
        "max_constraint_violation": max_violation,
        "saturated_steps": saturated_steps,
        "max_applied_control_abs": float(np.max(np.abs(U_hist))),
        "unconstrained_first_control": unconstrained_u0.tolist(),
        "applied_first_control": U_hist[0].tolist(),
        "max_kkt_residual": max_kkt,
        "avg_qp_iterations": float(total_qp_iters / sim_steps),
        "dare_residual": dare_res,
        "lqr_closed_loop_spectral_radius": lqr_spectral_radius,
        "lyapunov_value_monotone": lyapunov_monotone,
        "initial_value_function": float(V_hist[0]),
        "final_value_function": float(V_hist[-1]),
        "unconstrained_mpc_vs_dare_lqr_err": unconstrained_lqr_parity_err,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if return_traj:
        out["states"] = X_hist.tolist()
        out["controls"] = U_hist.tolist()
        out["value_history"] = V_hist.tolist()
    return _finalize_result(out)


# ===========================================================================
# ENGINE 4: C^4 Minimum-Snap 7th-Order Piecewise Polynomial Waypoint Generator
#           (Exact Richter-Bry-Roy SPD Block-Tridiagonal + KKT Verification +
#            Clamped Cubic Spline & Smooth Min-Jerk Snap-Energy Comparison)
# ===========================================================================
def _unit_poly_deriv_row(tau: float, order: int, degree: int = 7) -> np.ndarray:
    row = np.zeros(degree + 1, dtype=np.float64)
    for j in range(order, degree + 1):
        coeff = 1.0
        for p in range(order):
            coeff *= float(j - p)
        row[j] = coeff * (tau ** (j - order))
    return row


def _unit_deriv_cost_hessian(deriv_order: int, degree: int = 7) -> np.ndarray:
    """Exact integral_0^1 (d^r p / dtau^r)^2 dtau Gram matrix for monomial basis 1..tau^degree."""
    Q0 = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for i in range(deriv_order, degree + 1):
        ci = float(math.factorial(i) // math.factorial(i - deriv_order))
        for j in range(deriv_order, degree + 1):
            cj = float(math.factorial(j) // math.factorial(j - deriv_order))
            Q0[i, j] = (ci * cj) / float(i + j - 2 * deriv_order + 1)
    return Q0


def _unit_hermite_map_7() -> np.ndarray:
    """Exact 8x8 map from degree-7 normalized monomial coeffs to [p,p',p'',p''' at 0; p,p',p'',p''' at 1]."""
    A0 = np.zeros((8, 8), dtype=np.float64)
    for r in range(4):
        A0[r, :] = _unit_poly_deriv_row(0.0, r, 7)
        A0[4 + r, :] = _unit_poly_deriv_row(1.0, r, 7)
    return A0


def _exact_rational_inv(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact Gauss-Jordan inverse over Q using stdlib fractions.Fraction (zero float64 drift)."""
    n = len(mat)
    aug = [
        [mat[i][j] for j in range(n)] + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _build_exact_degree7_unit_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact rational A0^{-1}, Q0_snap, Q0_jerk, H0_snap, H0_jerk over Q before float64 cast."""
    A0_q = [[Fraction(0) for _ in range(8)] for _ in range(8)]
    for r in range(4):
        A0_q[r][r] = Fraction(math.factorial(r))
        for j in range(r, 8):
            A0_q[4 + r][j] = Fraction(math.factorial(j), math.factorial(j - r))
    A0_inv_q = _exact_rational_inv(A0_q)

    def _q0_exact(deriv_order: int) -> list[list[Fraction]]:
        Q_q = [[Fraction(0) for _ in range(8)] for _ in range(8)]
        for i in range(deriv_order, 8):
            ci = math.factorial(i) // math.factorial(i - deriv_order)
            for j in range(deriv_order, 8):
                cj = math.factorial(j) // math.factorial(j - deriv_order)
                Q_q[i][j] = Fraction(ci * cj, i + j - 2 * deriv_order + 1)
        return Q_q

    def _h0_exact(Q_q: list[list[Fraction]]) -> list[list[Fraction]]:
        tmp = [[sum(Q_q[i][k] * A0_inv_q[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
        return [[sum(A0_inv_q[k][i] * tmp[k][j] for k in range(8)) for j in range(8)] for i in range(8)]

    Q0_snap_q = _q0_exact(4)
    Q0_jerk_q = _q0_exact(3)
    H0_snap_q = _h0_exact(Q0_snap_q)
    H0_jerk_q = _h0_exact(Q0_jerk_q)

    to_np = lambda m: np.array([[float(x) for x in row] for row in m], dtype=np.float64)
    return to_np(A0_inv_q), to_np(Q0_snap_q), to_np(Q0_jerk_q), to_np(H0_snap_q), to_np(H0_jerk_q)


_UNIT_A0_7 = _unit_hermite_map_7()
_UNIT_A0_7_INV, _UNIT_Q0_SNAP, _UNIT_Q0_JERK, _UNIT_H0_SNAP, _UNIT_H0_JERK = _build_exact_degree7_unit_matrices()


def _solve_min_deriv_7th_1d(
    waypoints_1d: np.ndarray,
    seg_times: np.ndarray,
    bc_start: tuple[float, float, float],
    bc_end: tuple[float, float, float],
    *,
    deriv_order: int = 4,
) -> tuple[np.ndarray, float, float]:
    """Exact 1D 7th-order piecewise polynomial minimizing integral (d^r x / dt^r)^2 dt (r in {3, 4}).

    Returns (coeffs [M x 8] in normalized tau in [0,1], exact_snap_energy, kkt_grad_inf).
    """
    M = len(seg_times)
    n_knots = M + 1
    total_dofs = 4 * n_knots  # per knot: [p, v, a, j]

    H0 = _UNIT_H0_SNAP if deriv_order == 4 else _UNIT_H0_JERK
    power_scale = 2 * deriv_order - 1  # 7 for snap, 5 for jerk

    R_global = np.zeros((total_dofs, total_dofs), dtype=np.float64)
    for s in range(M):
        T = float(seg_times[s])
        D_inv = np.array([1.0, T, T * T, T * T * T, 1.0, T, T * T, T * T * T], dtype=np.float64)
        Hs = (D_inv[:, None] * H0 * D_inv[None, :]) / (T**power_scale)
        idx = slice(4 * s, 4 * (s + 2))
        R_global[idx, idx] += Hs
    R_global = 0.5 * (R_global + R_global.T)

    # Partition fixed vs free knot derivatives
    fixed_idx: list[int] = []
    free_idx: list[int] = []
    d_full = np.zeros(total_dofs, dtype=np.float64)

    # Knot 0: p, v, a, j fixed
    d_full[0] = float(waypoints_1d[0])
    d_full[1], d_full[2], d_full[3] = bc_start
    fixed_idx.extend([0, 1, 2, 3])

    # Internal knots 1..M-1: position fixed, (v, a, j) free
    for k in range(1, M):
        base = 4 * k
        d_full[base] = float(waypoints_1d[k])
        fixed_idx.append(base)
        free_idx.extend([base + 1, base + 2, base + 3])

    # Final knot M: p, v, a, j fixed
    base_end = 4 * M
    d_full[base_end] = float(waypoints_1d[M])
    d_full[base_end + 1], d_full[base_end + 2], d_full[base_end + 3] = bc_end
    fixed_idx.extend([base_end, base_end + 1, base_end + 2, base_end + 3])

    kkt_grad_inf = 0.0
    if free_idx:
        f_arr = np.array(fixed_idx, dtype=np.int64)
        p_arr = np.array(free_idx, dtype=np.int64)
        R_PP = R_global[np.ix_(p_arr, p_arr)]
        R_PF = R_global[np.ix_(p_arr, f_arr)]
        rhs = -(R_PF @ d_full[f_arr])
        # Jacobi diagonal equilibration + iterative refinement for machine-precision C^4..C^6 continuity
        diag_pp = np.maximum(np.diag(R_PP), 1e-30)
        scale = 1.0 / np.sqrt(diag_pp)
        R_eq = (scale[:, None] * R_PP) * scale[None, :]
        R_eq = 0.5 * (R_eq + R_eq.T)
        rhs_eq = scale * rhs
        y = np.linalg.solve(R_eq, rhs_eq)
        d_P = scale * y
        # Two steps of iterative refinement
        for _ in range(2):
            res_eq = scale * (rhs - R_PP @ d_P)
            dy = np.linalg.solve(R_eq, res_eq)
            d_P = d_P + scale * dy
        d_full[p_arr] = d_P
        rhs_norm = max(1.0, float(np.max(np.abs(2.0 * rhs))))
        kkt_grad_inf = float(np.max(np.abs(2.0 * (R_PP @ d_P - rhs)))) / rhs_norm

    # Recover normalized segment polynomial coefficients c_s and exact analytical snap energy
    coeffs = np.empty((M, 8), dtype=np.float64)
    exact_snap_energy = 0.0
    for s in range(M):
        T = float(seg_times[s])
        D_inv = np.array([1.0, T, T * T, T * T * T, 1.0, T, T * T, T * T * T], dtype=np.float64)
        d_s = d_full[4 * s : 4 * (s + 2)]
        c_s = _UNIT_A0_7_INV @ (D_inv * d_s)
        coeffs[s] = c_s
        exact_snap_energy += float(c_s @ _UNIT_Q0_SNAP @ c_s) / (T**7)

    return coeffs, float(exact_snap_energy), kkt_grad_inf


def _solve_clamped_cubic_spline_1d(
    waypoints_1d: np.ndarray, seg_times: np.ndarray, v0: float, vM: float
) -> tuple[np.ndarray, float]:
    """Exact clamped C^2 cubic spline baseline through identical waypoints & endpoint velocities.

    Returns (cubic_coeffs [M x 4] in normalized tau in [0,1], max_internal_C3_jerk_jump).
    """
    M = len(seg_times)
    n = M + 1
    h = seg_times
    y = waypoints_1d

    # Tridiagonal system for second derivatives m_k = x''(t_k), k = 0..M
    A = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)

    A[0, 0] = 2.0 * h[0]
    A[0, 1] = h[0]
    rhs[0] = 6.0 * ((y[1] - y[0]) / h[0] - v0)

    for k in range(1, M):
        A[k, k - 1] = h[k - 1]
        A[k, k] = 2.0 * (h[k - 1] + h[k])
        A[k, k + 1] = h[k]
        rhs[k] = 6.0 * ((y[k + 1] - y[k]) / h[k] - (y[k] - y[k - 1]) / h[k - 1])

    A[M, M - 1] = h[M - 1]
    A[M, M] = 2.0 * h[M - 1]
    rhs[M] = 6.0 * (vM - (y[M] - y[M - 1]) / h[M - 1])

    m = np.linalg.solve(A, rhs)

    # Convert each segment to normalized monomial basis p_s(tau) = c0 + c1 tau + c2 tau^2 + c3 tau^3
    coeffs = np.empty((M, 4), dtype=np.float64)
    jerks = np.empty(M, dtype=np.float64)
    for s in range(M):
        T = float(h[s])
        # p(t) = y_s + b_s dt + (m_s/2) dt^2 + ((m_{s+1}-m_s)/(6 T)) dt^3, with dt = T tau
        b_s = (y[s + 1] - y[s]) / T - T * (2.0 * m[s] + m[s + 1]) / 6.0
        coeffs[s, 0] = float(y[s])
        coeffs[s, 1] = b_s * T
        coeffs[s, 2] = 0.5 * m[s] * T * T
        coeffs[s, 3] = (m[s + 1] - m[s]) * T * T / 6.0
        jerks[s] = (m[s + 1] - m[s]) / T

    max_jerk_jump = float(np.max(np.abs(np.diff(jerks)))) if M > 1 else 0.0
    return coeffs, max_jerk_jump


def _eval_piecewise_poly_1d(
    coeffs: np.ndarray, seg_times: np.ndarray, t_grid: np.ndarray, order: int = 0
) -> np.ndarray:
    """Evaluate a piecewise normalized-time polynomial (or its r-th time derivative) on t_grid."""
    M, deg_plus_1 = coeffs.shape
    degree = deg_plus_1 - 1
    knots = np.concatenate(([0.0], np.cumsum(seg_times)))
    vals = np.empty_like(t_grid, dtype=np.float64)
    for idx, t_val in enumerate(t_grid):
        t_clamped = float(np.clip(t_val, 0.0, knots[-1]))
        s = int(np.searchsorted(knots, t_clamped, side="right") - 1)
        s = max(0, min(M - 1, s))
        T = float(seg_times[s])
        tau = (t_clamped - float(knots[s])) / T
        row = _unit_poly_deriv_row(tau, order, degree)
        vals[idx] = float(row @ coeffs[s]) / (T**order)
    return vals


def plan_min_snap_trajectory(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact C^4 Minimum-Snap 7th-Order Piecewise Polynomial Waypoint Generator."""
    t0 = time.perf_counter()
    if "waypoints" in params:
        raw_wp = params["waypoints"]
        if isinstance(raw_wp, (list, tuple)) and len(raw_wp) > 0 and isinstance(raw_wp[0], (int, float)):
            wp_1d = _as_float_vec(raw_wp, "waypoints", min_len=2, max_len=MAX_SNAP_WAYPOINTS)
            waypoints = wp_1d[:, None]
        else:
            waypoints = _as_float_matrix(
                raw_wp, "waypoints", min_rows=2, max_rows=MAX_SNAP_WAYPOINTS, min_cols=1, max_cols=MAX_SNAP_DIMS
            )
    else:
        # Canonical 3D multi-segment drone/manipulator figure-waypoint course (6 waypoints, 5 segments)
        waypoints = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.8, 1.0],
                [3.2, -0.6, 1.8],
                [4.8, 1.4, 1.2],
                [6.0, 0.2, 2.0],
                [7.5, -0.5, 0.5],
            ],
            dtype=np.float64,
        )

    n_wp, dims = waypoints.shape
    M = n_wp - 1

    if "segment_times" in params:
        seg_times = _as_float_vec(
            params["segment_times"], "segment_times", expected_len=M, min_val=0.05, max_val=100.0
        )
    else:
        # Distance-proportional segment durations (non-uniform to exercise general T_s scaling!)
        dists = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        seg_times = np.maximum(dists / 1.5, 0.8)

    def _bc_vec(key: str) -> np.ndarray:
        if key in params:
            v = params[key]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return np.full(dims, _as_float(v, key, min_val=-1e3, max_val=1e3), dtype=np.float64)
            return _as_float_vec(v, key, expected_len=dims, min_val=-1e3, max_val=1e3)
        return np.zeros(dims, dtype=np.float64)

    v0 = _bc_vec("start_vel")
    a0 = _bc_vec("start_acc")
    j0 = _bc_vec("start_jerk")
    vM = _bc_vec("end_vel")
    aM = _bc_vec("end_acc")
    jM = _bc_vec("end_jerk")

    samples_per_seg = _as_int(params.get("samples_per_segment", 40), "samples_per_segment", min_val=8, max_val=200)
    return_samples = _as_bool(params.get("return_samples", False), "return_samples")

    # Solve exact minimum-snap (order 4), smooth minimum-jerk (order 3), and clamped cubic spline
    all_coeffs_snap: list[np.ndarray] = []
    all_coeffs_cubic: list[np.ndarray] = []
    snap_energy_exact = 0.0
    min_jerk_snap_energy_exact = 0.0
    max_kkt_grad = 0.0
    max_cubic_jerk_jump = 0.0

    max_waypoint_err = 0.0
    max_bc_err = 0.0
    continuity_max_err: dict[str, float] = {f"C{r}": 0.0 for r in range(7)}

    for d in range(dims):
        wp_d = waypoints[:, d]
        bc_s = (float(v0[d]), float(a0[d]), float(j0[d]))
        bc_e = (float(vM[d]), float(aM[d]), float(jM[d]))

        c_snap, e_snap, kkt_d = _solve_min_deriv_7th_1d(wp_d, seg_times, bc_s, bc_e, deriv_order=4)
        _, e_jerk_snap, _ = _solve_min_deriv_7th_1d(wp_d, seg_times, bc_s, bc_e, deriv_order=3)
        c_cubic, c3_jump = _solve_clamped_cubic_spline_1d(wp_d, seg_times, float(v0[d]), float(vM[d]))

        all_coeffs_snap.append(c_snap)
        all_coeffs_cubic.append(c_cubic)
        snap_energy_exact += e_snap
        min_jerk_snap_energy_exact += e_jerk_snap
        max_kkt_grad = max(max_kkt_grad, kkt_d)
        max_cubic_jerk_jump = max(max_cubic_jerk_jump, c3_jump)

        # Verify exact waypoint interpolation on every segment start & end
        for s in range(M):
            p_start = float(_unit_poly_deriv_row(0.0, 0, 7) @ c_snap[s])
            p_end = float(_unit_poly_deriv_row(1.0, 0, 7) @ c_snap[s])
            max_waypoint_err = max(max_waypoint_err, abs(p_start - float(wp_d[s])), abs(p_end - float(wp_d[s + 1])))

        # Verify start & end boundary conditions (v, a, j)
        T0 = float(seg_times[0])
        TM = float(seg_times[-1])
        for r, target_s, target_e in ((1, bc_s[0], bc_e[0]), (2, bc_s[1], bc_e[1]), (3, bc_s[2], bc_e[2])):
            val_s = float(_unit_poly_deriv_row(0.0, r, 7) @ c_snap[0]) / (T0**r)
            val_e = float(_unit_poly_deriv_row(1.0, r, 7) @ c_snap[-1]) / (TM**r)
            max_bc_err = max(max_bc_err, abs(val_s - target_s), abs(val_e - target_e))

        # Verify exact C^0, C^1, C^2, C^3, C^4, C^5, C^6 continuity across every internal knot
        for s in range(M - 1):
            Ts = float(seg_times[s])
            Tnext = float(seg_times[s + 1])
            for r in range(7):
                left_val = float(_unit_poly_deriv_row(1.0, r, 7) @ c_snap[s]) / (Ts**r)
                right_val = float(_unit_poly_deriv_row(0.0, r, 7) @ c_snap[s + 1]) / (Tnext**r)
                continuity_max_err[f"C{r}"] = max(continuity_max_err[f"C{r}"], abs(left_val - right_val))

    # Dense uniform 1 kHz-class comparison grid for discrete 4th-derivative snap energy:
    # A C^2 clamped cubic spline has discontinuous C^3 jerk jumps -> Dirac snap impulses at internal knots.
    total_time = float(np.sum(seg_times))
    n_grid = min(MAX_SNAP_SAMPLES, max(200, M * samples_per_seg))
    t_grid = np.linspace(0.0, total_time, n_grid)
    pos_samples = np.empty((n_grid, dims), dtype=np.float64)
    vel_samples = np.empty((n_grid, dims), dtype=np.float64)
    acc_samples = np.empty((n_grid, dims), dtype=np.float64)
    snap_samples = np.empty((n_grid, dims), dtype=np.float64)

    # High-resolution uniform grid (dt <= 0.0025s) specifically for accurate discrete snap energy comparison
    n_cmp = min(8_000, max(2_000, int(math.ceil(total_time / 0.002))))
    t_cmp = np.linspace(0.0, total_time, n_cmp)
    dt_cmp = float(t_cmp[1] - t_cmp[0])

    min_snap_disc_energy = 0.0
    cubic_spline_disc_energy = 0.0

    for d in range(dims):
        pos_samples[:, d] = _eval_piecewise_poly_1d(all_coeffs_snap[d], seg_times, t_grid, order=0)
        vel_samples[:, d] = _eval_piecewise_poly_1d(all_coeffs_snap[d], seg_times, t_grid, order=1)
        acc_samples[:, d] = _eval_piecewise_poly_1d(all_coeffs_snap[d], seg_times, t_grid, order=2)
        snap_samples[:, d] = _eval_piecewise_poly_1d(all_coeffs_snap[d], seg_times, t_grid, order=4)

        # Exact 4th-order finite difference on fine uniform grid: sum (D^4 x / dt^4)^2 * dt
        p_ms_cmp = _eval_piecewise_poly_1d(all_coeffs_snap[d], seg_times, t_cmp, order=0)
        p_cb_cmp = _eval_piecewise_poly_1d(all_coeffs_cubic[d], seg_times, t_cmp, order=0)
        d4_ms = np.diff(p_ms_cmp, n=4) / (dt_cmp**4)
        d4_cb = np.diff(p_cb_cmp, n=4) / (dt_cmp**4)
        min_snap_disc_energy += float(np.sum(d4_ms * d4_ms) * dt_cmp)
        cubic_spline_disc_energy += float(np.sum(d4_cb * d4_cb) * dt_cmp)

    max_c0_to_c4 = max(continuity_max_err[f"C{r}"] for r in range(5))
    max_c5_to_c6 = max(continuity_max_err["C5"], continuity_max_err["C6"])

    # Lower-energy checks: for multi-segment trajectories (M >= 2) with non-degenerate waypoints,
    # C^4 min-snap has strictly lower snap energy than BOTH the C^2 clamped cubic spline and min-jerk.
    # For M == 1 (single segment, zero internal knots), the 7th-order Hermite polynomial is uniquely fixed.
    if M >= 2 and max_cubic_jerk_jump > 1e-9:
        lower_than_cubic = bool(min_snap_disc_energy < cubic_spline_disc_energy)
    else:
        lower_than_cubic = True
    lower_or_eq_min_jerk = snap_energy_exact <= min_jerk_snap_energy_exact + 1e-10
    strictly_lower_than_min_jerk = (
        snap_energy_exact < min_jerk_snap_energy_exact
        if (M >= 2 and min_jerk_snap_energy_exact > 1e-12)
        else True
    )

    verified = bool(
        max_waypoint_err < 1e-11
        and max_bc_err < 1e-10
        and max_c0_to_c4 < 1e-10
        and max_kkt_grad < 1e-9
        and lower_than_cubic
        and lower_or_eq_min_jerk
    )

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "plan_min_snap_trajectory",
        "action": "plan_min_snap_trajectory",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "num_waypoints": n_wp,
        "num_segments": M,
        "dimensions": dims,
        "polynomial_degree": 7,
        "total_duration": total_time,
        "segment_times": seg_times.tolist(),
        "max_waypoint_interpolation_err": max_waypoint_err,
        "max_boundary_condition_err": max_bc_err,
        "continuity_max_err": continuity_max_err,
        "max_c0_to_c4_continuity_err": max_c0_to_c4,
        "max_c5_to_c6_continuity_err": max_c5_to_c6,
        "kkt_stationarity_err": max_kkt_grad,
        "snap_energy_exact_integral": snap_energy_exact,
        "min_jerk_snap_energy_exact_integral": min_jerk_snap_energy_exact,
        "min_snap_discrete_snap_energy": min_snap_disc_energy,
        "cubic_spline_discrete_snap_energy": cubic_spline_disc_energy,
        "cubic_spline_max_c3_jerk_jump": max_cubic_jerk_jump,
        "snap_energy_reduction_vs_cubic_pct": (
            float(100.0 * (cubic_spline_disc_energy - min_snap_disc_energy) / cubic_spline_disc_energy)
            if cubic_spline_disc_energy > 1e-15
            else 0.0
        ),
        "snap_energy_reduction_vs_min_jerk_pct": (
            float(100.0 * (min_jerk_snap_energy_exact - snap_energy_exact) / min_jerk_snap_energy_exact)
            if min_jerk_snap_energy_exact > 1e-15
            else 0.0
        ),
        "strictly_lower_snap_than_cubic": lower_than_cubic,
        "strictly_lower_snap_than_min_jerk": strictly_lower_than_min_jerk,
        "peak_speed": float(np.max(np.linalg.norm(vel_samples, axis=1))),
        "peak_accel": float(np.max(np.linalg.norm(acc_samples, axis=1))),
        "peak_snap": float(np.max(np.linalg.norm(snap_samples, axis=1))),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if return_samples:
        out["sample_times"] = t_grid.tolist()
        out["positions"] = pos_samples.tolist()
        out["velocities"] = vel_samples.tolist()
        out["accelerations"] = acc_samples.tolist()
        out["polynomial_coeffs"] = [c.tolist() for c in all_coeffs_snap]
    return _finalize_result(out)


# ===========================================================================
# ENGINE 5: End-to-End Deterministic Certification & SHA-256 Receipt Sealing
# ===========================================================================
def solve_certify_robotics_control_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: End-to-end deterministic certification across all 4 engines (>= 12 invariants)."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path", None)

    # 1. iLQR: Nonlinear unicycle parking, inverted-pendulum swing-up, LQR parity & PD reg test
    ilqr_uni = solve_ilqr_trajectory({"system": "unicycle"})
    ilqr_pend = solve_ilqr_trajectory({"system": "pendulum"})
    ilqr_di = solve_ilqr_trajectory({"system": "double_integrator"})
    ilqr_reg_test = _verify_ilqr_regularization_recovery()

    # 2. SE(2) Factor-Graph Pose-Graph SLAM: 32-pose Manhattan multi-loop + 28-pose figure-8
    slam_manh = solve_se2_pose_graph_slam({"scenario": "manhattan_multiloop", "num_poses": 32, "seed": 20263701})
    slam_fig8 = solve_se2_pose_graph_slam({"scenario": "figure8_multiloop", "num_poses": 28, "seed": 20263702})

    # 3. Constrained Receding-Horizon MPC: double integrator & spring-mass with active saturation
    mpc_di = run_constrained_mpc({"plant": "double_integrator", "u_max": 1.0, "mpc_horizon": 15, "sim_steps": 100})
    mpc_sm = run_constrained_mpc({"plant": "spring_mass", "u_max": 1.5, "mpc_horizon": 15, "sim_steps": 100})

    # 4. C^4 Minimum-Snap 7th-Order Piecewise Polynomial Trajectory (3D 6-waypoint / 5-segment)
    min_snap = plan_min_snap_trajectory({})

    owner_block = _owner_sovereign_block()

    checks: dict[str, bool] = {
        "inv01_ilqr_unicycle_parking_strict_descent_and_goal_lt_1e3": bool(
            ilqr_uni["verified"]
            and ilqr_uni["strictly_decreasing_cost"]
            and ilqr_uni["terminal_error_norm"] < 1e-3
            and ilqr_uni["all_backward_Quu_positive_definite"]
            and ilqr_uni["jacobian_max_fd_err"] < 1e-7
        ),
        "inv02_ilqr_pendulum_swingup_strict_descent_and_goal_lt_1e3": bool(
            ilqr_pend["verified"]
            and ilqr_pend["strictly_decreasing_cost"]
            and ilqr_pend["terminal_error_norm"] < 1e-3
            and ilqr_pend["all_backward_Quu_positive_definite"]
            and ilqr_pend["jacobian_max_fd_err"] < 1e-7
        ),
        "inv03_ilqr_bellman_quu_pd_regularization_and_exact_lqr_parity": bool(
            ilqr_di["verified"]
            and ilqr_di["exact_lqr_parity"]["cost_abs_diff"] < 1e-10
            and ilqr_di["exact_lqr_parity"]["max_control_diff"] < 1e-10
            and ilqr_reg_test["unregularized_rejected"]
            and ilqr_reg_test["regularized_accepted"]
        ),
        "inv04_se2_lie_exp_log_adjoint_and_analytical_jacobians_exact": bool(
            slam_manh["se2_exp_log_err"] < 1e-12
            and slam_manh["se2_adjoint_inv_err"] < 1e-12
            and slam_manh["analytical_jacobian_max_fd_err"] < 1e-7
            and slam_fig8["analytical_jacobian_max_fd_err"] < 1e-7
        ),
        "inv05_se2_slam_manhattan_32pose_ate_and_chi2_reduction_gt_90pct": bool(
            slam_manh["verified"]
            and slam_manh["ate_reduction_pct"] > 90.0
            and slam_manh["chi2_reduction_pct"] > 90.0
            and slam_manh["monotone_chi2_descent"]
        ),
        "inv06_se2_slam_figure8_28pose_ate_and_chi2_reduction_gt_90pct": bool(
            slam_fig8["verified"]
            and slam_fig8["ate_reduction_pct"] > 90.0
            and slam_fig8["chi2_reduction_pct"] > 90.0
            and slam_fig8["monotone_chi2_descent"]
        ),
        "inv07_se2_slam_anchored_origin_T0_identity_exact": bool(
            slam_manh["anchor_origin_err"] == 0.0 and slam_fig8["anchor_origin_err"] == 0.0
        ),
        "inv08_mpc_double_integrator_100pct_sat_constraints_and_convergence": bool(
            mpc_di["verified"]
            and mpc_di["constraint_satisfaction_rate"] == 1.0
            and mpc_di["saturated_steps"] > 0
            and mpc_di["max_kkt_residual"] < 1e-9
            and mpc_di["lyapunov_value_monotone"]
            and mpc_di["final_state_norm"] < 1e-3
        ),
        "inv09_mpc_spring_mass_100pct_sat_constraints_and_dare_lqr_parity": bool(
            mpc_sm["verified"]
            and mpc_sm["constraint_satisfaction_rate"] == 1.0
            and mpc_sm["saturated_steps"] > 0
            and mpc_sm["max_kkt_residual"] < 1e-9
            and mpc_sm["unconstrained_mpc_vs_dare_lqr_err"] < 1e-10
            and mpc_sm["final_state_norm"] < 1e-3
        ),
        "inv10_min_snap_exact_waypoint_interpolation_lt_1e11": bool(
            min_snap["max_waypoint_interpolation_err"] < 1e-11
            and min_snap["max_boundary_condition_err"] < 1e-11
        ),
        "inv11_min_snap_c0_to_c4_continuity_lt_1e10_and_kkt_exact": bool(
            min_snap["max_c0_to_c4_continuity_err"] < 1e-10
            and min_snap["max_c5_to_c6_continuity_err"] < 1e-9
            and min_snap["kkt_stationarity_err"] < 1e-9
        ),
        "inv12_min_snap_strictly_lower_snap_energy_than_cubic_and_min_jerk": bool(
            min_snap["verified"]
            and min_snap["strictly_lower_snap_than_cubic"]
            and min_snap["strictly_lower_snap_than_min_jerk"]
            and min_snap["cubic_spline_max_c3_jerk_jump"] > 0.1
        ),
        "inv13_owner_sovereign_base_weight_mutation_zero_and_strict_json": bool(
            owner_block["base_weight_mutation"] == 0.0
            and owner_block["owner_sovereign_mode"] is True
            and owner_block["can_override_owner"] is False
            and owner_block["dynamic_code_exec_disabled"] is True
            and owner_block["network_io_disabled"] is True
        ),
    }

    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total

    summary: dict[str, Any] = {
        "base_weight_mutation": 0.0,
        "ilqr_unicycle_terminal_err": ilqr_uni["terminal_error_norm"],
        "ilqr_unicycle_cost_initial": ilqr_uni["initial_cost"],
        "ilqr_unicycle_cost_final": ilqr_uni["final_cost"],
        "ilqr_unicycle_min_Quu_eig": ilqr_uni["min_Quu_eigenvalue"],
        "ilqr_pendulum_terminal_err": ilqr_pend["terminal_error_norm"],
        "ilqr_pendulum_cost_initial": ilqr_pend["initial_cost"],
        "ilqr_pendulum_cost_final": ilqr_pend["final_cost"],
        "ilqr_pendulum_min_Quu_eig": ilqr_pend["min_Quu_eigenvalue"],
        "ilqr_lqr_parity_cost_diff": ilqr_di["exact_lqr_parity"]["cost_abs_diff"],
        "ilqr_reg_recovery_eig": ilqr_reg_test["regularized_min_eig"],
        "slam_manhattan_32p_ate_initial": slam_manh["ate_initial_rmse"],
        "slam_manhattan_32p_ate_final": slam_manh["ate_final_rmse"],
        "slam_manhattan_32p_ate_reduction_pct": slam_manh["ate_reduction_pct"],
        "slam_manhattan_32p_chi2_reduction_pct": slam_manh["chi2_reduction_pct"],
        "slam_manhattan_32p_jacobian_fd_err": slam_manh["analytical_jacobian_max_fd_err"],
        "slam_fig8_28p_ate_reduction_pct": slam_fig8["ate_reduction_pct"],
        "slam_fig8_28p_chi2_reduction_pct": slam_fig8["chi2_reduction_pct"],
        "slam_anchor_origin_err": slam_manh["anchor_origin_err"],
        "mpc_di_satisfaction_rate": mpc_di["constraint_satisfaction_rate"],
        "mpc_di_saturated_steps": mpc_di["saturated_steps"],
        "mpc_di_final_norm": mpc_di["final_state_norm"],
        "mpc_di_max_kkt_res": mpc_di["max_kkt_residual"],
        "mpc_sm_satisfaction_rate": mpc_sm["constraint_satisfaction_rate"],
        "mpc_sm_saturated_steps": mpc_sm["saturated_steps"],
        "mpc_sm_final_norm": mpc_sm["final_state_norm"],
        "mpc_sm_dare_lqr_parity_err": mpc_sm["unconstrained_mpc_vs_dare_lqr_err"],
        "min_snap_waypoint_err": min_snap["max_waypoint_interpolation_err"],
        "min_snap_c0_to_c4_err": min_snap["max_c0_to_c4_continuity_err"],
        "min_snap_c5_to_c6_err": min_snap["max_c5_to_c6_continuity_err"],
        "min_snap_energy_exact": min_snap["snap_energy_exact_integral"],
        "min_jerk_snap_energy_exact": min_snap["min_jerk_snap_energy_exact_integral"],
        "min_snap_reduction_vs_cubic_pct": min_snap["snap_energy_reduction_vs_cubic_pct"],
        "min_snap_reduction_vs_min_jerk_pct": min_snap["snap_energy_reduction_vs_min_jerk_pct"],
        "min_snap_kkt_err": min_snap["kkt_stationarity_err"],
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    payload: dict[str, Any] = {
        "ok": True,
        "verified": all_verified,
        "all_verified": all_verified,
        "mode": "certify_robotics_control_suite",
        "action": "certify_robotics_control_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
    }

    receipt = _seal_receipt(payload)
    out: dict[str, Any] = dict(payload)
    out["payload_sha256"] = receipt["payload_sha256"]
    out["receipt_sha256"] = receipt["receipt_sha256"]
    out["receipt"] = receipt

    if write_cert:
        cert_path = _resolve_safe_cert_path(out_path_raw)
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_text = _strict_dumps(receipt, indent=2, sort_keys=True) + "\n"
        cert_path.write_text(cert_text, encoding="utf-8")
        out["cert_path"] = str(cert_path)
        out["cert_bytes"] = len(cert_text.encode("utf-8"))
        out["cert_file_sha256"] = hashlib.sha256(cert_text.encode("utf-8")).hexdigest()

    return _finalize_result(out)


# ===========================================================================
# Canonical Dispatchers, Tool Entrypoints & CLI
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "solve_ilqr_trajectory": solve_ilqr_trajectory,
    "solve_se2_pose_graph_slam": solve_se2_pose_graph_slam,
    "run_constrained_mpc": run_constrained_mpc,
    "plan_min_snap_trajectory": plan_min_snap_trajectory,
    "certify_robotics_control_suite": solve_certify_robotics_control_suite,
}


_PARAMS_UNSET: Any = object()


def tool_robotics_optimal_control_trajectory_ilqr_slam_oracle(
    mode: str,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Two-argument fail-closed entrypoint `(action_or_mode, params)`."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Argument 'mode'/'action' must be a non-empty string")
        clean_mode = mode.strip()
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {clean_mode!r}; supported actions: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_ACTION",
            )
        if params is _PARAMS_UNSET:
            clean_params: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            clean_params = dict(params)
        else:
            return _fail(
                f"'params' must be a mapping/dict, got {type(params).__name__}",
                mode=clean_mode,
                error_code="INVALID_PARAMS",
            )

        _check_input_tree(clean_params)
        _validate_generic_caps(clean_params)
        return _ACTION_HANDLERS[clean_mode](clean_params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def dispatch_robotics_ilqr_slam_mpc(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_tree(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided")
            chosen_mode = raw_action
        elif raw_action is not None:
            chosen_mode = raw_action
        elif raw_mode is not None:
            chosen_mode = raw_mode
        else:
            return _fail("Missing required string argument 'action' (or 'mode')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'action'")
        if len(chosen_mode) > 128:
            return _fail("Argument 'action' exceeds maximum length (128)")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)", mode=mode)
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}", mode=mode)
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_robotics_optimal_control_trajectory_ilqr_slam_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


dispatch_robotics_optimal_control_trajectory_ilqr_slam_oracle = dispatch_robotics_ilqr_slam_mpc
dispatch = dispatch_robotics_ilqr_slam_mpc
run_robotics_ilqr_slam_mpc = dispatch_robotics_ilqr_slam_mpc


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #111 / Super-Engine #65."""
    return dispatch_robotics_ilqr_slam_mpc(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_robotics_ilqr_slam_mpc({"action": arguments, "params": dict(params)})
    return dispatch_robotics_ilqr_slam_mpc(arguments)


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic certification suite across all 4 engines without writing disk."""
    res = solve_certify_robotics_control_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_robotics_control_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `run`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-37J Tool #111 / Super-Engine #65: Nonlinear Optimal Control (iLQR), "
            "SE(2) Pose-Graph SLAM, Constrained Receding-Horizon MPC & C^4 Minimum-Snap "
            "Trajectory Super-Engine."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "schema", "run", "certify", "verify-receipt"),
        default=None,
        help="Subcommand: demo, schema, run, certify, or verify-receipt.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full certification and seal SHA-256 receipt.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA as strict JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic verification demo.")
    parser.add_argument("--action", "--mode", dest="mode", type=str, default="", help="Oracle action/mode for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--verify-receipt", type=str, default="", help="Verify SHA-256 integrity of a receipt JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_robotics_control_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_robotics_control_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "super_engine_number": receipt["super_engine_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --action/--mode for run command"), indent=2))
            return 1
        res = dispatch_robotics_ilqr_slam_mpc({"action": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37J Tool #111 / Super-Engine #65 iLQR/SLAM/MPC/Min-Snap DEMO] "
                f"iLQR_uni_err={s['ilqr_unicycle_terminal_err']:.2e} "
                f"iLQR_pend_err={s['ilqr_pendulum_terminal_err']:.2e} | "
                f"SLAM32_ATE_red={s['slam_manhattan_32p_ate_reduction_pct']:.2f}% "
                f"SLAM32_chi2_red={s['slam_manhattan_32p_chi2_reduction_pct']:.2f}% | "
                f"MPC_di_norm={s['mpc_di_final_norm']:.2e}(sat={s['mpc_di_saturated_steps']}) "
                f"MPC_sm_norm={s['mpc_sm_final_norm']:.2e}(sat={s['mpc_sm_saturated_steps']}) | "
                f"MinSnap_wp={s['min_snap_waypoint_err']:.1e} C0..4={s['min_snap_c0_to_c4_err']:.1e} "
                f"vsCubic=-{s['min_snap_reduction_vs_cubic_pct']:.2f}% "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "ROBOTICS_ILQR_SLAM_MPC_TOOL_SCHEMA",
    "ROBOTICS_OPTIMAL_CONTROL_TRAJECTORY_ILQR_SLAM_ORACLE_TOOL_SCHEMA",
    "OPENAI_ROBOTICS_ILQR_SLAM_MPC_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "se2_from_pose",
    "se2_to_pose",
    "se2_inv",
    "se2_exp",
    "se2_log",
    "se2_adjoint",
    "se2_left_jacobian",
    "se2_right_jacobian_inv",
    "se2_edge_residual_and_jacobians",
    "solve_dare",
    "solve_box_qp",
    "solve_ilqr_trajectory",
    "solve_se2_pose_graph_slam",
    "run_constrained_mpc",
    "plan_min_snap_trajectory",
    "solve_certify_robotics_control_suite",
    "tool_robotics_optimal_control_trajectory_ilqr_slam_oracle",
    "dispatch_robotics_ilqr_slam_mpc",
    "dispatch_robotics_optimal_control_trajectory_ilqr_slam_oracle",
    "dispatch",
    "run_robotics_ilqr_slam_mpc",
    "run_tool",
    "execute_tool",
    "verify_robotics_control_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
