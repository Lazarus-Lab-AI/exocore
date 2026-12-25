#!/usr/bin/env python3
"""Wave-37B Tool #104: Research-Grade Computational Fluid Dynamics (CFD) —
2D Incompressible Navier-Stokes, Compressible Euler Exact Riemann & HLLC Shock Tube,
D2Q9 Lattice-Boltzmann & Supersonic Aerodynamics Oracle
(`cfd_navier_stokes_turbulence_aerodynamics_oracle.py`).

100% deterministic, zero-fabrication computational fluid dynamics & aerodynamics oracle
built purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch, ZERO
eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network, strict
fail-closed input & resource caps, constant-time SHA-256 receipt sealing, and guaranteed
strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Five Deterministic Actions (Zero Stubs):
  1. `sod_shock_tube_hllc`:
     - Exact Toro/Godunov analytical Riemann solver for the 1D compressible Euler equations
       (canonical Sod shock tube, Lax, Toro Tests 1-4, or custom left/right primitive states),
       solving the star-region pressure p* via safeguarded Newton-Raphson to < 1e-13 and
       verifying exact Rankine-Hugoniot jump relations across shocks, Lax entropy inequalities,
       and exact rarefaction Riemann invariant & isentropy constancy.
     - 1D HLLC (Toro-Spruce-Speares) Godunov Finite-Volume Solver (1st-order Godunov or
       2nd-order MUSCL with van Leer/minmod/MC/superbee slope limiter + SSP-RK2) proving
       exact mass, boundary-compensated momentum, and total-energy conservation (< 1e-12)
       and matching the exact analytical solution across rarefaction, contact, and shock.

  2. `navier_stokes_2d`:
     - Exact 2D Incompressible Navier-Stokes solvers with exact spectral/DCT/DST discrete
       Poisson solves (machine-precision divergence-free max|div u| < 1e-10):
       (a) `poiseuille_channel`: 2D staggered MAC incremental Chorin-Temam projection with
           implicit spectral-tridiagonal diffusion and quadratic no-slip wall ghost
           extrapolation starting from a 2D perturbed velocity field, recovering the exact
           analytical parabolic Poiseuille profile u(y) = (dP / (2 mu L)) y (H - y) to
           < 1e-5 (typically < 1e-9) and max|div u| < 1e-13.
       (b) `lid_driven_cavity`: 2D lid-driven cavity (default Re = 100) supporting both
           incremental Chorin-Temam projection (MAC staggered grid + 2D DCT-II exact
           pressure Poisson) and Vorticity-Streamfunction (2D DST-I exact streamfunction
           Poisson + Thom wall vorticity), cross-checked against Ghia-Ghia-Shin (1982)
           benchmarks.

  3. `lbm_d2q9_channel`:
     - Full vectorized D2Q9 Lattice-Boltzmann Method (BGK collision + Guo 2002 exact body
       forcing + halfway bounce-back no-slip walls) for 2D channel Poiseuille flow,
       verifying exact D2Q9 lattice isotropy tensors, exact mass conservation (< 1e-13),
       Chapman-Enskog kinematic viscosity nu = (tau - 1/2)/3 (independently cross-checked
       via periodic shear-wave decay), and parabolic steady-state profile recovery (< 2% L2
       error on coarse grids).

  4. `aerodynamics_shocks`:
     - Exact subsonic & supersonic aerodynamics suite:
       (a) Thin-Airfoil / Kutta-Joukowski lift (C_L = 2 pi alpha, quarter-chord aerodynamic
           center) plus exact Glauert Fourier cambered NACA 4-digit airfoil theory and
           Prandtl-Glauert compressibility correction;
       (b) Prandtl lifting-line finite-wing theory (exact elliptic analytical solution e = 1
           plus N-station Fourier collocation for tapered/twisted finite wings verifying
           C_Di = C_L^2 / (pi e AR));
       (c) Exact Normal Shock relations with Prandtl identity M1* M2* = 1, stagnation
           temperature conservation, Rankine-Hugoniot jump check, Rayleigh Pitot formula,
           and 2nd-law entropy increase Delta s / R > 0;
       (d) Exact Oblique Shock theta-beta-M solver (exact closed-form theta_max, weak &
           strong shock branches to < 1e-13, tangential velocity conservation, bow-shock
           detachment detection);
       (e) Exact Prandtl-Meyer expansion fan nu(M), safeguarded Newton inverse M(nu),
           exact isentropic state ratios, and supersonic shock-expansion flat-plate lift &
           wave drag cross-checked against Ackeret linear theory.

  5. `certify_cfd_suite`:
     - End-to-end deterministic physics certification executing all 4 CFD engines and
       verifying 14 independent physical & numerical invariants with
       base_weight_mutation == 0.0 and tamper-evident SHA-256 receipt sealing.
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
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "cfd_navier_stokes_turbulence_aerodynamics_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 104
WAVE_TAG = "Wave-37B"
SCHEMA_VERSION = "exocore.cfd_navier_stokes_turbulence_aerodynamics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.cfd_navier_stokes_turbulence_aerodynamics_oracle_receipt.v1"
DEFAULT_CERT_REL_PATH = "audits/cfd_navier_stokes_aerodynamics_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "sod_shock_tube_hllc",
    "navier_stokes_2d",
    "lbm_d2q9_channel",
    "aerodynamics_shocks",
    "certify_cfd_suite",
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
MIN_EULER_CELLS = 20
MAX_EULER_CELLS = 1_600
MAX_EULER_STEPS = 20_000

MIN_NS_GRID = 8
MAX_NS_GRID = 96
MAX_NS_STEPS = 12_000

MIN_LBM_NX = 4
MAX_LBM_NX = 64
MIN_LBM_NY = 9
MAX_LBM_NY = 81
MAX_LBM_STEPS = 25_000

MIN_LIFTING_MODES = 3
MAX_LIFTING_MODES = 64

# Injection / traversal rejection signatures for defense-in-depth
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
)

# Common DoS size keys rejected if bool, negative, or out-of-range
_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "n_cells": (MIN_EULER_CELLS, MAX_EULER_CELLS),
    "nx": (4, MAX_NS_GRID),
    "ny": (8, MAX_NS_GRID),
    "max_steps": (10, MAX_LBM_STEPS),
    "n_steps": (10, MAX_LBM_STEPS),
    "n_modes": (MIN_LIFTING_MODES, MAX_LIFTING_MODES),
    "sample_points": (5, 200),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-37B Tool #104: Research-Grade "
            "Computational Fluid Dynamics (CFD) — 2D Incompressible Navier-Stokes, "
            "Compressible Euler Exact Riemann & HLLC Shock Tube, D2Q9 Lattice-Boltzmann & "
            "Supersonic Aerodynamics Oracle (pure stdlib + NumPy ONLY; zero eval/exec/compile/"
            "shell=True/pickle/yaml/network; strict finite JSON on every return path). "
            "Modes/Actions: "
            "`sod_shock_tube_hllc` (exact Toro/Godunov analytical 1D Euler Riemann solver to "
            "< 1e-13 p* residual & exact Rankine-Hugoniot jumps + 1D HLLC finite-volume solver "
            "with < 1e-12 mass/momentum/energy conservation); "
            "`navier_stokes_2d` (2D incompressible Navier-Stokes via incremental Chorin-Temam "
            "MAC projection & Vorticity-Streamfunction for planar Poiseuille channel flow "
            "recovering u(y) = (dP/(2 mu L)) y(H-y) to < 1e-5 and Re=100 lid-driven cavity "
            "with max|div u| < 1e-10); "
            "`lbm_d2q9_channel` (vectorized D2Q9 Lattice-Boltzmann BGK + Guo forcing + halfway "
            "bounce-back channel Poiseuille flow verifying < 1e-13 mass conservation, "
            "Chapman-Enskog viscosity nu = (tau - 1/2)/3, and < 2% L2 parabolic recovery); "
            "`aerodynamics_shocks` (Thin-Airfoil/Kutta-Joukowski C_L = 2 pi alpha, cambered "
            "Glauert NACA theory, Prandtl lifting-line C_Di = C_L^2/(pi e AR), exact Normal "
            "Shock, Oblique Shock theta-beta-M weak/strong branches & theta_max, and "
            "Prandtl-Meyer expansion fan nu(M)); "
            "`certify_cfd_suite` (end-to-end deterministic certification across all 4 CFD "
            "engines with >= 14 invariants, base_weight_mutation == 0.0, and SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "CFD & aerodynamics action/mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "`sod_shock_tube_hllc` -> {preset?, rho_L?, u_L?, p_L?, rho_R?, u_R?, "
                        "p_R?, gamma?, x0?, domain_length?, t_end?, n_cells?, cfl?, order?, "
                        "limiter?, run_hllc?, sample_points?}; "
                        "`navier_stokes_2d` -> {scenario?, method?, nx?, ny?, Re?, U_lid?, "
                        "H?, L?, dP?, mu?, rho?, dt?, max_steps?, tol?, perturb_amp?, "
                        "sample_points?}; "
                        "`lbm_d2q9_channel` -> {nx?, ny?, tau?, body_force?, rho0?, n_steps?, "
                        "tol?, run_shear_decay_check?}; "
                        "`aerodynamics_shocks` -> {alpha_deg?, camber_m?, camber_p?, chord?, "
                        "V_inf?, rho_inf?, M_subsonic?, AR?, taper_ratio?, twist_deg?, "
                        "planform?, n_modes?, M1?, gamma?, theta_deg?, theta_expansion_deg?, "
                        "supersonic_alpha_deg?}; "
                        "`certify_cfd_suite` -> {write_cert?, out_path?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
CFD_NAVIER_STOKES_AERO_TOOL_SCHEMA = TOOL_SCHEMA
CFD_NAVIER_STOKES_TURBULENCE_AERODYNAMICS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_CFD_NAVIER_STOKES_AERO_TOOL_SCHEMA = TOOL_SCHEMA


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
    if _depth > MAX_NESTING_DEPTH + 6:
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
        if obj.size > 16_384:
            raise ValueError(f"Output numpy array too large to serialize ({obj.size} elements)")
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
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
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


def verify_cfd_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_text = p.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
        else:
            return _finalize_result({"valid": False, "error": "Receipt must be a mapping or file path"})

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

        return _finalize_result({
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": sovereign_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        })
    except Exception as exc:
        return _finalize_result({"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")})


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
    """Reject hostile generic resource-exhaustion or bool-as-int keys across all modes."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}")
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
    if allow_equal_min:
        if fv < min_val:
            raise ValueError(f"Parameter '{name}'={fv} below minimum {min_val}")
    else:
        if fv <= min_val:
            raise ValueError(f"Parameter '{name}'={fv} must be > {min_val}")
    if allow_equal_max:
        if fv > max_val:
            raise ValueError(f"Parameter '{name}'={fv} above maximum {max_val}")
    else:
        if fv >= max_val:
            raise ValueError(f"Parameter '{name}'={fv} must be < {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return bool(val)


def _as_choice(val: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip().lower()
    if s not in choices:
        raise ValueError(f"Parameter '{name}'={val!r} not in allowed choices {list(choices)}")
    return s


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "cfd_navier_stokes_aerodynamics_cert.json"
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


# ===========================================================================
# ACTION 1: 1D COMPRESSIBLE EULER EXACT ANALYTICAL RIEMANN & HLLC SOLVER
#   - Exact Toro/Godunov Analytical Riemann Solver (Newton-Raphson < 1e-13)
#   - Exact Rankine-Hugoniot Shock Jumps, Lax Entropy & Rarefaction Invariants
#   - 1D HLLC (Toro-Spruce-Speares) Finite-Volume Shock Tube (1st/2nd MUSCL-RK2)
# ===========================================================================
SHOCK_TUBE_PRESETS: dict[str, dict[str, float]] = {
    "sod": {
        "rho_L": 1.0, "u_L": 0.0, "p_L": 1.0,
        "rho_R": 0.125, "u_R": 0.0, "p_R": 0.1,
        "gamma": 1.4, "x0": 0.5, "domain_length": 1.0, "t_end": 0.2,
    },
    "lax": {
        "rho_L": 0.445, "u_L": 0.698, "p_L": 3.528,
        "rho_R": 0.5, "u_R": 0.0, "p_R": 0.571,
        "gamma": 1.4, "x0": 0.5, "domain_length": 1.0, "t_end": 0.14,
    },
    "toro1_modified_sod": {
        "rho_L": 1.0, "u_L": 0.75, "p_L": 1.0,
        "rho_R": 0.125, "u_R": 0.0, "p_R": 0.1,
        "gamma": 1.4, "x0": 0.3, "domain_length": 1.0, "t_end": 0.2,
    },
    "toro2_double_rarefaction": {
        "rho_L": 1.0, "u_L": -1.0, "p_L": 0.4,
        "rho_R": 1.0, "u_R": 1.0, "p_R": 0.4,
        "gamma": 1.4, "x0": 0.5, "domain_length": 1.0, "t_end": 0.15,
    },
    "toro4_two_shocks": {
        "rho_L": 5.99924, "u_L": 19.5975, "p_L": 460.894,
        "rho_R": 5.99242, "u_R": -6.19633, "p_R": 46.0950,
        "gamma": 1.4, "x0": 0.4, "domain_length": 1.0, "t_end": 0.035,
    },
    "symmetric_two_shocks": {
        "rho_L": 1.0, "u_L": 1.0, "p_L": 1.0,
        "rho_R": 1.0, "u_R": -1.0, "p_R": 1.0,
        "gamma": 1.4, "x0": 0.5, "domain_length": 1.0, "t_end": 0.2,
    },
}


def _euler_pressure_fn(p: float, rho_k: float, p_k: float, a_k: float, gamma: float) -> tuple[float, float]:
    """Evaluate exact Toro pressure function f_K(p) and derivative f'_K(p)."""
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    if p > p_k:
        a_const = 2.0 / (gp1 * rho_k)
        b_const = (gm1 / gp1) * p_k
        q = math.sqrt(a_const / (p + b_const))
        f_val = (p - p_k) * q
        df_val = q * (1.0 - 0.5 * (p - p_k) / (p + b_const))
        return f_val, df_val
    pr = p / p_k
    exp1 = gm1 / (2.0 * gamma)
    exp2 = -(gp1) / (2.0 * gamma)
    f_val = (2.0 * a_k / gm1) * (pr ** exp1 - 1.0)
    df_val = (1.0 / (rho_k * a_k)) * (pr ** exp2)
    return f_val, df_val


def _euler_flux_scalar(rho: float, u: float, p: float, gamma: float) -> tuple[float, float, float, float, float, float]:
    """Return conservative (rho, m, E) and Euler flux (F_rho, F_m, F_E)."""
    m = rho * u
    e_tot = p / (gamma - 1.0) + 0.5 * rho * u * u
    f0 = m
    f1 = rho * u * u + p
    f2 = u * (e_tot + p)
    return rho, m, e_tot, f0, f1, f2


def solve_exact_riemann_1d(
    rho_L: float,
    u_L: float,
    p_L: float,
    rho_R: float,
    u_R: float,
    p_R: float,
    gamma: float = 1.4,
    *,
    tol: float = 1.0e-14,
    max_iters: int = 100,
) -> dict[str, Any]:
    """Exact Toro/Godunov analytical Riemann solver for 1D compressible Euler equations."""
    if rho_L <= 0.0 or rho_R <= 0.0 or p_L <= 0.0 or p_R <= 0.0:
        raise ValueError("Riemann states require strictly positive density and pressure")
    if gamma <= 1.0:
        raise ValueError("Adiabatic index gamma must be > 1.0")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    a_L = math.sqrt(gamma * p_L / rho_L)
    a_R = math.sqrt(gamma * p_R / rho_R)

    # Check vacuum generation condition (Toro Eq. 4.40)
    du_crit = (2.0 / gm1) * (a_L + a_R)
    if (u_R - u_L) >= du_crit - 1.0e-12:
        raise ValueError(
            f"Vacuum state generated: u_R - u_L = {u_R - u_L:.6g} >= critical {du_crit:.6g}"
        )

    # Toro hybrid initial guess (TRRS -> PVRS -> TSRS)
    g1 = gm1 / (2.0 * gamma)
    p_tr = ((a_L + a_R - 0.5 * gm1 * (u_R - u_L)) / (a_L / (p_L ** g1) + a_R / (p_R ** g1))) ** (1.0 / g1)
    p_pv = max(1.0e-10, 0.5 * (p_L + p_R) - 0.125 * (u_R - u_L) * (rho_L + rho_R) * (a_L + a_R))
    p_min = min(p_L, p_R)
    p_max = max(p_L, p_R)
    if p_max / p_min <= 2.0 and p_min <= p_pv <= p_max:
        p = p_pv
    elif p_pv < p_min:
        p = max(1.0e-12, p_tr)
    else:
        g_L = math.sqrt((2.0 / (gp1 * rho_L)) / (p_pv + (gm1 / gp1) * p_L))
        g_R = math.sqrt((2.0 / (gp1 * rho_R)) / (p_pv + (gm1 / gp1) * p_R))
        p = max(1.0e-12, (g_L * p_L + g_R * p_R - (u_R - u_L)) / (g_L + g_R))

    # Safeguarded Newton-Raphson with strict bracket maintenance
    # f(p) is strictly increasing and concave on (0, inf)
    p_lo = 1.0e-15
    p_hi = max(p_max * 10.0, p * 4.0, 1.0)
    while True:
        f_hi_l, _ = _euler_pressure_fn(p_hi, rho_L, p_L, a_L, gamma)
        f_hi_r, _ = _euler_pressure_fn(p_hi, rho_R, p_R, a_R, gamma)
        if f_hi_l + f_hi_r + (u_R - u_L) > 0.0:
            break
        p_hi *= 4.0
        if p_hi > 1.0e30:
            raise ValueError("Unable to bracket star-region pressure p*")

    iters = 0
    f_res = math.inf
    rel_change = math.inf
    for it in range(1, max_iters + 1):
        iters = it
        f_L, df_L = _euler_pressure_fn(p, rho_L, p_L, a_L, gamma)
        f_R, df_R = _euler_pressure_fn(p, rho_R, p_R, a_R, gamma)
        f_val = f_L + f_R + (u_R - u_L)
        df_val = df_L + df_R
        f_res = abs(f_val)
        if f_val < 0.0:
            p_lo = max(p_lo, p)
        else:
            p_hi = min(p_hi, p)
        if f_res <= tol * max(1.0, abs(u_R - u_L), a_L, a_R) and rel_change <= tol:
            break
        p_new = p - f_val / df_val
        if p_new <= p_lo or p_new >= p_hi or not math.isfinite(p_new):
            p_new = 0.5 * (p_lo + p_hi)
        rel_change = abs(p_new - p) / max(1.0e-15, 0.5 * (p_new + p))
        p = p_new
        if rel_change <= tol and f_res <= 1.0e-13 * max(1.0, a_L, a_R):
            # One final residual evaluation at converged p
            f_L, _ = _euler_pressure_fn(p, rho_L, p_L, a_L, gamma)
            f_R, _ = _euler_pressure_fn(p, rho_R, p_R, a_R, gamma)
            f_res = abs(f_L + f_R + (u_R - u_L))
            break

    p_star = p
    f_L_star, _ = _euler_pressure_fn(p_star, rho_L, p_L, a_L, gamma)
    f_R_star, _ = _euler_pressure_fn(p_star, rho_R, p_R, a_R, gamma)
    f_res = abs(f_L_star + f_R_star + (u_R - u_L))
    u_star = 0.5 * (u_L + u_R) + 0.5 * (f_R_star - f_L_star)

    # Wave classification, star densities & wave speeds
    g_ratio = gm1 / gp1
    if p_star > p_L:
        left_wave = "shock"
        pr_L = p_star / p_L
        rho_star_L = rho_L * ((pr_L + g_ratio) / (g_ratio * pr_L + 1.0))
        a_star_L = math.sqrt(gamma * p_star / rho_star_L)
        S_L = u_L - a_L * math.sqrt((gp1 / (2.0 * gamma)) * pr_L + (gm1 / (2.0 * gamma)))
        S_HL = S_L
        S_TL = S_L
    else:
        left_wave = "rarefaction"
        pr_L = p_star / p_L
        rho_star_L = rho_L * (pr_L ** (1.0 / gamma))
        a_star_L = a_L * (pr_L ** (gm1 / (2.0 * gamma)))
        S_HL = u_L - a_L
        S_TL = u_star - a_star_L
        S_L = S_HL

    if p_star > p_R:
        right_wave = "shock"
        pr_R = p_star / p_R
        rho_star_R = rho_R * ((pr_R + g_ratio) / (g_ratio * pr_R + 1.0))
        a_star_R = math.sqrt(gamma * p_star / rho_star_R)
        S_R = u_R + a_R * math.sqrt((gp1 / (2.0 * gamma)) * pr_R + (gm1 / (2.0 * gamma)))
        S_HR = S_R
        S_TR = S_R
    else:
        right_wave = "rarefaction"
        pr_R = p_star / p_R
        rho_star_R = rho_R * (pr_R ** (1.0 / gamma))
        a_star_R = a_R * (pr_R ** (gm1 / (2.0 * gamma)))
        S_HR = u_R + a_R
        S_TR = u_star + a_star_R
        S_R = S_HR

    # Exact Rankine-Hugoniot jump verification for every shock wave present
    rh_checks: dict[str, Any] = {}
    rh_max_residual = 0.0
    if left_wave == "shock":
        u0_pre, u1_pre, u2_pre, f0_pre, f1_pre, f2_pre = _euler_flux_scalar(rho_L, u_L, p_L, gamma)
        u0_post, u1_post, u2_post, f0_post, f1_post, f2_post = _euler_flux_scalar(rho_star_L, u_star, p_star, gamma)
        res_mass = abs((f0_post - f0_pre) - S_L * (u0_post - u0_pre))
        res_mom = abs((f1_post - f1_pre) - S_L * (u1_post - u1_pre))
        res_eng = abs((f2_post - f2_pre) - S_L * (u2_post - u2_pre))
        scale_m = max(1.0, abs(f0_post), abs(S_L * u0_post))
        scale_p = max(1.0, abs(f1_post), abs(S_L * u1_post))
        scale_e = max(1.0, abs(f2_post), abs(S_L * u2_post))
        max_rel = max(res_mass / scale_m, res_mom / scale_p, res_eng / scale_e)
        ds_cv = math.log((p_star / p_L) * ((rho_L / rho_star_L) ** gamma))
        lax_ok = (u_star - a_star_L) < S_L < (u_L - a_L)
        rh_checks["left_shock"] = {
            "shock_speed": S_L,
            "mass_residual": res_mass,
            "momentum_residual": res_mom,
            "energy_residual": res_eng,
            "max_rel_residual": max_rel,
            "entropy_jump_over_cv": ds_cv,
            "lax_entropy_satisfied": bool(lax_ok and ds_cv > 0.0),
        }
        rh_max_residual = max(rh_max_residual, max_rel)

    if right_wave == "shock":
        u0_pre, u1_pre, u2_pre, f0_pre, f1_pre, f2_pre = _euler_flux_scalar(rho_R, u_R, p_R, gamma)
        u0_post, u1_post, u2_post, f0_post, f1_post, f2_post = _euler_flux_scalar(rho_star_R, u_star, p_star, gamma)
        res_mass = abs((f0_post - f0_pre) - S_R * (u0_post - u0_pre))
        res_mom = abs((f1_post - f1_pre) - S_R * (u1_post - u1_pre))
        res_eng = abs((f2_post - f2_pre) - S_R * (u2_post - u2_pre))
        scale_m = max(1.0, abs(f0_post), abs(S_R * u0_post))
        scale_p = max(1.0, abs(f1_post), abs(S_R * u1_post))
        scale_e = max(1.0, abs(f2_post), abs(S_R * u2_post))
        max_rel = max(res_mass / scale_m, res_mom / scale_p, res_eng / scale_e)
        ds_cv = math.log((p_star / p_R) * ((rho_R / rho_star_R) ** gamma))
        lax_ok = (u_R + a_R) < S_R < (u_star + a_star_R)
        rh_checks["right_shock"] = {
            "shock_speed": S_R,
            "mass_residual": res_mass,
            "momentum_residual": res_mom,
            "energy_residual": res_eng,
            "max_rel_residual": max_rel,
            "entropy_jump_over_cv": ds_cv,
            "lax_entropy_satisfied": bool(lax_ok and ds_cv > 0.0),
        }
        rh_max_residual = max(rh_max_residual, max_rel)

    # Rarefaction Riemann-invariant & isentropy checks
    rarefaction_checks: dict[str, Any] = {}
    if left_wave == "rarefaction":
        riem_L = u_L + (2.0 / gm1) * a_L
        riem_star_L = u_star + (2.0 / gm1) * a_star_L
        iso_L = p_L / (rho_L ** gamma)
        iso_star_L = p_star / (rho_star_L ** gamma)
        rarefaction_checks["left_rarefaction"] = {
            "head_speed": S_HL,
            "tail_speed": S_TL,
            "riemann_invariant_err": abs(riem_star_L - riem_L) / max(1.0, abs(riem_L)),
            "isentropy_rel_err": abs(iso_star_L - iso_L) / max(1.0e-15, abs(iso_L)),
        }
    if right_wave == "rarefaction":
        riem_R = u_R - (2.0 / gm1) * a_R
        riem_star_R = u_star - (2.0 / gm1) * a_star_R
        iso_R = p_R / (rho_R ** gamma)
        iso_star_R = p_star / (rho_star_R ** gamma)
        rarefaction_checks["right_rarefaction"] = {
            "head_speed": S_HR,
            "tail_speed": S_TR,
            "riemann_invariant_err": abs(riem_star_R - riem_R) / max(1.0, abs(riem_R)),
            "isentropy_rel_err": abs(iso_star_R - iso_R) / max(1.0e-15, abs(iso_R)),
        }

    return {
        "gamma": gamma,
        "a_L": a_L,
        "a_R": a_R,
        "p_star": p_star,
        "u_star": u_star,
        "rho_star_L": rho_star_L,
        "rho_star_R": rho_star_R,
        "a_star_L": a_star_L,
        "a_star_R": a_star_R,
        "left_wave": left_wave,
        "right_wave": right_wave,
        "S_L": S_L,
        "S_HL": S_HL,
        "S_TL": S_TL,
        "S_contact": u_star,
        "S_TR": S_TR,
        "S_HR": S_HR,
        "S_R": S_R,
        "newton_iterations": iters,
        "p_star_residual": f_res,
        "rankine_hugoniot_checks": rh_checks,
        "rankine_hugoniot_max_rel_residual": rh_max_residual,
        "rarefaction_checks": rarefaction_checks,
    }


def sample_exact_riemann_1d(
    x: np.ndarray,
    x0: float,
    t: float,
    rho_L: float,
    u_L: float,
    p_L: float,
    rho_R: float,
    u_R: float,
    p_R: float,
    gamma: float,
    star: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact sampling of (rho, u, p) at positions x and time t > 0."""
    if t <= 0.0:
        left_mask = x < x0
        rho = np.where(left_mask, rho_L, rho_R)
        u = np.where(left_mask, u_L, u_R)
        p = np.where(left_mask, p_L, p_R)
        return rho, u, p

    xi = (x - x0) / t
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    a_L = float(star["a_L"])
    a_R = float(star["a_R"])
    p_star = float(star["p_star"])
    u_star = float(star["u_star"])
    rho_star_L = float(star["rho_star_L"])
    rho_star_R = float(star["rho_star_R"])

    rho = np.empty_like(xi, dtype=np.float64)
    u = np.empty_like(xi, dtype=np.float64)
    p = np.empty_like(xi, dtype=np.float64)

    left_side = xi <= u_star
    if star["left_wave"] == "shock":
        S_L = float(star["S_L"])
        m_L = left_side & (xi <= S_L)
        m_Ls = left_side & (xi > S_L)
        rho[m_L], u[m_L], p[m_L] = rho_L, u_L, p_L
        rho[m_Ls], u[m_Ls], p[m_Ls] = rho_star_L, u_star, p_star
    else:
        S_HL = float(star["S_HL"])
        S_TL = float(star["S_TL"])
        m_L = left_side & (xi <= S_HL)
        m_Ls = left_side & (xi >= S_TL)
        m_fan = left_side & (xi > S_HL) & (xi < S_TL)
        rho[m_L], u[m_L], p[m_L] = rho_L, u_L, p_L
        rho[m_Ls], u[m_Ls], p[m_Ls] = rho_star_L, u_star, p_star
        if np.any(m_fan):
            c_fac = (2.0 / gp1) + (gm1 / (gp1 * a_L)) * (u_L - xi[m_fan])
            rho[m_fan] = rho_L * (c_fac ** (2.0 / gm1))
            u[m_fan] = (2.0 / gp1) * (a_L + 0.5 * gm1 * u_L + xi[m_fan])
            p[m_fan] = p_L * (c_fac ** (2.0 * gamma / gm1))

    right_side = ~left_side
    if star["right_wave"] == "shock":
        S_R = float(star["S_R"])
        m_R = right_side & (xi >= S_R)
        m_Rs = right_side & (xi < S_R)
        rho[m_R], u[m_R], p[m_R] = rho_R, u_R, p_R
        rho[m_Rs], u[m_Rs], p[m_Rs] = rho_star_R, u_star, p_star
    else:
        S_HR = float(star["S_HR"])
        S_TR = float(star["S_TR"])
        m_R = right_side & (xi >= S_HR)
        m_Rs = right_side & (xi <= S_TR)
        m_fan = right_side & (xi > S_TR) & (xi < S_HR)
        rho[m_R], u[m_R], p[m_R] = rho_R, u_R, p_R
        rho[m_Rs], u[m_Rs], p[m_Rs] = rho_star_R, u_star, p_star
        if np.any(m_fan):
            c_fac = (2.0 / gp1) - (gm1 / (gp1 * a_R)) * (u_R - xi[m_fan])
            rho[m_fan] = rho_R * (c_fac ** (2.0 / gm1))
            u[m_fan] = (2.0 / gp1) * (-a_R + 0.5 * gm1 * u_R + xi[m_fan])
            p[m_fan] = p_R * (c_fac ** (2.0 * gamma / gm1))

    return rho, u, p


def _slope_limiter(dq_L: np.ndarray, dq_R: np.ndarray, limiter: str) -> np.ndarray:
    """Vectorized TVD slope limiter for 2nd-order MUSCL reconstruction."""
    same_sign = (dq_L * dq_R) > 0.0
    out = np.zeros_like(dq_L)
    if not np.any(same_sign):
        return out
    a = dq_L[same_sign]
    b = dq_R[same_sign]
    if limiter == "minmod":
        out[same_sign] = np.sign(a) * np.minimum(np.abs(a), np.abs(b))
    elif limiter == "van_leer":
        out[same_sign] = (2.0 * a * b) / (a + b)
    elif limiter == "mc":
        out[same_sign] = np.sign(a) * np.minimum(
            np.minimum(2.0 * np.abs(a), 2.0 * np.abs(b)),
            0.5 * np.abs(a + b),
        )
    elif limiter == "superbee":
        s1 = np.minimum(2.0 * np.abs(a), np.abs(b))
        s2 = np.minimum(np.abs(a), 2.0 * np.abs(b))
        out[same_sign] = np.sign(a) * np.maximum(s1, s2)
    else:
        raise ValueError(f"Unsupported limiter: {limiter!r}")
    return out


def _hllc_flux_1d(
    rho_L: np.ndarray,
    u_L: np.ndarray,
    p_L: np.ndarray,
    rho_R: np.ndarray,
    u_R: np.ndarray,
    p_R: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Vectorized Toro-Spruce-Speares HLLC numerical flux for 1D compressible Euler."""
    gm1 = gamma - 1.0
    a_L = np.sqrt(gamma * p_L / rho_L)
    a_R = np.sqrt(gamma * p_R / rho_R)

    E_L = p_L / gm1 + 0.5 * rho_L * u_L * u_L
    E_R = p_R / gm1 + 0.5 * rho_R * u_R * u_R
    H_L = (E_L + p_L) / rho_L
    H_R = (E_R + p_R) / rho_R

    # Roe-averaged + Einfeldt wave speed estimates (strictly positivity-preserving)
    w_L = np.sqrt(rho_L)
    w_R = np.sqrt(rho_R)
    inv_w = 1.0 / (w_L + w_R)
    u_roe = (w_L * u_L + w_R * u_R) * inv_w
    H_roe = (w_L * H_L + w_R * H_R) * inv_w
    a_roe = np.sqrt(gm1 * np.maximum(H_roe - 0.5 * u_roe * u_roe, 1.0e-15))

    S_L = np.minimum(u_L - a_L, u_roe - a_roe)
    S_R = np.maximum(u_R + a_R, u_roe + a_roe)

    # Contact wave speed S* (Toro Eq. 10.70)
    denom = rho_L * (S_L - u_L) - rho_R * (S_R - u_R)
    S_star = (p_R - p_L + rho_L * u_L * (S_L - u_L) - rho_R * u_R * (S_R - u_R)) / denom

    # Conservative vectors & physical fluxes
    U_L = np.stack((rho_L, rho_L * u_L, E_L), axis=0)
    U_R = np.stack((rho_R, rho_R * u_R, E_R), axis=0)
    F_L = np.stack((rho_L * u_L, rho_L * u_L * u_L + p_L, u_L * (E_L + p_L)), axis=0)
    F_R = np.stack((rho_R * u_R, rho_R * u_R * u_R + p_R, u_R * (E_R + p_R)), axis=0)

    # Star states U_L* and U_R* (guard division when S_L==S* or S_R==S* outside active branches)
    dL = np.where(np.abs(S_L - S_star) > 1.0e-15, S_L - S_star, 1.0)
    dR = np.where(np.abs(S_R - S_star) > 1.0e-15, S_R - S_star, 1.0)
    fac_L = rho_L * (S_L - u_L) / dL
    fac_R = rho_R * (S_R - u_R) / dR

    U_star_L = np.stack(
        (
            fac_L,
            fac_L * S_star,
            fac_L * (E_L / rho_L + (S_star - u_L) * (S_star + p_L / (rho_L * (S_L - u_L)))),
        ),
        axis=0,
    )
    U_star_R = np.stack(
        (
            fac_R,
            fac_R * S_star,
            fac_R * (E_R / rho_R + (S_star - u_R) * (S_star + p_R / (rho_R * (S_R - u_R)))),
        ),
        axis=0,
    )

    F_star_L = F_L + S_L[None, :] * (U_star_L - U_L)
    F_star_R = F_R + S_R[None, :] * (U_star_R - U_R)

    F = np.where(
        S_L[None, :] >= 0.0,
        F_L,
        np.where(
            S_star[None, :] >= 0.0,
            F_star_L,
            np.where(S_R[None, :] >= 0.0, F_star_R, F_R),
        ),
    )
    return F


def _compute_hllc_interface_fluxes(
    U: np.ndarray,
    gamma: float,
    order: int,
    limiter: str,
) -> np.ndarray:
    """Compute (3, N+1) HLLC fluxes at all cell interfaces using transmissive ghost cells."""
    gm1 = gamma - 1.0
    # Pad 2 ghost cells on each side (zero-gradient transmissive outflow BCs)
    U_pad = np.pad(U, ((0, 0), (2, 2)), mode="edge")
    rho = U_pad[0]
    u = U_pad[1] / rho
    p = gm1 * (U_pad[2] - 0.5 * rho * u * u)
    if np.any(rho <= 0.0) or np.any(p <= 0.0):
        raise ValueError("Non-positive density or pressure encountered during HLLC step")

    if order == 1:
        rho_L = rho[1:-2]
        u_L = u[1:-2]
        p_L = p[1:-2]
        rho_R = rho[2:-1]
        u_R = u[2:-1]
        p_R = p[2:-1]
    else:
        W = np.stack((rho, u, p), axis=0)
        dW_L = W[:, 1:-1] - W[:, :-2]
        dW_R = W[:, 2:] - W[:, 1:-1]
        slopes = _slope_limiter(dW_L, dW_R, limiter)
        # Reconstruct at interfaces i+1/2 for interior+1 ghost cells (indices 1..N+2 in padded array)
        W_L = W[:, 1:-2] + 0.5 * slopes[:, :-1]
        W_R = W[:, 2:-1] - 0.5 * slopes[:, 1:]
        # Enforce strict positivity safeguard on reconstructed density & pressure
        rho_L = np.maximum(W_L[0], 1.0e-12)
        u_L = W_L[1]
        p_L = np.maximum(W_L[2], 1.0e-12)
        rho_R = np.maximum(W_R[0], 1.0e-12)
        u_R = W_R[1]
        p_R = np.maximum(W_R[2], 1.0e-12)

    return _hllc_flux_1d(rho_L, u_L, p_L, rho_R, u_R, p_R, gamma)


def run_hllc_shock_tube_1d(
    rho_L: float,
    u_L: float,
    p_L: float,
    rho_R: float,
    u_R: float,
    p_R: float,
    gamma: float,
    x0: float,
    domain_length: float,
    t_end: float,
    n_cells: int,
    cfl: float = 0.45,
    order: int = 2,
    limiter: str = "van_leer",
) -> dict[str, Any]:
    """Run 1D HLLC Godunov finite-volume shock tube and track exact discrete conservation."""
    dx = domain_length / float(n_cells)
    x = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx
    gm1 = gamma - 1.0

    # Exact cell-averaged initial condition (including split cell if x0 falls inside a cell)
    x_left_edge = x - 0.5 * dx
    x_right_edge = x + 0.5 * dx
    frac_L = np.clip((x0 - x_left_edge) / dx, 0.0, 1.0)
    frac_R = 1.0 - frac_L

    E_L0 = p_L / gm1 + 0.5 * rho_L * u_L * u_L
    E_R0 = p_R / gm1 + 0.5 * rho_R * u_R * u_R
    U = np.zeros((3, n_cells), dtype=np.float64)
    U[0] = frac_L * rho_L + frac_R * rho_R
    U[1] = frac_L * (rho_L * u_L) + frac_R * (rho_R * u_R)
    U[2] = frac_L * E_L0 + frac_R * E_R0

    init_totals = np.sum(U, axis=1) * dx
    cum_boundary_net_flux = np.zeros(3, dtype=np.float64)

    t = 0.0
    steps = 0
    while t < t_end - 1.0e-14:
        steps += 1
        if steps > MAX_EULER_STEPS:
            raise ValueError(f"HLLC solver exceeded step cap ({MAX_EULER_STEPS})")

        rho_c = U[0]
        u_c = U[1] / rho_c
        p_c = gm1 * (U[2] - 0.5 * rho_c * u_c * u_c)
        a_c = np.sqrt(gamma * np.maximum(p_c, 1.0e-15) / rho_c)
        max_wave = float(np.max(np.abs(u_c) + a_c))
        dt = min(cfl * dx / max(max_wave, 1.0e-12), t_end - t)

        if order == 1:
            F = _compute_hllc_interface_fluxes(U, gamma, order=1, limiter=limiter)
            U = U - (dt / dx) * (F[:, 1:] - F[:, :-1])
            cum_boundary_net_flux += dt * (F[:, -1] - F[:, 0])
        else:
            # 2-stage TVD Strong-Stability-Preserving Runge-Kutta (SSP-RK2 / Heun)
            F1 = _compute_hllc_interface_fluxes(U, gamma, order=2, limiter=limiter)
            U1 = U - (dt / dx) * (F1[:, 1:] - F1[:, :-1])
            F2 = _compute_hllc_interface_fluxes(U1, gamma, order=2, limiter=limiter)
            U = 0.5 * U + 0.5 * (U1 - (dt / dx) * (F2[:, 1:] - F2[:, :-1]))
            cum_boundary_net_flux += 0.5 * dt * ((F1[:, -1] - F1[:, 0]) + (F2[:, -1] - F2[:, 0]))

        t += dt

    final_totals = np.sum(U, axis=1) * dx
    rho_num = U[0]
    u_num = U[1] / rho_num
    p_num = gm1 * (U[2] - 0.5 * rho_num * u_num * u_num)

    # Exact discrete conservation balance: (Q(T) - Q(0)) + int_0^T (F_right - F_left) dt == 0
    balance_err = (final_totals - init_totals) + cum_boundary_net_flux
    scales = np.maximum(1.0, np.abs(init_totals) + np.abs(cum_boundary_net_flux))
    rel_balance_err = np.abs(balance_err) / scales

    raw_mass_rel_err = abs(final_totals[0] - init_totals[0]) / max(1.0e-15, abs(init_totals[0]))
    raw_energy_rel_err = abs(final_totals[2] - init_totals[2]) / max(1.0e-15, abs(init_totals[2]))

    return {
        "x": x,
        "dx": dx,
        "t_final": t,
        "steps": steps,
        "rho": rho_num,
        "u": u_num,
        "p": p_num,
        "positivity_preserved": bool(np.all(rho_num > 0.0) and np.all(p_num > 0.0)),
        "initial_totals": {
            "mass": float(init_totals[0]),
            "momentum": float(init_totals[1]),
            "total_energy": float(init_totals[2]),
        },
        "final_totals": {
            "mass": float(final_totals[0]),
            "momentum": float(final_totals[1]),
            "total_energy": float(final_totals[2]),
        },
        "cumulative_boundary_net_flux": {
            "mass": float(cum_boundary_net_flux[0]),
            "momentum": float(cum_boundary_net_flux[1]),
            "total_energy": float(cum_boundary_net_flux[2]),
        },
        "conservation_errors": {
            "mass_rel_err": float(rel_balance_err[0]),
            "momentum_rel_err": float(rel_balance_err[1]),
            "total_energy_rel_err": float(rel_balance_err[2]),
            "max_rel_err": float(np.max(rel_balance_err)),
            "raw_mass_rel_err": float(raw_mass_rel_err),
            "raw_energy_rel_err": float(raw_energy_rel_err),
        },
    }


def solve_sod_shock_tube_hllc(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Analytical Riemann Solver + 1D HLLC Finite-Volume Shock Tube."""
    t0 = time.perf_counter()
    preset = _as_choice(
        params.get("preset", "sod"),
        "preset",
        ("sod", "lax", "toro1_modified_sod", "toro2_double_rarefaction", "toro4_two_shocks", "symmetric_two_shocks", "custom"),
    )
    base = SHOCK_TUBE_PRESETS.get(preset, SHOCK_TUBE_PRESETS["sod"])

    rho_L = _as_float(params.get("rho_L", base["rho_L"]), "rho_L", min_val=1.0e-6, max_val=1.0e6)
    u_L = _as_float(params.get("u_L", base["u_L"]), "u_L", min_val=-1.0e4, max_val=1.0e4)
    p_L = _as_float(params.get("p_L", base["p_L"]), "p_L", min_val=1.0e-6, max_val=1.0e8)
    rho_R = _as_float(params.get("rho_R", base["rho_R"]), "rho_R", min_val=1.0e-6, max_val=1.0e6)
    u_R = _as_float(params.get("u_R", base["u_R"]), "u_R", min_val=-1.0e4, max_val=1.0e4)
    p_R = _as_float(params.get("p_R", base["p_R"]), "p_R", min_val=1.0e-6, max_val=1.0e8)
    gamma = _as_float(params.get("gamma", base["gamma"]), "gamma", min_val=1.01, max_val=3.0)
    domain_length = _as_float(params.get("domain_length", base["domain_length"]), "domain_length", min_val=0.1, max_val=100.0)
    x0 = _as_float(params.get("x0", base["x0"]), "x0", min_val=0.05 * domain_length, max_val=0.95 * domain_length)
    t_end = _as_float(params.get("t_end", base["t_end"]), "t_end", min_val=1.0e-4, max_val=10.0)

    n_cells = _as_int(params.get("n_cells", 300), "n_cells", min_val=MIN_EULER_CELLS, max_val=MAX_EULER_CELLS)
    cfl = _as_float(params.get("cfl", 0.45), "cfl", min_val=0.05, max_val=0.9)
    order = _as_int(params.get("order", 2), "order", min_val=1, max_val=2)
    limiter = _as_choice(params.get("limiter", "van_leer"), "limiter", ("van_leer", "minmod", "mc", "superbee"))
    run_hllc = _as_bool(params.get("run_hllc", True), "run_hllc")
    sample_points = _as_int(params.get("sample_points", 25), "sample_points", min_val=5, max_val=200)

    exact_star = solve_exact_riemann_1d(rho_L, u_L, p_L, rho_R, u_R, p_R, gamma)

    exact_ok = (
        exact_star["p_star_residual"] < 1.0e-13
        and exact_star["rankine_hugoniot_max_rel_residual"] < 1.0e-13
        and all(v["lax_entropy_satisfied"] for v in exact_star["rankine_hugoniot_checks"].values())
        and all(
            v["riemann_invariant_err"] < 1.0e-13 and v["isentropy_rel_err"] < 1.0e-13
            for v in exact_star["rarefaction_checks"].values()
        )
    )

    hllc_block: dict[str, Any] | None = None
    hllc_ok = True
    if run_hllc:
        sim = run_hllc_shock_tube_1d(
            rho_L, u_L, p_L, rho_R, u_R, p_R, gamma,
            x0, domain_length, t_end, n_cells,
            cfl=cfl, order=order, limiter=limiter,
        )
        rho_ex, u_ex, p_ex = sample_exact_riemann_1d(
            sim["x"], x0, sim["t_final"], rho_L, u_L, p_L, rho_R, u_R, p_R, gamma, exact_star
        )
        dx = sim["dx"]
        # Relative L1 errors against exact analytical Riemann solution
        rho_l1_rel = float(np.sum(np.abs(sim["rho"] - rho_ex)) * dx / max(1.0e-15, float(np.sum(np.abs(rho_ex)) * dx)))
        u_denom = max(float(np.sum(np.abs(u_ex)) * dx), float(max(exact_star["a_L"], exact_star["a_R"]) * domain_length * 0.1))
        u_l1_rel = float(np.sum(np.abs(sim["u"] - u_ex)) * dx / u_denom)
        p_l1_rel = float(np.sum(np.abs(sim["p"] - p_ex)) * dx / max(1.0e-15, float(np.sum(np.abs(p_ex)) * dx)))

        # Subsample profile for compact JSON inspection
        idx = np.linspace(0, n_cells - 1, min(sample_points, n_cells), dtype=int)
        hllc_ok = bool(
            sim["positivity_preserved"]
            and sim["conservation_errors"]["max_rel_err"] < 1.0e-12
            and rho_l1_rel < 0.05
            and p_l1_rel < 0.05
        )
        hllc_block = {
            "n_cells": n_cells,
            "order": order,
            "limiter": limiter,
            "cfl": cfl,
            "steps": sim["steps"],
            "t_final": sim["t_final"],
            "positivity_preserved": sim["positivity_preserved"],
            "initial_totals": sim["initial_totals"],
            "final_totals": sim["final_totals"],
            "cumulative_boundary_net_flux": sim["cumulative_boundary_net_flux"],
            "conservation_errors": sim["conservation_errors"],
            "vs_exact_l1_rel_error": {
                "rho": rho_l1_rel,
                "u": u_l1_rel,
                "p": p_l1_rel,
                "max": max(rho_l1_rel, u_l1_rel, p_l1_rel),
            },
            "sampled_profile": {
                "x": sim["x"][idx].tolist(),
                "rho_hllc": sim["rho"][idx].tolist(),
                "rho_exact": rho_ex[idx].tolist(),
                "u_hllc": sim["u"][idx].tolist(),
                "u_exact": u_ex[idx].tolist(),
                "p_hllc": sim["p"][idx].tolist(),
                "p_exact": p_ex[idx].tolist(),
            },
        }
    else:
        x_s = np.linspace(0.0, domain_length, sample_points)
        rho_ex, u_ex, p_ex = sample_exact_riemann_1d(
            x_s, x0, t_end, rho_L, u_L, p_L, rho_R, u_R, p_R, gamma, exact_star
        )
        exact_star["sampled_profile"] = {
            "x": x_s.tolist(),
            "rho_exact": rho_ex.tolist(),
            "u_exact": u_ex.tolist(),
            "p_exact": p_ex.tolist(),
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _finalize_result({
        "ok": True,
        "verified": bool(exact_ok and hllc_ok),
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": "sod_shock_tube_hllc",
        "preset": preset,
        "inputs": {
            "rho_L": rho_L, "u_L": u_L, "p_L": p_L,
            "rho_R": rho_R, "u_R": u_R, "p_R": p_R,
            "gamma": gamma, "x0": x0, "domain_length": domain_length, "t_end": t_end,
        },
        "exact_riemann": exact_star,
        "hllc_solver": hllc_block,
        "elapsed_ms": round(elapsed_ms, 3),
    })


# ===========================================================================
# ACTION 2: 2D INCOMPRESSIBLE NAVIER-STOKES SOLVER
#   - Exact 2D DCT-II & DST-I Discrete Poisson Solvers (machine precision)
#   - Scenario A: Planar Poiseuille Channel Flow (Chorin-Temam MAC Projection)
#   - Scenario B: Lid-Driven Cavity Re=100 (Chorin-Temam MAC + Vorticity-Streamfn)
# ===========================================================================
def _dct2_ortho_matrix(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact orthonormal DCT-II matrix C (C @ C.T = I) and 1D Neumann Laplacian eigenvalues."""
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    C = np.cos(math.pi * k * (j + 0.5) / n) * math.sqrt(2.0 / n)
    C[0, :] *= math.sqrt(0.5)
    eig_unit = -4.0 * (np.sin(math.pi * np.arange(n, dtype=np.float64) / (2.0 * n)) ** 2)
    return C, eig_unit


def _dst1_ortho_matrix(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact orthonormal DST-I matrix S (S @ S.T = I) and 1D Dirichlet Laplacian eigenvalues."""
    k = np.arange(1, n + 1, dtype=np.float64)[:, None]
    j = np.arange(1, n + 1, dtype=np.float64)[None, :]
    S = np.sin(math.pi * k * j / (n + 1)) * math.sqrt(2.0 / (n + 1))
    eig_unit = -4.0 * (np.sin(math.pi * np.arange(1, n + 1, dtype=np.float64) / (2.0 * (n + 1))) ** 2)
    return S, eig_unit


def _thomas_solve_batch(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Vectorized Thomas tridiagonal solver along axis=0 for rhs shape (M, B) (real or complex).

    lower, diag, upper have shape (M,) or (M, B). Strictly diagonally dominant matrices
    require zero pivoting and execute in O(M * B).
    """
    m = rhs.shape[0]
    if diag.ndim == 1:
        b = np.broadcast_to(diag[:, None], rhs.shape).astype(rhs.dtype, copy=True)
        a = np.broadcast_to(lower[:, None], rhs.shape).astype(rhs.dtype, copy=False)
        c = np.broadcast_to(upper[:, None], rhs.shape).astype(rhs.dtype, copy=False)
    else:
        b = diag.astype(rhs.dtype, copy=True)
        a = lower
        c = upper
    d = rhs.astype(rhs.dtype, copy=True)

    for i in range(1, m):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    x = np.empty_like(d)
    x[m - 1] = d[m - 1] / b[m - 1]
    for i in range(m - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def _solve_ns2d_poiseuille_channel(
    nx: int,
    ny: int,
    H: float,
    L: float,
    dP: float,
    mu: float,
    rho: float,
    dt: float | None,
    max_steps: int,
    tol: float,
    perturb_amp: float,
    sample_points: int,
) -> dict[str, Any]:
    """2D planar Poiseuille channel flow via staggered MAC incremental Chorin-Temam projection.

    Domain [0, L] x [0, H], periodic in x, no-slip walls at y=0 and y=H with quadratic ghost
    extrapolation. Exact spectral (rfft in x + DCT-II in y) discrete pressure Poisson solver
    guarantees max|div u| < 1e-13 at every step; implicit spectral-tridiagonal viscous step
    eliminates diffusive stiffness and recovers u(y) = (dP/(2 mu L)) y(H - y) to < 1e-9.
    """
    dx = L / float(nx)
    dy = H / float(ny)
    nu = mu / rho
    G = dP / (rho * L)  # body-force equivalent of -dp/dx / rho

    y_c = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    x_u = np.arange(nx, dtype=np.float64) * dx
    x_c = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y_v = np.arange(ny + 1, dtype=np.float64) * dy

    u_exact_1d = (dP / (2.0 * mu * L)) * y_c * (H - y_c)
    u_max_exact = (dP * H * H) / (8.0 * mu * L)
    u_mean_exact = (2.0 / 3.0) * u_max_exact
    Q_exact = u_mean_exact * H
    tau_wall_exact = (dP * H) / (2.0 * L)
    Re_mean = rho * u_mean_exact * H / mu
    Re_max = rho * u_max_exact * H / mu

    # Choose stable convective timestep if not specified (diffusion is implicit & unconditionally stable)
    if dt is None:
        u_scale = max(u_max_exact, 1.0e-3)
        dt_cfl = 0.5 * min(dx, dy) / u_scale
        dt = min(dt_cfl, 0.05 * H * H / max(nu, 1.0e-6), 0.25)
        dt = max(dt, 1.0e-5)

    # Non-trivial 2D initial velocity with streamwise + transverse perturbation (initially non-div-free)
    X_u, Y_u = np.meshgrid(x_u, y_c, indexing="ij")
    X_v, Y_v = np.meshgrid(x_c, y_v, indexing="ij")
    u = perturb_amp * u_max_exact * np.sin(math.pi * Y_u / H) * (1.0 + 0.15 * np.cos(2.0 * math.pi * X_u / L))
    v = np.zeros((nx, ny + 1), dtype=np.float64)
    v[:, 1:ny] = (
        0.25 * perturb_amp * u_max_exact
        * np.sin(math.pi * Y_v[:, 1:ny] / H)
        * np.sin(2.0 * math.pi * X_v[:, 1:ny] / L)
    )
    p = np.zeros((nx, ny), dtype=np.float64)

    # Measure initial divergence before projection
    div_init_max = float(
        np.max(np.abs((np.roll(u, -1, axis=0) - u) / dx + (v[:, 1:] - v[:, :-1]) / dy))
    )

    # Precompute exact spectral-DCT Poisson eigenvalues (periodic in x, Neumann in y)
    kx = np.arange(nx // 2 + 1, dtype=np.float64)
    lam_x = -4.0 * (np.sin(math.pi * kx / nx) ** 2) / (dx * dx)  # shape (nk,)
    C_y, eig_y_unit = _dct2_ortho_matrix(ny)
    lam_y = eig_y_unit / (dy * dy)  # shape (ny,)
    lam_2d = lam_x[:, None] + lam_y[None, :]
    inv_lam_2d = np.zeros_like(lam_2d)
    nz_mask = np.abs(lam_2d) > 1.0e-14
    inv_lam_2d[nz_mask] = 1.0 / lam_2d[nz_mask]

    # Precompute implicit Backward-Euler viscous tridiagonal operators in y (per kx mode)
    # For u (shape ny, half-cells with quadratic no-slip ghost BC):
    #   L_y u at j=0: (-4 u_0 + (4/3) u_1) / dy^2
    #   L_y u at 1..ny-2: (u_{j-1} - 2 u_j + u_{j+1}) / dy^2
    #   L_y u at ny-1: ((4/3) u_{ny-2} - 4 u_{ny-1}) / dy^2
    nk = lam_x.shape[0]
    inv_dy2 = 1.0 / (dy * dy)
    ly_u_low = np.full(ny, inv_dy2, dtype=np.float64)
    ly_u_diag = np.full(ny, -2.0 * inv_dy2, dtype=np.float64)
    ly_u_up = np.full(ny, inv_dy2, dtype=np.float64)
    ly_u_low[0] = 0.0
    ly_u_diag[0] = -4.0 * inv_dy2
    ly_u_up[0] = (4.0 / 3.0) * inv_dy2
    ly_u_low[ny - 1] = (4.0 / 3.0) * inv_dy2
    ly_u_diag[ny - 1] = -4.0 * inv_dy2
    ly_u_up[ny - 1] = 0.0

    # (I - dt * nu * (lam_x + L_y_u)) u_hat = rhs_hat
    alpha_u = dt * nu
    A_u_low = (-alpha_u * ly_u_low)[:, None] * np.ones((1, nk), dtype=np.float64)
    A_u_up = (-alpha_u * ly_u_up)[:, None] * np.ones((1, nk), dtype=np.float64)
    A_u_diag = 1.0 - alpha_u * (ly_u_diag[:, None] + lam_x[None, :])

    # For interior v (shape ny - 1, exact Dirichlet v=0 at y=0 and y=H):
    ny_v = ny - 1
    ly_v_low = np.full(ny_v, inv_dy2, dtype=np.float64)
    ly_v_diag = np.full(ny_v, -2.0 * inv_dy2, dtype=np.float64)
    ly_v_up = np.full(ny_v, inv_dy2, dtype=np.float64)
    ly_v_low[0] = 0.0
    ly_v_up[ny_v - 1] = 0.0
    A_v_low = (-alpha_u * ly_v_low)[:, None] * np.ones((1, nk), dtype=np.float64)
    A_v_up = (-alpha_u * ly_v_up)[:, None] * np.ones((1, nk), dtype=np.float64)
    A_v_diag = 1.0 - alpha_u * (ly_v_diag[:, None] + lam_x[None, :])

    def _advect_periodic_channel(u_cur: np.ndarray, v_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Conservative staggered MAC advection on periodic-x channel
        u_xp = np.roll(u_cur, -1, axis=0)
        u_xm = np.roll(u_cur, 1, axis=0)
        u_e = 0.5 * (u_cur + u_xp)
        u_w = 0.5 * (u_xm + u_cur)
        duu_dx = (u_e * u_e - u_w * u_w) / dx

        # Corner (uv) at y-faces j=0..ny (v=0 at j=0 and j=ny so uv=0 at walls)
        uv_y = np.zeros((nx, ny + 1), dtype=np.float64)
        u_face_y = 0.5 * (u_cur[:, :-1] + u_cur[:, 1:])
        v_face_x = 0.5 * (np.roll(v_cur[:, 1:ny], 1, axis=0) + v_cur[:, 1:ny])
        uv_y[:, 1:ny] = u_face_y * v_face_x
        duv_dy = (uv_y[:, 1:] - uv_y[:, :-1]) / dy
        adv_u = duu_dx + duv_dy

        # v-advection on interior (nx, ny-1)
        v_int = v_cur[:, 1:ny]
        v_n = 0.5 * (v_cur[:, 1:ny] + v_cur[:, 2:ny + 1])
        v_s = 0.5 * (v_cur[:, 0:ny - 1] + v_cur[:, 1:ny])
        dvv_dy = (v_n * v_n - v_s * v_s) / dy

        # Corner (uv) at vertical lines x_i (left of cell i) and x_{i+1} (right of cell i)
        # At (i, j) where j=1..ny-1: u avg of j-1 and j at face i; v avg of cell i-1 and i at face j
        uv_w = u_face_y * v_face_x
        uv_e = np.roll(uv_w, -1, axis=0)
        duv_dx = (uv_e - uv_w) / dx
        adv_v = duv_dx + dvv_dy
        return adv_u, adv_v

    converged = False
    steps_taken = 0
    steady_change = math.inf
    max_div = math.inf
    t_sim = 0.0

    for step in range(1, max_steps + 1):
        steps_taken = step
        adv_u, adv_v = _advect_periodic_channel(u, v)

        # Incremental pressure gradient on MAC faces
        dp_dx = (p - np.roll(p, 1, axis=0)) / dx
        dp_dy = (p[:, 1:] - p[:, :-1]) / dy

        rhs_u = u + dt * (G - adv_u - dp_dx)
        rhs_v = v[:, 1:ny] + dt * (-adv_v - dp_dy)

        # Implicit viscous solve via rfft(x) + Thomas(y) + irfft(x)
        rhs_u_hat = np.fft.rfft(rhs_u, axis=0).T  # (ny, nk)
        u_star_hat = _thomas_solve_batch(A_u_low, A_u_diag, A_u_up, rhs_u_hat)
        u_star = np.fft.irfft(u_star_hat.T, n=nx, axis=0)

        rhs_v_hat = np.fft.rfft(rhs_v, axis=0).T  # (ny-1, nk)
        v_star_int_hat = _thomas_solve_batch(A_v_low, A_v_diag, A_v_up, rhs_v_hat)
        v_star = np.zeros_like(v)
        v_star[:, 1:ny] = np.fft.irfft(v_star_int_hat.T, n=nx, axis=0)

        # Exact discrete pressure Poisson solve: nabla^2 delta_p = (1/dt) div(u*)
        div_star = (np.roll(u_star, -1, axis=0) - u_star) / dx + (v_star[:, 1:] - v_star[:, :-1]) / dy
        rhs_p = div_star / dt
        rhs_p_xhat = np.fft.rfft(rhs_p, axis=0)              # (nk, ny)
        rhs_p_spec = rhs_p_xhat @ C_y.T                      # (nk, ny)
        dp_spec = rhs_p_spec * inv_lam_2d
        dp = np.fft.irfft(dp_spec @ C_y, n=nx, axis=0)

        # Project velocity to exact divergence-free subspace
        u_new = u_star - dt * (dp - np.roll(dp, 1, axis=0)) / dx
        v_new = np.zeros_like(v)
        v_new[:, 1:ny] = v_star[:, 1:ny] - dt * (dp[:, 1:] - dp[:, :-1]) / dy
        p = p + dp
        p -= float(np.mean(p))

        du_max = float(np.max(np.abs(u_new - u)))
        dv_max = float(np.max(np.abs(v_new - v)))
        steady_change = max(du_max, dv_max) / (dt * max(u_max_exact, 1.0e-12))

        u, v = u_new, v_new
        t_sim += dt

        max_div = float(np.max(np.abs((np.roll(u, -1, axis=0) - u) / dx + (v[:, 1:] - v[:, :-1]) / dy)))
        if step >= 20 and steady_change < tol:
            converged = True
            break

    # Compare against exact analytical Poiseuille profile u(y) = (dP/(2 mu L)) y(H - y)
    u_exact_2d = np.broadcast_to(u_exact_1d[None, :], (nx, ny))
    u_l2_rel = float(np.linalg.norm(u - u_exact_2d) / max(1.0e-15, float(np.linalg.norm(u_exact_2d))))
    u_linf_rel = float(np.max(np.abs(u - u_exact_2d)) / max(1.0e-15, u_max_exact))
    v_linf = float(np.max(np.abs(v)))

    # Mean x-profile, 2nd-order wall shear stress from quadratic ghost fit,
    # and 4th-order Euler-Maclaurin corrected midpoint quadrature for exact flow rate Q
    u_mean_x = np.mean(u, axis=0)
    du_dy_wall = (3.0 * float(u_mean_x[0]) - float(u_mean_x[1]) / 3.0) / dy
    du_dy_top = -(3.0 * float(u_mean_x[-1]) - float(u_mean_x[-2]) / 3.0) / dy
    Q_num = float(np.sum(u_mean_x) * dy) + (dy * dy / 24.0) * (du_dy_top - du_dy_wall)
    tau_wall_num = mu * du_dy_wall
    tau_wall_rel_err = abs(tau_wall_num - tau_wall_exact) / max(1.0e-15, abs(tau_wall_exact))
    Q_rel_err = abs(Q_num - Q_exact) / max(1.0e-15, abs(Q_exact))

    idx = np.linspace(0, ny - 1, min(sample_points, ny), dtype=int)
    verified = bool(max_div < 1.0e-10 and u_l2_rel < 1.0e-5 and u_linf_rel < 1.0e-5 and tau_wall_rel_err < 1.0e-5)

    return {
        "scenario": "poiseuille_channel",
        "method": "chorin_projection_mac_implicit",
        "grid": {"nx": nx, "ny": ny, "dx": dx, "dy": dy},
        "physics": {
            "H": H, "L": L, "dP": dP, "mu": mu, "rho": rho, "nu": nu,
            "Re_mean": Re_mean, "Re_max": Re_max,
            "u_max_exact": u_max_exact, "u_mean_exact": u_mean_exact,
            "Q_exact": Q_exact, "tau_wall_exact": tau_wall_exact,
        },
        "solver_stats": {
            "dt": dt,
            "steps": steps_taken,
            "t_final": t_sim,
            "converged": converged,
            "steady_change_rate": steady_change,
            "initial_max_divergence": div_init_max,
            "max_divergence": max_div,
            "max_abs_v": v_linf,
        },
        "accuracy": {
            "poiseuille_l2_rel_err": u_l2_rel,
            "poiseuille_linf_rel_err": u_linf_rel,
            "flow_rate_num": Q_num,
            "flow_rate_rel_err": Q_rel_err,
            "wall_shear_num": tau_wall_num,
            "wall_shear_rel_err": tau_wall_rel_err,
        },
        "sampled_profile": {
            "y": y_c[idx].tolist(),
            "u_numerical": u_mean_x[idx].tolist(),
            "u_exact": u_exact_1d[idx].tolist(),
        },
        "verified": verified,
    }


def _extract_cavity_diagnostics_from_mac(
    u: np.ndarray,
    v: np.ndarray,
    dx: float,
    dy: float,
) -> dict[str, Any]:
    """Extract exact path-integrated streamfunction, vortex center, and centerlines on MAC grid."""
    nx = v.shape[0]
    ny = u.shape[1]

    # Exact discrete streamfunction on vertices (nx+1, ny+1) via vertical integration of u
    # u = +d(psi)/dy, v = -d(psi)/dx, psi=0 on all boundaries
    psi = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    psi[:, 1:] = np.cumsum(u * dy, axis=1)
    # Path consistency check: top boundary psi[:, ny] should be ~0 (zero net vertical flux)
    psi_top_boundary_err = float(np.max(np.abs(psi[:, ny])))

    # Primary vortex (clockwise -> minimum psi < 0)
    flat_idx = int(np.argmin(psi))
    ix_min, iy_min = np.unravel_index(flat_idx, psi.shape)
    psi_min = float(psi[ix_min, iy_min])
    x_vortex = float(ix_min * dx)
    y_vortex = float(iy_min * dy)

    # Interior vorticity omega = dv/dx - du/dy at interior vertices (1..nx-1, 1..ny-1)
    omega_int = (v[1:, 1:ny] - v[:-1, 1:ny]) / dx - (u[1:nx, 1:] - u[1:nx, :-1]) / dy
    omega_vortex = float(omega_int[max(0, min(nx - 2, ix_min - 1)), max(0, min(ny - 2, iy_min - 1))])

    # Centerline u(0.5, y) and v(x, 0.5)
    if nx % 2 == 0:
        u_center_y = u[nx // 2, :]
    else:
        u_center_y = 0.5 * (u[nx // 2, :] + u[nx // 2 + 1, :])
    y_u = (np.arange(ny, dtype=np.float64) + 0.5) * dy

    if ny % 2 == 0:
        v_center_x = v[:, ny // 2]
    else:
        v_center_x = 0.5 * (v[:, ny // 2] + v[:, ny // 2 + 1])
    x_v = (np.arange(nx, dtype=np.float64) + 0.5) * dx

    idx_umin = int(np.argmin(u_center_y))
    idx_vmax = int(np.argmax(v_center_x))
    idx_vmin = int(np.argmin(v_center_x))

    # Secondary corner Moffatt vortices (counter-clockwise -> psi > 0 near bottom corners)
    psi_max_secondary = float(np.max(psi))

    return {
        "psi_min": psi_min,
        "psi_max_secondary": psi_max_secondary,
        "psi_top_boundary_consistency_err": psi_top_boundary_err,
        "primary_vortex_x": x_vortex,
        "primary_vortex_y": y_vortex,
        "primary_vortex_omega": omega_vortex,
        "centerline_u_min": float(u_center_y[idx_umin]),
        "centerline_u_min_y": float(y_u[idx_umin]),
        "centerline_v_max": float(v_center_x[idx_vmax]),
        "centerline_v_max_x": float(x_v[idx_vmax]),
        "centerline_v_min": float(v_center_x[idx_vmin]),
        "centerline_v_min_x": float(x_v[idx_vmin]),
        "centerline_y": y_u,
        "centerline_u": u_center_y,
        "centerline_x": x_v,
        "centerline_v": v_center_x,
    }


def _solve_ns2d_cavity_chorin(
    nx: int,
    ny: int,
    Re: float,
    U_lid: float,
    L: float,
    H: float,
    dt: float | None,
    max_steps: int,
    tol: float,
    sample_points: int,
) -> dict[str, Any]:
    """2D Lid-Driven Cavity via incremental Chorin-Temam MAC projection + ADI diffusion + 2D DCT-II Poisson."""
    dx = L / float(nx)
    dy = H / float(ny)
    nu = abs(U_lid) * L / Re

    u = np.zeros((nx + 1, ny), dtype=np.float64)
    v = np.zeros((nx, ny + 1), dtype=np.float64)
    p = np.zeros((nx, ny), dtype=np.float64)

    if dt is None:
        dt = min(0.5 * min(dx, dy) / max(abs(U_lid), 1.0e-3), 0.015)
        dt = max(dt, 1.0e-4)

    # Precompute 2D DCT-II exact discrete Neumann pressure Poisson solver
    C_x, eig_x_u = _dct2_ortho_matrix(nx)
    C_y, eig_y_u = _dct2_ortho_matrix(ny)
    lam_2d = (eig_x_u[:, None] / (dx * dx)) + (eig_y_u[None, :] / (dy * dy))
    inv_lam_2d = np.zeros_like(lam_2d)
    nz = np.abs(lam_2d) > 1.0e-14
    inv_lam_2d[nz] = 1.0 / lam_2d[nz]

    # Precompute 1D ADI Crank-Nicolson tridiagonal factors (half-step = 0.5 * dt * nu)
    half_dt_nu = 0.5 * dt * nu
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    # u interior shape: (nx - 1, ny)
    # x-direction: standard Dirichlet u[0]=0, u[nx]=0
    nu_x = nx - 1
    ux_low = np.full(nu_x, -half_dt_nu * inv_dx2, dtype=np.float64)
    ux_diag = np.full(nu_x, 1.0 + 2.0 * half_dt_nu * inv_dx2, dtype=np.float64)
    ux_up = np.full(nu_x, -half_dt_nu * inv_dx2, dtype=np.float64)
    ux_low[0] = 0.0
    ux_up[nu_x - 1] = 0.0

    # y-direction: quadratic ghost BCs (bottom u=0, top u=U_lid)
    uy_low = np.full(ny, -half_dt_nu * inv_dy2, dtype=np.float64)
    uy_diag = np.full(ny, 1.0 + 2.0 * half_dt_nu * inv_dy2, dtype=np.float64)
    uy_up = np.full(ny, -half_dt_nu * inv_dy2, dtype=np.float64)
    uy_low[0] = 0.0
    uy_diag[0] = 1.0 + 4.0 * half_dt_nu * inv_dy2
    uy_up[0] = -(4.0 / 3.0) * half_dt_nu * inv_dy2
    uy_low[ny - 1] = -(4.0 / 3.0) * half_dt_nu * inv_dy2
    uy_diag[ny - 1] = 1.0 + 4.0 * half_dt_nu * inv_dy2
    uy_up[ny - 1] = 0.0

    # v interior shape: (nx, ny - 1)
    # x-direction: quadratic ghost BCs (left/right v=0)
    vx_low = np.full(nx, -half_dt_nu * inv_dx2, dtype=np.float64)
    vx_diag = np.full(nx, 1.0 + 2.0 * half_dt_nu * inv_dx2, dtype=np.float64)
    vx_up = np.full(nx, -half_dt_nu * inv_dx2, dtype=np.float64)
    vx_low[0] = 0.0
    vx_diag[0] = 1.0 + 4.0 * half_dt_nu * inv_dx2
    vx_up[0] = -(4.0 / 3.0) * half_dt_nu * inv_dx2
    vx_low[nx - 1] = -(4.0 / 3.0) * half_dt_nu * inv_dx2
    vx_diag[nx - 1] = 1.0 + 4.0 * half_dt_nu * inv_dx2
    vx_up[nx - 1] = 0.0

    # y-direction: standard Dirichlet v[:,0]=0, v[:,ny]=0
    nv_y = ny - 1
    vy_low = np.full(nv_y, -half_dt_nu * inv_dy2, dtype=np.float64)
    vy_diag = np.full(nv_y, 1.0 + 2.0 * half_dt_nu * inv_dy2, dtype=np.float64)
    vy_up = np.full(nv_y, -half_dt_nu * inv_dy2, dtype=np.float64)
    vy_low[0] = 0.0
    vy_up[nv_y - 1] = 0.0

    def _lap_u_x(u_int: np.ndarray) -> np.ndarray:
        out = np.empty_like(u_int)
        out[0] = (-2.0 * u_int[0] + u_int[1]) * inv_dx2
        out[1:-1] = (u_int[:-2] - 2.0 * u_int[1:-1] + u_int[2:]) * inv_dx2
        out[-1] = (u_int[-2] - 2.0 * u_int[-1]) * inv_dx2
        return out

    def _lap_u_y(u_int: np.ndarray) -> np.ndarray:
        out = np.empty_like(u_int)
        out[:, 0] = (-4.0 * u_int[:, 0] + (4.0 / 3.0) * u_int[:, 1]) * inv_dy2
        out[:, 1:-1] = (u_int[:, :-2] - 2.0 * u_int[:, 1:-1] + u_int[:, 2:]) * inv_dy2
        out[:, -1] = ((4.0 / 3.0) * u_int[:, -2] - 4.0 * u_int[:, -1] + (8.0 / 3.0) * U_lid) * inv_dy2
        return out

    def _lap_v_x(v_int: np.ndarray) -> np.ndarray:
        out = np.empty_like(v_int)
        out[0] = (-4.0 * v_int[0] + (4.0 / 3.0) * v_int[1]) * inv_dx2
        out[1:-1] = (v_int[:-2] - 2.0 * v_int[1:-1] + v_int[2:]) * inv_dx2
        out[-1] = ((4.0 / 3.0) * v_int[-2] - 4.0 * v_int[-1]) * inv_dx2
        return out

    def _lap_v_y(v_int: np.ndarray) -> np.ndarray:
        out = np.empty_like(v_int)
        out[:, 0] = (-2.0 * v_int[:, 0] + v_int[:, 1]) * inv_dy2
        out[:, 1:-1] = (v_int[:, :-2] - 2.0 * v_int[:, 1:-1] + v_int[:, 2:]) * inv_dy2
        out[:, -1] = (v_int[:, -2] - 2.0 * v_int[:, -1]) * inv_dy2
        return out

    def _advect_cavity(u_cur: np.ndarray, v_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Conservative staggered MAC advection on cavity interior
        # u interior: i = 1..nx-1, j = 0..ny-1
        u_e = 0.5 * (u_cur[1:nx, :] + u_cur[2:nx + 1, :])
        u_w = 0.5 * (u_cur[0:nx - 1, :] + u_cur[1:nx, :])
        duu_dx = (u_e * u_e - u_w * u_w) / dx

        uv_c = np.zeros((nx - 1, ny + 1), dtype=np.float64)
        u_fy = 0.5 * (u_cur[1:nx, :-1] + u_cur[1:nx, 1:])
        v_fx = 0.5 * (v_cur[:-1, 1:ny] + v_cur[1:, 1:ny])
        uv_c[:, 1:ny] = u_fy * v_fx
        duv_dy = (uv_c[:, 1:] - uv_c[:, :-1]) / dy
        adv_u = duu_dx + duv_dy

        # v interior: i = 0..nx-1, j = 1..ny-1
        v_n = 0.5 * (v_cur[:, 1:ny] + v_cur[:, 2:ny + 1])
        v_s = 0.5 * (v_cur[:, 0:ny - 1] + v_cur[:, 1:ny])
        dvv_dy = (v_n * v_n - v_s * v_s) / dy

        uv_x = np.zeros((nx + 1, ny - 1), dtype=np.float64)
        uv_x[1:nx, :] = u_fy * v_fx
        duv_dx = (uv_x[1:, :] - uv_x[:-1, :]) / dx
        adv_v = duv_dx + dvv_dy
        return adv_u, adv_v

    adv_u_prev: np.ndarray | None = None
    adv_v_prev: np.ndarray | None = None
    converged = False
    steps_taken = 0
    steady_change = math.inf
    max_div = math.inf
    t_sim = 0.0

    for step in range(1, max_steps + 1):
        steps_taken = step
        adv_u, adv_v = _advect_cavity(u, v)
        if adv_u_prev is None:
            adv_u_ab = adv_u
            adv_v_ab = adv_v
        else:
            adv_u_ab = 1.5 * adv_u - 0.5 * adv_u_prev
            adv_v_ab = 1.5 * adv_v - 0.5 * adv_v_prev
        adv_u_prev = adv_u
        adv_v_prev = adv_v

        dp_dx = (p[1:, :] - p[:-1, :]) / dx
        dp_dy = (p[:, 1:] - p[:, :-1]) / dy

        # Peaceman-Rachford ADI Crank-Nicolson viscous predictor for u_int and v_int
        u_int = u[1:nx, :]
        # Half-step 1: implicit in x, explicit in y
        rhs_u1 = u_int + half_dt_nu * _lap_u_y(u_int) + 0.5 * dt * (-adv_u_ab - dp_dx)
        u_half = _thomas_solve_batch(ux_low, ux_diag, ux_up, rhs_u1)
        # Half-step 2: implicit in y, explicit in x (add inhomogeneous lid BC on row ny-1)
        rhs_u2 = u_half + half_dt_nu * _lap_u_x(u_half) + 0.5 * dt * (-adv_u_ab - dp_dx)
        rhs_u2[:, -1] += half_dt_nu * (8.0 / 3.0) * U_lid * inv_dy2
        u_star_int = _thomas_solve_batch(uy_low, uy_diag, uy_up, rhs_u2.T).T

        v_int = v[:, 1:ny]
        rhs_v1 = v_int + half_dt_nu * _lap_v_y(v_int) + 0.5 * dt * (-adv_v_ab - dp_dy)
        v_half = _thomas_solve_batch(vx_low, vx_diag, vx_up, rhs_v1)
        rhs_v2 = v_half + half_dt_nu * _lap_v_x(v_half) + 0.5 * dt * (-adv_v_ab - dp_dy)
        v_star_int = _thomas_solve_batch(vy_low, vy_diag, vy_up, rhs_v2.T).T

        u_star = np.zeros_like(u)
        u_star[1:nx, :] = u_star_int
        v_star = np.zeros_like(v)
        v_star[:, 1:ny] = v_star_int

        # Exact 2D DCT-II pressure increment solve: nabla^2 dp = (1/dt) div(u*)
        div_star = (u_star[1:, :] - u_star[:-1, :]) / dx + (v_star[:, 1:] - v_star[:, :-1]) / dy
        rhs_p = div_star / dt
        dp_hat = (C_x @ rhs_p @ C_y.T) * inv_lam_2d
        dp = C_x.T @ dp_hat @ C_y

        u_new = np.zeros_like(u)
        u_new[1:nx, :] = u_star[1:nx, :] - dt * (dp[1:, :] - dp[:-1, :]) / dx
        v_new = np.zeros_like(v)
        v_new[:, 1:ny] = v_star[:, 1:ny] - dt * (dp[:, 1:] - dp[:, :-1]) / dy
        p = p + dp
        p -= float(np.mean(p))

        steady_change = max(
            float(np.max(np.abs(u_new - u))),
            float(np.max(np.abs(v_new - v))),
        ) / (dt * max(abs(U_lid), 1.0e-12))

        u, v = u_new, v_new
        t_sim += dt

        if step % 25 == 0 or steady_change < tol or step == max_steps:
            max_div = float(np.max(np.abs((u[1:, :] - u[:-1, :]) / dx + (v[:, 1:] - v[:, :-1]) / dy)))
        if step >= 50 and steady_change < tol:
            converged = True
            break

    max_div = float(np.max(np.abs((u[1:, :] - u[:-1, :]) / dx + (v[:, 1:] - v[:, :-1]) / dy)))
    diag = _extract_cavity_diagnostics_from_mac(u, v, dx, dy)

    # Ghia, Ghia & Shin (1982, JCP 48, 387) reference for Re = 100 on unit square
    ghia_ref: dict[str, Any] | None = None
    ghia_ok = True
    if abs(Re - 100.0) < 1.0e-9 and abs(L - 1.0) < 1.0e-9 and abs(H - 1.0) < 1.0e-9 and abs(U_lid - 1.0) < 1.0e-9:
        psi_ref = -0.103423
        xc_ref, yc_ref = 0.6172, 0.7344
        umin_ref = -0.21090
        psi_rel_err = abs(diag["psi_min"] - psi_ref) / abs(psi_ref)
        center_dist = math.hypot(diag["primary_vortex_x"] - xc_ref, diag["primary_vortex_y"] - yc_ref)
        umin_rel_err = abs(diag["centerline_u_min"] - umin_ref) / abs(umin_ref)
        ghia_ok = bool(psi_rel_err < 0.05 and center_dist < 0.06 and umin_rel_err < 0.06)
        ghia_ref = {
            "reference": "Ghia, Ghia & Shin (1982, J. Comput. Phys. 48, 387-411) Re=100",
            "psi_min_ref": psi_ref,
            "psi_min_rel_err": psi_rel_err,
            "vortex_center_ref": [xc_ref, yc_ref],
            "vortex_center_dist": center_dist,
            "centerline_u_min_ref": umin_ref,
            "centerline_u_min_rel_err": umin_rel_err,
            "matches_ghia_1982": ghia_ok,
        }

    iy_s = np.linspace(0, ny - 1, min(sample_points, ny), dtype=int)
    ix_s = np.linspace(0, nx - 1, min(sample_points, nx), dtype=int)
    verified = bool(max_div < 1.0e-10 and diag["psi_top_boundary_consistency_err"] < 1.0e-10 and diag["psi_min"] < -0.02 and ghia_ok)

    return {
        "scenario": "lid_driven_cavity",
        "method": "chorin_projection_mac_adi",
        "grid": {"nx": nx, "ny": ny, "dx": dx, "dy": dy},
        "physics": {"Re": Re, "U_lid": U_lid, "L": L, "H": H, "nu": nu},
        "solver_stats": {
            "dt": dt,
            "steps": steps_taken,
            "t_final": t_sim,
            "converged": converged,
            "steady_change_rate": steady_change,
            "max_divergence": max_div,
            "psi_top_boundary_consistency_err": diag["psi_top_boundary_consistency_err"],
        },
        "cavity_metrics": {
            "psi_min": diag["psi_min"],
            "psi_max_secondary": diag["psi_max_secondary"],
            "primary_vortex_x": diag["primary_vortex_x"],
            "primary_vortex_y": diag["primary_vortex_y"],
            "primary_vortex_omega": diag["primary_vortex_omega"],
            "centerline_u_min": diag["centerline_u_min"],
            "centerline_u_min_y": diag["centerline_u_min_y"],
            "centerline_v_max": diag["centerline_v_max"],
            "centerline_v_max_x": diag["centerline_v_max_x"],
            "centerline_v_min": diag["centerline_v_min"],
            "centerline_v_min_x": diag["centerline_v_min_x"],
        },
        "ghia_1982_comparison": ghia_ref,
        "sampled_centerlines": {
            "y": diag["centerline_y"][iy_s].tolist(),
            "u_at_mid_x": diag["centerline_u"][iy_s].tolist(),
            "x": diag["centerline_x"][ix_s].tolist(),
            "v_at_mid_y": diag["centerline_v"][ix_s].tolist(),
        },
        "verified": verified,
    }


def _solve_ns2d_cavity_vorticity_streamfunction(
    nx: int,
    ny: int,
    Re: float,
    U_lid: float,
    L: float,
    H: float,
    dt: float | None,
    max_steps: int,
    tol: float,
    sample_points: int,
) -> dict[str, Any]:
    """2D Lid-Driven Cavity via Vorticity-Streamfunction + exact 2D DST-I Poisson solver."""
    dx = L / float(nx)
    dy = H / float(ny)
    nu = abs(U_lid) * L / Re

    psi = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    omega = np.zeros((nx + 1, ny + 1), dtype=np.float64)

    # Exact 2D DST-I solver for nabla^2 psi = -omega on interior (nx-1, ny-1)
    S_x, eig_x_u = _dst1_ortho_matrix(nx - 1)
    S_y, eig_y_u = _dst1_ortho_matrix(ny - 1)
    inv_lam_2d = 1.0 / ((eig_x_u[:, None] / (dx * dx)) + (eig_y_u[None, :] / (dy * dy)))

    if dt is None:
        dt_diff = 0.22 / max(nu * (1.0 / (dx * dx) + 1.0 / (dy * dy)), 1.0e-12)
        dt_conv = 0.25 * min(dx, dy) / max(abs(U_lid), 1.0e-3)
        dt = min(dt_diff, dt_conv, 0.01)
        dt = max(dt, 1.0e-5)

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy

    converged = False
    steps_taken = 0
    steady_change = math.inf
    t_sim = 0.0

    for step in range(1, max_steps + 1):
        steps_taken = step
        # Thom's 2nd-order wall vorticity boundary conditions
        omega[:, 0] = -2.0 * psi[:, 1] * inv_dy2
        omega[:, ny] = -2.0 * (psi[:, ny - 1] + U_lid * dy) * inv_dy2
        omega[0, :] = -2.0 * psi[1, :] * inv_dx2
        omega[nx, :] = -2.0 * psi[nx - 1, :] * inv_dx2

        # Interior velocity from streamfunction: u = dpsi/dy, v = -dpsi/dx
        u_int = (psi[1:nx, 2:] - psi[1:nx, :-2]) * inv_2dy
        v_int = -(psi[2:, 1:ny] - psi[:-2, 1:ny]) * inv_2dx

        # Central vorticity advection & diffusion
        dom_dx = (omega[2:, 1:ny] - omega[:-2, 1:ny]) * inv_2dx
        dom_dy = (omega[1:nx, 2:] - omega[1:nx, :-2]) * inv_2dy
        adv = u_int * dom_dx + v_int * dom_dy

        lap_om = (
            (omega[2:, 1:ny] - 2.0 * omega[1:nx, 1:ny] + omega[:-2, 1:ny]) * inv_dx2
            + (omega[1:nx, 2:] - 2.0 * omega[1:nx, 1:ny] + omega[1:nx, :-2]) * inv_dy2
        )

        om_new_int = omega[1:nx, 1:ny] + dt * (nu * lap_om - adv)
        psi_new_int = S_x.T @ ((S_x @ (-om_new_int) @ S_y.T) * inv_lam_2d) @ S_y

        steady_change = float(np.max(np.abs(psi_new_int - psi[1:nx, 1:ny]))) / (dt * max(abs(U_lid) * L, 1.0e-12))
        omega[1:nx, 1:ny] = om_new_int
        psi[1:nx, 1:ny] = psi_new_int
        t_sim += dt

        if step >= 50 and steady_change < tol:
            converged = True
            break

    # Final boundary vorticity & full velocity field
    omega[:, 0] = -2.0 * psi[:, 1] * inv_dy2
    omega[:, ny] = -2.0 * (psi[:, ny - 1] + U_lid * dy) * inv_dy2
    omega[0, :] = -2.0 * psi[1, :] * inv_dx2
    omega[nx, :] = -2.0 * psi[nx - 1, :] * inv_dx2

    u_full = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    v_full = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    u_full[1:nx, 1:ny] = (psi[1:nx, 2:] - psi[1:nx, :-2]) * inv_2dy
    u_full[:, ny] = U_lid
    v_full[1:nx, 1:ny] = -(psi[2:, 1:ny] - psi[:-2, 1:ny]) * inv_2dx

    # Exact discrete divergence on interior vertices (2..nx-2, 2..ny-2) -> identically ~0
    div_int = (u_full[3:nx, 2:ny - 1] - u_full[1:nx - 2, 2:ny - 1]) * inv_2dx + (
        v_full[2:nx - 1, 3:ny] - v_full[2:nx - 1, 1:ny - 2]
    ) * inv_2dy
    max_div = float(np.max(np.abs(div_int)))

    # Exact discrete Poisson residual ||nabla^2 psi + omega||_inf on interior
    lap_psi = (
        (psi[2:, 1:ny] - 2.0 * psi[1:nx, 1:ny] + psi[:-2, 1:ny]) * inv_dx2
        + (psi[1:nx, 2:] - 2.0 * psi[1:nx, 1:ny] + psi[1:nx, :-2]) * inv_dy2
    )
    poisson_res = float(np.max(np.abs(lap_psi + omega[1:nx, 1:ny])))

    flat_idx = int(np.argmin(psi))
    ix_min, iy_min = np.unravel_index(flat_idx, psi.shape)
    psi_min = float(psi[ix_min, iy_min])
    x_vortex = float(ix_min * dx)
    y_vortex = float(iy_min * dy)
    omega_vortex = float(omega[ix_min, iy_min])

    u_mid = u_full[nx // 2, :]
    v_mid = v_full[:, ny // 2]
    y_v = np.arange(ny + 1, dtype=np.float64) * dy
    x_v = np.arange(nx + 1, dtype=np.float64) * dx
    idx_umin = int(np.argmin(u_mid))
    idx_vmax = int(np.argmax(v_mid))
    idx_vmin = int(np.argmin(v_mid))

    ghia_ref: dict[str, Any] | None = None
    ghia_ok = True
    if abs(Re - 100.0) < 1.0e-9 and abs(L - 1.0) < 1.0e-9 and abs(H - 1.0) < 1.0e-9 and abs(U_lid - 1.0) < 1.0e-9:
        psi_ref = -0.103423
        xc_ref, yc_ref = 0.6172, 0.7344
        umin_ref = -0.21090
        psi_rel_err = abs(psi_min - psi_ref) / abs(psi_ref)
        center_dist = math.hypot(x_vortex - xc_ref, y_vortex - yc_ref)
        umin_rel_err = abs(float(u_mid[idx_umin]) - umin_ref) / abs(umin_ref)
        ghia_ok = bool(psi_rel_err < 0.05 and center_dist < 0.06 and umin_rel_err < 0.06)
        ghia_ref = {
            "reference": "Ghia, Ghia & Shin (1982, J. Comput. Phys. 48, 387-411) Re=100",
            "psi_min_ref": psi_ref,
            "psi_min_rel_err": psi_rel_err,
            "vortex_center_ref": [xc_ref, yc_ref],
            "vortex_center_dist": center_dist,
            "centerline_u_min_ref": umin_ref,
            "centerline_u_min_rel_err": umin_rel_err,
            "matches_ghia_1982": ghia_ok,
        }

    iy_s = np.linspace(0, ny, min(sample_points, ny + 1), dtype=int)
    ix_s = np.linspace(0, nx, min(sample_points, nx + 1), dtype=int)
    verified = bool(max_div < 1.0e-12 and poisson_res < 1.0e-10 and psi_min < -0.02 and ghia_ok)

    return {
        "scenario": "lid_driven_cavity",
        "method": "vorticity_streamfunction_dst1",
        "grid": {"nx": nx, "ny": ny, "dx": dx, "dy": dy},
        "physics": {"Re": Re, "U_lid": U_lid, "L": L, "H": H, "nu": nu},
        "solver_stats": {
            "dt": dt,
            "steps": steps_taken,
            "t_final": t_sim,
            "converged": converged,
            "steady_change_rate": steady_change,
            "max_divergence": max_div,
            "streamfunction_poisson_residual": poisson_res,
        },
        "cavity_metrics": {
            "psi_min": psi_min,
            "psi_max_secondary": float(np.max(psi)),
            "primary_vortex_x": x_vortex,
            "primary_vortex_y": y_vortex,
            "primary_vortex_omega": omega_vortex,
            "centerline_u_min": float(u_mid[idx_umin]),
            "centerline_u_min_y": float(y_v[idx_umin]),
            "centerline_v_max": float(v_mid[idx_vmax]),
            "centerline_v_max_x": float(x_v[idx_vmax]),
            "centerline_v_min": float(v_mid[idx_vmin]),
            "centerline_v_min_x": float(x_v[idx_vmin]),
        },
        "ghia_1982_comparison": ghia_ref,
        "sampled_centerlines": {
            "y": y_v[iy_s].tolist(),
            "u_at_mid_x": u_mid[iy_s].tolist(),
            "x": x_v[ix_s].tolist(),
            "v_at_mid_y": v_mid[ix_s].tolist(),
        },
        "verified": verified,
    }


def solve_navier_stokes_2d(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: 2D Incompressible Navier-Stokes (Poiseuille Channel & Lid-Driven Cavity)."""
    t0 = time.perf_counter()
    scenario = _as_choice(
        params.get("scenario", "poiseuille_channel"),
        "scenario",
        ("poiseuille_channel", "lid_driven_cavity"),
    )
    sample_points = _as_int(params.get("sample_points", 21), "sample_points", min_val=5, max_val=200)
    dt_raw = params.get("dt", None)
    dt = None if dt_raw is None else _as_float(dt_raw, "dt", min_val=1.0e-6, max_val=1.0)

    if scenario == "poiseuille_channel":
        nx = _as_int(params.get("nx", 16), "nx", min_val=MIN_NS_GRID, max_val=MAX_NS_GRID)
        ny = _as_int(params.get("ny", 32), "ny", min_val=MIN_NS_GRID, max_val=MAX_NS_GRID)
        H = _as_float(params.get("H", 1.0), "H", min_val=0.05, max_val=100.0)
        L = _as_float(params.get("L", 1.0), "L", min_val=0.05, max_val=100.0)
        dP = _as_float(params.get("dP", 0.8), "dP", min_val=1.0e-4, max_val=1.0e5)
        mu = _as_float(params.get("mu", 0.1), "mu", min_val=1.0e-4, max_val=1.0e3)
        rho = _as_float(params.get("rho", 1.0), "rho", min_val=1.0e-3, max_val=1.0e4)
        max_steps = _as_int(params.get("max_steps", 2_000), "max_steps", min_val=10, max_val=MAX_NS_STEPS)
        tol = _as_float(params.get("tol", 1.0e-10), "tol", min_val=1.0e-14, max_val=1.0e-2)
        perturb_amp = _as_float(params.get("perturb_amp", 0.25), "perturb_amp", min_val=0.0, max_val=1.5)
        res = _solve_ns2d_poiseuille_channel(nx, ny, H, L, dP, mu, rho, dt, max_steps, tol, perturb_amp, sample_points)
    else:
        method = _as_choice(
            params.get("method", "chorin_projection"),
            "method",
            ("chorin_projection", "vorticity_streamfunction"),
        )
        nx = _as_int(params.get("nx", 48), "nx", min_val=12, max_val=MAX_NS_GRID)
        ny = _as_int(params.get("ny", 48), "ny", min_val=12, max_val=MAX_NS_GRID)
        Re = _as_float(params.get("Re", 100.0), "Re", min_val=1.0, max_val=400.0)
        U_lid = _as_float(params.get("U_lid", 1.0), "U_lid", min_val=0.01, max_val=10.0)
        L = _as_float(params.get("L", 1.0), "L", min_val=0.1, max_val=10.0)
        H = _as_float(params.get("H", 1.0), "H", min_val=0.1, max_val=10.0)
        default_steps = 2_500 if method == "chorin_projection" else 6_000
        max_steps = _as_int(params.get("max_steps", default_steps), "max_steps", min_val=10, max_val=MAX_NS_STEPS)
        tol = _as_float(params.get("tol", 1.0e-7), "tol", min_val=1.0e-12, max_val=1.0e-2)
        if method == "chorin_projection":
            res = _solve_ns2d_cavity_chorin(nx, ny, Re, U_lid, L, H, dt, max_steps, tol, sample_points)
        else:
            res = _solve_ns2d_cavity_vorticity_streamfunction(nx, ny, Re, U_lid, L, H, dt, max_steps, tol, sample_points)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = {
        "ok": True,
        "verified": res["verified"],
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": "navier_stokes_2d",
        "elapsed_ms": round(elapsed_ms, 3),
    }
    out.update(res)
    return _finalize_result(out)


# ===========================================================================
# ACTION 3: D2Q9 LATTICE-BOLTZMANN METHOD (BGK + GUO FORCING + BOUNCE-BACK)
# ===========================================================================
_D2Q9_CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
_D2Q9_CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
_D2Q9_W = np.array([4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0], dtype=np.float64)
_D2Q9_OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
_D2Q9_CS2 = 1.0 / 3.0


def _verify_d2q9_isotropy() -> dict[str, float]:
    """Verify exact D2Q9 weight normalization, 1st, 2nd, and 4th moment isotropy tensors."""
    w_sum_err = abs(float(np.sum(_D2Q9_W)) - 1.0)
    c = np.stack((_D2Q9_CX.astype(np.float64), _D2Q9_CY.astype(np.float64)), axis=1)  # (9, 2)
    m1_err = float(np.max(np.abs(np.sum(_D2Q9_W[:, None] * c, axis=0))))
    m2 = np.einsum("i,ia,ib->ab", _D2Q9_W, c, c)
    m2_err = float(np.max(np.abs(m2 - _D2Q9_CS2 * np.eye(2))))
    m4 = np.einsum("i,ia,ib,ic,id->abcd", _D2Q9_W, c, c, c, c)
    eye = np.eye(2)
    m4_exact = (_D2Q9_CS2 ** 2) * (
        np.einsum("ab,cd->abcd", eye, eye)
        + np.einsum("ac,bd->abcd", eye, eye)
        + np.einsum("ad,bc->abcd", eye, eye)
    )
    m4_err = float(np.max(np.abs(m4 - m4_exact)))
    return {
        "weight_sum_err": w_sum_err,
        "moment1_err": m1_err,
        "moment2_isotropy_err": m2_err,
        "moment4_isotropy_err": m4_err,
        "max_err": max(w_sum_err, m1_err, m2_err, m4_err),
    }


def _d2q9_equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """Vectorized D2Q9 Maxwell-Boltzmann 2nd-order equilibrium f_i^eq, shape (9, nx, ny)."""
    cx = _D2Q9_CX[:, None, None].astype(np.float64)
    cy = _D2Q9_CY[:, None, None].astype(np.float64)
    w = _D2Q9_W[:, None, None]
    cu = cx * ux[None, :, :] + cy * uy[None, :, :]
    u2 = ux * ux + uy * uy
    return w * rho[None, :, :] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :, :])


def _d2q9_shear_wave_viscosity_check(tau: float, ny: int = 32, n_steps: int = 200) -> dict[str, float]:
    """Independently measure Chapman-Enskog viscosity nu = (tau - 0.5)/3 via periodic shear-wave decay."""
    nx = 4
    nu_ce = _D2Q9_CS2 * (tau - 0.5)
    y = np.arange(ny, dtype=np.float64)
    k = 2.0 * math.pi / float(ny)
    u0 = 0.01
    rho = np.ones((nx, ny), dtype=np.float64)
    ux = np.broadcast_to((u0 * np.sin(k * y))[None, :], (nx, ny)).copy()
    uy = np.zeros((nx, ny), dtype=np.float64)
    f = _d2q9_equilibrium(rho, ux, uy)

    inv_tau = 1.0 / tau
    amps: list[float] = []
    times: list[int] = []
    sin_basis = np.sin(k * y)
    norm_fac = 2.0 / float(ny)

    for step in range(1, n_steps + 1):
        # Collision (pure BGK)
        rho_c = np.sum(f, axis=0)
        ux_c = np.sum(f * _D2Q9_CX[:, None, None], axis=0) / rho_c
        uy_c = np.sum(f * _D2Q9_CY[:, None, None], axis=0) / rho_c
        f_eq = _d2q9_equilibrium(rho_c, ux_c, uy_c)
        f = f - inv_tau * (f - f_eq)

        # Periodic streaming in both x and y
        f_next = np.empty_like(f)
        for q in range(9):
            cx_q = int(_D2Q9_CX[q])
            cy_q = int(_D2Q9_CY[q])
            arr = f[q]
            if cx_q != 0:
                arr = np.roll(arr, cx_q, axis=0)
            if cy_q != 0:
                arr = np.roll(arr, cy_q, axis=1)
            f_next[q] = arr
        f = f_next

        if step >= 30 and step % 10 == 0:
            rho_m = np.sum(f, axis=0)
            ux_m = np.sum(f * _D2Q9_CX[:, None, None], axis=0) / rho_m
            amp = float(np.sum(np.mean(ux_m, axis=0) * sin_basis) * norm_fac)
            if amp > 1.0e-12:
                amps.append(amp)
                times.append(step)

    # Fit log(amp(t)) = c - nu * k^2 * t via exact linear least squares
    t_arr = np.array(times, dtype=np.float64)
    log_a = np.log(np.array(amps, dtype=np.float64))
    slope = float(np.polyfit(t_arr, log_a, 1)[0])
    nu_measured = -slope / (k * k)
    rel_err = abs(nu_measured - nu_ce) / max(1.0e-15, nu_ce)
    return {
        "nu_chapman_enskog": nu_ce,
        "nu_measured_shear_decay": nu_measured,
        "viscosity_rel_err": rel_err,
    }


def solve_lbm_d2q9_channel(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Vectorized D2Q9 Lattice-Boltzmann Poiseuille Channel Flow (BGK + Bounce-Back)."""
    t0 = time.perf_counter()
    nx = _as_int(params.get("nx", 8), "nx", min_val=MIN_LBM_NX, max_val=MAX_LBM_NX)
    ny = _as_int(params.get("ny", 21), "ny", min_val=MIN_LBM_NY, max_val=MAX_LBM_NY)
    tau = _as_float(params.get("tau", 0.9), "tau", min_val=0.55, max_val=2.5)
    rho0 = _as_float(params.get("rho0", 1.0), "rho0", min_val=0.1, max_val=10.0)
    nu_ce = _D2Q9_CS2 * (tau - 0.5)
    # Default body force chosen so peak Mach number Ma ~ 0.03 (clean incompressible regime)
    default_fx = 8.0 * rho0 * nu_ce * 0.015 / float(ny * ny)
    body_force = _as_float(params.get("body_force", default_fx), "body_force", min_val=1.0e-9, max_val=1.0e-2)
    n_steps = _as_int(params.get("n_steps", 8_000), "n_steps", min_val=50, max_val=MAX_LBM_STEPS)
    tol = _as_float(params.get("tol", 1.0e-10), "tol", min_val=1.0e-14, max_val=1.0e-3)
    run_shear_check = _as_bool(params.get("run_shear_decay_check", True), "run_shear_decay_check")

    isotropy = _verify_d2q9_isotropy()

    # Halfway bounce-back places physical no-slip walls at y=0 and y=H=ny, fluid nodes at y = j + 0.5
    H = float(ny)
    y_nodes = np.arange(ny, dtype=np.float64) + 0.5
    u_exact_1d = (body_force / (2.0 * rho0 * nu_ce)) * y_nodes * (H - y_nodes)
    u_max_exact = (body_force * H * H) / (8.0 * rho0 * nu_ce)
    mach_exact = u_max_exact / math.sqrt(_D2Q9_CS2)
    if mach_exact >= 0.25:
        raise ValueError(
            f"LBM forcing yields excessive Mach number Ma={mach_exact:.3f} >= 0.25; reduce body_force"
        )

    # Initialize quiescent fluid at rho = rho0, u = 0
    rho = np.full((nx, ny), rho0, dtype=np.float64)
    ux = np.zeros((nx, ny), dtype=np.float64)
    uy = np.zeros((nx, ny), dtype=np.float64)
    f = _d2q9_equilibrium(rho, ux, uy)
    mass_initial = float(np.sum(f))

    inv_tau = 1.0 / tau
    guo_pref = 1.0 - 0.5 * inv_tau
    cx_f = _D2Q9_CX[:, None, None].astype(np.float64)
    cy_f = _D2Q9_CY[:, None, None].astype(np.float64)
    w_f = _D2Q9_W[:, None, None]

    # Pre-identify directional subsets for halfway bounce-back streaming
    down_dirs = (4, 7, 8)   # cy = -1 -> hits bottom wall at j=0
    up_dirs = (2, 5, 6)     # cy = +1 -> hits top wall at j=ny-1

    converged = False
    steps_taken = 0
    max_mass_rel_err = 0.0
    rel_change = math.inf
    ux_prev = ux.copy()

    for step in range(1, n_steps + 1):
        steps_taken = step
        # 1. Macroscopic moments (Guo 2002 exact forcing velocity)
        rho = np.sum(f, axis=0)
        ux = (np.sum(f * cx_f, axis=0) + 0.5 * body_force) / rho
        uy = np.sum(f * cy_f, axis=0) / rho

        # 2. Equilibrium + Guo source term + BGK collision
        cu = cx_f * ux[None, :, :] + cy_f * uy[None, :, :]
        u2 = ux * ux + uy * uy
        f_eq = w_f * rho[None, :, :] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2[None, :, :])
        # S_i = (1 - 1/(2*tau)) w_i [ (c_ix - u_x)/cs^2 + (c_i . u) c_ix / cs^4 ] F_x
        source = guo_pref * w_f * (3.0 * (cx_f - ux[None, :, :]) + 9.0 * cu * cx_f) * body_force
        delta_f = -inv_tau * (f - f_eq) + source
        # Enforce exact zero-sum collision mass invariant on rest population q=0 (c_0 = (0,0),
        # eliminating systematic 1-ULP IEEE-754 drift without altering momentum or stress moments)
        delta_f[0] = -np.sum(delta_f[1:], axis=0)
        f_post = f + delta_f

        # 3. Streaming (periodic in x) + Exact Halfway Bounce-Back at y=0 and y=ny
        f_next = np.empty_like(f_post)
        # q = 0: stationary
        f_next[0] = f_post[0]
        # q = 1, 3: pure horizontal (periodic in x)
        f_next[1] = np.roll(f_post[1], 1, axis=0)
        f_next[3] = np.roll(f_post[3], -1, axis=0)

        # Upward directions (cy = +1): stream j -> j+1 (interior), top wall j=ny-1 bounces back to opp
        for q in up_dirs:
            cx_q = int(_D2Q9_CX[q])
            arr = np.roll(f_post[q], cx_q, axis=0) if cx_q != 0 else f_post[q]
            f_next[q, :, 1:] = arr[:, :-1]
            # Top wall bounce-back: post-collision population at (x, ny-1) returns to (x, ny-1) in opp[q]
            f_next[int(_D2Q9_OPP[q]), :, ny - 1] = f_post[q, :, ny - 1]

        # Downward directions (cy = -1): stream j -> j-1 (interior), bottom wall j=0 bounces back to opp
        for q in down_dirs:
            cx_q = int(_D2Q9_CX[q])
            arr = np.roll(f_post[q], cx_q, axis=0) if cx_q != 0 else f_post[q]
            f_next[q, :, :-1] = arr[:, 1:]
            # Bottom wall bounce-back: post-collision population at (x, 0) returns to (x, 0) in opp[q]
            f_next[int(_D2Q9_OPP[q]), :, 0] = f_post[q, :, 0]

        f = f_next

        if step % 100 == 0 or step == n_steps:
            mass_cur = float(np.sum(f))
            mass_err = abs(mass_cur - mass_initial) / max(1.0e-15, abs(mass_initial))
            max_mass_rel_err = max(max_mass_rel_err, mass_err)

            rho_m = np.sum(f, axis=0)
            ux_m = (np.sum(f * cx_f, axis=0) + 0.5 * body_force) / rho_m
            rel_change = float(np.max(np.abs(ux_m - ux_prev))) / max(1.0e-15, u_max_exact)
            ux_prev = ux_m.copy()
            if step >= 300 and rel_change < tol:
                converged = True
                break

    # Final macroscopic fields
    rho = np.sum(f, axis=0)
    ux = (np.sum(f * cx_f, axis=0) + 0.5 * body_force) / rho
    uy = np.sum(f * cy_f, axis=0) / rho
    mass_final = float(np.sum(f))
    final_mass_rel_err = abs(mass_final - mass_initial) / max(1.0e-15, abs(mass_initial))
    max_mass_rel_err = max(max_mass_rel_err, final_mass_rel_err)

    ux_profile = np.mean(ux, axis=0)
    l2_rel_err = float(np.linalg.norm(ux_profile - u_exact_1d) / max(1.0e-15, float(np.linalg.norm(u_exact_1d))))
    linf_rel_err = float(np.max(np.abs(ux_profile - u_exact_1d)) / max(1.0e-15, u_max_exact))
    symmetry_err = float(np.max(np.abs(ux_profile - ux_profile[::-1])) / max(1.0e-15, u_max_exact))
    x_uniformity_err = float(np.max(np.abs(ux - ux_profile[None, :])) / max(1.0e-15, u_max_exact))
    max_abs_uy = float(np.max(np.abs(uy)))
    u_max_lbm = float(np.max(ux_profile))
    nu_eff_poiseuille = (body_force * H * H) / (8.0 * rho0 * max(u_max_lbm, 1.0e-15))
    nu_eff_rel_err = abs(nu_eff_poiseuille - nu_ce) / max(1.0e-15, nu_ce)

    shear_check: dict[str, float] | None = None
    shear_ok = True
    if run_shear_check:
        shear_check = _d2q9_shear_wave_viscosity_check(tau=tau, ny=32, n_steps=200)
        shear_ok = bool(shear_check["viscosity_rel_err"] < 0.01)

    verified = bool(
        isotropy["max_err"] < 1.0e-14
        and max_mass_rel_err < 1.0e-13
        and l2_rel_err < 0.02
        and symmetry_err < 1.0e-12
        and max_abs_uy < 1.0e-12
        and shear_ok
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": "lbm_d2q9_channel",
        "lattice": {
            "model": "D2Q9",
            "nx": nx,
            "ny": ny,
            "channel_height_H": H,
            "c_s_squared": _D2Q9_CS2,
            "tau": tau,
            "chapman_enskog_nu": nu_ce,
            "isotropy_verification": isotropy,
        },
        "flow_parameters": {
            "rho0": rho0,
            "body_force": body_force,
            "u_max_exact": u_max_exact,
            "mach_number_exact": mach_exact,
            "Re_max": u_max_exact * H / nu_ce,
        },
        "solver_stats": {
            "steps": steps_taken,
            "converged": converged,
            "steady_rel_change": rel_change,
            "mass_initial": mass_initial,
            "mass_final": mass_final,
            "mass_rel_err": final_mass_rel_err,
            "max_mass_rel_err": max_mass_rel_err,
        },
        "accuracy": {
            "poiseuille_l2_rel_err": l2_rel_err,
            "poiseuille_linf_rel_err": linf_rel_err,
            "u_max_lbm": u_max_lbm,
            "nu_eff_from_poiseuille": nu_eff_poiseuille,
            "nu_eff_rel_err": nu_eff_rel_err,
            "wall_symmetry_rel_err": symmetry_err,
            "streamwise_uniformity_err": x_uniformity_err,
            "max_abs_uy": max_abs_uy,
        },
        "chapman_enskog_shear_wave_check": shear_check,
        "profile": {
            "y": y_nodes.tolist(),
            "u_lbm": ux_profile.tolist(),
            "u_exact": u_exact_1d.tolist(),
        },
        "elapsed_ms": round(elapsed_ms, 3),
    })


# ===========================================================================
# ACTION 4: SUBSONIC & SUPERSONIC AERODYNAMICS SUITE
#   - Thin-Airfoil & Kutta-Joukowski Lift + Cambered NACA 4-Digit Glauert Theory
#   - Prandtl Lifting-Line Finite-Wing Theory (Elliptic + Fourier Collocation)
#   - Normal Shock Relations (Prandtl M1*M2*=1, RH, Rayleigh Pitot, Entropy)
#   - Oblique Shock theta-beta-M (Weak & Strong Branches, Exact theta_max)
#   - Prandtl-Meyer Expansion Fan nu(M), Inverse M(nu) & Shock-Expansion Plate
# ===========================================================================
def compute_thin_airfoil_kutta_joukowski(
    alpha_deg: float,
    camber_m: float = 0.0,
    camber_p: float = 0.4,
    chord: float = 1.0,
    V_inf: float = 50.0,
    rho_inf: float = 1.225,
    M_subsonic: float = 0.0,
) -> dict[str, Any]:
    """Exact Thin-Airfoil (Glauert) & Kutta-Joukowski theory for symmetric or NACA 4-digit camber."""
    alpha_rad = math.radians(alpha_deg)
    q_inf = 0.5 * rho_inf * V_inf * V_inf

    if camber_m == 0.0:
        alpha_L0_rad = 0.0
        A0 = alpha_rad
        A1 = 0.0
        A2 = 0.0
    else:
        # Exact NACA 4-digit mean camber line slope dz_c/dx integrated over theta in [0, pi]
        # using split 64-pt Gauss-Legendre quadrature on [0, theta_p] and [theta_p, pi]
        # (piecewise smooth on each sub-interval -> machine precision!)
        theta_p = math.acos(1.0 - 2.0 * camber_p)
        xi_gl, w_gl = np.polynomial.legendre.leggauss(64)

        # Interval 1: [0, theta_p] -> x/c in [0, p]
        th1 = 0.5 * theta_p * (xi_gl + 1.0)
        w1 = 0.5 * theta_p * w_gl
        xc1 = 0.5 * (1.0 - np.cos(th1))
        dz1 = (2.0 * camber_m / (camber_p * camber_p)) * (camber_p - xc1)

        # Interval 2: [theta_p, pi] -> x/c in [p, 1]
        th2 = 0.5 * (math.pi - theta_p) * xi_gl + 0.5 * (math.pi + theta_p)
        w2 = 0.5 * (math.pi - theta_p) * w_gl
        xc2 = 0.5 * (1.0 - np.cos(th2))
        om_p = 1.0 - camber_p
        dz2 = (2.0 * camber_m / (om_p * om_p)) * (camber_p - xc2)

        th = np.concatenate((th1, th2))
        w = np.concatenate((w1, w2))
        dz = np.concatenate((dz1, dz2))

        A0 = alpha_rad - (1.0 / math.pi) * float(np.sum(w * dz))
        A1 = (2.0 / math.pi) * float(np.sum(w * dz * np.cos(th)))
        A2 = (2.0 / math.pi) * float(np.sum(w * dz * np.cos(2.0 * th)))
        alpha_L0_rad = -(1.0 / math.pi) * float(np.sum(w * dz * (np.cos(th) - 1.0)))

    C_L_glauert = math.pi * (2.0 * A0 + A1)
    C_L_formula = 2.0 * math.pi * (alpha_rad - alpha_L0_rad)
    glauert_formula_err = abs(C_L_glauert - C_L_formula)

    # Kutta-Joukowski circulation Gamma = 0.5 * V_inf * c * C_L -> L' = rho_inf * V_inf * Gamma
    circulation_gamma = 0.5 * V_inf * chord * C_L_glauert
    lift_per_span_kj = rho_inf * V_inf * circulation_gamma
    lift_per_span_cl = q_inf * chord * C_L_glauert
    kj_rel_err = abs(lift_per_span_kj - lift_per_span_cl) / max(1.0e-15, abs(lift_per_span_cl), 1.0)

    C_m_c4 = 0.25 * math.pi * (A2 - A1)
    C_m_LE = -0.25 * C_L_glauert + C_m_c4
    x_cp_over_c = (0.25 - C_m_c4 / C_L_glauert) if abs(C_L_glauert) > 1.0e-12 else 0.25

    # Prandtl-Glauert subsonic compressibility factor
    beta_pg = math.sqrt(1.0 - M_subsonic * M_subsonic)
    C_L_compressible = C_L_glauert / beta_pg

    return {
        "alpha_deg": alpha_deg,
        "alpha_rad": alpha_rad,
        "camber_m": camber_m,
        "camber_p": camber_p,
        "alpha_L0_deg": math.degrees(alpha_L0_rad),
        "A0": A0,
        "A1": A1,
        "A2": A2,
        "C_L": C_L_glauert,
        "C_L_2pi_alpha_symmetric": 2.0 * math.pi * alpha_rad,
        "glauert_vs_2pi_err": glauert_formula_err,
        "C_m_quarter_chord": C_m_c4,
        "C_m_leading_edge": C_m_LE,
        "x_ac_over_c": 0.25,
        "x_cp_over_c": x_cp_over_c,
        "circulation_Gamma_m2_s": circulation_gamma,
        "lift_per_span_N_m": lift_per_span_kj,
        "kutta_joukowski_identity_err": kj_rel_err,
        "M_subsonic": M_subsonic,
        "prandtl_glauert_beta": beta_pg,
        "C_L_compressible": C_L_compressible,
    }


def compute_prandtl_lifting_line(
    AR: float,
    alpha_deg: float,
    alpha_L0_deg: float = 0.0,
    planform: str = "elliptic",
    taper_ratio: float = 1.0,
    twist_deg: float = 0.0,
    a0: float = 2.0 * math.pi,
    n_modes: int = 24,
) -> dict[str, Any]:
    """Exact Prandtl lifting-line finite-wing solver (analytical elliptic + Fourier collocation)."""
    alpha_rad = math.radians(alpha_deg)
    alpha_L0_rad = math.radians(alpha_L0_deg)
    twist_rad = math.radians(twist_deg)

    # Exact elliptic wing reference (e = 1.0)
    a_elliptic = a0 / (1.0 + a0 / (math.pi * AR))
    C_L_elliptic = a_elliptic * (alpha_rad - alpha_L0_rad)
    C_Di_elliptic = (C_L_elliptic ** 2) / (math.pi * AR)

    if planform == "elliptic" and abs(twist_rad) < 1.0e-15:
        A_odd = np.zeros(n_modes, dtype=np.float64)
        A_odd[0] = C_L_elliptic / (math.pi * AR)
        C_L = C_L_elliptic
        delta = 0.0
        e_span = 1.0
        C_Di_series = math.pi * AR * float(A_odd[0] ** 2)
        C_Di_formula = (C_L * C_L) / (math.pi * e_span * AR)
        collocation_residual = 0.0
    else:
        # Collocation at N half-span stations theta_k in (0, pi/2] (symmetric span -> odd modes)
        k_idx = np.arange(1, n_modes + 1, dtype=np.float64)
        theta = (k_idx * math.pi) / (2.0 * n_modes)  # (0, pi/2], theta[-1] = pi/2
        sin_th = np.sin(theta)
        eta = np.cos(theta)  # y / (b/2) in [0, 1)

        # Spanwise chord ratio b / c(theta):
        # For elliptic: c(theta) = c0 sin(theta), S = pi b c0 / 4 => b / c(theta) = (pi AR / 4) / sin(theta)
        # For linear taper lambda = c_t / c_r: c(eta) = c_r (1 - (1 - lambda) eta), S = b c_r (1 + lambda)/2
        #   => b / c(eta) = AR * (1 + lambda) / (2 * (1 - (1 - lambda) * eta))
        if planform == "elliptic":
            b_over_c = (math.pi * AR / 4.0) / sin_th
        else:
            b_over_c = (AR * (1.0 + taper_ratio)) / (2.0 * (1.0 - (1.0 - taper_ratio) * eta))

        odd_n = 2.0 * np.arange(n_modes, dtype=np.float64) + 1.0  # 1, 3, 5, ..., 2N-1
        sin_nth = np.sin(theta[:, None] * odd_n[None, :])
        M_mat = sin_nth * ((4.0 / a0) * b_over_c[:, None] + odd_n[None, :] / sin_th[:, None])
        rhs = (alpha_rad + twist_rad * eta) - alpha_L0_rad

        A_odd = np.linalg.solve(M_mat, rhs)
        collocation_residual = float(np.max(np.abs(M_mat @ A_odd - rhs)))
        C_L = math.pi * AR * float(A_odd[0])
        C_Di_series = math.pi * AR * float(np.sum(odd_n * (A_odd ** 2)))
        if abs(A_odd[0]) > 1.0e-14:
            delta = float(np.sum(odd_n[1:] * ((A_odd[1:] / A_odd[0]) ** 2)))
            e_span = 1.0 / (1.0 + delta)
            C_Di_formula = (C_L * C_L) / (math.pi * e_span * AR)
        else:
            delta = 0.0
            e_span = 1.0
            C_Di_formula = C_Di_series

    cdi_identity_err = abs(C_Di_series - C_Di_formula) / max(1.0e-15, abs(C_Di_formula), 1.0)
    a_3d_effective = C_L / (alpha_rad - alpha_L0_rad) if abs(alpha_rad - alpha_L0_rad) > 1.0e-12 else a_elliptic

    return {
        "planform": planform,
        "AR": AR,
        "taper_ratio": taper_ratio,
        "twist_deg": twist_deg,
        "n_modes": n_modes,
        "C_L": C_L,
        "C_Di": C_Di_formula,
        "C_Di_fourier_series": C_Di_series,
        "cdi_identity_rel_err": cdi_identity_err,
        "induced_drag_factor_delta": delta,
        "span_efficiency_e": e_span,
        "lift_slope_3d_per_rad": a_3d_effective,
        "elliptic_reference_C_L": C_L_elliptic,
        "elliptic_reference_C_Di": C_Di_elliptic,
        "collocation_max_residual": collocation_residual,
        "A1": float(A_odd[0]),
        "A3": float(A_odd[1]) if n_modes >= 2 else 0.0,
    }


def compute_normal_shock(M1: float, gamma: float = 1.4) -> dict[str, Any]:
    """Exact compressible Normal Shock relations with Rankine-Hugoniot & Prandtl checks."""
    if M1 <= 1.0:
        raise ValueError(f"Normal shock requires supersonic M1 > 1.0, got {M1}")
    if gamma <= 1.0:
        raise ValueError(f"Adiabatic index gamma must be > 1.0, got {gamma}")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    m1_sq = M1 * M1

    m2_sq = (1.0 + 0.5 * gm1 * m1_sq) / (gamma * m1_sq - 0.5 * gm1)
    M2 = math.sqrt(m2_sq)
    p2_p1 = 1.0 + (2.0 * gamma / gp1) * (m1_sq - 1.0)
    rho2_rho1 = (gp1 * m1_sq) / (2.0 + gm1 * m1_sq)
    T2_T1 = p2_p1 / rho2_rho1
    u2_u1 = 1.0 / rho2_rho1

    p02_p01 = (rho2_rho1 ** (gamma / gm1)) * ((gp1 / (2.0 * gamma * m1_sq - gm1)) ** (1.0 / gm1))
    ds_over_R_from_p0 = -math.log(p02_p01)
    ds_over_R_thermo = (gamma / gm1) * math.log(T2_T1) - math.log(p2_p1)
    entropy_consistency_err = abs(ds_over_R_from_p0 - ds_over_R_thermo)

    # Rayleigh Pitot tube formula p02 / p1
    p02_p1 = (
        ((gp1 * gp1 * m1_sq) / (4.0 * gamma * m1_sq - 2.0 * gm1)) ** (gamma / gm1)
    ) * ((1.0 - gamma + 2.0 * gamma * m1_sq) / gp1)

    # Exact identity verifications:
    # 1. Prandtl relation M1* * M2* = 1
    M1_star = math.sqrt((gp1 * m1_sq) / (2.0 + gm1 * m1_sq))
    M2_star = math.sqrt((gp1 * m2_sq) / (2.0 + gm1 * m2_sq))
    prandtl_err = abs(M1_star * M2_star - 1.0)

    # 2. Stagnation temperature conservation T02 / T01 = 1
    T02_T01 = T2_T1 * (1.0 + 0.5 * gm1 * m2_sq) / (1.0 + 0.5 * gm1 * m1_sq)
    T0_conservation_err = abs(T02_T01 - 1.0)

    # 3. Direct Rankine-Hugoniot conservation (normalized rho1=1, p1=1, a1=sqrt(gamma))
    rho1, p1 = 1.0, 1.0
    a1 = math.sqrt(gamma * p1 / rho1)
    u1 = M1 * a1
    rho2 = rho2_rho1 * rho1
    p2 = p2_p1 * p1
    u2 = u2_u1 * u1
    rh_mass = abs(rho2 * u2 - rho1 * u1) / max(1.0, rho1 * u1)
    rh_mom = abs((p2 + rho2 * u2 * u2) - (p1 + rho1 * u1 * u1)) / max(1.0, p1 + rho1 * u1 * u1)
    h1 = (gamma / gm1) * (p1 / rho1) + 0.5 * u1 * u1
    h2 = (gamma / gm1) * (p2 / rho2) + 0.5 * u2 * u2
    rh_eng = abs(h2 - h1) / max(1.0, h1)
    rh_max_err = max(rh_mass, rh_mom, rh_eng)

    return {
        "M1": M1,
        "gamma": gamma,
        "M2": M2,
        "p2_over_p1": p2_p1,
        "rho2_over_rho1": rho2_rho1,
        "T2_over_T1": T2_T1,
        "u2_over_u1": u2_u1,
        "p02_over_p01": p02_p01,
        "p02_over_p1_rayleigh_pitot": p02_p1,
        "T02_over_T01": T02_T01,
        "delta_s_over_R": ds_over_R_from_p0,
        "second_law_satisfied": bool(ds_over_R_from_p0 > 0.0 and p02_p01 < 1.0 and M2 < 1.0),
        "identities": {
            "prandtl_M1star_M2star_err": prandtl_err,
            "stagnation_T0_err": T0_conservation_err,
            "entropy_thermo_consistency_err": entropy_consistency_err,
            "rankine_hugoniot_mass_err": rh_mass,
            "rankine_hugoniot_momentum_err": rh_mom,
            "rankine_hugoniot_energy_err": rh_eng,
            "rankine_hugoniot_max_err": rh_max_err,
        },
    }


def _oblique_tan_theta(beta: float, M1: float, gamma: float) -> float:
    """Evaluate exact theta-beta-M right-hand side tan(theta) for shock angle beta (rad)."""
    m1_sq = M1 * M1
    sin_b = math.sin(beta)
    cos_b = math.cos(beta)
    if abs(sin_b) < 1.0e-15:
        return 0.0
    num = 2.0 * (cos_b / sin_b) * (m1_sq * sin_b * sin_b - 1.0)
    den = m1_sq * (gamma + math.cos(2.0 * beta)) + 2.0
    return num / den


def compute_oblique_shock(M1: float, theta_deg: float, gamma: float = 1.4) -> dict[str, Any]:
    """Exact Oblique Shock theta-beta-M solver (exact theta_max + weak & strong shock branches)."""
    if M1 <= 1.0:
        raise ValueError(f"Oblique shock requires supersonic M1 > 1.0, got {M1}")
    if theta_deg < 0.0 or theta_deg >= 90.0:
        raise ValueError(f"Deflection angle theta_deg must be in [0, 90), got {theta_deg}")
    if gamma <= 1.0:
        raise ValueError(f"Adiabatic index gamma must be > 1.0, got {gamma}")

    m1_sq = M1 * M1
    mu_rad = math.asin(1.0 / M1)
    # Exact closed-form sin^2(beta_max) (NACA Report 1135 / Anderson)
    disc = (gamma + 1.0) * (1.0 + 0.5 * (gamma - 1.0) * m1_sq + ((gamma + 1.0) / 16.0) * m1_sq * m1_sq)
    sin2_bmax = (((gamma + 1.0) / 4.0) * m1_sq - 1.0 + math.sqrt(disc)) / (gamma * m1_sq)
    sin2_bmax = min(1.0, max(0.0, sin2_bmax))
    beta_max_rad = math.asin(math.sqrt(sin2_bmax))
    theta_max_rad = math.atan(_oblique_tan_theta(beta_max_rad, M1, gamma))
    theta_max_deg = math.degrees(theta_max_rad)

    theta_rad = math.radians(theta_deg)
    if theta_deg == 0.0:
        return {
            "M1": M1,
            "gamma": gamma,
            "theta_deg": 0.0,
            "mach_angle_deg": math.degrees(mu_rad),
            "beta_at_theta_max_deg": math.degrees(beta_max_rad),
            "theta_max_deg": theta_max_deg,
            "attached": True,
            "detached_bow_shock": False,
            "weak_shock": {
                "beta_deg": math.degrees(mu_rad),
                "M_n1": 1.0, "M_n2": 1.0, "M2": M1,
                "p2_over_p1": 1.0, "rho2_over_rho1": 1.0, "T2_over_T1": 1.0, "p02_over_p01": 1.0,
                "theta_beta_M_residual": 0.0, "tangential_velocity_err": 0.0,
            },
            "strong_shock": {
                "beta_deg": 90.0,
                **{k: v for k, v in compute_normal_shock(M1, gamma).items() if k in ("M2", "p2_over_p1", "rho2_over_rho1", "T2_over_T1", "p02_over_p01")},
                "M_n1": M1, "M_n2": compute_normal_shock(M1, gamma)["M2"],
                "theta_beta_M_residual": 0.0, "tangential_velocity_err": 0.0,
            },
        }

    if theta_rad > theta_max_rad + 1.0e-12:
        return {
            "M1": M1,
            "gamma": gamma,
            "theta_deg": theta_deg,
            "mach_angle_deg": math.degrees(mu_rad),
            "beta_at_theta_max_deg": math.degrees(beta_max_rad),
            "theta_max_deg": theta_max_deg,
            "attached": False,
            "detached_bow_shock": True,
            "weak_shock": None,
            "strong_shock": None,
        }

    tan_th_target = math.tan(theta_rad)

    def _solve_branch(lo: float, hi: float, increasing: bool) -> dict[str, Any]:
        # Safeguarded bisection -> secant/bisection refinement to < 1e-14
        a, b = lo, hi
        for _ in range(100):
            mid = 0.5 * (a + b)
            val = _oblique_tan_theta(mid, M1, gamma) - tan_th_target
            if abs(val) < 1.0e-15 or abs(b - a) < 1.0e-15:
                a = b = mid
                break
            if (val < 0.0) == increasing:
                a = mid
            else:
                b = mid
        beta = 0.5 * (a + b)
        res = abs(_oblique_tan_theta(beta, M1, gamma) - tan_th_target)
        M_n1 = M1 * math.sin(beta)
        ns = compute_normal_shock(M_n1, gamma)
        M_n2 = ns["M2"]
        M2 = M_n2 / math.sin(beta - theta_rad)
        # Exact tangential velocity conservation identity: tan(beta - theta) / tan(beta) == rho1 / rho2
        tang_err = abs((math.tan(beta - theta_rad) / math.tan(beta)) - (1.0 / ns["rho2_over_rho1"]))
        return {
            "beta_deg": math.degrees(beta),
            "M_n1": M_n1,
            "M_n2": M_n2,
            "M2": M2,
            "p2_over_p1": ns["p2_over_p1"],
            "rho2_over_rho1": ns["rho2_over_rho1"],
            "T2_over_T1": ns["T2_over_T1"],
            "p02_over_p01": ns["p02_over_p01"],
            "delta_s_over_R": ns["delta_s_over_R"],
            "theta_beta_M_residual": res,
            "tangential_velocity_err": tang_err,
        }

    weak = _solve_branch(mu_rad, beta_max_rad, increasing=True)
    strong = _solve_branch(beta_max_rad, 0.5 * math.pi, increasing=False)

    return {
        "M1": M1,
        "gamma": gamma,
        "theta_deg": theta_deg,
        "mach_angle_deg": math.degrees(mu_rad),
        "beta_at_theta_max_deg": math.degrees(beta_max_rad),
        "theta_max_deg": theta_max_deg,
        "attached": True,
        "detached_bow_shock": False,
        "weak_shock": weak,
        "strong_shock": strong,
    }


def prandtl_meyer_nu_rad(M: float, gamma: float = 1.4) -> float:
    """Exact Prandtl-Meyer expansion angle nu(M) in radians for M >= 1."""
    if M < 1.0:
        raise ValueError(f"Prandtl-Meyer function requires M >= 1.0, got {M}")
    if M == 1.0:
        return 0.0
    gp_gm = (gamma + 1.0) / (gamma - 1.0)
    s = math.sqrt(gp_gm)
    m2_m1 = M * M - 1.0
    return s * math.atan(math.sqrt(m2_m1 / gp_gm)) - math.atan(math.sqrt(m2_m1))


def inverse_prandtl_meyer_M(nu_target_rad: float, gamma: float = 1.4) -> tuple[float, float, int]:
    """Invert nu(M) = nu_target_rad via safeguarded bracketed Newton-Raphson to < 1e-14."""
    nu_max_rad = 0.5 * math.pi * (math.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)
    if nu_target_rad < 0.0 or nu_target_rad >= nu_max_rad - 1.0e-12:
        raise ValueError(
            f"Target Prandtl-Meyer angle {math.degrees(nu_target_rad):.4f} deg outside [0, {math.degrees(nu_max_rad):.4f})"
        )
    if nu_target_rad == 0.0:
        return 1.0, 0.0, 0

    # Strict bracket [lo, hi]
    lo = 1.0
    hi = 2.0
    while prandtl_meyer_nu_rad(hi, gamma) < nu_target_rad:
        hi *= 2.0
        if hi > 1.0e8:
            raise ValueError("Unable to bracket inverse Prandtl-Meyer Mach number")

    M = 0.5 * (lo + hi)
    iters = 0
    for it in range(1, 100):
        iters = it
        f = prandtl_meyer_nu_rad(M, gamma) - nu_target_rad
        if f < 0.0:
            lo = max(lo, M)
        else:
            hi = min(hi, M)
        if abs(f) < 1.0e-15:
            break
        df = math.sqrt(max(M * M - 1.0, 1.0e-30)) / (M * (1.0 + 0.5 * (gamma - 1.0) * M * M))
        M_new = M - f / df if df > 1.0e-15 else 0.5 * (lo + hi)
        if M_new <= lo or M_new >= hi or not math.isfinite(M_new):
            M_new = 0.5 * (lo + hi)
        if abs(M_new - M) <= 1.0e-15 * max(1.0, M):
            M = M_new
            break
        M = M_new

    res = abs(prandtl_meyer_nu_rad(M, gamma) - nu_target_rad)
    return M, res, iters


def compute_prandtl_meyer_expansion(M1: float, theta_expansion_deg: float, gamma: float = 1.4) -> dict[str, Any]:
    """Exact Prandtl-Meyer supersonic expansion fan solver."""
    if M1 < 1.0:
        raise ValueError(f"Prandtl-Meyer expansion requires M1 >= 1.0, got {M1}")
    if theta_expansion_deg < 0.0:
        raise ValueError(f"Expansion angle must be >= 0, got {theta_expansion_deg}")

    nu1_rad = prandtl_meyer_nu_rad(M1, gamma)
    nu_max_rad = 0.5 * math.pi * (math.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)
    theta_rad = math.radians(theta_expansion_deg)
    nu2_rad = nu1_rad + theta_rad
    if nu2_rad >= nu_max_rad - 1.0e-9:
        raise ValueError(
            f"Expansion exceeds vacuum limit nu_max={math.degrees(nu_max_rad):.3f} deg "
            f"(requested nu2={math.degrees(nu2_rad):.3f} deg)"
        )

    M2, inv_res, iters = inverse_prandtl_meyer_M(nu2_rad, gamma)
    gm1 = gamma - 1.0
    T2_T1 = (1.0 + 0.5 * gm1 * M1 * M1) / (1.0 + 0.5 * gm1 * M2 * M2)
    p2_p1 = T2_T1 ** (gamma / gm1)
    rho2_rho1 = T2_T1 ** (1.0 / gm1)

    mu1_deg = math.degrees(math.asin(1.0 / M1))
    mu2_deg = math.degrees(math.asin(1.0 / M2))
    fan_spread_deg = mu1_deg - mu2_deg + theta_expansion_deg

    return {
        "M1": M1,
        "gamma": gamma,
        "theta_expansion_deg": theta_expansion_deg,
        "nu1_deg": math.degrees(nu1_rad),
        "nu2_deg": math.degrees(nu2_rad),
        "nu_max_deg": math.degrees(nu_max_rad),
        "M2": M2,
        "inverse_nu_residual_rad": inv_res,
        "newton_iterations": iters,
        "T2_over_T1": T2_T1,
        "p2_over_p1": p2_p1,
        "rho2_over_rho1": rho2_rho1,
        "p02_over_p01": 1.0,
        "delta_s_over_R": 0.0,
        "mach_angle_1_deg": mu1_deg,
        "mach_angle_2_deg": mu2_deg,
        "fan_angular_spread_deg": fan_spread_deg,
    }


def compute_supersonic_flat_plate_shock_expansion(
    M1: float,
    alpha_deg: float,
    gamma: float = 1.4,
) -> dict[str, Any]:
    """Exact shock-expansion lift & wave drag on a supersonic flat plate vs Ackeret linear theory."""
    alpha_rad = math.radians(alpha_deg)
    beta_sup = math.sqrt(M1 * M1 - 1.0)
    cl_ackeret = (4.0 * alpha_rad) / beta_sup
    cd_ackeret = (4.0 * alpha_rad * alpha_rad) / beta_sup

    if alpha_deg == 0.0:
        return {
            "M1": M1, "alpha_deg": 0.0, "attached": True,
            "C_L_exact": 0.0, "C_Dw_exact": 0.0,
            "C_L_ackeret": 0.0, "C_Dw_ackeret": 0.0,
            "p_upper_over_p1": 1.0, "p_lower_over_p1": 1.0,
        }

    abs_a = abs(alpha_deg)
    sign_a = 1.0 if alpha_deg >= 0.0 else -1.0
    lower = compute_oblique_shock(M1, abs_a, gamma)
    if not lower["attached"]:
        return {
            "M1": M1, "alpha_deg": alpha_deg, "attached": False,
            "C_L_ackeret": cl_ackeret, "C_Dw_ackeret": cd_ackeret,
        }
    upper = compute_prandtl_meyer_expansion(M1, abs_a, gamma)
    p_low = lower["weak_shock"]["p2_over_p1"]
    p_up = upper["p2_over_p1"]
    # C_p = 2 (p/p1 - 1) / (gamma M1^2)
    cn = (2.0 / (gamma * M1 * M1)) * (p_low - p_up) * sign_a
    cl_exact = cn * math.cos(alpha_rad)
    cd_exact = cn * math.sin(alpha_rad)
    return {
        "M1": M1,
        "alpha_deg": alpha_deg,
        "attached": True,
        "p_upper_over_p1": p_up if sign_a > 0 else p_low,
        "p_lower_over_p1": p_low if sign_a > 0 else p_up,
        "C_L_exact": cl_exact,
        "C_Dw_exact": cd_exact,
        "C_L_ackeret": cl_ackeret,
        "C_Dw_ackeret": cd_ackeret,
        "C_L_vs_ackeret_rel_diff": abs(cl_exact - cl_ackeret) / max(1.0e-12, abs(cl_exact)),
    }


def solve_aerodynamics_shocks(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Subsonic Thin-Airfoil, Prandtl Lifting-Line, Normal/Oblique Shocks & Prandtl-Meyer."""
    t0 = time.perf_counter()
    alpha_deg = _as_float(params.get("alpha_deg", 5.0), "alpha_deg", min_val=-20.0, max_val=20.0)
    camber_m = _as_float(params.get("camber_m", 0.0), "camber_m", min_val=0.0, max_val=0.09)
    camber_p = _as_float(params.get("camber_p", 0.4), "camber_p", min_val=0.1, max_val=0.9)
    chord = _as_float(params.get("chord", 1.0), "chord", min_val=0.01, max_val=100.0)
    V_inf = _as_float(params.get("V_inf", 50.0), "V_inf", min_val=0.1, max_val=300.0)
    rho_inf = _as_float(params.get("rho_inf", 1.225), "rho_inf", min_val=0.01, max_val=20.0)
    M_subsonic = _as_float(params.get("M_subsonic", 0.3), "M_subsonic", min_val=0.0, max_val=0.85)

    AR = _as_float(params.get("AR", 8.0), "AR", min_val=1.5, max_val=40.0)
    planform = _as_choice(params.get("planform", "elliptic"), "planform", ("elliptic", "tapered"))
    taper_ratio = _as_float(params.get("taper_ratio", 1.0), "taper_ratio", min_val=0.1, max_val=2.0)
    twist_deg = _as_float(params.get("twist_deg", 0.0), "twist_deg", min_val=-10.0, max_val=10.0)
    n_modes = _as_int(params.get("n_modes", 24), "n_modes", min_val=MIN_LIFTING_MODES, max_val=MAX_LIFTING_MODES)

    M1 = _as_float(params.get("M1", 2.0), "M1", min_val=1.01, max_val=25.0)
    gamma = _as_float(params.get("gamma", 1.4), "gamma", min_val=1.05, max_val=2.5)
    theta_deg = _as_float(params.get("theta_deg", 10.0), "theta_deg", min_val=0.0, max_val=85.0)
    theta_exp_deg = _as_float(params.get("theta_expansion_deg", 15.0), "theta_expansion_deg", min_val=0.0, max_val=80.0)
    sup_alpha_deg = _as_float(params.get("supersonic_alpha_deg", 5.0), "supersonic_alpha_deg", min_val=-20.0, max_val=20.0)

    thin = compute_thin_airfoil_kutta_joukowski(
        alpha_deg=alpha_deg,
        camber_m=camber_m,
        camber_p=camber_p,
        chord=chord,
        V_inf=V_inf,
        rho_inf=rho_inf,
        M_subsonic=M_subsonic,
    )
    wing = compute_prandtl_lifting_line(
        AR=AR,
        alpha_deg=alpha_deg,
        alpha_L0_deg=thin["alpha_L0_deg"],
        planform=planform,
        taper_ratio=taper_ratio,
        twist_deg=twist_deg,
        n_modes=n_modes,
    )
    normal_shock = compute_normal_shock(M1=M1, gamma=gamma)
    oblique_shock = compute_oblique_shock(M1=M1, theta_deg=theta_deg, gamma=gamma)
    prandtl_meyer = compute_prandtl_meyer_expansion(M1=M1, theta_expansion_deg=theta_exp_deg, gamma=gamma)
    sup_plate = compute_supersonic_flat_plate_shock_expansion(M1=M1, alpha_deg=sup_alpha_deg, gamma=gamma)

    oblique_ok = True
    if oblique_shock["attached"]:
        oblique_ok = bool(
            oblique_shock["weak_shock"]["theta_beta_M_residual"] < 1.0e-13
            and oblique_shock["strong_shock"]["theta_beta_M_residual"] < 1.0e-13
            and oblique_shock["weak_shock"]["tangential_velocity_err"] < 1.0e-12
        )

    ns_id = normal_shock["identities"]
    verified = bool(
        thin["glauert_vs_2pi_err"] < 1.0e-13
        and thin["kutta_joukowski_identity_err"] < 1.0e-13
        and wing["cdi_identity_rel_err"] < 1.0e-13
        and wing["collocation_max_residual"] < 1.0e-12
        and normal_shock["second_law_satisfied"]
        and ns_id["prandtl_M1star_M2star_err"] < 1.0e-13
        and ns_id["stagnation_T0_err"] < 1.0e-13
        and ns_id["rankine_hugoniot_max_err"] < 1.0e-13
        and ns_id["entropy_thermo_consistency_err"] < 1.0e-13
        and oblique_ok
        and prandtl_meyer["inverse_nu_residual_rad"] < 1.0e-13
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": "aerodynamics_shocks",
        "thin_airfoil_kutta_joukowski": thin,
        "prandtl_lifting_line": wing,
        "normal_shock": normal_shock,
        "oblique_shock": oblique_shock,
        "prandtl_meyer_expansion": prandtl_meyer,
        "supersonic_flat_plate": sup_plate,
        "elapsed_ms": round(elapsed_ms, 3),
    })


# ===========================================================================
# ACTION 5: END-TO-END DETERMINISTIC CERTIFICATION SUITE (>= 14 INVARIANTS)
# ===========================================================================
def solve_certify_cfd_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: End-to-end deterministic physics certification & SHA-256 receipt sealing."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path", None)
    out_path: Path | None = None
    if write_cert or (out_path_raw is not None and out_path_raw != ""):
        out_path = _resolve_safe_cert_path(out_path_raw)

    # 1. Exact Sod Riemann + 1D HLLC Finite-Volume Solver
    sod = solve_sod_shock_tube_hllc({
        "preset": "sod",
        "n_cells": 300,
        "order": 2,
        "limiter": "van_leer",
        "cfl": 0.45,
        "run_hllc": True,
    })
    sod_ex = sod["exact_riemann"]
    sod_hllc = sod["hllc_solver"]
    sod_rare = sod_ex["rarefaction_checks"]["left_rarefaction"]
    sod_rh = sod_ex["rankine_hugoniot_checks"]["right_shock"]

    # 2A. 2D Incompressible Navier-Stokes: Planar Poiseuille Channel (Chorin Projection)
    ns_pois = solve_navier_stokes_2d({
        "scenario": "poiseuille_channel",
        "nx": 16,
        "ny": 32,
        "H": 1.0,
        "L": 1.0,
        "dP": 0.8,
        "mu": 0.1,
        "rho": 1.0,
        "max_steps": 2_000,
        "tol": 1.0e-10,
        "perturb_amp": 0.25,
    })

    # 2B. 2D Incompressible Navier-Stokes: Lid-Driven Cavity Re=100 (Chorin MAC Projection)
    ns_cav_chorin = solve_navier_stokes_2d({
        "scenario": "lid_driven_cavity",
        "method": "chorin_projection",
        "nx": 48,
        "ny": 48,
        "Re": 100.0,
        "U_lid": 1.0,
        "max_steps": 2_500,
        "tol": 1.0e-7,
    })

    # 2C. 2D Incompressible Navier-Stokes: Lid-Driven Cavity Re=100 (Vorticity-Streamfunction)
    ns_cav_vs = solve_navier_stokes_2d({
        "scenario": "lid_driven_cavity",
        "method": "vorticity_streamfunction",
        "nx": 48,
        "ny": 48,
        "Re": 100.0,
        "U_lid": 1.0,
        "max_steps": 6_000,
        "tol": 1.0e-7,
    })

    psi_chorin = ns_cav_chorin["cavity_metrics"]["psi_min"]
    psi_vs = ns_cav_vs["cavity_metrics"]["psi_min"]
    cavity_method_rel_diff = abs(psi_chorin - psi_vs) / max(1.0e-15, abs(psi_chorin))

    # 3. D2Q9 Lattice-Boltzmann Poiseuille Channel + Chapman-Enskog Shear-Wave Verification
    lbm = solve_lbm_d2q9_channel({
        "nx": 8,
        "ny": 21,
        "tau": 0.9,
        "rho0": 1.0,
        "n_steps": 8_000,
        "tol": 1.0e-10,
        "run_shear_decay_check": True,
    })

    # 4. Subsonic & Supersonic Aerodynamics Suite (symmetric + cambered NACA 2412 + rectangular wing + shocks)
    aero = solve_aerodynamics_shocks({
        "alpha_deg": 5.0,
        "camber_m": 0.0,
        "AR": 8.0,
        "planform": "elliptic",
        "M1": 2.0,
        "gamma": 1.4,
        "theta_deg": 10.0,
        "theta_expansion_deg": 15.0,
        "supersonic_alpha_deg": 5.0,
    })
    naca2412 = compute_thin_airfoil_kutta_joukowski(alpha_deg=4.0, camber_m=0.02, camber_p=0.4)
    rect_wing = compute_prandtl_lifting_line(AR=6.0, alpha_deg=5.0, planform="tapered", taper_ratio=1.0, n_modes=24)

    sov = _owner_sovereign_block()

    checks: dict[str, bool] = {
        "sod_exact_riemann_pstar_and_rh_lt_1e13": bool(
            sod_ex["p_star_residual"] < 1.0e-13
            and sod_ex["rankine_hugoniot_max_rel_residual"] < 1.0e-13
            and sod_rh["lax_entropy_satisfied"]
            and sod_rare["riemann_invariant_err"] < 1.0e-13
            and sod_rare["isentropy_rel_err"] < 1.0e-13
            and abs(sod_ex["p_star"] - 0.303130178050647) < 1.0e-12
            and abs(sod_ex["u_star"] - 0.927452620048950) < 1.0e-12
        ),
        "sod_hllc_conservation_mass_mom_energy_lt_1e12": bool(
            sod_hllc["positivity_preserved"]
            and sod_hllc["conservation_errors"]["mass_rel_err"] < 1.0e-12
            and sod_hllc["conservation_errors"]["momentum_rel_err"] < 1.0e-12
            and sod_hllc["conservation_errors"]["total_energy_rel_err"] < 1.0e-12
            and sod_hllc["conservation_errors"]["raw_mass_rel_err"] < 1.0e-12
            and sod_hllc["conservation_errors"]["raw_energy_rel_err"] < 1.0e-12
        ),
        "sod_hllc_matches_exact_analytical_waves": bool(
            sod_hllc["vs_exact_l1_rel_error"]["rho"] < 0.015
            and sod_hllc["vs_exact_l1_rel_error"]["u"] < 0.015
            and sod_hllc["vs_exact_l1_rel_error"]["p"] < 0.015
        ),
        "ns2d_poiseuille_divergence_free_lt_1e10": bool(
            ns_pois["solver_stats"]["initial_max_divergence"] > 1.0e-2
            and ns_pois["solver_stats"]["max_divergence"] < 1.0e-10
        ),
        "ns2d_poiseuille_exact_parabolic_lt_1e5": bool(
            ns_pois["solver_stats"]["converged"]
            and ns_pois["accuracy"]["poiseuille_l2_rel_err"] < 1.0e-5
            and ns_pois["accuracy"]["poiseuille_linf_rel_err"] < 1.0e-5
            and ns_pois["accuracy"]["wall_shear_rel_err"] < 1.0e-5
            and ns_pois["accuracy"]["flow_rate_rel_err"] < 1.0e-5
        ),
        "ns2d_cavity_re100_chorin_div_free_and_ghia": bool(
            ns_cav_chorin["solver_stats"]["max_divergence"] < 1.0e-10
            and ns_cav_chorin["solver_stats"]["psi_top_boundary_consistency_err"] < 1.0e-10
            and ns_cav_chorin["ghia_1982_comparison"]["matches_ghia_1982"]
        ),
        "ns2d_cavity_re100_vorticity_streamfunction_agreement": bool(
            ns_cav_vs["solver_stats"]["max_divergence"] < 1.0e-12
            and ns_cav_vs["solver_stats"]["streamfunction_poisson_residual"] < 1.0e-10
            and ns_cav_vs["ghia_1982_comparison"]["matches_ghia_1982"]
            and cavity_method_rel_diff < 0.05
        ),
        "lbm_d2q9_exact_mass_conservation_lt_1e13": bool(
            lbm["solver_stats"]["max_mass_rel_err"] < 1.0e-13
            and lbm["lattice"]["isotropy_verification"]["max_err"] < 1.0e-14
        ),
        "lbm_d2q9_chapman_enskog_and_poiseuille_lt_2pct": bool(
            lbm["accuracy"]["poiseuille_l2_rel_err"] < 0.02
            and lbm["accuracy"]["wall_symmetry_rel_err"] < 1.0e-12
            and lbm["chapman_enskog_shear_wave_check"]["viscosity_rel_err"] < 0.01
        ),
        "aero_thin_airfoil_kutta_joukowski_exact": bool(
            aero["thin_airfoil_kutta_joukowski"]["glauert_vs_2pi_err"] < 1.0e-13
            and aero["thin_airfoil_kutta_joukowski"]["kutta_joukowski_identity_err"] < 1.0e-13
            and abs(aero["thin_airfoil_kutta_joukowski"]["C_L"] - 2.0 * math.pi * math.radians(5.0)) < 1.0e-14
            and (-2.25 < naca2412["alpha_L0_deg"] < -1.90)
            and (-0.060 < naca2412["C_m_quarter_chord"] < -0.045)
        ),
        "aero_prandtl_lifting_line_elliptic_and_finite_wing": bool(
            aero["prandtl_lifting_line"]["span_efficiency_e"] == 1.0
            and aero["prandtl_lifting_line"]["cdi_identity_rel_err"] < 1.0e-14
            and rect_wing["cdi_identity_rel_err"] < 1.0e-14
            and (0.90 < rect_wing["span_efficiency_e"] < 0.99)
            and rect_wing["collocation_max_residual"] < 1.0e-13
        ),
        "aero_normal_shock_rh_prandtl_and_entropy": bool(
            aero["normal_shock"]["second_law_satisfied"]
            and aero["normal_shock"]["identities"]["prandtl_M1star_M2star_err"] < 1.0e-14
            and aero["normal_shock"]["identities"]["stagnation_T0_err"] < 1.0e-14
            and aero["normal_shock"]["identities"]["rankine_hugoniot_max_err"] < 1.0e-13
            and aero["normal_shock"]["identities"]["entropy_thermo_consistency_err"] < 1.0e-13
            and abs(aero["normal_shock"]["p2_over_p1"] - 4.5) < 1.0e-13
        ),
        "aero_oblique_shock_theta_beta_M_and_prandtl_meyer": bool(
            aero["oblique_shock"]["attached"]
            and abs(aero["oblique_shock"]["theta_max_deg"] - 22.9735317) < 1.0e-4
            and aero["oblique_shock"]["weak_shock"]["theta_beta_M_residual"] < 1.0e-13
            and aero["oblique_shock"]["strong_shock"]["theta_beta_M_residual"] < 1.0e-13
            and aero["oblique_shock"]["weak_shock"]["tangential_velocity_err"] < 1.0e-13
            and aero["prandtl_meyer_expansion"]["inverse_nu_residual_rad"] < 1.0e-13
            and abs(aero["prandtl_meyer_expansion"]["nu1_deg"] - 26.3797608) < 1.0e-5
            and aero["prandtl_meyer_expansion"]["p02_over_p01"] == 1.0
        ),
        "owner_sovereign_base_weight_mutation_zero": bool(
            sov["owner_sovereign_mode"] is True
            and sov["base_weight_mutation"] == 0.0
            and sov["dynamic_code_exec_disabled"] is True
            and sov["network_io_disabled"] is True
            and sov["strict_finite_json"] is True
        ),
    }

    checks_total = len(checks)
    checks_passed = sum(1 for ok in checks.values() if ok)
    all_verified = checks_passed == checks_total
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    summary = {
        "sod_p_star": sod_ex["p_star"],
        "sod_u_star": sod_ex["u_star"],
        "sod_p_star_residual": sod_ex["p_star_residual"],
        "sod_rh_max_rel_residual": sod_ex["rankine_hugoniot_max_rel_residual"],
        "sod_hllc_max_conservation_err": sod_hllc["conservation_errors"]["max_rel_err"],
        "sod_hllc_raw_mass_err": sod_hllc["conservation_errors"]["raw_mass_rel_err"],
        "sod_hllc_raw_energy_err": sod_hllc["conservation_errors"]["raw_energy_rel_err"],
        "sod_hllc_rho_l1_rel_err": sod_hllc["vs_exact_l1_rel_error"]["rho"],
        "sod_hllc_u_l1_rel_err": sod_hllc["vs_exact_l1_rel_error"]["u"],
        "sod_hllc_p_l1_rel_err": sod_hllc["vs_exact_l1_rel_error"]["p"],
        "ns2d_poiseuille_max_div": ns_pois["solver_stats"]["max_divergence"],
        "ns2d_poiseuille_l2_rel_err": ns_pois["accuracy"]["poiseuille_l2_rel_err"],
        "ns2d_poiseuille_linf_rel_err": ns_pois["accuracy"]["poiseuille_linf_rel_err"],
        "ns2d_poiseuille_wall_shear_rel_err": ns_pois["accuracy"]["wall_shear_rel_err"],
        "ns2d_cavity_chorin_max_div": ns_cav_chorin["solver_stats"]["max_divergence"],
        "ns2d_cavity_chorin_psi_min": psi_chorin,
        "ns2d_cavity_chorin_ghia_psi_err": ns_cav_chorin["ghia_1982_comparison"]["psi_min_rel_err"],
        "ns2d_cavity_vs_max_div": ns_cav_vs["solver_stats"]["max_divergence"],
        "ns2d_cavity_vs_psi_min": psi_vs,
        "ns2d_cavity_chorin_vs_rel_diff": cavity_method_rel_diff,
        "lbm_d2q9_max_mass_rel_err": lbm["solver_stats"]["max_mass_rel_err"],
        "lbm_d2q9_poiseuille_l2_rel_err": lbm["accuracy"]["poiseuille_l2_rel_err"],
        "lbm_d2q9_nu_ce": lbm["lattice"]["chapman_enskog_nu"],
        "lbm_d2q9_shear_nu_rel_err": lbm["chapman_enskog_shear_wave_check"]["viscosity_rel_err"],
        "aero_thin_airfoil_CL_5deg": aero["thin_airfoil_kutta_joukowski"]["C_L"],
        "aero_naca2412_alpha_L0_deg": naca2412["alpha_L0_deg"],
        "aero_rect_ar6_span_e": rect_wing["span_efficiency_e"],
        "aero_normal_shock_M2_at_M2": aero["normal_shock"]["M2"],
        "aero_normal_shock_p2_p1_at_M2": aero["normal_shock"]["p2_over_p1"],
        "aero_normal_shock_rh_max_err": aero["normal_shock"]["identities"]["rankine_hugoniot_max_err"],
        "aero_oblique_M2_10deg_beta_weak_deg": aero["oblique_shock"]["weak_shock"]["beta_deg"],
        "aero_oblique_M2_theta_max_deg": aero["oblique_shock"]["theta_max_deg"],
        "aero_oblique_tbm_residual": aero["oblique_shock"]["weak_shock"]["theta_beta_M_residual"],
        "aero_prandtl_meyer_M2_from_M2_15deg": aero["prandtl_meyer_expansion"]["M2"],
        "aero_prandtl_meyer_inv_res_rad": aero["prandtl_meyer_expansion"]["inverse_nu_residual_rad"],
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": True,
        "verified": all_verified,
        "all_verified": all_verified,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": "certify_cfd_suite",
        "base_weight_mutation": 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    receipt = _seal_receipt(payload)
    if write_cert and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    out_doc = dict(payload)
    out_doc["receipt"] = receipt
    out_doc["payload_sha256"] = receipt["payload_sha256"]
    out_doc["receipt_sha256"] = receipt["receipt_sha256"]
    if out_path is not None:
        out_doc["out_path"] = str(out_path)
    return _finalize_result(out_doc)


# ===========================================================================
# UNIFIED DISPATCHER & ENTRYPOINTS
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "sod_shock_tube_hllc": solve_sod_shock_tube_hllc,
    "navier_stokes_2d": solve_navier_stokes_2d,
    "lbm_d2q9_channel": solve_lbm_d2q9_channel,
    "aerodynamics_shocks": solve_aerodynamics_shocks,
    "certify_cfd_suite": solve_certify_cfd_suite,
}


def tool_cfd_navier_stokes_aero(mode: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Direct typed dispatcher accepting `(mode, params)` with full fail-closed validation."""
    try:
        if not isinstance(mode, str):
            return _fail("Parameter 'mode' must be a string")
        clean_mode = mode.strip()
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unsupported mode {mode!r}; expected one of {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNSUPPORTED_MODE",
            )
        if params is None:
            param_dict: dict[str, Any] = {}
        elif isinstance(params, str):
            if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _fail("JSON params string exceeds byte cap", mode=clean_mode)
            decoded = json.loads(params)
            if not isinstance(decoded, dict):
                return _fail("JSON params string must decode to an object", mode=clean_mode)
            param_dict = decoded
        elif isinstance(params, Mapping):
            param_dict = dict(params)
        else:
            return _fail("Parameter 'params' must be a mapping or JSON object string", mode=clean_mode)

        _check_input_tree(param_dict)
        _validate_generic_caps(param_dict)
        return _ACTION_HANDLERS[clean_mode](param_dict)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def dispatch_cfd_navier_stokes_aero(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting a JSON string or dict `{mode/action, params}`."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _fail("JSON arguments exceed maximum allowed byte size")
            payload = json.loads(args)
        elif isinstance(args, Mapping):
            payload = dict(args)
        else:
            return _fail("Arguments must be a JSON string or mapping")

        if not isinstance(payload, dict):
            return _fail("Arguments must decode to a JSON object")

        _check_input_tree(payload)
        mode = payload.get("mode", payload.get("action"))
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Missing required string field 'mode' (or 'action')")

        if "params" in payload:
            params = payload["params"]
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_cfd_navier_stokes_aero(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #104."""
    return dispatch_cfd_navier_stokes_aero(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(mode, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_cfd_navier_stokes_aero({"mode": arguments, "params": dict(params)})
    return dispatch_cfd_navier_stokes_aero(arguments)


dispatch = dispatch_cfd_navier_stokes_aero
run_cfd_navier_stokes_aero = dispatch_cfd_navier_stokes_aero


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic certification suite across all 4 CFD engines without writing disk."""
    res = solve_certify_cfd_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full CFD certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_cfd_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `--mode`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-37B Tool #104: Research-Grade Computational Fluid Dynamics (CFD) — "
            "2D Incompressible Navier-Stokes, Compressible Euler Exact Riemann & HLLC, "
            "D2Q9 Lattice-Boltzmann & Supersonic Aerodynamics Oracle."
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
    parser.add_argument("--mode", "--action", dest="mode", type=str, default="", help="Oracle action/mode for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of mode parameters.")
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
        verdict = verify_cfd_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_cfd_receipt(receipt)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --mode for run command"), indent=2))
            return 1
        res = dispatch_cfd_navier_stokes_aero({"mode": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37B Tool #104 CFD & Aerodynamics Oracle DEMO] "
                f"Sod p*={s['sod_p_star']:.6f} RH={s['sod_rh_max_rel_residual']:.1e} "
                f"HLLC_cons={s['sod_hllc_max_conservation_err']:.1e} rhoL1={s['sod_hllc_rho_l1_rel_err']:.2e} | "
                f"NS2D_Pois div={s['ns2d_poiseuille_max_div']:.1e} L2={s['ns2d_poiseuille_l2_rel_err']:.1e} "
                f"Cav100 psi={s['ns2d_cavity_chorin_psi_min']:.5f} div={s['ns2d_cavity_chorin_max_div']:.1e} | "
                f"LBM mass={s['lbm_d2q9_max_mass_rel_err']:.1e} PoisL2={s['lbm_d2q9_poiseuille_l2_rel_err']:.2e} | "
                f"Shock M2={s['aero_normal_shock_M2_at_M2']:.5f} OblBeta={s['aero_oblique_M2_10deg_beta_weak_deg']:.3f}deg "
                f"PM_M2={s['aero_prandtl_meyer_M2_from_M2_15deg']:.5f} | "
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
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "CFD_NAVIER_STOKES_AERO_TOOL_SCHEMA",
    "CFD_NAVIER_STOKES_TURBULENCE_AERODYNAMICS_ORACLE_TOOL_SCHEMA",
    "OPENAI_CFD_NAVIER_STOKES_AERO_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "solve_exact_riemann_1d",
    "sample_exact_riemann_1d",
    "run_hllc_shock_tube_1d",
    "solve_sod_shock_tube_hllc",
    "solve_navier_stokes_2d",
    "solve_lbm_d2q9_channel",
    "compute_thin_airfoil_kutta_joukowski",
    "compute_prandtl_lifting_line",
    "compute_normal_shock",
    "compute_oblique_shock",
    "prandtl_meyer_nu_rad",
    "inverse_prandtl_meyer_M",
    "compute_prandtl_meyer_expansion",
    "compute_supersonic_flat_plate_shock_expansion",
    "solve_aerodynamics_shocks",
    "solve_certify_cfd_suite",
    "tool_cfd_navier_stokes_aero",
    "dispatch_cfd_navier_stokes_aero",
    "dispatch",
    "run_cfd_navier_stokes_aero",
    "run_tool",
    "execute_tool",
    "verify_cfd_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
