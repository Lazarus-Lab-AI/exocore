#!/usr/bin/env python3
"""Wave-50E — Tool #141 / Super-Engine #95: Chebyshev Spectral Collocation &
Finite-Volume Godunov/HLLC/WENO5 Conservation PDE Witness Oracle
(`pde_conservation_godunov_weno_and_spectral_chebyshev_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic PDE Subsystems (Zero Stubs):
  1. `chebyshev_spectral_bvp_collocation`:
     Full Trefethen Chebyshev-Gauss-Lobatto differentiation matrix D_N
     (trigonometric off-diagonals + negative-sum diagonal) solving 1D linear,
     Helmholtz, and variable-coefficient reaction-diffusion BVPs
     (u'' + a(x) u' + b(x) u = f(x) with Dirichlet/Neumann/Robin BCs) AND 2D
     tensor-product Poisson/Helmholtz BVPs via Kronecker operators. Verifies
     exponential spectral convergence (< 1e-12 max error at N = 20 on smooth
     problems), Chebyshev coefficient decay, and independent collocation
     residual ||L u - f||_inf < 1e-11.

  2. `godunov_burgers_tvd_shock_witness`:
     Exact conservative finite-volume Godunov exact-Riemann solver + 2nd-order
     MUSCL/minmod (plus MC/superbee) TVD slope limiter with SSP-RK2 time
     integration for inviscid Burgers equation u_t + (0.5 u^2)_x = 0, verifying
     machine-precision discrete mass conservation (< 1e-13), exact Rankine-
     Hugoniot shock speed s = 0.5*(u_L + u_R) tracking, strict Total Variation
     Diminishing property TV(u^{n+1}) <= TV(u^n) + 1e-13 at every step,
     discrete quadratic entropy dissipation, and entropy-satisfying transonic
     rarefaction waves (zero unphysical expansion shocks).

  3. `euler_1d_hllc_sod_shock_tube`:
     Exact 1D compressible Euler equations (rho, rho*u, E) conservative finite-
     volume solver with HLLC approximate Riemann solver (Einfeldt-Roe wave
     speeds + exact contact speed S_*) and positivity-preserving MUSCL/minmod
     SSP-RK2 reconstruction on Sod's shock tube and general 1D Riemann states,
     independently verifying exact mass/momentum/energy conservation (< 1e-12),
     strict positivity (rho > 0, p > 0 at every cell & step), and exact cross-
     checking against an independent Newton-Raphson exact analytical Euler
     Riemann solver (Toro Ch. 4).

  4. `von_neumann_cfl_stability_analyzer`:
     Exact discrete Fourier amplification factor |G(k)| analyzer for FTCS,
     Lax-Friedrichs, Lax-Wendroff, Upwind, and Crank-Nicolson schemes across
     advection, diffusion, and advection-diffusion PDEs. Computes exact closed-
     form analytical |G|_max and argmax wavenumber k*, dense Fourier grid
     cross-check, and direct empirical finite-difference stencil evolution of
     the worst-case Fourier mode k* verifying parity to < 1e-12.

  5. `weno5_smooth_and_shock_flux_audit`:
     5th-order Jiang-Shu WENO5 (plus optional WENO5-Z) flux reconstruction
     verifier proving exact 5th-order convergence slope (>= 4.7) on smooth sine
     waves (both spatial flux-derivative operator and full SSP-RK3 time-evolved
     advection with dt ~ dx^(5/3)) AND oscillation-free non-overshoot capture
     across step discontinuities with direct comparison against unlimited
     5th-order linear upwind Gibbs overshoot.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "pde_conservation_godunov_weno_and_spectral_chebyshev_oracle"`
  - `TOOL_NUMBER = 141`, `ENGINE_NUMBER = 95`
  - `SCHEMA_VERSION = "exocore.pde_godunov_chebyshev.v1"`
  - `dispatch_pde_godunov_chebyshev_oracle(payload)` & `PDE_GODUNOV_CHEBYSHEV_SCHEMA`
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
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "pde_conservation_godunov_weno_and_spectral_chebyshev_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-50E"
TOOL_NUMBER = 141
ENGINE_NUMBER = 95
SUPER_ENGINE_NUMBER = 95
ENGINE_ID = "super_engine_95"
SCHEMA_VERSION = "exocore.pde_godunov_chebyshev.v1"
RECEIPT_SCHEMA_VERSION = "exocore.pde_godunov_chebyshev_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "pde_godunov_chebyshev_cert.json"
DEFAULT_SEED = 20265095

VALID_ACTIONS: tuple[str, ...] = (
    "chebyshev_spectral_bvp_collocation",
    "godunov_burgers_tvd_shock_witness",
    "euler_1d_hllc_sod_shock_tube",
    "von_neumann_cfl_stability_analyzer",
    "weno5_smooth_and_shock_flux_audit",
    "certify_pde_godunov_chebyshev_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation so fuzzer never hangs
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ABS_NUM = 1.0e8

# PDE-specific strict compute caps
MIN_CHEB_1D_N = 4
MAX_CHEB_1D_N = 128
MAX_CHEB_SWEEP_LEN = 8
MIN_CHEB_2D_N = 4
MAX_CHEB_2D_N = 32
MAX_POLY_DEGREE = 12

MIN_FV_CELLS = 16
MAX_FV_CELLS = 800
MAX_FV_STEPS = 4_000
MAX_BURGERS_T = 5.0
MAX_EULER_T = 2.0

MIN_VN_GRID = 64
MAX_VN_GRID = 4_096
MAX_VN_EMPIRICAL_N = 256
MAX_VN_EMPIRICAL_STEPS = 20

MIN_WENO_CELLS = 16
MAX_WENO_CELLS = 256
MAX_WENO_SWEEP_LEN = 6
MAX_WENO_STEPS = 6_000
MAX_WENO_T = 2.0

ZERO_TOL = 1.0e-13
_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_refuse": False,
    "can_override_owner": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class PDEOracleError(ValueError):
    """Fail-closed validation or mathematical domain error for Tool #141."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping matches Owner-Sovereign invariants."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if not isinstance(val, bool) or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            fval = float(val)
            if not math.isfinite(fval) or fval != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Input Sanitization, Validation & RFC-8259 Finite JSON Helpers
# ---------------------------------------------------------------------------


def _clean_float(x: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise PDEOracleError(f"Non-finite numeric value encountered: {x!r}.")
    return 0.0 if fx == 0.0 else fx


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy types to native finite JSON-safe Python values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise PDEOracleError(f"Unsupported value type for strict JSON output: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(
        clean,
        allow_nan=False,
        sort_keys=sort_keys,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    )


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message)[:1024],
        "error_code": str(code),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "engine_id": ENGINE_ID,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative fail-closed validator for depth, node count, strings, and finite numbers."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise PDEOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise PDEOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_ABS_NUM:
                raise PDEOracleError(f"Integer magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise PDEOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise PDEOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise PDEOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise PDEOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise PDEOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise PDEOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise PDEOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise PDEOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise PDEOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise PDEOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PDEOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PDEOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise PDEOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PDEOracleError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise PDEOracleError(f"Parameter '{name}' must be finite.")
    if abs(fval) > MAX_ABS_NUM:
        raise PDEOracleError(f"Parameter '{name}' exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
    if lo is not None and fval < lo:
        raise PDEOracleError(f"Parameter '{name}'={fval} must be >= {lo}.")
    if hi is not None and fval > hi:
        raise PDEOracleError(f"Parameter '{name}'={fval} must be <= {hi}.")
    if strict_lo is not None and fval <= strict_lo:
        raise PDEOracleError(f"Parameter '{name}'={fval} must be > {strict_lo}.")
    if strict_hi is not None and fval >= strict_hi:
        raise PDEOracleError(f"Parameter '{name}'={fval} must be < {strict_hi}.")
    return _clean_float(fval)


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise PDEOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise PDEOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _assert_domain(val: Any, name: str, *, min_width: float = 1.0e-6, max_width: float = 1.0e4) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise PDEOracleError(f"Parameter '{name}' must be a 2-element interval [lo, hi].")
    lo = _assert_float(val[0], f"{name}[0]", lo=-1.0e4, hi=1.0e4)
    hi = _assert_float(val[1], f"{name}[1]", lo=-1.0e4, hi=1.0e4)
    width = hi - lo
    if width < min_width or width > max_width:
        raise PDEOracleError(
            f"Domain '{name}'=[{lo}, {hi}] must have width in [{min_width}, {max_width}]."
        )
    return lo, hi


def _assert_float_array(val: Any, expected_len: int, name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != expected_len:
        raise PDEOracleError(f"Parameter '{name}' must be a sequence of length {expected_len}.")
    arr = np.empty(expected_len, dtype=np.float64)
    for i, item in enumerate(val):
        arr[i] = _assert_float(item, f"{name}[{i}]")
    return arr


def _eval_poly_array(coeffs: Sequence[Any], x: np.ndarray, name: str) -> np.ndarray:
    """Evaluate polynomial c_0 + c_1 x + c_2 x^2 + ... on x via Horner's method."""
    if not isinstance(coeffs, (list, tuple)) or len(coeffs) == 0 or len(coeffs) > MAX_POLY_DEGREE + 1:
        raise PDEOracleError(f"Polynomial '{name}' must have 1..{MAX_POLY_DEGREE + 1} coefficients.")
    c = [_assert_float(v, f"{name}[{i}]") for i, v in enumerate(coeffs)]
    out = np.zeros_like(x, dtype=np.float64)
    for coeff in reversed(c):
        out = out * x + coeff
    return out


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise PDEOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise PDEOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise PDEOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise PDEOracleError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise PDEOracleError("Output receipt path must end with '.json'.")
    return resolved


def _subsample_list(arr: np.ndarray, max_points: int = 65) -> list[float]:
    """Deterministic bounded profile preview keeping endpoints intact."""
    n = int(arr.size)
    if n <= max_points:
        return [_clean_float(float(v)) for v in arr]
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    return [_clean_float(float(arr[i])) for i in idx]


# ---------------------------------------------------------------------------
# 1. Chebyshev Spectral Collocation BVP Solver (1D & 2D Tensor-Product)
# ---------------------------------------------------------------------------


def chebyshev_diff_matrix(n: int, x_min: float = -1.0, x_max: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Trefethen Chebyshev-Gauss-Lobatto nodes and D, D^2 on [x_min, x_max].

    Nodes are ordered ascending: x_0 = x_min < x_1 < ... < x_N = x_max where
    xi_j = -cos(pi * j / N) on [-1, 1]. Uses the exact trigonometric difference
    identity xi_i - xi_j = 2 sin((theta_i + theta_j)/2) sin((theta_i - theta_j)/2)
    plus Baltensperger-Trummer / Trefethen negative-sum diagonal stabilization.
    """
    n_i = _assert_int_range(n, MIN_CHEB_1D_N, MAX_CHEB_1D_N, "n")
    width = x_max - x_min
    if width <= 0.0:
        raise PDEOracleError("Chebyshev domain requires x_max > x_min.")

    j = np.arange(n_i + 1, dtype=np.float64)
    theta = (math.pi * j) / float(n_i)
    xi = -np.cos(theta)
    xi[0] = -1.0
    xi[-1] = 1.0

    c = np.ones(n_i + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    signs = np.where((np.arange(n_i + 1) % 2) == 0, 1.0, -1.0)
    c_signed = c * signs

    # Exact cancellation-free pairwise node differences: xi_i - xi_j
    th_i = theta[:, None]
    th_j = theta[None, :]
    diff_xi = 2.0 * np.sin(0.5 * (th_i + th_j)) * np.sin(0.5 * (th_i - th_j))
    np.fill_diagonal(diff_xi, 1.0)

    d_xi = np.outer(c_signed, 1.0 / c_signed) / diff_xi
    np.fill_diagonal(d_xi, 0.0)
    # Exact negative-sum trick ensures D * 1 == 0 to machine precision
    d_xi[np.diag_indices(n_i + 1)] = -np.sum(d_xi, axis=1)

    d2_xi = d_xi @ d_xi
    # Enforce exact D2 * 1 == 0 via negative-sum diagonal cleanup
    d2_off = d2_xi.copy()
    np.fill_diagonal(d2_off, 0.0)
    d2_xi[np.diag_indices(n_i + 1)] = -np.sum(d2_off, axis=1)

    scale = 2.0 / width
    x = 0.5 * (x_min + x_max) + 0.5 * width * xi
    x[0] = x_min
    x[-1] = x_max
    d1 = scale * d_xi
    d2 = (scale * scale) * d2_xi
    return x, d1, d2


def _chebyshev_modal_coeffs(u: np.ndarray) -> np.ndarray:
    """Compute Chebyshev expansion coefficients a_k (u(xi) = sum a_k T_k(xi)) via DCT-I."""
    n = u.size - 1
    # Ascending nodes xi_j = -cos(pi*j/N); flip to Trefethen descending cos(pi*j/N)
    u_desc = u[::-1]
    k = np.arange(n + 1, dtype=np.float64)
    j = np.arange(n + 1, dtype=np.float64)
    w = np.ones(n + 1, dtype=np.float64)
    w[0] = 0.5
    w[-1] = 0.5
    cos_mat = np.cos(math.pi * np.outer(k, j) / float(n))
    coeffs = (2.0 / float(n)) * (cos_mat @ (w * u_desc))
    coeffs[0] *= 0.5
    coeffs[-1] *= 0.5
    return coeffs


def _parse_1d_bc(bc_obj: Any, name: str) -> tuple[float, float, float, str]:
    """Parse 1D BC dict: alpha * u + beta * u' = value."""
    if not isinstance(bc_obj, Mapping):
        raise PDEOracleError(f"Boundary condition '{name}' must be an object.")
    _validate_allowed_keys(bc_obj, frozenset({"type", "alpha", "beta", "value"}), name)
    bc_type = _assert_str_choice(bc_obj.get("type", "dirichlet"), ("dirichlet", "neumann", "robin"), f"{name}.type")
    val = _assert_float(bc_obj.get("value", 0.0), f"{name}.value")
    if bc_type == "dirichlet":
        alpha = _assert_float(bc_obj.get("alpha", 1.0), f"{name}.alpha")
        beta = _assert_float(bc_obj.get("beta", 0.0), f"{name}.beta")
        if abs(beta) > 0.0 or abs(alpha) < 1.0e-12:
            raise PDEOracleError(f"Dirichlet BC '{name}' requires alpha != 0 and beta == 0.")
    elif bc_type == "neumann":
        alpha = _assert_float(bc_obj.get("alpha", 0.0), f"{name}.alpha")
        beta = _assert_float(bc_obj.get("beta", 1.0), f"{name}.beta")
        if abs(alpha) > 0.0 or abs(beta) < 1.0e-12:
            raise PDEOracleError(f"Neumann BC '{name}' requires alpha == 0 and beta != 0.")
    else:
        alpha = _assert_float(bc_obj.get("alpha", 1.0), f"{name}.alpha")
        beta = _assert_float(bc_obj.get("beta", 1.0), f"{name}.beta")
        if abs(alpha) + abs(beta) < 1.0e-12:
            raise PDEOracleError(f"Robin BC '{name}' requires |alpha| + |beta| > 0.")
    return alpha, beta, val, bc_type


def _solve_linear_checked(mat: np.ndarray, rhs: np.ndarray, context: str) -> tuple[np.ndarray, float]:
    """Solve dense linear system with row equilibration, singularity guard & iterative refinement."""
    row_scale = np.max(np.abs(mat), axis=1)
    if np.any(row_scale == 0.0) or not np.all(np.isfinite(mat)) or not np.all(np.isfinite(rhs)):
        raise PDEOracleError(f"Collocation operator in {context} has zero row or non-finite entries.")
    mat_eq = mat / row_scale[:, None]
    rhs_eq = rhs / row_scale
    cond = float(np.linalg.cond(mat_eq))
    if not math.isfinite(cond) or cond > 1.0e13:
        raise PDEOracleError(
            f"Collocation operator in {context} is singular or severely ill-conditioned (cond={cond:.3e})."
        )
    sol = np.linalg.solve(mat_eq, rhs_eq)
    # One step of iterative refinement on original unscaled residual for machine-precision backward error
    res = rhs - mat @ sol
    if np.all(np.isfinite(res)):
        corr = np.linalg.solve(mat_eq, res / row_scale)
        if np.all(np.isfinite(corr)):
            sol_ref = sol + corr
            if float(np.max(np.abs(rhs - mat @ sol_ref))) <= float(np.max(np.abs(res))):
                sol = sol_ref
    if not np.all(np.isfinite(sol)):
        raise PDEOracleError(f"Non-finite solution produced in {context}.")
    return sol, cond


def _solve_cheb_1d_bvp_core(
    n: int,
    x_min: float,
    x_max: float,
    a_fn: Callable[[np.ndarray], np.ndarray],
    b_fn: Callable[[np.ndarray], np.ndarray],
    f_fn: Callable[[np.ndarray], np.ndarray],
    bc_left: tuple[float, float, float, str],
    bc_right: tuple[float, float, float, str],
    u_exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Solve 1D BVP u'' + a(x) u' + b(x) u = f(x) via Chebyshev collocation + residual audit."""
    x, d1, d2 = chebyshev_diff_matrix(n, x_min, x_max)
    a_vec = np.asarray(a_fn(x), dtype=np.float64)
    b_vec = np.asarray(b_fn(x), dtype=np.float64)
    f_vec = np.asarray(f_fn(x), dtype=np.float64)

    # Full interior differential operator L = D2 + diag(a) D1 + diag(b)
    op = d2 + a_vec[:, None] * d1 + np.diag(b_vec)
    rhs = f_vec.copy()

    a_l, b_l, g_l, type_l = bc_left
    a_r, b_r, g_r, type_r = bc_right

    # Boundary rows: alpha * u + beta * (D1 u) = g
    row_l = b_l * d1[0, :].copy()
    row_l[0] += a_l
    op[0, :] = row_l
    rhs[0] = g_l

    row_r = b_r * d1[-1, :].copy()
    row_r[-1] += a_r
    op[-1, :] = row_r
    rhs[-1] = g_r

    u, cond = _solve_linear_checked(op, rhs, "chebyshev_1d_bvp")

    # Independent collocation residual check using D1, D2 directly
    du = d1 @ u
    d2u = d2 @ u
    interior_res = d2u[1:-1] + a_vec[1:-1] * du[1:-1] + b_vec[1:-1] * u[1:-1] - f_vec[1:-1]
    res_interior_inf = float(np.max(np.abs(interior_res)))
    res_bc_left = abs(a_l * float(u[0]) + b_l * float(du[0]) - g_l)
    res_bc_right = abs(a_r * float(u[-1]) + b_r * float(du[-1]) - g_r)
    res_bc_inf = max(res_bc_left, res_bc_right)
    res_total_inf = max(res_interior_inf, res_bc_inf)

    # Differentiator polynomial exactness audit (D1*1=0, D1*x=1, D2*x^2=2)
    d1_const_err = float(np.max(np.abs(d1 @ np.ones_like(x))))
    d1_linear_err = float(np.max(np.abs(d1 @ x - 1.0)))
    d2_quad_err = float(np.max(np.abs(d2 @ (x * x) - 2.0)))

    # Chebyshev modal decay witness
    modes = _chebyshev_modal_coeffs(u)
    tail_coeff_max = float(np.max(np.abs(modes[-2:])))
    op_int_inf_norm = float(np.max(np.sum(np.abs(op[1:-1, :]), axis=1)))
    u_inf = max(1.0, float(np.max(np.abs(u))))
    scaled_res_inf = res_total_inf / max(1.0, op_int_inf_norm * u_inf)
    residual_verified = bool(res_total_inf < 1.0e-11 or (n > 24 and scaled_res_inf < 1.0e-13))

    out: dict[str, Any] = {
        "n": int(n),
        "num_nodes": int(n + 1),
        "domain": [_clean_float(x_min), _clean_float(x_max)],
        "bc_left": {"type": type_l, "alpha": _clean_float(a_l), "beta": _clean_float(b_l), "value": _clean_float(g_l)},
        "bc_right": {"type": type_r, "alpha": _clean_float(a_r), "beta": _clean_float(b_r), "value": _clean_float(g_r)},
        "x_sample": _subsample_list(x, 33),
        "u_sample": _subsample_list(u, 33),
        "u_endpoints": [_clean_float(float(u[0])), _clean_float(float(u[-1]))],
        "condition_number": _clean_float(cond),
        "chebyshev_tail_coeff_max": _clean_float(tail_coeff_max),
        "residual_interior_inf": _clean_float(res_interior_inf),
        "residual_bc_inf": _clean_float(res_bc_inf),
        "residual_total_inf": _clean_float(res_total_inf),
        "residual_scaled_inf": _clean_float(scaled_res_inf),
        "diff_matrix_sanity": {
            "d1_const_err": _clean_float(d1_const_err),
            "d1_linear_err": _clean_float(d1_linear_err),
            "d2_quad_err": _clean_float(d2_quad_err),
        },
        "residual_verified": residual_verified,
    }
    if u_exact_fn is not None:
        u_ex = np.asarray(u_exact_fn(x), dtype=np.float64)
        err_vec = np.abs(u - u_ex)
        max_err = float(np.max(err_vec))
        l2_rel_err = float(np.linalg.norm(u - u_ex) / max(1.0, float(np.linalg.norm(u_ex))))
        out["max_abs_error"] = _clean_float(max_err)
        out["l2_rel_error"] = _clean_float(l2_rel_err)
        out["exact_error_sub_1e12"] = bool(max_err < 1.0e-12)
    return out


def _solve_cheb_2d_bvp_core(
    nx: int,
    ny: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    helmholtz_k2: float,
    f_grid: np.ndarray,
    bc_grid: np.ndarray,
    *,
    left_neumann_flux: np.ndarray | None = None,
    u_exact_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve 2D tensor-product Poisson/Helmholtz u_xx + u_yy + k^2 u = f via Chebyshev Kronecker."""
    x, d1x, d2x = chebyshev_diff_matrix(nx, x_min, x_max)
    y, d1y, d2y = chebyshev_diff_matrix(ny, y_min, y_max)
    mx = nx + 1
    my = ny + 1
    ndof = mx * my

    if left_neumann_flux is None:
        # Pure Dirichlet: Trefethen boundary elimination onto interior (ny-1) x (nx-1) system
        u_b = np.zeros((my, mx), dtype=np.float64)
        u_b[0, :] = bc_grid[0, :]
        u_b[-1, :] = bc_grid[-1, :]
        u_b[:, 0] = bc_grid[:, 0]
        u_b[:, -1] = bc_grid[:, -1]
        rhs_int = (f_grid - (u_b @ d2x.T + d2y @ u_b + helmholtz_k2 * u_b))[1:-1, 1:-1].ravel()
        nix = nx - 1
        niy = ny - 1
        op_int = np.kron(np.eye(niy, dtype=np.float64), d2x[1:-1, 1:-1]) + np.kron(
            d2y[1:-1, 1:-1], np.eye(nix, dtype=np.float64)
        )
        if helmholtz_k2 != 0.0:
            op_int = op_int + helmholtz_k2 * np.eye(nix * niy, dtype=np.float64)
        u_int_flat, cond = _solve_linear_checked(op_int, rhs_int, "chebyshev_2d_bvp")
        u_grid = u_b.copy()
        u_grid[1:-1, 1:-1] = u_int_flat.reshape((niy, nix))
        op_inf_norm = float(np.max(np.sum(np.abs(op_int), axis=1)))
    else:
        # Mixed Neumann (left) + Dirichlet (top, bottom, right): eliminate 3 Dirichlet edges
        ix = np.eye(mx, dtype=np.float64)
        iy = np.eye(my, dtype=np.float64)
        op = np.kron(iy, d2x) + np.kron(d2y, ix)
        if helmholtz_k2 != 0.0:
            op = op + helmholtz_k2 * np.eye(ndof, dtype=np.float64)
        rhs = f_grid.reshape(ndof).copy()
        for j in range(my):
            for i in range(mx):
                on_top_bottom = (j == 0) or (j == my - 1)
                on_right = i == mx - 1
                on_left = i == 0
                if not (on_top_bottom or on_right or on_left):
                    continue
                row_idx = j * mx + i
                op[row_idx, :] = 0.0
                if on_left and (not on_top_bottom):
                    op[row_idx, j * mx : (j + 1) * mx] = d1x[0, :]
                    rhs[row_idx] = float(left_neumann_flux[j])
                else:
                    op[row_idx, row_idx] = 1.0
                    rhs[row_idx] = float(bc_grid[j, i])
        u_flat, cond = _solve_linear_checked(op, rhs, "chebyshev_2d_bvp")
        u_grid = u_flat.reshape((my, mx))
        op_inf_norm = float(np.max(np.sum(np.abs(op), axis=1)))

    # Independent matrix-free 2D residual check (no Kronecker products!)
    u_xx = u_grid @ d2x.T
    u_yy = d2y @ u_grid
    pde_res_2d = u_xx + u_yy + helmholtz_k2 * u_grid - f_grid
    res_interior_inf = float(np.max(np.abs(pde_res_2d[1:-1, 1:-1])))

    bc_errs: list[float] = [
        float(np.max(np.abs(u_grid[0, :] - bc_grid[0, :]))),
        float(np.max(np.abs(u_grid[-1, :] - bc_grid[-1, :]))),
        float(np.max(np.abs(u_grid[:, -1] - bc_grid[:, -1]))),
    ]
    if left_neumann_flux is not None:
        u_x_left = (u_grid @ d1x.T)[1:-1, 0]
        bc_errs.append(float(np.max(np.abs(u_x_left - left_neumann_flux[1:-1]))))
    else:
        bc_errs.append(float(np.max(np.abs(u_grid[:, 0] - bc_grid[:, 0]))))
    res_bc_inf = max(bc_errs)
    res_total_inf = max(res_interior_inf, res_bc_inf)
    u_inf = max(1.0, float(np.max(np.abs(u_grid))))
    scaled_res_inf = res_total_inf / max(1.0, op_inf_norm * u_inf)
    residual_verified = bool(res_total_inf < 1.0e-11 or (max(nx, ny) > 22 and scaled_res_inf < 1.0e-13))

    mid_j = my // 2
    out: dict[str, Any] = {
        "nx": int(nx),
        "ny": int(ny),
        "total_dofs": int(ndof),
        "x_domain": [_clean_float(x_min), _clean_float(x_max)],
        "y_domain": [_clean_float(y_min), _clean_float(y_max)],
        "helmholtz_k2": _clean_float(helmholtz_k2),
        "bc_mode": "mixed_neumann_dirichlet" if left_neumann_flux is not None else "dirichlet",
        "condition_number": _clean_float(cond),
        "u_center_slice": _subsample_list(u_grid[mid_j, :], 33),
        "u_midpoint_value": _clean_float(float(u_grid[mid_j, mx // 2])),
        "residual_interior_inf": _clean_float(res_interior_inf),
        "residual_bc_inf": _clean_float(res_bc_inf),
        "residual_total_inf": _clean_float(res_total_inf),
        "residual_scaled_inf": _clean_float(scaled_res_inf),
        "residual_verified": residual_verified,
    }
    if u_exact_grid is not None:
        max_err = float(np.max(np.abs(u_grid - u_exact_grid)))
        l2_rel = float(np.linalg.norm(u_grid - u_exact_grid) / max(1.0, float(np.linalg.norm(u_exact_grid))))
        out["max_abs_error"] = _clean_float(max_err)
        out["l2_rel_error"] = _clean_float(l2_rel)
        out["exact_error_sub_1e12"] = bool(max_err < 1.0e-12)
    return out


def _build_1d_benchmark(
    benchmark: str,
    domain_override: tuple[float, float] | None,
    k_val: float,
) -> tuple[
    tuple[float, float],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    tuple[float, float, float, str],
    tuple[float, float, float, str],
    Callable[[np.ndarray], np.ndarray],
]:
    if benchmark == "exp_4x_dirichlet":
        # Trefethen (2000) classic: u'' = exp(4x) on [-1, 1], u(-1) = u(1) = 0
        x_min, x_max = domain_override if domain_override is not None else (-1.0, 1.0)
        e_l = math.exp(4.0 * x_min)
        e_r = math.exp(4.0 * x_max)
        # u(x) = (1/16) exp(4x) + c1*x + c0 satisfying u(x_min) = u(x_max) = 0
        c1 = -(e_r - e_l) / (16.0 * (x_max - x_min))
        c0 = -(e_l / 16.0) - c1 * x_min

        def u_ex(x: np.ndarray) -> np.ndarray:
            return np.exp(4.0 * x) / 16.0 + c1 * x + c0

        return (
            (x_min, x_max),
            lambda x: np.zeros_like(x),
            lambda x: np.zeros_like(x),
            lambda x: np.exp(4.0 * x),
            (1.0, 0.0, 0.0, "dirichlet"),
            (1.0, 0.0, 0.0, "dirichlet"),
            u_ex,
        )

    if benchmark == "helmholtz_1d_dirichlet":
        # u'' + k^2 u = f(x) with exact u(x) = sin(2x) + exp(0.3x)*cos(1.5x)
        x_min, x_max = domain_override if domain_override is not None else (-1.0, 1.0)
        k2 = k_val * k_val

        def u_ex(x: np.ndarray) -> np.ndarray:
            return np.sin(2.0 * x) + np.exp(0.3 * x) * np.cos(1.5 * x)

        def u_xx(x: np.ndarray) -> np.ndarray:
            e = np.exp(0.3 * x)
            c = np.cos(1.5 * x)
            s = np.sin(1.5 * x)
            return -4.0 * np.sin(2.0 * x) + e * ((0.09 - 2.25) * c - 0.9 * s)

        g_l = float(u_ex(np.array([x_min]))[0])
        g_r = float(u_ex(np.array([x_max]))[0])
        return (
            (x_min, x_max),
            lambda x: np.zeros_like(x),
            lambda x: np.full_like(x, k2),
            lambda x: u_xx(x) + k2 * u_ex(x),
            (1.0, 0.0, g_l, "dirichlet"),
            (1.0, 0.0, g_r, "dirichlet"),
            u_ex,
        )

    if benchmark == "reaction_diffusion_robin":
        # u'' + (0.5 + 0.3x) u' - (2.0 + x^2) u = f(x) on [0, 1]
        # Left Robin: 2*u(x_min) - 1*u'(x_min) = g_L; Right Neumann: u'(x_max) = g_R
        x_min, x_max = domain_override if domain_override is not None else (0.0, 1.0)

        def u_ex(x: np.ndarray) -> np.ndarray:
            return np.exp(0.6 * x) * np.cos(1.7 * x) + 0.5 * np.sin(2.2 * x)

        def u_x(x: np.ndarray) -> np.ndarray:
            e = np.exp(0.6 * x)
            return e * (0.6 * np.cos(1.7 * x) - 1.7 * np.sin(1.7 * x)) + 1.1 * np.cos(2.2 * x)

        def u_xx(x: np.ndarray) -> np.ndarray:
            e = np.exp(0.6 * x)
            return e * ((0.36 - 2.89) * np.cos(1.7 * x) - 2.04 * np.sin(1.7 * x)) - 2.42 * np.sin(2.2 * x)

        def a_fn(x: np.ndarray) -> np.ndarray:
            return 0.5 + 0.3 * x

        def b_fn(x: np.ndarray) -> np.ndarray:
            return -(2.0 + x * x)

        def f_fn(x: np.ndarray) -> np.ndarray:
            return u_xx(x) + a_fn(x) * u_x(x) + b_fn(x) * u_ex(x)

        g_l = 2.0 * float(u_ex(np.array([x_min]))[0]) - 1.0 * float(u_x(np.array([x_min]))[0])
        g_r = float(u_x(np.array([x_max]))[0])
        return (
            (x_min, x_max),
            a_fn,
            b_fn,
            f_fn,
            (2.0, -1.0, g_l, "robin"),
            (0.0, 1.0, g_r, "neumann"),
            u_ex,
        )

    if benchmark == "variable_coeff_neumann_dirichlet":
        # u'' + sin(x) u' - (1.5 + cos(x)) u = f(x) on [-1, 1], Neumann left, Dirichlet right
        x_min, x_max = domain_override if domain_override is not None else (-1.0, 1.0)

        def u_ex(x: np.ndarray) -> np.ndarray:
            return np.cos(0.5 * math.pi * x) * np.exp(0.4 * x)

        def u_x(x: np.ndarray) -> np.ndarray:
            w = 0.5 * math.pi
            e = np.exp(0.4 * x)
            return e * (0.4 * np.cos(w * x) - w * np.sin(w * x))

        def u_xx(x: np.ndarray) -> np.ndarray:
            w = 0.5 * math.pi
            e = np.exp(0.4 * x)
            return e * ((0.16 - w * w) * np.cos(w * x) - 0.8 * w * np.sin(w * x))

        def a_fn(x: np.ndarray) -> np.ndarray:
            return np.sin(x)

        def b_fn(x: np.ndarray) -> np.ndarray:
            return -(1.5 + np.cos(x))

        def f_fn(x: np.ndarray) -> np.ndarray:
            return u_xx(x) + a_fn(x) * u_x(x) + b_fn(x) * u_ex(x)

        g_l = float(u_x(np.array([x_min]))[0])
        g_r = float(u_ex(np.array([x_max]))[0])
        return (
            (x_min, x_max),
            a_fn,
            b_fn,
            f_fn,
            (0.0, 1.0, g_l, "neumann"),
            (1.0, 0.0, g_r, "dirichlet"),
            u_ex,
        )

    raise PDEOracleError(f"Unknown 1D Chebyshev benchmark: {benchmark!r}.")


def _build_2d_benchmark_grids(
    benchmark: str,
    nx: int,
    ny: int,
    x_dom: tuple[float, float],
    y_dom: tuple[float, float],
    helmholtz_k2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    x, _, _ = chebyshev_diff_matrix(nx, x_dom[0], x_dom[1])
    y, _, _ = chebyshev_diff_matrix(ny, y_dom[0], y_dom[1])
    xx, yy = np.meshgrid(x, y)  # shape (ny+1, nx+1)

    if benchmark == "poisson_2d_dirichlet":
        # u(x, y) = sin(pi x) sin(pi y) + exp(0.25 x - 0.35 y) cos(0.7 x + 0.5 y)
        p1 = np.sin(math.pi * xx) * np.sin(math.pi * yy)
        p1_lap = -2.0 * (math.pi * math.pi) * p1

        ex = np.exp(0.25 * xx - 0.35 * yy)
        ang = 0.7 * xx + 0.5 * yy
        c = np.cos(ang)
        s = np.sin(ang)
        p2 = ex * c
        # d^2/dx^2 [e^(ax) cos(bx + ...)] = e^(ax) [(a^2 - b^2) cos - 2ab sin]
        p2_xx = ex * ((0.25**2 - 0.7**2) * c - 2.0 * 0.25 * 0.7 * s)
        p2_yy = ex * (((-0.35) ** 2 - 0.5**2) * c - 2.0 * (-0.35) * 0.5 * s)
        u_ex = p1 + p2
        f_grid = p1_lap + p2_xx + p2_yy + helmholtz_k2 * u_ex
        return f_grid, u_ex.copy(), None, u_ex

    if benchmark == "helmholtz_2d_dirichlet":
        # u(x, y) = cos(1.3 x) sin(1.1 y) + exp(-0.4 * (x^2 + y^2))
        t1 = np.cos(1.3 * xx) * np.sin(1.1 * yy)
        t1_lap = -(1.3**2 + 1.1**2) * t1
        r2 = xx * xx + yy * yy
        g = np.exp(-0.4 * r2)
        # g_xx = (-0.8 + 0.64 x^2) g, g_yy = (-0.8 + 0.64 y^2) g
        g_lap = (-1.6 + 0.64 * r2) * g
        u_ex = t1 + g
        f_grid = t1_lap + g_lap + helmholtz_k2 * u_ex
        return f_grid, u_ex.copy(), None, u_ex

    if benchmark == "poisson_2d_mixed_bc":
        # u(x, y) = exp(0.4 x) * cos(1.2 y) + sin(1.5 x) * exp(-0.3 y)
        e1 = np.exp(0.4 * xx)
        c1 = np.cos(1.2 * yy)
        s2 = np.sin(1.5 * xx)
        e2 = np.exp(-0.3 * yy)
        u_ex = e1 * c1 + s2 * e2
        u_xx = 0.16 * e1 * c1 - 2.25 * s2 * e2
        u_yy = -1.44 * e1 * c1 + 0.09 * s2 * e2
        f_grid = u_xx + u_yy + helmholtz_k2 * u_ex
        # Left boundary du/dx at x = x_min
        x0 = x_dom[0]
        left_flux = 0.4 * math.exp(0.4 * x0) * np.cos(1.2 * y) + 1.5 * math.cos(1.5 * x0) * np.exp(-0.3 * y)
        return f_grid, u_ex.copy(), left_flux, u_ex

    raise PDEOracleError(f"Unknown 2D Chebyshev benchmark: {benchmark!r}.")


def chebyshev_spectral_bvp_collocation_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: 1D & 2D Chebyshev-Gauss-Lobatto spectral collocation BVP oracle."""
    allowed = frozenset(
        {
            "dimension",
            "benchmark",
            "n",
            "nx",
            "ny",
            "domain",
            "x_domain",
            "y_domain",
            "helmholtz_k",
            "helmholtz_k2",
            "convergence_ns",
            "a",
            "b",
            "f",
            "a_poly",
            "b_poly",
            "f_poly",
            "bc_left",
            "bc_right",
            "u_exact",
            "f_grid",
            "bc_grid",
            "left_neumann_flux",
            "u_exact_grid",
        }
    )
    _validate_allowed_keys(params, allowed, "chebyshev_spectral_bvp_collocation")

    dim = _assert_int_range(params.get("dimension", 1), 1, 2, "dimension")

    if dim == 1:
        benchmark = params.get("benchmark", "exp_4x_dirichlet")
        if benchmark is not None:
            benchmark = _assert_str_choice(
                benchmark,
                (
                    "exp_4x_dirichlet",
                    "helmholtz_1d_dirichlet",
                    "reaction_diffusion_robin",
                    "variable_coeff_neumann_dirichlet",
                    "custom",
                ),
                "benchmark",
            )
        else:
            benchmark = "custom"

        n = _assert_int_range(params.get("n", 20), MIN_CHEB_1D_N, MAX_CHEB_1D_N, "n")
        dom_override = _assert_domain(params["domain"], "domain") if "domain" in params else None

        if benchmark != "custom":
            k_val = _assert_float(params.get("helmholtz_k", 1.7), "helmholtz_k", lo=-20.0, hi=20.0)
            dom, a_fn, b_fn, f_fn, bc_l, bc_r, u_ex_fn = _build_1d_benchmark(benchmark, dom_override, k_val)
            primary = _solve_cheb_1d_bvp_core(n, dom[0], dom[1], a_fn, b_fn, f_fn, bc_l, bc_r, u_ex_fn)

            # Optional exponential convergence sweep
            sweep_results: list[dict[str, Any]] = []
            spectral_decay_verified = False
            if "convergence_ns" in params:
                raw_ns = params["convergence_ns"]
                if not isinstance(raw_ns, (list, tuple)) or not (2 <= len(raw_ns) <= MAX_CHEB_SWEEP_LEN):
                    raise PDEOracleError(f"convergence_ns must be a list of 2..{MAX_CHEB_SWEEP_LEN} integers.")
                ns_clean = [_assert_int_range(v, MIN_CHEB_1D_N, MAX_CHEB_1D_N, f"convergence_ns[{i}]") for i, v in enumerate(raw_ns)]
                if sorted(set(ns_clean)) != ns_clean:
                    raise PDEOracleError("convergence_ns must be strictly increasing unique integers.")
                for ni in ns_clean:
                    r_i = _solve_cheb_1d_bvp_core(ni, dom[0], dom[1], a_fn, b_fn, f_fn, bc_l, bc_r, u_ex_fn)
                    sweep_results.append(
                        {
                            "n": ni,
                            "max_abs_error": r_i["max_abs_error"],
                            "residual_total_inf": r_i["residual_total_inf"],
                            "chebyshev_tail_coeff_max": r_i["chebyshev_tail_coeff_max"],
                        }
                    )
                errs = [row["max_abs_error"] for row in sweep_results]
                # Exponential spectral decay: final error drastically smaller than initial and < 1e-11 (or ratio < 1e-6)
                spectral_decay_verified = bool(
                    errs[-1] < 1.0e-11 and (errs[-1] < errs[0] * 1.0e-4 or errs[0] < 1.0e-12)
                )

            all_verified = bool(
                primary["residual_verified"]
                and primary["diff_matrix_sanity"]["d1_const_err"] < 1.0e-11
                and primary["diff_matrix_sanity"]["d1_linear_err"] < 1.0e-11
                and primary["diff_matrix_sanity"]["d2_quad_err"] < 1.0e-10
                and (primary["exact_error_sub_1e12"] if n >= 20 else True)
                and (spectral_decay_verified if sweep_results else True)
            )
            out: dict[str, Any] = {
                "ok": True,
                "action": "chebyshev_spectral_bvp_collocation",
                "schema_version": SCHEMA_VERSION,
                "dimension": 1,
                "benchmark": benchmark,
                "solution": primary,
                "verification": {
                    "residual_total_inf": primary["residual_total_inf"],
                    "residual_verified": primary["residual_verified"],
                    "max_abs_error": primary["max_abs_error"],
                    "exact_error_sub_1e12": primary["exact_error_sub_1e12"],
                    "spectral_decay_verified": spectral_decay_verified if sweep_results else primary["exact_error_sub_1e12"],
                    "all_invariants_verified": all_verified,
                },
                "owner_sovereign": owner_sovereign_contract(),
            }
            if sweep_results:
                out["convergence_sweep"] = sweep_results
            return out

        # Custom 1D BVP mode
        x_min, x_max = dom_override if dom_override is not None else (-1.0, 1.0)
        n_nodes = n + 1

        def _make_coeff_fn(key: str, poly_key: str, default_val: float) -> Callable[[np.ndarray], np.ndarray]:
            if poly_key in params:
                coeffs = params[poly_key]
                return lambda x_arr: _eval_poly_array(coeffs, x_arr, poly_key)
            if key in params:
                raw = params[key]
                if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    val = _assert_float(raw, key)
                    return lambda x_arr: np.full_like(x_arr, val)
                arr = _assert_float_array(raw, n_nodes, key)
                return lambda _x_arr: arr
            return lambda x_arr: np.full_like(x_arr, default_val)

        a_fn = _make_coeff_fn("a", "a_poly", 0.0)
        b_fn = _make_coeff_fn("b", "b_poly", 0.0)
        f_fn = _make_coeff_fn("f", "f_poly", 0.0)
        bc_l = _parse_1d_bc(params.get("bc_left", {"type": "dirichlet", "value": 0.0}), "bc_left")
        bc_r = _parse_1d_bc(params.get("bc_right", {"type": "dirichlet", "value": 0.0}), "bc_right")

        u_ex_fn: Callable[[np.ndarray], np.ndarray] | None = None
        if "u_exact" in params:
            u_ex_arr = _assert_float_array(params["u_exact"], n_nodes, "u_exact")
            u_ex_fn = lambda _x_arr: u_ex_arr

        primary = _solve_cheb_1d_bvp_core(n, x_min, x_max, a_fn, b_fn, f_fn, bc_l, bc_r, u_ex_fn)
        all_ok = bool(primary["residual_verified"])
        if u_ex_fn is not None:
            all_ok = all_ok and primary["max_abs_error"] < 1.0e-10
        return {
            "ok": True,
            "action": "chebyshev_spectral_bvp_collocation",
            "schema_version": SCHEMA_VERSION,
            "dimension": 1,
            "benchmark": "custom",
            "solution": primary,
            "verification": {
                "residual_total_inf": primary["residual_total_inf"],
                "residual_verified": primary["residual_verified"],
                "max_abs_error": primary.get("max_abs_error"),
                "all_invariants_verified": all_ok,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    # 2D Tensor-Product Poisson / Helmholtz BVP
    benchmark_2d = _assert_str_choice(
        params.get("benchmark", "poisson_2d_dirichlet"),
        ("poisson_2d_dirichlet", "helmholtz_2d_dirichlet", "poisson_2d_mixed_bc", "custom"),
        "benchmark",
    )
    nx = _assert_int_range(params.get("nx", params.get("n", 20)), MIN_CHEB_2D_N, MAX_CHEB_2D_N, "nx")
    ny = _assert_int_range(params.get("ny", params.get("n", nx)), MIN_CHEB_2D_N, MAX_CHEB_2D_N, "ny")
    x_dom = _assert_domain(params.get("x_domain", [-1.0, 1.0]), "x_domain")
    y_dom = _assert_domain(params.get("y_domain", [-1.0, 1.0]), "y_domain")

    if "helmholtz_k2" in params:
        k2 = _assert_float(params["helmholtz_k2"], "helmholtz_k2", lo=-100.0, hi=100.0)
    elif "helmholtz_k" in params:
        kv = _assert_float(params["helmholtz_k"], "helmholtz_k", lo=-10.0, hi=10.0)
        k2 = kv * kv
    else:
        k2 = 1.5 if benchmark_2d == "helmholtz_2d_dirichlet" else 0.0

    if benchmark_2d != "custom":
        f_grid, bc_grid, left_flux, u_ex_grid = _build_2d_benchmark_grids(benchmark_2d, nx, ny, x_dom, y_dom, k2)
        sol_2d = _solve_cheb_2d_bvp_core(
            nx, ny, x_dom[0], x_dom[1], y_dom[0], y_dom[1], k2, f_grid, bc_grid,
            left_neumann_flux=left_flux, u_exact_grid=u_ex_grid,
        )
        all_ok = bool(sol_2d["residual_verified"] and (sol_2d["exact_error_sub_1e12"] if min(nx, ny) >= 20 else True))
        return {
            "ok": True,
            "action": "chebyshev_spectral_bvp_collocation",
            "schema_version": SCHEMA_VERSION,
            "dimension": 2,
            "benchmark": benchmark_2d,
            "solution": sol_2d,
            "verification": {
                "residual_total_inf": sol_2d["residual_total_inf"],
                "residual_verified": sol_2d["residual_verified"],
                "max_abs_error": sol_2d["max_abs_error"],
                "exact_error_sub_1e12": sol_2d["exact_error_sub_1e12"],
                "all_invariants_verified": all_ok,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Custom 2D BVP
    mx, my = nx + 1, ny + 1

    def _parse_2d_grid(raw: Any, gname: str) -> np.ndarray:
        if not isinstance(raw, (list, tuple)) or len(raw) != my:
            raise PDEOracleError(f"Parameter '{gname}' must be a {my}x{mx} 2D list.")
        grid = np.empty((my, mx), dtype=np.float64)
        for j, row in enumerate(raw):
            grid[j, :] = _assert_float_array(row, mx, f"{gname}[{j}]")
        return grid

    if "f_grid" not in params or "bc_grid" not in params:
        raise PDEOracleError("Custom 2D BVP requires 'f_grid' and 'bc_grid' of shape (ny+1, nx+1).")
    f_grid = _parse_2d_grid(params["f_grid"], "f_grid")
    bc_grid = _parse_2d_grid(params["bc_grid"], "bc_grid")
    left_flux = _assert_float_array(params["left_neumann_flux"], my, "left_neumann_flux") if "left_neumann_flux" in params else None
    u_ex_grid = _parse_2d_grid(params["u_exact_grid"], "u_exact_grid") if "u_exact_grid" in params else None
    sol_2d = _solve_cheb_2d_bvp_core(
        nx, ny, x_dom[0], x_dom[1], y_dom[0], y_dom[1], k2, f_grid, bc_grid,
        left_neumann_flux=left_flux, u_exact_grid=u_ex_grid,
    )
    return {
        "ok": True,
        "action": "chebyshev_spectral_bvp_collocation",
        "schema_version": SCHEMA_VERSION,
        "dimension": 2,
        "benchmark": "custom",
        "solution": sol_2d,
        "verification": {
            "residual_total_inf": sol_2d["residual_total_inf"],
            "residual_verified": sol_2d["residual_verified"],
            "max_abs_error": sol_2d.get("max_abs_error"),
            "all_invariants_verified": bool(sol_2d["residual_verified"]),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 2. Exact Conservative Finite-Volume Godunov + MUSCL/Minmod TVD Burgers Solver
# ---------------------------------------------------------------------------


def burgers_godunov_flux(u_l: np.ndarray, u_r: np.ndarray) -> np.ndarray:
    """Exact Godunov Riemann flux for inviscid Burgers f(u) = 0.5 u^2.

    Branch-exact Riemann solution at x/t = 0:
      - Shock (u_L >= u_R): s = 0.5*(u_L + u_R); u* = u_L if s > 0 else u_R.
      - Rarefaction (u_L < u_R):
          u* = u_L if u_L > 0, u_R if u_R < 0, else 0 (transonic sonic point).
    Algebraically equivalent to max(0.5*max(u_L, 0)^2, 0.5*min(u_R, 0)^2).
    """
    shock_mask = u_l >= u_r
    s_shock = 0.5 * (u_l + u_r)
    f_shock = np.where(s_shock >= 0.0, 0.5 * u_l * u_l, 0.5 * u_r * u_r)
    f_rare = np.where(u_l > 0.0, 0.5 * u_l * u_l, np.where(u_r < 0.0, 0.5 * u_r * u_r, 0.0))
    return np.where(shock_mask, f_shock, f_rare)


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _mc_limiter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(
        a * b > 0.0,
        np.sign(a) * np.minimum(0.5 * np.abs(a + b), 2.0 * np.minimum(np.abs(a), np.abs(b))),
        0.0,
    )


def _superbee(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s1 = _minmod(2.0 * a, b)
    s2 = _minmod(a, 2.0 * b)
    return np.where(np.abs(s1) >= np.abs(s2), s1, s2)


def _apply_limiter(a: np.ndarray, b: np.ndarray, limiter: str) -> np.ndarray:
    if limiter == "minmod":
        return _minmod(a, b)
    if limiter == "mc":
        return _mc_limiter(a, b)
    if limiter == "superbee":
        return _superbee(a, b)
    return np.zeros_like(a)


def _pad_ghost_1d(u: np.ndarray, ng: int, bc: str) -> np.ndarray:
    if bc == "periodic":
        return np.concatenate([u[-ng:], u, u[:ng]])
    if bc == "outflow":
        return np.concatenate([np.full(ng, u[0]), u, np.full(ng, u[-1])])
    raise PDEOracleError(f"Unsupported 1D BC: {bc!r}.")


def _burgers_interface_fluxes(u: np.ndarray, scheme: str, limiter: str, bc: str) -> np.ndarray:
    """Compute N+1 conservative interface fluxes F_{j-1/2} for j = 0..N."""
    ug = _pad_ghost_1d(u, 2, bc)
    if scheme == "godunov":
        u_l = ug[1:-2]  # cells -1 .. N-1 -> left side of interfaces 0..N
        u_r = ug[2:-1]  # cells  0 .. N   -> right side of interfaces 0..N
        return burgers_godunov_flux(u_l, u_r)

    # MUSCL linear reconstruction on cells -1 .. N (indices 1 .. N+2 in ug)
    du_left = ug[1:-1] - ug[:-2]   # length N+2 (for cells -1..N)
    du_right = ug[2:] - ug[1:-1]   # length N+2
    slopes = _apply_limiter(du_left, du_right, limiter)
    # Interface j-1/2 lies between cell j-1 (index j in padded-1 array) and cell j (index j+1)
    u_l = ug[1:-2] + 0.5 * slopes[:-1]
    u_r = ug[2:-1] - 0.5 * slopes[1:]
    return burgers_godunov_flux(u_l, u_r)


def _total_variation_1d(u: np.ndarray, bc: str) -> float:
    tv = float(np.sum(np.abs(np.diff(u))))
    if bc == "periodic":
        tv += abs(float(u[0]) - float(u[-1]))
    return tv


def _burgers_exact_riemann(x: np.ndarray, t: float, x0: float, u_l: float, u_r: float) -> np.ndarray:
    """Exact entropy-satisfying weak solution of Burgers Riemann problem."""
    if t <= 0.0:
        return np.where(x < x0, u_l, u_r)
    if u_l >= u_r:
        shock_pos = x0 + 0.5 * (u_l + u_r) * t
        return np.where(x < shock_pos, u_l, u_r)
    xi = (x - x0) / t
    return np.where(xi <= u_l, u_l, np.where(xi >= u_r, u_r, xi))


def godunov_burgers_tvd_shock_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Conservative Godunov / MUSCL-minmod TVD inviscid Burgers oracle."""
    allowed = frozenset(
        {
            "scenario",
            "scheme",
            "limiter",
            "bc",
            "nx",
            "domain",
            "t_final",
            "cfl",
            "x0",
            "u_left",
            "u_right",
            "u0",
        }
    )
    _validate_allowed_keys(params, allowed, "godunov_burgers_tvd_shock_witness")

    scenario = _assert_str_choice(
        params.get("scenario", "riemann_shock"),
        ("riemann_shock", "transonic_rarefaction", "periodic_sine_shock", "periodic_tophat", "custom"),
        "scenario",
    )
    scheme = _assert_str_choice(params.get("scheme", "muscl_tvd"), ("godunov", "muscl_tvd"), "scheme")
    limiter = _assert_str_choice(params.get("limiter", "minmod"), ("minmod", "mc", "superbee"), "limiter")
    nx = _assert_int_range(params.get("nx", 200), MIN_FV_CELLS, MAX_FV_CELLS, "nx")

    # Scenario defaults
    if scenario == "riemann_shock":
        default_dom = [0.0, 2.0]
        default_bc = "outflow"
        default_t = 0.5
        default_x0 = 0.5
        default_ul, default_ur = 1.6, 0.4
    elif scenario == "transonic_rarefaction":
        default_dom = [-1.5, 1.5]
        default_bc = "outflow"
        default_t = 0.6
        default_x0 = 0.0
        default_ul, default_ur = -1.0, 1.0
    elif scenario == "periodic_sine_shock":
        default_dom = [0.0, 1.0]
        default_bc = "periodic"
        default_t = 0.35
        default_x0 = 0.5
        default_ul, default_ur = 1.0, 0.0
    elif scenario == "periodic_tophat":
        default_dom = [0.0, 2.0]
        default_bc = "periodic"
        default_t = 0.5
        default_x0 = 0.5
        default_ul, default_ur = 1.2, 0.2
    else:
        default_dom = [0.0, 1.0]
        default_bc = "periodic"
        default_t = 0.25
        default_x0 = 0.5
        default_ul, default_ur = 1.0, 0.0

    bc = _assert_str_choice(params.get("bc", default_bc), ("periodic", "outflow"), "bc")
    x_min, x_max = _assert_domain(params.get("domain", default_dom), "domain")
    t_final = _assert_float(params.get("t_final", default_t), "t_final", strict_lo=0.0, hi=MAX_BURGERS_T)

    # Strict TVD CFL cap: minmod MUSCL SSP-RK2 is provably TVD for CFL <= 0.5; first-order Godunov for CFL <= 1.0
    max_cfl = 0.9 if scheme == "godunov" else (0.5 if limiter == "minmod" else 0.45)
    default_cfl = 0.8 if scheme == "godunov" else 0.4
    cfl = _assert_float(params.get("cfl", default_cfl), "cfl", lo=0.05, hi=max_cfl)

    dx = (x_max - x_min) / float(nx)
    xc = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * dx

    x0 = _assert_float(params.get("x0", default_x0), "x0", lo=x_min, hi=x_max)
    u_l_val = _assert_float(params.get("u_left", default_ul), "u_left", lo=-100.0, hi=100.0)
    u_r_val = _assert_float(params.get("u_right", default_ur), "u_right", lo=-100.0, hi=100.0)

    if scenario == "riemann_shock":
        if u_l_val <= u_r_val:
            raise PDEOracleError("Scenario 'riemann_shock' requires u_left > u_right.")
        u = np.where(xc < x0, u_l_val, u_r_val)
    elif scenario == "transonic_rarefaction":
        if u_l_val >= u_r_val:
            raise PDEOracleError("Scenario 'transonic_rarefaction' requires u_left < u_right.")
        u = np.where(xc < x0, u_l_val, u_r_val)
    elif scenario == "periodic_sine_shock":
        # Exact cell averages of 0.5 + sin(2 pi x / L) so shock forms at t_b = L/(2 pi) ~ 0.159
        width = x_max - x_min
        k = 2.0 * math.pi / width
        xl = xc - 0.5 * dx
        xr = xc + 0.5 * dx
        u = 0.5 + (-np.cos(k * (xr - x_min)) + np.cos(k * (xl - x_min))) / (k * dx)
    elif scenario == "periodic_tophat":
        width = x_max - x_min
        a_box = x_min + 0.2 * width
        b_box = x_min + 0.55 * width
        u = np.where((xc >= a_box) & (xc <= b_box), u_l_val, u_r_val)
    else:
        if "u0" not in params:
            raise PDEOracleError("Custom Burgers scenario requires 'u0' array of length nx.")
        u = _assert_float_array(params["u0"], nx, "u0")

    u0 = u.copy()
    mass_0 = float(np.sum(u0) * dx)
    tv_0 = _total_variation_1d(u0, bc)
    entropy_0 = float(np.sum(0.5 * u0 * u0) * dx)

    cum_net_outflux = 0.0
    cum_entropy_outflux = 0.0
    t = 0.0
    steps = 0
    max_tv_increase = 0.0
    max_flux_mass_err = 0.0
    tv_prev = tv_0

    while t < t_final - 1.0e-15:
        if steps >= MAX_FV_STEPS:
            raise PDEOracleError(f"Burgers integration exceeded MAX_FV_STEPS ({MAX_FV_STEPS}).")
        s_max = float(np.max(np.abs(u)))
        if s_max < 1.0e-12:
            dt = t_final - t
        else:
            dt = min(cfl * dx / s_max, t_final - t)

        if scheme == "godunov":
            flux = _burgers_interface_fluxes(u, "godunov", limiter, bc)
            u_next = u - (dt / dx) * (flux[1:] - flux[:-1])
            step_net_out = dt * (float(flux[-1]) - float(flux[0]))
            step_ent_out = 0.0 if bc == "periodic" else dt * ((float(u[-1]) ** 3 - float(u[0]) ** 3) / 3.0)
        else:
            # 2-stage TVD SSP-RK2 (Heun)
            f0 = _burgers_interface_fluxes(u, "muscl_tvd", limiter, bc)
            u1 = u - (dt / dx) * (f0[1:] - f0[:-1])
            f1 = _burgers_interface_fluxes(u1, "muscl_tvd", limiter, bc)
            u2 = u1 - (dt / dx) * (f1[1:] - f1[:-1])
            u_next = 0.5 * (u + u2)
            step_net_out = 0.5 * dt * ((float(f0[-1]) - float(f0[0])) + (float(f1[-1]) - float(f1[0])))
            step_ent_out = (
                0.0
                if bc == "periodic"
                else 0.5 * dt * (((float(u[-1]) ** 3 - float(u[0]) ** 3) + (float(u1[-1]) ** 3 - float(u1[0]) ** 3)) / 3.0)
            )

        cum_net_outflux += step_net_out
        cum_entropy_outflux += step_ent_out
        u = u_next
        t += dt
        steps += 1

        tv_now = _total_variation_1d(u, bc)
        max_tv_increase = max(max_tv_increase, tv_now - tv_prev)
        tv_prev = tv_now

        mass_now = float(np.sum(u) * dx)
        flux_err = abs((mass_now + cum_net_outflux) - mass_0)
        max_flux_mass_err = max(max_flux_mass_err, flux_err)

    mass_final = float(np.sum(u) * dx)
    raw_mass_drift = abs(mass_final - mass_0)
    flux_balanced_mass_err = abs((mass_final + cum_net_outflux) - mass_0)
    tv_final = _total_variation_1d(u, bc)
    entropy_final = float(np.sum(0.5 * u * u) * dx)
    # Quadratic entropy flux q(u) = (1/3) u^3
    entropy_change_adjusted = (entropy_final - entropy_0) + cum_entropy_outflux

    # Verify exact Godunov flux parity against compact Osher form
    u_probe_l = np.array([1.5, 0.8, -0.5, -1.2, 2.0, -1.0, 0.0])
    u_probe_r = np.array([0.4, 1.9, -1.3, 1.4, -1.0, -0.2, 0.0])
    f_branch = burgers_godunov_flux(u_probe_l, u_probe_r)
    f_compact = np.maximum(0.5 * np.maximum(u_probe_l, 0.0) ** 2, 0.5 * np.minimum(u_probe_r, 0.0) ** 2)
    godunov_formula_parity_err = float(np.max(np.abs(f_branch - f_compact)))

    conservation_ok = bool(
        (raw_mass_drift < 1.0e-13 if bc == "periodic" else True)
        and flux_balanced_mass_err < 1.0e-13
        and max_flux_mass_err < 1.0e-13
    )
    tvd_ok = bool(max_tv_increase <= 1.0e-13 and tv_final <= tv_0 + 1.0e-13)

    verification: dict[str, Any] = {
        "mass_initial": _clean_float(mass_0),
        "mass_final": _clean_float(mass_final),
        "raw_mass_drift": _clean_float(raw_mass_drift),
        "flux_balanced_mass_conservation_err": _clean_float(flux_balanced_mass_err),
        "max_step_flux_mass_err": _clean_float(max_flux_mass_err),
        "mass_conservation_verified": conservation_ok,
        "tv_initial": _clean_float(tv_0),
        "tv_final": _clean_float(tv_final),
        "max_step_tv_increase": _clean_float(max_tv_increase),
        "tvd_verified": tvd_ok,
        "entropy_initial": _clean_float(entropy_0),
        "entropy_final": _clean_float(entropy_final),
        "entropy_change_flux_adjusted": _clean_float(entropy_change_adjusted),
        "entropy_dissipative": bool(entropy_change_adjusted <= 1.0e-11),
        "godunov_flux_parity_err": _clean_float(godunov_formula_parity_err),
    }

    extra_witness: dict[str, Any] = {}
    scenario_specific_ok = True

    if scenario == "riemann_shock":
        s_exact = 0.5 * (u_l_val + u_r_val)
        x_shock_exact = x0 + s_exact * t
        # Check initial exact discrete shock position (cell-aligned x0_eff)
        x0_discrete = x_min + (mass_0 - u_r_val * (x_max - x_min)) / (u_l_val - u_r_val)
        x_shock_integral = x_min + (mass_final - u_r_val * (x_max - x_min)) / (u_l_val - u_r_val)
        s_num_integral = (x_shock_integral - x0_discrete) / t
        s_integral_err = abs(s_num_integral - s_exact)

        # Profile midpoint crossing shock location
        u_mid = 0.5 * (u_l_val + u_r_val)
        cross_idx = np.where((u[:-1] >= u_mid) & (u[1:] <= u_mid))[0]
        if cross_idx.size > 0:
            idx0 = int(cross_idx[0])
            denom = float(u[idx0] - u[idx0 + 1])
            frac = (float(u[idx0]) - u_mid) / denom if abs(denom) > 1.0e-14 else 0.5
            x_shock_profile = float(xc[idx0]) + frac * dx
        else:
            x_shock_profile = x_shock_integral
        s_num_profile = (x_shock_profile - x0_discrete) / t
        s_profile_err = abs(s_num_profile - s_exact)

        u_exact = _burgers_exact_riemann(xc, t, x0_discrete, u_l_val, u_r_val)
        l1_err = float(np.sum(np.abs(u - u_exact)) * dx)
        inside_domain = (x_min + 2.0 * dx < x_shock_exact < x_max - 2.0 * dx)
        rh_ok = bool(
            (s_integral_err < 1.0e-12 if inside_domain else True)
            and (s_profile_err < max(2.0 * dx / t, 0.05) if inside_domain else True)
        )
        scenario_specific_ok = rh_ok
        extra_witness["rankine_hugoniot"] = {
            "exact_shock_speed": _clean_float(s_exact),
            "x0_discrete": _clean_float(x0_discrete),
            "exact_shock_position": _clean_float(x0_discrete + s_exact * t),
            "integral_shock_position": _clean_float(x_shock_integral),
            "integral_shock_speed": _clean_float(s_num_integral),
            "integral_speed_err": _clean_float(s_integral_err),
            "profile_shock_position": _clean_float(x_shock_profile),
            "profile_shock_speed": _clean_float(s_num_profile),
            "profile_speed_err": _clean_float(s_profile_err),
            "l1_error_vs_exact": _clean_float(l1_err),
            "rankine_hugoniot_verified": rh_ok,
        }
        verification["rankine_hugoniot_verified"] = rh_ok

    elif scenario == "transonic_rarefaction":
        x0_discrete = x_min + float(np.sum(xc < x0)) * dx
        u_exact = _burgers_exact_riemann(xc, t, x0_discrete, u_l_val, u_r_val)
        l1_err = float(np.sum(np.abs(u - u_exact)) * dx)
        linf_err = float(np.max(np.abs(u - u_exact)))
        max_upward_jump = float(np.max(np.diff(u)))
        jump_ratio = max_upward_jump / (u_r_val - u_l_val)
        # An unphysical expansion shock leaves a jump ~ (u_R - u_L) (ratio ~ 1.0);
        # true rarefaction fan spreads over (u_R - u_L)*t so jump_ratio ~ dx / ((u_R - u_L)*t) << 0.25!
        no_expansion_shock = bool(jump_ratio < 0.2 and l1_err < 0.08 * (u_r_val - u_l_val))
        scenario_specific_ok = no_expansion_shock
        extra_witness["rarefaction_entropy"] = {
            "x0_discrete": _clean_float(x0_discrete),
            "l1_error_vs_exact_fan": _clean_float(l1_err),
            "linf_error_vs_exact_fan": _clean_float(linf_err),
            "max_cell_jump": _clean_float(max_upward_jump),
            "max_jump_to_initial_ratio": _clean_float(jump_ratio),
            "no_expansion_shock_verified": no_expansion_shock,
        }
        verification["rarefaction_entropy_verified"] = no_expansion_shock

    all_ok = bool(
        conservation_ok
        and tvd_ok
        and verification["entropy_dissipative"]
        and godunov_formula_parity_err < 1.0e-14
        and scenario_specific_ok
    )
    verification["all_invariants_verified"] = all_ok

    out: dict[str, Any] = {
        "ok": True,
        "action": "godunov_burgers_tvd_shock_witness",
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "scheme": scheme,
        "limiter": limiter if scheme == "muscl_tvd" else "none",
        "bc": bc,
        "nx": int(nx),
        "dx": _clean_float(dx),
        "cfl": _clean_float(cfl),
        "t_final": _clean_float(t),
        "steps": int(steps),
        "x_sample": _subsample_list(xc, 65),
        "u_initial_sample": _subsample_list(u0, 65),
        "u_final_sample": _subsample_list(u, 65),
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }
    out.update(extra_witness)
    return out


# ---------------------------------------------------------------------------
# 3. 1D Compressible Euler Equations — HLLC Solver + Exact Analytical Riemann
# ---------------------------------------------------------------------------


def _euler_prim_to_cons(rho: np.ndarray, u: np.ndarray, p: np.ndarray, gamma: float) -> np.ndarray:
    """Convert primitive (rho, u, p) to conserved U = (rho, rho*u, E) of shape (3, N)."""
    gm1 = gamma - 1.0
    m = rho * u
    e = p / gm1 + 0.5 * rho * u * u
    return np.vstack([rho, m, e])


def _euler_cons_to_prim(cons: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert conserved U (3, N) to primitive (rho, u, p) with positivity guard."""
    gm1 = gamma - 1.0
    rho = cons[0]
    if np.any(rho <= 0.0) or not np.all(np.isfinite(cons)):
        raise PDEOracleError("Non-positive density or non-finite state encountered in Euler solver.")
    u = cons[1] / rho
    p = gm1 * (cons[2] - 0.5 * rho * u * u)
    if np.any(p <= 0.0):
        raise PDEOracleError("Non-positive pressure encountered in Euler solver.")
    return rho, u, p


def _euler_flux_from_prim(rho: np.ndarray, u: np.ndarray, p: np.ndarray, gamma: float) -> np.ndarray:
    gm1 = gamma - 1.0
    e = p / gm1 + 0.5 * rho * u * u
    return np.vstack([rho * u, rho * u * u + p, u * (e + p)])


def euler_hllc_flux(
    rho_l: np.ndarray,
    u_l: np.ndarray,
    p_l: np.ndarray,
    rho_r: np.ndarray,
    u_r: np.ndarray,
    p_r: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Exact Toro-Spruce-Speares HLLC flux with Einfeldt-Roe positivity-preserving wave speeds."""
    gm1 = gamma - 1.0
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)

    e_l = p_l / gm1 + 0.5 * rho_l * u_l * u_l
    e_r = p_r / gm1 + 0.5 * rho_r * u_r * u_r
    h_l = (e_l + p_l) / rho_l
    h_r = (e_r + p_r) / rho_r

    # Roe-averaged velocity and sound speed
    sr_l = np.sqrt(rho_l)
    sr_r = np.sqrt(rho_r)
    inv_sr = 1.0 / (sr_l + sr_r)
    u_roe = (sr_l * u_l + sr_r * u_r) * inv_sr
    h_roe = (sr_l * h_l + sr_r * h_r) * inv_sr
    a2_roe = np.maximum(gm1 * (h_roe - 0.5 * u_roe * u_roe), 1.0e-15)
    a_roe = np.sqrt(a2_roe)

    # Einfeldt-Batten wave speed bounds (provably positivity-preserving)
    s_l = np.minimum(u_l - a_l, u_roe - a_roe)
    s_r = np.maximum(u_r + a_r, u_roe + a_roe)

    # Exact HLLC contact wave speed S_* (Toro Eq. 10.70)
    num = p_r - p_l + rho_l * u_l * (s_l - u_l) - rho_r * u_r * (s_r - u_r)
    den = rho_l * (s_l - u_l) - rho_r * (s_r - u_r)
    s_star = num / den

    u_cons_l = np.vstack([rho_l, rho_l * u_l, e_l])
    u_cons_r = np.vstack([rho_r, rho_r * u_r, e_r])
    f_l = np.vstack([rho_l * u_l, rho_l * u_l * u_l + p_l, u_l * (e_l + p_l)])
    f_r = np.vstack([rho_r * u_r, rho_r * u_r * u_r + p_r, u_r * (e_r + p_r)])

    # Star-left conserved state U_*L
    chi_l = rho_l * (s_l - u_l) / (s_l - s_star)
    e_star_l = (e_l / rho_l) + (s_star - u_l) * (s_star + p_l / (rho_l * (s_l - u_l)))
    u_star_l = np.vstack([chi_l, chi_l * s_star, chi_l * e_star_l])
    f_star_l = f_l + s_l[None, :] * (u_star_l - u_cons_l)

    # Star-right conserved state U_*R
    chi_r = rho_r * (s_r - u_r) / (s_r - s_star)
    e_star_r = (e_r / rho_r) + (s_star - u_r) * (s_star + p_r / (rho_r * (s_r - u_r)))
    u_star_r = np.vstack([chi_r, chi_r * s_star, chi_r * e_star_r])
    f_star_r = f_r + s_r[None, :] * (u_star_r - u_cons_r)

    flux = np.where(
        s_l[None, :] >= 0.0,
        f_l,
        np.where(
            s_star[None, :] >= 0.0,
            f_star_l,
            np.where(s_r[None, :] >= 0.0, f_star_r, f_r),
        ),
    )
    return flux


def solve_exact_euler_riemann(
    rho_l: float,
    u_l: float,
    p_l: float,
    rho_r: float,
    u_r: float,
    p_r: float,
    gamma: float,
) -> dict[str, Any]:
    """Exact analytical 1D Euler Riemann solver (Toro Ch. 4) via Newton-Raphson."""
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    a_l = math.sqrt(gamma * p_l / rho_l)
    a_r = math.sqrt(gamma * p_r / rho_r)

    # Pressure positivity / vacuum check
    if (2.0 * a_l / gm1 + 2.0 * a_r / gm1) <= (u_r - u_l):
        raise PDEOracleError("Riemann initial states generate a vacuum region.")

    al_const = 2.0 / (gp1 * rho_l)
    bl_const = (gm1 / gp1) * p_l
    ar_const = 2.0 / (gp1 * rho_r)
    br_const = (gm1 / gp1) * p_r

    def _fk(p: float, rho_k: float, p_k: float, a_k: float, ak: float, bk: float) -> tuple[float, float]:
        if p > p_k:
            q = math.sqrt(ak / (p + bk))
            f = (p - p_k) * q
            df = q * (1.0 - 0.5 * (p - p_k) / (p + bk))
            return f, df
        pr = p / p_k
        exp1 = gm1 / (2.0 * gamma)
        exp2 = -(gp1) / (2.0 * gamma)
        f = (2.0 * a_k / gm1) * (pr**exp1 - 1.0)
        df = (1.0 / (rho_k * a_k)) * (pr**exp2)
        return f, df

    # Two-rarefaction exact initial guess (always positive)
    z = gm1 / (2.0 * gamma)
    p_tr_num = a_l + a_r - 0.5 * gm1 * (u_r - u_l)
    p_tr_den = a_l / (p_l**z) + a_r / (p_r**z)
    p_star = max(1.0e-8, (p_tr_num / p_tr_den) ** (1.0 / z))

    newton_res = float("inf")
    for _ in range(80):
        fl, dfl = _fk(p_star, rho_l, p_l, a_l, al_const, bl_const)
        fr, dfr = _fk(p_star, rho_r, p_r, a_r, ar_const, br_const)
        f_val = fl + fr + (u_r - u_l)
        newton_res = abs(f_val)
        if newton_res < 1.0e-14:
            break
        df_val = dfl + dfr
        step = f_val / df_val
        p_next = p_star - step
        if p_next <= 0.0:
            p_next = 0.5 * p_star
        if abs(p_next - p_star) / max(1.0e-15, 0.5 * (p_next + p_star)) < 1.0e-14:
            p_star = p_next
            fl, _ = _fk(p_star, rho_l, p_l, a_l, al_const, bl_const)
            fr, _ = _fk(p_star, rho_r, p_r, a_r, ar_const, br_const)
            newton_res = abs(fl + fr + (u_r - u_l))
            break
        p_star = p_next

    fl, _ = _fk(p_star, rho_l, p_l, a_l, al_const, bl_const)
    fr, _ = _fk(p_star, rho_r, p_r, a_r, ar_const, br_const)
    u_star = 0.5 * (u_l + u_r) + 0.5 * (fr - fl)

    g_ratio = gm1 / gp1
    if p_star > p_l:
        left_wave = "shock"
        pr_l = p_star / p_l
        rho_star_l = rho_l * ((pr_l + g_ratio) / (g_ratio * pr_l + 1.0))
        s_l_shock = u_l - a_l * math.sqrt((gp1 / (2.0 * gamma)) * pr_l + (gm1 / (2.0 * gamma)))
        s_hl = s_l_shock
        s_tl = s_l_shock
        a_star_l = math.sqrt(gamma * p_star / rho_star_l)
    else:
        left_wave = "rarefaction"
        pr_l = p_star / p_l
        rho_star_l = rho_l * (pr_l ** (1.0 / gamma))
        a_star_l = a_l * (pr_l ** (gm1 / (2.0 * gamma)))
        s_hl = u_l - a_l
        s_tl = u_star - a_star_l

    if p_star > p_r:
        right_wave = "shock"
        pr_r = p_star / p_r
        rho_star_r = rho_r * ((pr_r + g_ratio) / (g_ratio * pr_r + 1.0))
        s_r_shock = u_r + a_r * math.sqrt((gp1 / (2.0 * gamma)) * pr_r + (gm1 / (2.0 * gamma)))
        s_hr = s_r_shock
        s_tr = s_r_shock
        a_star_r = math.sqrt(gamma * p_star / rho_star_r)
    else:
        right_wave = "rarefaction"
        pr_r = p_star / p_r
        rho_star_r = rho_r * (pr_r ** (1.0 / gamma))
        a_star_r = a_r * (pr_r ** (gm1 / (2.0 * gamma)))
        s_hr = u_r + a_r
        s_tr = u_star + a_star_r

    return {
        "gamma": gamma,
        "rho_l": rho_l,
        "u_l": u_l,
        "p_l": p_l,
        "a_l": a_l,
        "rho_r": rho_r,
        "u_r": u_r,
        "p_r": p_r,
        "a_r": a_r,
        "p_star": p_star,
        "u_star": u_star,
        "rho_star_l": rho_star_l,
        "rho_star_r": rho_star_r,
        "a_star_l": a_star_l,
        "a_star_r": a_star_r,
        "left_wave": left_wave,
        "right_wave": right_wave,
        "s_hl": s_hl,
        "s_tl": s_tl,
        "s_contact": u_star,
        "s_tr": s_tr,
        "s_hr": s_hr,
        "newton_residual": newton_res,
    }


def sample_exact_euler_riemann(exact: Mapping[str, Any], x: np.ndarray, t: float, x0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact analytical Euler Riemann solution (rho, u, p) at (x, t)."""
    gamma = float(exact["gamma"])
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    rho_out = np.empty_like(x, dtype=np.float64)
    u_out = np.empty_like(x, dtype=np.float64)
    p_out = np.empty_like(x, dtype=np.float64)

    s_vals = (x - x0) / t if t > 0.0 else np.where(x < x0, -1.0e12, 1.0e12)
    u_star = float(exact["u_star"])
    p_star = float(exact["p_star"])

    for idx, s in enumerate(s_vals):
        if s <= u_star:
            if exact["left_wave"] == "shock":
                if s <= exact["s_hl"]:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_l"], exact["u_l"], exact["p_l"]
                else:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_star_l"], u_star, p_star
            else:
                if s <= exact["s_hl"]:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_l"], exact["u_l"], exact["p_l"]
                elif s >= exact["s_tl"]:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_star_l"], u_star, p_star
                else:
                    a_l = exact["a_l"]
                    u_l = exact["u_l"]
                    c_fac = 2.0 / gp1 + (gm1 / (gp1 * a_l)) * (u_l - s)
                    rho_out[idx] = exact["rho_l"] * (c_fac ** (2.0 / gm1))
                    u_out[idx] = (2.0 / gp1) * (a_l + 0.5 * gm1 * u_l + s)
                    p_out[idx] = exact["p_l"] * (c_fac ** (2.0 * gamma / gm1))
        else:
            if exact["right_wave"] == "shock":
                if s >= exact["s_hr"]:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_r"], exact["u_r"], exact["p_r"]
                else:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_star_r"], u_star, p_star
            else:
                if s >= exact["s_hr"]:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_r"], exact["u_r"], exact["p_r"]
                elif s <= exact["s_tr"]:
                    rho_out[idx], u_out[idx], p_out[idx] = exact["rho_star_r"], u_star, p_star
                else:
                    a_r = exact["a_r"]
                    u_r = exact["u_r"]
                    c_fac = 2.0 / gp1 - (gm1 / (gp1 * a_r)) * (u_r - s)
                    rho_out[idx] = exact["rho_r"] * (c_fac ** (2.0 / gm1))
                    u_out[idx] = (2.0 / gp1) * (-a_r + 0.5 * gm1 * u_r + s)
                    p_out[idx] = exact["p_r"] * (c_fac ** (2.0 * gamma / gm1))

    return rho_out, u_out, p_out


def _pad_euler_prim(
    rho: np.ndarray,
    u: np.ndarray,
    p: np.ndarray,
    ng: int,
    bc: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if bc == "periodic":
        return (
            np.concatenate([rho[-ng:], rho, rho[:ng]]),
            np.concatenate([u[-ng:], u, u[:ng]]),
            np.concatenate([p[-ng:], p, p[:ng]]),
        )
    if bc == "outflow":
        return (
            np.concatenate([np.full(ng, rho[0]), rho, np.full(ng, rho[-1])]),
            np.concatenate([np.full(ng, u[0]), u, np.full(ng, u[-1])]),
            np.concatenate([np.full(ng, p[0]), p, np.full(ng, p[-1])]),
        )
    if bc == "reflective":
        return (
            np.concatenate([rho[ng - 1 :: -1], rho, rho[-1 : -ng - 1 : -1]]),
            np.concatenate([-u[ng - 1 :: -1], u, -u[-1 : -ng - 1 : -1]]),
            np.concatenate([p[ng - 1 :: -1], p, p[-1 : -ng - 1 : -1]]),
        )
    raise PDEOracleError(f"Unsupported Euler BC: {bc!r}.")


def _euler_interface_fluxes_hllc(
    cons: np.ndarray,
    gamma: float,
    scheme: str,
    bc: str,
) -> np.ndarray:
    """Compute (3, N+1) HLLC interface fluxes with optional positivity-preserving MUSCL-minmod."""
    rho, u, p = _euler_cons_to_prim(cons, gamma)
    rhog, ug, pg = _pad_euler_prim(rho, u, p, 2, bc)

    if scheme == "first_order":
        return euler_hllc_flux(rhog[1:-2], ug[1:-2], pg[1:-2], rhog[2:-1], ug[2:-1], pg[2:-1], gamma)

    # 2nd-order MUSCL-minmod in primitive variables with local positivity guard
    s_rho = _minmod(rhog[1:-1] - rhog[:-2], rhog[2:] - rhog[1:-1])
    s_u = _minmod(ug[1:-1] - ug[:-2], ug[2:] - ug[1:-1])
    s_p = _minmod(pg[1:-1] - pg[:-2], pg[2:] - pg[1:-1])

    rho_l = rhog[1:-2] + 0.5 * s_rho[:-1]
    u_l = ug[1:-2] + 0.5 * s_u[:-1]
    p_l = pg[1:-2] + 0.5 * s_p[:-1]

    rho_r = rhog[2:-1] - 0.5 * s_rho[1:]
    u_r = ug[2:-1] - 0.5 * s_u[1:]
    p_r = pg[2:-1] - 0.5 * s_p[1:]

    # Positivity fallback to 1st-order at any interface where extrapolated rho or p <= 0
    bad_l = (rho_l <= 1.0e-12) | (p_l <= 1.0e-12)
    bad_r = (rho_r <= 1.0e-12) | (p_r <= 1.0e-12)
    if np.any(bad_l):
        rho_l = np.where(bad_l, rhog[1:-2], rho_l)
        u_l = np.where(bad_l, ug[1:-2], u_l)
        p_l = np.where(bad_l, pg[1:-2], p_l)
    if np.any(bad_r):
        rho_r = np.where(bad_r, rhog[2:-1], rho_r)
        u_r = np.where(bad_r, ug[2:-1], u_r)
        p_r = np.where(bad_r, pg[2:-1], p_r)

    return euler_hllc_flux(rho_l, u_l, p_l, rho_r, u_r, p_r, gamma)


def euler_1d_hllc_sod_shock_tube_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: 1D Compressible Euler HLLC solver + exact analytical Riemann cross-check."""
    allowed = frozenset(
        {
            "scenario",
            "scheme",
            "bc",
            "nx",
            "domain",
            "t_final",
            "cfl",
            "gamma",
            "x0",
            "rho_left",
            "u_left",
            "p_left",
            "rho_right",
            "u_right",
            "p_right",
        }
    )
    _validate_allowed_keys(params, allowed, "euler_1d_hllc_sod_shock_tube")

    scenario = _assert_str_choice(
        params.get("scenario", "sod_shock_tube"),
        ("sod_shock_tube", "lax_shock_tube", "periodic_double_sod", "custom_riemann"),
        "scenario",
    )
    scheme = _assert_str_choice(params.get("scheme", "muscl_minmod"), ("first_order", "muscl_minmod"), "scheme")
    nx = _assert_int_range(params.get("nx", 200), MIN_FV_CELLS, MAX_FV_CELLS, "nx")
    gamma = _assert_float(params.get("gamma", 1.4), "gamma", lo=1.05, hi=3.0)

    if scenario == "sod_shock_tube":
        default_dom, default_bc, default_t, default_x0 = [0.0, 1.0], "outflow", 0.2, 0.5
        def_l = (1.0, 0.0, 1.0)
        def_r = (0.125, 0.0, 0.1)
    elif scenario == "lax_shock_tube":
        default_dom, default_bc, default_t, default_x0 = [0.0, 1.0], "outflow", 0.14, 0.5
        def_l = (0.445, 0.698, 3.528)
        def_r = (0.5, 0.0, 0.571)
    elif scenario == "periodic_double_sod":
        default_dom, default_bc, default_t, default_x0 = [0.0, 2.0], "periodic", 0.2, 0.5
        def_l = (1.0, 0.0, 1.0)
        def_r = (0.125, 0.0, 0.1)
    else:
        default_dom, default_bc, default_t, default_x0 = [0.0, 1.0], "outflow", 0.2, 0.5
        def_l = (1.0, 0.0, 1.0)
        def_r = (0.125, 0.0, 0.1)

    bc = _assert_str_choice(params.get("bc", default_bc), ("outflow", "periodic", "reflective"), "bc")
    x_min, x_max = _assert_domain(params.get("domain", default_dom), "domain")
    t_final = _assert_float(params.get("t_final", default_t), "t_final", strict_lo=0.0, hi=MAX_EULER_T)
    max_cfl = 0.85 if scheme == "first_order" else 0.45
    default_cfl = 0.7 if scheme == "first_order" else 0.4
    cfl = _assert_float(params.get("cfl", default_cfl), "cfl", lo=0.05, hi=max_cfl)
    x0 = _assert_float(params.get("x0", default_x0), "x0", strict_lo=x_min, strict_hi=x_max)

    rho_l = _assert_float(params.get("rho_left", def_l[0]), "rho_left", strict_lo=0.0, hi=1.0e4)
    u_l = _assert_float(params.get("u_left", def_l[1]), "u_left", lo=-1.0e3, hi=1.0e3)
    p_l = _assert_float(params.get("p_left", def_l[2]), "p_left", strict_lo=0.0, hi=1.0e5)
    rho_r = _assert_float(params.get("rho_right", def_r[0]), "rho_right", strict_lo=0.0, hi=1.0e4)
    u_r = _assert_float(params.get("u_right", def_r[1]), "u_right", lo=-1.0e3, hi=1.0e3)
    p_r = _assert_float(params.get("p_right", def_r[2]), "p_right", strict_lo=0.0, hi=1.0e5)

    dx = (x_max - x_min) / float(nx)
    xc = x_min + (np.arange(nx, dtype=np.float64) + 0.5) * dx

    if scenario == "periodic_double_sod":
        # Symmetric high-pressure slab in middle [0.25 L, 0.75 L] -> exact periodic conservation
        width = x_max - x_min
        mid_mask = (xc >= x_min + 0.25 * width) & (xc <= x_min + 0.75 * width)
        rho0 = np.where(mid_mask, rho_l, rho_r)
        u0 = np.where(mid_mask, u_l, u_r)
        p0 = np.where(mid_mask, p_l, p_r)
    else:
        left_mask = xc < x0
        rho0 = np.where(left_mask, rho_l, rho_r)
        u0 = np.where(left_mask, u_l, u_r)
        p0 = np.where(left_mask, p_l, p_r)

    cons = _euler_prim_to_cons(rho0, u0, p0, gamma)
    totals_0 = np.sum(cons, axis=1) * dx
    cum_net_outflux = np.zeros(3, dtype=np.float64)

    min_rho_all = float(np.min(rho0))
    min_p_all = float(np.min(p0))
    max_flux_cons_err = np.zeros(3, dtype=np.float64)

    t = 0.0
    steps = 0
    while t < t_final - 1.0e-15:
        if steps >= MAX_FV_STEPS:
            raise PDEOracleError(f"Euler HLLC integration exceeded MAX_FV_STEPS ({MAX_FV_STEPS}).")
        rho_c, u_c, p_c = _euler_cons_to_prim(cons, gamma)
        a_c = np.sqrt(gamma * p_c / rho_c)
        s_max = float(np.max(np.abs(u_c) + a_c))
        dt = min(cfl * dx / max(s_max, 1.0e-12), t_final - t)

        if scheme == "first_order":
            f0 = _euler_interface_fluxes_hllc(cons, gamma, "first_order", bc)
            cons_next = cons - (dt / dx) * (f0[:, 1:] - f0[:, :-1])
            step_out = dt * (f0[:, -1] - f0[:, 0])
        else:
            f0 = _euler_interface_fluxes_hllc(cons, gamma, "muscl_minmod", bc)
            c1 = cons - (dt / dx) * (f0[:, 1:] - f0[:, :-1])
            # Check stage positivity; fall back to 1st-order step if needed
            try:
                _euler_cons_to_prim(c1, gamma)
                f1 = _euler_interface_fluxes_hllc(c1, gamma, "muscl_minmod", bc)
                c2 = c1 - (dt / dx) * (f1[:, 1:] - f1[:, :-1])
                cons_next = 0.5 * (cons + c2)
                _euler_cons_to_prim(cons_next, gamma)
                step_out = 0.5 * dt * ((f0[:, -1] - f0[:, 0]) + (f1[:, -1] - f1[:, 0]))
            except PDEOracleError:
                f_fb = _euler_interface_fluxes_hllc(cons, gamma, "first_order", bc)
                cons_next = cons - (dt / dx) * (f_fb[:, 1:] - f_fb[:, :-1])
                step_out = dt * (f_fb[:, -1] - f_fb[:, 0])

        cons = cons_next
        cum_net_outflux += step_out
        t += dt
        steps += 1

        rho_n, _, p_n = _euler_cons_to_prim(cons, gamma)
        min_rho_all = min(min_rho_all, float(np.min(rho_n)))
        min_p_all = min(min_p_all, float(np.min(p_n)))

        totals_n = np.sum(cons, axis=1) * dx
        step_err = np.abs((totals_n + cum_net_outflux) - totals_0)
        max_flux_cons_err = np.maximum(max_flux_cons_err, step_err)

    rho_f, u_f, p_f = _euler_cons_to_prim(cons, gamma)
    totals_f = np.sum(cons, axis=1) * dx
    raw_deltas = np.abs(totals_f - totals_0)
    flux_balanced_errs = np.abs((totals_f + cum_net_outflux) - totals_0)

    positivity_ok = bool(min_rho_all > 0.0 and min_p_all > 0.0)
    conservation_ok = bool(
        np.all(flux_balanced_errs < 1.0e-12)
        and np.all(max_flux_cons_err < 1.0e-12)
        and (bool(np.all(raw_deltas < 1.0e-12)) if bc == "periodic" else True)
    )

    verification: dict[str, Any] = {
        "mass_initial": _clean_float(float(totals_0[0])),
        "mass_final": _clean_float(float(totals_f[0])),
        "momentum_initial": _clean_float(float(totals_0[1])),
        "momentum_final": _clean_float(float(totals_f[1])),
        "energy_initial": _clean_float(float(totals_0[2])),
        "energy_final": _clean_float(float(totals_f[2])),
        "raw_mass_drift": _clean_float(float(raw_deltas[0])),
        "raw_momentum_drift": _clean_float(float(raw_deltas[1])),
        "raw_energy_drift": _clean_float(float(raw_deltas[2])),
        "flux_balanced_mass_err": _clean_float(float(flux_balanced_errs[0])),
        "flux_balanced_momentum_err": _clean_float(float(flux_balanced_errs[1])),
        "flux_balanced_energy_err": _clean_float(float(flux_balanced_errs[2])),
        "max_conservation_err": _clean_float(float(np.max(flux_balanced_errs))),
        "conservation_verified": conservation_ok,
        "min_density_all_steps": _clean_float(min_rho_all),
        "min_pressure_all_steps": _clean_float(min_p_all),
        "positivity_verified": positivity_ok,
    }

    exact_block: dict[str, Any] | None = None
    exact_match_ok = True
    if scenario != "periodic_double_sod" and bc == "outflow":
        exact = solve_exact_euler_riemann(rho_l, u_l, p_l, rho_r, u_r, p_r, gamma)
        # Discrete interface x0 matching cell partition
        x0_disc = x_min + float(np.sum(xc < x0)) * dx
        rho_ex, u_ex, p_ex = sample_exact_euler_riemann(exact, xc, t, x0_disc)
        l1_rho = float(np.sum(np.abs(rho_f - rho_ex)) * dx)
        l1_u = float(np.sum(np.abs(u_f - u_ex)) * dx)
        l1_p = float(np.sum(np.abs(p_f - p_ex)) * dx)

        # Normalize L1 errors by scale of jump so general Riemann states work cleanly
        scale_rho = max(1.0, rho_l, rho_r)
        scale_u = max(1.0, abs(exact["u_star"]), abs(u_l), abs(u_r))
        scale_p = max(1.0, p_l, p_r)
        rel_l1_rho = l1_rho / (scale_rho * (x_max - x_min))
        rel_l1_u = l1_u / (scale_u * (x_max - x_min))
        rel_l1_p = l1_p / (scale_p * (x_max - x_min))

        # Check wave-plateau agreement in star-left and star-right interior windows
        x_hl = x0_disc + exact["s_hl"] * t
        x_tl = x0_disc + exact["s_tl"] * t
        x_contact = x0_disc + exact["s_contact"] * t
        x_tr = x0_disc + exact["s_tr"] * t
        x_hr = x0_disc + exact["s_hr"] * t

        # Midpoint sample inside star-left and star-right plateaus if wide enough
        star_l_err: float | None = None
        star_r_err: float | None = None
        if x_contact - x_tl > 4.0 * dx:
            mid_sl = 0.5 * (x_tl + x_contact)
            j_sl = int(np.argmin(np.abs(xc - mid_sl)))
            star_l_err = abs(float(rho_f[j_sl]) - exact["rho_star_l"])
        if x_tr - x_contact > 4.0 * dx:
            mid_sr = 0.5 * (x_contact + x_tr)
            j_sr = int(np.argmin(np.abs(xc - mid_sr)))
            star_r_err = abs(float(rho_f[j_sr]) - exact["rho_star_r"])

        waves_inside = (x_min + 2.0 * dx < x_hl) and (x_hr < x_max - 2.0 * dx)
        exact_match_ok = bool(
            exact["newton_residual"] < 1.0e-12
            and (
                (rel_l1_rho < 0.05 and rel_l1_u < 0.05 and rel_l1_p < 0.05)
                if (waves_inside and nx >= 100)
                else True
            )
        )
        exact_block = {
            "p_star": _clean_float(exact["p_star"]),
            "u_star": _clean_float(exact["u_star"]),
            "rho_star_left": _clean_float(exact["rho_star_l"]),
            "rho_star_right": _clean_float(exact["rho_star_r"]),
            "left_wave_type": exact["left_wave"],
            "right_wave_type": exact["right_wave"],
            "wave_speeds": {
                "left_head": _clean_float(exact["s_hl"]),
                "left_tail": _clean_float(exact["s_tl"]),
                "contact": _clean_float(exact["s_contact"]),
                "right_tail": _clean_float(exact["s_tr"]),
                "right_head": _clean_float(exact["s_hr"]),
            },
            "wave_positions_at_t": {
                "left_head": _clean_float(x_hl),
                "left_tail": _clean_float(x_tl),
                "contact": _clean_float(x_contact),
                "right_tail": _clean_float(x_tr),
                "right_head": _clean_float(x_hr),
            },
            "newton_residual": _clean_float(exact["newton_residual"]),
            "l1_error_rho": _clean_float(l1_rho),
            "l1_error_u": _clean_float(l1_u),
            "l1_error_p": _clean_float(l1_p),
            "rel_l1_error_rho": _clean_float(rel_l1_rho),
            "rel_l1_error_u": _clean_float(rel_l1_u),
            "rel_l1_error_p": _clean_float(rel_l1_p),
            "star_left_density_midpoint_err": _clean_float(star_l_err) if star_l_err is not None else None,
            "star_right_density_midpoint_err": _clean_float(star_r_err) if star_r_err is not None else None,
            "exact_riemann_match_verified": exact_match_ok,
        }
        verification["exact_riemann_match_verified"] = exact_match_ok

    all_ok = bool(conservation_ok and positivity_ok and exact_match_ok)
    verification["all_invariants_verified"] = all_ok

    out: dict[str, Any] = {
        "ok": True,
        "action": "euler_1d_hllc_sod_shock_tube",
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "scheme": scheme,
        "bc": bc,
        "gamma": _clean_float(gamma),
        "nx": int(nx),
        "dx": _clean_float(dx),
        "cfl": _clean_float(cfl),
        "t_final": _clean_float(t),
        "steps": int(steps),
        "x_sample": _subsample_list(xc, 65),
        "rho_sample": _subsample_list(rho_f, 65),
        "u_sample": _subsample_list(u_f, 65),
        "p_sample": _subsample_list(p_f, 65),
        "verification": verification,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if exact_block is not None:
        out["exact_riemann"] = exact_block
    return out


# ---------------------------------------------------------------------------
# 4. Exact Von Neumann Discrete Fourier CFL Stability Analyzer
# ---------------------------------------------------------------------------


def _eval_amplification_factor(
    scheme: str,
    theta: np.ndarray,
    nu: float,
    r: float,
) -> np.ndarray:
    """Evaluate exact complex Von Neumann amplification factor G(theta) for theta = k*dx."""
    s_half2 = np.sin(0.5 * theta) ** 2
    sin_th = np.sin(theta)
    if scheme == "ftcs":
        return (1.0 - 4.0 * r * s_half2) - 1j * nu * sin_th
    if scheme == "lax_friedrichs":
        return (1.0 - (2.0 + 4.0 * r) * s_half2) - 1j * nu * sin_th
    if scheme == "lax_wendroff":
        return (1.0 - 2.0 * (nu * nu + 2.0 * r) * s_half2) - 1j * nu * sin_th
    if scheme == "upwind":
        return (1.0 - (2.0 * abs(nu) + 4.0 * r) * s_half2) - 1j * nu * sin_th
    if scheme == "crank_nicolson":
        num = (1.0 - 2.0 * r * s_half2) - 0.5j * nu * sin_th
        den = (1.0 + 2.0 * r * s_half2) + 0.5j * nu * sin_th
        return num / den
    raise PDEOracleError(f"Unsupported Von Neumann scheme: {scheme!r}.")


def _exact_max_amplification(scheme: str, nu: float, r: float) -> tuple[float, float, str]:
    """Compute exact closed-form max |G(theta)| and argmax theta* in [0, pi].

    For explicit schemes, G(theta) = (1 - c * y) - i * nu * sin(theta) where
    y = sin^2(theta/2) in [0, 1] and sin^2(theta) = 4 y (1 - y).
    Therefore |G(theta)|^2 = 1 + (4 nu^2 - 2 c) y + (c^2 - 4 nu^2) y^2,
    a quadratic in y on [0, 1] whose EXACT global maximum occurs at y = 0, y = 1,
    or the interior critical point y_v = (c - 2 nu^2) / (c^2 - 4 nu^2) if in (0, 1)!
    """
    if scheme == "crank_nicolson":
        # |G|^2 = ((1 - 2ry)^2 + 0.25*nu^2*4y(1-y)) / ((1 + 2ry)^2 + 0.25*nu^2*4y(1-y)) <= 1
        # Max is ALWAYS 1.0 achieved at y = 0 (theta = 0)
        return 1.0, 0.0, "Unconditionally stable for all nu in R and r >= 0 (|G(theta)| <= 1)"

    if scheme == "ftcs":
        c = 4.0 * r
        crit = "nu == 0 and r <= 0.5 (pure diffusion); nu^2 <= 2*r <= 1 (advection-diffusion); unconditionally unstable for pure advection (r == 0, nu != 0)"
    elif scheme == "lax_friedrichs":
        c = 2.0 + 4.0 * r
        crit = "|nu| <= 1 for pure advection (r == 0); unstable for r > 0 since c = 2 + 4r > 2"
    elif scheme == "lax_wendroff":
        c = 2.0 * (nu * nu + 2.0 * r)
        crit = "|nu| <= 1 for pure advection (r == 0); nu^2 + 2r <= 1 for advection-diffusion"
    elif scheme == "upwind":
        c = 2.0 * abs(nu) + 4.0 * r
        crit = "|nu| <= 1 for pure advection (r == 0); |nu| + 2r <= 1 for advection-diffusion"
    else:
        raise PDEOracleError(f"Unsupported Von Neumann scheme: {scheme!r}.")

    # |G|^2(y) = 1 + B*y + A*y^2 on y in [0, 1]
    b_coef = 4.0 * nu * nu - 2.0 * c
    a_coef = c * c - 4.0 * nu * nu
    cand_y = [0.0, 1.0]
    if abs(a_coef) > 1.0e-15:
        y_v = -b_coef / (2.0 * a_coef)
        if 0.0 < y_v < 1.0:
            cand_y.append(y_v)
    best_y = 0.0
    best_g2 = 1.0
    for y in cand_y:
        g2 = max(0.0, 1.0 + b_coef * y + a_coef * y * y)
        if g2 > best_g2 + 1.0e-15 or (abs(g2 - best_g2) <= 1.0e-15 and y > best_y and g2 > 1.0 + 1.0e-14):
            best_g2 = g2
            best_y = y

    theta_star = 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, best_y))))
    return math.sqrt(best_g2), theta_star, crit


def _apply_periodic_fd_step(scheme: str, u: np.ndarray, nu: float, r: float) -> np.ndarray:
    """Apply ONE actual discrete finite-difference time step on a periodic complex vector u."""
    u_p = np.roll(u, -1)  # u_{j+1}
    u_m = np.roll(u, 1)   # u_{j-1}
    if scheme == "ftcs":
        return u - 0.5 * nu * (u_p - u_m) + r * (u_p - 2.0 * u + u_m)
    if scheme == "lax_friedrichs":
        return 0.5 * (u_p + u_m) - 0.5 * nu * (u_p - u_m) + r * (u_p - 2.0 * u + u_m)
    if scheme == "lax_wendroff":
        return u - 0.5 * nu * (u_p - u_m) + (0.5 * nu * nu + r) * (u_p - 2.0 * u + u_m)
    if scheme == "upwind":
        adv = -nu * (u - u_m) if nu >= 0.0 else -nu * (u_p - u)
        return u + adv + r * (u_p - 2.0 * u + u_m)
    if scheme == "crank_nicolson":
        n = u.size
        # (I + 0.25*nu*(S+ - S-) - 0.5*r*(S+ - 2I + S-)) u^{n+1} = (I - 0.25*nu*(S+ - S-) + 0.5*r*(S+ - 2I + S-)) u^n
        rhs = u - 0.25 * nu * (u_p - u_m) + 0.5 * r * (u_p - 2.0 * u + u_m)
        lhs = np.zeros((n, n), dtype=np.complex128)
        idx = np.arange(n)
        lhs[idx, idx] = 1.0 + r
        lhs[idx, (idx + 1) % n] = 0.25 * nu - 0.5 * r
        lhs[idx, (idx - 1) % n] = -0.25 * nu - 0.5 * r
        return np.linalg.solve(lhs, rhs)
    raise PDEOracleError(f"Unsupported Von Neumann scheme: {scheme!r}.")


def von_neumann_cfl_stability_analyzer_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Von Neumann |G(k)| stability analyzer + direct stencil mode witness."""
    allowed = frozenset(
        {
            "scheme",
            "pde_type",
            "cfl",
            "diffusion_r",
            "advection_speed",
            "diffusivity",
            "dx",
            "dt",
            "num_wavenumbers",
            "empirical_nx",
            "empirical_steps",
        }
    )
    _validate_allowed_keys(params, allowed, "von_neumann_cfl_stability_analyzer")

    scheme = _assert_str_choice(
        params.get("scheme", "ftcs"),
        ("ftcs", "lax_friedrichs", "lax_wendroff", "upwind", "crank_nicolson"),
        "scheme",
    )
    pde_type = _assert_str_choice(
        params.get("pde_type", "advection"),
        ("advection", "diffusion", "advection_diffusion"),
        "pde_type",
    )

    dx = _assert_float(params.get("dx", 0.05), "dx", strict_lo=0.0, hi=100.0)

    # Always validate optional numeric parameters whenever present (fail closed!)
    if "cfl" in params:
        _assert_float(params["cfl"], "cfl", lo=-50.0, hi=50.0)
    if "diffusion_r" in params:
        _assert_float(params["diffusion_r"], "diffusion_r", lo=0.0, hi=50.0)
    if "dt" in params:
        _assert_float(params["dt"], "dt", strict_lo=0.0, hi=100.0)
    if "advection_speed" in params:
        _assert_float(params["advection_speed"], "advection_speed", lo=-1.0e3, hi=1.0e3)
    if "diffusivity" in params:
        _assert_float(params["diffusivity"], "diffusivity", lo=0.0, hi=1.0e3)

    if "dt" in params and ("advection_speed" in params or "diffusivity" in params):
        dt = _assert_float(params["dt"], "dt", strict_lo=0.0, hi=100.0)
        a_speed = _assert_float(params.get("advection_speed", 0.0 if pde_type == "diffusion" else 1.0), "advection_speed", lo=-1.0e3, hi=1.0e3)
        alpha = _assert_float(params.get("diffusivity", 0.0 if pde_type == "advection" else 0.01), "diffusivity", lo=0.0, hi=1.0e3)
        nu = (a_speed * dt) / dx if pde_type != "diffusion" else 0.0
        r = (alpha * dt) / (dx * dx) if pde_type != "advection" else 0.0
    else:
        if pde_type == "advection":
            nu = _assert_float(params.get("cfl", 0.8), "cfl", lo=-50.0, hi=50.0)
            r = 0.0
        elif pde_type == "diffusion":
            nu = 0.0
            r = _assert_float(params.get("diffusion_r", 0.4), "diffusion_r", lo=0.0, hi=50.0)
        else:
            nu = _assert_float(params.get("cfl", 0.5), "cfl", lo=-50.0, hi=50.0)
            r = _assert_float(params.get("diffusion_r", 0.25), "diffusion_r", lo=0.0, hi=50.0)
        dt = dx
        a_speed = nu * dx / dt
        alpha = r * dx * dx / dt

    m_grid = _assert_int_range(params.get("num_wavenumbers", 1024), MIN_VN_GRID, MAX_VN_GRID, "num_wavenumbers")
    emp_nx = _assert_int_range(params.get("empirical_nx", 64), 16, MAX_VN_EMPIRICAL_N, "empirical_nx")
    emp_steps = _assert_int_range(params.get("empirical_steps", 4), 1, MAX_VN_EMPIRICAL_STEPS, "empirical_steps")

    # 1. Exact closed-form analytical maximum |G| and argmax theta*
    exact_max_g, exact_theta_star, stability_criterion = _exact_max_amplification(scheme, nu, r)
    exact_k_star = exact_theta_star / dx
    is_stable = bool(exact_max_g <= 1.0 + ZERO_TOL)

    # 2. Dense Fourier grid scan across [-pi, pi]
    thetas = np.linspace(-math.pi, math.pi, m_grid + 1)
    g_vals = _eval_amplification_factor(scheme, thetas, nu, r)
    abs_g = np.abs(g_vals)
    idx_grid_max = int(np.argmax(abs_g))
    grid_max_g = float(abs_g[idx_grid_max])
    grid_theta_star = abs(float(thetas[idx_grid_max]))
    analytical_vs_grid_err = abs(exact_max_g - grid_max_g)

    # 3. Direct empirical finite-difference stencil verification on closest grid-aligned Fourier mode
    # Pick integer mode m_mode in [0, emp_nx // 2] closest to exact_theta_star * emp_nx / (2*pi)
    m_mode = int(round(exact_theta_star * emp_nx / (2.0 * math.pi)))
    m_mode = max(0, min(emp_nx // 2, m_mode))
    theta_mode = 2.0 * math.pi * m_mode / float(emp_nx)
    g_mode_theory = complex(_eval_amplification_factor(scheme, np.array([theta_mode]), nu, r)[0])
    abs_g_mode_theory = abs(g_mode_theory)

    j_idx = np.arange(emp_nx, dtype=np.float64)
    u_mode = np.exp(1j * theta_mode * j_idx)
    norm_prev = float(np.linalg.norm(u_mode))
    step_ratios: list[float] = []
    max_mode_complex_err = 0.0
    for _ in range(emp_steps):
        u_next = _apply_periodic_fd_step(scheme, u_mode, nu, r)
        norm_next = float(np.linalg.norm(u_next))
        step_ratios.append(norm_next / max(1.0e-30, norm_prev))
        # Exact eigenfunction check: T(e^{i theta j}) == G(theta) e^{i theta j}
        eig_err = float(np.max(np.abs(u_next - g_mode_theory * u_mode))) / max(1.0, float(np.max(np.abs(u_mode))))
        max_mode_complex_err = max(max_mode_complex_err, eig_err)
        u_mode = u_next
        norm_prev = norm_next

    empirical_ratio_err = max(abs(rt - abs_g_mode_theory) for rt in step_ratios)
    stencil_parity_ok = bool(empirical_ratio_err < 1.0e-12 and max_mode_complex_err < 1.0e-12)

    # 4. Dispersion / dissipation sample at theta = pi/4
    th_ref = 0.25 * math.pi
    g_ref = complex(_eval_amplification_factor(scheme, np.array([th_ref]), nu, r)[0])
    dissipation_at_pi4 = 1.0 - abs(g_ref)
    phase_speed_ratio_at_pi4: float | None = None
    if abs(nu) > 1.0e-12 and pde_type == "advection":
        phase_num = -math.atan2(g_ref.imag, g_ref.real)
        phase_exact = nu * th_ref
        phase_speed_ratio_at_pi4 = phase_num / phase_exact

    # 5. Growth witness if unstable
    growth_10_steps = min(exact_max_g**10, 1.0e30) if exact_max_g > 1.0 else exact_max_g**10
    grid_vs_exact_ok = bool(analytical_vs_grid_err < 1.0e-4)
    all_ok = bool(stencil_parity_ok and grid_vs_exact_ok)

    return {
        "ok": True,
        "action": "von_neumann_cfl_stability_analyzer",
        "schema_version": SCHEMA_VERSION,
        "scheme": scheme,
        "pde_type": pde_type,
        "parameters": {
            "cfl_nu": _clean_float(nu),
            "diffusion_r": _clean_float(r),
            "dx": _clean_float(dx),
            "dt": _clean_float(dt),
            "advection_speed": _clean_float(a_speed),
            "diffusivity": _clean_float(alpha),
        },
        "stability": {
            "is_stable": is_stable,
            "verdict": "STABLE" if is_stable else "UNSTABLE",
            "max_amplification_factor": _clean_float(exact_max_g),
            "argmax_theta_star": _clean_float(exact_theta_star),
            "argmax_wavenumber_k_star": _clean_float(exact_k_star),
            "unstable_wavenumber_k_star": None if is_stable else _clean_float(exact_k_star),
            "growth_factor_10_steps": _clean_float(growth_10_steps),
            "stability_criterion": stability_criterion,
        },
        "dispersion_and_dissipation": {
            "reference_theta": _clean_float(th_ref),
            "abs_G_at_pi4": _clean_float(abs(g_ref)),
            "dissipation_at_pi4": _clean_float(dissipation_at_pi4),
            "phase_speed_ratio_at_pi4": _clean_float(phase_speed_ratio_at_pi4) if phase_speed_ratio_at_pi4 is not None else None,
        },
        "spectrum_sample": {
            "theta": _subsample_list(thetas[m_grid // 2 :], 33),
            "abs_G": _subsample_list(abs_g[m_grid // 2 :], 33),
        },
        "verification": {
            "grid_max_amplification": _clean_float(grid_max_g),
            "grid_argmax_theta": _clean_float(grid_theta_star),
            "analytical_vs_grid_err": _clean_float(analytical_vs_grid_err),
            "empirical_mode_index": int(m_mode),
            "empirical_mode_theta": _clean_float(theta_mode),
            "empirical_theory_abs_G": _clean_float(abs_g_mode_theory),
            "empirical_observed_abs_G": _clean_float(step_ratios[0]),
            "empirical_ratio_err": _clean_float(empirical_ratio_err),
            "empirical_eigenfunction_err": _clean_float(max_mode_complex_err),
            "stencil_parity_verified": stencil_parity_ok,
            "all_invariants_verified": all_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. 5th-Order Jiang-Shu WENO5 Smooth Convergence & Non-Overshoot Shock Audit
# ---------------------------------------------------------------------------


def weno5_reconstruct_left(
    v: np.ndarray,
    *,
    variant: str = "weno5_js",
    eps: float = 1.0e-6,
    return_weights: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Jiang-Shu 5th-order left-biased WENO5 reconstruction of interface values v_{j+1/2}^-.

    Input `v` is a periodic 1D array of length N. Returns array of length N
    whose entry `j` is the reconstructed value at interface x_{j+1/2}.
    """
    vm2 = np.roll(v, 2)
    vm1 = np.roll(v, 1)
    v0 = v
    vp1 = np.roll(v, -1)
    vp2 = np.roll(v, -2)

    # Three 3rd-order candidate polynomials at x_{j+1/2}
    q0 = (2.0 * vm2 - 7.0 * vm1 + 11.0 * v0) / 6.0
    q1 = (-vm1 + 5.0 * v0 + 2.0 * vp1) / 6.0
    q2 = (2.0 * v0 + 5.0 * vp1 - vp2) / 6.0

    # Jiang-Shu (1996) smoothness indicators beta_0, beta_1, beta_2
    c13_12 = 13.0 / 12.0
    b0 = c13_12 * (vm2 - 2.0 * vm1 + v0) ** 2 + 0.25 * (vm2 - 4.0 * vm1 + 3.0 * v0) ** 2
    b1 = c13_12 * (vm1 - 2.0 * v0 + vp1) ** 2 + 0.25 * (vm1 - vp1) ** 2
    b2 = c13_12 * (v0 - 2.0 * vp1 + vp2) ** 2 + 0.25 * (3.0 * v0 - 4.0 * vp1 + vp2) ** 2

    d0, d1, d2 = 0.1, 0.6, 0.3
    if variant == "weno5_js":
        a0 = d0 / ((eps + b0) ** 2)
        a1 = d1 / ((eps + b1) ** 2)
        a2 = d2 / ((eps + b2) ** 2)
    elif variant == "weno5_z":
        tau5 = np.abs(b0 - b2)
        a0 = d0 * (1.0 + (tau5 / (eps + b0)) ** 2)
        a1 = d1 * (1.0 + (tau5 / (eps + b1)) ** 2)
        a2 = d2 * (1.0 + (tau5 / (eps + b2)) ** 2)
    elif variant == "linear5":
        a0 = np.full_like(v, d0)
        a1 = np.full_like(v, d1)
        a2 = np.full_like(v, d2)
    else:
        raise PDEOracleError(f"Unsupported WENO variant: {variant!r}.")

    a_sum = a0 + a1 + a2
    w0 = a0 / a_sum
    w1 = a1 / a_sum
    w2 = a2 / a_sum
    v_hat = w0 * q0 + w1 * q1 + w2 * q2
    if return_weights:
        return v_hat, np.vstack([w0, w1, w2])
    return v_hat


def _weno5_advection_rhs(u: np.ndarray, a: float, dx: float, variant: str, eps: float) -> np.ndarray:
    """Conservative WENO5 finite-difference RHS for u_t + a u_x = 0 on periodic domain."""
    if a >= 0.0:
        f_hat = weno5_reconstruct_left(a * u, variant=variant, eps=eps)
        return -(f_hat - np.roll(f_hat, 1)) / dx
    # For a < 0, mirror symmetry gives exact right-biased flux
    f_rev = weno5_reconstruct_left((-a) * u[::-1], variant=variant, eps=eps)
    f_hat_right = -f_rev[::-1]  # at x_{j-1/2}
    return -(np.roll(f_hat_right, -1) - f_hat_right) / dx


def _weno5_advect_ssprk3(
    u0: np.ndarray,
    a: float,
    dx: float,
    t_final: float,
    dt_fixed: float,
    variant: str,
    eps: float,
) -> tuple[np.ndarray, int]:
    """3rd-order TVD SSP-RK3 time integration (Shu-Osher 1988) for WENO5 advection."""
    u = u0.copy()
    t = 0.0
    steps = 0
    while t < t_final - 1.0e-15:
        if steps >= MAX_WENO_STEPS:
            raise PDEOracleError(f"WENO5 advection exceeded MAX_WENO_STEPS ({MAX_WENO_STEPS}).")
        dt = min(dt_fixed, t_final - t)
        u1 = u + dt * _weno5_advection_rhs(u, a, dx, variant, eps)
        u2 = 0.75 * u + 0.25 * (u1 + dt * _weno5_advection_rhs(u1, a, dx, variant, eps))
        u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * _weno5_advection_rhs(u2, a, dx, variant, eps))
        t += dt
        steps += 1
    return u, steps


def _fit_loglog_slope(ns: Sequence[int], errs: Sequence[float]) -> float:
    log_h = np.log(1.0 / np.asarray(ns, dtype=np.float64))
    log_e = np.log(np.maximum(np.asarray(errs, dtype=np.float64), 1.0e-300))
    slope, _ = np.polyfit(log_h, log_e, 1)
    return float(slope)


def weno5_smooth_and_shock_flux_audit_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Jiang-Shu WENO5 5th-order smooth convergence & non-overshoot shock audit."""
    allowed = frozenset(
        {
            "variant",
            "eps",
            "convergence_ns",
            "advection_speed",
            "t_smooth",
            "t_shock",
            "shock_nx",
            "cfl_shock",
            "include_time_evolved_convergence",
        }
    )
    _validate_allowed_keys(params, allowed, "weno5_smooth_and_shock_flux_audit")

    variant = _assert_str_choice(params.get("variant", "weno5_js"), ("weno5_js", "weno5_z"), "variant")
    eps = _assert_float(params.get("eps", 1.0e-6), "eps", strict_lo=0.0, hi=1.0e-2)
    a_speed = _assert_float(params.get("advection_speed", 1.0), "advection_speed", lo=-10.0, hi=10.0)
    if abs(a_speed) < 1.0e-6:
        raise PDEOracleError("Parameter 'advection_speed' must be nonzero.")

    raw_ns = params.get("convergence_ns", [16, 32, 64, 128])
    if not isinstance(raw_ns, (list, tuple)) or not (2 <= len(raw_ns) <= MAX_WENO_SWEEP_LEN):
        raise PDEOracleError(f"convergence_ns must be a list of 2..{MAX_WENO_SWEEP_LEN} integers.")
    ns = [_assert_int_range(v, MIN_WENO_CELLS, MAX_WENO_CELLS, f"convergence_ns[{i}]") for i, v in enumerate(raw_ns)]
    if sorted(set(ns)) != ns:
        raise PDEOracleError("convergence_ns must be strictly increasing unique integers.")

    t_smooth = _assert_float(params.get("t_smooth", 0.2), "t_smooth", strict_lo=0.0, hi=MAX_WENO_T)
    t_shock = _assert_float(params.get("t_shock", 0.3), "t_shock", strict_lo=0.0, hi=MAX_WENO_T)
    shock_nx = _assert_int_range(params.get("shock_nx", 128), 32, MAX_WENO_CELLS, "shock_nx")
    cfl_shock = _assert_float(params.get("cfl_shock", 0.4), "cfl_shock", lo=0.05, hi=0.6)
    include_time_conv = _assert_bool(params.get("include_time_evolved_convergence", True), "include_time_evolved_convergence")

    # Part A: Smooth sine wave u(x) = sin(2*pi*x) on [0, 1] periodic
    # 1) Pure spatial WENO5 flux-derivative operator: L(u) = -(f_{j+1/2} - f_{j-1/2})/dx vs exact -a*u'(x)
    spatial_table: list[dict[str, Any]] = []
    time_table: list[dict[str, Any]] = []

    for n in ns:
        dx = 1.0 / float(n)
        x = (np.arange(n, dtype=np.float64) + 0.5) * dx
        u0 = np.sin(2.0 * math.pi * x)
        exact_rhs = -a_speed * (2.0 * math.pi) * np.cos(2.0 * math.pi * x)
        num_rhs = _weno5_advection_rhs(u0, a_speed, dx, variant, eps)
        err_rhs = np.abs(num_rhs - exact_rhs)
        l1_sp = float(np.mean(err_rhs))
        linf_sp = float(np.max(err_rhs))
        spatial_table.append({"n": n, "dx": _clean_float(dx), "l1_err": _clean_float(l1_sp), "linf_err": _clean_float(linf_sp)})

        if include_time_conv:
            # Choose dt = min(0.4*dx/|a|, 0.5 * dx^(5/3) / |a|) so SSP-RK3 temporal error O(dt^3) = O(dx^5)
            dt_53 = min(0.4 * dx / abs(a_speed), 0.6 * (dx ** (5.0 / 3.0)) / abs(a_speed))
            u_num, n_steps = _weno5_advect_ssprk3(u0, a_speed, dx, t_smooth, dt_53, variant, eps)
            u_ex = np.sin(2.0 * math.pi * (x - a_speed * t_smooth))
            err_t = np.abs(u_num - u_ex)
            l1_t = float(np.mean(err_t))
            linf_t = float(np.max(err_t))
            mass_drift = abs(float(np.sum(u_num) - np.sum(u0)) * dx)
            time_table.append(
                {
                    "n": n,
                    "dx": _clean_float(dx),
                    "steps": int(n_steps),
                    "l1_err": _clean_float(l1_t),
                    "linf_err": _clean_float(linf_t),
                    "mass_conservation_err": _clean_float(mass_drift),
                }
            )

    # Pairwise and least-squares convergence slopes
    spatial_l1_slope = _fit_loglog_slope(ns, [r["l1_err"] for r in spatial_table])
    spatial_linf_slope = _fit_loglog_slope(ns, [r["linf_err"] for r in spatial_table])
    spatial_pair_l1 = [
        _clean_float(math.log(spatial_table[i]["l1_err"] / spatial_table[i + 1]["l1_err"]) / math.log(ns[i + 1] / ns[i]))
        for i in range(len(ns) - 1)
    ]

    time_l1_slope: float | None = None
    time_linf_slope: float | None = None
    time_max_mass_err = 0.0
    if include_time_conv and time_table:
        time_l1_slope = _fit_loglog_slope(ns, [r["l1_err"] for r in time_table])
        time_linf_slope = _fit_loglog_slope(ns, [r["linf_err"] for r in time_table])
        time_max_mass_err = max(r["mass_conservation_err"] for r in time_table)

    # Part B: Sharp step discontinuity audit (static reconstruction + time-evolved square wave)
    dx_s = 1.0 / float(shock_nx)
    x_s = (np.arange(shock_nx, dtype=np.float64) + 0.5) * dx_s
    u_step0 = np.where((x_s >= 0.25) & (x_s <= 0.75), 1.0, 0.0)

    # Static single-reconstruction non-overshoot & weight-adaptation witness
    v_hat_weno, weights_weno = weno5_reconstruct_left(u_step0, variant=variant, eps=eps, return_weights=True)
    v_hat_lin5 = weno5_reconstruct_left(u_step0, variant="linear5", eps=eps)
    static_weno_overshoot = max(0.0, float(np.max(v_hat_weno)) - 1.0, -float(np.min(v_hat_weno)))
    static_lin5_overshoot = max(0.0, float(np.max(v_hat_lin5)) - 1.0, -float(np.min(v_hat_lin5)))

    # At the rising discontinuity interface where u[j]=0 and u[j+1]=1, stencil q2 crosses jump
    # while q0 lies strictly in the smooth 0-region -> w2 must be tiny (< 1e-5)!
    jump_indices = np.where((u_step0 < 0.5) & (np.roll(u_step0, -1) > 0.5))[0]
    crossed_stencil_weight = float(weights_weno[2, int(jump_indices[0])]) if jump_indices.size > 0 else 0.0

    # Time-evolved square-wave advection: WENO5 vs unlimited 5th-order linear upwind
    dt_s = cfl_shock * dx_s / abs(a_speed)
    u_step_weno, shock_steps = _weno5_advect_ssprk3(u_step0, a_speed, dx_s, t_shock, dt_s, variant, eps)
    u_step_lin5, _ = _weno5_advect_ssprk3(u_step0, a_speed, dx_s, t_shock, dt_s, "linear5", eps)

    evolved_weno_overshoot = max(0.0, float(np.max(u_step_weno)) - 1.0)
    evolved_weno_undershoot = max(0.0, -float(np.min(u_step_weno)))
    evolved_weno_max_osc = max(evolved_weno_overshoot, evolved_weno_undershoot)

    evolved_lin5_overshoot = max(0.0, float(np.max(u_step_lin5)) - 1.0)
    evolved_lin5_undershoot = max(0.0, -float(np.min(u_step_lin5)))
    evolved_lin5_max_osc = max(evolved_lin5_overshoot, evolved_lin5_undershoot)

    shock_mass_err = abs(float(np.sum(u_step_weno) - np.sum(u_step0)) * dx_s)
    tv_initial_step = _total_variation_1d(u_step0, "periodic")
    tv_weno_step = _total_variation_1d(u_step_weno, "periodic")
    tv_lin5_step = _total_variation_1d(u_step_lin5, "periodic")

    # Verification verdicts
    smooth_5th_order_ok = bool(
        spatial_l1_slope >= 4.7
        and spatial_linf_slope >= 4.7
        and (time_l1_slope >= 4.7 if time_l1_slope is not None else True)
    )
    shock_non_overshoot_ok = bool(
        static_weno_overshoot < 1.0e-5
        and crossed_stencil_weight < 1.0e-5
        and evolved_weno_max_osc < 1.0e-2
        and evolved_weno_max_osc < 0.25 * evolved_lin5_max_osc
        and tv_weno_step < tv_lin5_step
    )
    mass_ok = bool(shock_mass_err < 1.0e-13 and time_max_mass_err < 1.0e-13)
    all_ok = bool(smooth_5th_order_ok and shock_non_overshoot_ok and mass_ok)

    return {
        "ok": True,
        "action": "weno5_smooth_and_shock_flux_audit",
        "schema_version": SCHEMA_VERSION,
        "variant": variant,
        "eps": _clean_float(eps),
        "advection_speed": _clean_float(a_speed),
        "smooth_convergence": {
            "ns": ns,
            "spatial_flux_derivative_table": spatial_table,
            "spatial_l1_slope": _clean_float(spatial_l1_slope),
            "spatial_linf_slope": _clean_float(spatial_linf_slope),
            "spatial_pairwise_l1_slopes": spatial_pair_l1,
            "time_evolved_table": time_table if include_time_conv else [],
            "time_evolved_l1_slope": _clean_float(time_l1_slope) if time_l1_slope is not None else None,
            "time_evolved_linf_slope": _clean_float(time_linf_slope) if time_linf_slope is not None else None,
            "fifth_order_slope_verified": smooth_5th_order_ok,
        },
        "shock_discontinuity_audit": {
            "shock_nx": int(shock_nx),
            "t_shock": _clean_float(t_shock),
            "steps": int(shock_steps),
            "static_weno5_max_overshoot": _clean_float(static_weno_overshoot),
            "static_linear5_max_overshoot": _clean_float(static_lin5_overshoot),
            "crossed_stencil_weight_at_jump": _clean_float(crossed_stencil_weight),
            "evolved_weno5_overshoot": _clean_float(evolved_weno_overshoot),
            "evolved_weno5_undershoot": _clean_float(evolved_weno_undershoot),
            "evolved_weno5_max_oscillation": _clean_float(evolved_weno_max_osc),
            "evolved_linear5_max_oscillation": _clean_float(evolved_lin5_max_osc),
            "tv_initial": _clean_float(tv_initial_step),
            "tv_weno5_final": _clean_float(tv_weno_step),
            "tv_linear5_final": _clean_float(tv_lin5_step),
            "mass_conservation_err": _clean_float(shock_mass_err),
            "x_sample": _subsample_list(x_s, 65),
            "u_weno5_sample": _subsample_list(u_step_weno, 65),
            "u_linear5_sample": _subsample_list(u_step_lin5, 65),
            "oscillation_free_verified": shock_non_overshoot_ok,
        },
        "verification": {
            "fifth_order_slope_verified": smooth_5th_order_ok,
            "oscillation_free_verified": shock_non_overshoot_ok,
            "mass_conservation_verified": mass_ok,
            "max_mass_conservation_err": _clean_float(max(shock_mass_err, time_max_mass_err)),
            "all_invariants_verified": all_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-50E Tool #141 / Super-Engine #95: Chebyshev-Gauss-Lobatto Spectral Collocation "
                "1D/2D BVP Solver (exponential <1e-12 convergence), Conservative Finite-Volume Godunov "
                "& MUSCL/Minmod TVD Inviscid Burgers Solver (exact conservation, Rankine-Hugoniot shock "
                "speed, entropy rarefaction), 1D Compressible Euler HLLC Shock-Tube Solver cross-checked "
                "against Exact Analytical Newton-Raphson Riemann Solver, Exact Von Neumann |G(k)| CFL "
                "Stability Analyzer (FTCS/Lax-Friedrichs/Lax-Wendroff/Upwind/Crank-Nicolson), and "
                "5th-Order Jiang-Shu WENO5 Smooth & Shock Flux Audit Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "PDE numerical analysis & conservation witness action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameters object.",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


PDE_GODUNOV_CHEBYSHEV_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = PDE_GODUNOV_CHEBYSHEV_SCHEMA
TOOL_SCHEMA: dict[str, Any] = PDE_GODUNOV_CHEBYSHEV_SCHEMA


def dispatch_pde_godunov_chebyshev_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Wave-50E Tool #141 / Super-Engine #95."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required arguments payload.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Arguments must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        has_action = "action" in parsed_args
        has_mode = "mode" in parsed_args
        if has_action:
            raw_action = parsed_args["action"]
            if not isinstance(raw_action, str) or not raw_action.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_action.strip()
        elif has_mode:
            raw_mode = parsed_args["mode"]
            if not isinstance(raw_mode, str) or not raw_mode.strip():
                return _error_response("Argument 'mode' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_mode.strip()
        else:
            return _error_response(
                f"Missing required string field 'action'. Valid actions: {list(VALID_ACTIONS)}.",
                code="MISSING_ACTION",
            )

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
                return _error_response(
                    "Field 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response(
                        "JSON 'params' exceeds MAX_JSON_ARG_BYTES.",
                        action=action_name,
                        code="PAYLOAD_TOO_LARGE",
                    )
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response(
                        "Field 'params' must decode to a JSON object.",
                        action=action_name,
                        code="INVALID_PARAMS",
                    )
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON object string, got {type(raw_inner).__name__}.",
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
            drop_keys = {"action"} if has_action else {"mode"}
            p_dict = {k: v for k, v in parsed_args.items() if k not in drop_keys}

        _validate_input_tree(p_dict)

        if action_name == "chebyshev_spectral_bvp_collocation":
            res = chebyshev_spectral_bvp_collocation_action(p_dict)
        elif action_name == "godunov_burgers_tvd_shock_witness":
            res = godunov_burgers_tvd_shock_witness_action(p_dict)
        elif action_name == "euler_1d_hllc_sod_shock_tube":
            res = euler_1d_hllc_sod_shock_tube_action(p_dict)
        elif action_name == "von_neumann_cfl_stability_analyzer":
            res = von_neumann_cfl_stability_analyzer_action(p_dict)
        elif action_name == "weno5_smooth_and_shock_flux_audit":
            res = weno5_smooth_and_shock_flux_audit_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_pde_godunov_chebyshev_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_pde_godunov_chebyshev_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_pde_godunov_chebyshev_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (PDEOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


run_pde_godunov_chebyshev_oracle = dispatch_pde_godunov_chebyshev_oracle
run_tool = dispatch_pde_godunov_chebyshev_oracle
execute_tool = dispatch_pde_godunov_chebyshev_oracle
dispatch = dispatch_pde_godunov_chebyshev_oracle


# ---------------------------------------------------------------------------
# 7. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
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
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("engine_id") != ENGINE_ID:
            return {"valid": False, "error": "Module/engine metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
        res: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            res["file_sha256"] = file_sha256
            res["file_bytes"] = file_bytes
        return res
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_pde_godunov_chebyshev_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 exact PDE conservation, spectral, stability & security invariants."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Chebyshev 1D Dirichlet exponential convergence (< 1e-12 at N=20, residual < 1e-11)
    cheb_1d = chebyshev_spectral_bvp_collocation_action(
        {"dimension": 1, "benchmark": "exp_4x_dirichlet", "n": 20, "convergence_ns": [8, 12, 16, 20]}
    )
    inv01 = bool(
        cheb_1d["ok"]
        and cheb_1d["verification"]["all_invariants_verified"]
        and cheb_1d["verification"]["max_abs_error"] < 1.0e-12
        and cheb_1d["verification"]["residual_total_inf"] < 1.0e-11
        and cheb_1d["verification"]["spectral_decay_verified"]
    )

    # INV-02: Chebyshev 1D Robin + Neumann variable-coefficient reaction-diffusion (< 1e-12)
    cheb_robin = chebyshev_spectral_bvp_collocation_action(
        {"dimension": 1, "benchmark": "reaction_diffusion_robin", "n": 20}
    )
    cheb_neum = chebyshev_spectral_bvp_collocation_action(
        {"dimension": 1, "benchmark": "variable_coeff_neumann_dirichlet", "n": 20}
    )
    inv02 = bool(
        cheb_robin["ok"]
        and cheb_robin["verification"]["max_abs_error"] < 1.0e-12
        and cheb_robin["verification"]["residual_total_inf"] < 1.0e-11
        and cheb_neum["ok"]
        and cheb_neum["verification"]["max_abs_error"] < 1.0e-12
        and cheb_neum["verification"]["residual_total_inf"] < 1.0e-11
    )

    # INV-03: Chebyshev 2D tensor-product Poisson & Helmholtz (< 1e-12 at 20x20, residual < 1e-11)
    cheb_2d_p = chebyshev_spectral_bvp_collocation_action(
        {"dimension": 2, "benchmark": "poisson_2d_dirichlet", "nx": 20, "ny": 20}
    )
    cheb_2d_h = chebyshev_spectral_bvp_collocation_action(
        {"dimension": 2, "benchmark": "helmholtz_2d_dirichlet", "nx": 20, "ny": 20, "helmholtz_k2": 2.1}
    )
    inv03 = bool(
        cheb_2d_p["ok"]
        and cheb_2d_p["verification"]["max_abs_error"] < 1.0e-12
        and cheb_2d_p["verification"]["residual_total_inf"] < 1.0e-11
        and cheb_2d_h["ok"]
        and cheb_2d_h["verification"]["max_abs_error"] < 1.0e-12
        and cheb_2d_h["verification"]["residual_total_inf"] < 1.0e-11
    )

    # INV-04: Burgers Godunov periodic smooth-to-shock mass conservation (< 1e-13) & strict TVD
    burg_per = godunov_burgers_tvd_shock_witness_action(
        {"scenario": "periodic_sine_shock", "scheme": "godunov", "nx": 200, "t_final": 0.35, "cfl": 0.75}
    )
    inv04 = bool(
        burg_per["ok"]
        and burg_per["verification"]["all_invariants_verified"]
        and burg_per["verification"]["raw_mass_drift"] < 1.0e-13
        and burg_per["verification"]["max_step_tv_increase"] <= 1.0e-13
        and burg_per["verification"]["entropy_dissipative"]
    )

    # INV-05: Burgers MUSCL-minmod TVD Rankine-Hugoniot shock speed tracking
    burg_shk = godunov_burgers_tvd_shock_witness_action(
        {
            "scenario": "riemann_shock",
            "scheme": "muscl_tvd",
            "limiter": "minmod",
            "nx": 200,
            "domain": [0.0, 2.0],
            "x0": 0.5,
            "u_left": 1.6,
            "u_right": 0.4,
            "t_final": 0.5,
            "cfl": 0.4,
        }
    )
    inv05 = bool(
        burg_shk["ok"]
        and burg_shk["verification"]["all_invariants_verified"]
        and burg_shk["verification"]["flux_balanced_mass_conservation_err"] < 1.0e-13
        and burg_shk["verification"]["max_step_tv_increase"] <= 1.0e-13
        and burg_shk["rankine_hugoniot"]["integral_speed_err"] < 1.0e-12
        and burg_shk["rankine_hugoniot"]["profile_speed_err"] < 0.03
    )

    # INV-06: Burgers entropy-satisfying transonic rarefaction (no unphysical expansion shock)
    burg_rar = godunov_burgers_tvd_shock_witness_action(
        {
            "scenario": "transonic_rarefaction",
            "scheme": "muscl_tvd",
            "limiter": "minmod",
            "nx": 200,
            "domain": [-1.5, 1.5],
            "x0": 0.0,
            "u_left": -1.0,
            "u_right": 1.0,
            "t_final": 0.6,
            "cfl": 0.4,
        }
    )
    inv06 = bool(
        burg_rar["ok"]
        and burg_rar["verification"]["all_invariants_verified"]
        and burg_rar["rarefaction_entropy"]["no_expansion_shock_verified"]
        and burg_rar["rarefaction_entropy"]["l1_error_vs_exact_fan"] < 0.02
        and burg_rar["rarefaction_entropy"]["max_jump_to_initial_ratio"] < 0.05
    )

    # INV-07: Euler 1D HLLC Sod shock tube conservation (< 1e-12) & positivity (rho > 0, p > 0)
    sod_res = euler_1d_hllc_sod_shock_tube_action(
        {"scenario": "sod_shock_tube", "scheme": "muscl_minmod", "nx": 200, "t_final": 0.2, "cfl": 0.4, "gamma": 1.4}
    )
    sv = sod_res["verification"]
    inv07 = bool(
        sod_res["ok"]
        and sv["conservation_verified"]
        and sv["max_conservation_err"] < 1.0e-12
        and sv["raw_mass_drift"] < 1.0e-12
        and sv["raw_energy_drift"] < 1.0e-12
        and sv["positivity_verified"]
        and sv["min_density_all_steps"] > 0.0
        and sv["min_pressure_all_steps"] > 0.0
    )

    # INV-08: Euler 1D HLLC Sod vs exact analytical Newton-Raphson Riemann solver (Toro Table 4.1)
    ex_sod = sod_res["exact_riemann"]
    inv08 = bool(
        ex_sod["newton_residual"] < 1.0e-13
        and abs(ex_sod["p_star"] - 0.303130178050647) < 1.0e-10
        and abs(ex_sod["u_star"] - 0.9274526200489506) < 1.0e-10
        and abs(ex_sod["rho_star_left"] - 0.4263194281784953) < 1.0e-10
        and abs(ex_sod["rho_star_right"] - 0.2655737117053071) < 1.0e-10
        and ex_sod["left_wave_type"] == "rarefaction"
        and ex_sod["right_wave_type"] == "shock"
        and ex_sod["rel_l1_error_rho"] < 0.02
        and ex_sod["rel_l1_error_u"] < 0.02
        and ex_sod["rel_l1_error_p"] < 0.02
    )

    # INV-09: Euler 1D HLLC periodic double-Sod raw mass/momentum/energy conservation (< 1e-12)
    sod_per = euler_1d_hllc_sod_shock_tube_action(
        {"scenario": "periodic_double_sod", "scheme": "muscl_minmod", "nx": 160, "t_final": 0.2, "cfl": 0.4}
    )
    spv = sod_per["verification"]
    inv09 = bool(
        sod_per["ok"]
        and spv["conservation_verified"]
        and spv["raw_mass_drift"] < 1.0e-12
        and spv["raw_momentum_drift"] < 1.0e-12
        and spv["raw_energy_drift"] < 1.0e-12
        and spv["positivity_verified"]
    )

    # INV-10: Von Neumann stability across all 5 schemes in stable regimes
    vn_stable_cases = [
        von_neumann_cfl_stability_analyzer_action({"scheme": "ftcs", "pde_type": "diffusion", "diffusion_r": 0.45}),
        von_neumann_cfl_stability_analyzer_action({"scheme": "lax_friedrichs", "pde_type": "advection", "cfl": 0.8}),
        von_neumann_cfl_stability_analyzer_action({"scheme": "lax_wendroff", "pde_type": "advection", "cfl": 0.9}),
        von_neumann_cfl_stability_analyzer_action({"scheme": "upwind", "pde_type": "advection", "cfl": 0.85}),
        von_neumann_cfl_stability_analyzer_action({"scheme": "crank_nicolson", "pde_type": "advection_diffusion", "cfl": 5.0, "diffusion_r": 10.0}),
    ]
    inv10 = all(
        r["ok"]
        and r["stability"]["is_stable"] is True
        and r["stability"]["max_amplification_factor"] <= 1.0 + ZERO_TOL
        and r["verification"]["stencil_parity_verified"]
        for r in vn_stable_cases
    )

    # INV-11: Von Neumann instability witness (|G|_max > 1, exact k*, stencil parity < 1e-12)
    vn_ftcs_adv = von_neumann_cfl_stability_analyzer_action({"scheme": "ftcs", "pde_type": "advection", "cfl": 0.5, "dx": 0.1})
    vn_ftcs_dif = von_neumann_cfl_stability_analyzer_action({"scheme": "ftcs", "pde_type": "diffusion", "diffusion_r": 0.75, "dx": 0.1})
    vn_lf_bad = von_neumann_cfl_stability_analyzer_action({"scheme": "lax_friedrichs", "pde_type": "advection", "cfl": 1.3, "dx": 0.1})
    vn_lw_bad = von_neumann_cfl_stability_analyzer_action({"scheme": "lax_wendroff", "pde_type": "advection", "cfl": 1.25, "dx": 0.1})
    vn_up_bad = von_neumann_cfl_stability_analyzer_action({"scheme": "upwind", "pde_type": "advection", "cfl": 1.2, "dx": 0.1})
    vn_bad_all = [vn_ftcs_adv, vn_ftcs_dif, vn_lf_bad, vn_lw_bad, vn_up_bad]
    inv11 = bool(
        all(
            r["ok"]
            and r["stability"]["is_stable"] is False
            and r["stability"]["max_amplification_factor"] > 1.0 + 1.0e-6
            and r["stability"]["unstable_wavenumber_k_star"] is not None
            and r["verification"]["stencil_parity_verified"]
            for r in vn_bad_all
        )
        and abs(vn_ftcs_adv["stability"]["max_amplification_factor"] - math.sqrt(1.25)) < 1.0e-13
        and abs(vn_ftcs_adv["stability"]["argmax_theta_star"] - 0.5 * math.pi) < 1.0e-13
        and abs(vn_ftcs_dif["stability"]["max_amplification_factor"] - 2.0) < 1.0e-13
        and abs(vn_up_bad["stability"]["max_amplification_factor"] - 1.4) < 1.0e-13
    )

    # INV-12: WENO5 smooth sine wave 5th-order convergence slope (>= 4.7) & exact conservation
    weno_res = weno5_smooth_and_shock_flux_audit_action(
        {"variant": "weno5_js", "convergence_ns": [16, 32, 64, 128], "t_smooth": 0.2, "t_shock": 0.3, "shock_nx": 128}
    )
    inv12 = bool(
        weno_res["ok"]
        and weno_res["smooth_convergence"]["fifth_order_slope_verified"]
        and weno_res["smooth_convergence"]["spatial_l1_slope"] >= 4.7
        and weno_res["smooth_convergence"]["spatial_linf_slope"] >= 4.7
        and weno_res["smooth_convergence"]["time_evolved_l1_slope"] >= 4.7
        and weno_res["verification"]["mass_conservation_verified"]
    )

    # INV-13: WENO5 step discontinuity oscillation-free non-overshoot vs linear5 Gibbs
    shk_a = weno_res["shock_discontinuity_audit"]
    inv13 = bool(
        shk_a["oscillation_free_verified"]
        and shk_a["static_weno5_max_overshoot"] < 1.0e-5
        and shk_a["crossed_stencil_weight_at_jump"] < 1.0e-5
        and shk_a["evolved_weno5_max_oscillation"] < 1.0e-2
        and shk_a["evolved_linear5_max_oscillation"] > 0.04
        and shk_a["mass_conservation_err"] < 1.0e-13
    )

    # INV-14: Schema & unified dispatch contract (dict, JSON string, nested/flat, run_tool alias)
    schema = get_openai_tool_schema()
    d_dict = dispatch_pde_godunov_chebyshev_oracle(
        {"action": "chebyshev_spectral_bvp_collocation", "params": {"dimension": 1, "benchmark": "exp_4x_dirichlet", "n": 20}}
    )
    d_str = run_tool(
        json.dumps({"action": "von_neumann_cfl_stability_analyzer", "scheme": "crank_nicolson", "pde_type": "diffusion", "diffusion_r": 4.0})
    )
    inv14 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 141
        and ENGINE_NUMBER == 95
        and SCHEMA_VERSION == "exocore.pde_godunov_chebyshev.v1"
        and d_dict["ok"] is True
        and d_dict["verification"]["max_abs_error"] < 1.0e-12
        and d_str["ok"] is True
        and d_str["stability"]["is_stable"] is True
    )

    # INV-15: Fuzzer-proof grid/step caps, adversarial rejection & strict finite JSON
    fuzz_probes = [
        dispatch_pde_godunov_chebyshev_oracle(),
        dispatch_pde_godunov_chebyshev_oracle(None),
        dispatch_pde_godunov_chebyshev_oracle(""),
        dispatch_pde_godunov_chebyshev_oracle("{bad json"),
        dispatch_pde_godunov_chebyshev_oracle({"action": "unknown_action"}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "chebyshev_spectral_bvp_collocation", "params": {"dimension": 1, "n": 9999}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "chebyshev_spectral_bvp_collocation", "params": {"dimension": 2, "nx": 200, "ny": 200}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "godunov_burgers_tvd_shock_witness", "params": {"nx": 50000}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "godunov_burgers_tvd_shock_witness", "params": {"cfl": 2.5}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "euler_1d_hllc_sod_shock_tube", "params": {"rho_left": -1.0}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "euler_1d_hllc_sod_shock_tube", "params": {"p_right": 0.0}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "von_neumann_cfl_stability_analyzer", "params": {"cfl": float("nan")}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "weno5_smooth_and_shock_flux_audit", "params": {"convergence_ns": [16, 32, 9999]}}),
        dispatch_pde_godunov_chebyshev_oracle({"action": "certify_pde_godunov_chebyshev_suite", "params": {"out_path": "../../etc/passwd"}}),
    ]
    inv15 = all(r.get("ok") is False for r in fuzz_probes)
    for r in fuzz_probes + [d_dict, d_str]:
        json.dumps(r, allow_nan=False)

    # INV-16: Determinism, Owner-Sovereign zero weight mutation & bounded runtime
    sod_repeat = euler_1d_hllc_sod_shock_tube_action(
        {"scenario": "sod_shock_tube", "scheme": "muscl_minmod", "nx": 200, "t_final": 0.2, "cfl": 0.4, "gamma": 1.4}
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        _canonical_sha256(sod_res) == _canonical_sha256(sod_repeat)
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 10000.0
    )

    checks: dict[str, bool] = {
        "inv01_chebyshev_1d_dirichlet_exponential_convergence_sub_1e12": inv01,
        "inv02_chebyshev_1d_robin_neumann_reaction_diffusion_sub_1e12": inv02,
        "inv03_chebyshev_2d_tensor_poisson_helmholtz_sub_1e12": inv03,
        "inv04_burgers_godunov_periodic_exact_mass_conservation_and_tvd": inv04,
        "inv05_burgers_muscl_minmod_rankine_hugoniot_shock_speed": inv05,
        "inv06_burgers_entropy_satisfying_transonic_rarefaction": inv06,
        "inv07_euler_hllc_sod_shock_tube_exact_conservation_and_positivity": inv07,
        "inv08_euler_hllc_sod_vs_exact_analytical_riemann_solution": inv08,
        "inv09_euler_hllc_periodic_double_sod_raw_mass_mom_energy_sub_1e12": inv09,
        "inv10_von_neumann_stability_boundary_all_5_schemes": inv10,
        "inv11_von_neumann_instability_exact_k_star_and_stencil_parity": inv11,
        "inv12_weno5_smooth_sine_5th_order_convergence_slope": inv12,
        "inv13_weno5_step_discontinuity_oscillation_free_non_overshoot": inv13,
        "inv14_schema_and_unified_dispatch_contract": inv14,
        "inv15_fuzzer_proof_grid_step_caps_and_strict_finite_json": inv15,
        "inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "cheb_1d_n20_max_err": _clean_float(cheb_1d["verification"]["max_abs_error"]),
        "cheb_1d_n20_residual_inf": _clean_float(cheb_1d["verification"]["residual_total_inf"]),
        "cheb_1d_robin_max_err": _clean_float(cheb_robin["verification"]["max_abs_error"]),
        "cheb_2d_poisson_20x20_max_err": _clean_float(cheb_2d_p["verification"]["max_abs_error"]),
        "cheb_2d_helmholtz_20x20_max_err": _clean_float(cheb_2d_h["verification"]["max_abs_error"]),
        "burgers_periodic_mass_drift": _clean_float(burg_per["verification"]["raw_mass_drift"]),
        "burgers_periodic_max_tv_inc": _clean_float(burg_per["verification"]["max_step_tv_increase"]),
        "burgers_shock_integral_speed_err": _clean_float(burg_shk["rankine_hugoniot"]["integral_speed_err"]),
        "burgers_rarefaction_l1_err": _clean_float(burg_rar["rarefaction_entropy"]["l1_error_vs_exact_fan"]),
        "euler_sod_max_conservation_err": _clean_float(sv["max_conservation_err"]),
        "euler_sod_min_rho": _clean_float(sv["min_density_all_steps"]),
        "euler_sod_min_p": _clean_float(sv["min_pressure_all_steps"]),
        "euler_sod_rel_l1_rho": _clean_float(ex_sod["rel_l1_error_rho"]),
        "euler_sod_exact_p_star": _clean_float(ex_sod["p_star"]),
        "euler_periodic_raw_max_drift": _clean_float(max(spv["raw_mass_drift"], spv["raw_momentum_drift"], spv["raw_energy_drift"])),
        "vn_ftcs_adv_max_G": _clean_float(vn_ftcs_adv["stability"]["max_amplification_factor"]),
        "vn_max_stencil_parity_err": _clean_float(max(r["verification"]["empirical_ratio_err"] for r in vn_stable_cases + vn_bad_all)),
        "weno5_spatial_l1_slope": _clean_float(weno_res["smooth_convergence"]["spatial_l1_slope"]),
        "weno5_time_l1_slope": _clean_float(weno_res["smooth_convergence"]["time_evolved_l1_slope"]),
        "weno5_static_step_overshoot": _clean_float(shk_a["static_weno5_max_overshoot"]),
        "weno5_evolved_step_max_osc": _clean_float(shk_a["evolved_weno5_max_oscillation"]),
        "linear5_evolved_step_max_osc": _clean_float(shk_a["evolved_linear5_max_oscillation"]),
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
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
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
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
            raise PDEOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_pde_godunov_chebyshev_oracle
run_certification = certify_pde_godunov_chebyshev_oracle


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-50E — Tool #141 / Super-Engine #95: Chebyshev Spectral Collocation & "
            "Finite-Volume Godunov/HLLC/WENO5 Conservation PDE Witness Oracle."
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
        help="Run full 16-invariant certification and seal audits/pde_godunov_chebyshev_cert.json.",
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
        res = dispatch_pde_godunov_chebyshev_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_pde_godunov_chebyshev_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_pde_godunov_chebyshev_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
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
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "PDEOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "chebyshev_diff_matrix",
    "burgers_godunov_flux",
    "euler_hllc_flux",
    "solve_exact_euler_riemann",
    "sample_exact_euler_riemann",
    "weno5_reconstruct_left",
    "chebyshev_spectral_bvp_collocation_action",
    "godunov_burgers_tvd_shock_witness_action",
    "euler_1d_hllc_sod_shock_tube_action",
    "von_neumann_cfl_stability_analyzer_action",
    "weno5_smooth_and_shock_flux_audit_action",
    "PDE_GODUNOV_CHEBYSHEV_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_pde_godunov_chebyshev_oracle",
    "run_pde_godunov_chebyshev_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_pde_godunov_chebyshev_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
