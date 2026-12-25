#!/usr/bin/env python3
"""Tool #40: Biophysical Neural Dynamics, Spectral 2D PDE, Stiff Implicit ODE & Stochastic SDE Oracle.

100% deterministic, zero-fabrication scientific computing & computational neuroscience
verification engine built purely on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy,
ZERO eval/exec/compile/__import__, ZERO shell=True, strict resource/iteration caps,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Domains / Modes:
  1. `hodgkin_huxley_ti`:
     - `hh_dc`: Full 4-state Hodgkin-Huxley RK4 ODE (`V, m, h, n`, standard squid giant
       axon constants C_m=1 uF/cm^2, g_Na=120, g_K=36, g_L=0.3 mS/cm^2, E_Na=50,
       E_K=-77, E_L=-54.387 mV) under DC step current, extracting exact spike count,
       spike times, firing rate (Hz), peak/min/resting membrane voltage, and gating bounds.
     - `hh_ti`: Hodgkin-Huxley RK4 under Temporal Interference (TI) dual-carrier current
       `I(t) = I_dc + A1*sin(2*pi*f1*t + phi1) + A2*sin(2*pi*f2*t + phi2)`, extracting
       spike count, firing rate (Hz), peak voltage, exact beat frequency `|f1 - f2|`,
       carrier frequency, envelope bounds, modulation depth, and beat-envelope response.
     - `ghk`: Exact Goldman-Hodgkin-Katz (GHK) membrane voltage equation
       `V_m = (RT/F) * ln((P_K[K]_o + P_Na[Na]_o + P_Cl[Cl]_i) /
                          (P_K[K]_i + P_Na[Na]_i + P_Cl[Cl]_o))`
       at arbitrary temperature T (K), plus exact per-ion Nernst equilibrium potentials
       and Nernst bounding invariant verification.

  2. `spectral_2d_pde`:
     - `poisson`: Exact 2D periodic FFT spectral Poisson solver (`-nabla^2 u = f`) with
       machine-precision (`< 1e-12`) verification against analytical eigenmodes
       `sin(k_x x) sin(k_y y)` (plus multi-mode and custom 2D field RHS support).
     - `heat`: Exact 2D periodic spectral exponential integrator (`u_t = D nabla^2 u`,
       `u_hat(k, t) = u_hat(k, 0) * exp(-D |k|^2 t)` — unconditionally stable), verifying
       exact mass conservation, Lyapunov L2 energy dissipation, maximum principle,
       semigroup consistency, and exact analytical eigenmode decay.
     - `gray_scott`: 2D periodic Gray-Scott reaction-diffusion ETD1 spectral integrator
       (`u_t = D_u nabla^2 u - u v^2 + F(1 - u)`, `v_t = D_v nabla^2 v + u v^2 - (F + k)v`)
       with strict boundedness verification, trivial steady-state preservation, and
       spatial pattern variance / energy metrics.

  3. `stiff_bdf_ode`:
     - `robertson`: Implicit Backward Euler & 2nd-order L-stable TR-BDF2 integrator with
       exact analytical Jacobian Newton-Raphson for stiff nonlinear Robertson chemical
       kinetics (`y1' = -0.04 y1 + 1e4 y2 y3`, `y2' = 0.04 y1 - 1e4 y2 y3 - 3e7 y2^2`,
       `y3' = 3e7 y2^2`, stiffness ratio > 1e7), verifying exact mass conservation
       `|y1 + y2 + y3 - 1.0| < 1e-10` and positivity `y_i >= 0`.
     - `linear`: Implicit Backward Euler & TR-BDF2 integrator for stiff linear ODEs
       `y' = A y + b` with pure-NumPy Padé-(13,13) scaling-and-squaring matrix exponential
       exact analytical reference verification and Jacobian eigenvalue stiffness ratio.
     - `van_der_pol`: Implicit TR-BDF2 / Backward Euler solver for stiff Van der Pol
       relaxation oscillator (`y1' = y2`, `y2' = mu * ((1 - y1^2) y2 - y1)`).

  4. `stochastic_sde_fokker_planck`:
     - `ornstein_uhlenbeck`: Seeded deterministic Monte Carlo Euler-Maruyama / Milstein /
       exact-transition ensemble for `dX = theta*(mu - X)dt + sigma dW`, verifying
       empirical mean & variance against exact finite-time and stationary Fokker-Planck
       distribution `N(mu, sigma^2 / (2*theta))` and exact stationary Fokker-Planck PDE residual.
     - `geometric_brownian_motion`: Seeded deterministic Monte Carlo Milstein (strong
       order 1.0) / Euler-Maruyama / exact ensemble for `dS = r S dt + sigma S dW`,
       verifying exact martingale expectation `E[S_T] = S_0 exp(r T)`, Ito log-mean
       `ln(S_0) + (r - 0.5*sigma^2)*T`, log-variance `sigma^2*T`, and pathwise strong RMSE.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Strict Physical Constants & Resource / Safety Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# CODATA 2018/2022 exact SI constants
_R_GAS = 8.31446261815324          # Ideal gas constant, J/(mol*K)
_F_FARADAY = 96485.33212331001     # Faraday constant, C/mol

# Classic Hodgkin-Huxley (1952) squid giant axon defaults (shifted modern convention, V_rest ~ -65 mV)
_HH_CM_DEFAULT = 1.0               # uF/cm^2
_HH_G_NA_DEFAULT = 120.0           # mS/cm^2
_HH_G_K_DEFAULT = 36.0             # mS/cm^2
_HH_G_L_DEFAULT = 0.3              # mS/cm^2
_HH_E_NA_DEFAULT = 50.0            # mV
_HH_E_K_DEFAULT = -77.0            # mV
_HH_E_L_DEFAULT = -54.387          # mV
_HH_V_REST_DEFAULT = -65.0         # mV

# Strict fail-closed resource caps (enforced BEFORE allocation or looping)
MAX_GRID_N = 128
MIN_GRID_N = 4
MAX_STEPS = 5000
MAX_PATHS = 4096
MAX_ODE_DIM = 32
MAX_NEWTON_ITERS = 64
MAX_MULTI_MODES = 32
MAX_TRACE_SAMPLES = 200
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480

# Exact TR-BDF2 constants (Bank et al. 1985; Hosea & Shampine 1996)
_TRBDF2_GAMMA = 2.0 - math.sqrt(2.0)
_TRBDF2_D = _TRBDF2_GAMMA / 2.0
_TRBDF2_W1 = 1.0 / (_TRBDF2_GAMMA * (2.0 - _TRBDF2_GAMMA))
_TRBDF2_W0 = -((1.0 - _TRBDF2_GAMMA) ** 2) / (_TRBDF2_GAMMA * (2.0 - _TRBDF2_GAMMA))
_TRBDF2_KE = (-3.0 * _TRBDF2_GAMMA * _TRBDF2_GAMMA + 4.0 * _TRBDF2_GAMMA - 2.0) / (
    12.0 * (2.0 - _TRBDF2_GAMMA)
)

# Higham (2005) Pade-(13, 13) coefficients for pure-NumPy matrix exponential
_PADE13_B: tuple[float, ...] = (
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
_PADE13_THETA = 5.371920351148152


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
BIOPHYSICAL_PDE_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "biophysical_neural_and_pde_solver_oracle",
        "description": (
            "100% deterministic, zero-fabrication Biophysical Neural Dynamics, Spectral 2D PDE, "
            "Stiff Implicit ODE & Stochastic SDE Oracle (pure Python stdlib + NumPy; zero SciPy, "
            "zero eval/exec, strict resource caps N<=128, steps<=5000, paths<=4096, guaranteed "
            "strict-finite JSON on every return path). Modes: "
            "`hodgkin_huxley_ti` (ops: `hh_dc`, `hh_ti`, `ghk`: full 4-state Hodgkin-Huxley RK4 "
            "ODE with DC step current and Temporal Interference dual-carrier envelope current "
            "I(t)=A1*sin(2*pi*f1*t)+A2*sin(2*pi*f2*t), extracting spike count, firing rate Hz, "
            "peak voltage, and beat frequency |f1-f2|; plus exact Goldman-Hodgkin-Katz membrane "
            "voltage equation & Nernst potentials at arbitrary T in K), "
            "`spectral_2d_pde` (ops: `poisson`, `heat`, `gray_scott`: exact 2D periodic FFT "
            "Poisson -nabla^2 u = f to <1e-12 vs analytical eigenmodes, unconditionally stable "
            "exact spectral exponential heat diffusion u_t = D nabla^2 u with exact mass "
            "conservation, and 2D Gray-Scott reaction-diffusion ETD1 spectral solver with bounded "
            "concentrations and pattern variance metrics), "
            "`stiff_bdf_ode` (ops: `robertson`, `linear`, `van_der_pol`: implicit Backward Euler "
            "& 2nd-order L-stable TR-BDF2 Newton-Raphson integrators solving stiff linear ODEs "
            "y'=Ay+b with Pade-(13,13) expm exact check and nonlinear Robertson chemical kinetics "
            "(stiffness ratio >1e7) with exact mass conservation |y1+y2+y3-1|<1e-10 and positivity), "
            "`stochastic_sde_fokker_planck` (ops: `ornstein_uhlenbeck`, `geometric_brownian_motion`: "
            "seeded deterministic Monte Carlo Milstein & Euler-Maruyama SDE ensembles verified "
            "against exact analytical Fokker-Planck stationary/transient distributions and "
            "martingale/Ito log-mean identities)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "hodgkin_huxley_ti",
                        "spectral_2d_pde",
                        "stiff_bdf_ode",
                        "stochastic_sde_fokker_planck",
                    ],
                    "description": "Biophysical / PDE / stiff ODE / stochastic SDE oracle domain.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Domain-specific structured parameters. Include `op` for sub-solver "
                        "selection (`hh_dc`/`hh_ti`/`ghk`, `poisson`/`heat`/`gray_scott`, "
                        "`robertson`/`linear`/`van_der_pol`, `ornstein_uhlenbeck`/"
                        "`geometric_brownian_motion`)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON-native primitives."""
    if _depth > 24:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`json.dumps(..., allow_nan=False)`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int, float)) and not (isinstance(v, float) and not math.isfinite(v)):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    return val.strip()


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        iv = int(fv)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite (got {val!r})")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Return the first explicitly present key value from `params`."""
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


def _as_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_ODE_DIM,
    max_abs: float = 1e12,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of numbers")
    if len(val) < min_len or len(val) > max_len:
        raise ValueError(f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {len(val)}")
    out = np.empty(len(val), dtype=np.float64)
    for i, item in enumerate(val):
        fv = _as_float(item, f"{name}[{i}]", min_val=-max_abs, max_val=max_abs)
        out[i] = fv
    return out


def _as_float_matrix(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_ODE_DIM,
    min_cols: int = 1,
    max_cols: int = MAX_ODE_DIM,
    square: bool = False,
    max_abs: float = 1e12,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a 2D list of numbers")
    nrows = len(val)
    if nrows < min_rows or nrows > max_rows:
        raise ValueError(f"Parameter '{name}' row count must be in [{min_rows}, {max_rows}], got {nrows}")
    first_row = val[0]
    if not isinstance(first_row, (list, tuple)):
        raise ValueError(f"Parameter '{name}' rows must be lists of numbers")
    ncols = len(first_row)
    if ncols < min_cols or ncols > max_cols:
        raise ValueError(f"Parameter '{name}' column count must be in [{min_cols}, {max_cols}], got {ncols}")
    if square and nrows != ncols:
        raise ValueError(f"Parameter '{name}' must be square, got {nrows}x{ncols}")
    mat = np.empty((nrows, ncols), dtype=np.float64)
    for r, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError(f"Parameter '{name}' row {r} must be a list of length {ncols}")
        for c, item in enumerate(row):
            mat[r, c] = _as_float(item, f"{name}[{r}][{c}]", min_val=-max_abs, max_val=max_abs)
    return mat


def _validate_common_hazard_keys(params: dict[str, Any]) -> None:
    """Reject obviously hostile resource/type-confusion aliases even if a mode uses a different alias."""
    for int_cap_key, cap in (
        ("steps", MAX_STEPS),
        ("n_steps", MAX_STEPS),
        ("num_steps", MAX_STEPS),
        ("max_steps", MAX_STEPS),
        ("paths", MAX_PATHS),
        ("n_paths", MAX_PATHS),
        ("num_paths", MAX_PATHS),
        ("N", MAX_GRID_N),
        ("Nx", MAX_GRID_N),
        ("Ny", MAX_GRID_N),
        ("nx", MAX_GRID_N),
        ("ny", MAX_GRID_N),
    ):
        if int_cap_key in params and params[int_cap_key] is not None:
            _as_int(params[int_cap_key], int_cap_key, min_val=1, max_val=cap)
    # Also guard lowercase 'n' (commonly injected by fuzzers with n=1_000_000 or n=True)
    if "n" in params and params["n"] is not None:
        _as_int(params["n"], "n", min_val=1, max_val=MAX_GRID_N)


# ===========================================================================
# DOMAIN 1: Hodgkin-Huxley Action Potentials + Temporal Interference + GHK
# ===========================================================================
def _hh_phi(u: float) -> float:
    """Singularity-free evaluation of u / (1 - exp(-u)) for Hodgkin-Huxley rate equations."""
    if abs(u) < 1e-7:
        u2 = u * u
        return 1.0 + 0.5 * u + u2 / 12.0 - (u2 * u2) / 720.0
    if -u > 500.0:
        return 0.0
    if -u < -500.0:
        return u
    return -u / math.expm1(-u)


def _hh_rates(v_mv: float, q10_scale: float = 1.0) -> tuple[float, float, float, float, float, float]:
    """Hodgkin-Huxley (1952) gating rate constants (1/ms) at membrane voltage V (mV)."""
    an = 0.1 * _hh_phi((v_mv + 55.0) / 10.0)
    bn = 0.125 * math.exp(max(-500.0, min(500.0, -(v_mv + 65.0) / 80.0)))
    am = 1.0 * _hh_phi((v_mv + 40.0) / 10.0)
    bm = 4.0 * math.exp(max(-500.0, min(500.0, -(v_mv + 65.0) / 18.0)))
    ah = 0.07 * math.exp(max(-500.0, min(500.0, -(v_mv + 65.0) / 20.0)))
    bh = 1.0 / (1.0 + math.exp(max(-500.0, min(500.0, -(v_mv + 35.0) / 10.0))))
    if q10_scale != 1.0:
        an *= q10_scale
        bn *= q10_scale
        am *= q10_scale
        bm *= q10_scale
        ah *= q10_scale
        bh *= q10_scale
    return am, bm, ah, bh, an, bn


def _hh_steady_state_gates(v_mv: float) -> tuple[float, float, float]:
    am, bm, ah, bh, an, bn = _hh_rates(v_mv, 1.0)
    return am / (am + bm), ah / (ah + bh), an / (an + bn)


def _run_hodgkin_huxley_rk4(
    *,
    current_fn: Callable[[float], float],
    dt_ms: float,
    steps: int,
    v0_mv: float,
    c_m: float,
    g_na: float,
    g_k: float,
    g_l: float,
    e_na: float,
    e_k: float,
    e_l: float,
    q10_scale: float,
    spike_threshold_mv: float,
    spike_reset_mv: float,
    active_duration_ms: float,
) -> dict[str, Any]:
    """Integrate the 4-state Hodgkin-Huxley ODE with classical 4th-order Runge-Kutta."""
    m0, h0, n0 = _hh_steady_state_gates(v0_mv)
    v, m, h, n = v0_mv, m0, h0, n0

    def rhs(t_val: float, vv: float, mm: float, hh: float, nn: float) -> tuple[float, float, float, float]:
        am, bm, ah, bh, an, bn = _hh_rates(vv, q10_scale)
        i_ext = current_fn(t_val)
        i_na = g_na * (mm * mm * mm) * hh * (vv - e_na)
        i_k = g_k * (nn * nn * nn * nn) * (vv - e_k)
        i_l = g_l * (vv - e_l)
        dv = (i_ext - i_na - i_k - i_l) / c_m
        dm = am * (1.0 - mm) - bm * mm
        dh = ah * (1.0 - hh) - bh * hh
        dn = an * (1.0 - nn) - bn * nn
        return dv, dm, dh, dn

    # Record full trajectory in compact float64 arrays (steps <= 5000 -> max 5001 floats)
    t_arr = np.empty(steps + 1, dtype=np.float64)
    v_arr = np.empty(steps + 1, dtype=np.float64)
    i_arr = np.empty(steps + 1, dtype=np.float64)
    t_arr[0] = 0.0
    v_arr[0] = v
    i_arr[0] = current_fn(0.0)

    gates_in_unit_interval = True
    half_dt = 0.5 * dt_ms
    sixth_dt = dt_ms / 6.0

    for idx in range(steps):
        t_cur = idx * dt_ms
        k1v, k1m, k1h, k1n = rhs(t_cur, v, m, h, n)
        k2v, k2m, k2h, k2n = rhs(
            t_cur + half_dt,
            v + half_dt * k1v,
            m + half_dt * k1m,
            h + half_dt * k1h,
            n + half_dt * k1n,
        )
        k3v, k3m, k3h, k3n = rhs(
            t_cur + half_dt,
            v + half_dt * k2v,
            m + half_dt * k2m,
            h + half_dt * k2h,
            n + half_dt * k2n,
        )
        k4v, k4m, k4h, k4n = rhs(
            t_cur + dt_ms,
            v + dt_ms * k3v,
            m + dt_ms * k3m,
            h + dt_ms * k3h,
            n + dt_ms * k3n,
        )
        v = v + sixth_dt * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        m = m + sixth_dt * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)
        h = h + sixth_dt * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)
        n = n + sixth_dt * (k1n + 2.0 * k2n + 2.0 * k3n + k4n)

        if not (math.isfinite(v) and math.isfinite(m) and math.isfinite(h) and math.isfinite(n)):
            raise ValueError(
                f"Hodgkin-Huxley RK4 diverged to non-finite state at step {idx + 1} (reduce dt_ms or current amplitude)"
            )
        if abs(v) > 1000.0 or min(m, h, n) < -0.05 or max(m, h, n) > 1.05:
            raise ValueError(
                f"Hodgkin-Huxley RK4 exited biophysical stability envelope at step {idx + 1} "
                f"(V={v:.2f} mV; reduce dt_ms or current amplitude)"
            )
        if min(m, h, n) < -1e-9 or max(m, h, n) > 1.0 + 1e-9:
            gates_in_unit_interval = False

        t_next = (idx + 1) * dt_ms
        t_arr[idx + 1] = t_next
        v_arr[idx + 1] = v
        i_arr[idx + 1] = current_fn(t_next)

    # Detect action potentials via hysteresis-armed upward threshold crossings + local peak extraction
    spike_times_ms: list[float] = []
    spike_peaks_mv: list[float] = []
    armed = True
    in_spike = False
    cur_peak_v = -1e9
    cur_peak_t = 0.0

    for idx in range(steps + 1):
        vv = float(v_arr[idx])
        tt = float(t_arr[idx])
        if armed and vv >= spike_threshold_mv:
            armed = False
            in_spike = True
            cur_peak_v = vv
            cur_peak_t = tt
        elif in_spike:
            if vv > cur_peak_v:
                cur_peak_v = vv
                cur_peak_t = tt
            if vv <= spike_reset_mv:
                spike_times_ms.append(cur_peak_t)
                spike_peaks_mv.append(cur_peak_v)
                in_spike = False
                armed = True
    if in_spike:
        # Close a spike still repolarizing at T_end if it already peaked above threshold
        spike_times_ms.append(cur_peak_t)
        spike_peaks_mv.append(cur_peak_v)

    spike_count = len(spike_times_ms)
    total_duration_ms = steps * dt_ms
    dur_s = max(1e-12, active_duration_ms / 1000.0)
    firing_rate_hz = spike_count / dur_s

    isis_ms: list[float] = [
        spike_times_ms[i + 1] - spike_times_ms[i] for i in range(spike_count - 1)
    ]
    mean_isi_ms = float(np.mean(isis_ms)) if isis_ms else None
    isi_firing_rate_hz = (1000.0 / mean_isi_ms) if (mean_isi_ms is not None and mean_isi_ms > 0.0) else 0.0

    # Compact downsampled trace (<= MAX_TRACE_SAMPLES points)
    stride = max(1, (steps + 1 + MAX_TRACE_SAMPLES - 1) // MAX_TRACE_SAMPLES)
    sample_idx = list(range(0, steps + 1, stride))
    if sample_idx[-1] != steps:
        sample_idx.append(steps)

    return {
        "steps": steps,
        "dt_ms": dt_ms,
        "duration_ms": total_duration_ms,
        "spike_threshold_mV": spike_threshold_mv,
        "spike_count": spike_count,
        "spike_times_ms": spike_times_ms,
        "spike_peaks_mV": spike_peaks_mv,
        "firing_rate_Hz": firing_rate_hz,
        "mean_isi_ms": mean_isi_ms,
        "isi_firing_rate_Hz": isi_firing_rate_hz,
        "v_rest_mV": v0_mv,
        "v_peak_mV": float(np.max(v_arr)),
        "v_min_mV": float(np.min(v_arr)),
        "v_final_mV": float(v_arr[-1]),
        "i_peak_abs_uA_cm2": float(np.max(np.abs(i_arr))),
        "gating_initial": {"m": m0, "h": h0, "n": n0},
        "gating_final": {"m": m, "h": h, "n": n},
        "gating_bounds_verified": gates_in_unit_interval,
        "parameters": {
            "C_m_uF_cm2": c_m,
            "g_Na_mS_cm2": g_na,
            "g_K_mS_cm2": g_k,
            "g_L_mS_cm2": g_l,
            "E_Na_mV": e_na,
            "E_K_mV": e_k,
            "E_L_mV": e_l,
            "q10_scale": q10_scale,
        },
        "trace_summary": {
            "sample_count": len(sample_idx),
            "t_ms": [float(t_arr[i]) for i in sample_idx],
            "V_mV": [float(v_arr[i]) for i in sample_idx],
            "I_uA_cm2": [float(i_arr[i]) for i in sample_idx],
        },
    }


def _solve_hh_dc(params: dict[str, Any]) -> dict[str, Any]:
    i_dc = _as_float(
        _pick(params, "I_dc", "i_dc", "I_ext", "I", "current", default=10.0),
        "I_dc",
        min_val=-500.0,
        max_val=500.0,
    )
    dt_ms = _as_float(_pick(params, "dt_ms", "dt", default=0.025), "dt_ms", min_val=1e-4, max_val=0.05)
    t_end_param = _pick(params, "t_end_ms", "T_ms", "duration_ms", default=None)
    steps_param = _pick(params, "steps", "n_steps", default=None)
    if steps_param is not None:
        steps = _as_int(steps_param, "steps", min_val=1, max_val=MAX_STEPS)
    elif t_end_param is not None:
        t_end_ms = _as_float(t_end_param, "t_end_ms", strictly_positive=True, max_val=MAX_STEPS * dt_ms)
        steps = int(round(t_end_ms / dt_ms))
        if steps < 1 or steps > MAX_STEPS:
            raise ValueError(f"Derived step count {steps} outside [1, {MAX_STEPS}]")
    else:
        steps = 4000  # 100.0 ms at dt=0.025 ms

    total_ms = steps * dt_ms
    t_on = _as_float(_pick(params, "t_on_ms", "t_start_ms", default=0.0), "t_on_ms", min_val=0.0, max_val=total_ms)
    t_off = _as_float(_pick(params, "t_off_ms", "t_stop_ms", default=total_ms), "t_off_ms", min_val=t_on, max_val=total_ms)

    c_m = _as_float(_pick(params, "C_m", "c_m", default=_HH_CM_DEFAULT), "C_m", min_val=0.1, max_val=100.0)
    g_na = _as_float(_pick(params, "g_Na", "g_na", default=_HH_G_NA_DEFAULT), "g_Na", min_val=0.0, max_val=1000.0)
    g_k = _as_float(_pick(params, "g_K", "g_k", default=_HH_G_K_DEFAULT), "g_K", min_val=0.0, max_val=1000.0)
    g_l = _as_float(_pick(params, "g_L", "g_l", default=_HH_G_L_DEFAULT), "g_L", min_val=0.0, max_val=100.0)
    e_na = _as_float(_pick(params, "E_Na", "e_na", default=_HH_E_NA_DEFAULT), "E_Na", min_val=-200.0, max_val=200.0)
    e_k = _as_float(_pick(params, "E_K", "e_k", default=_HH_E_K_DEFAULT), "E_K", min_val=-200.0, max_val=200.0)
    e_l = _as_float(_pick(params, "E_L", "e_l", default=_HH_E_L_DEFAULT), "E_L", min_val=-200.0, max_val=200.0)
    v0_mv = _as_float(_pick(params, "V0_mV", "v0", default=_HH_V_REST_DEFAULT), "V0_mV", min_val=-150.0, max_val=100.0)
    temp_c = _as_float(_pick(params, "temperature_C", "T_C", default=6.3), "temperature_C", min_val=0.0, max_val=45.0)
    q10_scale = 3.0 ** ((temp_c - 6.3) / 10.0)
    spike_thresh = _as_float(_pick(params, "spike_threshold_mV", default=0.0), "spike_threshold_mV", min_val=-40.0, max_val=40.0)
    spike_reset = _as_float(_pick(params, "spike_reset_mV", default=-20.0), "spike_reset_mV", min_val=-80.0, max_val=spike_thresh - 1.0)

    active_ms = (t_off - t_on) if (t_off > t_on) else total_ms

    def i_fn(t_ms: float) -> float:
        return i_dc if (t_on <= t_ms <= t_off) else 0.0

    sim = _run_hodgkin_huxley_rk4(
        current_fn=i_fn,
        dt_ms=dt_ms,
        steps=steps,
        v0_mv=v0_mv,
        c_m=c_m,
        g_na=g_na,
        g_k=g_k,
        g_l=g_l,
        e_na=e_na,
        e_k=e_k,
        e_l=e_l,
        q10_scale=q10_scale,
        spike_threshold_mv=spike_thresh,
        spike_reset_mv=spike_reset,
        active_duration_ms=active_ms,
    )
    sim.update(
        {
            "ok": True,
            "mode": "hodgkin_huxley_ti",
            "op": "hh_dc",
            "I_dc_uA_cm2": i_dc,
            "t_on_ms": t_on,
            "t_off_ms": t_off,
            "beat_frequency_Hz": 0.0,
            "resting_stable": bool(abs(i_dc) == 0.0 and sim["spike_count"] == 0 and abs(sim["v_final_mV"] - v0_mv) < 0.5),
            "verified": bool(sim["gating_bounds_verified"]),
        }
    )
    return sim


def _solve_hh_ti(params: dict[str, Any]) -> dict[str, Any]:
    f1 = _as_float(_pick(params, "f1_Hz", "f1", default=1000.0), "f1_Hz", non_negative=True, max_val=10_000.0)
    f2 = _as_float(_pick(params, "f2_Hz", "f2", default=1020.0), "f2_Hz", non_negative=True, max_val=10_000.0)
    a1 = _as_float(_pick(params, "A1", "a1", default=70.0), "A1", min_val=-250.0, max_val=250.0)
    a2 = _as_float(_pick(params, "A2", "a2", default=70.0), "A2", min_val=-250.0, max_val=250.0)
    if abs(a1) + abs(a2) > 350.0:
        raise ValueError(f"|A1| + |A2| = {abs(a1) + abs(a2):.2f} exceeds RK4 biophysical cap <= 350.0 uA/cm^2")

    phi1 = _as_float(_pick(params, "phi1_rad", "phi1", default=0.0), "phi1_rad", min_val=-1e4, max_val=1e4)
    phi2 = _as_float(_pick(params, "phi2_rad", "phi2", default=0.0), "phi2_rad", min_val=-1e4, max_val=1e4)
    i_dc = _as_float(_pick(params, "I_dc", "i_dc", default=0.0), "I_dc", min_val=-200.0, max_val=200.0)

    dt_ms = _as_float(_pick(params, "dt_ms", "dt", default=0.025), "dt_ms", min_val=1e-4, max_val=0.05)
    f_max = max(f1, f2)
    if f_max > 0.0:
        steps_per_cycle = 1000.0 / (f_max * dt_ms)
        if steps_per_cycle < 4.0:
            raise ValueError(
                f"Temporal Interference carrier f_max={f_max} Hz is aliased at dt_ms={dt_ms} "
                f"({steps_per_cycle:.2f} steps/cycle < 4.0); decrease dt_ms or carrier frequency"
            )
    else:
        steps_per_cycle = float(MAX_STEPS)

    t_end_param = _pick(params, "t_end_ms", "T_ms", "duration_ms", default=None)
    steps_param = _pick(params, "steps", "n_steps", default=None)
    if steps_param is not None:
        steps = _as_int(steps_param, "steps", min_val=1, max_val=MAX_STEPS)
    elif t_end_param is not None:
        t_end_ms = _as_float(t_end_param, "t_end_ms", strictly_positive=True, max_val=MAX_STEPS * dt_ms)
        steps = int(round(t_end_ms / dt_ms))
        if steps < 1 or steps > MAX_STEPS:
            raise ValueError(f"Derived step count {steps} outside [1, {MAX_STEPS}]")
    else:
        steps = 5000  # 125.0 ms at dt=0.025 ms -> 2.5 full beat cycles at 20 Hz

    c_m = _as_float(_pick(params, "C_m", "c_m", default=_HH_CM_DEFAULT), "C_m", min_val=0.1, max_val=100.0)
    g_na = _as_float(_pick(params, "g_Na", "g_na", default=_HH_G_NA_DEFAULT), "g_Na", min_val=0.0, max_val=1000.0)
    g_k = _as_float(_pick(params, "g_K", "g_k", default=_HH_G_K_DEFAULT), "g_K", min_val=0.0, max_val=1000.0)
    g_l = _as_float(_pick(params, "g_L", "g_l", default=_HH_G_L_DEFAULT), "g_L", min_val=0.0, max_val=100.0)
    e_na = _as_float(_pick(params, "E_Na", "e_na", default=_HH_E_NA_DEFAULT), "E_Na", min_val=-200.0, max_val=200.0)
    e_k = _as_float(_pick(params, "E_K", "e_k", default=_HH_E_K_DEFAULT), "E_K", min_val=-200.0, max_val=200.0)
    e_l = _as_float(_pick(params, "E_L", "e_l", default=_HH_E_L_DEFAULT), "E_L", min_val=-200.0, max_val=200.0)
    v0_mv = _as_float(_pick(params, "V0_mV", "v0", default=_HH_V_REST_DEFAULT), "V0_mV", min_val=-150.0, max_val=100.0)
    temp_c = _as_float(_pick(params, "temperature_C", "T_C", default=6.3), "temperature_C", min_val=0.0, max_val=45.0)
    q10_scale = 3.0 ** ((temp_c - 6.3) / 10.0)
    spike_thresh = _as_float(_pick(params, "spike_threshold_mV", default=0.0), "spike_threshold_mV", min_val=-40.0, max_val=40.0)
    spike_reset = _as_float(_pick(params, "spike_reset_mV", default=-20.0), "spike_reset_mV", min_val=-80.0, max_val=spike_thresh - 1.0)

    w1 = 2.0 * math.pi * f1 / 1000.0  # rad / ms
    w2 = 2.0 * math.pi * f2 / 1000.0  # rad / ms

    def i_ti(t_ms: float) -> float:
        return i_dc + a1 * math.sin(w1 * t_ms + phi1) + a2 * math.sin(w2 * t_ms + phi2)

    total_ms = steps * dt_ms
    sim = _run_hodgkin_huxley_rk4(
        current_fn=i_ti,
        dt_ms=dt_ms,
        steps=steps,
        v0_mv=v0_mv,
        c_m=c_m,
        g_na=g_na,
        g_k=g_k,
        g_l=g_l,
        e_na=e_na,
        e_k=e_k,
        e_l=e_l,
        q10_scale=q10_scale,
        spike_threshold_mv=spike_thresh,
        spike_reset_mv=spike_reset,
        active_duration_ms=total_ms,
    )

    beat_hz = abs(f1 - f2)
    carrier_hz = 0.5 * (f1 + f2)
    env_peak = abs(a1) + abs(a2)
    env_trough = abs(abs(a1) - abs(a2))
    mod_depth = (2.0 * min(abs(a1), abs(a2)) / env_peak) if env_peak > 0.0 else 0.0
    beat_period_ms = (1000.0 / beat_hz) if beat_hz > 0.0 else None

    # Envelope value at each detected spike time: E(t) = sqrt(A1^2 + A2^2 + 2*A1*A2*cos((w1-w2)*t + (phi1-phi2)))
    dw = w1 - w2
    dphi = phi1 - phi2
    spike_envelopes = [
        math.sqrt(max(0.0, a1 * a1 + a2 * a2 + 2.0 * a1 * a2 * math.cos(dw * t_sp + dphi)))
        for t_sp in sim["spike_times_ms"]
    ]
    mean_spike_envelope = float(np.mean(spike_envelopes)) if spike_envelopes else None

    sim.update(
        {
            "ok": True,
            "mode": "hodgkin_huxley_ti",
            "op": "hh_ti",
            "f1_Hz": f1,
            "f2_Hz": f2,
            "A1_uA_cm2": a1,
            "A2_uA_cm2": a2,
            "I_dc_uA_cm2": i_dc,
            "beat_frequency_Hz": beat_hz,
            "beat_period_ms": beat_period_ms,
            "carrier_frequency_Hz": carrier_hz,
            "envelope_peak_uA_cm2": env_peak,
            "envelope_trough_uA_cm2": env_trough,
            "modulation_depth": mod_depth,
            "steps_per_carrier_cycle": steps_per_cycle,
            "spike_envelope_uA_cm2": spike_envelopes,
            "mean_spike_envelope_uA_cm2": mean_spike_envelope,
            "verified": bool(sim["gating_bounds_verified"]),
        }
    )
    return sim


def _solve_ghk(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Goldman-Hodgkin-Katz (GHK) membrane potential at arbitrary temperature T (K)."""
    t_k_raw = _pick(params, "T_K", "T", "temperature_K", default=None)
    t_c_raw = _pick(params, "T_C", "temperature_C", default=None)
    if t_k_raw is not None:
        t_k = _as_float(t_k_raw, "T_K", strictly_positive=True, max_val=10_000.0)
    elif t_c_raw is not None:
        t_c = _as_float(t_c_raw, "T_C", min_val=-273.14, max_val=5000.0)
        t_k = t_c + 273.15
    else:
        t_k = 310.15  # Mammalian 37.0 C default

    # Standard mammalian physiological neuron defaults (mM concentrations, relative permeabilities)
    p_k = _as_float(_pick(params, "P_K", "p_k", default=1.0), "P_K", non_negative=True, max_val=1e9)
    p_na = _as_float(_pick(params, "P_Na", "p_na", default=0.04), "P_Na", non_negative=True, max_val=1e9)
    p_cl = _as_float(_pick(params, "P_Cl", "p_cl", default=0.45), "P_Cl", non_negative=True, max_val=1e9)

    k_o = _as_float(_pick(params, "K_o", "k_o", "K_out", default=5.0), "K_o", non_negative=True, max_val=1e6)
    k_i = _as_float(_pick(params, "K_i", "k_i", "K_in", default=140.0), "K_i", non_negative=True, max_val=1e6)
    na_o = _as_float(_pick(params, "Na_o", "na_o", "Na_out", default=145.0), "Na_o", non_negative=True, max_val=1e6)
    na_i = _as_float(_pick(params, "Na_i", "na_i", "Na_in", default=12.0), "Na_i", non_negative=True, max_val=1e6)
    cl_o = _as_float(_pick(params, "Cl_o", "cl_o", "Cl_out", default=110.0), "Cl_o", non_negative=True, max_val=1e6)
    cl_i = _as_float(_pick(params, "Cl_i", "cl_i", "Cl_in", default=4.0), "Cl_i", non_negative=True, max_val=1e6)

    numerator = p_k * k_o + p_na * na_o + p_cl * cl_i
    denominator = p_k * k_i + p_na * na_i + p_cl * cl_o
    if numerator <= 0.0 or denominator <= 0.0:
        raise ValueError(
            "GHK numerator and denominator must both be strictly positive "
            f"(got num={numerator}, den={denominator})"
        )

    rt_over_f_v = (_R_GAS * t_k) / _F_FARADAY
    rt_over_f_mv = rt_over_f_v * 1000.0
    ratio = numerator / denominator
    v_m_v = rt_over_f_v * math.log(ratio)
    v_m_mv = v_m_v * 1000.0

    # Exact per-ion Nernst equilibrium potentials (when both intra/extra concentrations > 0)
    nernst_mv: dict[str, float | None] = {}
    active_nernst: list[float] = []
    if k_o > 0.0 and k_i > 0.0:
        e_k_mv = rt_over_f_mv * math.log(k_o / k_i)
        nernst_mv["E_K_mV"] = e_k_mv
        if p_k > 0.0:
            active_nernst.append(e_k_mv)
    else:
        nernst_mv["E_K_mV"] = None

    if na_o > 0.0 and na_i > 0.0:
        e_na_mv = rt_over_f_mv * math.log(na_o / na_i)
        nernst_mv["E_Na_mV"] = e_na_mv
        if p_na > 0.0:
            active_nernst.append(e_na_mv)
    else:
        nernst_mv["E_Na_mV"] = None

    if cl_o > 0.0 and cl_i > 0.0:
        e_cl_mv = rt_over_f_mv * math.log(cl_i / cl_o)
        nernst_mv["E_Cl_mV"] = e_cl_mv
        if p_cl > 0.0:
            active_nernst.append(e_cl_mv)
    else:
        nernst_mv["E_Cl_mV"] = None

    # Exact mathematical convexity invariant: min(E_ion) <= V_m <= max(E_ion) over active ions
    if active_nernst and (
        (p_k == 0.0 or (k_o > 0.0 and k_i > 0.0))
        and (p_na == 0.0 or (na_o > 0.0 and na_i > 0.0))
        and (p_cl == 0.0 or (cl_o > 0.0 and cl_i > 0.0))
    ):
        bounded = (min(active_nernst) - 1e-11) <= v_m_mv <= (max(active_nernst) + 1e-11)
    else:
        bounded = True

    return {
        "ok": True,
        "mode": "hodgkin_huxley_ti",
        "op": "ghk",
        "T_K": t_k,
        "T_C": t_k - 273.15,
        "R_J_mol_K": _R_GAS,
        "F_C_mol": _F_FARADAY,
        "RT_over_F_mV": rt_over_f_mv,
        "V_m_V": v_m_v,
        "V_m_mV": v_m_mv,
        "ghk_numerator": numerator,
        "ghk_denominator": denominator,
        "ghk_ratio": ratio,
        "permeabilities": {"P_K": p_k, "P_Na": p_na, "P_Cl": p_cl},
        "concentrations_mM": {
            "K_o": k_o,
            "K_i": k_i,
            "Na_o": na_o,
            "Na_i": na_i,
            "Cl_o": cl_o,
            "Cl_i": cl_i,
        },
        "nernst_potentials": nernst_mv,
        "bounded_by_nernst_potentials": bounded,
        "verified": bool(bounded and math.isfinite(v_m_mv)),
    }


def solve_hodgkin_huxley_ti(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("P_K", "P_Na", "P_Cl", "K_o", "K_i", "Na_o", "Na_i", "T_K")):
            op = "ghk"
        elif any(k in params for k in ("f1", "f2", "f1_Hz", "f2_Hz", "A1", "A2")):
            op = "hh_ti"
        else:
            op = "hh_dc"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("hh_dc", "dc", "step", "hodgkin_huxley"):
        return _solve_hh_dc(params)
    if op in ("hh_ti", "ti", "temporal_interference"):
        return _solve_hh_ti(params)
    if op in ("ghk", "goldman_hodgkin_katz", "membrane_potential"):
        return _solve_ghk(params)
    return _fail(
        f"Unknown hodgkin_huxley_ti op '{op}'; expected one of: hh_dc, hh_ti, ghk"
    )


# ===========================================================================
# DOMAIN 2: Exact 2D FFT Spectral PDE Solvers (Poisson, Heat, Gray-Scott)
# ===========================================================================
def _spectral_2d_grid(nx: int, ny: int, lx: float, ly: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(nx, dtype=np.float64) * (lx / nx)
    y = np.arange(ny, dtype=np.float64) * (ly / ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=lx / nx)
    ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=ly / ny)
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")
    k2 = kx_grid * kx_grid + ky_grid * ky_grid
    return xx, yy, kx_grid, ky_grid, k2


def _eval_trig_mode(
    xx: np.ndarray,
    yy: np.ndarray,
    lx: float,
    ly: float,
    mx: int,
    my: int,
    basis: str,
) -> tuple[np.ndarray, float]:
    kx = 2.0 * math.pi * mx / lx
    ky = 2.0 * math.pi * my / ly
    lam = kx * kx + ky * ky
    if basis == "sin_sin":
        return np.sin(kx * xx) * np.sin(ky * yy), lam
    if basis == "cos_cos":
        return np.cos(kx * xx) * np.cos(ky * yy), lam
    if basis == "sin_cos":
        return np.sin(kx * xx) * np.cos(ky * yy), lam
    if basis == "cos_sin":
        return np.cos(kx * xx) * np.sin(ky * yy), lam
    raise ValueError(f"Unknown trig basis '{basis}'; expected sin_sin, cos_cos, sin_cos, or cos_sin")


def _solve_poisson_2d(params: dict[str, Any]) -> dict[str, Any]:
    """Exact 2D periodic FFT spectral Poisson solver: -nabla^2 u = f."""
    n_default = _as_int(_pick(params, "N", "n", default=64), "N", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    nx = _as_int(_pick(params, "Nx", "nx", default=n_default), "Nx", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    ny = _as_int(_pick(params, "Ny", "ny", default=n_default), "Ny", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    lx = _as_float(_pick(params, "Lx", "L", default=2.0 * math.pi), "Lx", strictly_positive=True, max_val=1e6)
    ly = _as_float(_pick(params, "Ly", "L", default=2.0 * math.pi), "Ly", strictly_positive=True, max_val=1e6)
    strict_compat = _as_bool(params.get("strict_compatibility"), "strict_compatibility", default=False)
    return_field = _as_bool(params.get("return_field"), "return_field", default=False)

    rhs_type = _as_str(params.get("rhs_type"), "rhs_type", default="field" if "f" in params else "eigenmode").lower()
    xx, yy, _kxg, _kyg, k2 = _spectral_2d_grid(nx, ny, lx, ly)
    dx, dy = lx / nx, ly / ny

    u_exact: np.ndarray | None = None
    mode_specs_out: list[dict[str, Any]] = []

    if rhs_type == "eigenmode":
        mx = _as_int(_pick(params, "kx_mode", "mx", default=2), "kx_mode", min_val=0, max_val=(nx // 2) - 1)
        my = _as_int(_pick(params, "ky_mode", "my", default=3), "ky_mode", min_val=0, max_val=(ny // 2) - 1)
        if mx == 0 and my == 0:
            raise ValueError("Poisson eigenmode requires (kx_mode, ky_mode) != (0, 0)")
        amp = _as_float(_pick(params, "amplitude", "A", default=1.0), "amplitude", min_val=-1e6, max_val=1e6)
        basis = _as_str(params.get("basis"), "basis", default="sin_sin").lower()
        mode_field, lam = _eval_trig_mode(xx, yy, lx, ly, mx, my, basis)
        u_exact = amp * mode_field
        f_field = lam * u_exact
        mode_specs_out.append({"mx": mx, "my": my, "amplitude": amp, "basis": basis, "eigenvalue": lam})
    elif rhs_type == "multi_mode":
        raw_modes = params.get("modes")
        if not isinstance(raw_modes, (list, tuple)) or not (1 <= len(raw_modes) <= MAX_MULTI_MODES):
            raise ValueError(f"'modes' must be a list of 1..{MAX_MULTI_MODES} mode dicts")
        u_exact = np.zeros((nx, ny), dtype=np.float64)
        f_field = np.zeros((nx, ny), dtype=np.float64)
        for idx, item in enumerate(raw_modes):
            if not isinstance(item, dict):
                raise ValueError(f"modes[{idx}] must be a dict")
            mx = _as_int(_pick(item, "kx_mode", "mx"), f"modes[{idx}].mx", min_val=0, max_val=(nx // 2) - 1)
            my = _as_int(_pick(item, "ky_mode", "my"), f"modes[{idx}].my", min_val=0, max_val=(ny // 2) - 1)
            if mx == 0 and my == 0:
                raise ValueError(f"modes[{idx}] cannot be constant mode (0, 0)")
            amp = _as_float(_pick(item, "amplitude", "A", default=1.0), f"modes[{idx}].amplitude", min_val=-1e6, max_val=1e6)
            basis = _as_str(item.get("basis"), f"modes[{idx}].basis", default="sin_sin").lower()
            mf, lam = _eval_trig_mode(xx, yy, lx, ly, mx, my, basis)
            u_exact += amp * mf
            f_field += (amp * lam) * mf
            mode_specs_out.append({"mx": mx, "my": my, "amplitude": amp, "basis": basis, "eigenvalue": lam})
    elif rhs_type == "field":
        f_field = _as_float_matrix(
            params.get("f"),
            "f",
            min_rows=MIN_GRID_N,
            max_rows=MAX_GRID_N,
            min_cols=MIN_GRID_N,
            max_cols=MAX_GRID_N,
            max_abs=1e9,
        )
        nx, ny = f_field.shape
        xx, yy, _kxg, _kyg, k2 = _spectral_2d_grid(nx, ny, lx, ly)
        dx, dy = lx / nx, ly / ny
    else:
        raise ValueError(f"Unknown Poisson rhs_type '{rhs_type}'; expected eigenmode, multi_mode, or field")

    rhs_mean = float(np.mean(f_field))
    if strict_compat and abs(rhs_mean) > 1e-10:
        raise ValueError(
            f"Periodic Poisson compatibility condition violated: mean(f) = {rhs_mean:.3e} != 0"
        )
    f_zero_mean = f_field - rhs_mean

    f_hat = np.fft.fft2(f_zero_mean)
    u_hat = np.zeros_like(f_hat, dtype=np.complex128)
    nonzero_mask = k2 > 0.0
    u_hat[nonzero_mask] = f_hat[nonzero_mask] / k2[nonzero_mask]
    u_hat[0, 0] = 0.0
    u_sol = np.fft.ifft2(u_hat).real

    # Direct spectral operator residual: || -nabla^2_spec u - (f - mean(f)) ||_inf
    neg_lap_u = np.fft.ifft2(k2 * u_hat).real
    spectral_res_linf = float(np.max(np.abs(neg_lap_u - f_zero_mean)))
    spectral_res_l2 = float(math.sqrt(np.mean((neg_lap_u - f_zero_mean) ** 2)))

    out: dict[str, Any] = {
        "ok": True,
        "mode": "spectral_2d_pde",
        "op": "poisson",
        "Nx": nx,
        "Ny": ny,
        "Lx": lx,
        "Ly": ly,
        "dx": dx,
        "dy": dy,
        "rhs_type": rhs_type,
        "modes": mode_specs_out,
        "rhs_mean_before_projection": rhs_mean,
        "compatibility_satisfied": bool(abs(rhs_mean) < 1e-10),
        "solution_mean": float(np.mean(u_sol)),
        "solution_min": float(np.min(u_sol)),
        "solution_max": float(np.max(u_sol)),
        "solution_l2_norm": float(math.sqrt(np.sum(u_sol * u_sol) * dx * dy)),
        "spectral_residual_linf": spectral_res_linf,
        "spectral_residual_l2": spectral_res_l2,
    }

    if u_exact is not None:
        u_exact_zm = u_exact - float(np.mean(u_exact))
        diff = u_sol - u_exact_zm
        err_linf = float(np.max(np.abs(diff)))
        err_l2 = float(math.sqrt(np.sum(diff * diff) * dx * dy))
        exact_l2 = float(math.sqrt(np.sum(u_exact_zm * u_exact_zm) * dx * dy))
        rel_l2 = (err_l2 / exact_l2) if exact_l2 > 0.0 else err_l2
        out.update(
            {
                "analytical_linf_error": err_linf,
                "analytical_l2_error": err_l2,
                "analytical_rel_l2_error": rel_l2,
                "verified": bool(err_linf < 1e-12 and spectral_res_linf < 1e-12),
            }
        )
    else:
        out["verified"] = bool(spectral_res_linf < 1e-11)

    if return_field:
        if nx * ny > 4096:
            raise ValueError("return_field=True is capped to grids with Nx*Ny <= 4096 (e.g., 64x64)")
        out["u_field"] = u_sol.tolist()

    return out


def _solve_heat_2d(params: dict[str, Any]) -> dict[str, Any]:
    """Exact 2D periodic spectral exponential heat integrator: u_t = D nabla^2 u."""
    n_default = _as_int(_pick(params, "N", "n", default=64), "N", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    nx = _as_int(_pick(params, "Nx", "nx", default=n_default), "Nx", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    ny = _as_int(_pick(params, "Ny", "ny", default=n_default), "Ny", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    lx = _as_float(_pick(params, "Lx", "L", default=2.0 * math.pi), "Lx", strictly_positive=True, max_val=1e6)
    ly = _as_float(_pick(params, "Ly", "L", default=2.0 * math.pi), "Ly", strictly_positive=True, max_val=1e6)
    diffusivity = _as_float(_pick(params, "D", "diffusivity", default=0.1), "D", non_negative=True, max_val=1e4)
    t_end = _as_float(_pick(params, "t_end", "T", "t", default=1.0), "t_end", non_negative=True, max_val=1e6)
    steps = _as_int(_pick(params, "steps", "n_steps", default=20), "steps", min_val=1, max_val=MAX_STEPS)
    return_field = _as_bool(params.get("return_field"), "return_field", default=False)

    ic_type = _as_str(params.get("ic_type"), "ic_type", default="field" if "u0" in params else "eigenmode").lower()
    xx, yy, _kxg, _kyg, k2 = _spectral_2d_grid(nx, ny, lx, ly)
    dx, dy = lx / nx, ly / ny

    u_exact_end: np.ndarray | None = None
    lam_mode: float | None = None

    if ic_type == "eigenmode":
        mx = _as_int(_pick(params, "kx_mode", "mx", default=2), "kx_mode", min_val=0, max_val=(nx // 2) - 1)
        my = _as_int(_pick(params, "ky_mode", "my", default=1), "ky_mode", min_val=0, max_val=(ny // 2) - 1)
        amp = _as_float(_pick(params, "amplitude", "A", default=1.0), "amplitude", min_val=-1e6, max_val=1e6)
        c0 = _as_float(_pick(params, "c0", "offset", default=1.5), "c0", min_val=-1e6, max_val=1e6)
        basis = _as_str(params.get("basis"), "basis", default="sin_sin").lower()
        mf, lam_mode = _eval_trig_mode(xx, yy, lx, ly, mx, my, basis)
        u0 = c0 + amp * mf
        u_exact_end = c0 + amp * math.exp(-diffusivity * lam_mode * t_end) * mf
    elif ic_type == "gaussian_bump":
        sigma0 = _as_float(_pick(params, "sigma0", default=0.5), "sigma0", strictly_positive=True, max_val=min(lx, ly))
        amp = _as_float(_pick(params, "amplitude", "A", default=2.0), "amplitude", min_val=-1e6, max_val=1e6)
        c0 = _as_float(_pick(params, "c0", "offset", default=0.5), "c0", min_val=-1e6, max_val=1e6)
        # Periodic minimum-image distance around center (Lx/2, Ly/2)
        dx_p = ((xx - 0.5 * lx + 0.5 * lx) % lx) - 0.5 * lx
        dy_p = ((yy - 0.5 * ly + 0.5 * ly) % ly) - 0.5 * ly
        u0 = c0 + amp * np.exp(-0.5 * (dx_p * dx_p + dy_p * dy_p) / (sigma0 * sigma0))
    elif ic_type == "field":
        u0 = _as_float_matrix(
            params.get("u0"),
            "u0",
            min_rows=MIN_GRID_N,
            max_rows=MAX_GRID_N,
            min_cols=MIN_GRID_N,
            max_cols=MAX_GRID_N,
            max_abs=1e9,
        )
        nx, ny = u0.shape
        xx, yy, _kxg, _kyg, k2 = _spectral_2d_grid(nx, ny, lx, ly)
        dx, dy = lx / nx, ly / ny
    else:
        raise ValueError(f"Unknown heat ic_type '{ic_type}'; expected eigenmode, gaussian_bump, or field")

    u0_hat = np.fft.fft2(u0)
    # Single-step exact spectral propagator
    prop_full = np.exp(-diffusivity * k2 * t_end)
    u_single = np.fft.ifft2(u0_hat * prop_full).real

    # Multi-step semigroup propagator (verifies exact semigroup composition + energy monotonicity)
    dt = t_end / steps
    prop_step = np.exp(-diffusivity * k2 * dt)
    u_hat_cur = u0_hat.copy()
    energy_0 = 0.5 * float(np.sum(u0 * u0) * dx * dy)
    mass_0 = float(np.sum(u0) * dx * dy)

    energy_history: list[float] = [energy_0]
    time_history: list[float] = [0.0]
    monotone_energy = True
    prev_energy = energy_0
    stride = max(1, steps // 20)

    for s_idx in range(1, steps + 1):
        u_hat_cur = u_hat_cur * prop_step
        if s_idx % stride == 0 or s_idx == steps:
            # Parseval exact L2 energy directly in Fourier space: sum(|u|^2) = sum(|u_hat|^2)/(Nx*Ny)
            e_cur = 0.5 * float(np.sum(np.abs(u_hat_cur) ** 2) * (dx * dy) / (nx * ny))
            if e_cur > prev_energy + 1e-11 * max(1.0, energy_0):
                monotone_energy = False
            prev_energy = e_cur
            energy_history.append(e_cur)
            time_history.append(s_idx * dt)

    u_multi = np.fft.ifft2(u_hat_cur).real
    semigroup_linf_err = float(np.max(np.abs(u_multi - u_single)))
    mass_end = float(np.sum(u_single) * dx * dy)
    mass_err = abs(mass_end - mass_0)
    energy_end = 0.5 * float(np.sum(u_single * u_single) * dx * dy)

    u0_min, u0_max = float(np.min(u0)), float(np.max(u0))
    u_min, u_max = float(np.min(u_single)), float(np.max(u_single))
    # Maximum principle holds up to tiny spectral truncation / floating-point tolerance
    max_principle_ok = (u_min >= u0_min - 1e-9 * max(1.0, abs(u0_min))) and (
        u_max <= u0_max + 1e-9 * max(1.0, abs(u0_max))
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "spectral_2d_pde",
        "op": "heat",
        "Nx": nx,
        "Ny": ny,
        "Lx": lx,
        "Ly": ly,
        "D": diffusivity,
        "t_end": t_end,
        "steps": steps,
        "ic_type": ic_type,
        "mass_initial": mass_0,
        "mass_final": mass_end,
        "mass_conservation_error": mass_err,
        "energy_initial": energy_0,
        "energy_final": energy_end,
        "energy_monotone_decreasing": monotone_energy,
        "u0_min": u0_min,
        "u0_max": u0_max,
        "u_final_min": u_min,
        "u_final_max": u_max,
        "maximum_principle_satisfied": max_principle_ok,
        "semigroup_consistency_linf_error": semigroup_linf_err,
        "time_history": time_history,
        "energy_history": energy_history,
    }

    if u_exact_end is not None:
        err_linf = float(np.max(np.abs(u_single - u_exact_end)))
        err_l2 = float(math.sqrt(np.sum((u_single - u_exact_end) ** 2) * dx * dy))
        out.update(
            {
                "mode_eigenvalue": lam_mode,
                "decay_factor": math.exp(-diffusivity * (lam_mode or 0.0) * t_end),
                "analytical_linf_error": err_linf,
                "analytical_l2_error": err_l2,
                "verified": bool(
                    err_linf < 1e-12
                    and mass_err < 1e-11 * max(1.0, abs(mass_0))
                    and semigroup_linf_err < 1e-12
                    and monotone_energy
                ),
            }
        )
    else:
        out["verified"] = bool(
            mass_err < 1e-11 * max(1.0, abs(mass_0))
            and semigroup_linf_err < 1e-11 * max(1.0, abs(u0_max - u0_min))
            and monotone_energy
        )

    if return_field:
        if nx * ny > 4096:
            raise ValueError("return_field=True is capped to grids with Nx*Ny <= 4096 (e.g., 64x64)")
        out["u_field"] = u_single.tolist()

    return out


def _etd_phi1(z: np.ndarray) -> np.ndarray:
    """Exact overflow/cancellation-free evaluation of (exp(z) - 1) / z."""
    out = np.ones_like(z, dtype=np.float64)
    mask = np.abs(z) > 1e-8
    zm = z[mask]
    out[mask] = np.expm1(zm) / zm
    return out


def _solve_gray_scott_2d(params: dict[str, Any]) -> dict[str, Any]:
    """2D periodic Gray-Scott reaction-diffusion via ETD1 spectral integration."""
    n_default = _as_int(_pick(params, "N", "n", default=64), "N", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    nx = _as_int(_pick(params, "Nx", "nx", default=n_default), "Nx", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    ny = _as_int(_pick(params, "Ny", "ny", default=n_default), "Ny", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    steps = _as_int(_pick(params, "steps", "n_steps", default=400), "steps", min_val=1, max_val=MAX_STEPS)
    dt = _as_float(_pick(params, "dt", default=1.0), "dt", strictly_positive=True, max_val=2.0)

    # Default dx=dy=1.0 (Lx=Nx, Ly=Ny) matches canonical Pearson/Gray-Scott grid scaling
    lx = _as_float(_pick(params, "Lx", "L", default=float(nx)), "Lx", strictly_positive=True, max_val=1e4)
    ly = _as_float(_pick(params, "Ly", "L", default=float(ny)), "Ly", strictly_positive=True, max_val=1e4)
    du = _as_float(_pick(params, "Du", "D_u", default=0.16), "Du", non_negative=True, max_val=100.0)
    dv = _as_float(_pick(params, "Dv", "D_v", default=0.08), "Dv", non_negative=True, max_val=100.0)
    feed = _as_float(_pick(params, "F", "feed", default=0.037), "F", non_negative=True, max_val=1.0)
    kill = _as_float(_pick(params, "k", "kill", default=0.060), "k", non_negative=True, max_val=1.0)
    seed = _as_int(_pick(params, "seed", default=42), "seed", min_val=0, max_val=2**31 - 1)
    init_mode = _as_str(params.get("init_mode"), "init_mode", default="center_patch").lower()
    noise_amp = _as_float(_pick(params, "noise_amplitude", "noise", default=0.01), "noise_amplitude", non_negative=True, max_val=0.25)

    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=lx / nx)
    ky = 2.0 * math.pi * np.fft.rfftfreq(ny, d=ly / ny)
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2

    lu = -(du * k2 + feed)
    lv = -(dv * k2 + feed + kill)
    eu = np.exp(lu * dt)
    ev = np.exp(lv * dt)
    p1u = _etd_phi1(lu * dt) * dt
    p1v = _etd_phi1(lv * dt) * dt

    rng = np.random.default_rng(seed)
    u = np.ones((nx, ny), dtype=np.float64)
    v = np.zeros((nx, ny), dtype=np.float64)

    if init_mode == "center_patch":
        cx, cy = nx // 2, ny // 2
        rx = max(2, nx // 10)
        ry = max(2, ny // 10)
        u[cx - rx : cx + rx, cy - ry : cy + ry] = 0.50
        v[cx - rx : cx + rx, cy - ry : cy + ry] = 0.25
        if noise_amp > 0.0:
            u = np.clip(u + noise_amp * rng.standard_normal((nx, ny)), 0.0, 1.0)
            v = np.clip(v + noise_amp * rng.standard_normal((nx, ny)), 0.0, 1.0)
    elif init_mode == "homogeneous_steady":
        # Exact trivial equilibrium (u=1, v=0) — must remain invariant to machine precision!
        pass
    elif init_mode == "multi_patch":
        r = max(2, min(nx, ny) // 12)
        for fx, fy in ((0.25, 0.25), (0.75, 0.25), (0.5, 0.75)):
            cx, cy = int(nx * fx), int(ny * fy)
            u[max(0, cx - r) : min(nx, cx + r), max(0, cy - r) : min(ny, cy + r)] = 0.50
            v[max(0, cx - r) : min(nx, cx + r), max(0, cy - r) : min(ny, cy + r)] = 0.25
        if noise_amp > 0.0:
            u = np.clip(u + noise_amp * rng.standard_normal((nx, ny)), 0.0, 1.0)
            v = np.clip(v + noise_amp * rng.standard_normal((nx, ny)), 0.0, 1.0)
    else:
        raise ValueError(
            f"Unknown Gray-Scott init_mode '{init_mode}'; expected center_patch, homogeneous_steady, or multi_patch"
        )

    u_hat = np.fft.rfft2(u)
    v_hat = np.fft.rfft2(v)
    dc_add = p1u[0, 0] * feed * float(nx * ny)

    for step_idx in range(1, steps + 1):
        uvv_hat = np.fft.rfft2(u * v * v)
        u_hat = eu * u_hat - p1u * uvv_hat
        u_hat[0, 0] += dc_add
        v_hat = ev * v_hat + p1v * uvv_hat
        u = np.fft.irfft2(u_hat, s=(nx, ny))
        v = np.fft.irfft2(v_hat, s=(nx, ny))

        if (step_idx & 15) == 0 or step_idx == steps:
            if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
                raise ValueError(f"Gray-Scott ETD1 diverged to non-finite state at step {step_idx}")
            if float(np.max(np.abs(u))) > 1e3 or float(np.max(np.abs(v))) > 1e3:
                raise ValueError(f"Gray-Scott ETD1 blew up at step {step_idx} (reduce dt)")

    u_min, u_max = float(np.min(u)), float(np.max(u))
    v_min, v_max = float(np.min(v)), float(np.max(v))
    u_mean, u_var = float(np.mean(u)), float(np.var(u))
    v_mean, v_var = float(np.mean(v)), float(np.var(v))
    u_std, v_std = math.sqrt(max(0.0, u_var)), math.sqrt(max(0.0, v_var))

    # Spectral gradient energy (measures spatial pattern complexity)
    grad_v_energy = float(np.sum(k2 * (np.abs(v_hat) ** 2)) / ((nx * ny) ** 2))
    bounded = (-1e-3 <= u_min and u_max <= 1.05) and (-1e-3 <= v_min and v_max <= 1.05)

    return {
        "ok": True,
        "mode": "spectral_2d_pde",
        "op": "gray_scott",
        "Nx": nx,
        "Ny": ny,
        "Lx": lx,
        "Ly": ly,
        "Du": du,
        "Dv": dv,
        "F": feed,
        "k": kill,
        "dt": dt,
        "steps": steps,
        "t_end": steps * dt,
        "seed": seed,
        "init_mode": init_mode,
        "u_min": u_min,
        "u_max": u_max,
        "u_mean": u_mean,
        "u_variance": u_var,
        "u_std": u_std,
        "v_min": v_min,
        "v_max": v_max,
        "v_mean": v_mean,
        "v_variance": v_var,
        "v_std": v_std,
        "v_gradient_energy": grad_v_energy,
        "concentrations_bounded": bounded,
        "pattern_formed": bool(v_std > 1e-3 and u_std > 1e-3),
        "verified": bool(bounded),
    }


def solve_spectral_2d_pde(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    op = _as_str(params.get("op"), "op", default="poisson").lower()
    if op in ("poisson", "laplace", "poisson_2d"):
        return _solve_poisson_2d(params)
    if op in ("heat", "diffusion", "heat_2d"):
        return _solve_heat_2d(params)
    if op in ("gray_scott", "reaction_diffusion", "gs"):
        return _solve_gray_scott_2d(params)
    return _fail(
        f"Unknown spectral_2d_pde op '{op}'; expected one of: poisson, heat, gray_scott"
    )


# ===========================================================================
# DOMAIN 3: Implicit Stiff ODE Integrator (Backward Euler & TR-BDF2 + Newton)
# ===========================================================================
def _expm_pade13(mat: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Pure-NumPy Higham (2005) scaling-and-squaring Pade-(13, 13) matrix exponential."""
    dim = mat.shape[0]
    norm1 = float(np.linalg.norm(mat, ord=1))
    if not math.isfinite(norm1) or norm1 > 1e15:
        return None, False
    if norm1 == 0.0:
        return np.eye(dim, dtype=np.float64), True

    s = max(0, int(math.ceil(math.log2(norm1 / _PADE13_THETA)))) if norm1 > _PADE13_THETA else 0
    if s > 56:
        return None, False

    b_mat = mat / (2.0 ** s)
    eye = np.eye(dim, dtype=np.float64)
    b2 = b_mat @ b_mat
    b4 = b2 @ b2
    b6 = b2 @ b4
    b = _PADE13_B

    u = b_mat @ (
        b6 @ (b[13] * b6 + b[11] * b4 + b[9] * b2)
        + b[7] * b6
        + b[5] * b4
        + b[3] * b2
        + b[1] * eye
    )
    v = (
        b6 @ (b[12] * b6 + b[10] * b4 + b[8] * b2)
        + b[6] * b6
        + b[4] * b4
        + b[2] * b2
        + b[0] * eye
    )
    try:
        res = np.linalg.solve(v - u, v + u)
    except np.linalg.LinAlgError:
        return None, False

    for _ in range(s):
        res = res @ res
        if not np.all(np.isfinite(res)) or float(np.max(np.abs(res))) > 1e150:
            return None, False
    return res, True


def _newton_implicit_stage(
    rhs_vec: np.ndarray,
    alpha: float,
    y_guess: np.ndarray,
    f_fn: Callable[[np.ndarray], np.ndarray],
    j_fn: Callable[[np.ndarray], np.ndarray],
    tol: float = 1e-13,
    max_iters: int = MAX_NEWTON_ITERS,
) -> tuple[np.ndarray, bool, int]:
    """Solve nonlinear implicit stage `y - alpha * f(y) = rhs_vec` via exact Newton-Raphson."""
    y = y_guess.copy()
    dim = len(y)
    eye = np.eye(dim, dtype=np.float64)

    for it in range(1, max_iters + 1):
        fy = f_fn(y)
        if not np.all(np.isfinite(fy)):
            return y, False, it
        g = y - alpha * fy - rhs_vec
        scale = 1.0 + float(np.linalg.norm(y, np.inf))
        if float(np.linalg.norm(g, np.inf)) <= tol * scale:
            return y, True, it
        jac = j_fn(y)
        if not np.all(np.isfinite(jac)):
            return y, False, it
        try:
            dy = np.linalg.solve(eye - alpha * jac, -g)
        except np.linalg.LinAlgError:
            return y, False, it
        if not np.all(np.isfinite(dy)):
            return y, False, it
        y = y + dy
        if float(np.linalg.norm(y, np.inf)) > 1e120:
            return y, False, it
        if float(np.linalg.norm(dy, np.inf)) <= tol * (1.0 + float(np.linalg.norm(y, np.inf))):
            fy_chk = f_fn(y)
            g_chk = y - alpha * fy_chk - rhs_vec
            if float(np.linalg.norm(g_chk, np.inf)) <= 1e-10 * (1.0 + float(np.linalg.norm(y, np.inf))):
                return y, True, it

    fy_fin = f_fn(y)
    g_fin = y - alpha * fy_fin - rhs_vec
    ok = bool(
        np.all(np.isfinite(y))
        and float(np.linalg.norm(g_fin, np.inf)) <= 1e-9 * (1.0 + float(np.linalg.norm(y, np.inf)))
    )
    return y, ok, max_iters


def _jacobian_stiffness_ratio(jac: np.ndarray) -> tuple[float, list[float]]:
    eigs = np.linalg.eigvals(jac)
    reals = sorted([float(ev.real) for ev in eigs])
    mags = [abs(ev) for ev in eigs if abs(ev) > 1e-12]
    if len(mags) >= 2:
        ratio = float(max(mags) / min(mags))
    elif len(mags) == 1:
        ratio = 1.0
    else:
        ratio = 1.0
    return ratio, reals


def _solve_robertson_ode(params: dict[str, Any]) -> dict[str, Any]:
    """Implicit Backward Euler / TR-BDF2 solver for nonlinear stiff Robertson chemical kinetics."""
    method = _as_str(params.get("method"), "method", default="tr_bdf2").lower()
    if method not in ("tr_bdf2", "backward_euler"):
        raise ValueError(f"Unknown stiff ODE method '{method}'; expected 'tr_bdf2' or 'backward_euler'")

    t_end = _as_float(_pick(params, "t_end", "T", default=40.0), "t_end", strictly_positive=True, max_val=1e7)
    max_steps = _as_int(_pick(params, "steps", "max_steps", "n_steps", default=2000), "steps", min_val=1, max_val=MAX_STEPS)
    adaptive = _as_bool(params.get("adaptive"), "adaptive", default=True)
    rtol = _as_float(_pick(params, "rtol", default=1e-7), "rtol", min_val=1e-12, max_val=1e-2)
    atol = _as_float(_pick(params, "atol", default=1e-11), "atol", min_val=1e-15, max_val=1e-4)

    k1 = _as_float(_pick(params, "k1", default=0.04), "k1", non_negative=True, max_val=1e9)
    k2 = _as_float(_pick(params, "k2", default=1e4), "k2", non_negative=True, max_val=1e12)
    k3 = _as_float(_pick(params, "k3", default=3e7), "k3", non_negative=True, max_val=1e12)

    raw_y0 = params.get("y0")
    if raw_y0 is None:
        y0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        y0 = _as_float_vector(raw_y0, "y0", min_len=3, max_len=3, max_abs=1e6)
        if np.any(y0 < 0.0):
            raise ValueError("Robertson initial concentrations y0 must be non-negative")

    initial_mass = float(np.sum(y0))

    def rob_f(yv: np.ndarray) -> np.ndarray:
        y1, y2, y3 = float(yv[0]), float(yv[1]), float(yv[2])
        r1 = k1 * y1
        r2 = k2 * y2 * y3
        r3 = k3 * y2 * y2
        return np.array([-r1 + r2, r1 - r2 - r3, r3], dtype=np.float64)

    def rob_j(yv: np.ndarray) -> np.ndarray:
        y2, y3 = float(yv[1]), float(yv[2])
        return np.array(
            [
                [-k1, k2 * y3, k2 * y2],
                [k1, -k2 * y3 - 2.0 * k3 * y2, -k2 * y2],
                [0.0, 2.0 * k3 * y2, 0.0],
            ],
            dtype=np.float64,
        )

    y = y0.copy()
    t = 0.0
    accepted_steps = 0
    rejected_steps = 0
    total_newton_iters = 0
    max_mass_err = 0.0
    min_component_seen = float(np.min(y))
    max_jac_stiffness = 1.0

    t_hist: list[float] = [0.0]
    y_hist: list[list[float]] = [y.tolist()]

    if not adaptive:
        h = t_end / max_steps
        for _ in range(max_steps):
            if method == "backward_euler":
                y_next, ok, n_it = _newton_implicit_stage(y, h, y, rob_f, rob_j)
                total_newton_iters += n_it
                if not ok:
                    raise ValueError(f"Backward Euler Newton failed to converge at t={t:.4e}")
                y = y_next
            else:
                fn = rob_f(y)
                yg, ok1, it1 = _newton_implicit_stage(y + _TRBDF2_D * h * fn, _TRBDF2_D * h, y, rob_f, rob_j)
                total_newton_iters += it1
                if not ok1:
                    raise ValueError(f"TR-BDF2 stage 1 Newton failed at t={t:.4e}")
                rhs2 = _TRBDF2_W1 * yg + _TRBDF2_W0 * y
                y_next, ok2, it2 = _newton_implicit_stage(rhs2, _TRBDF2_D * h, yg, rob_f, rob_j)
                total_newton_iters += it2
                if not ok2:
                    raise ValueError(f"TR-BDF2 stage 2 Newton failed at t={t:.4e}")
                y = y_next
            t += h
            accepted_steps += 1
            mass_err = abs(float(np.sum(y)) - initial_mass)
            max_mass_err = max(max_mass_err, mass_err)
            min_component_seen = min(min_component_seen, float(np.min(y)))
            if accepted_steps % max(1, max_steps // 40) == 0 or accepted_steps == max_steps:
                sr, _ = _jacobian_stiffness_ratio(rob_j(y))
                max_jac_stiffness = max(max_jac_stiffness, sr)
                t_hist.append(t)
                y_hist.append(y.tolist())
    else:
        h = min(1e-6, t_end * 1e-4)
        max_attempts = max_steps * 4
        attempts = 0
        while t < t_end - 1e-14 * max(1.0, t_end) and accepted_steps < max_steps and attempts < max_attempts:
            attempts += 1
            if t + h > t_end:
                h = t_end - t
            if method == "tr_bdf2":
                fn = rob_f(y)
                yg, ok1, it1 = _newton_implicit_stage(y + _TRBDF2_D * h * fn, _TRBDF2_D * h, y, rob_f, rob_j)
                total_newton_iters += it1
                if not ok1 or np.any(yg < -1e-13):
                    h *= 0.5
                    rejected_steps += 1
                    continue
                rhs2 = _TRBDF2_W1 * yg + _TRBDF2_W0 * y
                y1, ok2, it2 = _newton_implicit_stage(rhs2, _TRBDF2_D * h, yg, rob_f, rob_j)
                total_newton_iters += it2
                if not ok2 or np.any(y1 < -1e-13):
                    h *= 0.5
                    rejected_steps += 1
                    continue
                fg = rob_f(yg)
                f1 = rob_f(y1)
                err_raw = _TRBDF2_KE * h * (
                    (1.0 / _TRBDF2_GAMMA) * fn
                    - (1.0 / (_TRBDF2_GAMMA * (1.0 - _TRBDF2_GAMMA))) * fg
                    + (1.0 / (1.0 - _TRBDF2_GAMMA)) * f1
                )
                try:
                    # Hosea & Shampine (1996) stiffly accurate error filter: (I - d*h*J)^{-1} e_raw
                    err_vec = np.linalg.solve(np.eye(3, dtype=np.float64) - (_TRBDF2_D * h) * rob_j(y1), err_raw)
                except np.linalg.LinAlgError:
                    err_vec = err_raw
                sc = atol + rtol * np.maximum(np.abs(y), np.abs(y1))
                err = float(math.sqrt(float(np.mean((err_vec / sc) ** 2))))
                order_exp = 1.0 / 3.0
                y_cand = y1
            else:
                # Adaptive Backward Euler via Richardson step-doubling (1 full step vs 2 half steps)
                y_full, ok_f, it_f = _newton_implicit_stage(y, h, y, rob_f, rob_j)
                total_newton_iters += it_f
                if not ok_f or np.any(y_full < -1e-13):
                    h *= 0.5
                    rejected_steps += 1
                    continue
                y_mid, ok_m, it_m = _newton_implicit_stage(y, 0.5 * h, y, rob_f, rob_j)
                total_newton_iters += it_m
                if not ok_m or np.any(y_mid < -1e-13):
                    h *= 0.5
                    rejected_steps += 1
                    continue
                y_two, ok_t, it_t = _newton_implicit_stage(y_mid, 0.5 * h, y_mid, rob_f, rob_j)
                total_newton_iters += it_t
                if not ok_t or np.any(y_two < -1e-13):
                    h *= 0.5
                    rejected_steps += 1
                    continue
                sc = atol + rtol * np.maximum(np.abs(y), np.abs(y_two))
                err = float(math.sqrt(float(np.mean(((y_two - y_full) / sc) ** 2))))
                order_exp = 0.5
                y_cand = y_two

            if err <= 1.0 or h <= 1e-13 * max(1.0, t_end):
                t += h
                y = y_cand
                accepted_steps += 1
                mass_err = abs(float(np.sum(y)) - initial_mass)
                max_mass_err = max(max_mass_err, mass_err)
                min_component_seen = min(min_component_seen, float(np.min(y)))
                sr, _ = _jacobian_stiffness_ratio(rob_j(y))
                max_jac_stiffness = max(max_jac_stiffness, sr)
                if len(t_hist) < 80 or t >= t_end - 1e-14 * max(1.0, t_end):
                    t_hist.append(t)
                    y_hist.append(y.tolist())
                fac = 2.0 if err < 1e-12 else min(2.5, max(0.5, 0.9 * (err ** (-order_exp))))
                h *= fac
            else:
                fac = max(0.2, min(0.5, 0.9 * (err ** (-order_exp))))
                h *= fac
                rejected_steps += 1

    reached_t_end = abs(t - t_end) <= 1e-9 * max(1.0, t_end)
    final_mass = float(np.sum(y))
    final_mass_err = abs(final_mass - initial_mass)
    positive = bool(min_component_seen >= -1e-12 and float(np.min(y)) >= -1e-12)
    rate_stiffness = (max(k1, k2, k3) / min(x for x in (k1, k2, k3) if x > 0.0)) if any(x > 0.0 for x in (k1, k2, k3)) else 1.0

    # Clamp sub-epsilon floating noise in trajectory check without altering conservation verification
    return {
        "ok": True,
        "mode": "stiff_bdf_ode",
        "op": "robertson",
        "method": method,
        "adaptive": adaptive,
        "t_end": t_end,
        "t_reached": t,
        "reached_t_end": reached_t_end,
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "total_newton_iterations": total_newton_iters,
        "y0": y0.tolist(),
        "y_final": y.tolist(),
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "mass_conservation_error": final_mass_err,
        "max_mass_conservation_error": max_mass_err,
        "min_component_seen": min_component_seen,
        "positivity_preserved": positive,
        "rate_stiffness_ratio": rate_stiffness,
        "max_jacobian_stiffness_ratio": max_jac_stiffness,
        "rates": {"k1": k1, "k2": k2, "k3": k3},
        "trace_summary": {
            "sample_count": len(t_hist),
            "t": t_hist[-MAX_TRACE_SAMPLES:],
            "y": y_hist[-MAX_TRACE_SAMPLES:],
        },
        "verified": bool(reached_t_end and max_mass_err < 1e-10 and positive),
    }


def _solve_linear_stiff_ode(params: dict[str, Any]) -> dict[str, Any]:
    """Implicit Backward Euler / TR-BDF2 solver for stiff linear ODE y' = A y + b."""
    method = _as_str(params.get("method"), "method", default="tr_bdf2").lower()
    if method not in ("tr_bdf2", "backward_euler"):
        raise ValueError(f"Unknown stiff ODE method '{method}'; expected 'tr_bdf2' or 'backward_euler'")

    raw_a = params.get("A")
    if raw_a is None:
        # Canonical 2x2 stiff linear test problem (stiffness ratio = 1000)
        a_mat = np.array([[-1000.0, 1.0], [0.0, -1.0]], dtype=np.float64)
        y0_default = [1.0, 1.0]
    else:
        a_mat = _as_float_matrix(raw_a, "A", min_rows=1, max_rows=MAX_ODE_DIM, min_cols=1, max_cols=MAX_ODE_DIM, square=True, max_abs=1e10)
        y0_default = [1.0] * a_mat.shape[0]

    dim = a_mat.shape[0]
    raw_y0 = params.get("y0")
    y0 = _as_float_vector(raw_y0 if raw_y0 is not None else y0_default, "y0", min_len=dim, max_len=dim, max_abs=1e10)
    raw_b = params.get("b")
    b_vec = _as_float_vector(raw_b, "b", min_len=dim, max_len=dim, max_abs=1e10) if raw_b is not None else np.zeros(dim, dtype=np.float64)

    t_end = _as_float(_pick(params, "t_end", "T", default=1.0), "t_end", strictly_positive=True, max_val=1e6)
    steps = _as_int(_pick(params, "steps", "n_steps", default=200), "steps", min_val=1, max_val=MAX_STEPS)
    h = t_end / steps

    eye = np.eye(dim, dtype=np.float64)
    y = y0.copy()

    if method == "backward_euler":
        lhs = eye - h * a_mat
        hb = h * b_vec
        try:
            # Verify non-singularity once via direct solve on identity / LU via solve
            step_op = np.linalg.solve(lhs, eye)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular Backward Euler linear operator (I - h A): {exc}") from exc
        if not np.all(np.isfinite(step_op)):
            raise ValueError("Backward Euler step operator overflowed to non-finite values")
        b_step = step_op @ hb
        for step_idx in range(steps):
            y = step_op @ y + b_step
            if not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) > 1e120:
                raise ValueError(f"Linear stiff ODE diverged at step {step_idx + 1}")
    else:
        # Exact TR-BDF2 linear update:
        # Stage 1: (I - d*h*A) y_g = (I + d*h*A) y_n + 2*d*h*b
        # Stage 2: (I - d*h*A) y_{n+1} = w1*y_g + w0*y_n + d*h*b
        lhs = eye - (_TRBDF2_D * h) * a_mat
        try:
            inv_lhs = np.linalg.solve(lhs, eye)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular TR-BDF2 linear operator (I - d h A): {exc}") from exc
        if not np.all(np.isfinite(inv_lhs)):
            raise ValueError("TR-BDF2 step operator overflowed to non-finite values")
        s1_mat = inv_lhs @ (eye + (_TRBDF2_D * h) * a_mat)
        s1_b = inv_lhs @ ((2.0 * _TRBDF2_D * h) * b_vec)
        s2_b = inv_lhs @ ((_TRBDF2_D * h) * b_vec)
        for step_idx in range(steps):
            yg = s1_mat @ y + s1_b
            y = inv_lhs @ (_TRBDF2_W1 * yg + _TRBDF2_W0 * y) + s2_b
            if not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) > 1e120:
                raise ValueError(f"Linear stiff ODE diverged at step {step_idx + 1}")

    stiffness_ratio, eig_reals = _jacobian_stiffness_ratio(a_mat)

    # Exact analytical reference via augmented matrix exponential exp([[A, b], [0, 0]] * t_end)
    exact_ref: np.ndarray | None = None
    exact_avail = False
    if float(np.max(np.abs(b_vec))) == 0.0:
        exp_at, ok_exp = _expm_pade13(a_mat * t_end)
        if ok_exp and exp_at is not None:
            cand = exp_at @ y0
            if np.all(np.isfinite(cand)) and float(np.max(np.abs(cand))) <= 1e120:
                exact_ref = cand
                exact_avail = True
    else:
        aug = np.zeros((dim + 1, dim + 1), dtype=np.float64)
        aug[:dim, :dim] = a_mat * t_end
        aug[:dim, dim] = b_vec * t_end
        exp_aug, ok_exp = _expm_pade13(aug)
        if ok_exp and exp_aug is not None:
            cand = exp_aug[:dim, :dim] @ y0 + exp_aug[:dim, dim]
            if np.all(np.isfinite(cand)) and float(np.max(np.abs(cand))) <= 1e120:
                exact_ref = cand
                exact_avail = True

    out: dict[str, Any] = {
        "ok": True,
        "mode": "stiff_bdf_ode",
        "op": "linear",
        "method": method,
        "dim": dim,
        "t_end": t_end,
        "steps": steps,
        "dt": h,
        "y0": y0.tolist(),
        "y_final": y.tolist(),
        "eigenvalues_real_part": eig_reals,
        "stiffness_ratio": stiffness_ratio,
        "exact_reference_available": exact_avail,
    }
    if exact_avail and exact_ref is not None:
        err_linf = float(np.max(np.abs(y - exact_ref)))
        ref_norm = max(1.0, float(np.max(np.abs(exact_ref))))
        rel_err = err_linf / ref_norm
        out.update(
            {
                "y_exact": exact_ref.tolist(),
                "error_linf": err_linf,
                "relative_error_linf": rel_err,
                "verified": bool(np.all(np.isfinite(y)) and rel_err < 1e-2),
            }
        )
    else:
        out["verified"] = bool(np.all(np.isfinite(y)))
    return out


def _solve_van_der_pol_ode(params: dict[str, Any]) -> dict[str, Any]:
    """Implicit TR-BDF2 / Backward Euler solver for stiff Van der Pol oscillator."""
    method = _as_str(params.get("method"), "method", default="tr_bdf2").lower()
    if method not in ("tr_bdf2", "backward_euler"):
        raise ValueError(f"Unknown stiff ODE method '{method}'; expected 'tr_bdf2' or 'backward_euler'")
    mu = _as_float(_pick(params, "mu", default=100.0), "mu", non_negative=True, max_val=1e5)
    t_end = _as_float(_pick(params, "t_end", "T", default=2.0), "t_end", strictly_positive=True, max_val=1e4)
    max_steps = _as_int(_pick(params, "steps", "max_steps", default=2000), "steps", min_val=1, max_val=MAX_STEPS)
    rtol = _as_float(_pick(params, "rtol", default=1e-5), "rtol", min_val=1e-11, max_val=1e-2)
    atol = _as_float(_pick(params, "atol", default=1e-8), "atol", min_val=1e-14, max_val=1e-4)
    raw_y0 = params.get("y0")
    y0 = _as_float_vector(raw_y0 if raw_y0 is not None else [2.0, 0.0], "y0", min_len=2, max_len=2, max_abs=1e4)

    def vdp_f(yv: np.ndarray) -> np.ndarray:
        x1, x2 = float(yv[0]), float(yv[1])
        return np.array([x2, mu * ((1.0 - x1 * x1) * x2 - x1)], dtype=np.float64)

    def vdp_j(yv: np.ndarray) -> np.ndarray:
        x1, x2 = float(yv[0]), float(yv[1])
        return np.array([[0.0, 1.0], [mu * (-2.0 * x1 * x2 - 1.0), mu * (1.0 - x1 * x1)]], dtype=np.float64)

    y = y0.copy()
    t = 0.0
    h = min(1e-3, t_end / 100.0)
    accepted = 0
    rejected = 0
    newton_iters = 0
    attempts = 0
    max_attempts = max_steps * 4

    while t < t_end - 1e-13 * max(1.0, t_end) and accepted < max_steps and attempts < max_attempts:
        attempts += 1
        if t + h > t_end:
            h = t_end - t
        if method == "tr_bdf2":
            fn = vdp_f(y)
            yg, ok1, it1 = _newton_implicit_stage(y + _TRBDF2_D * h * fn, _TRBDF2_D * h, y, vdp_f, vdp_j)
            newton_iters += it1
            if not ok1:
                h *= 0.5
                rejected += 1
                continue
            y1, ok2, it2 = _newton_implicit_stage(_TRBDF2_W1 * yg + _TRBDF2_W0 * y, _TRBDF2_D * h, yg, vdp_f, vdp_j)
            newton_iters += it2
            if not ok2:
                h *= 0.5
                rejected += 1
                continue
            fg, f1 = vdp_f(yg), vdp_f(y1)
            err_raw = _TRBDF2_KE * h * (
                (1.0 / _TRBDF2_GAMMA) * fn
                - (1.0 / (_TRBDF2_GAMMA * (1.0 - _TRBDF2_GAMMA))) * fg
                + (1.0 / (1.0 - _TRBDF2_GAMMA)) * f1
            )
            try:
                err_vec = np.linalg.solve(np.eye(2, dtype=np.float64) - (_TRBDF2_D * h) * vdp_j(y1), err_raw)
            except np.linalg.LinAlgError:
                err_vec = err_raw
            sc = atol + rtol * np.maximum(np.abs(y), np.abs(y1))
            err = float(math.sqrt(float(np.mean((err_vec / sc) ** 2))))
            y_cand = y1
            exp_p = 1.0 / 3.0
        else:
            y_full, ok_f, it_f = _newton_implicit_stage(y, h, y, vdp_f, vdp_j)
            newton_iters += it_f
            if not ok_f:
                h *= 0.5
                rejected += 1
                continue
            y_mid, ok_m, it_m = _newton_implicit_stage(y, 0.5 * h, y, vdp_f, vdp_j)
            newton_iters += it_m
            if not ok_m:
                h *= 0.5
                rejected += 1
                continue
            y_two, ok_t, it_t = _newton_implicit_stage(y_mid, 0.5 * h, y_mid, vdp_f, vdp_j)
            newton_iters += it_t
            if not ok_t:
                h *= 0.5
                rejected += 1
                continue
            sc = atol + rtol * np.maximum(np.abs(y), np.abs(y_two))
            err = float(math.sqrt(float(np.mean(((y_two - y_full) / sc) ** 2))))
            y_cand = y_two
            exp_p = 0.5

        if err <= 1.0 or h <= 1e-12 * max(1.0, t_end):
            t += h
            y = y_cand
            accepted += 1
            fac = 2.0 if err < 1e-12 else min(2.5, max(0.5, 0.9 * (err ** (-exp_p))))
            h *= fac
        else:
            h *= max(0.2, min(0.5, 0.9 * (err ** (-exp_p))))
            rejected += 1

    reached = abs(t - t_end) <= 1e-8 * max(1.0, t_end)
    sr, _ = _jacobian_stiffness_ratio(vdp_j(y))
    return {
        "ok": True,
        "mode": "stiff_bdf_ode",
        "op": "van_der_pol",
        "method": method,
        "mu": mu,
        "t_end": t_end,
        "t_reached": t,
        "reached_t_end": reached,
        "accepted_steps": accepted,
        "rejected_steps": rejected,
        "total_newton_iterations": newton_iters,
        "y0": y0.tolist(),
        "y_final": y.tolist(),
        "final_jacobian_stiffness_ratio": sr,
        "verified": bool(reached and np.all(np.isfinite(y))),
    }


def solve_stiff_bdf_ode(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        op = "linear" if "A" in params else "robertson"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("robertson", "robertson_kinetics", "chemical_kinetics"):
        return _solve_robertson_ode(params)
    if op in ("linear", "linear_system"):
        return _solve_linear_stiff_ode(params)
    if op in ("van_der_pol", "vdp"):
        return _solve_van_der_pol_ode(params)
    return _fail(
        f"Unknown stiff_bdf_ode op '{op}'; expected one of: robertson, linear, van_der_pol"
    )


# ===========================================================================
# DOMAIN 4: Exact Milstein/Euler-Maruyama SDE + Analytic Fokker-Planck Check
# ===========================================================================
def _solve_ou_sde(params: dict[str, Any]) -> dict[str, Any]:
    """Ornstein-Uhlenbeck SDE `dX = theta*(mu - X)dt + sigma dW` + Fokker-Planck check."""
    theta = _as_float(_pick(params, "theta", default=1.5), "theta", strictly_positive=True, max_val=1e4)
    mu = _as_float(_pick(params, "mu", default=2.0), "mu", min_val=-1e6, max_val=1e6)
    sigma = _as_float(_pick(params, "sigma", default=0.8), "sigma", strictly_positive=True, max_val=1e4)
    x0 = _as_float(_pick(params, "x0", "X0", default=0.0), "x0", min_val=-1e6, max_val=1e6)
    t_end = _as_float(_pick(params, "t_end", "T", default=8.0), "t_end", strictly_positive=True, max_val=1e4)
    steps = _as_int(_pick(params, "steps", "n_steps", default=800), "steps", min_val=1, max_val=MAX_STEPS)
    paths = _as_int(_pick(params, "paths", "n_paths", default=2048), "paths", min_val=2, max_val=MAX_PATHS)
    seed = _as_int(_pick(params, "seed", default=12345), "seed", min_val=0, max_val=2**31 - 1)
    scheme = _as_str(params.get("scheme"), "scheme", default="milstein").lower()
    if scheme not in ("euler_maruyama", "milstein", "exact"):
        raise ValueError(f"Unknown OU SDE scheme '{scheme}'; expected euler_maruyama, milstein, or exact")

    dt = t_end / steps
    if scheme in ("euler_maruyama", "milstein") and theta * dt >= 1.5:
        raise ValueError(
            f"Unstable OU explicit step size: theta*dt = {theta * dt:.4f} >= 1.5 "
            "(increase steps or reduce theta*T)"
        )

    rng = np.random.default_rng(seed)
    x = np.full(paths, x0, dtype=np.float64)
    sqrt_dt = math.sqrt(dt)

    if scheme in ("euler_maruyama", "milstein"):
        # Additive noise => sigma'(X) = 0 so Milstein correction is identically 0
        for _ in range(steps):
            dw = sqrt_dt * rng.standard_normal(paths)
            x += theta * (mu - x) * dt + sigma * dw
    else:
        exp_decay = math.exp(-theta * dt)
        step_std = sigma * math.sqrt((1.0 - math.exp(-2.0 * theta * dt)) / (2.0 * theta))
        for _ in range(steps):
            x = mu + (x - mu) * exp_decay + step_std * rng.standard_normal(paths)

    emp_mean = float(np.mean(x))
    emp_var = float(np.var(x, ddof=1))
    emp_std = math.sqrt(max(0.0, emp_var))

    # Exact analytical Fokker-Planck transient and stationary moments
    exact_mean_t = mu + (x0 - mu) * math.exp(-theta * t_end)
    stat_var = (sigma * sigma) / (2.0 * theta)
    exact_var_t = stat_var * (1.0 - math.exp(-2.0 * theta * t_end))

    # Exact discrete Euler-Maruyama variance for honest discretization accounting
    a_em = 1.0 - theta * dt
    denom_em = 1.0 - a_em * a_em
    discrete_em_var_t = (sigma * sigma * dt / denom_em) * (1.0 - (a_em ** (2 * steps))) if abs(denom_em) > 1e-14 else exact_var_t

    # Exact stationary Fokker-Planck PDE residual check:
    # -d/dx[theta*(mu - x)*p_inf(x)] + 0.5*sigma^2 * d^2/dx^2[p_inf(x)] == 0
    stat_std = math.sqrt(stat_var)
    grid_x = np.linspace(mu - 3.0 * stat_std, mu + 3.0 * stat_std, 17)
    z = (grid_x - mu) / stat_std
    p_inf = np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * stat_std)
    dp_dx = -(z / stat_std) * p_inf
    d2p_dx2 = ((z * z - 1.0) / stat_var) * p_inf
    drift_term = -(-theta * p_inf + theta * (mu - grid_x) * dp_dx)
    diff_term = 0.5 * (sigma * sigma) * d2p_dx2
    fp_pde_residual = float(np.max(np.abs(drift_term + diff_term)))

    se_mean = math.sqrt(max(1e-30, exact_var_t / paths))
    se_var = exact_var_t * math.sqrt(2.0 / max(1, paths - 1))
    mean_z_score = abs(emp_mean - exact_mean_t) / se_mean
    var_z_score = abs(emp_var - exact_var_t) / max(1e-30, se_var)
    stat_mean_err = abs(emp_mean - mu)
    stat_var_rel_err = abs(emp_var - stat_var) / stat_var

    # Verification combines Monte Carlo 4.5-sigma bound + O(dt) discretization margin
    discretization_var_bias = abs(discrete_em_var_t - exact_var_t) if scheme != "exact" else 0.0
    mean_ok = abs(emp_mean - exact_mean_t) <= 4.5 * se_mean + abs(x0 - mu) * theta * dt
    var_ok = abs(emp_var - exact_var_t) <= 4.5 * se_var + 1.5 * discretization_var_bias + 1e-12

    return {
        "ok": True,
        "mode": "stochastic_sde_fokker_planck",
        "op": "ornstein_uhlenbeck",
        "scheme": scheme,
        "theta": theta,
        "mu": mu,
        "sigma": sigma,
        "x0": x0,
        "t_end": t_end,
        "steps": steps,
        "dt": dt,
        "paths": paths,
        "seed": seed,
        "empirical_mean": emp_mean,
        "empirical_variance": emp_var,
        "empirical_std": emp_std,
        "exact_fp_mean_T": exact_mean_t,
        "exact_fp_variance_T": exact_var_t,
        "stationary_fp_mean": mu,
        "stationary_fp_variance": stat_var,
        "discrete_em_variance_T": discrete_em_var_t,
        "relaxation_factor_exp_minus_2thetaT": math.exp(-2.0 * theta * t_end),
        "mean_error_vs_exact_T": abs(emp_mean - exact_mean_t),
        "variance_error_vs_exact_T": abs(emp_var - exact_var_t),
        "stationary_mean_error": stat_mean_err,
        "stationary_variance_rel_error": stat_var_rel_err,
        "mean_z_score": mean_z_score,
        "variance_z_score": var_z_score,
        "stationary_fp_pde_residual": fp_pde_residual,
        "verified": bool(mean_ok and var_ok and fp_pde_residual < 1e-12),
    }


def _solve_gbm_sde(params: dict[str, Any]) -> dict[str, Any]:
    """Geometric Brownian Motion `dS = r S dt + sigma S dW` via Milstein / Euler-Maruyama / exact."""
    s0 = _as_float(_pick(params, "S0", "s0", default=100.0), "S0", strictly_positive=True, max_val=1e9)
    r = _as_float(_pick(params, "r", "mu", "drift", default=0.05), "r", min_val=-5.0, max_val=5.0)
    sigma = _as_float(_pick(params, "sigma", default=0.25), "sigma", strictly_positive=True, max_val=5.0)
    t_end = _as_float(_pick(params, "t_end", "T", default=1.0), "t_end", strictly_positive=True, max_val=50.0)
    steps = _as_int(_pick(params, "steps", "n_steps", default=500), "steps", min_val=1, max_val=MAX_STEPS)
    paths = _as_int(_pick(params, "paths", "n_paths", default=2048), "paths", min_val=2, max_val=MAX_PATHS)
    seed = _as_int(_pick(params, "seed", default=12345), "seed", min_val=0, max_val=2**31 - 1)
    scheme = _as_str(params.get("scheme"), "scheme", default="milstein").lower()
    if scheme not in ("milstein", "euler_maruyama", "exact"):
        raise ValueError(f"Unknown GBM SDE scheme '{scheme}'; expected milstein, euler_maruyama, or exact")

    dt = t_end / steps
    # Guard against overflow in analytical exp(2*r*T + sigma^2*T)
    if abs(r) * t_end + sigma * sigma * t_end > 40.0:
        raise ValueError("GBM parameters (|r|*T + sigma^2*T > 40) exceed safe finite-moment regime")

    rng = np.random.default_rng(seed)
    sqrt_dt = math.sqrt(dt)
    s_cur = np.full(paths, s0, dtype=np.float64)
    w_total = np.zeros(paths, dtype=np.float64)
    half_sigma2 = 0.5 * sigma * sigma
    drift_ito = r - half_sigma2

    for _ in range(steps):
        dw = sqrt_dt * rng.standard_normal(paths)
        w_total += dw
        if scheme == "milstein":
            s_cur = s_cur * (1.0 + r * dt + sigma * dw + half_sigma2 * (dw * dw - dt))
        elif scheme == "euler_maruyama":
            s_cur = s_cur * (1.0 + r * dt + sigma * dw)
        else:
            s_cur = s_cur * np.exp(drift_ito * dt + sigma * dw)

    if not np.all(np.isfinite(s_cur)):
        raise ValueError("GBM integration produced non-finite values (reduce dt or sigma)")

    # Exact pathwise terminal stock value along the SAME Brownian paths W_T
    s_exact_paths = s0 * np.exp(drift_ito * t_end + sigma * w_total)
    strong_rmse = float(math.sqrt(float(np.mean((s_cur - s_exact_paths) ** 2))))
    strong_rel_rmse = strong_rmse / (s0 * math.exp(r * t_end))

    emp_mean = float(np.mean(s_cur))
    emp_var = float(np.var(s_cur, ddof=1))
    discounted_emp_mean = emp_mean * math.exp(-r * t_end)

    exact_mean = s0 * math.exp(r * t_end)
    exact_var = (s0 * s0) * math.exp(2.0 * r * t_end) * math.expm1(sigma * sigma * t_end)
    exact_log_mean = math.log(s0) + drift_ito * t_end
    exact_log_var = sigma * sigma * t_end

    pos_mask = s_cur > 0.0
    positive_fraction = float(np.mean(pos_mask))
    if np.all(pos_mask):
        log_s = np.log(s_cur)
        emp_log_mean: float | None = float(np.mean(log_s))
        emp_log_var: float | None = float(np.var(log_s, ddof=1))
        log_mean_err: float | None = abs(emp_log_mean - exact_log_mean)
        log_var_err: float | None = abs(emp_log_var - exact_log_var)
    else:
        emp_log_mean = None
        emp_log_var = None
        log_mean_err = None
        log_var_err = None

    se_mean = math.sqrt(max(1e-30, exact_var / paths))
    se_log_mean = math.sqrt(max(1e-30, exact_log_var / paths))
    martingale_rel_err = abs(discounted_emp_mean - s0) / s0

    mean_ok = abs(emp_mean - exact_mean) <= 4.5 * se_mean + 0.02 * exact_mean * (sigma * sigma * dt)
    log_ok = (
        emp_log_mean is not None
        and log_mean_err is not None
        and log_mean_err <= 4.5 * se_log_mean + 2.0 * sigma * sigma * dt
    )

    return {
        "ok": True,
        "mode": "stochastic_sde_fokker_planck",
        "op": "geometric_brownian_motion",
        "scheme": scheme,
        "S0": s0,
        "r": r,
        "sigma": sigma,
        "t_end": t_end,
        "steps": steps,
        "dt": dt,
        "paths": paths,
        "seed": seed,
        "empirical_mean": emp_mean,
        "exact_martingale_mean": exact_mean,
        "discounted_empirical_mean": discounted_emp_mean,
        "martingale_rel_error": martingale_rel_err,
        "empirical_variance": emp_var,
        "exact_variance": exact_var,
        "empirical_log_mean": emp_log_mean,
        "exact_log_mean": exact_log_mean,
        "log_mean_error": log_mean_err,
        "empirical_log_variance": emp_log_var,
        "exact_log_variance": exact_log_var,
        "log_variance_error": log_var_err,
        "positive_path_fraction": positive_fraction,
        "strong_rmse_vs_exact_paths": strong_rmse,
        "strong_rel_rmse_vs_exact_paths": strong_rel_rmse,
        "verified": bool(mean_ok and log_ok and positive_fraction == 1.0),
    }


def solve_stochastic_sde_fokker_planck(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        op = "geometric_brownian_motion" if any(k in params for k in ("S0", "s0", "r")) else "ornstein_uhlenbeck"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("ornstein_uhlenbeck", "ou"):
        return _solve_ou_sde(params)
    if op in ("geometric_brownian_motion", "gbm"):
        return _solve_gbm_sde(params)
    return _fail(
        f"Unknown stochastic_sde_fokker_planck op '{op}'; expected one of: "
        "ornstein_uhlenbeck, geometric_brownian_motion"
    )


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_biophysical_neural_and_pde_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "hodgkin_huxley_ti":
            return _finalize_result(solve_hodgkin_huxley_ti(params))
        if m == "spectral_2d_pde":
            return _finalize_result(solve_spectral_2d_pde(params))
        if m == "stiff_bdf_ode":
            return _finalize_result(solve_stiff_bdf_ode(params))
        if m == "stochastic_sde_fokker_planck":
            return _finalize_result(solve_stochastic_sde_fokker_planck(params))
        return _fail(
            f"Unknown biophysical_neural_and_pde_solver_oracle mode '{m}'; expected one of: "
            "hodgkin_huxley_ti, spectral_2d_pde, stiff_bdf_ode, stochastic_sde_fokker_planck"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_biophysical_neural_and_pde_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_biophysical_neural_and_pde_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Auto-discovery aliases matching module stem (`biophysical_neural_and_pde_solver_oracle`) for lab fuzzer/catalog
run_biophysical_neural_and_pde_solver_oracle = run_biophysical_neural_and_pde_oracle
tool_biophysical_neural_and_pde_solver_oracle = tool_biophysical_neural_and_pde_oracle
run_tool = run_biophysical_neural_and_pde_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 oracle domains."""
    hh_dc = tool_biophysical_neural_and_pde_oracle(
        "hodgkin_huxley_ti",
        {"op": "hh_dc", "I_dc": 10.0, "dt_ms": 0.025, "steps": 4000},
    )
    hh_rest = tool_biophysical_neural_and_pde_oracle(
        "hodgkin_huxley_ti",
        {"op": "hh_dc", "I_dc": 0.0, "dt_ms": 0.025, "steps": 2000},
    )
    hh_ti = tool_biophysical_neural_and_pde_oracle(
        "hodgkin_huxley_ti",
        {"op": "hh_ti", "f1_Hz": 1000.0, "f2_Hz": 1020.0, "A1": 70.0, "A2": 70.0, "dt_ms": 0.025, "steps": 5000},
    )
    ghk = tool_biophysical_neural_and_pde_oracle("hodgkin_huxley_ti", {"op": "ghk", "T_K": 310.15})

    poisson = tool_biophysical_neural_and_pde_oracle(
        "spectral_2d_pde",
        {"op": "poisson", "N": 64, "kx_mode": 2, "ky_mode": 3, "amplitude": 1.0},
    )
    heat = tool_biophysical_neural_and_pde_oracle(
        "spectral_2d_pde",
        {"op": "heat", "N": 64, "D": 0.1, "t_end": 1.0, "kx_mode": 2, "ky_mode": 1, "c0": 1.5},
    )
    gray_scott = tool_biophysical_neural_and_pde_oracle(
        "spectral_2d_pde",
        {"op": "gray_scott", "N": 64, "steps": 300, "seed": 42},
    )

    robertson = tool_biophysical_neural_and_pde_oracle(
        "stiff_bdf_ode",
        {"op": "robertson", "method": "tr_bdf2", "t_end": 40.0, "steps": 2000},
    )
    linear_stiff = tool_biophysical_neural_and_pde_oracle(
        "stiff_bdf_ode",
        {"op": "linear", "method": "tr_bdf2", "A": [[-1000.0, 1.0], [0.0, -1.0]], "y0": [1.0, 1.0], "t_end": 1.0, "steps": 200},
    )

    ou = tool_biophysical_neural_and_pde_oracle(
        "stochastic_sde_fokker_planck",
        {"op": "ornstein_uhlenbeck", "theta": 1.5, "mu": 2.0, "sigma": 0.8, "x0": 0.0, "t_end": 8.0, "steps": 800, "paths": 2048, "seed": 42},
    )
    gbm = tool_biophysical_neural_and_pde_oracle(
        "stochastic_sde_fokker_planck",
        {"op": "geometric_brownian_motion", "scheme": "milstein", "S0": 100.0, "r": 0.05, "sigma": 0.25, "t_end": 1.0, "steps": 500, "paths": 2048, "seed": 42},
    )

    checks = {
        "hh_dc_spiking": bool(hh_dc.get("ok") and hh_dc.get("spike_count", 0) >= 5 and hh_dc.get("v_peak_mV", -100.0) > 20.0),
        "hh_rest_stable": bool(hh_rest.get("ok") and hh_rest.get("spike_count") == 0 and hh_rest.get("resting_stable")),
        "hh_ti_envelope": bool(hh_ti.get("ok") and hh_ti.get("beat_frequency_Hz") == 20.0 and hh_ti.get("spike_count", 0) >= 3),
        "ghk_physiological": bool(ghk.get("ok") and -75.0 <= ghk.get("V_m_mV", 0.0) <= -65.0 and ghk.get("verified")),
        "poisson_machine_precision": bool(poisson.get("ok") and poisson.get("analytical_linf_error", 1.0) < 1e-12),
        "heat_mass_and_decay": bool(heat.get("ok") and heat.get("analytical_linf_error", 1.0) < 1e-12 and heat.get("mass_conservation_error", 1.0) < 1e-12),
        "gray_scott_pattern": bool(gray_scott.get("ok") and gray_scott.get("concentrations_bounded") and gray_scott.get("pattern_formed")),
        "robertson_mass_and_positivity": bool(robertson.get("ok") and robertson.get("mass_conservation_error", 1.0) < 1e-10 and robertson.get("positivity_preserved")),
        "linear_stiff_verified": bool(linear_stiff.get("ok") and linear_stiff.get("verified")),
        "ou_fokker_planck": bool(ou.get("ok") and ou.get("verified")),
        "gbm_milstein_martingale": bool(gbm.get("ok") and gbm.get("verified")),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "biophysical_neural_and_pde_solver_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "hh_dc_spikes": hh_dc.get("spike_count"),
                "hh_dc_v_peak_mV": hh_dc.get("v_peak_mV"),
                "hh_dc_firing_rate_Hz": hh_dc.get("firing_rate_Hz"),
                "hh_ti_spikes": hh_ti.get("spike_count"),
                "hh_ti_beat_frequency_Hz": hh_ti.get("beat_frequency_Hz"),
                "ghk_V_m_mV": ghk.get("V_m_mV"),
                "poisson_analytical_linf_error": poisson.get("analytical_linf_error"),
                "heat_mass_conservation_error": heat.get("mass_conservation_error"),
                "gray_scott_v_std": gray_scott.get("v_std"),
                "robertson_y_final": robertson.get("y_final"),
                "robertson_mass_conservation_error": robertson.get("mass_conservation_error"),
                "ou_empirical_variance": ou.get("empirical_variance"),
                "ou_stationary_fp_variance": ou.get("stationary_fp_variance"),
                "gbm_martingale_rel_error": gbm.get("martingale_rel_error"),
                "gbm_strong_rel_rmse": gbm.get("strong_rel_rmse_vs_exact_paths"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biophysical_neural_and_pde_solver_oracle",
        description="Tool #40: Biophysical Neural Dynamics, Spectral 2D PDE, Stiff ODE & Stochastic SDE Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 domains.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(BIOPHYSICAL_PDE_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #40 Biophysical Neural & PDE Oracle DEMO] "
                f"HH_DC={s['hh_dc_spikes']}sp ({s['hh_dc_v_peak_mV']:.1f}mV) | "
                f"HH_TI={s['hh_ti_spikes']}sp (beat={s['hh_ti_beat_frequency_Hz']:.0f}Hz) | "
                f"GHK={s['ghk_V_m_mV']:.2f}mV | "
                f"PoissonErr={s['poisson_analytical_linf_error']:.2e} | "
                f"HeatMassErr={s['heat_mass_conservation_error']:.2e} | "
                f"GS_vstd={s['gray_scott_v_std']:.4f} | "
                f"RobMassErr={s['robertson_mass_conservation_error']:.2e} | "
                f"OU_var={s['ou_empirical_variance']:.4f}/{s['ou_stationary_fp_variance']:.4f} | "
                f"GBM_martErr={s['gbm_martingale_rel_error']:.4f} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_biophysical_neural_and_pde_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
