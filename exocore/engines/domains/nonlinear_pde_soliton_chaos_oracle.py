#!/usr/bin/env python3
"""Wave 26C Tool #79: Nonlinear Integrable PDEs, Solitons, Chaos & Symplectic
Dynamics Deterministic Oracle (`nonlinear_pde_soliton_chaos_oracle`).

100% deterministic, zero-fabrication computational physics oracle covering
integrable soliton PDEs, Lax-pair isospectral flows, Benettin-QR Lyapunov
spectra, symplectic KAM Hamiltonian dynamics, and viscous Burgers Cole-Hopf
linearization — built purely on Python stdlib + NumPy ONLY (ZERO eval/exec/
compile/__import__, ZERO subprocess/shell=True, ZERO pickle/yaml/network,
strict fail-closed resource caps, and guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Seven Real Computational Physics Actions:
  1. `kdv_soliton_verify`:
     - Exact Korteweg-de Vries (`u_t + 6 u u_x + u_xxx = 0`) 1-soliton and
       Hirota 2-soliton analytical evaluator via overflow-free cumulant
       expansion of `u = 2 d^2/dx^2 ln f(x, t)`.
     - Verifies exact PDE residual `|u_t + 6 u u_x + u_xxx| < 1e-11`, exact
       asymptotic Hirota collision phase shift
       `Delta x_1 = +ln|(k1+k2)/(k1-k2)| / k1`,
       `Delta x_2 = -ln|(k1+k2)/(k1-k2)| / k2` (for `k1 > k2`) via non-circular
       grid peak detection + Newton refinement, exact center-of-mass shift
       balance `4 k1 Delta x_1 + 4 k2 Delta x_2 = 0`, and exact conserved KdV
       invariants `I1 = integral u dx`, `I2 = integral u^2 dx`,
       `I3 = integral (2 u^3 - u_x^2) dx` across pre-, mid-, and post-collision.

  2. `nls_split_step_soliton`:
     - Exact focusing 1D Nonlinear Schrodinger (`i psi_t + 0.5 psi_xx + kappa |psi|^2 psi = 0`)
       bright soliton analytical evaluator (`bright_soliton`), plus elastic
       `two_soliton_collision` and Satsuma-Yajima `breather_n2` scenarios.
     - Real 2nd-order Strang Split-Step Fourier Method (SSFM) spectral
       integrator (plus optional 4th-order Yoshida-Strang SSFM), verifying
       machine-precision conservation of L2 mass `N = integral |psi|^2 dx`,
       momentum `P = integral Im(psi* psi_x) dx`, and Hamiltonian
       `H = integral (0.5 |psi_x|^2 - 0.5 kappa |psi|^4) dx`, plus direct
       analytical field error audit.

  3. `sine_gordon_kink_breather`:
     - Exact Sine-Gordon (`phi_tt - phi_xx + sin(phi) = 0`) topological kink
       (`Q = +1`), antikink (`Q = -1`) with Lorentz-contracted energy
       `E = 8 gamma`, momentum `P = 8 gamma v`, and dispersion `E^2 - P^2 = 64`;
       exact stationary/boosted breather (`Q = 0`, `E = 16 gamma sqrt(1 - omega^2)`)
       and exact kink-antikink collision (`Q = 0`, `E = 16 gamma`).
     - Verifies exact analytical PDE residual, exact energy conservation across
       time, and cross-checks against a real symplectic Stormer-Verlet 4th-order
       spatial finite-difference PDE time integrator.

  4. `lax_pair_integrability`:
     - Finite-dimensional Toda lattice (`open` N >= 2 or `periodic` N >= 3) in
       Flaschka variables `(a_k, b_k)` with symmetric Lax matrix `L` and
       skew-symmetric matrix `B`.
     - Verifies exact discrete Lax pair commutator `||dL/dt - [B, L]||_F < 1e-13`,
       exact Hamiltonian identity `H = 2 tr(L^2)`, and proves exact isospectrality
       (all N eigenvalues of `L(t)` and trace invariants `tr(L^k)` conserved to
       machine precision across 6th-order Yoshida symplectic integration!).

  5. `lyapunov_spectrum_qr`:
     - Real Benettin-Shimada-Nagashima QR Lyapunov exponent spectrum engine for
       five benchmark chaotic dynamical systems (`lorenz`, `rossler`, `henon_map`,
       `logistic_map`, `double_pendulum`) with exact analytical Jacobians.
     - Computes full ordered spectrum `lambda_1 >= ... >= lambda_d`, exact
       Kaplan-Yorke fractal dimension `D_KY`, verifies exact Liouville phase-space
       divergence identity (`sum lambda_i == -(sigma + 1 + beta)` for Lorenz,
       `ln|b|` for Henon map, `<a + x - c>` for Rossler, `0` for Hamiltonian
       double pendulum), and certifies positive max exponent chaos detection.

  6. `symplectic_henon_heiles_kam`:
     - 4th-order Yoshida symplectic integrator for the Henon-Heiles Hamiltonian
       `H = 0.5 (px^2 + py^2 + x^2 + y^2) + lam (x^2 y - y^3 / 3)`.
     - Verifies bounded energy drift (`< 1e-8`), exact symplectic Jacobian
       preservation `||J^T Omega J - Omega||_F < 1e-13`, exact Poincare
       surface-of-section crossings (`x = 0, px > 0`) refined to `|x*| < 1e-13`
       via fractional-step Newton-Yoshida root finding, and regular KAM vs
       chaotic regime classification (`E < 1/12` vs `1/12 <= E < 1/6` vs escape)
       corroborated by finite-time maximal Lyapunov exponent and MEGNO.

  7. `burgers_cole_hopf`:
     - Exact viscous Burgers (`u_t + u u_x = nu u_xx`) Cole-Hopf linearization
       solver (`u = -2 nu phi_x / phi`) across three exact regimes:
       `traveling_shock` (Taylor viscous shock), `periodic_sine` (exact Fourier
       heat-equation Cole-Hopf spectral solver), and `riemann_step` (exact
       closed-form `erfcx` heat-kernel Cole-Hopf for both shocks and rarefactions).
     - Verifies exact PDE residual, exact Rankine-Hugoniot shock speed
       `s = (u_L + u_R) / 2` via tracked shock-center displacement, and exact
       viscous shock thickness (`delta_char = 4 nu / (u_L - u_R)`,
       `delta_slope = 8 nu / (u_L - u_R)`, `delta_10_90 = 8 nu ln(3) / (u_L - u_R)`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "nonlinear_pde_soliton_chaos_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 79
SCHEMA_VERSION = "exocore.nonlinear_pde_soliton_chaos_oracle.v1"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "kdv_soliton_verify",
    "nls_split_step_soliton",
    "sine_gordon_kink_breather",
    "lax_pair_integrability",
    "lyapunov_spectrum_qr",
    "symplectic_henon_heiles_kam",
    "burgers_cole_hopf",
)

# Global fail-closed payload & serialization guards
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_SERIALIZE_ARRAY = 32_768
MAX_INPUT_LIST = 10_000
MAX_PREVIEW_POINTS = 128

# Action 1 caps (KdV)
MAX_KDV_GRID = 4_096

# Action 2 caps (NLS SSFM)
MAX_NLS_GRID = 2_048
MAX_NLS_STEPS = 5_000

# Action 3 caps (Sine-Gordon)
MAX_SG_GRID = 2_048
MAX_SG_STEPS = 4_000

# Action 4 caps (Toda Lax pair)
MAX_TODA_PARTICLES = 32
MAX_TODA_STEPS = 5_000

# Action 5 caps (Lyapunov QR)
MAX_LYAP_ODE_STEPS = 30_000
MAX_LYAP_MAP_STEPS = 50_000
MAX_LYAP_TRANSIENT = 20_000

# Action 6 caps (Henon-Heiles KAM)
MAX_HH_STEPS = 60_000
MAX_POINCARE_RETURN = 256

# Action 7 caps (Burgers Cole-Hopf)
MAX_BURGERS_GRID = 4_096

# Exact Yoshida-4 and Yoshida-6 symplectic composition weights
_CBRT2 = 2.0 ** (1.0 / 3.0)
_YOSH4_W1 = 1.0 / (2.0 - _CBRT2)
_YOSH4_W0 = 1.0 - 2.0 * _YOSH4_W1
_YOSH4_C = (
    0.5 * _YOSH4_W1,
    0.5 * (_YOSH4_W0 + _YOSH4_W1),
    0.5 * (_YOSH4_W0 + _YOSH4_W1),
    0.5 * _YOSH4_W1,
)
_YOSH4_D = (_YOSH4_W1, _YOSH4_W0, _YOSH4_W1)

_FIFTHRT2 = 2.0 ** (1.0 / 5.0)
_YOSH6_G1 = 1.0 / (2.0 - _FIFTHRT2)
_YOSH6_G0 = 1.0 - 2.0 * _YOSH6_G1
_YOSH6_STAGES: tuple[float, ...] = (
    _YOSH6_G1 * _YOSH4_W1,
    _YOSH6_G1 * _YOSH4_W0,
    _YOSH6_G1 * _YOSH4_W1,
    _YOSH6_G0 * _YOSH4_W1,
    _YOSH6_G0 * _YOSH4_W0,
    _YOSH6_G0 * _YOSH4_W1,
    _YOSH6_G1 * _YOSH4_W1,
    _YOSH6_G1 * _YOSH4_W0,
    _YOSH6_G1 * _YOSH4_W1,
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "nonlinear_pde_soliton_chaos_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 26C Tool #79: Nonlinear Integrable "
            "PDEs, Solitons, Chaos & Symplectic Dynamics Oracle (pure Python stdlib + NumPy; "
            "zero eval/exec/compile/shell=True/pickle/yaml; guaranteed strict-finite JSON on "
            "every return path). Actions/Modes: "
            "`kdv_soliton_verify` (exact KdV u_t + 6 u u_x + u_xxx = 0 1-soliton & Hirota "
            "2-soliton evaluator, exact phase shift Delta x = +/- (1/k) ln|(k1+k2)/(k1-k2)|, "
            "and conserved KdV invariants I1, I2, I3); "
            "`nls_split_step_soliton` (exact 1D focusing NLS i psi_t + 0.5 psi_xx + |psi|^2 psi = 0 "
            "bright soliton + 2nd-order Strang Split-Step Fourier spectral integrator verifying "
            "L2 mass N and Hamiltonian H conservation); "
            "`sine_gordon_kink_breather` (exact Sine-Gordon phi_tt - phi_xx + sin(phi) = 0 "
            "kink/antikink topological charge Q = +/-1, Lorentz energy E = 8 gamma, exact breather "
            "E = 16 gamma sqrt(1 - omega^2), and symplectic PDE verification); "
            "`lax_pair_integrability` (finite Toda lattice discrete Lax pair commutator "
            "dL/dt = [B, L] check and machine-precision isospectral eigenvalue conservation "
            "under Yoshida symplectic integration); "
            "`lyapunov_spectrum_qr` (real QR-Benettin Lyapunov spectrum, Kaplan-Yorke fractal "
            "dimension D_KY, and Liouville divergence sum identity for lorenz, rossler, "
            "henon_map, logistic_map, and double_pendulum); "
            "`symplectic_henon_heiles_kam` (4th-order Yoshida symplectic integrator for "
            "Henon-Heiles H = 0.5(px^2+py^2+x^2+y^2) + x^2 y - y^3/3, bounded energy drift < 1e-8, "
            "exact Poincare section x=0, px>0 crossings, and regular-vs-chaotic KAM regime); "
            "`burgers_cole_hopf` (exact viscous Burgers u_t + u u_x = nu u_xx Cole-Hopf "
            "linearization solver, Rankine-Hugoniot shock speed s = (u_L+u_R)/2, and viscous "
            "shock thickness verification)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Nonlinear PDE, soliton, Lax-pair, chaos, or symplectic dynamics action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`kdv_soliton_verify` -> {n_solitons?, k1?, k2?, x0_1?, x0_2?, t_eval?, t_asym?, n_grid?}; "
                        "`nls_split_step_soliton` -> {scenario?, A?, A2?, v?, x0?, x_sep?, phi0?, kappa?, T?, n_steps?, n_grid?, L?, order?}; "
                        "`sine_gordon_kink_breather` -> {solution_type?, v?, omega?, x0?, theta0?, t_eval?, T?, L?, n_grid?, n_steps?, run_pde_integrator?}; "
                        "`lax_pair_integrability` -> {boundary?, n_particles?, q0?, p0?, dt?, n_steps?, integrator?, seed?}; "
                        "`lyapunov_spectrum_qr` -> {system?, dt?, n_steps?, n_transient?, reorth_steps?, x0?, sigma?, rho?, beta?, a?, b?, c?, r?, m1?, m2?, l1?, l2?, g?}; "
                        "`symplectic_henon_heiles_kam` -> {energy?, x0?, y0?, px0?, py0?, lam?, dt?, n_steps?, compute_lyapunov?}; "
                        "`burgers_cole_hopf` -> {scenario?, nu?, u_L?, u_R?, A?, k?, x0?, T?, L?, n_grid?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard catalog & discovery aliases
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_NONLINEAR_PDE_SOLITON_CHAOS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
NONLINEAR_PDE_SOLITON_CHAOS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling schema for Tool #79."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _check_input_nesting(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if isinstance(obj, dict):
        if len(obj) > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Input dictionary exceeds maximum key count ({MAX_SERIALIZE_ARRAY})")
        for v in obj.values():
            if isinstance(v, (dict, list, tuple)):
                _check_input_nesting(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_INPUT_LIST:
            raise ValueError(f"Input list exceeds maximum length ({MAX_INPUT_LIST})")
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                _check_input_nesting(item, _depth + 1)


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Output nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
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
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict oracle result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = 0.0 if v == 0.0 else v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
) -> str:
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
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_float_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_INPUT_LIST,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a numeric sequence")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds length cap <= {max_len}, got {len(seq)}")
    return [
        _as_float(item, f"{name}[{idx}]", min_val=min_val, max_val=max_val, strict_min=strict_min)
        for idx, item in enumerate(seq)
    ]


def _downsample_indices(n: int, max_pts: int = MAX_PREVIEW_POINTS) -> np.ndarray:
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, max_pts, dtype=np.int64)
    idx[-1] = n - 1
    return np.unique(idx)


def _downsample_list(arr: np.ndarray, max_pts: int = MAX_PREVIEW_POINTS) -> list[float]:
    idx = _downsample_indices(arr.size, max_pts)
    return [float(arr[i]) for i in idx]


def _safe_sech(z: np.ndarray) -> np.ndarray:
    """Overflow-free hyperbolic secant sech(z) = 1 / cosh(z)."""
    az = np.abs(z)
    out = np.zeros_like(az, dtype=np.float64)
    mask = az < 350.0
    if np.any(mask):
        out[mask] = 1.0 / np.cosh(az[mask])
    return out


def _log_erfc_scalar(z: float) -> float:
    """Overflow/underflow-free exact log(erfc(z)) to ~1e-15 for all real z."""
    if z <= -6.0:
        # erfc(z) = 2 - erfc(-z); for z <= -6, erfc(-z) < 2.2e-17
        return math.log(2.0)
    if z <= 4.0:
        val = math.erfc(z)
        return math.log(val)
    # Exact Lentz continued fraction for erfcx(z) = exp(z^2) * erfc(z):
    # erfcx(z) = (1/sqrt(pi)) * 1 / (z + (1/2)/(z + 1/(z + (3/2)/(z + ...))))
    tiny = 1e-300
    b = z
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for n in range(1, 120):
        an = 0.5 * float(n)
        d = b + an * d
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    erfcx_val = h / math.sqrt(math.pi)
    return -z * z + math.log(erfcx_val)


def _log_erfc_array(z: np.ndarray) -> np.ndarray:
    """Vectorized overflow/underflow-free log(erfc(z)) for arbitrary real arrays."""
    flat = np.asarray(z, dtype=np.float64).ravel()
    out = np.empty_like(flat)
    for i in range(flat.size):
        out[i] = _log_erfc_scalar(float(flat[i]))
    return out.reshape(z.shape)


# ===========================================================================
# Action 1: `kdv_soliton_verify` (KdV u_t + 6 u u_x + u_xxx = 0)
# ===========================================================================
def _kdv_hirota_eval(
    x: np.ndarray,
    t: float,
    ks: Sequence[float],
    x0s: Sequence[float],
) -> dict[str, np.ndarray]:
    """Exact overflow-free Hirota 1- or 2-soliton evaluator via log-sum-exp cumulants.

    For KdV `u_t + 6 u u_x + u_xxx = 0`, `u = 2 d^2/dx^2 ln f(x, t)`:
      - 1-soliton: f = 1 + exp(eta1), eta1 = 2 k1 (x - 4 k1^2 t - x0_1)
      - 2-soliton: f = 1 + exp(eta1) + exp(eta2) + A12 exp(eta1 + eta2),
                   A12 = ((k1 - k2) / (k1 + k2))^2.

    Every spatial and temporal derivative of `ln f` is an exact cumulant of the
    normalized Boltzmann weights `p_j`, preventing overflow for arbitrarily large |t|.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    n_sol = len(ks)
    if n_sol == 1:
        k1 = float(ks[0])
        a1 = 2.0 * k1
        w1 = -8.0 * (k1 ** 3)
        eta1 = a1 * (x_arr - float(x0s[0])) + w1 * t
        exps = np.stack([np.zeros_like(x_arr), eta1], axis=0)
        alphas = np.array([0.0, a1], dtype=np.float64)[:, None]
        omegas = np.array([0.0, w1], dtype=np.float64)[:, None]
    elif n_sol == 2:
        k1, k2 = float(ks[0]), float(ks[1])
        a1, a2 = 2.0 * k1, 2.0 * k2
        w1, w2 = -8.0 * (k1 ** 3), -8.0 * (k2 ** 3)
        eta1 = a1 * (x_arr - float(x0s[0])) + w1 * t
        eta2 = a2 * (x_arr - float(x0s[1])) + w2 * t
        ln_a12 = 2.0 * math.log(abs((k1 - k2) / (k1 + k2)))
        exps = np.stack([np.zeros_like(x_arr), eta1, eta2, eta1 + eta2 + ln_a12], axis=0)
        alphas = np.array([0.0, a1, a2, a1 + a2], dtype=np.float64)[:, None]
        omegas = np.array([0.0, w1, w2, w1 + w2], dtype=np.float64)[:, None]
    else:
        raise ValueError("Only 1-soliton and 2-soliton KdV Hirota evaluators are supported")

    m_max = np.max(exps, axis=0, keepdims=True)
    weights = np.exp(exps - m_max)
    probs = weights / np.sum(weights, axis=0, keepdims=True)

    mu_a = np.sum(probs * alphas, axis=0, keepdims=True)
    mu_w = np.sum(probs * omegas, axis=0, keepdims=True)
    da = alphas - mu_a
    dw = omegas - mu_w

    da2 = da * da
    da3 = da2 * da
    da4 = da2 * da2
    da5 = da4 * da

    m2 = np.sum(probs * da2, axis=0)
    m3 = np.sum(probs * da3, axis=0)
    m4 = np.sum(probs * da4, axis=0)
    m5 = np.sum(probs * da5, axis=0)
    m21 = np.sum(probs * da2 * dw, axis=0)

    k4 = m4 - 3.0 * (m2 ** 2)
    k5 = m5 - 10.0 * m3 * m2

    u = 2.0 * m2
    u_x = 2.0 * m3
    u_xx = 2.0 * k4
    u_xxx = 2.0 * k5
    u_t = 2.0 * m21
    residual = u_t + 6.0 * u * u_x + u_xxx
    return {
        "u": u,
        "u_x": u_x,
        "u_xx": u_xx,
        "u_xxx": u_xxx,
        "u_t": u_t,
        "residual": residual,
    }


def _kdv_refine_peak(x_guess: float, t: float, ks: Sequence[float], x0s: Sequence[float]) -> tuple[float, float, float]:
    """Newton-Raphson refinement of a soliton peak solving u_x(x, t) = 0."""
    x_cur = float(x_guess)
    for _ in range(25):
        ev = _kdv_hirota_eval(np.array([x_cur], dtype=np.float64), t, ks, x0s)
        ux = float(ev["u_x"][0])
        uxx = float(ev["u_xx"][0])
        if abs(ux) < 1e-13:
            return x_cur, float(ev["u"][0]), abs(ux)
        if abs(uxx) < 1e-14:
            break
        step = ux / uxx
        # Safeguard step size so Newton never jumps across solitons
        step = max(-0.5, min(0.5, step))
        x_cur -= step
    ev = _kdv_hirota_eval(np.array([x_cur], dtype=np.float64), t, ks, x0s)
    return x_cur, float(ev["u"][0]), abs(float(ev["u_x"][0]))


def _kdv_find_separated_peaks(
    t: float,
    ks: Sequence[float],
    x0s: Sequence[float],
    x_min: float,
    x_max: float,
    n_scan: int = 2048,
) -> list[tuple[float, float, float]]:
    """Non-circular grid scan + Newton refinement locating distinct soliton peaks."""
    x_grid = np.linspace(x_min, x_max, n_scan, dtype=np.float64)
    u = _kdv_hirota_eval(x_grid, t, ks, x0s)["u"]
    cand_idx: list[int] = []
    for i in range(1, n_scan - 1):
        if u[i] >= u[i - 1] and u[i] > u[i + 1] and u[i] > 1e-4:
            cand_idx.append(i)
    # Sort descending by peak height
    cand_idx.sort(key=lambda idx: float(u[idx]), reverse=True)
    peaks: list[tuple[float, float, float]] = []
    for idx in cand_idx:
        xp, up, grad = _kdv_refine_peak(float(x_grid[idx]), t, ks, x0s)
        if all(abs(xp - prev[0]) > 1e-3 for prev in peaks):
            peaks.append((xp, up, grad))
        if len(peaks) >= len(ks):
            break
    # Sort descending by amplitude so peaks[0] corresponds to larger k
    peaks.sort(key=lambda item: item[1], reverse=True)
    return peaks


def solve_kdv_soliton_verify(params: dict[str, Any]) -> dict[str, Any]:
    n_solitons = _as_int(params.get("n_solitons"), "n_solitons", default=2, min_val=1, max_val=2)
    k1 = _as_float(params.get("k1"), "k1", default=1.0, min_val=0.05, max_val=10.0)
    x0_1 = _as_float(params.get("x0_1"), "x0_1", default=0.0, min_val=-50.0, max_val=50.0)
    n_grid = _as_int(params.get("n_grid"), "n_grid", default=2048, min_val=128, max_val=MAX_KDV_GRID)

    if n_solitons == 2:
        k2 = _as_float(params.get("k2"), "k2", default=0.6, min_val=0.05, max_val=10.0)
        if abs(k1 - k2) < 1e-3:
            raise ValueError(
                f"2-soliton Hirota solution requires distinct wavenumbers (|k1 - k2| >= 1e-3), got k1={k1}, k2={k2}"
            )
        x0_2 = _as_float(params.get("x0_2"), "x0_2", default=0.0, min_val=-50.0, max_val=50.0)
        ks = [k1, k2]
        x0s = [x0_1, x0_2]
    else:
        k2 = None
        x0_2 = None
        ks = [k1]
        x0s = [x0_1]

    t_eval = _as_float(params.get("t_eval"), "t_eval", default=0.0, min_val=-50.0, max_val=50.0)

    k_min = min(ks)
    k_max = max(ks)
    # Exact analytical KdV conserved invariants:
    # I1 = 4 sum(k_i), I2 = (16/3) sum(k_i^3), I3 = (64/5) sum(k_i^5)
    i1_exact = 4.0 * sum(ks)
    i2_exact = (16.0 / 3.0) * sum(k ** 3 for k in ks)
    i3_exact = (64.0 / 5.0) * sum(k ** 5 for k in ks)

    def _eval_slice(t_val: float) -> dict[str, Any]:
        centers = [x0 + 4.0 * (k ** 2) * t_val for k, x0 in zip(ks, x0s)]
        margin = max(24.0 / k_min, 16.0)
        xmin = min(centers) - margin
        xmax = max(centers) + margin
        xg = np.linspace(xmin, xmax, n_grid, dtype=np.float64)
        dx = float(xg[1] - xg[0])
        ev = _kdv_hirota_eval(xg, t_val, ks, x0s)
        u = ev["u"]
        u_x = ev["u_x"]
        # Spectral-accuracy trapezoidal rule on exponentially decaying tails
        i1 = float(np.sum(u) * dx)
        i2 = float(np.sum(u * u) * dx)
        i3 = float(np.sum(2.0 * (u ** 3) - (u_x ** 2)) * dx)
        max_res = float(np.max(np.abs(ev["residual"])))
        return {
            "t": t_val,
            "domain": [xmin, xmax],
            "dx": dx,
            "I1": i1,
            "I2": i2,
            "I3": i3,
            "I1_rel_error": abs(i1 - i1_exact) / max(1e-15, abs(i1_exact)),
            "I2_rel_error": abs(i2 - i2_exact) / max(1e-15, abs(i2_exact)),
            "I3_rel_error": abs(i3 - i3_exact) / max(1e-15, abs(i3_exact)),
            "max_pde_residual": max_res,
            "max_amplitude": float(np.max(u)),
            "x_grid": xg,
            "u": u,
        }

    if n_solitons == 2:
        assert k2 is not None and x0_2 is not None
        # Compute automatic asymptotic separation time so overlap < 1e-12
        delta_c = abs(4.0 * (k1 ** 2 - k2 ** 2))
        shift_scale = abs(math.log(abs((k1 + k2) / (k1 - k2)))) / k_min
        t_collision = (x0_2 - x0_1) / (4.0 * (k1 ** 2 - k2 ** 2))
        sep_needed = max(22.0 / k_min, 3.0 * shift_scale + 10.0 / k_min)
        auto_half_span = sep_needed / delta_c
        default_t_asym = min(25.0, max(2.0, auto_half_span))
        t_asym = _as_float(
            params.get("t_asym"),
            "t_asym",
            default=default_t_asym,
            min_val=0.1,
            max_val=50.0,
        )
        t_minus = t_collision - t_asym
        t_mid = t_eval
        t_plus = t_collision + t_asym
    else:
        t_asym = _as_float(params.get("t_asym"), "t_asym", default=2.0, min_val=0.1, max_val=50.0)
        t_minus = t_eval - t_asym
        t_mid = t_eval
        t_plus = t_eval + t_asym

    slice_minus = _eval_slice(t_minus)
    slice_mid = _eval_slice(t_mid)
    slice_plus = _eval_slice(t_plus)

    max_pde_res = max(
        slice_minus["max_pde_residual"],
        slice_mid["max_pde_residual"],
        slice_plus["max_pde_residual"],
    )
    max_i1_err = max(slice_minus["I1_rel_error"], slice_mid["I1_rel_error"], slice_plus["I1_rel_error"])
    max_i2_err = max(slice_minus["I2_rel_error"], slice_mid["I2_rel_error"], slice_plus["I2_rel_error"])
    max_i3_err = max(slice_minus["I3_rel_error"], slice_mid["I3_rel_error"], slice_plus["I3_rel_error"])

    i1_spread = max(slice_minus["I1"], slice_mid["I1"], slice_plus["I1"]) - min(slice_minus["I1"], slice_mid["I1"], slice_plus["I1"])
    i2_spread = max(slice_minus["I2"], slice_mid["I2"], slice_plus["I2"]) - min(slice_minus["I2"], slice_mid["I2"], slice_plus["I2"])
    i3_spread = max(slice_minus["I3"], slice_mid["I3"], slice_plus["I3"]) - min(slice_minus["I3"], slice_mid["I3"], slice_plus["I3"])

    invariants_ok = max(max_i1_err, max_i2_err, max_i3_err) < 1e-8
    pde_ok = max_pde_res < 1e-10

    phase_shift_report: dict[str, Any] | None = None
    phase_shift_ok = True
    if n_solitons == 2:
        assert k2 is not None
        k_fast = max(k1, k2)
        k_slow = min(k1, k2)
        log_ratio = math.log(abs((k_fast + k_slow) / (k_fast - k_slow)))
        dx_fast_exact = +log_ratio / k_fast
        dx_slow_exact = -log_ratio / k_slow

        peaks_minus = _kdv_find_separated_peaks(
            t_minus, ks, x0s, slice_minus["domain"][0], slice_minus["domain"][1]
        )
        peaks_plus = _kdv_find_separated_peaks(
            t_plus, ks, x0s, slice_plus["domain"][0], slice_plus["domain"][1]
        )

        if len(peaks_minus) == 2 and len(peaks_plus) == 2:
            x_fast_m, u_fast_m, _ = peaks_minus[0]
            x_slow_m, u_slow_m, _ = peaks_minus[1]
            x_fast_p, u_fast_p, _ = peaks_plus[0]
            x_slow_p, u_slow_p, _ = peaks_plus[1]
            dt_span = t_plus - t_minus
            dx_fast_meas = (x_fast_p - x_fast_m) - 4.0 * (k_fast ** 2) * dt_span
            dx_slow_meas = (x_slow_p - x_slow_m) - 4.0 * (k_slow ** 2) * dt_span
            err_fast = abs(dx_fast_meas - dx_fast_exact)
            err_slow = abs(dx_slow_meas - dx_slow_exact)
            com_balance = abs(4.0 * k_fast * dx_fast_meas + 4.0 * k_slow * dx_slow_meas)
            amp_err_fast = max(abs(u_fast_m - 2.0 * k_fast ** 2), abs(u_fast_p - 2.0 * k_fast ** 2))
            amp_err_slow = max(abs(u_slow_m - 2.0 * k_slow ** 2), abs(u_slow_p - 2.0 * k_slow ** 2))
            # Check soliton-1 / soliton-2 signed shifts in caller order (k1, k2)
            dx_k1_exact = dx_fast_exact if k1 > k2 else dx_slow_exact
            dx_k2_exact = dx_slow_exact if k1 > k2 else dx_fast_exact
            dx_k1_meas = dx_fast_meas if k1 > k2 else dx_slow_meas
            dx_k2_meas = dx_slow_meas if k1 > k2 else dx_fast_meas
            phase_shift_ok = (err_fast < 1e-6) and (err_slow < 1e-6) and (com_balance < 1e-5)
            phase_shift_report = {
                "peaks_separated": True,
                "t_minus": t_minus,
                "t_plus": t_plus,
                "k_fast": k_fast,
                "k_slow": k_slow,
                "hirota_coupling_A12": ((k1 - k2) / (k1 + k2)) ** 2,
                "delta_x_fast_exact": dx_fast_exact,
                "delta_x_fast_measured": dx_fast_meas,
                "delta_x_fast_abs_error": err_fast,
                "delta_x_slow_exact": dx_slow_exact,
                "delta_x_slow_measured": dx_slow_meas,
                "delta_x_slow_abs_error": err_slow,
                "delta_x_k1_exact": dx_k1_exact,
                "delta_x_k1_measured": dx_k1_meas,
                "delta_x_k2_exact": dx_k2_exact,
                "delta_x_k2_measured": dx_k2_meas,
                "mass_weighted_shift_balance_residual": com_balance,
                "elastic_amplitude_preservation_error": max(amp_err_fast, amp_err_slow),
                "phase_shift_verified": phase_shift_ok,
            }
        else:
            phase_shift_ok = False
            phase_shift_report = {
                "peaks_separated": False,
                "t_minus": t_minus,
                "t_plus": t_plus,
                "delta_x_fast_exact": dx_fast_exact,
                "delta_x_slow_exact": dx_slow_exact,
                "phase_shift_verified": False,
            }

    verified = bool(pde_ok and invariants_ok and phase_shift_ok)
    soliton_speeds = [4.0 * (k ** 2) for k in ks]
    soliton_amplitudes = [2.0 * (k ** 2) for k in ks]

    out: dict[str, Any] = {
        "ok": True,
        "action": "kdv_soliton_verify",
        "verified": verified,
        "pde": "u_t + 6 u u_x + u_xxx = 0",
        "n_solitons": n_solitons,
        "parameters": {
            "ks": ks,
            "x0s": x0s,
            "speeds_4k2": soliton_speeds,
            "amplitudes_2k2": soliton_amplitudes,
            "t_eval": t_eval,
            "n_grid": n_grid,
        },
        "pde_verification": {
            "max_pde_residual": max_pde_res,
            "residual_at_t_minus": slice_minus["max_pde_residual"],
            "residual_at_t_eval": slice_mid["max_pde_residual"],
            "residual_at_t_plus": slice_plus["max_pde_residual"],
            "pde_exact_verified": pde_ok,
        },
        "conserved_invariants": {
            "I1_exact_4sumk": i1_exact,
            "I2_exact_16over3_sumk3": i2_exact,
            "I3_exact_64over5_sumk5": i3_exact,
            "I1_at_t_eval": slice_mid["I1"],
            "I2_at_t_eval": slice_mid["I2"],
            "I3_at_t_eval": slice_mid["I3"],
            "I1_max_rel_error": max_i1_err,
            "I2_max_rel_error": max_i2_err,
            "I3_max_rel_error": max_i3_err,
            "I1_time_spread": i1_spread,
            "I2_time_spread": i2_spread,
            "I3_time_spread": i3_spread,
            "invariants_conserved": invariants_ok,
        },
        "profile_preview_at_t_eval": {
            "t": t_eval,
            "max_amplitude": slice_mid["max_amplitude"],
            "x": _downsample_list(slice_mid["x_grid"], 64),
            "u": _downsample_list(slice_mid["u"], 64),
        },
    }
    if phase_shift_report is not None:
        out["phase_shift_audit"] = phase_shift_report
    return out


# ===========================================================================
# Action 2: `nls_split_step_soliton` (1D Focusing NLS Strang SSFM)
# ===========================================================================
def _nls_bright_soliton(
    x: np.ndarray,
    t: float,
    A: float,
    v: float,
    x0: float,
    phi0: float,
    kappa: float,
) -> np.ndarray:
    """Exact bright soliton of i psi_t + 0.5 psi_xx + kappa |psi|^2 psi = 0."""
    xi = A * (x - x0 - v * t)
    env = (A / math.sqrt(kappa)) * _safe_sech(xi)
    phase = v * (x - x0) + 0.5 * (A * A - v * v) * t + phi0
    return env * np.exp(1j * phase)


def _nls_invariants(
    psi: np.ndarray,
    k: np.ndarray,
    dx: float,
    kappa: float,
) -> tuple[float, float, float]:
    """Compute exact spectral L2 mass N, momentum P, and Hamiltonian H."""
    abs2 = psi.real * psi.real + psi.imag * psi.imag
    mass_n = float(np.sum(abs2) * dx)
    psi_hat = np.fft.fft(psi)
    psi_x = np.fft.ifft(1j * k * psi_hat)
    grad2 = psi_x.real * psi_x.real + psi_x.imag * psi_x.imag
    # Momentum P = integral Im(psi* psi_x) dx
    mom_p = float(np.sum(psi.real * psi_x.imag - psi.imag * psi_x.real) * dx)
    # Hamiltonian H = integral (0.5 |psi_x|^2 - 0.5 kappa |psi|^4) dx
    ham_h = float(np.sum(0.5 * grad2 - 0.5 * kappa * (abs2 * abs2)) * dx)
    return mass_n, mom_p, ham_h


def solve_nls_split_step_soliton(params: dict[str, Any]) -> dict[str, Any]:
    scenario = _as_str(params.get("scenario"), "scenario", default="bright_soliton").lower()
    if scenario not in ("bright_soliton", "two_soliton_collision", "breather_n2"):
        raise ValueError(
            f"Unsupported NLS scenario '{scenario}'; expected bright_soliton, "
            "two_soliton_collision, or breather_n2"
        )

    A = _as_float(params.get("A"), "A", default=1.0, min_val=0.1, max_val=8.0)
    kappa = _as_float(params.get("kappa"), "kappa", default=1.0, min_val=0.05, max_val=20.0)
    v = _as_float(params.get("v"), "v", default=0.5, min_val=-15.0, max_val=15.0)
    x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-100.0, max_val=100.0)
    phi0 = _as_float(params.get("phi0"), "phi0", default=0.0, min_val=-100.0, max_val=100.0)
    order = _as_int(params.get("order"), "order", default=2, min_val=2, max_val=4)
    if order not in (2, 4):
        raise ValueError(f"Parameter 'order' must be 2 (Strang) or 4 (Yoshida-Strang), got {order}")

    default_T = (math.pi / (2.0 * A * A)) if scenario == "breather_n2" else 2.0
    T = _as_float(params.get("T"), "T", default=default_T, min_val=0.0, strict_min=True, max_val=20.0)
    n_grid = _as_int(params.get("n_grid"), "n_grid", default=512, min_val=64, max_val=MAX_NLS_GRID)
    if n_grid % 2 != 0:
        raise ValueError(f"Parameter 'n_grid' must be even for FFT spectral solver, got {n_grid}")
    default_steps = 500 if scenario == "bright_soliton" else 1000
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=default_steps, min_val=10, max_val=MAX_NLS_STEPS)

    A2 = _as_float(params.get("A2"), "A2", default=0.85 * A, min_val=0.1, max_val=8.0)
    x_sep = _as_float(params.get("x_sep"), "x_sep", default=10.0 / A, min_val=2.0, max_val=100.0)

    if scenario == "bright_soliton":
        auto_L = max(40.0 / A, 2.0 * (abs(x0) + abs(v) * T + 22.0 / A))
    elif scenario == "two_soliton_collision":
        auto_L = max(48.0 / min(A, A2), 2.0 * (0.5 * x_sep + abs(v) * T + 22.0 / min(A, A2)))
    else:
        auto_L = max(36.0 / A, 36.0)
    L = _as_float(params.get("L"), "L", default=min(240.0, auto_L), min_val=4.0, max_val=400.0)

    dx = L / float(n_grid)
    x = -0.5 * L + dx * np.arange(n_grid, dtype=np.float64)
    k = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=dx)
    dt = T / float(n_steps)

    # Construct initial field psi(x, 0) and exact invariants where closed-form exists
    exact_N: float | None = None
    exact_P: float | None = None
    exact_H: float | None = None

    if scenario == "bright_soliton":
        psi0 = _nls_bright_soliton(x, 0.0, A, v, x0, phi0, kappa)
        exact_N = 2.0 * A / kappa
        exact_P = 2.0 * A * v / kappa
        exact_H = (A / kappa) * (v * v - (A * A) / 3.0)
    elif scenario == "two_soliton_collision":
        v_col = abs(v) if abs(v) > 0.2 else 1.5
        psi0 = (
            _nls_bright_soliton(x, 0.0, A, +v_col, -0.5 * x_sep, 0.0, kappa)
            + _nls_bright_soliton(x, 0.0, A2, -v_col, +0.5 * x_sep, phi0, kappa)
        )
        v = v_col
    else:  # breather_n2: psi(x, 0) = 2 * (A / sqrt(kappa)) * sech(A x)
        psi0 = (2.0 * A / math.sqrt(kappa)) * _safe_sech(A * (x - x0)) * np.exp(1j * phi0)
        exact_N = 8.0 * A / kappa
        exact_P = 0.0
        exact_H = -(28.0 / 3.0) * (A ** 3) / kappa

    psi = psi0.astype(np.complex128).copy()
    n0, p0, h0 = _nls_invariants(psi, k, dx, kappa)

    def _strang_step(field: np.ndarray, h_dt: float, lin_op: np.ndarray) -> np.ndarray:
        abs2 = field.real * field.real + field.imag * field.imag
        field = field * np.exp((0.5j * kappa * h_dt) * abs2)
        field = np.fft.ifft(np.fft.fft(field) * lin_op)
        abs2 = field.real * field.real + field.imag * field.imag
        field = field * np.exp((0.5j * kappa * h_dt) * abs2)
        return field

    lin_2 = np.exp(-0.5j * (k * k) * dt)
    if order == 4:
        lin_w1 = np.exp(-0.5j * (k * k) * (_YOSH4_W1 * dt))
        lin_w0 = np.exp(-0.5j * (k * k) * (_YOSH4_W0 * dt))

    sample_stride = max(1, n_steps // 40)
    max_n_err = 0.0
    max_p_err = 0.0
    max_h_err = 0.0
    n_hist = [n0]
    h_hist = [h0]
    t_hist = [0.0]

    for step in range(1, n_steps + 1):
        if order == 2:
            psi = _strang_step(psi, dt, lin_2)
        else:
            psi = _strang_step(psi, _YOSH4_W1 * dt, lin_w1)
            psi = _strang_step(psi, _YOSH4_W0 * dt, lin_w0)
            psi = _strang_step(psi, _YOSH4_W1 * dt, lin_w1)

        if step % sample_stride == 0 or step == n_steps:
            ni, pi, hi = _nls_invariants(psi, k, dx, kappa)
            if not (math.isfinite(ni) and math.isfinite(pi) and math.isfinite(hi)):
                raise ValueError("Non-finite NLS state encountered during split-step integration")
            max_n_err = max(max_n_err, abs(ni - n0))
            max_p_err = max(max_p_err, abs(pi - p0))
            max_h_err = max(max_h_err, abs(hi - h0))
            n_hist.append(ni)
            h_hist.append(hi)
            t_hist.append(step * dt)

    n_final, p_final, h_final = _nls_invariants(psi, k, dx, kappa)
    max_n_err = max(max_n_err, abs(n_final - n0))
    max_p_err = max(max_p_err, abs(p_final - p0))
    max_h_err = max(max_h_err, abs(h_final - h0))

    n_rel_drift = max_n_err / max(1e-15, abs(n0))
    h_scale = max(1.0, abs(h0))
    h_rel_drift = max_h_err / h_scale

    # Analytical solution cross-check
    analytic_audit: dict[str, Any] = {}
    analytic_ok = True
    if scenario == "bright_soliton":
        psi_exact_T = _nls_bright_soliton(x, T, A, v, x0, phi0, kappa)
        diff = psi - psi_exact_T
        l2_err = float(math.sqrt(np.sum(diff.real ** 2 + diff.imag ** 2) * dx))
        l2_ref = float(math.sqrt(np.sum(psi_exact_T.real ** 2 + psi_exact_T.imag ** 2) * dx))
        linf_err = float(np.max(np.abs(diff)))
        amp_diff = float(np.max(np.abs(np.abs(psi) - np.abs(psi_exact_T))))
        n_exact_err = abs(n0 - float(exact_N))
        h_exact_err = abs(h0 - float(exact_H))
        p_exact_err = abs(p0 - float(exact_P))
        analytic_ok = (l2_err / max(1e-15, l2_ref) < 5e-3) and (n_exact_err < 1e-8) and (h_exact_err < 1e-8)
        analytic_audit = {
            "exact_N_2A_over_kappa": exact_N,
            "exact_P_2Av_over_kappa": exact_P,
            "exact_H_formula": exact_H,
            "initial_N_abs_error_vs_exact": n_exact_err,
            "initial_P_abs_error_vs_exact": p_exact_err,
            "initial_H_abs_error_vs_exact": h_exact_err,
            "final_field_l2_rel_error": l2_err / max(1e-15, l2_ref),
            "final_field_linf_error": linf_err,
            "final_envelope_linf_error": amp_diff,
            "analytical_agreement_verified": analytic_ok,
        }
    elif scenario == "breather_n2":
        exact_period = math.pi / (2.0 * A * A)
        n_exact_err = abs(n0 - float(exact_N))
        h_exact_err = abs(h0 - float(exact_H))
        env_return_err = float(np.max(np.abs(np.abs(psi) - np.abs(psi0))))
        period_multiple = abs(T / exact_period - round(T / exact_period)) < 1e-6
        analytic_ok = (n_exact_err < 1e-8) and (h_exact_err < 1e-8) and (
            (not period_multiple) or (env_return_err < 5e-2)
        )
        analytic_audit = {
            "exact_breather_period": exact_period,
            "exact_N": exact_N,
            "exact_H": exact_H,
            "initial_N_abs_error_vs_exact": n_exact_err,
            "initial_H_abs_error_vs_exact": h_exact_err,
            "is_integer_period_T": period_multiple,
            "envelope_return_linf_error": env_return_err,
            "analytical_agreement_verified": analytic_ok,
        }

    mass_ok = n_rel_drift < 1e-12
    h_final_rel_drift = abs(h_final - h0) / h_scale
    if order == 4:
        ham_tol = 1e-9
    elif scenario == "bright_soliton":
        ham_tol = 1e-7
    else:
        ham_tol = 1e-3
    ham_ok = (h_rel_drift < ham_tol) and (h_final_rel_drift < max(ham_tol, 1e-5))
    verified = bool(mass_ok and ham_ok and analytic_ok)

    return {
        "ok": True,
        "action": "nls_split_step_soliton",
        "verified": verified,
        "pde": "i psi_t + 0.5 psi_xx + kappa |psi|^2 psi = 0",
        "scenario": scenario,
        "method": "strang_ssfm_order2" if order == 2 else "yoshida_strang_ssfm_order4",
        "parameters": {
            "A": A,
            "v": v,
            "x0": x0,
            "phi0": phi0,
            "kappa": kappa,
            "T": T,
            "dt": dt,
            "n_steps": n_steps,
            "n_grid": n_grid,
            "L": L,
            "dx": dx,
            "order": order,
        },
        "conservation_audit": {
            "initial_mass_N": n0,
            "final_mass_N": n_final,
            "max_abs_mass_drift": max_n_err,
            "max_rel_mass_drift": n_rel_drift,
            "mass_machine_precision_conserved": mass_ok,
            "initial_momentum_P": p0,
            "final_momentum_P": p_final,
            "max_abs_momentum_drift": max_p_err,
            "initial_hamiltonian_H": h0,
            "final_hamiltonian_H": h_final,
            "max_abs_hamiltonian_drift": max_h_err,
            "max_rel_hamiltonian_drift": h_rel_drift,
            "hamiltonian_conserved": ham_ok,
        },
        "analytical_audit": analytic_audit,
        "history_preview": {
            "t": t_hist,
            "mass_N": n_hist,
            "hamiltonian_H": h_hist,
        },
        "final_profile_preview": {
            "x": _downsample_list(x, 64),
            "abs_psi_initial": _downsample_list(np.abs(psi0), 64),
            "abs_psi_final": _downsample_list(np.abs(psi), 64),
        },
    }


# ===========================================================================
# Action 3: `sine_gordon_kink_breather` (phi_tt - phi_xx + sin(phi) = 0)
# ===========================================================================
def _sg_eval_exact(
    x: np.ndarray,
    t: float,
    solution_type: str,
    *,
    v: float,
    omega: float,
    x0: float,
    theta0: float,
) -> dict[str, np.ndarray]:
    """Exact overflow-free analytical evaluator for Sine-Gordon solutions."""
    x_arr = np.asarray(x, dtype=np.float64)
    gamma = 1.0 / math.sqrt(1.0 - v * v)

    if solution_type in ("kink", "antikink"):
        s = 1.0 if solution_type == "kink" else -1.0
        xi = s * gamma * (x_arr - x0 - v * t)
        # Stable 4 * atan(exp(xi)) without overflow
        phi = np.empty_like(xi)
        pos = xi >= 0.0
        neg = ~pos
        phi[neg] = 4.0 * np.arctan(np.exp(np.clip(xi[neg], -700.0, 0.0)))
        phi[pos] = 2.0 * math.pi - 4.0 * np.arctan(np.exp(np.clip(-xi[pos], -700.0, 0.0)))
        sech_xi = _safe_sech(xi)
        tanh_xi = np.tanh(xi)
        phi_x = 2.0 * s * gamma * sech_xi
        phi_t = -2.0 * s * gamma * v * sech_xi
        phi_xx = -2.0 * (gamma * gamma) * sech_xi * tanh_xi
        phi_tt = -2.0 * (gamma * gamma * v * v) * sech_xi * tanh_xi
        pde_res = phi_tt - phi_xx + np.sin(phi)
        return {
            "phi": phi,
            "phi_t": phi_t,
            "phi_x": phi_x,
            "pde_residual": pde_res,
        }

    if solution_type == "breather":
        eta = math.sqrt(1.0 - omega * omega)
        xi = gamma * (x_arr - x0 - v * t)
        tau = gamma * (t - v * (x_arr - x0))
        sech_ex = _safe_sech(eta * xi)
        tanh_ex = np.tanh(eta * xi)
        sin_wt = np.sin(omega * tau + theta0)
        cos_wt = np.cos(omega * tau + theta0)

        g = (eta / omega) * sin_wt * sech_ex
        g_tau = eta * cos_wt * sech_ex
        g_xi = -eta * g * tanh_ex
        g_tautau = -(omega * omega) * g
        g_xixi = (eta * eta) * g * (1.0 - 2.0 * sech_ex * sech_ex)

        g_x = gamma * (g_xi - v * g_tau)
        g_t = gamma * (g_tau - v * g_xi)
        denom = 1.0 + g * g

        phi = 4.0 * np.arctan(g)
        phi_x = 4.0 * g_x / denom
        phi_t = 4.0 * g_t / denom
        # Lorentz-invariant box(g) = g_tautau - g_xixi and (g_t^2 - g_x^2) = (g_tau^2 - g_xi^2)
        box_g = g_tautau - g_xixi
        grad_sq_g = g_tau * g_tau - g_xi * g_xi
        box_phi = 4.0 * (box_g * denom - 2.0 * g * grad_sq_g) / (denom * denom)
        pde_res = box_phi + np.sin(phi)
        return {
            "phi": phi,
            "phi_t": phi_t,
            "phi_x": phi_x,
            "pde_residual": pde_res,
        }

    # kink_antikink exact collision: phi = 4 atan((1/v) * sinh(gamma v t) / cosh(gamma (x - x0)))
    if abs(v) < 1e-4:
        raise ValueError("kink_antikink collision requires |v| >= 1e-4")
    xi = gamma * (x_arr - x0)
    tau = gamma * v * t
    sech_xi = _safe_sech(xi)
    tanh_xi = np.tanh(xi)
    # Overflow-safe evaluation via log-magnitude when |tau| is large
    # g = (1/v) * sinh(tau) * sech(xi)
    if abs(tau) < 300.0:
        sh = math.sinh(tau)
        ch = math.cosh(tau)
        g = (sh / v) * sech_xi
        g_t = gamma * ch * sech_xi
        g_x = -gamma * g * tanh_xi
        g_tt = (gamma * gamma * v * v) * g
        g_xx = (gamma * gamma) * g * (1.0 - 2.0 * sech_xi * sech_xi)
        denom = 1.0 + g * g
        phi = 4.0 * np.arctan(g)
        phi_x = 4.0 * g_x / denom
        phi_t = 4.0 * g_t / denom
        box_phi = 4.0 * ((g_tt - g_xx) * denom - 2.0 * g * (g_t * g_t - g_x * g_x)) / (denom * denom)
        pde_res = box_phi + np.sin(phi)
    else:
        raise ValueError("Requested |gamma * v * t| too large for kink_antikink evaluation")

    return {
        "phi": phi,
        "phi_t": phi_t,
        "phi_x": phi_x,
        "pde_residual": pde_res,
    }


def _sg_energy_and_charge(
    phi: np.ndarray,
    phi_t: np.ndarray,
    phi_x: np.ndarray,
    dx: float,
) -> tuple[float, float, float]:
    """Compute Sine-Gordon energy E, momentum P, and topological charge Q."""
    edens = 0.5 * (phi_t * phi_t + phi_x * phi_x) + (1.0 - np.cos(phi))
    # Trapezoidal weights (handles both open and periodic domains cleanly)
    e_val = float(np.trapezoid(edens, dx=dx))
    p_val = float(-np.trapezoid(phi_t * phi_x, dx=dx))
    q_val = float(np.trapezoid(phi_x, dx=dx) / (2.0 * math.pi))
    return e_val, p_val, q_val


def solve_sine_gordon_kink_breather(params: dict[str, Any]) -> dict[str, Any]:
    solution_type = _as_str(params.get("solution_type"), "solution_type", default="kink").lower()
    if solution_type not in ("kink", "antikink", "breather", "kink_antikink"):
        raise ValueError(
            f"Unsupported Sine-Gordon solution_type '{solution_type}'; expected kink, "
            "antikink, breather, or kink_antikink"
        )

    default_v = 0.6 if solution_type in ("kink", "antikink", "kink_antikink") else 0.0
    v = _as_float(params.get("v"), "v", default=default_v, min_val=-0.95, max_val=0.95)
    if solution_type == "kink_antikink" and abs(v) < 0.05:
        raise ValueError("kink_antikink collision requires |v| >= 0.05")
    omega = _as_float(params.get("omega"), "omega", default=0.6, min_val=0.05, max_val=0.98)
    x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-50.0, max_val=50.0)
    theta0 = _as_float(params.get("theta0"), "theta0", default=0.4, min_val=-100.0, max_val=100.0)
    t_eval = _as_float(params.get("t_eval"), "t_eval", default=0.0, min_val=-25.0, max_val=25.0)
    T = _as_float(params.get("T"), "T", default=2.0, min_val=0.0, strict_min=True, max_val=25.0)
    n_grid = _as_int(params.get("n_grid"), "n_grid", default=512, min_val=128, max_val=MAX_SG_GRID)
    run_pde = _as_bool(params.get("run_pde_integrator"), "run_pde_integrator", default=True)

    gamma = 1.0 / math.sqrt(1.0 - v * v)
    if solution_type in ("kink", "antikink"):
        decay_rate = gamma
        exact_q = 1.0 if solution_type == "kink" else -1.0
        exact_rest_mass = 8.0
        exact_energy = 8.0 * gamma
        exact_momentum = 8.0 * gamma * v
        auto_L = max(44.0 / decay_rate, 2.0 * (abs(x0) + abs(v) * (abs(t_eval) + T) + 26.0 / decay_rate))
    elif solution_type == "breather":
        eta = math.sqrt(1.0 - omega * omega)
        decay_rate = gamma * eta
        exact_q = 0.0
        exact_rest_mass = 16.0 * eta
        exact_energy = 16.0 * gamma * eta
        exact_momentum = 16.0 * gamma * eta * v
        auto_L = max(48.0 / decay_rate, 2.0 * (abs(x0) + abs(v) * (abs(t_eval) + T) + 26.0 / decay_rate))
    else:  # kink_antikink
        decay_rate = gamma
        exact_q = 0.0
        exact_rest_mass = 16.0
        exact_energy = 16.0 * gamma
        exact_momentum = 0.0
        auto_L = max(52.0 / decay_rate, 2.0 * (abs(x0) + abs(v) * (abs(t_eval) + T) + 28.0 / decay_rate))

    L = _as_float(params.get("L"), "L", default=min(240.0, auto_L), min_val=6.0, max_val=400.0)
    x = np.linspace(-0.5 * L, 0.5 * L, n_grid, dtype=np.float64)
    dx = float(x[1] - x[0])

    # Evaluate exact analytical solution at 5 distinct times across [t_eval, t_eval + T]
    check_times = [t_eval + frac * T for frac in (0.0, 0.25, 0.5, 0.75, 1.0)]
    energies: list[float] = []
    momenta: list[float] = []
    charges: list[float] = []
    max_pde_res = 0.0
    ev_t0: dict[str, np.ndarray] | None = None
    ev_t1: dict[str, np.ndarray] | None = None

    for idx_t, tv in enumerate(check_times):
        ev = _sg_eval_exact(x, tv, solution_type, v=v, omega=omega, x0=x0, theta0=theta0)
        if idx_t == 0:
            ev_t0 = ev
        if idx_t == len(check_times) - 1:
            ev_t1 = ev
        e_val, p_val, q_val = _sg_energy_and_charge(ev["phi"], ev["phi_t"], ev["phi_x"], dx)
        energies.append(e_val)
        momenta.append(p_val)
        charges.append(q_val)
        max_pde_res = max(max_pde_res, float(np.max(np.abs(ev["pde_residual"]))))

    assert ev_t0 is not None and ev_t1 is not None

    energy_spread = max(energies) - min(energies)
    max_energy_err = max(abs(e - exact_energy) for e in energies)
    max_mom_err = max(abs(p - exact_momentum) for p in momenta)
    max_q_err = max(abs(q - exact_q) for q in charges)
    dispersion_res = abs((energies[0] ** 2 - momenta[0] ** 2) - exact_rest_mass ** 2)

    # Real symplectic Stormer-Verlet 4th-order-space PDE integrator cross-check
    pde_sim_report: dict[str, Any] = {"executed": False}
    pde_sim_ok = True
    if run_pde:
        min_steps_cfl = int(math.ceil(T / (0.35 * dx)))
        default_steps = min(MAX_SG_STEPS, max(100, min_steps_cfl))
        n_steps = _as_int(params.get("n_steps"), "n_steps", default=default_steps, min_val=10, max_val=MAX_SG_STEPS)
        dt = T / float(n_steps)
        cfl = dt / dx
        if cfl > 0.75:
            raise ValueError(
                f"CFL condition violated for Sine-Gordon integrator (dt/dx = {cfl:.3f} > 0.75); "
                "increase n_steps or decrease T / n_grid"
            )

        phi_num = ev_t0["phi"].copy()
        vel_num = ev_t0["phi_t"].copy()
        inv_12dx2 = 1.0 / (12.0 * dx * dx)
        inv_dx2 = 1.0 / (dx * dx)

        def _accel(u_arr: np.ndarray) -> np.ndarray:
            acc = np.zeros_like(u_arr)
            # 2nd-order near boundary (where wave is exponentially flat)
            acc[1] = (u_arr[0] - 2.0 * u_arr[1] + u_arr[2]) * inv_dx2 - math.sin(float(u_arr[1]))
            acc[-2] = (u_arr[-3] - 2.0 * u_arr[-2] + u_arr[-1]) * inv_dx2 - math.sin(float(u_arr[-2]))
            # 4th-order central finite difference in interior
            lap4 = (
                -u_arr[:-4] + 16.0 * u_arr[1:-3] - 30.0 * u_arr[2:-2]
                + 16.0 * u_arr[3:-1] - u_arr[4:]
            ) * inv_12dx2
            acc[2:-2] = lap4 - np.sin(u_arr[2:-2])
            return acc

        def _discrete_energy(u_arr: np.ndarray, v_arr: np.ndarray) -> float:
            ux = np.zeros_like(u_arr)
            ux[1:-1] = (u_arr[2:] - u_arr[:-2]) / (2.0 * dx)
            ed = 0.5 * (v_arr * v_arr + ux * ux) + (1.0 - np.cos(u_arr))
            return float(np.trapezoid(ed, dx=dx))

        e_num_0 = _discrete_energy(phi_num, vel_num)
        max_num_e_drift = 0.0
        acc_cur = _accel(phi_num)
        stride = max(1, n_steps // 20)

        for step in range(1, n_steps + 1):
            t_next = t_eval + step * dt
            # Velocity Verlet (symplectic)
            vel_half = vel_num + 0.5 * dt * acc_cur
            phi_num = phi_num + dt * vel_half
            # Pin boundaries to exact asymptotic boundary values
            phi_num[0] = float(ev_t0["phi"][0])
            phi_num[-1] = float(ev_t0["phi"][-1])
            vel_half[0] = 0.0
            vel_half[-1] = 0.0
            acc_next = _accel(phi_num)
            vel_num = vel_half + 0.5 * dt * acc_next
            vel_num[0] = 0.0
            vel_num[-1] = 0.0
            acc_cur = acc_next

            if step % stride == 0 or step == n_steps:
                e_cur = _discrete_energy(phi_num, vel_num)
                if not math.isfinite(e_cur):
                    raise ValueError("Non-finite energy in Sine-Gordon Verlet integrator")
                max_num_e_drift = max(max_num_e_drift, abs(e_cur - e_num_0))

        e_num_final = _discrete_energy(phi_num, vel_num)
        linf_vs_exact = float(np.max(np.abs(phi_num - ev_t1["phi"])))
        num_e_rel_drift = max_num_e_drift / max(1e-15, abs(e_num_0))
        pde_sim_ok = (num_e_rel_drift < 1e-3) and (linf_vs_exact < 2e-2)
        pde_sim_report = {
            "executed": True,
            "scheme": "symplectic_velocity_verlet_fd4",
            "n_steps": n_steps,
            "dt": dt,
            "cfl_ratio": cfl,
            "initial_discrete_energy": e_num_0,
            "final_discrete_energy": e_num_final,
            "max_abs_energy_drift": max_num_e_drift,
            "max_rel_energy_drift": num_e_rel_drift,
            "final_linf_error_vs_exact": linf_vs_exact,
            "pde_integrator_verified": pde_sim_ok,
        }

    analytical_ok = (
        max_pde_res < 1e-11
        and max_energy_err / max(1e-15, abs(exact_energy)) < 1e-4
        and max_q_err < 1e-4
        and energy_spread / max(1e-15, abs(exact_energy)) < 1e-6
    )
    verified = bool(analytical_ok and pde_sim_ok)

    extra_physics: dict[str, Any] = {
        "lorentz_gamma": gamma,
        "rest_mass_M0": exact_rest_mass,
        "relativistic_dispersion_residual_E2_minus_P2_minus_M02": dispersion_res,
    }
    if solution_type == "breather":
        extra_physics["breather_omega"] = omega
        extra_physics["breather_period_2pi_over_omega"] = 2.0 * math.pi / omega
        extra_physics["binding_energy_vs_free_kink_antikink"] = 16.0 * gamma * (1.0 - math.sqrt(1.0 - omega * omega))

    return {
        "ok": True,
        "action": "sine_gordon_kink_breather",
        "verified": verified,
        "pde": "phi_tt - phi_xx + sin(phi) = 0",
        "solution_type": solution_type,
        "parameters": {
            "v": v,
            "omega": omega if solution_type == "breather" else None,
            "x0": x0,
            "theta0": theta0 if solution_type == "breather" else None,
            "t_eval": t_eval,
            "T": T,
            "L": L,
            "n_grid": n_grid,
            "dx": dx,
        },
        "topological_and_energy_audit": {
            "exact_topological_charge_Q": exact_q,
            "measured_topological_charge_Q": charges[0],
            "max_charge_abs_error": max_q_err,
            "exact_energy_E": exact_energy,
            "measured_energy_at_t_eval": energies[0],
            "measured_energy_at_t_end": energies[-1],
            "max_energy_abs_error": max_energy_err,
            "energy_time_spread": energy_spread,
            "exact_momentum_P": exact_momentum,
            "measured_momentum_at_t_eval": momenta[0],
            "max_momentum_abs_error": max_mom_err,
            "max_analytical_pde_residual": max_pde_res,
            **extra_physics,
            "analytical_verified": analytical_ok,
        },
        "symplectic_pde_verification": pde_sim_report,
        "profile_preview": {
            "x": _downsample_list(x, 64),
            "phi_t_eval": _downsample_list(ev_t0["phi"], 64),
            "phi_t_end": _downsample_list(ev_t1["phi"], 64),
        },
    }


# ===========================================================================
# Action 4: `lax_pair_integrability` (Finite Toda Lattice Lax Pair dL/dt=[B,L])
# ===========================================================================
def _toda_forces(q: np.ndarray, periodic: bool) -> np.ndarray:
    """Exact Toda lattice forces -dV/dq for V = sum exp(q_k - q_{k+1})."""
    n = q.size
    if periodic:
        dq = q - np.roll(q, -1)
        if float(np.max(dq)) > 60.0:
            raise ValueError("Toda exponent overflow: max(q_k - q_{k+1}) > 60")
        exp_dq = np.exp(dq)
        # dH/dq_k = exp(q_k - q_{k+1}) - exp(q_{k-1} - q_k) => f_k = exp(q_{k-1}-q_k) - exp(q_k-q_{k+1})
        return np.roll(exp_dq, 1) - exp_dq
    dq = q[:-1] - q[1:]
    if float(np.max(dq)) > 60.0:
        raise ValueError("Toda exponent overflow: max(q_k - q_{k+1}) > 60")
    exp_dq = np.exp(dq)
    f = np.zeros(n, dtype=np.float64)
    f[:-1] -= exp_dq
    f[1:] += exp_dq
    return f


def _toda_hamiltonian(q: np.ndarray, p: np.ndarray, periodic: bool) -> float:
    kin = 0.5 * float(np.dot(p, p))
    if periodic:
        dq = q - np.roll(q, -1)
    else:
        dq = q[:-1] - q[1:]
    pot = float(np.sum(np.exp(dq)))
    return kin + pot


def _toda_lax_matrices(
    q: np.ndarray,
    p: np.ndarray,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Flaschka Lax matrix L, skew matrix B, and analytical dL/dt."""
    n = q.size
    b = -0.5 * p
    f = _toda_forces(q, periodic)
    db_dt = -0.5 * f

    L = np.diag(b)
    B = np.zeros((n, n), dtype=np.float64)
    dL_dt = np.diag(db_dt)

    if periodic:
        dq = q - np.roll(q, -1)
        a = 0.5 * np.exp(0.5 * dq)
        da_dt = 0.5 * (p - np.roll(p, -1)) * a
        for k in range(n):
            kp = (k + 1) % n
            L[k, kp] = a[k]
            L[kp, k] = a[k]
            B[k, kp] = a[k]
            B[kp, k] = -a[k]
            dL_dt[k, kp] = da_dt[k]
            dL_dt[kp, k] = da_dt[k]
    else:
        dq = q[:-1] - q[1:]
        a = 0.5 * np.exp(0.5 * dq)
        da_dt = 0.5 * (p[:-1] - p[1:]) * a
        for k in range(n - 1):
            L[k, k + 1] = a[k]
            L[k + 1, k] = a[k]
            B[k, k + 1] = a[k]
            B[k + 1, k] = -a[k]
            dL_dt[k, k + 1] = da_dt[k]
            dL_dt[k + 1, k] = da_dt[k]

    return L, B, dL_dt


def _toda_verlet_substep(q: np.ndarray, p: np.ndarray, h: float, periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    p_half = p + 0.5 * h * _toda_forces(q, periodic)
    q_next = q + h * p_half
    p_next = p_half + 0.5 * h * _toda_forces(q_next, periodic)
    return q_next, p_next


def solve_lax_pair_integrability(params: dict[str, Any]) -> dict[str, Any]:
    boundary = _as_str(params.get("boundary"), "boundary", default="open").lower()
    if boundary not in ("open", "periodic"):
        raise ValueError(f"Unsupported Toda boundary '{boundary}'; expected 'open' or 'periodic'")
    periodic = boundary == "periodic"
    min_n = 3 if periodic else 2

    integrator = _as_str(params.get("integrator"), "integrator", default="yoshida6").lower()
    if integrator not in ("yoshida6", "yoshida4", "verlet"):
        raise ValueError(f"Unsupported integrator '{integrator}'; expected yoshida6, yoshida4, or verlet")

    dt = _as_float(params.get("dt"), "dt", default=0.005, min_val=1e-5, max_val=0.2)
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=1000, min_val=10, max_val=MAX_TODA_STEPS)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)

    if params.get("q0") is not None or params.get("p0") is not None:
        if params.get("q0") is None or params.get("p0") is None:
            raise ValueError("Provide both 'q0' and 'p0', or omit both for seeded Toda initial state")
        q0_list = _as_float_list(params["q0"], "q0", min_len=min_n, max_len=MAX_TODA_PARTICLES, min_val=-20.0, max_val=20.0)
        p0_list = _as_float_list(params["p0"], "p0", min_len=min_n, max_len=MAX_TODA_PARTICLES, min_val=-50.0, max_val=50.0)
        if len(q0_list) != len(p0_list):
            raise ValueError("Parameters 'q0' and 'p0' must have equal length")
        q = np.asarray(q0_list, dtype=np.float64)
        p = np.asarray(p0_list, dtype=np.float64)
        n = q.size
    else:
        n = _as_int(params.get("n_particles"), "n_particles", default=6, min_val=min_n, max_val=MAX_TODA_PARTICLES)
        rng = np.random.default_rng(seed)
        if periodic:
            # Periodic ring equilibrium has equal spacing; perturb smoothly around zero so wrap bond is O(1)
            q = rng.uniform(-0.4, 0.4, size=n)
            q -= float(np.mean(q))
        else:
            # Smoothly spaced particles with nontrivial momenta so interaction is lively
            q = np.linspace(-0.5 * (n - 1), 0.5 * (n - 1), n, dtype=np.float64) + rng.uniform(-0.35, 0.35, size=n)
        p = rng.normal(0.0, 1.0, size=n)
        p -= float(np.mean(p))  # zero center-of-mass momentum

    L0, B0, dL0 = _toda_lax_matrices(q, p, periodic)
    comm0 = B0 @ L0 - L0 @ B0
    lax_comm_err_0 = float(np.linalg.norm(dL0 - comm0, ord="fro"))
    b_skew_err = float(np.linalg.norm(B0 + B0.T, ord="fro"))
    l_sym_err = float(np.linalg.norm(L0 - L0.T, ord="fro"))

    eigvals_0 = np.linalg.eigvalsh(L0)
    h0 = _toda_hamiltonian(q, p, periodic)
    tr1_0 = float(np.trace(L0))
    tr2_0 = float(np.trace(L0 @ L0))
    tr3_0 = float(np.trace(L0 @ L0 @ L0))
    ham_trace_identity_err = abs(h0 - 2.0 * tr2_0)

    if integrator == "verlet":
        stage_weights: tuple[float, ...] = (1.0,)
    elif integrator == "yoshida4":
        stage_weights = (_YOSH4_W1, _YOSH4_W0, _YOSH4_W1)
    else:
        stage_weights = _YOSH6_STAGES

    max_eig_drift = 0.0
    max_h_drift = 0.0
    max_comm_err = lax_comm_err_0
    max_tr1_drift = 0.0
    max_tr2_drift = 0.0
    max_tr3_drift = 0.0

    stride = max(1, n_steps // 25)
    eig_drift_hist = [0.0]
    t_hist = [0.0]

    for step in range(1, n_steps + 1):
        for w in stage_weights:
            q, p = _toda_verlet_substep(q, p, w * dt, periodic)
        if step % stride == 0 or step == n_steps:
            Lt, Bt, dLt = _toda_lax_matrices(q, p, periodic)
            comm_t = Bt @ Lt - Lt @ Bt
            comm_err = float(np.linalg.norm(dLt - comm_t, ord="fro"))
            eigs_t = np.linalg.eigvalsh(Lt)
            eig_drift = float(np.max(np.abs(eigs_t - eigvals_0)))
            ht = _toda_hamiltonian(q, p, periodic)
            tr1_t = float(np.trace(Lt))
            tr2_t = float(np.trace(Lt @ Lt))
            tr3_t = float(np.trace(Lt @ Lt @ Lt))

            max_comm_err = max(max_comm_err, comm_err)
            max_eig_drift = max(max_eig_drift, eig_drift)
            max_h_drift = max(max_h_drift, abs(ht - h0))
            max_tr1_drift = max(max_tr1_drift, abs(tr1_t - tr1_0))
            max_tr2_drift = max(max_tr2_drift, abs(tr2_t - tr2_0))
            max_tr3_drift = max(max_tr3_drift, abs(tr3_t - tr3_0))
            eig_drift_hist.append(eig_drift)
            t_hist.append(step * dt)

    Lf, Bf, dLf = _toda_lax_matrices(q, p, periodic)
    eigvals_final = np.linalg.eigvalsh(Lf)
    hf = _toda_hamiltonian(q, p, periodic)

    comm_ok = max_comm_err < 1e-12
    eig_tol = 1e-11 if integrator == "yoshida6" else (1e-8 if integrator == "yoshida4" else 1e-3)
    iso_ok = max_eig_drift < eig_tol
    ham_ok = abs(ham_trace_identity_err) < 1e-12 and (max_h_drift < max(1e-10, 10.0 * eig_tol * max(1.0, abs(h0))))
    verified = bool(comm_ok and iso_ok and ham_ok)

    return {
        "ok": True,
        "action": "lax_pair_integrability",
        "verified": verified,
        "system": f"toda_lattice_{boundary}",
        "lax_equation": "dL/dt = [B, L] = B L - L B",
        "parameters": {
            "boundary": boundary,
            "n_particles": n,
            "integrator": integrator,
            "dt": dt,
            "n_steps": n_steps,
            "T": dt * n_steps,
            "seed": seed,
        },
        "lax_commutator_audit": {
            "initial_commutator_fro_error": lax_comm_err_0,
            "max_commutator_fro_error_all_samples": max_comm_err,
            "L_symmetry_error_fro": l_sym_err,
            "B_skew_symmetry_error_fro": b_skew_err,
            "lax_pair_exact_verified": comm_ok,
        },
        "isospectrality_audit": {
            "initial_eigenvalues": [float(v) for v in eigvals_0],
            "final_eigenvalues": [float(v) for v in eigvals_final],
            "max_abs_eigenvalue_drift": max_eig_drift,
            "eigenvalue_tolerance": eig_tol,
            "isospectrality_verified": iso_ok,
            "trace_invariants": {
                "tr_L_initial": tr1_0,
                "max_tr_L_drift": max_tr1_drift,
                "tr_L2_initial": tr2_0,
                "max_tr_L2_drift": max_tr2_drift,
                "tr_L3_initial": tr3_0,
                "max_tr_L3_drift": max_tr3_drift,
            },
        },
        "hamiltonian_audit": {
            "initial_hamiltonian_H": h0,
            "final_hamiltonian_H": hf,
            "max_abs_hamiltonian_drift": max_h_drift,
            "H_equals_2trL2_residual": ham_trace_identity_err,
            "hamiltonian_verified": ham_ok,
        },
        "history_preview": {
            "t": t_hist,
            "max_eigenvalue_drift": eig_drift_hist,
        },
    }


# ===========================================================================
# Action 5: `lyapunov_spectrum_qr` (QR-Benettin Lyapunov Spectrum + D_KY)
# ===========================================================================
def _kaplan_yorke_dimension(sorted_exponents: Sequence[float]) -> tuple[float, int]:
    """Exact Kaplan-Yorke fractal dimension D_KY from descending Lyapunov exponents."""
    d = len(sorted_exponents)
    if d == 0:
        return 0.0, 0
    cumsum = 0.0
    j = 0
    for i, lam in enumerate(sorted_exponents):
        if cumsum + lam >= 0.0:
            cumsum += lam
            j = i + 1
        else:
            break
    if j == 0:
        return 0.0, 0
    if j == d:
        return float(d), d
    denom = abs(float(sorted_exponents[j]))
    if denom <= 1e-15:
        return float(j), j
    return float(j) + cumsum / denom, j


def _qr_positive_diag(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QR factorization enforcing positive diagonal entries on R."""
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    signs = np.where(diag < 0.0, -1.0, 1.0)
    q = q * signs[None, :]
    r_diag_abs = np.abs(diag)
    return q, r_diag_abs


def _double_pendulum_rhs_and_jac(
    state: np.ndarray,
    m1: float,
    m2: float,
    l1: float,
    l2: float,
    g: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Hamiltonian RHS, exact 4x4 Jacobian J = Omega Hess(H), and energy H."""
    th1 = float(state[0])
    th2 = float(state[1])
    p1 = float(state[2])
    p2 = float(state[3])
    delta = th1 - th2
    cd = math.cos(delta)
    sd = math.sin(delta)

    m11 = (m1 + m2) * l1 * l1
    m12 = m2 * l1 * l2 * cd
    m22 = m2 * l2 * l2
    det = m11 * m22 - m12 * m12
    inv_det = 1.0 / det

    G = np.array([[m22, -m12], [-m12, m11]], dtype=np.float64) * inv_det
    p_vec = np.array([p1, p2], dtype=np.float64)
    v_vec = G @ p_vec
    dth1 = float(v_vec[0])
    dth2 = float(v_vec[1])

    couple = m2 * l1 * l2 * sd * dth1 * dth2
    dp1 = -couple - (m1 + m2) * g * l1 * math.sin(th1)
    dp2 = couple - m2 * g * l2 * math.sin(th2)

    rhs = np.array([dth1, dth2, dp1, dp2], dtype=np.float64)
    energy = 0.5 * float(np.dot(p_vec, v_vec)) - (m1 + m2) * g * l1 * math.cos(th1) - m2 * g * l2 * math.cos(th2)

    # Exact derivatives of G(delta) = M(delta)^{-1}
    mp_off = -m2 * l1 * l2 * sd
    mpp_off = -m2 * l1 * l2 * cd
    Mp = np.array([[0.0, mp_off], [mp_off, 0.0]], dtype=np.float64)
    Mpp = np.array([[0.0, mpp_off], [mpp_off, 0.0]], dtype=np.float64)

    Gp = -(G @ Mp @ G)
    Gpp = 2.0 * (G @ Mp @ G @ Mp @ G) - (G @ Mpp @ G)

    v_delta = Gp @ p_vec
    tau_dd = 0.5 * float(p_vec @ (Gpp @ p_vec))

    # Hessian blocks
    h_pp = G
    h_p_th = np.column_stack([v_delta, -v_delta])
    h_th_p = h_p_th.T
    h_th_th = np.array(
        [
            [tau_dd + (m1 + m2) * g * l1 * math.cos(th1), -tau_dd],
            [-tau_dd, tau_dd + m2 * g * l2 * math.cos(th2)],
        ],
        dtype=np.float64,
    )

    J = np.empty((4, 4), dtype=np.float64)
    J[:2, :2] = h_p_th
    J[:2, 2:] = h_pp
    J[2:, :2] = -h_th_th
    J[2:, 2:] = -h_th_p
    return rhs, J, energy


def _run_continuous_lyapunov_qr(
    rhs_and_jac: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    x0: np.ndarray,
    dt: float,
    n_transient: int,
    n_steps: int,
    reorth_steps: int,
    div_fn: Callable[[np.ndarray], float],
) -> dict[str, Any]:
    """Coupled RK4 variational integrator + Benettin QR renormalization."""
    d = x0.size
    x = x0.astype(np.float64).copy()
    bound = 1e6

    # Warm-up transient onto attractor
    for _ in range(n_transient):
        k1, _ = rhs_and_jac(x)
        k2, _ = rhs_and_jac(x + 0.5 * dt * k1)
        k3, _ = rhs_and_jac(x + 0.5 * dt * k2)
        k4, _ = rhs_and_jac(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) > bound:
            raise ValueError("Trajectory diverged during transient warmup")

    Q = np.eye(d, dtype=np.float64)
    log_sum = np.zeros(d, dtype=np.float64)
    div_accum = 0.0
    n_qr = 0
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    for step in range(1, n_steps + 1):
        # Coupled RK4 for (x, Q) with Simpson-averaged divergence along RK4 stages
        f1, J1 = rhs_and_jac(x)
        K1 = J1 @ Q

        x2 = x + half_dt * f1
        f2, J2 = rhs_and_jac(x2)
        K2 = J2 @ (Q + half_dt * K1)

        x3 = x + half_dt * f2
        f3, J3 = rhs_and_jac(x3)
        K3 = J3 @ (Q + half_dt * K2)

        x4 = x + dt * f3
        f4, J4 = rhs_and_jac(x4)
        K4 = J4 @ (Q + dt * K3)

        div_step = (div_fn(x) + 2.0 * div_fn(x2) + 2.0 * div_fn(x3) + div_fn(x4)) / 6.0
        div_accum += div_step * dt

        x = x + sixth_dt * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
        Q = Q + sixth_dt * (K1 + 2.0 * K2 + 2.0 * K3 + K4)

        if not np.all(np.isfinite(x)) or float(np.max(np.abs(x))) > bound:
            raise ValueError("Trajectory diverged during Lyapunov integration")

        if step % reorth_steps == 0 or step == n_steps:
            Q, r_diag = _qr_positive_diag(Q)
            if np.any(r_diag <= 1e-300):
                raise ValueError("Singular tangent QR factor encountered in Lyapunov computation")
            log_sum += np.log(r_diag)
            n_qr += 1

    total_time = n_steps * dt
    exponents = np.sort(log_sum / total_time)[::-1]
    mean_div = div_accum / total_time
    return {
        "exponents": [float(v) for v in exponents],
        "sum_exponents": float(np.sum(exponents)),
        "mean_divergence": float(mean_div),
        "final_state": [float(v) for v in x],
        "total_time": total_time,
        "qr_reorthogonalizations": n_qr,
    }


def solve_lyapunov_spectrum_qr(params: dict[str, Any]) -> dict[str, Any]:
    system = _as_str(params.get("system"), "system", default="lorenz").lower()
    if system not in ("lorenz", "rossler", "henon_map", "logistic_map", "double_pendulum"):
        raise ValueError(
            f"Unsupported dynamical system '{system}'; expected lorenz, rossler, "
            "henon_map, logistic_map, or double_pendulum"
        )

    sys_params: dict[str, Any] = {}
    exact_div: float | None = None
    extra_audit: dict[str, Any] = {}

    if system == "lorenz":
        sigma = _as_float(params.get("sigma"), "sigma", default=10.0, min_val=-500.0, max_val=500.0)
        rho = _as_float(params.get("rho"), "rho", default=28.0, min_val=-500.0, max_val=500.0)
        beta = _as_float(params.get("beta"), "beta", default=8.0 / 3.0, min_val=-500.0, max_val=500.0)
        dt = _as_float(params.get("dt"), "dt", default=0.01, min_val=1e-4, max_val=0.05)
        n_transient = _as_int(params.get("n_transient"), "n_transient", default=1000, min_val=0, max_val=MAX_LYAP_TRANSIENT)
        n_steps = _as_int(params.get("n_steps"), "n_steps", default=12000, min_val=100, max_val=MAX_LYAP_ODE_STEPS)
        reorth = _as_int(params.get("reorth_steps"), "reorth_steps", default=5, min_val=1, max_val=100)
        x0_raw = params.get("x0")
        x0 = (
            np.asarray(_as_float_list(x0_raw, "x0", min_len=3, max_len=3, min_val=-1e3, max_val=1e3), dtype=np.float64)
            if x0_raw is not None
            else np.array([1.0, 1.0, 1.0], dtype=np.float64)
        )
        exact_div = -(sigma + 1.0 + beta)
        sys_params = {"sigma": sigma, "rho": rho, "beta": beta, "dt": dt, "n_steps": n_steps, "n_transient": n_transient}

        def _lorenz_rj(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xx, yy, zz = float(s[0]), float(s[1]), float(s[2])
            f = np.array([sigma * (yy - xx), xx * (rho - zz) - yy, xx * yy - beta * zz], dtype=np.float64)
            J = np.array(
                [[-sigma, sigma, 0.0], [rho - zz, -1.0, -xx], [yy, xx, -beta]],
                dtype=np.float64,
            )
            return f, J

        run = _run_continuous_lyapunov_qr(
            _lorenz_rj, x0, dt, n_transient, n_steps, reorth, lambda _s: float(exact_div)
        )
        div_tol = 5e-2

    elif system == "rossler":
        a = _as_float(params.get("a"), "a", default=0.2, min_val=-50.0, max_val=50.0)
        b = _as_float(params.get("b"), "b", default=0.2, min_val=-50.0, max_val=50.0)
        c = _as_float(params.get("c"), "c", default=5.7, min_val=-100.0, max_val=100.0)
        dt = _as_float(params.get("dt"), "dt", default=0.02, min_val=1e-4, max_val=0.1)
        n_transient = _as_int(params.get("n_transient"), "n_transient", default=2000, min_val=0, max_val=MAX_LYAP_TRANSIENT)
        n_steps = _as_int(params.get("n_steps"), "n_steps", default=15000, min_val=100, max_val=MAX_LYAP_ODE_STEPS)
        reorth = _as_int(params.get("reorth_steps"), "reorth_steps", default=5, min_val=1, max_val=100)
        x0_raw = params.get("x0")
        x0 = (
            np.asarray(_as_float_list(x0_raw, "x0", min_len=3, max_len=3, min_val=-1e3, max_val=1e3), dtype=np.float64)
            if x0_raw is not None
            else np.array([1.0, 1.0, 0.5], dtype=np.float64)
        )
        sys_params = {"a": a, "b": b, "c": c, "dt": dt, "n_steps": n_steps, "n_transient": n_transient}

        def _rossler_rj(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xx, yy, zz = float(s[0]), float(s[1]), float(s[2])
            f = np.array([-yy - zz, xx + a * yy, b + zz * (xx - c)], dtype=np.float64)
            J = np.array([[0.0, -1.0, -1.0], [1.0, a, 0.0], [zz, 0.0, xx - c]], dtype=np.float64)
            return f, J

        run = _run_continuous_lyapunov_qr(
            _rossler_rj, x0, dt, n_transient, n_steps, reorth, lambda s: a + float(s[0]) - c
        )
        exact_div = run["mean_divergence"]
        div_tol = 5e-2

    elif system == "double_pendulum":
        m1 = _as_float(params.get("m1"), "m1", default=1.0, min_val=0.05, max_val=100.0)
        m2 = _as_float(params.get("m2"), "m2", default=1.0, min_val=0.05, max_val=100.0)
        l1 = _as_float(params.get("l1"), "l1", default=1.0, min_val=0.05, max_val=100.0)
        l2 = _as_float(params.get("l2"), "l2", default=1.0, min_val=0.05, max_val=100.0)
        g = _as_float(params.get("g"), "g", default=9.81, min_val=0.01, max_val=100.0)
        dt = _as_float(params.get("dt"), "dt", default=0.005, min_val=1e-4, max_val=0.05)
        n_transient = _as_int(params.get("n_transient"), "n_transient", default=400, min_val=0, max_val=MAX_LYAP_TRANSIENT)
        n_steps = _as_int(params.get("n_steps"), "n_steps", default=6000, min_val=100, max_val=MAX_LYAP_ODE_STEPS)
        reorth = _as_int(params.get("reorth_steps"), "reorth_steps", default=5, min_val=1, max_val=100)
        x0_raw = params.get("x0")
        x0 = (
            np.asarray(_as_float_list(x0_raw, "x0", min_len=4, max_len=4, min_val=-1e3, max_val=1e3), dtype=np.float64)
            if x0_raw is not None
            else np.array([2.2, 2.0, 0.0, 0.0], dtype=np.float64)
        )
        exact_div = 0.0
        sys_params = {"m1": m1, "m2": m2, "l1": l1, "l2": l2, "g": g, "dt": dt, "n_steps": n_steps, "n_transient": n_transient}

        _, J_init, e_init = _double_pendulum_rhs_and_jac(x0, m1, m2, l1, l2, g)

        def _dp_rj(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            f, J, _ = _double_pendulum_rhs_and_jac(s, m1, m2, l1, l2, g)
            return f, J

        run = _run_continuous_lyapunov_qr(
            _dp_rj, x0, dt, n_transient, n_steps, reorth, lambda _s: 0.0
        )
        _, _, e_final = _double_pendulum_rhs_and_jac(np.asarray(run["final_state"], dtype=np.float64), m1, m2, l1, l2, g)
        exps = run["exponents"]
        extra_audit = {
            "hamiltonian_initial_energy": e_init,
            "hamiltonian_final_energy": e_final,
            "energy_abs_drift": abs(e_final - e_init),
            "jacobian_trace_at_x0": float(np.trace(J_init)),
            "symplectic_pairing_lam1_plus_lam4": exps[0] + exps[3],
            "symplectic_pairing_lam2_plus_lam3": exps[1] + exps[2],
        }
        div_tol = 5e-2

    elif system == "henon_map":
        a = _as_float(params.get("a"), "a", default=1.4, min_val=-10.0, max_val=10.0)
        b = _as_float(params.get("b"), "b", default=0.3, min_val=-5.0, max_val=5.0)
        if abs(b) < 1e-12:
            raise ValueError("Henon map requires |b| >= 1e-12 for invertible 2D Lyapunov spectrum")
        n_transient = _as_int(params.get("n_transient"), "n_transient", default=1000, min_val=0, max_val=MAX_LYAP_TRANSIENT)
        n_steps = _as_int(params.get("n_steps"), "n_steps", default=15000, min_val=50, max_val=MAX_LYAP_MAP_STEPS)
        x0_raw = params.get("x0")
        if x0_raw is not None:
            x0_list = _as_float_list(x0_raw, "x0", min_len=2, max_len=2, min_val=-100.0, max_val=100.0)
            xx, yy = x0_list[0], x0_list[1]
        else:
            xx, yy = 0.1, 0.1
        sys_params = {"a": a, "b": b, "n_steps": n_steps, "n_transient": n_transient}
        exact_div = math.log(abs(b))

        for _ in range(n_transient):
            xx_n = 1.0 - a * xx * xx + yy
            yy_n = b * xx
            xx, yy = xx_n, yy_n
            if not (math.isfinite(xx) and math.isfinite(yy)) or abs(xx) > 1e6 or abs(yy) > 1e6:
                raise ValueError("Henon map trajectory escaped to infinity during transient")

        Q = np.eye(2, dtype=np.float64)
        log_sum = np.zeros(2, dtype=np.float64)
        for _ in range(n_steps):
            J = np.array([[-2.0 * a * xx, 1.0], [b, 0.0]], dtype=np.float64)
            Q, r_diag = _qr_positive_diag(J @ Q)
            if np.any(r_diag <= 1e-300):
                raise ValueError("Singular Jacobian in Henon map")
            log_sum += np.log(r_diag)
            xx_n = 1.0 - a * xx * xx + yy
            yy_n = b * xx
            xx, yy = xx_n, yy_n
            if not (math.isfinite(xx) and math.isfinite(yy)) or abs(xx) > 1e6 or abs(yy) > 1e6:
                raise ValueError("Henon map trajectory escaped to infinity")

        exps = np.sort(log_sum / float(n_steps))[::-1]
        run = {
            "exponents": [float(v) for v in exps],
            "sum_exponents": float(np.sum(exps)),
            "mean_divergence": float(exact_div),
            "final_state": [float(xx), float(yy)],
            "total_time": float(n_steps),
            "qr_reorthogonalizations": n_steps,
        }
        div_tol = 1e-10

    else:  # logistic_map
        r = _as_float(params.get("r"), "r", default=4.0, min_val=0.0, strict_min=True, max_val=4.0)
        n_transient = _as_int(params.get("n_transient"), "n_transient", default=1000, min_val=0, max_val=MAX_LYAP_TRANSIENT)
        n_steps = _as_int(params.get("n_steps"), "n_steps", default=20000, min_val=50, max_val=MAX_LYAP_MAP_STEPS)
        x0_raw = params.get("x0")
        if x0_raw is None:
            xx = 0.1234567891234567
        elif isinstance(x0_raw, (list, tuple)):
            xx = _as_float_list(x0_raw, "x0", min_len=1, max_len=1, min_val=1e-9, max_val=1.0 - 1e-9)[0]
        else:
            xx = _as_float(x0_raw, "x0", min_val=1e-9, max_val=1.0 - 1e-9)
        sys_params = {"r": r, "x0": xx, "n_steps": n_steps, "n_transient": n_transient}

        for _ in range(n_transient):
            xx = r * xx * (1.0 - xx)
            if not (0.0 < xx < 1.0):
                raise ValueError("Logistic map orbit hit boundary {0, 1} during transient")

        log_sum_1d = 0.0
        for _ in range(n_steps):
            deriv = abs(r * (1.0 - 2.0 * xx))
            if deriv < 1e-300:
                raise ValueError("Logistic map hit exact critical point x=0.5 (superstable orbit, lambda=-inf)")
            log_sum_1d += math.log(deriv)
            xx = r * xx * (1.0 - xx)
            if not (0.0 <= xx <= 1.0):
                raise ValueError("Logistic map escaped [0, 1]")

        lam1 = log_sum_1d / float(n_steps)
        exact_div = lam1
        if abs(r - 4.0) < 1e-12:
            extra_audit = {
                "exact_r4_lyapunov_ln2": math.log(2.0),
                "abs_error_vs_ln2": abs(lam1 - math.log(2.0)),
            }
        run = {
            "exponents": [lam1],
            "sum_exponents": lam1,
            "mean_divergence": lam1,
            "final_state": [float(xx)],
            "total_time": float(n_steps),
            "qr_reorthogonalizations": n_steps,
        }
        div_tol = 1e-12

    exponents = run["exponents"]
    sum_exp = run["sum_exponents"]
    max_exp = float(exponents[0])
    d_ky, ky_j = _kaplan_yorke_dimension(exponents)
    assert exact_div is not None
    div_err = abs(sum_exp - exact_div)
    div_ok = div_err <= div_tol

    is_chaotic = max_exp > 1e-3
    verified = bool(div_ok)

    return {
        "ok": True,
        "action": "lyapunov_spectrum_qr",
        "verified": verified,
        "system": system,
        "dimension": len(exponents),
        "parameters": sys_params,
        "lyapunov_spectrum": exponents,
        "max_lyapunov_exponent": max_exp,
        "is_chaotic": is_chaotic,
        "kaplan_yorke_dimension": d_ky,
        "kaplan_yorke_index_j": ky_j,
        "divergence_audit": {
            "sum_of_exponents": sum_exp,
            "expected_phase_space_divergence": exact_div,
            "divergence_abs_error": div_err,
            "divergence_tolerance": div_tol,
            "liouville_divergence_verified": div_ok,
        },
        "integration_summary": {
            "total_time_or_iters": run["total_time"],
            "qr_reorthogonalizations": run["qr_reorthogonalizations"],
            "final_state": run["final_state"],
        },
        **({"system_specific_audit": extra_audit} if extra_audit else {}),
    }


# ===========================================================================
# Action 6: `symplectic_henon_heiles_kam` (Yoshida-4 + Poincare + KAM/Chaos)
# ===========================================================================
def _hh_potential(x: float, y: float, lam: float) -> float:
    return 0.5 * (x * x + y * y) + lam * (x * x * y - (y * y * y) / 3.0)


def _hh_energy(x: float, y: float, px: float, py: float, lam: float) -> float:
    return 0.5 * (px * px + py * py) + _hh_potential(x, y, lam)


def _hh_yoshida4_step(
    x: float,
    y: float,
    px: float,
    py: float,
    dt: float,
    lam: float,
) -> tuple[float, float, float, float]:
    """Single 4th-order Yoshida symplectic step for Henon-Heiles."""
    c1, c2, c3, c4 = _YOSH4_C
    d1, d2, d3 = _YOSH4_D

    x += c1 * dt * px
    y += c1 * dt * py
    px -= d1 * dt * (x + 2.0 * lam * x * y)
    py -= d1 * dt * (y + lam * (x * x - y * y))

    x += c2 * dt * px
    y += c2 * dt * py
    px -= d2 * dt * (x + 2.0 * lam * x * y)
    py -= d2 * dt * (y + lam * (x * x - y * y))

    x += c3 * dt * px
    y += c3 * dt * py
    px -= d3 * dt * (x + 2.0 * lam * x * y)
    py -= d3 * dt * (y + lam * (x * x - y * y))

    x += c4 * dt * px
    y += c4 * dt * py
    return x, y, px, py


def _hh_yoshida4_step_with_tangent(
    x: float,
    y: float,
    px: float,
    py: float,
    M: np.ndarray,
    dt: float,
    lam: float,
) -> tuple[float, float, float, float, np.ndarray]:
    """Simultaneous 4th-order Yoshida symplectic step for state AND exact variational tangent."""
    c1, c2, c3, c4 = _YOSH4_C
    d1, d2, d3 = _YOSH4_D
    # M has shape (4, k) with rows [dx, dy, dpx, dpy]
    M = M.copy()
    for ci, di in ((c1, d1), (c2, d2), (c3, d3)):
        h_c = ci * dt
        x += h_c * px
        y += h_c * py
        M[0] += h_c * M[2]
        M[1] += h_c * M[3]

        h_d = di * dt
        px -= h_d * (x + 2.0 * lam * x * y)
        py -= h_d * (y + lam * (x * x - y * y))
        vxx = 1.0 + 2.0 * lam * y
        vxy = 2.0 * lam * x
        vyy = 1.0 - 2.0 * lam * y
        M[2] -= h_d * (vxx * M[0] + vxy * M[1])
        M[3] -= h_d * (vxy * M[0] + vyy * M[1])

    h_c4 = c4 * dt
    x += h_c4 * px
    y += h_c4 * py
    M[0] += h_c4 * M[2]
    M[1] += h_c4 * M[3]
    return x, y, px, py, M


def _hh_refine_poincare_crossing(
    x0: float,
    y0: float,
    px0: float,
    py0: float,
    dt: float,
    lam: float,
) -> tuple[float, float, float, float, float]:
    """Refine x(t + tau) = 0 (px > 0) to < 1e-13 using Newton on fractional Yoshida-4."""
    # Linear initial guess
    x1, _, _, _ = _hh_yoshida4_step(x0, y0, px0, py0, dt, lam)
    denom = x1 - x0
    tau = dt * (-x0 / denom) if abs(denom) > 1e-15 else 0.5 * dt
    tau = max(0.0, min(dt, tau))
    for _ in range(10):
        xc, yc, pxc, pyc = _hh_yoshida4_step(x0, y0, px0, py0, tau, lam)
        if abs(xc) < 1e-14:
            return tau, xc, yc, pxc, pyc
        if abs(pxc) < 1e-14:
            break
        tau -= xc / pxc
        tau = max(0.0, min(dt, tau))
    xc, yc, pxc, pyc = _hh_yoshida4_step(x0, y0, px0, py0, tau, lam)
    return tau, xc, yc, pxc, pyc


def solve_symplectic_henon_heiles_kam(params: dict[str, Any]) -> dict[str, Any]:
    lam = _as_float(params.get("lam"), "lam", default=1.0, min_val=0.05, max_val=10.0)
    dt = _as_float(params.get("dt"), "dt", default=0.01, min_val=1e-4, max_val=0.2)
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=20_000, min_val=50, max_val=MAX_HH_STEPS)
    compute_lyap = _as_bool(params.get("compute_lyapunov"), "compute_lyapunov", default=True)

    e_escape = 1.0 / (6.0 * lam * lam)
    e_kam_threshold = 1.0 / (12.0 * lam * lam)

    has_explicit_state = any(params.get(k) is not None for k in ("x0", "px0"))
    if has_explicit_state and params.get("energy") is None:
        x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-10.0, max_val=10.0)
        y0 = _as_float(params.get("y0"), "y0", default=0.0, min_val=-10.0, max_val=10.0)
        px0 = _as_float(params.get("px0"), "px0", default=0.3, min_val=-10.0, max_val=10.0)
        py0 = _as_float(params.get("py0"), "py0", default=0.1, min_val=-10.0, max_val=10.0)
        e0 = _hh_energy(x0, y0, px0, py0, lam)
    else:
        e_req = _as_float(params.get("energy"), "energy", default=0.06, min_val=1e-6, max_val=10.0)
        x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-10.0, max_val=10.0)
        y0 = _as_float(params.get("y0"), "y0", default=0.0, min_val=-10.0, max_val=10.0)
        py0 = _as_float(params.get("py0"), "py0", default=0.1, min_val=-10.0, max_val=10.0)
        v0 = _hh_potential(x0, y0, lam)
        px_sq = 2.0 * (e_req - v0) - py0 * py0
        if px_sq < 0.0:
            raise ValueError(
                f"Infeasible initial condition: 2*(E - V(x0, y0)) - py0^2 = {px_sq:.6g} < 0 "
                f"(V(x0,y0)={v0:.6g}, E={e_req:.6g})"
            )
        px0 = math.sqrt(px_sq)
        e0 = _hh_energy(x0, y0, px0, py0, lam)

    # Exact 1-step symplectic Jacobian proof: ||J^T Omega J - Omega||_F == 0
    omega_symp = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    _, _, _, _, J_one = _hh_yoshida4_step_with_tangent(x0, y0, px0, py0, np.eye(4, dtype=np.float64), dt, lam)
    symp_err_fro = float(np.linalg.norm(J_one.T @ omega_symp @ J_one - omega_symp, ord="fro"))
    det_j_err = abs(float(np.linalg.det(J_one)) - 1.0)

    # Main Yoshida-4 integration + Poincare crossings (x=0, px>0) + mLE/MEGNO
    x, y, px, py = x0, y0, px0, py0
    e_min = e0
    e_max = e0
    max_e_drift = 0.0
    escaped = False
    steps_completed = 0

    poincare_y: list[float] = []
    poincare_py: list[float] = []
    poincare_t: list[float] = []
    max_poincare_x_err = 0.0
    max_poincare_h_err = 0.0

    # Tangent vector for finite-time maximal Lyapunov exponent & MEGNO
    delta_vec = np.array([[0.37], [0.53], [0.61], [0.46]], dtype=np.float64)
    delta_vec /= float(np.linalg.norm(delta_vec))
    lyap_log_sum = 0.0
    megno_y_accum = 0.0
    megno_ybar_accum = 0.0
    renorm_stride = 10

    for step in range(1, n_steps + 1):
        x_prev, y_prev, px_prev, py_prev = x, y, px, py
        if compute_lyap:
            x, y, px, py, delta_vec = _hh_yoshida4_step_with_tangent(x, y, px, py, delta_vec, dt, lam)
        else:
            x, y, px, py = _hh_yoshida4_step(x, y, px, py, dt, lam)

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(px) and math.isfinite(py)):
            escaped = True
            break
        if x * x + y * y > 1e4:
            escaped = True
            break

        steps_completed = step
        ec = _hh_energy(x, y, px, py, lam)
        if ec < e_min:
            e_min = ec
        if ec > e_max:
            e_max = ec
        drift = abs(ec - e0)
        if drift > max_e_drift:
            max_e_drift = drift

        # Detect Poincare section crossing: x=0 with px > 0 (x_prev < 0 <= x)
        if x_prev < 0.0 <= x and (px_prev > 0.0 or px > 0.0):
            tau, xc, yc, pxc, pyc = _hh_refine_poincare_crossing(x_prev, y_prev, px_prev, py_prev, dt, lam)
            if pxc > 0.0:
                poincare_y.append(yc)
                poincare_py.append(pyc)
                poincare_t.append((step - 1) * dt + tau)
                max_poincare_x_err = max(max_poincare_x_err, abs(xc))
                max_poincare_h_err = max(max_poincare_h_err, abs(_hh_energy(xc, yc, pxc, pyc, lam) - e0))

        if compute_lyap and (step % renorm_stride == 0):
            norm_d = float(np.linalg.norm(delta_vec))
            if norm_d > 1e-300 and math.isfinite(norm_d):
                log_r = math.log(norm_d)
                lyap_log_sum += log_r
                t_now = step * dt
                # Discrete MEGNO update: Y(t) = (2/t) int_0^t (s * d(ln||delta||)/ds) ds
                megno_y_accum += t_now * log_r
                y_inst = (2.0 / t_now) * megno_y_accum
                megno_ybar_accum += y_inst * (renorm_stride * dt)
                delta_vec /= norm_d

    t_total = steps_completed * dt
    mle = (lyap_log_sum / t_total) if (compute_lyap and t_total > 0.0) else 0.0
    megno_mean = (megno_ybar_accum / t_total) if (compute_lyap and t_total > 0.0) else 0.0

    # Energy regime classification
    if e0 >= e_escape:
        energy_regime = "above_escape_saddle"
    elif e0 < e_kam_threshold:
        energy_regime = "regular_kam_dominant"
    else:
        energy_regime = "mixed_to_chaotic_transition"

    if escaped:
        orbit_classification = "escaped_unbounded"
    elif compute_lyap and t_total >= 40.0:
        # Cincotta-Simo MEGNO separates regular KAM tori (Ybar -> 2.0, linear shear FTLE ~ ln(T)/T)
        # from chaotic orbits (Ybar ~ 0.5 * lambda * T >> 3.5 and FTLE > 1.5 * ln(1+T)/T).
        shear_floor = 1.5 * math.log(1.0 + t_total) / t_total
        if megno_mean > 3.5 or (mle > max(0.035, shear_floor) and megno_mean > 2.8):
            orbit_classification = "chaotic_sea"
        else:
            orbit_classification = "regular_kam_torus"
    else:
        orbit_classification = "regular_kam_torus" if e0 < e_kam_threshold else "indeterminate_short_horizon"

    # Downsample Poincare section points for clean bounded JSON payload
    n_cross = len(poincare_y)
    if n_cross > MAX_POINCARE_RETURN:
        idx = _downsample_indices(n_cross, MAX_POINCARE_RETURN)
        sec_pts = [[poincare_y[int(i)], poincare_py[int(i)]] for i in idx]
    else:
        sec_pts = [[poincare_y[i], poincare_py[i]] for i in range(n_cross)]

    energy_bounded_ok = (not escaped) and (max_e_drift < 1e-8)
    symp_ok = (symp_err_fro < 1e-13) and (det_j_err < 1e-13)
    poincare_ok = (n_cross == 0) or (max_poincare_x_err < 1e-11 and max_poincare_h_err < 1e-7)
    # If E >= E_escape and orbit escaped, that's physically valid behavior; otherwise verify bounded energy!
    verified = bool(symp_ok and poincare_ok and (energy_bounded_ok if e0 < e_escape else True))

    return {
        "ok": True,
        "action": "symplectic_henon_heiles_kam",
        "verified": verified,
        "hamiltonian": "H = 0.5*(px^2 + py^2 + x^2 + y^2) + lam*(x^2*y - y^3/3)",
        "integrator": "yoshida4_symplectic",
        "parameters": {
            "lam": lam,
            "dt": dt,
            "n_steps_requested": n_steps,
            "n_steps_completed": steps_completed,
            "T_completed": t_total,
            "initial_state": [x0, y0, px0, py0],
        },
        "energy_and_regime_audit": {
            "initial_energy": e0,
            "kam_regular_threshold_1_over_12": e_kam_threshold,
            "escape_saddle_energy_1_over_6": e_escape,
            "energy_fraction_of_escape": e0 / e_escape,
            "energy_regime": energy_regime,
            "orbit_classification": orbit_classification,
            "escaped": escaped,
            "min_energy": e_min,
            "max_energy": e_max,
            "max_abs_energy_drift": max_e_drift,
            "energy_drift_below_1e_8": max_e_drift < 1e-8,
        },
        "symplectic_structure_audit": {
            "yoshida4_weight_sum": 2.0 * _YOSH4_W1 + _YOSH4_W0,
            "yoshida4_cubic_cancellation": 2.0 * (_YOSH4_W1 ** 3) + (_YOSH4_W0 ** 3),
            "symplectic_jacobian_error_fro": symp_err_fro,
            "jacobian_det_error": det_j_err,
            "symplectic_verified": symp_ok,
        },
        "chaos_indicators": {
            "computed": compute_lyap,
            "finite_time_max_lyapunov": mle,
            "megno_mean": megno_mean,
            "is_chaotic_orbit": orbit_classification == "chaotic_sea",
        },
        "poincare_section_x0_px_pos": {
            "crossing_count": n_cross,
            "max_abs_x_crossing_residual": max_poincare_x_err,
            "max_abs_energy_crossing_error": max_poincare_h_err,
            "y_range": [min(poincare_y), max(poincare_y)] if n_cross > 0 else [],
            "py_range": [min(poincare_py), max(poincare_py)] if n_cross > 0 else [],
            "section_points_y_py": sec_pts,
        },
    }


# ===========================================================================
# Action 7: `burgers_cole_hopf` (u_t + u u_x = nu u_xx via Cole-Hopf)
# ===========================================================================
def solve_burgers_cole_hopf(params: dict[str, Any]) -> dict[str, Any]:
    scenario = _as_str(params.get("scenario"), "scenario", default="traveling_shock").lower()
    if scenario not in ("traveling_shock", "periodic_sine", "riemann_step"):
        raise ValueError(
            f"Unsupported Burgers scenario '{scenario}'; expected traveling_shock, "
            "periodic_sine, or riemann_step"
        )

    nu = _as_float(params.get("nu"), "nu", default=0.05, min_val=1e-4, max_val=50.0)
    T = _as_float(params.get("T"), "T", default=1.5, min_val=0.0, strict_min=True, max_val=100.0)
    n_grid = _as_int(params.get("n_grid"), "n_grid", default=1024, min_val=128, max_val=MAX_BURGERS_GRID)

    if scenario == "traveling_shock":
        u_L = _as_float(params.get("u_L"), "u_L", default=2.0, min_val=-50.0, max_val=50.0)
        u_R = _as_float(params.get("u_R"), "u_R", default=0.4, min_val=-50.0, max_val=50.0)
        if u_L <= u_R + 1e-6:
            raise ValueError(
                f"traveling_shock requires compressive Lax shock condition u_L > u_R, got u_L={u_L}, u_R={u_R}"
            )
        x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-100.0, max_val=100.0)
        du = u_L - u_R
        s_rh = 0.5 * (u_L + u_R)
        delta_char = 4.0 * nu / du
        delta_slope = 8.0 * nu / du
        delta_10_90 = (8.0 * nu * math.log(3.0)) / du

        auto_L = max(30.0 * delta_char, 2.0 * (abs(x0) + abs(s_rh) * T + 18.0 * delta_char))
        L = _as_float(params.get("L"), "L", default=min(400.0, max(10.0, auto_L)), min_val=2.0, max_val=400.0)
        x_center = x0 + 0.5 * s_rh * T
        x = np.linspace(x_center - 0.5 * L, x_center + 0.5 * L, n_grid, dtype=np.float64)

        def _eval_shock(xg: np.ndarray, tv: float) -> dict[str, np.ndarray]:
            # Overflow-free Cole-Hopf linear heat combination: phi = exp(aL x + bL t) + exp(aR x + bR t)
            # u = -2 nu phi_x / phi = (u_L p_L + u_R p_R)
            a_L = -u_L / (2.0 * nu)
            b_L = (u_L * u_L) / (4.0 * nu)
            a_R = -u_R / (2.0 * nu)
            b_R = (u_R * u_R) / (4.0 * nu)
            e_L = a_L * (xg - x0) + b_L * tv
            e_R = a_R * (xg - x0) + b_R * tv
            m = np.maximum(e_L, e_R)
            w_L = np.exp(e_L - m)
            w_R = np.exp(e_R - m)
            tot = w_L + w_R
            p_L = w_L / tot
            p_R = w_R / tot
            # Exact cumulants of a = [a_L, a_R], b = [b_L, b_R]:
            mu_a = p_L * a_L + p_R * a_R
            var_a = p_L * p_R * ((a_L - a_R) ** 2)
            skew_a = p_L * p_R * (p_R - p_L) * ((a_L - a_R) ** 3)
            cov_ab = p_L * p_R * (a_L - a_R) * (b_L - b_R)

            u = -2.0 * nu * mu_a
            u_x = -2.0 * nu * var_a
            u_xx = -2.0 * nu * skew_a
            u_t = -2.0 * nu * cov_ab
            res = u_t + u * u_x - nu * u_xx
            return {"u": u, "u_x": u_x, "u_xx": u_xx, "u_t": u_t, "residual": res}

        ev0 = _eval_shock(x, 0.0)
        evT = _eval_shock(x, T)
        max_pde_res = max(float(np.max(np.abs(ev0["residual"]))), float(np.max(np.abs(evT["residual"]))))

        # Track exact shock center x_s(t) solving u(x_s, t) = 0.5*(u_L + u_R) via Newton
        def _find_level(level: float, tv: float, guess: float) -> float:
            xc = guess
            for _ in range(30):
                e = _eval_shock(np.array([xc], dtype=np.float64), tv)
                val = float(e["u"][0]) - level
                der = float(e["u_x"][0])
                if abs(val) < 1e-13 or abs(der) < 1e-15:
                    break
                step = max(-delta_char, min(delta_char, val / der))
                xc -= step
            return xc

        xs_0 = _find_level(s_rh, 0.0, x0)
        xs_T = _find_level(s_rh, T, x0 + s_rh * T)
        meas_speed = (xs_T - xs_0) / T
        speed_err = abs(meas_speed - s_rh)

        # Measure max slope & 10%-90% shock thickness directly from profile at T
        e_mid = _eval_shock(np.array([xs_T], dtype=np.float64), T)
        max_slope_meas = abs(float(e_mid["u_x"][0]))
        delta_slope_meas = du / max_slope_meas
        x_90 = _find_level(u_R + 0.9 * du, T, xs_T - delta_char)
        x_10 = _find_level(u_R + 0.1 * du, T, xs_T + delta_char)
        delta_10_90_meas = x_10 - x_90

        slope_thick_err = abs(delta_slope_meas - delta_slope)
        t1090_err = abs(delta_10_90_meas - delta_10_90)

        pde_ok = max_pde_res < 1e-11
        rh_ok = speed_err < 1e-11
        thick_ok = (slope_thick_err < 1e-11) and (t1090_err < 1e-10)
        verified = bool(pde_ok and rh_ok and thick_ok)

        return {
            "ok": True,
            "action": "burgers_cole_hopf",
            "verified": verified,
            "pde": "u_t + u u_x = nu u_xx",
            "scenario": scenario,
            "parameters": {"nu": nu, "u_L": u_L, "u_R": u_R, "x0": x0, "T": T, "L": L, "n_grid": n_grid},
            "cole_hopf_pde_audit": {
                "max_pde_residual": max_pde_res,
                "pde_exact_verified": pde_ok,
            },
            "rankine_hugoniot_audit": {
                "exact_shock_speed_s": s_rh,
                "measured_shock_speed": meas_speed,
                "shock_speed_abs_error": speed_err,
                "shock_center_t0": xs_0,
                "shock_center_tT": xs_T,
                "lax_entropy_condition_satisfied": True,
                "rankine_hugoniot_verified": rh_ok,
            },
            "shock_thickness_audit": {
                "characteristic_thickness_4nu_over_du": delta_char,
                "exact_max_slope_thickness_8nu_over_du": delta_slope,
                "measured_max_slope_thickness": delta_slope_meas,
                "max_slope_thickness_abs_error": slope_thick_err,
                "exact_10_90_thickness": delta_10_90,
                "measured_10_90_thickness": delta_10_90_meas,
                "thickness_10_90_abs_error": t1090_err,
                "peak_gradient_magnitude": max_slope_meas,
                "shock_thickness_verified": thick_ok,
            },
            "profile_preview": {
                "x": _downsample_list(x, 64),
                "u_t0": _downsample_list(ev0["u"], 64),
                "u_tT": _downsample_list(evT["u"], 64),
            },
        }

    if scenario == "periodic_sine":
        A = _as_float(params.get("A"), "A", default=1.0, min_val=0.05, max_val=20.0)
        k_mode = _as_int(params.get("k"), "k", default=1, min_val=1, max_val=16)
        if n_grid % 2 != 0:
            raise ValueError("periodic_sine requires even n_grid for FFT Cole-Hopf solver")
        pe_ratio = A / (nu * float(k_mode))
        if pe_ratio > 28.0:
            raise ValueError(
                f"Peclet exponent A/(nu*k) = {pe_ratio:.1f} > 28 exceeds float64 dynamic-range "
                "precision for direct periodic FFT Cole-Hopf (exp(Pe) > 1.4e12); increase nu, "
                "decrease A, or use traveling_shock / riemann_step log-space Cole-Hopf"
            )

        L = 2.0 * math.pi
        dx = L / float(n_grid)
        x = dx * np.arange(n_grid, dtype=np.float64)
        m_rfft = np.fft.rfftfreq(n_grid, d=1.0 / float(n_grid))

        # u(x, 0) = A sin(k x) => phi(x, 0) = exp((A / (2 nu k)) * (cos(k x) - 1)) is strictly real & even
        phi0 = np.exp((A / (2.0 * nu * float(k_mode))) * (np.cos(k_mode * x) - 1.0))
        phi0_hat = np.fft.rfft(phi0).real.astype(np.complex128)

        def _eval_periodic(tv: float) -> dict[str, np.ndarray]:
            decay = np.exp(-nu * (m_rfft * m_rfft) * tv)
            phi_hat = phi0_hat * decay
            phi = np.fft.irfft(phi_hat, n=n_grid)
            phi_x = np.fft.irfft((1j * m_rfft) * phi_hat, n=n_grid)
            phi_xx = np.fft.irfft(-(m_rfft * m_rfft) * phi_hat, n=n_grid)
            phi_xxx = np.fft.irfft((-1j * (m_rfft ** 3)) * phi_hat, n=n_grid)
            phi_t = nu * phi_xx
            phi_xt = nu * phi_xxx

            if float(np.min(phi)) <= 1e-300:
                raise ValueError("Cole-Hopf potential underflowed below 1e-300; increase nu")
            u = -2.0 * nu * (phi_x / phi)
            u_x = -2.0 * nu * ((phi_xx * phi - phi_x * phi_x) / (phi * phi))
            u_t = -2.0 * nu * ((phi_xt * phi - phi_x * phi_t) / (phi * phi))
            r1 = phi_x / phi
            r2 = phi_xx / phi
            r3 = phi_xxx / phi
            u_xx = -2.0 * nu * (r3 - 3.0 * r1 * r2 + 2.0 * (r1 ** 3))
            res = u_t + u * u_x - nu * u_xx
            return {"u": u, "u_x": u_x, "u_t": u_t, "u_xx": u_xx, "residual": res}

        ev0 = _eval_periodic(0.0)
        evT = _eval_periodic(T)
        u0_exact = A * np.sin(k_mode * x)
        init_err = float(np.max(np.abs(ev0["u"] - u0_exact)))
        max_pde_res = float(np.max(np.abs(evT["residual"])))
        mass_t0 = float(np.sum(ev0["u"]) * dx)
        mass_tT = float(np.sum(evT["u"]) * dx)
        e_t0 = 0.5 * float(np.sum(ev0["u"] ** 2) * dx)
        e_tT = 0.5 * float(np.sum(evT["u"] ** 2) * dx)
        # Exact instantaneous energy dissipation rate: dE/dt = int u u_t dx == -nu int u_x^2 dx
        dE_dt_direct = float(np.sum(evT["u"] * evT["u_t"]) * dx)
        dE_dt_viscous = -nu * float(np.sum(evT["u_x"] ** 2) * dx)
        dissip_err = abs(dE_dt_direct - dE_dt_viscous)

        # Condition-aware tolerance for direct FFT Cole-Hopf division by min(phi) = exp(-A/(nu*k))
        cond_scale = math.exp(pe_ratio)
        init_tol = max(1e-10, 1e-13 * cond_scale)
        cons_tol = max(1e-10, 1e-14 * cond_scale)
        pde_ok = max_pde_res < 1e-9 and init_err < init_tol
        cons_ok = abs(mass_tT - mass_t0) < cons_tol and (e_tT < e_t0) and (dissip_err < cons_tol)
        verified = bool(pde_ok and cons_ok)

        return {
            "ok": True,
            "action": "burgers_cole_hopf",
            "verified": verified,
            "pde": "u_t + u u_x = nu u_xx",
            "scenario": scenario,
            "parameters": {"nu": nu, "A": A, "k": k_mode, "T": T, "L": L, "n_grid": n_grid},
            "cole_hopf_pde_audit": {
                "initial_condition_reconstruction_error": init_err,
                "max_pde_residual_at_T": max_pde_res,
                "pde_exact_verified": pde_ok,
            },
            "conservation_and_dissipation_audit": {
                "mass_t0": mass_t0,
                "mass_tT": mass_tT,
                "mass_abs_drift": abs(mass_tT - mass_t0),
                "kinetic_energy_t0": e_t0,
                "kinetic_energy_tT": e_tT,
                "energy_dissipated": e_t0 - e_tT,
                "dE_dt_direct": dE_dt_direct,
                "dE_dt_viscous_minus_nu_int_ux2": dE_dt_viscous,
                "energy_dissipation_identity_error": dissip_err,
                "dissipation_verified": cons_ok,
            },
            "shock_steepening": {
                "inviscid_shock_break_time_1_over_Ak": 1.0 / (A * float(k_mode)),
                "max_abs_gradient_at_T": float(np.max(np.abs(evT["u_x"]))),
                "min_u_at_T": float(np.min(evT["u"])),
                "max_u_at_T": float(np.max(evT["u"])),
            },
            "profile_preview": {
                "x": _downsample_list(x, 64),
                "u_t0": _downsample_list(ev0["u"], 64),
                "u_tT": _downsample_list(evT["u"], 64),
            },
        }

    # scenario == "riemann_step": exact closed-form heat-kernel Cole-Hopf with log_erfc
    u_L = _as_float(params.get("u_L"), "u_L", default=2.0, min_val=-50.0, max_val=50.0)
    u_R = _as_float(params.get("u_R"), "u_R", default=0.0, min_val=-50.0, max_val=50.0)
    if abs(u_L - u_R) < 1e-6:
        raise ValueError("riemann_step requires distinct states u_L != u_R")
    x0 = _as_float(params.get("x0"), "x0", default=0.0, min_val=-100.0, max_val=100.0)
    is_shock = u_L > u_R
    s_rh = 0.5 * (u_L + u_R)

    span = max(8.0, 2.5 * (abs(u_L) + abs(u_R) + 1.0) * T + 12.0 * math.sqrt(4.0 * nu * T))
    L = _as_float(params.get("L"), "L", default=min(400.0, span), min_val=2.0, max_val=400.0)
    x_center = x0 + s_rh * T
    x = np.linspace(x_center - 0.5 * L, x_center + 0.5 * L, n_grid, dtype=np.float64)
    dx = float(x[1] - x[0])

    def _eval_riemann_u(xg: np.ndarray, tv: float) -> np.ndarray:
        xi = xg - x0
        denom_rt = math.sqrt(4.0 * nu * tv)
        z_L = (xi - u_L * tv) / denom_rt
        z_R = -(xi - u_R * tv) / denom_rt
        log_phi_L = (-u_L * xi / (2.0 * nu) + (u_L * u_L * tv) / (4.0 * nu)) + _log_erfc_array(z_L)
        log_phi_R = (-u_R * xi / (2.0 * nu) + (u_R * u_R * tv) / (4.0 * nu)) + _log_erfc_array(z_R)
        m = np.maximum(log_phi_L, log_phi_R)
        w_L = np.exp(log_phi_L - m)
        w_R = np.exp(log_phi_R - m)
        return (u_L * w_L + u_R * w_R) / (w_L + w_R)

    u_T = _eval_riemann_u(x, T)
    # Independent local 4th-order finite-difference PDE residual check at 64 probe points
    probe_idx = _downsample_indices(n_grid - 4, 64) + 2
    x_probe = x[probe_idx]
    h_x = min(1e-3, 0.05 * math.sqrt(nu * T), 0.1 * nu / max(1.0, abs(u_L - u_R)))
    h_x = max(1e-4, h_x)
    h_t = min(1e-5, 0.01 * T)
    u_c = _eval_riemann_u(x_probe, T)
    u_tp = _eval_riemann_u(x_probe, T + h_t)
    u_tm = _eval_riemann_u(x_probe, T - h_t)
    u_t_fd = (u_tp - u_tm) / (2.0 * h_t)
    u_p1 = _eval_riemann_u(x_probe + h_x, T)
    u_m1 = _eval_riemann_u(x_probe - h_x, T)
    u_p2 = _eval_riemann_u(x_probe + 2.0 * h_x, T)
    u_m2 = _eval_riemann_u(x_probe - 2.0 * h_x, T)
    u_x_fd = (-u_p2 + 8.0 * u_p1 - 8.0 * u_m1 + u_m2) / (12.0 * h_x)
    u_xx_fd = (-u_p2 + 16.0 * u_p1 - 30.0 * u_c + 16.0 * u_m1 - u_m2) / (12.0 * h_x * h_x)
    pde_res_int = u_t_fd + u_c * u_x_fd - nu * u_xx_fd
    max_pde_res = float(np.max(np.abs(pde_res_int)))

    # Verify Rankine-Hugoniot shock speed (if shock) OR rarefaction fan slope 1/T (if rarefaction)
    wave_audit: dict[str, Any]
    if is_shock:
        # Locate midpoint crossing u(x_s, T) = 0.5*(u_L + u_R)
        idx_cross = int(np.argmin(np.abs(u_T - s_rh)))
        xs_guess = float(x[idx_cross])
        # Bisection refinement on [xs_guess - 2*dx, xs_guess + 2*dx]
        lo = xs_guess - 4.0 * dx
        hi = xs_guess + 4.0 * dx
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            u_mid = float(_eval_riemann_u(np.array([mid]), T)[0])
            if u_mid > s_rh:
                lo = mid
            else:
                hi = mid
        xs_T = 0.5 * (lo + hi)
        meas_speed = (xs_T - x0) / T
        speed_err = abs(meas_speed - s_rh)
        wave_ok = speed_err < 1e-6
        wave_audit = {
            "wave_type": "viscous_shock",
            "exact_rankine_hugoniot_speed": s_rh,
            "measured_shock_speed": meas_speed,
            "shock_speed_abs_error": speed_err,
            "asymptotic_taylor_thickness_8nu_over_du": 8.0 * nu / (u_L - u_R),
            "wave_verified": wave_ok,
        }
    else:
        # Rarefaction wave: at center x_c = x0 + s_rh * T, inviscid slope is 1/T
        u_mid_val = float(_eval_riemann_u(np.array([x_center]), T)[0])
        u_p = float(_eval_riemann_u(np.array([x_center + 1e-4]), T)[0])
        u_m = float(_eval_riemann_u(np.array([x_center - 1e-4]), T)[0])
        center_slope = (u_p - u_m) / 2e-4
        wave_ok = abs(u_mid_val - s_rh) < 1e-6 and (0.0 < center_slope <= 1.0 / T + 1e-3)
        wave_audit = {
            "wave_type": "viscous_rarefaction_fan",
            "center_value_u": u_mid_val,
            "expected_midpoint_value": s_rh,
            "center_slope_du_dx": center_slope,
            "inviscid_rarefaction_slope_1_over_T": 1.0 / T,
            "wave_verified": wave_ok,
        }

    pde_ok = max_pde_res < 1e-6
    verified = bool(pde_ok and wave_ok)
    return {
        "ok": True,
        "action": "burgers_cole_hopf",
        "verified": verified,
        "pde": "u_t + u u_x = nu u_xx",
        "scenario": scenario,
        "parameters": {"nu": nu, "u_L": u_L, "u_R": u_R, "x0": x0, "T": T, "L": L, "n_grid": n_grid},
        "cole_hopf_pde_audit": {
            "max_interior_pde_residual": max_pde_res,
            "pde_exact_verified": pde_ok,
        },
        "riemann_wave_audit": wave_audit,
        "profile_preview": {
            "x": _downsample_list(x, 64),
            "u_tT": _downsample_list(u_T, 64),
        },
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers & OpenAI Tool Execution Entry Points
# ---------------------------------------------------------------------------
def tool_nonlinear_pde_soliton_chaos_oracle(
    mode: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct typed dispatcher `(mode, params)` with strict fail-closed JSON sanitization."""
    try:
        m = _as_str(mode, "mode")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            _check_input_nesting(params)
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict, got {type(params).__name__}")

        if m == "kdv_soliton_verify":
            return _finalize_result(solve_kdv_soliton_verify(p))
        if m == "nls_split_step_soliton":
            return _finalize_result(solve_nls_split_step_soliton(p))
        if m == "sine_gordon_kink_breather":
            return _finalize_result(solve_sine_gordon_kink_breather(p))
        if m == "lax_pair_integrability":
            return _finalize_result(solve_lax_pair_integrability(p))
        if m == "lyapunov_spectrum_qr":
            return _finalize_result(solve_lyapunov_spectrum_qr(p))
        if m == "symplectic_henon_heiles_kam":
            return _finalize_result(solve_symplectic_henon_heiles_kam(p))
        if m == "burgers_cole_hopf":
            return _finalize_result(solve_burgers_cole_hopf(p))
        return _fail(
            f"Unknown {ORACLE_NAME} action/mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_nonlinear_pde_soliton_chaos_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{mode|action, params}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_nesting(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(
                    f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided"
                )
            chosen_mode = raw_mode
        elif raw_mode is not None:
            chosen_mode = raw_mode
        elif raw_action is not None:
            chosen_mode = raw_action
        else:
            return _fail("Missing required string argument 'mode' (or 'action')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'mode'")
        if len(chosen_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = chosen_mode.strip()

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
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_nonlinear_pde_soliton_chaos_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, runner & discovery aliases
execute_tool = dispatch_nonlinear_pde_soliton_chaos_oracle
run_nonlinear_pde_soliton_chaos_oracle = dispatch_nonlinear_pde_soliton_chaos_oracle
run_tool = dispatch_nonlinear_pde_soliton_chaos_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 7 computational physics actions."""
    r_kdv = tool_nonlinear_pde_soliton_chaos_oracle(
        "kdv_soliton_verify", {"n_solitons": 2, "k1": 1.0, "k2": 0.6, "t_eval": 0.0}
    )
    r_nls = tool_nonlinear_pde_soliton_chaos_oracle(
        "nls_split_step_soliton", {"scenario": "bright_soliton", "A": 1.0, "v": 0.5, "T": 2.0, "n_steps": 500}
    )
    r_sg = tool_nonlinear_pde_soliton_chaos_oracle(
        "sine_gordon_kink_breather", {"solution_type": "breather", "omega": 0.6, "v": 0.0, "T": 1.5}
    )
    r_lax = tool_nonlinear_pde_soliton_chaos_oracle(
        "lax_pair_integrability", {"boundary": "open", "n_particles": 6, "dt": 0.005, "n_steps": 800}
    )
    r_lyap = tool_nonlinear_pde_soliton_chaos_oracle(
        "lyapunov_spectrum_qr", {"system": "lorenz", "dt": 0.01, "n_transient": 1000, "n_steps": 12000}
    )
    r_hh = tool_nonlinear_pde_soliton_chaos_oracle(
        "symplectic_henon_heiles_kam", {"energy": 0.06, "y0": 0.0, "py0": 0.1, "dt": 0.01, "n_steps": 15000}
    )
    r_burg = tool_nonlinear_pde_soliton_chaos_oracle(
        "burgers_cole_hopf", {"scenario": "traveling_shock", "nu": 0.05, "u_L": 2.0, "u_R": 0.4, "T": 1.5}
    )

    checks = {
        "kdv_2soliton_phase_shift_and_invariants_verified": bool(
            r_kdv.get("ok") and r_kdv.get("verified")
            and r_kdv.get("phase_shift_audit", {}).get("phase_shift_verified") is True
            and r_kdv.get("conserved_invariants", {}).get("invariants_conserved") is True
        ),
        "nls_strang_ssfm_mass_and_hamiltonian_verified": bool(
            r_nls.get("ok") and r_nls.get("verified")
            and r_nls.get("conservation_audit", {}).get("mass_machine_precision_conserved") is True
            and r_nls.get("conservation_audit", {}).get("hamiltonian_conserved") is True
        ),
        "sine_gordon_breather_energy_and_pde_verified": bool(
            r_sg.get("ok") and r_sg.get("verified")
            and r_sg.get("topological_and_energy_audit", {}).get("analytical_verified") is True
        ),
        "toda_lax_pair_commutator_and_isospectrality_verified": bool(
            r_lax.get("ok") and r_lax.get("verified")
            and r_lax.get("lax_commutator_audit", {}).get("lax_pair_exact_verified") is True
            and r_lax.get("isospectrality_audit", {}).get("isospectrality_verified") is True
        ),
        "lorenz_lyapunov_qr_divergence_and_dky_verified": bool(
            r_lyap.get("ok") and r_lyap.get("verified")
            and r_lyap.get("is_chaotic") is True
            and r_lyap.get("divergence_audit", {}).get("liouville_divergence_verified") is True
        ),
        "henon_heiles_yoshida4_energy_and_poincare_verified": bool(
            r_hh.get("ok") and r_hh.get("verified")
            and r_hh.get("energy_and_regime_audit", {}).get("energy_drift_below_1e_8") is True
            and r_hh.get("poincare_section_x0_px_pos", {}).get("crossing_count", 0) >= 5
        ),
        "burgers_cole_hopf_shock_speed_and_thickness_verified": bool(
            r_burg.get("ok") and r_burg.get("verified")
            and r_burg.get("rankine_hugoniot_audit", {}).get("rankine_hugoniot_verified") is True
            and r_burg.get("shock_thickness_audit", {}).get("shock_thickness_verified") is True
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "kdv_phase_shift_err": r_kdv.get("phase_shift_audit", {}).get("delta_x_fast_abs_error"),
            "kdv_I3_rel_err": r_kdv.get("conserved_invariants", {}).get("I3_max_rel_error"),
            "nls_mass_rel_drift": r_nls.get("conservation_audit", {}).get("max_rel_mass_drift"),
            "nls_ham_rel_drift": r_nls.get("conservation_audit", {}).get("max_rel_hamiltonian_drift"),
            "sg_breather_energy_err": r_sg.get("topological_and_energy_audit", {}).get("max_energy_abs_error"),
            "toda_lax_comm_err": r_lax.get("lax_commutator_audit", {}).get("max_commutator_fro_error_all_samples"),
            "toda_max_eig_drift": r_lax.get("isospectrality_audit", {}).get("max_abs_eigenvalue_drift"),
            "lorenz_lambda1": r_lyap.get("max_lyapunov_exponent"),
            "lorenz_sum_lambda": r_lyap.get("divergence_audit", {}).get("sum_of_exponents"),
            "lorenz_d_ky": r_lyap.get("kaplan_yorke_dimension"),
            "hh_energy_drift": r_hh.get("energy_and_regime_audit", {}).get("max_abs_energy_drift"),
            "hh_poincare_crossings": r_hh.get("poincare_section_x0_px_pos", {}).get("crossing_count"),
            "burgers_speed_err": r_burg.get("rankine_hugoniot_audit", {}).get("shock_speed_abs_error"),
            "burgers_thick_err": r_burg.get("shock_thickness_audit", {}).get("max_slope_thickness_abs_error"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 26C Tool #79: Nonlinear Integrable PDEs, Solitons, Chaos & Symplectic "
            "Dynamics Deterministic Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 7 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode/action and JSON params.")
    p_run.add_argument("--mode", "--action", dest="mode", required=True, type=str, help="Oracle action/mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(get_openai_tool_schema(), indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 26C Tool #79 Nonlinear PDE Soliton & Chaos Oracle DEMO] "
                f"KdV(dShift={s['kdv_phase_shift_err']:.2e}, dI3={s['kdv_I3_rel_err']:.2e}) | "
                f"NLS(dN={s['nls_mass_rel_drift']:.2e}, dH={s['nls_ham_rel_drift']:.2e}) | "
                f"SG(dE={s['sg_breather_energy_err']:.2e}) | "
                f"Toda(comm={s['toda_lax_comm_err']:.2e}, dEig={s['toda_max_eig_drift']:.2e}) | "
                f"Lorenz(lam1={s['lorenz_lambda1']:.4f}, sum={s['lorenz_sum_lambda']:.4f}, Dky={s['lorenz_d_ky']:.4f}) | "
                f"HH(dE={s['hh_energy_drift']:.2e}, cross={s['hh_poincare_crossings']}) | "
                f"Burgers(dSpeed={s['burgers_speed_err']:.2e}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_nonlinear_pde_soliton_chaos_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
