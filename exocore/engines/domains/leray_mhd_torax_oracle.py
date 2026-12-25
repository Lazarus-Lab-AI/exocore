#!/usr/bin/env python3
"""Wave 18 Tool #66: SP-RaNN Structure-Preserving Randomized NN, Exact Spectral
Helmholtz-Leray Projection, 1D TORAX-Style Tokamak Transport & E(3) Equivariance Oracle.

References:
  - SP-RaNN (Structure-Preserving Randomized Neural Networks): arXiv:2603.01102
  - Exact Leray Projection / MHD Invariant Enforcement: arXiv:2603.24500
  - TORAX Differentiable 1D Tokamak Transport Simulator: arXiv:2406.06718
  - Meta UMA E(3) Equivariance & Conservative Interatomic Forces: arXiv:2506.23971

100% deterministic, zero-fabrication scientific computing & physics invariant oracle
backed by NumPy + SciPy (`scipy.linalg.solve_banded`), ZERO `eval`/`exec`/`compile`/
`__import__`, ZERO `shell=True`, strict pre-allocation resource caps, and guaranteed
strict-finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path.

Modes:
  1. `spectral_leray_project`:
     Exact 2D/3D periodic FFT Helmholtz-Leray divergence-free projection
     P_Leray(v) = v - grad(Laplacian^{-1}(div v)) using the skew-Hermitian discrete
     spectral gradient operator (Nyquist-consistent), proving:
       - Exact divergence elimination: ||div v_div_free||_inf < 1e-12
       - Exact idempotency: ||P^2(v) - P(v)||_inf < 1e-12
       - Exact curl-free irrotational component: ||curl v_curl_free||_inf < 1e-12
       - Exact vorticity / MHD current preservation: ||curl v_div_free - curl v||_inf < 1e-12
       - Exact L2 orthogonality & Pythagorean energy decomposition:
         ||v||^2 = ||v_div_free||^2 + ||v_curl_free||^2 to < 1e-12.

  2. `sprann_least_squares_pde`:
     Structure-Preserving Randomized Neural Network (SP-RaNN) solver using fixed
     deterministic random tanh/Fourier hidden features + exact analytical derivatives +
     one-shot SVD linear least-squares (`np.linalg.lstsq`, zero nonconvex SGD) for:
       - `poisson_1d` / `helmholtz_1d`: -u'' + lambda*u = f on [0, L]
       - `poisson_2d` / `helmholtz_2d`: -Laplacian(u) + lambda*u = f on [0, Lx] x [0, Ly]
       - `mhd_streamfunction_curl`: exact curl-based divergence-free 2D MHD/fluid field
         u = curl(psi) = (dpsi/dy, -dpsi/dx) solving -Laplacian(psi) = J_z with pointwise
         div(u) = 0 to < 1e-13 and Stokes circulation verification, proving < 1e-6 PDE
         residual on held-out test grids in milliseconds on CPU.

  3. `torax_1d_tokamak_transport`:
     Implicit Crank-Nicolson / Backward-Euler / steady-state 1D radial finite-volume
     tokamak heat & poloidal-magnetic-field current diffusion solver across normalized
     minor radius rho = r/a in [0, 1]:
       (3/2) n dT/dt = (1/r) d/dr (r n chi dT/dr) + Q_aux + Q_alpha - Q_rad
     with exact 2nd-order quadratic-exact outer boundary flux, Bosch-Hale D-T alpha
     heating, bremsstrahlung radiation, Spitzer-resistivity current diffusion, core
     temperature T0, stored thermal energy W_th, confinement time tau_E, exact
     parabolic steady-state verification, and radial power-balance conservation < 1e-8.

  4. `e3_equivariance_force_audit`:
     Exact E(3) rotational/reflection/translational equivariance (E(R X + t) = E(X),
     F(R X + t) = R F(X)), permutation equivariance, 4th-order Richardson finite-
     difference conservative energy-force consistency (F_i = -grad_{r_i} E), closed-loop
     work conservation, Newton's 3rd-law zero net force (sum F_i = 0) & zero net torque
     (sum r_i x F_i = 0), and symmetric virial tensor audit across Lennard-Jones, Morse,
     3-body Stillinger-Weber angular, screened Coulomb, and structured polynomial pair
     potentials (plus symmetry-breaking fault-injection diagnostics).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import solve_banded


# ---------------------------------------------------------------------------
# Version, Physical Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Exact CODATA 2018/2022 SI physical constants
_E_CHARGE_C = 1.602176634e-19            # Exact elementary charge [C]
_KEV_TO_J = 1.602176634e-16              # 1 keV in Joules [J/keV]
_MU0 = 4.0e-7 * math.pi                  # Vacuum permeability [H/m]
_ALPHA_ENERGY_J = 3.52e6 * _E_CHARGE_C   # D-T fusion alpha energy 3.52 MeV [J]
_BREM_COEFF_SI = 5.35e-37                # Wesson bremsstrahlung coeff [W m^3 keV^-1/2]

# Strict pre-allocation resource caps
MAX_GRID_2D = 128
MIN_GRID_2D = 4
MAX_GRID_3D = 32
MIN_GRID_3D = 4
MAX_CUSTOM_FIELD_2D = 32
MAX_CUSTOM_FIELD_3D = 12

MAX_SPRANN_FEATURES = 600
MIN_SPRANN_FEATURES = 8
MAX_SPRANN_COLLOC_1D = 400
MAX_SPRANN_COLLOC_2D_AXIS = 48
MAX_SPRANN_TEST_AXIS = 64

MAX_TORAX_NR = 512
MIN_TORAX_NR = 4
MAX_TORAX_STEPS = 5000
MAX_TORAX_PICARD = 64

MAX_ATOMS = 128
MIN_ATOMS = 2
MAX_TRANSFORMS = 64
MAX_POLY_TERMS = 16

MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 16_384
MAX_OUTPUT_ARRAY_ELEMS = 8_192
MAX_ERROR_CHARS = 480


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_LERAY_MHD_TORAX_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "leray_mhd_torax_oracle",
        "description": (
            "100% deterministic, zero-fabrication Structure-Preserving Physics & PDE "
            "Invariant Oracle (NumPy/SciPy-backed; zero eval/exec/shell=True; strict "
            "resource caps and finite JSON on every return path). Supports 4 modes: "
            "`spectral_leray_project` (exact 2D/3D periodic FFT Helmholtz-Leray "
            "divergence-free projection P(v)=v-grad(Lap^-1(div v)) proving div=0 <1e-12, "
            "idempotency P^2=P <1e-12, curl-free potential, vorticity/MHD-current "
            "preservation, and Pythagorean L2 energy decomposition), "
            "`sprann_least_squares_pde` (Structure-Preserving Randomized Neural Network "
            "SP-RaNN arXiv:2603.01102 with fixed random tanh/Fourier features + exact "
            "SVD np.linalg.lstsq solve for 1D/2D Poisson/Helmholtz PDEs and exact "
            "curl-based divergence-free streamfunction MHD fields u=curl(psi) achieving "
            "<1e-6 held-out PDE residual in milliseconds on CPU), "
            "`torax_1d_tokamak_transport` (implicit Crank-Nicolson / Backward-Euler / "
            "steady-state 1D radial finite-volume tokamak heat & Spitzer current "
            "diffusion solver across rho in [0,1] returning T0, W_th, tau_E, q-profile, "
            "and <1e-8 radial power-balance conservation), and "
            "`e3_equivariance_force_audit` (exact E(3) SO(3)/O(3)/translation equivariance "
            "<1e-11, 4th-order Richardson FD conservative energy-force consistency, closed-"
            "loop work conservation, and Newton 3rd-law zero net force & torque audit on "
            "Lennard-Jones, Morse, 3-body Stillinger-Weber, screened Coulomb, or custom "
            "radial pair potentials)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "spectral_leray_project",
                        "sprann_least_squares_pde",
                        "torax_1d_tokamak_transport",
                        "e3_equivariance_force_audit",
                    ],
                    "description": "Structure-preserving physics / PDE invariant oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "For `spectral_leray_project`: dim (2|3), Nx/Ny/Nz or N, field_type "
                        "(taylor_green_perturbed|mhd_orszag_tang_perturbed|abc_beltrami_perturbed|"
                        "random_smooth|custom), Lx/Ly/Lz, div_free_amp, curl_free_amp, seed. "
                        "For `sprann_least_squares_pde`: problem (poisson_1d|helmholtz_1d|"
                        "poisson_2d|helmholtz_2d|mhd_streamfunction_curl), activation "
                        "(tanh|fourier|hybrid), num_features, n_colloc, lam, bc_weight, seed. "
                        "For `torax_1d_tokamak_transport`: nr, steps, dt, scheme "
                        "(crank_nicolson|backward_euler|steady_state), units "
                        "(tokamak_si|dimensionless), a_m, R0_m, n0, chi0, T_ped, Q_aux0, "
                        "aux_profile, alpha_model, rad_model, evolve_current. "
                        "For `e3_equivariance_force_audit`: potential (lennard_jones|morse|"
                        "stillinger_weber_3body|coulomb_screened|custom_polynomial_pair), "
                        "preset or positions, num_atoms, num_transforms, seed, and optional "
                        "symmetry-breaking diagnostic parameters."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}
LERAY_MHD_TORAX_ORACLE_TOOL_SCHEMA = OPENAI_LERAY_MHD_TORAX_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _check_input_structure(obj: Any) -> None:
    """Iteratively guard input nesting depth, node count, and string sizes before parsing."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise ValueError(f"Input nesting depth exceeds safety bound ({MAX_INPUT_DEPTH})")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise ValueError(f"Input structure exceeds safety node cap ({MAX_INPUT_NODES})")
        if isinstance(cur, str):
            if len(cur) > MAX_JSON_ARG_BYTES:
                raise ValueError(f"String parameter exceeds maximum byte length ({MAX_JSON_ARG_BYTES})")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > MAX_STRING_LEN:
                    raise ValueError("Dictionary keys must be bounded strings")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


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
        if obj.size > MAX_OUTPUT_ARRAY_ELEMS:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON (`allow_nan=False`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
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
        if isinstance(v, (str, bool, int, float)) and not (
            isinstance(v, float) and not math.isfinite(v)
        ):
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
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


def _as_float_list(
    val: Any,
    name: str,
    *,
    expected_len: int | None = None,
    min_len: int = 1,
    max_len: int = MAX_ATOMS,
    max_abs: float = 1e9,
) -> list[float]:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of finite numbers")
    if expected_len is not None and len(val) != expected_len:
        raise ValueError(f"Parameter '{name}' must have length {expected_len}, got {len(val)}")
    if len(val) < min_len or len(val) > max_len:
        raise ValueError(f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {len(val)}")
    return [
        _as_float(item, f"{name}[{i}]", min_val=-max_abs, max_val=max_abs)
        for i, item in enumerate(val)
    ]


def _as_nd_float_array(
    val: Any,
    name: str,
    *,
    ndim: int,
    min_axis: int,
    max_axis: int,
    max_abs: float = 1e9,
) -> np.ndarray:
    """Validate and convert a nested 2D or 3D numeric list into a finite float64 ndarray."""
    if ndim not in (2, 3):
        raise ValueError("ndim must be 2 or 3")
    if not isinstance(val, (list, tuple)) or len(val) < min_axis or len(val) > max_axis:
        raise ValueError(
            f"Parameter '{name}' outer length must be in [{min_axis}, {max_axis}]"
        )
    if ndim == 2:
        nx = len(val)
        first = val[0]
        if not isinstance(first, (list, tuple)) or len(first) < min_axis or len(first) > max_axis:
            raise ValueError(
                f"Parameter '{name}' inner length must be in [{min_axis}, {max_axis}]"
            )
        ny = len(first)
        out = np.empty((nx, ny), dtype=np.float64)
        for i, row in enumerate(val):
            if not isinstance(row, (list, tuple)) or len(row) != ny:
                raise ValueError(f"Parameter '{name}' row {i} must have length {ny}")
            for j, item in enumerate(row):
                out[i, j] = _as_float(item, f"{name}[{i}][{j}]", min_val=-max_abs, max_val=max_abs)
        return out

    nx = len(val)
    first_plane = val[0]
    if not isinstance(first_plane, (list, tuple)) or len(first_plane) < min_axis or len(first_plane) > max_axis:
        raise ValueError(f"Parameter '{name}' plane length must be in [{min_axis}, {max_axis}]")
    ny = len(first_plane)
    first_line = first_plane[0]
    if not isinstance(first_line, (list, tuple)) or len(first_line) < min_axis or len(first_line) > max_axis:
        raise ValueError(f"Parameter '{name}' depth length must be in [{min_axis}, {max_axis}]")
    nz = len(first_line)
    out3 = np.empty((nx, ny, nz), dtype=np.float64)
    for i, plane in enumerate(val):
        if not isinstance(plane, (list, tuple)) or len(plane) != ny:
            raise ValueError(f"Parameter '{name}' plane {i} must have length {ny}")
        for j, line in enumerate(plane):
            if not isinstance(line, (list, tuple)) or len(line) != nz:
                raise ValueError(f"Parameter '{name}' line [{i}][{j}] must have length {nz}")
            for k, item in enumerate(line):
                out3[i, j, k] = _as_float(
                    item, f"{name}[{i}][{j}][{k}]", min_val=-max_abs, max_val=max_abs
                )
    return out3


def _validate_common_hazard_keys(params: dict[str, Any]) -> None:
    """Reject hostile resource-exhaustion / type-confusion keys early before allocation."""
    _check_input_structure(params)
    caps: tuple[tuple[str, int], ...] = (
        ("n", MAX_TORAX_NR),
        ("N", MAX_GRID_2D),
        ("Nx", MAX_GRID_2D),
        ("Ny", MAX_GRID_2D),
        ("Nz", MAX_GRID_3D),
        ("nx", MAX_GRID_2D),
        ("ny", MAX_GRID_2D),
        ("nz", MAX_GRID_3D),
        ("nr", MAX_TORAX_NR),
        ("Nr", MAX_TORAX_NR),
        ("n_r", MAX_TORAX_NR),
        ("steps", MAX_TORAX_STEPS),
        ("n_steps", MAX_TORAX_STEPS),
        ("num_steps", MAX_TORAX_STEPS),
        ("max_steps", MAX_TORAX_STEPS),
        ("num_features", MAX_SPRANN_FEATURES),
        ("M", MAX_SPRANN_FEATURES),
        ("n_colloc", MAX_SPRANN_COLLOC_1D),
        ("num_collocation", MAX_SPRANN_COLLOC_1D),
        ("num_atoms", MAX_ATOMS),
        ("n_atoms", MAX_ATOMS),
        ("num_transforms", MAX_TRANSFORMS),
    )
    for key, cap in caps:
        if key in params and params[key] is not None:
            _as_int(params[key], key, min_val=1, max_val=cap)


# ===========================================================================
# MODE 1: Exact 2D/3D Spectral FFT Helmholtz-Leray Projection
# ===========================================================================
def _skew_spectral_wavenumbers(n: int, length: float) -> np.ndarray:
    """Return exact skew-Hermitian discrete Fourier wavenumbers (zeroing even Nyquist)."""
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=length / float(n))
    if n % 2 == 0:
        k[n // 2] = 0.0
    return k


def _spectral_leray_decompose(
    comps: list[np.ndarray],
    lengths: list[float],
) -> dict[str, Any]:
    """Perform exact 2D/3D periodic FFT Helmholtz-Leray projection on real vector field."""
    dim = len(comps)
    shape = comps[0].shape
    ks_1d = [_skew_spectral_wavenumbers(shape[ax], lengths[ax]) for ax in range(dim)]
    k_grids = np.meshgrid(*ks_1d, indexing="ij")

    k2 = np.zeros(shape, dtype=np.float64)
    for kg in k_grids:
        k2 += kg * kg

    v_hats = [np.fft.fftn(c) for c in comps]

    # k . v_hat
    k_dot_vhat = np.zeros(shape, dtype=np.complex128)
    for kg, vh in zip(k_grids, v_hats):
        k_dot_vhat += kg * vh

    # Exact spectral divergence of input field: div(v) = ifftn(i * k . v_hat)
    div_in_hat = 1j * k_dot_vhat
    div_in = np.fft.ifftn(div_in_hat).real

    # Potential phi_hat = -i * (k . v_hat) / |k|^2 where |k|^2 > 0, else 0
    # Check: Laplacian(phi)_hat = -|k|^2 phi_hat = i (k . v_hat) = div(v)_hat
    # And grad(phi)_hat = i k phi_hat = k (k . v_hat) / |k|^2 = v_curl_free_hat
    mask = k2 > 0.0
    phi_hat = np.zeros(shape, dtype=np.complex128)
    phi_hat[mask] = -1j * k_dot_vhat[mask] / k2[mask]
    phi = np.fft.ifftn(phi_hat).real

    v_curl_free_hats = [1j * kg * phi_hat for kg in k_grids]
    v_div_free_hats = [vh - cfh for vh, cfh in zip(v_hats, v_curl_free_hats)]

    v_div_free_cplx = [np.fft.ifftn(h) for h in v_div_free_hats]
    v_curl_free_cplx = [np.fft.ifftn(h) for h in v_curl_free_hats]

    max_imag_leak = float(
        max(
            max(float(np.max(np.abs(c.imag))) for c in v_div_free_cplx),
            max(float(np.max(np.abs(c.imag))) for c in v_curl_free_cplx),
        )
    )
    v_div_free = [c.real for c in v_div_free_cplx]
    v_curl_free = [c.real for c in v_curl_free_cplx]

    # Exact discrete divergence of projected fields
    div_proj_hat = np.zeros(shape, dtype=np.complex128)
    div_cf_hat = np.zeros(shape, dtype=np.complex128)
    for kg, dfh, cfh in zip(k_grids, v_div_free_hats, v_curl_free_hats):
        div_proj_hat += 1j * kg * dfh
        div_cf_hat += 1j * kg * cfh
    div_proj = np.fft.ifftn(div_proj_hat).real
    div_cf = np.fft.ifftn(div_cf_hat).real

    # Laplacian(phi) vs div(v)
    lap_phi = np.fft.ifftn(-k2 * phi_hat).real
    poisson_potential_linf = float(np.max(np.abs(lap_phi - div_in)))

    # Curl of input, div-free, and curl-free components
    if dim == 2:
        curl_in = np.fft.ifftn(1j * (k_grids[0] * v_hats[1] - k_grids[1] * v_hats[0])).real
        curl_df = np.fft.ifftn(
            1j * (k_grids[0] * v_div_free_hats[1] - k_grids[1] * v_div_free_hats[0])
        ).real
        curl_cf = np.fft.ifftn(
            1j * (k_grids[0] * v_curl_free_hats[1] - k_grids[1] * v_curl_free_hats[0])
        ).real
        curl_cf_linf = float(np.max(np.abs(curl_cf)))
        vorticity_preservation_linf = float(np.max(np.abs(curl_df - curl_in)))
    else:
        curl_in_c = [
            np.fft.ifftn(1j * (k_grids[1] * v_hats[2] - k_grids[2] * v_hats[1])).real,
            np.fft.ifftn(1j * (k_grids[2] * v_hats[0] - k_grids[0] * v_hats[2])).real,
            np.fft.ifftn(1j * (k_grids[0] * v_hats[1] - k_grids[1] * v_hats[0])).real,
        ]
        curl_df_c = [
            np.fft.ifftn(
                1j * (k_grids[1] * v_div_free_hats[2] - k_grids[2] * v_div_free_hats[1])
            ).real,
            np.fft.ifftn(
                1j * (k_grids[2] * v_div_free_hats[0] - k_grids[0] * v_div_free_hats[2])
            ).real,
            np.fft.ifftn(
                1j * (k_grids[0] * v_div_free_hats[1] - k_grids[1] * v_div_free_hats[0])
            ).real,
        ]
        curl_cf_c = [
            np.fft.ifftn(
                1j * (k_grids[1] * v_curl_free_hats[2] - k_grids[2] * v_curl_free_hats[1])
            ).real,
            np.fft.ifftn(
                1j * (k_grids[2] * v_curl_free_hats[0] - k_grids[0] * v_curl_free_hats[2])
            ).real,
            np.fft.ifftn(
                1j * (k_grids[0] * v_curl_free_hats[1] - k_grids[1] * v_curl_free_hats[0])
            ).real,
        ]
        curl_cf_linf = float(max(float(np.max(np.abs(c))) for c in curl_cf_c))
        vorticity_preservation_linf = float(
            max(float(np.max(np.abs(a - b))) for a, b in zip(curl_df_c, curl_in_c))
        )

    # Exact idempotency check: apply P_Leray a second time to v_div_free
    v2_hats = [np.fft.fftn(c) for c in v_div_free]
    k_dot_v2 = np.zeros(shape, dtype=np.complex128)
    for kg, vh in zip(k_grids, v2_hats):
        k_dot_v2 += kg * vh
    phi2_hat = np.zeros(shape, dtype=np.complex128)
    phi2_hat[mask] = -1j * k_dot_v2[mask] / k2[mask]
    v2_div_free = [
        np.fft.ifftn(vh - 1j * kg * phi2_hat).real for kg, vh in zip(k_grids, v2_hats)
    ]
    idempotency_linf = float(
        max(float(np.max(np.abs(a - b))) for a, b in zip(v2_div_free, v_div_free))
    )

    # Exact reconstruction v = v_div_free + v_curl_free
    reconstruction_linf = float(
        max(
            float(np.max(np.abs(v - (df + cf))))
            for v, df, cf in zip(comps, v_div_free, v_curl_free)
        )
    )

    # Mean-flow / mean-magnetic-flux preservation
    mean_in = [float(np.mean(c)) for c in comps]
    mean_df = [float(np.mean(c)) for c in v_div_free]
    mean_cf = [float(np.mean(c)) for c in v_curl_free]
    mean_preservation_linf = float(max(abs(a - b) for a, b in zip(mean_in, mean_df)))

    # L2 norms, orthogonality, and exact Pythagorean energy decomposition
    cell_vol = float(math.prod(lengths)) / float(math.prod(shape))
    norm2_total = float(sum(float(np.sum(c * c)) for c in comps) * cell_vol)
    norm2_div_free = float(sum(float(np.sum(c * c)) for c in v_div_free) * cell_vol)
    norm2_curl_free = float(sum(float(np.sum(c * c)) for c in v_curl_free) * cell_vol)
    inner_product_df_cf = float(
        sum(float(np.sum(a * b)) for a, b in zip(v_div_free, v_curl_free)) * cell_vol
    )
    pythagorean_residual_abs = abs(norm2_total - (norm2_div_free + norm2_curl_free))
    pythagorean_residual_rel = pythagorean_residual_abs / max(1.0, norm2_total)

    div_in_linf = float(np.max(np.abs(div_in)))
    div_proj_linf = float(np.max(np.abs(div_proj)))
    div_in_l2 = float(math.sqrt(float(np.sum(div_in * div_in)) * cell_vol))
    div_proj_l2 = float(math.sqrt(float(np.sum(div_proj * div_proj)) * cell_vol))
    div_cf_match_linf = float(np.max(np.abs(div_cf - div_in)))

    return {
        "v_div_free": v_div_free,
        "v_curl_free": v_curl_free,
        "phi": phi,
        "div_in_linf": div_in_linf,
        "div_in_l2": div_in_l2,
        "div_proj_linf": div_proj_linf,
        "div_proj_l2": div_proj_l2,
        "div_cf_match_linf": div_cf_match_linf,
        "poisson_potential_linf": poisson_potential_linf,
        "curl_cf_linf": curl_cf_linf,
        "vorticity_preservation_linf": vorticity_preservation_linf,
        "idempotency_linf": idempotency_linf,
        "reconstruction_linf": reconstruction_linf,
        "max_imag_leak": max_imag_leak,
        "mean_in": mean_in,
        "mean_div_free": mean_df,
        "mean_curl_free": mean_cf,
        "mean_preservation_linf": mean_preservation_linf,
        "norm2_total": norm2_total,
        "norm2_div_free": norm2_div_free,
        "norm2_curl_free": norm2_curl_free,
        "energy_total": 0.5 * norm2_total,
        "energy_div_free": 0.5 * norm2_div_free,
        "energy_curl_free": 0.5 * norm2_curl_free,
        "solenoidal_energy_fraction": (
            norm2_div_free / norm2_total if norm2_total > 0.0 else 1.0
        ),
        "compressive_energy_fraction": (
            norm2_curl_free / norm2_total if norm2_total > 0.0 else 0.0
        ),
        "orthogonality_inner_product": inner_product_df_cf,
        "orthogonality_rel": abs(inner_product_df_cf) / max(1.0, norm2_total),
        "pythagorean_residual_abs": pythagorean_residual_abs,
        "pythagorean_residual_rel": pythagorean_residual_rel,
    }


def solve_spectral_leray_project(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    t0 = time.perf_counter()

    dim = _as_int(_pick(params, "dim", "dimension", default=2), "dim", min_val=2, max_val=3)
    field_type = _as_str(
        _pick(params, "field_type", "preset", "op", default="taylor_green_perturbed"),
        "field_type",
    ).lower()
    return_fields = _as_bool(params.get("return_fields"), "return_fields", default=False)

    two_pi = 2.0 * math.pi
    lx = _as_float(_pick(params, "Lx", "L", default=two_pi), "Lx", strictly_positive=True, max_val=1e4)
    ly = _as_float(_pick(params, "Ly", "L", default=two_pi), "Ly", strictly_positive=True, max_val=1e4)
    lz = _as_float(_pick(params, "Lz", "L", default=two_pi), "Lz", strictly_positive=True, max_val=1e4)
    lengths = [lx, ly] if dim == 2 else [lx, ly, lz]

    truth_div_free: list[np.ndarray] | None = None
    truth_curl_free: list[np.ndarray] | None = None

    if field_type == "custom":
        vx_raw = _pick(params, "vx", "ux", "Bx")
        vy_raw = _pick(params, "vy", "uy", "By")
        if vx_raw is None or vy_raw is None:
            return _fail("Custom spectral_leray_project requires 'vx' and 'vy' arrays (and 'vz' for 3D)")
        max_ax = MAX_CUSTOM_FIELD_2D if dim == 2 else MAX_CUSTOM_FIELD_3D
        vx = _as_nd_float_array(vx_raw, "vx", ndim=dim, min_axis=4, max_axis=max_ax)
        vy = _as_nd_float_array(vy_raw, "vy", ndim=dim, min_axis=4, max_axis=max_ax)
        if vx.shape != vy.shape:
            return _fail(f"Component shape mismatch: vx={vx.shape}, vy={vy.shape}")
        if dim == 3:
            vz_raw = _pick(params, "vz", "uz", "Bz")
            if vz_raw is None:
                return _fail("3D custom spectral_leray_project requires 'vz' array")
            vz = _as_nd_float_array(vz_raw, "vz", ndim=3, min_axis=4, max_axis=max_ax)
            if vz.shape != vx.shape:
                return _fail(f"Component shape mismatch: vz={vz.shape} != vx={vx.shape}")
            comps = [vx, vy, vz]
        else:
            comps = [vx, vy]
        shape = vx.shape
    else:
        default_n = 32 if dim == 2 else 16
        max_n = MAX_GRID_2D if dim == 2 else MAX_GRID_3D
        min_n = MIN_GRID_2D if dim == 2 else MIN_GRID_3D
        nx = _as_int(_pick(params, "Nx", "nx", "N", "n", default=default_n), "Nx", min_val=min_n, max_val=max_n)
        ny = _as_int(_pick(params, "Ny", "ny", "N", "n", default=default_n), "Ny", min_val=min_n, max_val=max_n)
        if dim == 3:
            nz = _as_int(
                _pick(params, "Nz", "nz", "N", "n", default=default_n),
                "Nz",
                min_val=min_n,
                max_val=max_n,
            )
            shape = (nx, ny, nz)
        else:
            shape = (nx, ny)

        div_free_amp = _as_float(
            params.get("div_free_amp"), "div_free_amp", default=1.0, min_val=-1e4, max_val=1e4
        )
        curl_free_amp = _as_float(
            params.get("curl_free_amp"), "curl_free_amp", default=0.5, min_val=-1e4, max_val=1e4
        )
        seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
        mean_raw = params.get("mean_flow")
        if mean_raw is not None:
            mean_flow = _as_float_list(mean_raw, "mean_flow", expected_len=dim, max_abs=1e4)
        else:
            mean_flow = [0.0] * dim

        coords_1d = [np.linspace(0.0, lengths[ax], shape[ax], endpoint=False) for ax in range(dim)]
        grids = np.meshgrid(*coords_1d, indexing="ij")
        ax_k = [two_pi / L for L in lengths]

        if field_type == "taylor_green_perturbed":
            if dim == 2:
                kx, ky = ax_k[0], ax_k[1]
                X, Y = grids
                # Streamfunction psi = (div_free_amp / (kx*ky)) sin(kx x) sin(ky y)
                # u_sol = (dpsi/dy, -dpsi/dx) => exact div u_sol = 0 for ANY Lx, Ly!
                u_sol_x = div_free_amp * (ky / kx) * np.sin(kx * X) * np.cos(ky * Y) + mean_flow[0]
                u_sol_y = -div_free_amp * np.cos(kx * X) * np.sin(ky * Y) + mean_flow[1]
                # Potential phi_true = curl_free_amp * (cos(2*kx x) sin(ky y) + 0.5 sin(kx x))
                u_cf_x = curl_free_amp * (
                    -2.0 * kx * np.sin(2.0 * kx * X) * np.sin(ky * Y)
                    + 0.5 * kx * np.cos(kx * X)
                )
                u_cf_y = curl_free_amp * (ky * np.cos(2.0 * kx * X) * np.cos(ky * Y))
                truth_div_free = [u_sol_x, u_sol_y]
                truth_curl_free = [u_cf_x, u_cf_y]
            else:
                kx, ky, kz = ax_k
                X, Y, Z = grids
                # 3D Taylor-Green solenoidal field: div(u_sol) = 0 identically!
                u_sol_x = div_free_amp * np.sin(kx * X) * np.cos(ky * Y) * np.cos(kz * Z) + mean_flow[0]
                u_sol_y = -div_free_amp * (kx / ky) * np.cos(kx * X) * np.sin(ky * Y) * np.cos(kz * Z) + mean_flow[1]
                u_sol_z = np.full(shape, mean_flow[2], dtype=np.float64)
                # Compressible gradient of phi = curl_free_amp * sin(kx X) sin(ky Y) sin(kz Z)
                u_cf_x = curl_free_amp * kx * np.cos(kx * X) * np.sin(ky * Y) * np.sin(kz * Z)
                u_cf_y = curl_free_amp * ky * np.sin(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
                u_cf_z = curl_free_amp * kz * np.sin(kx * X) * np.sin(ky * Y) * np.cos(kz * Z)
                truth_div_free = [u_sol_x, u_sol_y, u_sol_z]
                truth_curl_free = [u_cf_x, u_cf_y, u_cf_z]
            comps = [a + b for a, b in zip(truth_div_free, truth_curl_free)]

        elif field_type == "mhd_orszag_tang_perturbed":
            if dim == 2:
                kx, ky = ax_k[0], ax_k[1]
                X, Y = grids
                # Classical Orszag-Tang magnetic field B_sol = (-sin(ky y), sin(2 kx x)) -> div B = 0!
                bx_sol = -div_free_amp * np.sin(ky * Y) + mean_flow[0]
                by_sol = div_free_amp * np.sin(2.0 * kx * X) + mean_flow[1]
                # Spurious magnetic monopole perturbation grad(chi), chi = sin(kx x) cos(2 ky y)
                bx_cf = curl_free_amp * kx * np.cos(kx * X) * np.cos(2.0 * ky * Y)
                by_cf = -curl_free_amp * 2.0 * ky * np.sin(kx * X) * np.sin(2.0 * ky * Y)
                truth_div_free = [bx_sol, by_sol]
                truth_curl_free = [bx_cf, by_cf]
            else:
                kx, ky, kz = ax_k
                X, Y, Z = grids
                bx_sol = -div_free_amp * np.sin(ky * Y) * np.cos(kz * Z) + mean_flow[0]
                by_sol = div_free_amp * np.sin(2.0 * kx * X) * np.cos(kz * Z) + mean_flow[1]
                bz_sol = div_free_amp * np.cos(kx * X) * np.sin(ky * Y) + mean_flow[2]
                bx_cf = curl_free_amp * kx * np.cos(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
                by_cf = -curl_free_amp * ky * np.sin(kx * X) * np.sin(ky * Y) * np.sin(kz * Z)
                bz_cf = curl_free_amp * kz * np.sin(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)
                truth_div_free = [bx_sol, by_sol, bz_sol]
                truth_curl_free = [bx_cf, by_cf, bz_cf]
            comps = [a + b for a, b in zip(truth_div_free, truth_curl_free)]

        elif field_type == "abc_beltrami_perturbed":
            if dim != 3:
                return _fail("Field type 'abc_beltrami_perturbed' requires dim=3")
            kx, ky, kz = ax_k
            X, Y, Z = grids
            A_c = _as_float(params.get("A"), "A", default=1.0, min_val=-1e3, max_val=1e3)
            B_c = _as_float(params.get("B"), "B", default=math.sqrt(2.0 / 3.0), min_val=-1e3, max_val=1e3)
            C_c = _as_float(params.get("C"), "C", default=math.sqrt(1.0 / 3.0), min_val=-1e3, max_val=1e3)
            ux_sol = div_free_amp * (A_c * np.sin(kz * Z) + C_c * np.cos(ky * Y)) + mean_flow[0]
            uy_sol = div_free_amp * (B_c * np.sin(kx * X) + A_c * np.cos(kz * Z)) + mean_flow[1]
            uz_sol = div_free_amp * (C_c * np.sin(ky * Y) + B_c * np.cos(kx * X)) + mean_flow[2]
            ux_cf = curl_free_amp * kx * np.cos(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)
            uy_cf = -curl_free_amp * ky * np.sin(kx * X) * np.sin(ky * Y) * np.cos(kz * Z)
            uz_cf = -curl_free_amp * kz * np.sin(kx * X) * np.cos(ky * Y) * np.sin(kz * Z)
            truth_div_free = [ux_sol, uy_sol, uz_sol]
            truth_curl_free = [ux_cf, uy_cf, uz_cf]
            comps = [a + b for a, b in zip(truth_div_free, truth_curl_free)]

        elif field_type in ("random_smooth", "random_white"):
            rng = np.random.default_rng(seed)
            raw_comps = [rng.standard_normal(shape) for _ in range(dim)]
            if field_type == "random_smooth":
                ks_1d = [_skew_spectral_wavenumbers(shape[ax], lengths[ax]) for ax in range(dim)]
                k_grids = np.meshgrid(*ks_1d, indexing="ij")
                k2 = sum(kg * kg for kg in k_grids)
                k_cut = max(2.0, min(shape) / 4.0) * min(ax_k)
                filt = np.exp(-0.5 * k2 / (k_cut * k_cut))
                comps = [
                    np.fft.ifftn(np.fft.fftn(c) * filt).real + mean_flow[i]
                    for i, c in enumerate(raw_comps)
                ]
            else:
                comps = [c + mean_flow[i] for i, c in enumerate(raw_comps)]
        else:
            return _fail(
                f"Unknown spectral_leray_project field_type '{field_type}'; expected one of: "
                "taylor_green_perturbed, mhd_orszag_tang_perturbed, abc_beltrami_perturbed, "
                "random_smooth, random_white, custom"
            )

    dec = _spectral_leray_decompose(comps, lengths)

    # Verify analytical ground-truth separation if preset has non-aliased exact modes
    truth_div_free_linf: float | None = None
    truth_curl_free_linf: float | None = None
    if truth_div_free is not None and truth_curl_free is not None and min(shape) >= 8:
        truth_div_free_linf = float(
            max(float(np.max(np.abs(a - b))) for a, b in zip(dec["v_div_free"], truth_div_free))
        )
        truth_curl_free_linf = float(
            max(float(np.max(np.abs(a - b))) for a, b in zip(dec["v_curl_free"], truth_curl_free))
        )

    tol = 1e-12
    scale_v = max(1.0, float(max(float(np.max(np.abs(c))) for c in comps)))
    div_free_verified = dec["div_proj_linf"] < tol * scale_v
    idempotency_verified = dec["idempotency_linf"] < tol * scale_v
    pythagorean_verified = dec["pythagorean_residual_rel"] < tol
    orthogonality_verified = dec["orthogonality_rel"] < tol
    curl_free_verified = dec["curl_cf_linf"] < tol * scale_v
    vorticity_verified = dec["vorticity_preservation_linf"] < tol * scale_v
    truth_verified = (
        True
        if truth_div_free_linf is None
        else (truth_div_free_linf < tol * scale_v and truth_curl_free_linf < tol * scale_v)
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out: dict[str, Any] = {
        "ok": True,
        "mode": "spectral_leray_project",
        "dim": dim,
        "field_type": field_type,
        "grid_shape": list(shape),
        "domain_lengths": lengths,
        "div_input_linf": dec["div_in_linf"],
        "div_input_l2": dec["div_in_l2"],
        "div_projected_linf": dec["div_proj_linf"],
        "div_projected_l2": dec["div_proj_l2"],
        "div_curl_free_match_linf": dec["div_cf_match_linf"],
        "poisson_potential_residual_linf": dec["poisson_potential_linf"],
        "curl_free_component_curl_linf": dec["curl_cf_linf"],
        "vorticity_or_current_preservation_linf": dec["vorticity_preservation_linf"],
        "idempotency_residual_linf": dec["idempotency_linf"],
        "reconstruction_residual_linf": dec["reconstruction_linf"],
        "max_imag_leak": dec["max_imag_leak"],
        "mean_input": dec["mean_in"],
        "mean_div_free": dec["mean_div_free"],
        "mean_curl_free": dec["mean_curl_free"],
        "mean_preservation_linf": dec["mean_preservation_linf"],
        "l2_norm_sq_total": dec["norm2_total"],
        "l2_norm_sq_div_free": dec["norm2_div_free"],
        "l2_norm_sq_curl_free": dec["norm2_curl_free"],
        "energy_total": dec["energy_total"],
        "energy_div_free": dec["energy_div_free"],
        "energy_curl_free": dec["energy_curl_free"],
        "solenoidal_energy_fraction": dec["solenoidal_energy_fraction"],
        "compressive_energy_fraction": dec["compressive_energy_fraction"],
        "orthogonality_inner_product": dec["orthogonality_inner_product"],
        "orthogonality_rel": dec["orthogonality_rel"],
        "pythagorean_energy_residual_abs": dec["pythagorean_residual_abs"],
        "pythagorean_energy_residual_rel": dec["pythagorean_residual_rel"],
        "truth_div_free_recovery_linf": truth_div_free_linf,
        "truth_curl_free_recovery_linf": truth_curl_free_linf,
        "solve_time_ms": elapsed_ms,
        "invariants": {
            "divergence_eliminated_lt_1e12": bool(div_free_verified),
            "idempotency_P2_eq_P": bool(idempotency_verified),
            "pythagorean_energy_exact": bool(pythagorean_verified),
            "l2_orthogonal": bool(orthogonality_verified),
            "irrotational_curl_free": bool(curl_free_verified),
            "vorticity_or_current_preserved": bool(vorticity_verified),
            "truth_separation_exact": bool(truth_verified),
        },
        "verified": bool(
            div_free_verified
            and idempotency_verified
            and pythagorean_verified
            and orthogonality_verified
            and curl_free_verified
            and vorticity_verified
            and truth_verified
        ),
    }

    if return_fields:
        total_elems = int(math.prod(shape)) * dim
        if total_elems > 4096:
            return _fail(
                f"return_fields=True refused for {total_elems} total field elements (cap <= 4096)"
            )
        out["v_div_free"] = [c.tolist() for c in dec["v_div_free"]]
        out["v_curl_free"] = [c.tolist() for c in dec["v_curl_free"]]
        out["potential_phi"] = dec["phi"].tolist()

    return out


# ===========================================================================
# MODE 2: Structure-Preserving Randomized Neural Network (SP-RaNN) Solver
# ===========================================================================
def _chebyshev_lobatto_nodes(n: int, lo: float, hi: float) -> np.ndarray:
    """Return n Chebyshev-Gauss-Lobatto nodes on [lo, hi] in ascending order."""
    if n < 2:
        return np.array([0.5 * (lo + hi)], dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    t = -np.cos(math.pi * idx / float(n - 1))
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * t


def _sprann_build_basis(
    x_norm: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
    kinds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate hidden features phi(z), phi'(z), phi''(z) for mixed tanh/sin/cos/const basis.

    kinds encoding: 0 = tanh, 1 = sin, 2 = cos, 3 = constant 1.
    """
    z = x_norm @ weights.T + biases[None, :]
    n_pts, m = z.shape
    phi = np.empty((n_pts, m), dtype=np.float64)
    d1 = np.empty((n_pts, m), dtype=np.float64)
    d2 = np.empty((n_pts, m), dtype=np.float64)

    mask_tanh = kinds == 0
    if np.any(mask_tanh):
        zt = z[:, mask_tanh]
        th = np.tanh(zt)
        sech2 = 1.0 - th * th
        phi[:, mask_tanh] = th
        d1[:, mask_tanh] = sech2
        d2[:, mask_tanh] = -2.0 * th * sech2

    mask_sin = kinds == 1
    if np.any(mask_sin):
        zs = z[:, mask_sin]
        s = np.sin(zs)
        c = np.cos(zs)
        phi[:, mask_sin] = s
        d1[:, mask_sin] = c
        d2[:, mask_sin] = -s

    mask_cos = kinds == 2
    if np.any(mask_cos):
        zc = z[:, mask_cos]
        s = np.sin(zc)
        c = np.cos(zc)
        phi[:, mask_cos] = c
        d1[:, mask_cos] = -s
        d2[:, mask_cos] = -c

    mask_const = kinds == 3
    if np.any(mask_const):
        phi[:, mask_const] = 1.0
        d1[:, mask_const] = 0.0
        d2[:, mask_const] = 0.0

    return phi, d1, d2


def _sprann_sample_features(
    dim: int,
    num_features: int,
    activation: str,
    weight_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample fixed hidden weights, biases, and activation kinds."""
    rng = np.random.default_rng(seed)
    n_nonconst = num_features - 1
    weights = np.zeros((num_features, dim), dtype=np.float64)
    biases = np.zeros(num_features, dtype=np.float64)
    kinds = np.zeros(num_features, dtype=np.int32)

    if activation == "tanh":
        weights[:n_nonconst] = rng.uniform(-weight_scale, weight_scale, size=(n_nonconst, dim))
        biases[:n_nonconst] = rng.uniform(-weight_scale, weight_scale, size=n_nonconst)
        kinds[:n_nonconst] = 0
    elif activation == "fourier":
        # Random Fourier features with sin/cos pairs for exact shift-invariance
        n_pairs = n_nonconst // 2
        w_pairs = rng.uniform(-weight_scale, weight_scale, size=(n_pairs, dim))
        b_pairs = rng.uniform(-math.pi, math.pi, size=n_pairs)
        weights[:n_pairs] = w_pairs
        biases[:n_pairs] = b_pairs
        kinds[:n_pairs] = 1
        weights[n_pairs : 2 * n_pairs] = w_pairs
        biases[n_pairs : 2 * n_pairs] = b_pairs
        kinds[n_pairs : 2 * n_pairs] = 2
        rem = n_nonconst - 2 * n_pairs
        if rem > 0:
            weights[2 * n_pairs : n_nonconst] = rng.uniform(
                -weight_scale, weight_scale, size=(rem, dim)
            )
            biases[2 * n_pairs : n_nonconst] = rng.uniform(-math.pi, math.pi, size=rem)
            kinds[2 * n_pairs : n_nonconst] = 1
    elif activation == "hybrid":
        n_tanh = n_nonconst // 2
        n_four = n_nonconst - n_tanh
        n_pairs = n_four // 2
        weights[:n_tanh] = rng.uniform(-weight_scale, weight_scale, size=(n_tanh, dim))
        biases[:n_tanh] = rng.uniform(-weight_scale, weight_scale, size=n_tanh)
        kinds[:n_tanh] = 0
        f_scale = weight_scale * 1.5
        w_pairs = rng.uniform(-f_scale, f_scale, size=(n_pairs, dim))
        b_pairs = rng.uniform(-math.pi, math.pi, size=n_pairs)
        s0 = n_tanh
        weights[s0 : s0 + n_pairs] = w_pairs
        biases[s0 : s0 + n_pairs] = b_pairs
        kinds[s0 : s0 + n_pairs] = 1
        s1 = s0 + n_pairs
        weights[s1 : s1 + n_pairs] = w_pairs
        biases[s1 : s1 + n_pairs] = b_pairs
        kinds[s1 : s1 + n_pairs] = 2
        s2 = s1 + n_pairs
        if s2 < n_nonconst:
            rem = n_nonconst - s2
            weights[s2:n_nonconst] = rng.uniform(-f_scale, f_scale, size=(rem, dim))
            biases[s2:n_nonconst] = rng.uniform(-math.pi, math.pi, size=rem)
            kinds[s2:n_nonconst] = 1
    else:
        raise ValueError(
            f"Unknown activation '{activation}'; expected one of: tanh, fourier, hybrid"
        )

    # Last feature is constant 1.0 (exact bias term)
    kinds[n_nonconst] = 3
    return weights, biases, kinds


def _sprann_solve_lstsq(
    a_mat: np.ndarray,
    rhs: np.ndarray,
    rcond: float,
) -> tuple[np.ndarray, int, float]:
    """Solve linear least-squares via exact SVD `np.linalg.lstsq` and extract rank/cond."""
    coeffs, _, rank, svals = np.linalg.lstsq(a_mat, rhs, rcond=rcond)
    if svals.size == 0 or svals[0] <= 0.0:
        cond = 1.0
    else:
        eff_min = float(svals[max(0, int(rank) - 1)]) if int(rank) > 0 else float(svals[-1])
        cond = float(svals[0] / max(eff_min, 1e-300))
        if not math.isfinite(cond):
            cond = 1e16
    return coeffs, int(rank), cond


def _sprann_1d_elliptic(params: dict[str, Any], *, is_helmholtz: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    length = _as_float(_pick(params, "L", "Lx", default=1.0), "L", strictly_positive=True, max_val=1e3)
    lam = _as_float(
        _pick(params, "lam", "lambda", "k_sq", default=(4.0 if is_helmholtz else 0.0)),
        "lam",
        min_val=-1e4,
        max_val=1e4,
    )
    activation = _as_str(params.get("activation"), "activation", default="hybrid").lower()
    num_features = _as_int(
        _pick(params, "num_features", "M", default=100),
        "num_features",
        min_val=MIN_SPRANN_FEATURES,
        max_val=MAX_SPRANN_FEATURES,
    )
    n_colloc = _as_int(
        _pick(params, "n_colloc", "num_collocation", default=180),
        "n_colloc",
        min_val=16,
        max_val=MAX_SPRANN_COLLOC_1D,
    )
    n_test = _as_int(params.get("n_test"), "n_test", default=201, min_val=21, max_val=501)
    default_scale = 2.0 if activation == "tanh" else (5.5 if activation == "fourier" else 2.5)
    weight_scale = _as_float(
        params.get("weight_scale"), "weight_scale", default=default_scale, strictly_positive=True, max_val=25.0
    )
    bc_weight = _as_float(
        params.get("bc_weight"), "bc_weight", default=50.0, strictly_positive=True, max_val=1e6
    )
    rcond = _as_float(params.get("rcond"), "rcond", default=1e-13, min_val=1e-15, max_val=1e-2)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    benchmark = _as_str(params.get("benchmark"), "benchmark", default="sine_poly").lower()

    # Exact analytical manufactured solutions u*(x) and f(x) = -u''(x) + lam * u(x)
    def exact_fn(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi = x / length
        s = 1.0 / length
        if benchmark == "sine_poly":
            u = np.sin(math.pi * xi) + 0.35 * np.sin(3.0 * math.pi * xi) + 0.25 * xi * (1.0 - xi)
            uxx = (
                -((math.pi * s) ** 2) * np.sin(math.pi * xi)
                - 0.35 * ((3.0 * math.pi * s) ** 2) * np.sin(3.0 * math.pi * xi)
                - 0.5 * (s * s)
            )
        elif benchmark == "gaussian_bump":
            beta = 10.0
            d = xi - 0.5
            g = np.exp(-beta * d * d)
            u = g
            uxx = g * (4.0 * beta * beta * d * d - 2.0 * beta) * (s * s)
        elif benchmark == "oscillatory":
            k1 = 2.0 * math.pi * s
            k2 = 4.0 * math.pi * s
            u = np.cos(k1 * x) + 0.5 * np.sin(k2 * x)
            uxx = -(k1 * k1) * np.cos(k1 * x) - 0.5 * (k2 * k2) * np.sin(k2 * x)
        else:
            raise ValueError(
                f"Unknown 1D SP-RaNN benchmark '{benchmark}'; expected: sine_poly, gaussian_bump, oscillatory"
            )
        rhs = -uxx + lam * u
        return u, rhs

    x_col = _chebyshev_lobatto_nodes(n_colloc, 0.0, length)
    x_int = x_col[1:-1]
    x_bc = np.array([0.0, length], dtype=np.float64)

    sx = 2.0 / length
    weights, biases, kinds = _sprann_sample_features(1, num_features, activation, weight_scale, seed)
    wx = weights[:, 0]

    # Interior PDE rows: (-u'' + lam*u) = (-sx^2 w_x^2 phi'' + lam phi)
    x_int_norm = (2.0 * x_int / length - 1.0)[:, None]
    phi_i, _, d2_i = _sprann_build_basis(x_int_norm, weights, biases, kinds)
    a_pde = -((sx * wx)[None, :] ** 2) * d2_i + lam * phi_i
    _, f_int = exact_fn(x_int)

    # Boundary rows
    x_bc_norm = (2.0 * x_bc / length - 1.0)[:, None]
    phi_b, _, _ = _sprann_build_basis(x_bc_norm, weights, biases, kinds)
    u_bc_exact, _ = exact_fn(x_bc)

    # Normalize row weights for balanced least squares
    pde_scale = 1.0 / math.sqrt(float(len(x_int)))
    a_mat = np.vstack([pde_scale * a_pde, bc_weight * phi_b])
    rhs_vec = np.concatenate([pde_scale * f_int, bc_weight * u_bc_exact])

    coeffs, eff_rank, cond = _sprann_solve_lstsq(a_mat, rhs_vec, rcond)

    # Independent uniform held-out evaluation grid
    x_test = np.linspace(0.0, length, n_test)
    x_test_norm = (2.0 * x_test / length - 1.0)[:, None]
    phi_t, _, d2_t = _sprann_build_basis(x_test_norm, weights, biases, kinds)
    u_pred = phi_t @ coeffs
    uxx_pred = d2_t @ (((sx * wx) ** 2) * coeffs)
    pde_pred = -uxx_pred + lam * u_pred
    u_exact, f_exact = exact_fn(x_test)

    err = u_pred - u_exact
    pde_res = pde_pred - f_exact
    bc_res = np.array([u_pred[0] - u_exact[0], u_pred[-1] - u_exact[-1]], dtype=np.float64)

    pde_res_linf = float(np.max(np.abs(pde_res)))
    pde_res_rel_l2 = float(
        np.linalg.norm(pde_res) / max(1e-15, float(np.linalg.norm(f_exact)))
    )
    bc_res_linf = float(np.max(np.abs(bc_res)))
    test_linf = float(np.max(np.abs(err)))
    test_rel_l2 = float(np.linalg.norm(err) / max(1e-15, float(np.linalg.norm(u_exact))))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    verified = bool(pde_res_linf < 1e-6 and bc_res_linf < 1e-8 and test_linf < 1e-6)
    return {
        "ok": True,
        "mode": "sprann_least_squares_pde",
        "problem": "helmholtz_1d" if is_helmholtz else "poisson_1d",
        "benchmark": benchmark,
        "activation": activation,
        "solver": "np.linalg.lstsq_svd_no_sgd",
        "domain_length": length,
        "lambda": lam,
        "num_features": num_features,
        "num_collocation_points": int(len(x_int) + 2),
        "num_test_points": n_test,
        "effective_rank": eff_rank,
        "condition_number": cond,
        "pde_residual_linf": pde_res_linf,
        "pde_residual_rel_l2": pde_res_rel_l2,
        "bc_residual_linf": bc_res_linf,
        "test_linf_error": test_linf,
        "test_rel_l2_error": test_rel_l2,
        "solve_time_ms": elapsed_ms,
        "verified": verified,
    }


def _sprann_2d_elliptic(params: dict[str, Any], *, is_helmholtz: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    lx = _as_float(_pick(params, "Lx", "L", default=1.0), "Lx", strictly_positive=True, max_val=1e3)
    ly = _as_float(_pick(params, "Ly", "L", default=1.0), "Ly", strictly_positive=True, max_val=1e3)
    lam = _as_float(
        _pick(params, "lam", "lambda", "k_sq", default=(5.0 if is_helmholtz else 0.0)),
        "lam",
        min_val=-1e4,
        max_val=1e4,
    )
    activation = _as_str(params.get("activation"), "activation", default="hybrid").lower()
    num_features = _as_int(
        _pick(params, "num_features", "M", default=320),
        "num_features",
        min_val=MIN_SPRANN_FEATURES,
        max_val=MAX_SPRANN_FEATURES,
    )
    n_axis = _as_int(
        _pick(params, "n_colloc_axis", "n_colloc", default=24),
        "n_colloc_axis",
        min_val=6,
        max_val=MAX_SPRANN_COLLOC_2D_AXIS,
    )
    n_test_axis = _as_int(
        params.get("n_test_axis"), "n_test_axis", default=25, min_val=8, max_val=MAX_SPRANN_TEST_AXIS
    )
    default_scale = 1.5 if activation == "tanh" else (2.4 if activation == "fourier" else 1.7)
    weight_scale = _as_float(
        params.get("weight_scale"), "weight_scale", default=default_scale, strictly_positive=True, max_val=20.0
    )
    bc_weight = _as_float(
        params.get("bc_weight"), "bc_weight", default=25.0, strictly_positive=True, max_val=1e6
    )
    rcond = _as_float(params.get("rcond"), "rcond", default=1e-13, min_val=1e-15, max_val=1e-2)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    benchmark = _as_str(params.get("benchmark"), "benchmark", default="sin_sin").lower()

    def exact_fn(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kx = math.pi / lx
        ky = math.pi / ly
        if benchmark == "sin_sin":
            u = np.sin(kx * x) * np.sin(ky * y)
            lap = -(kx * kx + ky * ky) * u
        elif benchmark == "mixed_modes":
            u1 = np.sin(kx * x) * np.sin(ky * y)
            u2 = 0.35 * np.cos(2.0 * kx * x) * np.sin(ky * y)
            xi, yi = x / lx, y / ly
            u3 = 0.4 * xi * (1.0 - xi) * yi * (1.0 - yi)
            u = u1 + u2 + u3
            lap = (
                -(kx * kx + ky * ky) * u1
                - (4.0 * kx * kx + ky * ky) * u2
                + 0.4 * (-2.0 / (lx * lx) * yi * (1.0 - yi) - 2.0 / (ly * ly) * xi * (1.0 - xi))
            )
        elif benchmark == "gaussian_2d":
            xi, yi = x / lx - 0.5, y / ly - 0.5
            beta = 3.0
            g = np.exp(-beta * (xi * xi + yi * yi))
            u = g
            uxx = g * (4.0 * beta * beta * xi * xi - 2.0 * beta) / (lx * lx)
            uyy = g * (4.0 * beta * beta * yi * yi - 2.0 * beta) / (ly * ly)
            lap = uxx + uyy
        else:
            raise ValueError(
                f"Unknown 2D SP-RaNN benchmark '{benchmark}'; expected: sin_sin, mixed_modes, gaussian_2d"
            )
        return u, -lap + lam * u

    cx = _chebyshev_lobatto_nodes(n_axis, 0.0, lx)
    cy = _chebyshev_lobatto_nodes(n_axis, 0.0, ly)
    xi_g, yi_g = np.meshgrid(cx[1:-1], cy[1:-1], indexing="ij")
    x_int = xi_g.ravel()
    y_int = yi_g.ravel()

    # 4 boundary edges (deduplicated corners)
    xb = np.concatenate([cx, cx, np.zeros(n_axis - 2), np.full(n_axis - 2, lx)])
    yb = np.concatenate([np.zeros(n_axis), np.full(n_axis, ly), cy[1:-1], cy[1:-1]])

    sx, sy = 2.0 / lx, 2.0 / ly
    weights, biases, kinds = _sprann_sample_features(2, num_features, activation, weight_scale, seed)
    wx = sx * weights[:, 0]
    wy = sy * weights[:, 1]
    w_lap = wx * wx + wy * wy

    p_int = np.column_stack([2.0 * x_int / lx - 1.0, 2.0 * y_int / ly - 1.0])
    phi_i, _, d2_i = _sprann_build_basis(p_int, weights, biases, kinds)
    a_pde = -(d2_i * w_lap[None, :]) + lam * phi_i
    _, f_int = exact_fn(x_int, y_int)

    p_bc = np.column_stack([2.0 * xb / lx - 1.0, 2.0 * yb / ly - 1.0])
    phi_b, _, _ = _sprann_build_basis(p_bc, weights, biases, kinds)
    u_bc_exact, _ = exact_fn(xb, yb)

    pde_scale = 1.0 / math.sqrt(float(len(x_int)))
    bc_scale = bc_weight / math.sqrt(float(len(xb)))
    a_mat = np.vstack([pde_scale * a_pde, bc_scale * phi_b])
    rhs_vec = np.concatenate([pde_scale * f_int, bc_scale * u_bc_exact])

    coeffs, eff_rank, cond = _sprann_solve_lstsq(a_mat, rhs_vec, rcond)

    # Independent held-out uniform test grid
    tx = np.linspace(0.0, lx, n_test_axis)
    ty = np.linspace(0.0, ly, n_test_axis)
    tx_g, ty_g = np.meshgrid(tx, ty, indexing="ij")
    xt, yt = tx_g.ravel(), ty_g.ravel()
    p_test = np.column_stack([2.0 * xt / lx - 1.0, 2.0 * yt / ly - 1.0])
    phi_t, _, d2_t = _sprann_build_basis(p_test, weights, biases, kinds)

    u_pred = phi_t @ coeffs
    lap_pred = d2_t @ (w_lap * coeffs)
    pde_pred = -lap_pred + lam * u_pred
    u_exact, f_exact = exact_fn(xt, yt)

    # Held-out boundary mask
    on_bc = (xt == 0.0) | (xt == lx) | (yt == 0.0) | (yt == ly)
    err = u_pred - u_exact
    pde_res = pde_pred - f_exact

    pde_res_linf = float(np.max(np.abs(pde_res)))
    pde_res_rel_l2 = float(
        np.linalg.norm(pde_res) / max(1e-15, float(np.linalg.norm(f_exact)))
    )
    bc_res_linf = float(np.max(np.abs(err[on_bc])))
    test_linf = float(np.max(np.abs(err)))
    test_rel_l2 = float(np.linalg.norm(err) / max(1e-15, float(np.linalg.norm(u_exact))))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    verified = bool(pde_res_linf < 1e-6 and bc_res_linf < 1e-7 and test_linf < 1e-6)
    return {
        "ok": True,
        "mode": "sprann_least_squares_pde",
        "problem": "helmholtz_2d" if is_helmholtz else "poisson_2d",
        "benchmark": benchmark,
        "activation": activation,
        "solver": "np.linalg.lstsq_svd_no_sgd",
        "domain_lengths": [lx, ly],
        "lambda": lam,
        "num_features": num_features,
        "num_collocation_points": int(len(x_int) + len(xb)),
        "num_test_points": int(len(xt)),
        "effective_rank": eff_rank,
        "condition_number": cond,
        "pde_residual_linf": pde_res_linf,
        "pde_residual_rel_l2": pde_res_rel_l2,
        "bc_residual_linf": bc_res_linf,
        "test_linf_error": test_linf,
        "test_rel_l2_error": test_rel_l2,
        "solve_time_ms": elapsed_ms,
        "verified": verified,
    }


def _sprann_mhd_streamfunction_curl(params: dict[str, Any]) -> dict[str, Any]:
    """Structure-Preserving curl-based divergence-free 2D MHD/fluid SP-RaNN solver.

    Represents magnetic/velocity field via scalar flux/streamfunction psi_theta(x, y):
        B_theta = curl(psi_theta * z_hat) = (dpsi_theta/dy, -dpsi_theta/dx)
    which satisfies div(B_theta) == 0 pointwise identically to machine precision (<1e-13)
    while solving Ampere's law / vorticity-streamfunction PDE -Laplacian(psi) = J_z.
    """
    t0 = time.perf_counter()
    lx = _as_float(_pick(params, "Lx", "L", default=1.0), "Lx", strictly_positive=True, max_val=1e3)
    ly = _as_float(_pick(params, "Ly", "L", default=1.0), "Ly", strictly_positive=True, max_val=1e3)
    activation = _as_str(params.get("activation"), "activation", default="hybrid").lower()
    num_features = _as_int(
        _pick(params, "num_features", "M", default=320),
        "num_features",
        min_val=MIN_SPRANN_FEATURES,
        max_val=MAX_SPRANN_FEATURES,
    )
    n_axis = _as_int(
        _pick(params, "n_colloc_axis", "n_colloc", default=24),
        "n_colloc_axis",
        min_val=6,
        max_val=MAX_SPRANN_COLLOC_2D_AXIS,
    )
    n_test_axis = _as_int(
        params.get("n_test_axis"), "n_test_axis", default=25, min_val=8, max_val=MAX_SPRANN_TEST_AXIS
    )
    default_scale = 1.5 if activation == "tanh" else (2.4 if activation == "fourier" else 1.7)
    weight_scale = _as_float(
        params.get("weight_scale"), "weight_scale", default=default_scale, strictly_positive=True, max_val=20.0
    )
    bc_weight = _as_float(
        params.get("bc_weight"), "bc_weight", default=25.0, strictly_positive=True, max_val=1e6
    )
    rcond = _as_float(params.get("rcond"), "rcond", default=1e-13, min_val=1e-15, max_val=1e-2)
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    benchmark = _as_str(params.get("benchmark"), "benchmark", default="taylor_green_mhd").lower()

    def exact_mhd(
        x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (psi*, Bx*=dpsi*/dy, By*=-dpsi*/dx, Jz*=-Laplacian(psi*))."""
        kx = math.pi / lx
        ky = math.pi / ly
        if benchmark == "taylor_green_mhd":
            psi = np.sin(kx * x) * np.sin(ky * y)
            bx = ky * np.sin(kx * x) * np.cos(ky * y)
            by = -kx * np.cos(kx * x) * np.sin(ky * y)
            jz = (kx * kx + ky * ky) * psi
        elif benchmark == "soloviev_flux":
            # Smooth asymmetric tokamak-like flux function vanishing on box walls
            psi1 = np.sin(kx * x) * np.sin(ky * y)
            psi2 = 0.25 * np.sin(2.0 * kx * x) * np.sin(ky * y)
            psi = psi1 + psi2
            bx = ky * np.sin(kx * x) * np.cos(ky * y) + 0.25 * ky * np.sin(2.0 * kx * x) * np.cos(ky * y)
            by = -(
                kx * np.cos(kx * x) * np.sin(ky * y)
                + 0.5 * kx * np.cos(2.0 * kx * x) * np.sin(ky * y)
            )
            jz = (kx * kx + ky * ky) * psi1 + (4.0 * kx * kx + ky * ky) * psi2
        elif benchmark == "island_vortex":
            # Magnetic island / Kelvin-Stuart-like flux with nonzero boundary flux
            psi = np.cos(kx * (x - 0.5 * lx)) * np.cos(ky * (y - 0.5 * ly)) + 0.2 * np.cos(
                2.0 * kx * x
            )
            bx = -ky * np.cos(kx * (x - 0.5 * lx)) * np.sin(ky * (y - 0.5 * ly))
            by = (
                kx * np.sin(kx * (x - 0.5 * lx)) * np.cos(ky * (y - 0.5 * ly))
                + 0.4 * kx * np.sin(2.0 * kx * x)
            )
            jz = (kx * kx + ky * ky) * np.cos(kx * (x - 0.5 * lx)) * np.cos(
                ky * (y - 0.5 * ly)
            ) + 0.2 * (4.0 * kx * kx) * np.cos(2.0 * kx * x)
        else:
            raise ValueError(
                f"Unknown MHD streamfunction benchmark '{benchmark}'; expected: "
                "taylor_green_mhd, soloviev_flux, island_vortex"
            )
        return psi, bx, by, jz

    cx = _chebyshev_lobatto_nodes(n_axis, 0.0, lx)
    cy = _chebyshev_lobatto_nodes(n_axis, 0.0, ly)
    xi_g, yi_g = np.meshgrid(cx[1:-1], cy[1:-1], indexing="ij")
    x_int, y_int = xi_g.ravel(), yi_g.ravel()
    xb = np.concatenate([cx, cx, np.zeros(n_axis - 2), np.full(n_axis - 2, lx)])
    yb = np.concatenate([np.zeros(n_axis), np.full(n_axis, ly), cy[1:-1], cy[1:-1]])

    sx, sy = 2.0 / lx, 2.0 / ly
    weights, biases, kinds = _sprann_sample_features(2, num_features, activation, weight_scale, seed)
    wx = sx * weights[:, 0]
    wy = sy * weights[:, 1]
    w_lap = wx * wx + wy * wy

    # Solve Ampere's law -Laplacian(psi) = J_z with Dirichlet flux BC on walls
    p_int = np.column_stack([2.0 * x_int / lx - 1.0, 2.0 * y_int / ly - 1.0])
    _, _, d2_i = _sprann_build_basis(p_int, weights, biases, kinds)
    a_pde = -(d2_i * w_lap[None, :])
    _, _, _, jz_int = exact_mhd(x_int, y_int)

    p_bc = np.column_stack([2.0 * xb / lx - 1.0, 2.0 * yb / ly - 1.0])
    phi_b, _, _ = _sprann_build_basis(p_bc, weights, biases, kinds)
    psi_bc, _, _, _ = exact_mhd(xb, yb)

    pde_scale = 1.0 / math.sqrt(float(len(x_int)))
    bc_scale = bc_weight / math.sqrt(float(len(xb)))
    a_mat = np.vstack([pde_scale * a_pde, bc_scale * phi_b])
    rhs_vec = np.concatenate([pde_scale * jz_int, bc_scale * psi_bc])

    coeffs, eff_rank, cond = _sprann_solve_lstsq(a_mat, rhs_vec, rcond)

    # Held-out evaluation of psi, B = (dpsi/dy, -dpsi/dx), Jz = -Lap(psi), and exact div(B)
    tx = np.linspace(0.0, lx, n_test_axis)
    ty = np.linspace(0.0, ly, n_test_axis)
    tx_g, ty_g = np.meshgrid(tx, ty, indexing="ij")
    xt, yt = tx_g.ravel(), ty_g.ravel()
    p_test = np.column_stack([2.0 * xt / lx - 1.0, 2.0 * yt / ly - 1.0])
    phi_t, d1_t, d2_t = _sprann_build_basis(p_test, weights, biases, kinds)

    psi_pred = phi_t @ coeffs
    bx_pred = d1_t @ (wy * coeffs)
    by_pred = -(d1_t @ (wx * coeffs))
    jz_pred = -(d2_t @ (w_lap * coeffs))

    # Independent component-wise divergence: d(Bx)/dx + d(By)/dy
    dbx_dx = d2_t @ ((wx * wy) * coeffs)
    dby_dy = -(d2_t @ ((wy * wx) * coeffs))
    div_b_analytical = dbx_dx + dby_dy
    div_b_linf = float(np.max(np.abs(div_b_analytical)))

    # Also verify divergence via independent 4th-order central finite difference on B_theta
    h_fd = 1e-3 * min(lx, ly)
    x_mid = xt[(xt > 2 * h_fd) & (xt < lx - 2 * h_fd) & (yt > 2 * h_fd) & (yt < ly - 2 * h_fd)]
    y_mid = yt[(xt > 2 * h_fd) & (xt < lx - 2 * h_fd) & (yt > 2 * h_fd) & (yt < ly - 2 * h_fd)]

    def eval_b(xq: np.ndarray, yq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pq = np.column_stack([2.0 * xq / lx - 1.0, 2.0 * yq / ly - 1.0])
        _, d1q, _ = _sprann_build_basis(pq, weights, biases, kinds)
        return d1q @ (wy * coeffs), -(d1q @ (wx * coeffs))

    bx_p1, _ = eval_b(x_mid + h_fd, y_mid)
    bx_m1, _ = eval_b(x_mid - h_fd, y_mid)
    bx_p2, _ = eval_b(x_mid + 2.0 * h_fd, y_mid)
    bx_m2, _ = eval_b(x_mid - 2.0 * h_fd, y_mid)
    _, by_p1 = eval_b(x_mid, y_mid + h_fd)
    _, by_m1 = eval_b(x_mid, y_mid - h_fd)
    _, by_p2 = eval_b(x_mid, y_mid + 2.0 * h_fd)
    _, by_m2 = eval_b(x_mid, y_mid - 2.0 * h_fd)
    div_b_fd4 = (
        (-bx_p2 + 8.0 * bx_p1 - 8.0 * bx_m1 + bx_m2) / (12.0 * h_fd)
        + (-by_p2 + 8.0 * by_p1 - 8.0 * by_m1 + by_m2) / (12.0 * h_fd)
    )
    div_b_fd4_linf = float(np.max(np.abs(div_b_fd4)))

    # Stokes circulation theorem check via 24-pt Gauss-Legendre quadrature:
    # oint_{dOmega} B . dl == iint_{Omega} Jz dA
    gl_x, gl_w = np.polynomial.legendre.leggauss(24)
    qx = 0.5 * lx * (gl_x + 1.0)
    wx_q = 0.5 * lx * gl_w
    qy = 0.5 * ly * (gl_x + 1.0)
    wy_q = 0.5 * ly * gl_w

    bx_bot, _ = eval_b(qx, np.zeros_like(qx))
    bx_top, _ = eval_b(qx, np.full_like(qx, ly))
    _, by_right = eval_b(np.full_like(qy, lx), qy)
    _, by_left = eval_b(np.zeros_like(qy), qy)
    circulation = float(
        np.sum(wx_q * bx_bot)
        + np.sum(wy_q * by_right)
        - np.sum(wx_q * bx_top)
        - np.sum(wy_q * by_left)
    )
    qxg, qyg = np.meshgrid(qx, qy, indexing="ij")
    pq_int = np.column_stack([2.0 * qxg.ravel() / lx - 1.0, 2.0 * qyg.ravel() / ly - 1.0])
    _, _, d2q = _sprann_build_basis(pq_int, weights, biases, kinds)
    jz_q = -(d2q @ (w_lap * coeffs)).reshape(qxg.shape)
    total_current = float(np.sum(jz_q * np.outer(wx_q, wy_q)))
    stokes_err = abs(circulation - total_current)

    psi_exact, bx_exact, by_exact, jz_exact = exact_mhd(xt, yt)
    on_bc = (xt == 0.0) | (xt == lx) | (yt == 0.0) | (yt == ly)

    pde_res = jz_pred - jz_exact
    psi_err = psi_pred - psi_exact
    b_err_linf = float(
        max(float(np.max(np.abs(bx_pred - bx_exact))), float(np.max(np.abs(by_pred - by_exact))))
    )
    b_norm = math.sqrt(float(np.sum(bx_exact**2 + by_exact**2)))
    b_rel_l2 = float(
        math.sqrt(float(np.sum((bx_pred - bx_exact) ** 2 + (by_pred - by_exact) ** 2)))
        / max(1e-15, b_norm)
    )

    pde_res_linf = float(np.max(np.abs(pde_res)))
    pde_res_rel_l2 = float(
        np.linalg.norm(pde_res) / max(1e-15, float(np.linalg.norm(jz_exact)))
    )
    bc_res_linf = float(np.max(np.abs(psi_err[on_bc])))
    psi_linf = float(np.max(np.abs(psi_err)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    b_max = max(1.0, float(np.max(np.abs(bx_exact))), float(np.max(np.abs(by_exact))))
    l_min = min(lx, ly)
    verified = bool(
        pde_res_linf < 1e-6 * max(1.0, float(np.max(np.abs(jz_exact))))
        and b_err_linf < 1e-6 * b_max
        and div_b_linf < 1e-12 * (b_max / l_min)
        and div_b_fd4_linf < 1e-8 * (b_max / l_min)
        and stokes_err < 1e-7 * max(1.0, abs(total_current))
    )
    return {
        "ok": True,
        "mode": "sprann_least_squares_pde",
        "problem": "mhd_streamfunction_curl",
        "benchmark": benchmark,
        "activation": activation,
        "solver": "np.linalg.lstsq_svd_no_sgd",
        "structure_preserving_ansatz": "B = curl(psi * z_hat) = (dpsi/dy, -dpsi/dx)",
        "domain_lengths": [lx, ly],
        "num_features": num_features,
        "num_collocation_points": int(len(x_int) + len(xb)),
        "num_test_points": int(len(xt)),
        "effective_rank": eff_rank,
        "condition_number": cond,
        "pde_residual_linf": pde_res_linf,
        "pde_residual_rel_l2": pde_res_rel_l2,
        "bc_residual_linf": bc_res_linf,
        "streamfunction_linf_error": psi_linf,
        "field_linf_error": b_err_linf,
        "field_rel_l2_error": b_rel_l2,
        "divergence_analytical_linf": div_b_linf,
        "divergence_fd4_linf": div_b_fd4_linf,
        "stokes_boundary_circulation": circulation,
        "stokes_interior_current": total_current,
        "stokes_circulation_error": stokes_err,
        "solve_time_ms": elapsed_ms,
        "verified": verified,
    }


def solve_sprann_least_squares_pde(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    problem = _as_str(
        _pick(params, "problem", "op", "pde", default="poisson_2d"), "problem"
    ).lower()
    if problem == "poisson_1d":
        return _sprann_1d_elliptic(params, is_helmholtz=False)
    if problem == "helmholtz_1d":
        return _sprann_1d_elliptic(params, is_helmholtz=True)
    if problem == "poisson_2d":
        return _sprann_2d_elliptic(params, is_helmholtz=False)
    if problem == "helmholtz_2d":
        return _sprann_2d_elliptic(params, is_helmholtz=True)
    if problem in ("mhd_streamfunction_curl", "mhd_curl", "streamfunction"):
        return _sprann_mhd_streamfunction_curl(params)
    return _fail(
        f"Unknown sprann_least_squares_pde problem '{problem}'; expected one of: "
        "poisson_1d, helmholtz_1d, poisson_2d, helmholtz_2d, mhd_streamfunction_curl"
    )


# ===========================================================================
# MODE 3: 1D Radial TORAX-Style Tokamak Heat & Current Transport Solver
# ===========================================================================
def _bosch_hale_dt_reactivity(t_kev: np.ndarray) -> np.ndarray:
    """Bosch-Hale (1992) D-T fusion reactivity <sigma*v>(T) in m^3/s for T in keV."""
    t_clamped = np.clip(t_kev, 0.0, 200.0)
    out = np.zeros_like(t_clamped, dtype=np.float64)
    mask = t_clamped >= 0.2
    if not np.any(mask):
        return out
    t = t_clamped[mask]
    bg = 34.3827
    mrc2 = 1124656.0
    c1 = 1.17302e-9
    c2 = 1.51361e-2
    c3 = 7.51886e-2
    c4 = 4.60643e-3
    c5 = 1.35000e-2
    c6 = -1.06750e-4
    c7 = 1.36600e-5

    numer = t * (c2 + t * (c4 + t * c6))
    denom = 1.0 + t * (c3 + t * (c5 + t * c7))
    theta = t / (1.0 - numer / denom)
    xi = (bg * bg / (4.0 * theta)) ** (1.0 / 3.0)
    # Bosch-Hale formula returns cm^3/s -> multiply by 1e-6 for m^3/s
    sv_cm3 = c1 * theta * np.sqrt(xi / (mrc2 * t * t * t)) * np.exp(-3.0 * xi)
    out[mask] = np.maximum(0.0, sv_cm3 * 1e-6)
    return out


def _torax_build_diffusion_operator(
    a_m: float,
    r0_m: float,
    d_face: np.ndarray,
    t_ped: float,
    nr: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build exact 2nd-order tridiagonal FVM outward heat-flux operator L and b_bc.

    Returns (lower, diag, upper, b_bc, g_outer) such that:
      (L T + b_bc)_i = F_{i+1/2}(T) - F_{i-1/2}(T)
    with exact telescoping sum_i (L T + b_bc)_i == F_{nr}(T) == P_loss!
    """
    dr = a_m / float(nr)
    r_faces = np.linspace(0.0, a_m, nr + 1)
    area_faces = 4.0 * math.pi * math.pi * r0_m * r_faces
    g = area_faces * d_face / dr  # g[0] == 0 at magnetic axis r=0

    lower = np.zeros(nr, dtype=np.float64)
    diag = np.zeros(nr, dtype=np.float64)
    upper = np.zeros(nr, dtype=np.float64)
    b_bc = np.zeros(nr, dtype=np.float64)

    # Cell 0 (axis boundary F_0 = 0)
    diag[0] = g[1]
    upper[0] = -g[1]

    # Interior cells 1 .. nr-2
    if nr > 2:
        idx = np.arange(1, nr - 1)
        lower[idx] = -g[idx]
        diag[idx] = g[idx] + g[idx + 1]
        upper[idx] = -g[idx + 1]

    # Outer cell nr-1 with exact quadratic 3-point flux at r=a:
    # F_nr = g[nr] * (3*T_{nr-1} - (1/3)*T_{nr-2} - (8/3)*T_ped)
    lower[nr - 1] = -(g[nr - 1] + (1.0 / 3.0) * g[nr])
    diag[nr - 1] = g[nr - 1] + 3.0 * g[nr]
    b_bc[nr - 1] = -(8.0 / 3.0) * g[nr] * t_ped

    return lower, diag, upper, b_bc, float(g[nr])


def _tridiag_matvec(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = diag * x
    y[1:] += lower[1:] * x[:-1]
    y[:-1] += upper[:-1] * x[1:]
    return y


def _solve_tridiag(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    n = len(diag)
    ab = np.zeros((3, n), dtype=np.float64)
    ab[0, 1:] = upper[:-1]
    ab[1, :] = diag
    ab[2, :-1] = lower[1:]
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=False, check_finite=True)


def _torax_evolve_current_profile(
    *,
    a_m: float,
    r0_m: float,
    b0_t: float,
    ip_ma: float,
    z_eff: float,
    t_kev: np.ndarray,
    nr: int,
    dt_s: float,
    steps: int,
    scheme: str,
) -> dict[str, Any]:
    """Solve 1D radial poloidal magnetic field diffusion with Spitzer resistivity.

    dB_theta/dt = d/dr ( (eta / (mu0 * r)) * d/dr(r * B_theta) )
    BCs: B_theta(0) = 0, B_theta(a) = mu0 * I_p / (2 * pi * a)
    Preserves exact Ampere total plasma current I_p to machine precision (<1e-14).
    """
    ip_a = ip_ma * 1e6
    dr = a_m / float(nr)
    r_faces = np.linspace(0.0, a_m, nr + 1)
    r_cells = (np.arange(nr, dtype=np.float64) + 0.5) * dr
    b_edge = _MU0 * ip_a / (2.0 * math.pi * a_m)

    # Classical Spitzer resistivity (Wesson): eta ~ 1.65e-9 * Z_eff * lnLambda / T_keV^(3/2) [Ohm*m]
    ln_lambda = 17.0
    t_pos = np.maximum(t_kev, 0.05)
    eta = 1.65e-9 * z_eff * ln_lambda * (t_pos ** (-1.5))

    # Build linear operator M_B on interior faces f = 1 .. nr-1 (size m = nr - 1):
    # (dB/dt)_f = -(A_B B + c_bc)_f
    # E_i = eta_i * (r_{i+1} B_{i+1} - r_i B_i) / (mu0 * r_i_cell * dr)
    # -(E_f - E_{f-1}) / dr = (alpha_f r_f + alpha_{f-1} r_f) B_f - alpha_f r_{f+1} B_{f+1} - alpha_{f-1} r_{f-1} B_{f-1}
    alpha = eta / (_MU0 * r_cells * dr * dr)
    m = nr - 1
    lower = np.zeros(m, dtype=np.float64)
    diag = np.zeros(m, dtype=np.float64)
    upper = np.zeros(m, dtype=np.float64)
    c_bc = np.zeros(m, dtype=np.float64)

    for k in range(m):
        f = k + 1  # face index 1 .. nr-1
        diag[k] = (alpha[f] + alpha[f - 1]) * r_faces[f]
        if k > 0:
            lower[k] = -alpha[f - 1] * r_faces[f - 1]
        if k < m - 1:
            upper[k] = -alpha[f] * r_faces[f + 1]
        else:
            c_bc[k] = -alpha[f] * r_faces[nr] * b_edge

    if scheme == "steady_state":
        b_int = _solve_tridiag(lower, diag, upper, -c_bc)
    else:
        # Start from uniform current density profile B_theta(r) = b_edge * (r / a)
        b_int = b_edge * (r_faces[1:nr] / a_m)
        theta = 0.5 if scheme == "crank_nicolson" else 1.0
        lhs_l = theta * dt_s * lower
        lhs_d = 1.0 + theta * dt_s * diag
        lhs_u = theta * dt_s * upper
        for _ in range(steps):
            rhs = b_int - (1.0 - theta) * dt_s * _tridiag_matvec(lower, diag, upper, b_int) - dt_s * c_bc
            b_int = _solve_tridiag(lhs_l, lhs_d, lhs_u, rhs)

    b_theta = np.zeros(nr + 1, dtype=np.float64)
    b_theta[1:nr] = b_int
    b_theta[nr] = b_edge

    # Exact cell toroidal current density from Ampere's law
    j_phi = (r_faces[1:] * b_theta[1:] - r_faces[:-1] * b_theta[:-1]) / (_MU0 * r_cells * dr)
    cell_cross_area = 2.0 * math.pi * r_cells * dr
    ip_calc = float(np.sum(j_phi * cell_cross_area))
    ampere_rel_err = abs(ip_calc - ip_a) / max(1.0, abs(ip_a))

    # Safety factor q(r) = r * B0 / (R0 * B_theta) on faces 1..nr, and q0 on axis
    q_faces = np.empty(nr + 1, dtype=np.float64)
    q_faces[1:] = (r_faces[1:] * b0_t) / np.maximum(1e-30, r0_m * np.abs(b_theta[1:]))
    j0 = max(1e-30, abs(float(j_phi[0])))
    q0 = float(2.0 * b0_t / (_MU0 * r0_m * j0))
    q_faces[0] = q0

    e_phi = eta * j_phi
    v_loop_core = float(2.0 * math.pi * r0_m * e_phi[0])
    v_loop_edge = float(2.0 * math.pi * r0_m * e_phi[-1])

    return {
        "I_p_MA": ip_ma,
        "I_p_integrated_MA": ip_calc * 1e-6,
        "ampere_conservation_rel_error": ampere_rel_err,
        "q0": q0,
        "q_edge": float(q_faces[-1]),
        "B_theta_edge_T": float(b_edge),
        "j_phi_core_MA_m2": float(j_phi[0] * 1e-6),
        "v_loop_core_V": v_loop_core,
        "v_loop_edge_V": v_loop_edge,
        "q_profile_sample": [float(x) for x in q_faces[:: max(1, nr // 16)]],
    }


def solve_torax_1d_tokamak_transport(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    t0 = time.perf_counter()

    units = _as_str(params.get("units"), "units", default="tokamak_si").lower()
    if units not in ("tokamak_si", "dimensionless"):
        return _fail(f"Unknown units '{units}'; expected 'tokamak_si' or 'dimensionless'")
    k_unit = _KEV_TO_J if units == "tokamak_si" else 1.0
    power_scale = 1e-6 if units == "tokamak_si" else 1.0  # W -> MW (or 1.0 dimensionless)

    scheme = _as_str(
        _pick(params, "scheme", "method", "op", default="crank_nicolson"), "scheme"
    ).lower()
    if scheme not in ("crank_nicolson", "backward_euler", "steady_state"):
        return _fail(
            f"Unknown torax_1d_tokamak_transport scheme '{scheme}'; expected one of: "
            "crank_nicolson, backward_euler, steady_state"
        )

    nr = _as_int(_pick(params, "nr", "Nr", "n_r", "N", default=64), "nr", min_val=MIN_TORAX_NR, max_val=MAX_TORAX_NR)
    steps = _as_int(
        _pick(params, "steps", "n_steps", default=200),
        "steps",
        min_val=1,
        max_val=MAX_TORAX_STEPS,
    )
    a_m = _as_float(_pick(params, "a_m", "a", default=(2.0 if units == "tokamak_si" else 1.0)), "a_m", strictly_positive=True, max_val=50.0)
    r0_m = _as_float(_pick(params, "R0_m", "R0", default=(6.2 if units == "tokamak_si" else 3.0)), "R0_m", strictly_positive=True, max_val=200.0)
    dt = _as_float(params.get("dt"), "dt", default=(0.05 if units == "tokamak_si" else 0.01), strictly_positive=True, max_val=1e4)

    # Plasma density n0 (m^-3 in tokamak_si, or dimensionless), diffusivity chi0 (m^2/s)
    default_n0 = 1.0e20 if units == "tokamak_si" else 1.0
    n0 = _as_float(
        _pick(params, "n0", "n_e0", default=default_n0),
        "n0",
        strictly_positive=True,
        max_val=1e23,
    )
    n_profile_type = _as_str(params.get("n_profile"), "n_profile", default="uniform").lower()
    n_edge_frac = _as_float(params.get("n_edge_frac"), "n_edge_frac", default=0.5, min_val=0.05, max_val=1.0)

    chi0 = _as_float(_pick(params, "chi0", "chi", default=1.0), "chi0", strictly_positive=True, max_val=1e4)
    chi_profile_type = _as_str(params.get("chi_profile"), "chi_profile", default="uniform").lower()
    chi_edge_mult = _as_float(params.get("chi_edge_mult"), "chi_edge_mult", default=2.0, min_val=0.1, max_val=50.0)

    default_tped = 3.0 if units == "tokamak_si" else 1.0
    t_ped = _as_float(
        _pick(params, "T_ped", "T_edge", "T_bc", default=default_tped),
        "T_ped",
        non_negative=True,
        max_val=1e4,
    )
    t_init_core = _as_float(
        params.get("T_init_core"), "T_init_core", default=t_ped, non_negative=True, max_val=1e4
    )

    default_qaux = 2.0e5 if units == "tokamak_si" else 4.0  # 0.20 MW/m^3 in SI, 4.0 in dimensionless
    q_aux0 = _as_float(
        _pick(params, "Q_aux0", "Q_aux", default=default_qaux),
        "Q_aux0",
        non_negative=True,
        max_val=1e12,
    )
    aux_profile = _as_str(params.get("aux_profile"), "aux_profile", default="uniform").lower()
    rho_dep = _as_float(params.get("rho_dep"), "rho_dep", default=0.0, min_val=0.0, max_val=1.0)
    w_dep = _as_float(params.get("w_dep"), "w_dep", default=0.25, strictly_positive=True, max_val=2.0)

    alpha_model = _as_str(params.get("alpha_model"), "alpha_model", default="none").lower()
    rad_model = _as_str(params.get("rad_model"), "rad_model", default="none").lower()
    z_eff = _as_float(params.get("Z_eff"), "Z_eff", default=1.5, min_val=1.0, max_val=20.0)
    evolve_current = _as_bool(
        params.get("evolve_current"), "evolve_current", default=(units == "tokamak_si")
    )
    b0_t = _as_float(params.get("B0_T"), "B0_T", default=5.3, strictly_positive=True, max_val=50.0)
    ip_ma = _as_float(params.get("I_p_MA"), "I_p_MA", default=15.0, strictly_positive=True, max_val=200.0)

    # Radial grid geometry on rho in [0, 1]
    drho = 1.0 / float(nr)
    dr = a_m * drho
    rho_faces = np.linspace(0.0, 1.0, nr + 1)
    rho_cells = (np.arange(nr, dtype=np.float64) + 0.5) * drho
    r_faces = a_m * rho_faces
    r_cells = a_m * rho_cells
    vol_cells = 2.0 * math.pi * math.pi * r0_m * (r_faces[1:] ** 2 - r_faces[:-1] ** 2)
    vol_total = float(np.sum(vol_cells))

    # Density profile on cells and faces
    if n_profile_type == "uniform":
        n_cells = np.full(nr, n0, dtype=np.float64)
        n_faces = np.full(nr + 1, n0, dtype=np.float64)
    elif n_profile_type == "parabolic":
        n_cells = n0 * (n_edge_frac + (1.0 - n_edge_frac) * (1.0 - rho_cells**2))
        n_faces = n0 * (n_edge_frac + (1.0 - n_edge_frac) * (1.0 - rho_faces**2))
    else:
        return _fail(f"Unknown n_profile '{n_profile_type}'; expected 'uniform' or 'parabolic'")

    # Thermal diffusivity profile on faces
    if chi_profile_type == "uniform":
        chi_faces = np.full(nr + 1, chi0, dtype=np.float64)
    elif chi_profile_type == "parabolic":
        chi_faces = chi0 * (1.0 + (chi_edge_mult - 1.0) * (rho_faces**2))
    else:
        return _fail(f"Unknown chi_profile '{chi_profile_type}'; expected 'uniform' or 'parabolic'")

    # Auxiliary heat source profile Q_aux(rho) [W/m^3 or dimensionless]
    if aux_profile == "uniform":
        q_aux = np.full(nr, q_aux0, dtype=np.float64)
    elif aux_profile == "gaussian":
        q_aux = q_aux0 * np.exp(-0.5 * ((rho_cells - rho_dep) / w_dep) ** 2)
    elif aux_profile == "parabolic":
        q_aux = q_aux0 * np.maximum(0.0, 1.0 - rho_cells**2)
    else:
        return _fail(
            f"Unknown aux_profile '{aux_profile}'; expected 'uniform', 'gaussian', or 'parabolic'"
        )

    if alpha_model not in ("none", "bosch_hale"):
        return _fail(f"Unknown alpha_model '{alpha_model}'; expected 'none' or 'bosch_hale'")
    if rad_model not in ("none", "bremsstrahlung"):
        return _fail(f"Unknown rad_model '{rad_model}'; expected 'none' or 'bremsstrahlung'")
    if (alpha_model != "none" or rad_model != "none") and units != "tokamak_si":
        return _fail("alpha_model='bosch_hale' and rad_model='bremsstrahlung' require units='tokamak_si'")

    def eval_sources(t_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_pos = np.maximum(t_vec, 0.0)
        if alpha_model == "bosch_hale":
            sv = _bosch_hale_dt_reactivity(t_pos)
            q_alpha = 0.25 * (n_cells * n_cells) * sv * _ALPHA_ENERGY_J
        else:
            q_alpha = np.zeros(nr, dtype=np.float64)

        if rad_model == "bremsstrahlung":
            q_rad = _BREM_COEFF_SI * z_eff * (n_cells * n_cells) * np.sqrt(t_pos)
        else:
            q_rad = np.zeros(nr, dtype=np.float64)

        return q_aux, q_alpha, q_rad

    # Heat capacity C_i = (3/2) n_i k_unit, thermal conductivity D_f = n_f k_unit chi_f
    cap_cells = 1.5 * n_cells * k_unit
    cap_vol = cap_cells * vol_cells
    d_faces = n_faces * k_unit * chi_faces

    lower, diag, upper, b_bc, g_outer = _torax_build_diffusion_operator(
        a_m, r0_m, d_faces, t_ped, nr
    )

    def boundary_loss(t_vec: np.ndarray) -> float:
        return float(
            g_outer * (3.0 * t_vec[nr - 1] - (1.0 / 3.0) * t_vec[nr - 2] - (8.0 / 3.0) * t_ped)
        )

    def stored_energy(t_vec: np.ndarray) -> float:
        return float(np.sum(cap_vol * t_vec))

    nonlinear = (alpha_model != "none") or (rad_model != "none")

    # Initial condition
    t_vec = t_ped + (t_init_core - t_ped) * (1.0 - rho_cells**2)
    w_init = stored_energy(t_vec)

    cumulative_p_net_dt = 0.0
    cumulative_p_loss_dt = 0.0
    max_step_power_bal_rel = 0.0
    t_end = 0.0
    last_dw_dt = 0.0
    last_p_net = 0.0
    last_p_loss = 0.0
    picard_iters_max = 0

    if scheme == "steady_state":
        t_cur = t_vec.copy()
        for it in range(1, MAX_TORAX_PICARD + 1):
            qa, qal, qrad = eval_sources(t_cur)
            q_net = qa + qal - qrad
            rhs = q_net * vol_cells - b_bc
            t_new = _solve_tridiag(lower, diag, upper, rhs)
            if not np.all(np.isfinite(t_new)):
                return _fail("Non-finite temperature encountered during steady-state solve")
            t_new = np.maximum(t_new, 0.0) if nonlinear else t_new
            diff = float(np.max(np.abs(t_new - t_cur)))
            t_cur = t_new
            picard_iters_max = it
            if not nonlinear or diff < 1e-12 * max(1.0, float(np.max(np.abs(t_cur)))):
                break
        t_vec = t_cur
        qa, qal, qrad = eval_sources(t_vec)
        q_net = qa + qal - qrad
        last_p_net = float(np.sum(q_net * vol_cells))
        last_p_loss = boundary_loss(t_vec)
        last_dw_dt = 0.0
        p_ref_ss = max(1e-12, abs(stored_energy(t_vec)) * chi0 / (a_m * a_m))
        max_step_power_bal_rel = abs(last_p_net - last_p_loss) / max(
            p_ref_ss, abs(last_p_net), abs(last_p_loss)
        )
    else:
        theta = 0.5 if scheme == "crank_nicolson" else 1.0
        lhs_l = theta * dt * lower
        lhs_d = cap_vol + theta * dt * diag
        lhs_u = theta * dt * upper

        for _ in range(steps):
            t_old = t_vec
            qa_old, qal_old, qrad_old = eval_sources(t_old)
            q_net_old = qa_old + qal_old - qrad_old
            base_rhs = (
                cap_vol * t_old
                - (1.0 - theta) * dt * _tridiag_matvec(lower, diag, upper, t_old)
                - dt * b_bc
                + (1.0 - theta) * dt * (q_net_old * vol_cells)
            )
            if not nonlinear:
                rhs = base_rhs + theta * dt * (q_net_old * vol_cells)
                t_new = _solve_tridiag(lhs_l, lhs_d, lhs_u, rhs)
                q_net_new = q_net_old
            else:
                t_iter = t_old.copy()
                q_net_new = q_net_old
                for it in range(1, MAX_TORAX_PICARD + 1):
                    qa_n, qal_n, qrad_n = eval_sources(t_iter)
                    q_net_new = qa_n + qal_n - qrad_n
                    rhs = base_rhs + theta * dt * (q_net_new * vol_cells)
                    t_next = np.maximum(0.0, _solve_tridiag(lhs_l, lhs_d, lhs_u, rhs))
                    diff = float(np.max(np.abs(t_next - t_iter)))
                    t_iter = t_next
                    picard_iters_max = max(picard_iters_max, it)
                    if diff < 1e-12 * max(1.0, float(np.max(np.abs(t_iter)))):
                        break
                t_new = t_iter
                qa_n, qal_n, qrad_n = eval_sources(t_new)
                q_net_new = qa_n + qal_n - qrad_n

            if not np.all(np.isfinite(t_new)):
                return _fail("Non-finite temperature encountered during implicit time stepping")

            # Exact theta-weighted discrete energy balance over step [n, n+1]
            w_old = stored_energy(t_old)
            w_new = stored_energy(t_new)
            dw_dt = (w_new - w_old) / dt
            p_net_step = float(
                np.sum((theta * q_net_new + (1.0 - theta) * q_net_old) * vol_cells)
            )
            p_loss_step = theta * boundary_loss(t_new) + (1.0 - theta) * boundary_loss(t_old)
            step_bal_err = abs(dw_dt - (p_net_step - p_loss_step))
            p_ref_step = max(1e-12, max(abs(w_old), abs(w_new)) * chi0 / (a_m * a_m))
            step_bal_rel = step_bal_err / max(
                p_ref_step, abs(p_net_step), abs(p_loss_step), abs(dw_dt)
            )
            if step_bal_rel > max_step_power_bal_rel:
                max_step_power_bal_rel = step_bal_rel

            cumulative_p_net_dt += p_net_step * dt
            cumulative_p_loss_dt += p_loss_step * dt
            last_dw_dt = dw_dt
            last_p_net = p_net_step
            last_p_loss = p_loss_step
            t_vec = t_new

        t_end = steps * dt

    # Final diagnostics & exact conservation metrics
    qa_f, qal_f, qrad_f = eval_sources(t_vec)
    q_net_f = qa_f + qal_f - qrad_f
    p_aux_tot = float(np.sum(qa_f * vol_cells))
    p_alpha_tot = float(np.sum(qal_f * vol_cells))
    p_rad_tot = float(np.sum(qrad_f * vol_cells))
    p_net_final = float(np.sum(q_net_f * vol_cells))
    p_loss_final = boundary_loss(t_vec)
    w_th = stored_energy(t_vec)

    # Exact quadratic core extrapolation T(rho=0) from cell 0 (0.5*drho) and cell 1 (1.5*drho)
    t_core = float((9.0 * t_vec[0] - t_vec[1]) / 8.0)
    t_vol_avg = float(np.sum(t_vec * vol_cells) / vol_total)

    # Local cellwise steady-state PDE residual ||(L T + b_bc) - Q_net * V|| / ||Q_net * V||
    flux_div = _tridiag_matvec(lower, diag, upper, t_vec) + b_bc
    ss_vec = flux_div - q_net_f * vol_cells
    steady_state_pde_rel = float(
        np.linalg.norm(ss_vec) / max(1e-30, float(np.linalg.norm(q_net_f * vol_cells)), float(np.linalg.norm(flux_div)))
    )

    # Power-balance conservation residual (stepwise & cumulative)
    p_ref_final = max(1e-12, abs(w_th) * chi0 / (a_m * a_m))
    power_bal_abs = abs(last_dw_dt - (last_p_net - last_p_loss))
    power_bal_rel = power_bal_abs / max(p_ref_final, abs(last_p_net), abs(last_p_loss), abs(last_dw_dt))
    if scheme == "steady_state":
        cum_energy_rel = power_bal_rel
    else:
        cum_err = abs((w_th - w_init) - (cumulative_p_net_dt - cumulative_p_loss_dt))
        cum_energy_rel = cum_err / max(
            1e-12, abs(w_th), abs(w_init), abs(cumulative_p_net_dt), abs(cumulative_p_loss_dt)
        )

    # Confinement time tau_E = W_th / P_loss (None if zero-flux isothermal equilibrium)
    tau_e_s: float | None = (
        float(w_th / p_loss_final) if p_loss_final > 1e-10 * p_ref_final else None
    )
    fusion_gain_q = float((5.0 * p_alpha_tot) / p_aux_tot) if p_aux_tot > 0.0 else 0.0

    # Exact analytical parabolic steady-state check when uniform n, chi, Q_aux and no nonlinear sources
    analytical_parabolic_linf: float | None = None
    analytical_t_core: float | None = None
    if (
        n_profile_type == "uniform"
        and chi_profile_type == "uniform"
        and aux_profile == "uniform"
        and not nonlinear
    ):
        d_const = n0 * k_unit * chi0
        delta_t_exact = (q_aux0 * a_m * a_m) / (4.0 * d_const)
        t_exact_cells = t_ped + delta_t_exact * (1.0 - rho_cells**2)
        analytical_t_core = float(t_ped + delta_t_exact)
        analytical_parabolic_linf = float(np.max(np.abs(t_vec - t_exact_cells)))

    current_summary: dict[str, Any] | None = None
    if evolve_current:
        t_for_eta = t_vec if units == "tokamak_si" else np.maximum(t_vec, 0.1)
        current_summary = _torax_evolve_current_profile(
            a_m=a_m,
            r0_m=r0_m,
            b0_t=b0_t,
            ip_ma=ip_ma,
            z_eff=z_eff,
            t_kev=t_for_eta,
            nr=nr,
            dt_s=dt,
            steps=steps,
            scheme=scheme,
        )

    sample_stride = max(1, nr // 16)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    power_bal_ok = max(power_bal_rel, max_step_power_bal_rel, cum_energy_rel) < 1e-8
    current_ok = (
        True
        if current_summary is None
        else (current_summary["ampere_conservation_rel_error"] < 1e-10)
    )
    ss_exact_ok = (
        True
        if (scheme != "steady_state" or analytical_parabolic_linf is None)
        else (analytical_parabolic_linf < 1e-10 * max(1.0, abs(analytical_t_core or 1.0)))
    )

    return {
        "ok": True,
        "mode": "torax_1d_tokamak_transport",
        "units": units,
        "scheme": scheme,
        "nr": nr,
        "steps": 0 if scheme == "steady_state" else steps,
        "dt_s": dt,
        "t_end_s": t_end,
        "a_m": a_m,
        "R0_m": r0_m,
        "plasma_volume_m3": vol_total,
        "T_core": t_core,
        "T_ped": t_ped,
        "T_vol_avg": t_vol_avg,
        "W_th_J": w_th,
        "W_th_MJ": w_th * power_scale,
        "P_aux_W": p_aux_tot,
        "P_aux_MW": p_aux_tot * power_scale,
        "P_alpha_MW": p_alpha_tot * power_scale,
        "P_rad_MW": p_rad_tot * power_scale,
        "P_net_MW": p_net_final * power_scale,
        "P_loss_MW": p_loss_final * power_scale,
        "dW_dt_MW": last_dw_dt * power_scale,
        "tau_E_s": tau_e_s,
        "fusion_gain_Q": fusion_gain_q,
        "power_balance_residual_abs": power_bal_abs,
        "power_balance_residual_rel": power_bal_rel,
        "max_step_power_balance_rel": max_step_power_bal_rel,
        "cumulative_energy_conservation_rel": cum_energy_rel,
        "steady_state_pde_residual_rel": steady_state_pde_rel,
        "analytical_parabolic_T_core": analytical_t_core,
        "analytical_parabolic_linf_error": analytical_parabolic_linf,
        "picard_iters_max": picard_iters_max,
        "current_diffusion": current_summary,
        "rho_sample": [float(x) for x in rho_cells[::sample_stride]],
        "T_profile_sample": [float(x) for x in t_vec[::sample_stride]],
        "solve_time_ms": elapsed_ms,
        "verified": bool(power_bal_ok and current_ok and ss_exact_ok),
    }


# ===========================================================================
# MODE 4: Exact E(3) Equivariance & Conservative Force-Energy Audit
# ===========================================================================
def _generate_atomic_cluster(
    preset: str,
    num_atoms: int,
    spacing: float,
    seed: int,
) -> np.ndarray:
    """Generate a well-separated 3D atomic configuration without overlapping pairs."""
    rng = np.random.default_rng(seed)
    if preset == "diatomic":
        return np.array([[-0.5 * spacing, 0.0, 0.0], [0.5 * spacing, 0.0, 0.0]], dtype=np.float64)
    if preset == "fcc_cluster":
        side = max(2, int(math.ceil((num_atoms / 4.0) ** (1.0 / 3.0))) + 1)
        basis = np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
            dtype=np.float64,
        )
        pts = []
        a_lat = spacing * math.sqrt(2.0)
        for ix in range(side):
            for iy in range(side):
                for iz in range(side):
                    origin = np.array([ix, iy, iz], dtype=np.float64)
                    for b in basis:
                        pts.append((origin + b) * a_lat)
        arr = np.array(pts, dtype=np.float64)
        # Sort by distance from centroid and take num_atoms, add tiny deterministic jitter to break high symmetry
        arr -= np.mean(arr, axis=0)
        order = np.argsort(np.linalg.norm(arr, axis=1))
        chosen = arr[order[:num_atoms]]
        chosen = chosen + rng.uniform(-0.08 * spacing, 0.08 * spacing, size=chosen.shape)
        return chosen
    if preset == "icosahedron_cluster":
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        raw = [
            [0.0, 0.0, 0.0],
            [-1.0, phi, 0.0], [1.0, phi, 0.0], [-1.0, -phi, 0.0], [1.0, -phi, 0.0],
            [0.0, -1.0, phi], [0.0, 1.0, phi], [0.0, -1.0, -phi], [0.0, 1.0, -phi],
            [phi, 0.0, -1.0], [phi, 0.0, 1.0], [-phi, 0.0, -1.0], [-phi, 0.0, 1.0],
        ]
        verts = np.array(raw, dtype=np.float64)
        # Normalize nearest-neighbor distance to spacing (center-to-vertex = sqrt(1+phi^2))
        verts *= spacing / math.sqrt(1.0 + phi * phi)
        if num_atoms <= len(verts):
            chosen = verts[:num_atoms].copy()
        else:
            extra = _generate_atomic_cluster("random_cluster", num_atoms - len(verts), spacing, seed)
            extra += np.array([2.5 * spacing, 0.0, 0.0])
            chosen = np.vstack([verts, extra])
        chosen += rng.uniform(-0.06 * spacing, 0.06 * spacing, size=chosen.shape)
        return chosen
    if preset == "random_cluster":
        pts_list: list[np.ndarray] = []
        radius = spacing * (0.9 * (num_atoms ** (1.0 / 3.0)) + 0.8)
        min_d = 0.85 * spacing
        for _ in range(num_atoms * 400):
            if len(pts_list) >= num_atoms:
                break
            cand = rng.uniform(-radius, radius, size=3)
            if all(float(np.linalg.norm(cand - p)) >= min_d for p in pts_list):
                pts_list.append(cand)
        if len(pts_list) < num_atoms:
            # Fallback deterministic cubic lattice with small jitter
            side = int(math.ceil(num_atoms ** (1.0 / 3.0)))
            pts_list = []
            for ix in range(side):
                for iy in range(side):
                    for iz in range(side):
                        if len(pts_list) < num_atoms:
                            pts_list.append(
                                np.array([ix, iy, iz], dtype=np.float64) * spacing
                                + rng.uniform(-0.08 * spacing, 0.08 * spacing, size=3)
                            )
        arr = np.array(pts_list[:num_atoms], dtype=np.float64)
        arr -= np.mean(arr, axis=0)
        return arr
    raise ValueError(
        f"Unknown cluster preset '{preset}'; expected: fcc_cluster, icosahedron_cluster, "
        "random_cluster, diatomic"
    )


def _sample_haar_o3(rng: np.random.Generator, *, improper: bool) -> np.ndarray:
    """Sample an exact Haar-distributed orthogonal matrix R in SO(3) or O(3)\\SO(3)."""
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q * d[None, :]
    det = float(np.linalg.det(q))
    if (not improper and det < 0.0) or (improper and det > 0.0):
        q[:, 0] = -q[:, 0]
    return q


def _build_interatomic_evaluator(
    potential: str,
    params: dict[str, Any],
    n_atoms: int,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Build exact analytical (energy, forces) evaluator for the requested potential."""
    break_rot = _as_float(params.get("break_rotation_eps"), "break_rotation_eps", default=0.0, min_val=-1e4, max_val=1e4)
    break_trans = _as_float(params.get("break_translation_eps"), "break_translation_eps", default=0.0, min_val=-1e4, max_val=1e4)
    break_cons = _as_float(params.get("break_conservative_eps"), "break_conservative_eps", default=0.0, min_val=-1e4, max_val=1e4)

    eps_lj = _as_float(params.get("epsilon"), "epsilon", default=1.0, strictly_positive=True, max_val=1e4)
    sigma_lj = _as_float(params.get("sigma"), "sigma", default=1.0, strictly_positive=True, max_val=1e3)
    d_e = _as_float(params.get("D_e"), "D_e", default=1.5, strictly_positive=True, max_val=1e4)
    alpha_m = _as_float(params.get("alpha"), "alpha", default=1.6, strictly_positive=True, max_val=1e3)
    r_e = _as_float(params.get("r_e"), "r_e", default=1.2, strictly_positive=True, max_val=1e3)

    lam3 = _as_float(params.get("lambda_3body"), "lambda_3body", default=2.0, non_negative=True, max_val=1e4)
    gamma3 = _as_float(params.get("gamma_3body"), "gamma_3body", default=0.8, strictly_positive=True, max_val=1e2)
    cos_theta0 = _as_float(params.get("cos_theta0"), "cos_theta0", default=-1.0 / 3.0, min_val=-1.0, max_val=1.0)

    kappa = _as_float(params.get("kappa"), "kappa", default=0.8, non_negative=True, max_val=1e2)
    rep_a = _as_float(params.get("repulsion_A"), "repulsion_A", default=5.0, non_negative=True, max_val=1e4)
    rep_rho = _as_float(params.get("repulsion_rho"), "repulsion_rho", default=0.4, strictly_positive=True, max_val=1e2)

    # Optional per-atom charges (for coulomb_screened)
    charges_raw = params.get("charges")
    if charges_raw is not None:
        charges = np.array(
            _as_float_list(charges_raw, "charges", expected_len=n_atoms, max_abs=1e3),
            dtype=np.float64,
        )
    else:
        charges = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_atoms)], dtype=np.float64)

    # Optional custom structured polynomial pair terms: [[c_k, p_k], ...] => sum_k c_k * r^(p_k)
    poly_terms: list[tuple[float, float]] = []
    if potential == "custom_polynomial_pair":
        raw_terms = params.get("poly_terms")
        if raw_terms is None:
            poly_terms = [(1.0, -8.0), (-2.0, -4.0), (0.05, 2.0)]
        else:
            if not isinstance(raw_terms, (list, tuple)) or len(raw_terms) < 1 or len(raw_terms) > MAX_POLY_TERMS:
                raise ValueError(f"poly_terms must be a list of 1..{MAX_POLY_TERMS} [coeff, power] pairs")
            for idx, term in enumerate(raw_terms):
                if not isinstance(term, (list, tuple)) or len(term) != 2:
                    raise ValueError(f"poly_terms[{idx}] must be a [coeff, power] pair")
                c_k = _as_float(term[0], f"poly_terms[{idx}][0]", min_val=-1e6, max_val=1e6)
                p_k = _as_float(term[1], f"poly_terms[{idx}][1]", min_val=-24.0, max_val=12.0)
                poly_terms.append((c_k, p_k))

    def eval_ef(pos: np.ndarray) -> tuple[float, np.ndarray]:
        n = pos.shape[0]
        # Pairwise displacement tensor diff[i, j] = r_i - r_j
        diff = pos[:, None, :] - pos[None, :, :]
        r2 = np.sum(diff * diff, axis=-1)
        np.fill_diagonal(r2, 1.0)
        if np.any(r2 <= 1e-12):
            raise ValueError("Coincident or near-overlapping atoms detected (r_ij <= 1e-6)")
        r = np.sqrt(r2)
        iu, ju = np.triu_indices(n, k=1)
        r_pair = r[iu, ju]

        energy = 0.0
        # Pairwise scalar factor s_ij = -(du/dr) / r so F_i = sum_j s_ij * (r_i - r_j)
        s_pair = np.zeros_like(r_pair)

        if potential == "lennard_jones":
            inv_r = sigma_lj / r_pair
            inv_r2 = inv_r * inv_r
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            inv_r12 = inv_r6 * inv_r6
            energy += float(np.sum(4.0 * eps_lj * (inv_r12 - inv_r6)))
            s_pair = (24.0 * eps_lj / (r_pair * r_pair)) * (2.0 * inv_r12 - inv_r6)

        elif potential == "morse":
            ex = np.exp(-alpha_m * (r_pair - r_e))
            one_m_ex = 1.0 - ex
            energy += float(np.sum(d_e * one_m_ex * one_m_ex))
            du_dr = 2.0 * d_e * alpha_m * one_m_ex * ex
            s_pair = -du_dr / r_pair

        elif potential == "coulomb_screened":
            qq = charges[iu] * charges[ju]
            ekr = np.exp(-kappa * r_pair)
            erho = np.exp(-r_pair / rep_rho)
            energy += float(np.sum(qq * ekr / r_pair + rep_a * erho))
            du_dr = -qq * ekr * (1.0 / (r_pair * r_pair) + kappa / r_pair) - (rep_a / rep_rho) * erho
            s_pair = -du_dr / r_pair

        elif potential == "custom_polynomial_pair":
            du_dr = np.zeros_like(r_pair)
            for c_k, p_k in poly_terms:
                energy += float(np.sum(c_k * (r_pair ** p_k)))
                if p_k != 0.0:
                    du_dr += c_k * p_k * (r_pair ** (p_k - 1.0))
            s_pair = -du_dr / r_pair

        elif potential == "stillinger_weber_3body":
            # 2-body Morse backbone + exact 3-body angular E(3)-invariant term
            ex = np.exp(-alpha_m * (r_pair - r_e))
            one_m_ex = 1.0 - ex
            energy += float(np.sum(d_e * one_m_ex * one_m_ex))
            du_dr = 2.0 * d_e * alpha_m * one_m_ex * ex
            s_pair = -du_dr / r_pair
        else:
            raise ValueError(
                f"Unknown potential '{potential}'; expected one of: lennard_jones, morse, "
                "stillinger_weber_3body, coulomb_screened, custom_polynomial_pair"
            )

        s_mat = np.zeros((n, n), dtype=np.float64)
        s_mat[iu, ju] = s_pair
        s_mat[ju, iu] = s_pair
        forces = np.sum(s_mat[:, :, None] * diff, axis=1)

        # Add exact 3-body angular energy & conservative analytical forces for Stillinger-Weber
        if potential == "stillinger_weber_3body" and n >= 3:
            for i in range(n):
                for j in range(n):
                    if j == i:
                        continue
                    v_ij = pos[j] - pos[i]
                    r_ij = float(np.linalg.norm(v_ij))
                    u_ij = v_ij / r_ij
                    for k in range(j + 1, n):
                        if k == i:
                            continue
                        v_ik = pos[k] - pos[i]
                        r_ik = float(np.linalg.norm(v_ik))
                        u_ik = v_ik / r_ik
                        cos_th = float(np.dot(u_ij, u_ik))
                        dc = cos_th - cos_theta0
                        w = lam3 * math.exp(-gamma3 * (r_ij + r_ik))
                        e3 = w * dc * dc
                        energy += e3

                        # Exact gradient wrt v_ij = r_j - r_i and v_ik = r_k - r_i
                        # d(w)/d(v_ij) = -gamma3 * w * u_ij
                        # d(cos_th)/d(v_ij) = (u_ik - cos_th * u_ij) / r_ij
                        de_dvij = (
                            (-gamma3 * e3) * u_ij
                            + (2.0 * w * dc / r_ij) * (u_ik - cos_th * u_ij)
                        )
                        de_dvik = (
                            (-gamma3 * e3) * u_ik
                            + (2.0 * w * dc / r_ik) * (u_ij - cos_th * u_ik)
                        )
                        # F_j = -dE/dr_j = -dE/dv_ij, F_k = -dE/dv_ik, F_i = +dE/dv_ij + dE/dv_ik
                        forces[j] -= de_dvij
                        forces[k] -= de_dvik
                        forces[i] += de_dvij + de_dvik

        # Optional symmetry-breaking diagnostic perturbations (to prove audit discriminates real bugs!)
        if break_rot != 0.0:
            # Anisotropic lab-frame external quadrupole field along x-axis (breaks SO(3)/O(3), still conservative)
            dx = pos[:, 0] - np.mean(pos[:, 0])
            energy += float(0.5 * break_rot * np.sum(dx * dx))
            forces[:, 0] -= break_rot * dx
        if break_trans != 0.0:
            # Lab-frame anchored harmonic trap (breaks translation invariance & Newton 3rd law!)
            anchor = np.array([1.0, 0.5, -0.25], dtype=np.float64)
            shifted = pos - anchor[None, :]
            energy += float(0.5 * break_trans * np.sum(shifted * shifted))
            forces -= break_trans * shifted
        if break_cons != 0.0:
            # Non-conservative rotational curl force F_nc = eps * (-y, x, 0) (breaks F = -grad E & torque=0!)
            forces[:, 0] += -break_cons * pos[:, 1]
            forces[:, 1] += break_cons * pos[:, 0]

        return float(energy), forces

    return eval_ef


def solve_e3_equivariance_force_audit(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params)
    t0 = time.perf_counter()

    potential = _as_str(
        _pick(params, "potential", "op", default="lennard_jones"), "potential"
    ).lower()
    preset = _as_str(params.get("preset"), "preset", default="icosahedron_cluster").lower()
    num_transforms = _as_int(
        params.get("num_transforms"), "num_transforms", default=8, min_val=2, max_val=MAX_TRANSFORMS
    )
    seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
    fd_step = _as_float(params.get("fd_step"), "fd_step", default=1e-4, min_val=1e-6, max_val=1e-2)
    spacing = _as_float(params.get("spacing"), "spacing", default=1.18, strictly_positive=True, max_val=1e2)

    pos_raw = params.get("positions")
    if pos_raw is not None:
        if not isinstance(pos_raw, (list, tuple)) or len(pos_raw) < MIN_ATOMS or len(pos_raw) > MAX_ATOMS:
            return _fail(f"Parameter 'positions' must contain between {MIN_ATOMS} and {MAX_ATOMS} 3D points")
        pos_list = []
        for idx, pt in enumerate(pos_raw):
            pos_list.append(_as_float_list(pt, f"positions[{idx}]", expected_len=3, max_abs=1e5))
        positions = np.array(pos_list, dtype=np.float64)
        n_atoms = positions.shape[0]
        preset = "custom"
    else:
        default_n = 2 if preset == "diatomic" else (8 if potential == "stillinger_weber_3body" else 13)
        max_n = 24 if potential == "stillinger_weber_3body" else MAX_ATOMS
        n_atoms = _as_int(
            _pick(params, "num_atoms", "n_atoms", "N", default=default_n),
            "num_atoms",
            min_val=MIN_ATOMS,
            max_val=max_n,
        )
        positions = _generate_atomic_cluster(preset, n_atoms, spacing, seed)

    if potential == "stillinger_weber_3body" and n_atoms > 24:
        return _fail("stillinger_weber_3body is capped at num_atoms <= 24 for O(N^3) latency safety")

    eval_ef = _build_interatomic_evaluator(potential, params, n_atoms)
    e0, f0 = eval_ef(positions)

    rng = np.random.default_rng(seed + 1009)

    # 1. Exact E(3) transformation audit: alternating proper SO(3) and improper O(3) + translation
    max_e_abs = 0.0
    max_e_rel = 0.0
    max_f_abs = 0.0
    max_f_rel = 0.0
    max_so3_e_abs = 0.0
    max_so3_f_abs = 0.0
    max_o3_improper_e_abs = 0.0
    max_o3_improper_f_abs = 0.0
    max_trans_e_abs = 0.0
    max_trans_f_abs = 0.0
    max_r_orthog_err = 0.0

    e_scale = max(1.0, abs(e0))
    f_scale = max(1.0, float(np.max(np.abs(f0))))

    # Pure translation probe
    t_only = rng.uniform(-5.0, 5.0, size=3)
    e_tr, f_tr = eval_ef(positions + t_only[None, :])
    max_trans_e_abs = abs(e_tr - e0)
    max_trans_f_abs = float(np.max(np.abs(f_tr - f0)))

    for idx in range(num_transforms):
        improper = (idx % 2 == 1)
        r_mat = _sample_haar_o3(rng, improper=improper)
        orth_err = float(np.linalg.norm(r_mat.T @ r_mat - np.eye(3), ord="fro"))
        max_r_orthog_err = max(max_r_orthog_err, orth_err)
        t_vec = rng.uniform(-10.0, 10.0, size=3)

        # Transform: r'_i = R r_i + t  =>  X' = X R^T + t
        pos_t = positions @ r_mat.T + t_vec[None, :]
        e_t, f_t = eval_ef(pos_t)
        f_expected = f0 @ r_mat.T

        de = abs(e_t - e0)
        df = float(np.max(np.abs(f_t - f_expected)))
        max_e_abs = max(max_e_abs, de)
        max_e_rel = max(max_e_rel, de / e_scale)
        max_f_abs = max(max_f_abs, df)
        max_f_rel = max(max_f_rel, df / f_scale)

        if improper:
            max_o3_improper_e_abs = max(max_o3_improper_e_abs, de)
            max_o3_improper_f_abs = max(max_o3_improper_f_abs, df)
        else:
            max_so3_e_abs = max(max_so3_e_abs, de)
            max_so3_f_abs = max(max_so3_f_abs, df)

    # 2. Permutation equivariance check (skip charge-reordering mismatch on heterogeneous coulomb_screened)
    perm_e_abs: float | None = None
    perm_f_abs: float | None = None
    if potential != "coulomb_screened":
        perm = rng.permutation(n_atoms)
        e_p, f_p = eval_ef(positions[perm])
        perm_e_abs = abs(e_p - e0)
        perm_f_abs = float(np.max(np.abs(f_p - f0[perm])))

    # 3. 4th-order Richardson extrapolated central finite-difference conservative force audit
    f_fd4 = np.zeros_like(f0)
    h1 = fd_step
    h2 = 0.5 * fd_step
    for i in range(n_atoms):
        for alpha in range(3):
            pos_p1 = positions.copy()
            pos_m1 = positions.copy()
            pos_p1[i, alpha] += h1
            pos_m1[i, alpha] -= h1
            ep1, _ = eval_ef(pos_p1)
            em1, _ = eval_ef(pos_m1)
            d1 = (ep1 - em1) / (2.0 * h1)

            pos_p2 = positions.copy()
            pos_m2 = positions.copy()
            pos_p2[i, alpha] += h2
            pos_m2[i, alpha] -= h2
            ep2, _ = eval_ef(pos_p2)
            em2, _ = eval_ef(pos_m2)
            d2 = (ep2 - em2) / (2.0 * h2)

            # 4th-order Richardson extrapolation for -dE/dx
            f_fd4[i, alpha] = -(4.0 * d2 - d1) / 3.0

    fd_err_mat = f0 - f_fd4
    conservative_linf_abs = float(np.max(np.abs(fd_err_mat)))
    conservative_linf_rel = conservative_linf_abs / f_scale
    conservative_rmse = float(math.sqrt(float(np.mean(fd_err_mat * fd_err_mat))))

    # 4. Closed-loop work conservation: oint_gamma F . dX = 0 along a smooth 3D circular loop on atom 0
    # Wait: for a non-conservative force F_nc = eps*(-y, x, 0), oint F . dr = 2*pi*eps*R_loop^2 != 0!
    n_loop = 32
    r_loop = 0.05 * spacing
    angles = np.linspace(0.0, 2.0 * math.pi, n_loop, endpoint=False)
    dtheta = 2.0 * math.pi / float(n_loop)
    loop_work = 0.0
    for th in angles:
        pos_l = positions.copy()
        pos_l[0, 0] += r_loop * math.cos(th)
        pos_l[0, 1] += r_loop * math.sin(th)
        _, f_l = eval_ef(pos_l)
        # Tangent vector dr/dtheta = (-r_loop sin(th), r_loop cos(th), 0)
        tang_x = -r_loop * math.sin(th)
        tang_y = r_loop * math.cos(th)
        loop_work += (f_l[0, 0] * tang_x + f_l[0, 1] * tang_y) * dtheta
    closed_loop_work_abs = abs(loop_work)

    # 5. Newton's 3rd Law & Noether Conservation: zero net force (base + translated) & zero net torque
    net_force = np.sum(f0, axis=0)
    net_force_norm = float(np.linalg.norm(net_force))
    net_force_tr_norm = float(np.linalg.norm(np.sum(f_tr, axis=0)))
    net_force_rel = max(net_force_norm, net_force_tr_norm) / f_scale

    torques = np.cross(positions, f0)
    net_torque = np.sum(torques, axis=0)
    net_torque_norm = float(np.linalg.norm(net_torque))
    r_scale = max(1.0, float(np.max(np.linalg.norm(positions, axis=1))))
    net_torque_rel = net_torque_norm / (f_scale * r_scale)

    # 6. Virial tensor symmetry W = sum_i r_i (x) F_i  =>  W - W^T = 0 iff zero net torque
    virial = positions.T @ f0
    virial_asym_linf = float(np.max(np.abs(virial - virial.T)))

    # Strict pass thresholds
    tol_e3 = 1e-11
    tol_fd = 1e-8
    tol_loop = 1e-9

    energy_invariant = bool(max_e_rel < tol_e3 and (max_trans_e_abs / e_scale) < tol_e3)
    force_equivariant = bool(max_f_rel < tol_e3 and (max_trans_f_abs / f_scale) < tol_e3)
    perm_equivariant = bool(
        True
        if perm_e_abs is None
        else ((perm_e_abs / e_scale) < tol_e3 and (perm_f_abs / f_scale) < tol_e3)
    )
    e3_equivariant = bool(energy_invariant and force_equivariant and perm_equivariant)
    conservative_verified = bool(conservative_linf_rel < tol_fd)
    zero_net_force_verified = bool(net_force_rel < tol_e3)
    zero_net_torque_verified = bool(net_torque_rel < tol_e3 and virial_asym_linf < tol_e3 * f_scale * r_scale)
    closed_loop_verified = bool(closed_loop_work_abs < tol_loop * f_scale * r_loop)
    all_passed = bool(
        e3_equivariant
        and conservative_verified
        and zero_net_force_verified
        and zero_net_torque_verified
        and closed_loop_verified
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "mode": "e3_equivariance_force_audit",
        "potential": potential,
        "preset": preset,
        "num_atoms": n_atoms,
        "num_transforms": num_transforms,
        "energy_base": e0,
        "force_linf_norm": float(np.max(np.abs(f0))),
        "max_rotation_orthogonality_err": max_r_orthog_err,
        "e3_energy_max_abs_err": max_e_abs,
        "e3_energy_max_rel_err": max_e_rel,
        "e3_force_max_abs_err": max_f_abs,
        "e3_force_max_rel_err": max_f_rel,
        "so3_proper_energy_max_abs_err": max_so3_e_abs,
        "so3_proper_force_max_abs_err": max_so3_f_abs,
        "o3_improper_energy_max_abs_err": max_o3_improper_e_abs,
        "o3_improper_force_max_abs_err": max_o3_improper_f_abs,
        "translation_energy_abs_err": max_trans_e_abs,
        "translation_force_abs_err": max_trans_f_abs,
        "permutation_energy_abs_err": perm_e_abs,
        "permutation_force_abs_err": perm_f_abs,
        "conservative_fd4_max_abs_err": conservative_linf_abs,
        "conservative_fd4_max_rel_err": conservative_linf_rel,
        "conservative_fd4_rmse": conservative_rmse,
        "closed_loop_work_abs": closed_loop_work_abs,
        "net_force_vector": [float(x) for x in net_force],
        "net_force_norm": net_force_norm,
        "net_force_rel": net_force_rel,
        "net_torque_vector": [float(x) for x in net_torque],
        "net_torque_norm": net_torque_norm,
        "net_torque_rel": net_torque_rel,
        "virial_asymmetry_linf": virial_asym_linf,
        "invariants": {
            "energy_invariant": energy_invariant,
            "force_equivariant": force_equivariant,
            "permutation_equivariant": perm_equivariant,
            "e3_equivariant": e3_equivariant,
            "conservative_force_verified": conservative_verified,
            "closed_loop_work_zero": closed_loop_verified,
            "zero_net_force_newton3": zero_net_force_verified,
            "zero_net_torque_noether": zero_net_torque_verified,
        },
        "e3_equivariant": e3_equivariant,
        "conservative_force_verified": conservative_verified,
        "all_invariants_passed": all_passed,
        "verified": all_passed,
        "solve_time_ms": elapsed_ms,
    }


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_leray_mhd_torax_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "spectral_leray_project":
            return _finalize_result(solve_spectral_leray_project(params))
        if m == "sprann_least_squares_pde":
            return _finalize_result(solve_sprann_least_squares_pde(params))
        if m == "torax_1d_tokamak_transport":
            return _finalize_result(solve_torax_1d_tokamak_transport(params))
        if m == "e3_equivariance_force_audit":
            return _finalize_result(solve_e3_equivariance_force_audit(params))
        return _fail(
            f"Unknown leray_mhd_torax_oracle mode '{m}'; expected one of: "
            "spectral_leray_project, sprann_least_squares_pde, "
            "torax_1d_tokamak_transport, e3_equivariance_force_audit"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_leray_mhd_torax_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_leray_mhd_torax_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Auto-discovery alias for lab fuzzer & catalog runners
run_tool = run_leray_mhd_torax_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end invariant verification across all 4 physics modes."""
    leray_2d = tool_leray_mhd_torax_oracle(
        "spectral_leray_project",
        {"dim": 2, "N": 32, "field_type": "mhd_orszag_tang_perturbed", "curl_free_amp": 0.6},
    )
    leray_3d = tool_leray_mhd_torax_oracle(
        "spectral_leray_project",
        {"dim": 3, "N": 16, "field_type": "abc_beltrami_perturbed", "curl_free_amp": 0.4},
    )
    sprann_2d = tool_leray_mhd_torax_oracle(
        "sprann_least_squares_pde",
        {"problem": "poisson_2d", "benchmark": "sin_sin", "num_features": 320, "n_colloc_axis": 24, "seed": 42},
    )
    sprann_mhd = tool_leray_mhd_torax_oracle(
        "sprann_least_squares_pde",
        {"problem": "mhd_streamfunction_curl", "benchmark": "soloviev_flux", "num_features": 320, "n_colloc_axis": 24, "seed": 42},
    )
    torax_ss = tool_leray_mhd_torax_oracle(
        "torax_1d_tokamak_transport",
        {"scheme": "steady_state", "units": "tokamak_si", "nr": 64, "evolve_current": True},
    )
    torax_burn = tool_leray_mhd_torax_oracle(
        "torax_1d_tokamak_transport",
        {
            "scheme": "crank_nicolson",
            "units": "tokamak_si",
            "nr": 64,
            "steps": 120,
            "dt": 0.05,
            "alpha_model": "bosch_hale",
            "rad_model": "bremsstrahlung",
            "Q_aux0": 1.5e5,
            "evolve_current": True,
        },
    )
    e3_lj = tool_leray_mhd_torax_oracle(
        "e3_equivariance_force_audit",
        {"potential": "lennard_jones", "preset": "icosahedron_cluster", "num_atoms": 13, "num_transforms": 8, "seed": 42},
    )
    e3_sw = tool_leray_mhd_torax_oracle(
        "e3_equivariance_force_audit",
        {"potential": "stillinger_weber_3body", "preset": "fcc_cluster", "num_atoms": 8, "num_transforms": 8, "seed": 7},
    )

    checks = {
        "leray_2d_mhd_exact": bool(leray_2d.get("ok") and leray_2d.get("verified")),
        "leray_3d_beltrami_exact": bool(leray_3d.get("ok") and leray_3d.get("verified")),
        "sprann_2d_poisson_lt_1e6": bool(sprann_2d.get("ok") and sprann_2d.get("verified")),
        "sprann_mhd_curl_divfree": bool(sprann_mhd.get("ok") and sprann_mhd.get("verified")),
        "torax_steady_parabolic_exact": bool(torax_ss.get("ok") and torax_ss.get("verified")),
        "torax_burning_cn_conserved": bool(torax_burn.get("ok") and torax_burn.get("verified")),
        "e3_lennard_jones_exact": bool(e3_lj.get("ok") and e3_lj.get("all_invariants_passed")),
        "e3_stillinger_weber_3body_exact": bool(e3_sw.get("ok") and e3_sw.get("all_invariants_passed")),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "leray_mhd_torax_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "leray_2d_div_linf": leray_2d.get("div_projected_linf"),
                "leray_2d_pythagorean_rel": leray_2d.get("pythagorean_energy_residual_rel"),
                "leray_3d_div_linf": leray_3d.get("div_projected_linf"),
                "sprann_2d_pde_res_linf": sprann_2d.get("pde_residual_linf"),
                "sprann_2d_solve_ms": sprann_2d.get("solve_time_ms"),
                "sprann_mhd_pde_res_linf": sprann_mhd.get("pde_residual_linf"),
                "sprann_mhd_div_linf": sprann_mhd.get("divergence_analytical_linf"),
                "torax_ss_T_core_keV": torax_ss.get("T_core"),
                "torax_ss_parabolic_err": torax_ss.get("analytical_parabolic_linf_error"),
                "torax_burn_power_bal_rel": torax_burn.get("max_step_power_balance_rel"),
                "torax_burn_tau_E_s": torax_burn.get("tau_E_s"),
                "torax_burn_W_th_MJ": torax_burn.get("W_th_MJ"),
                "e3_lj_energy_rel": e3_lj.get("e3_energy_max_rel_err"),
                "e3_lj_force_rel": e3_lj.get("e3_force_max_rel_err"),
                "e3_lj_fd4_rel": e3_lj.get("conservative_fd4_max_rel_err"),
                "e3_lj_net_force": e3_lj.get("net_force_norm"),
                "e3_lj_net_torque": e3_lj.get("net_torque_norm"),
                "e3_sw_fd4_rel": e3_sw.get("conservative_fd4_max_rel_err"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="leray_mhd_torax_oracle",
        description=(
            "Wave 18 Tool #66: SP-RaNN, Exact Spectral Helmholtz-Leray Projection, "
            "1D TORAX Tokamak Transport & E(3) Equivariance Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 modes.")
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
        print(json.dumps(OPENAI_LERAY_MHD_TORAX_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 18 Tool #66 Leray/SP-RaNN/TORAX/E(3) Oracle DEMO] "
                f"Leray2D_div={s['leray_2d_div_linf']:.2e} "
                f"Pyth={s['leray_2d_pythagorean_rel']:.2e} | "
                f"SP-RaNN_2D={s['sprann_2d_pde_res_linf']:.2e} ({s['sprann_2d_solve_ms']:.1f}ms) | "
                f"SP-RaNN_MHD={s['sprann_mhd_pde_res_linf']:.2e} (div={s['sprann_mhd_div_linf']:.2e}) | "
                f"TORAX_T0={s['torax_ss_T_core_keV']:.2f}keV "
                f"ParErr={s['torax_ss_parabolic_err']:.2e} "
                f"PBal={s['torax_burn_power_bal_rel']:.2e} | "
                f"E3_E={s['e3_lj_energy_rel']:.2e} E3_F={s['e3_lj_force_rel']:.2e} "
                f"FD4={s['e3_lj_fd4_rel']:.2e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_leray_mhd_torax_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
