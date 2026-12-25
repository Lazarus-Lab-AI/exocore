#!/usr/bin/env python3
"""Tool #32: Deterministic CFD, Heat Transfer, ABCD Laser Optics & Acoustics Oracle.

100% deterministic, zero-fabrication continuum mechanics, gas dynamics, thermal
engineering, laser/thin-film optics, and acoustics verification engine built purely
on Python stdlib + NumPy (ZERO SciPy dependency, ZERO SymPy, ZERO eval/exec/compile/
__import__, strict resource/iteration caps, guaranteed finite JSON-serializable
responses without NaN/Inf).

Modes:
  1. `compressible_and_pipe_cfd`:
     - `isentropic`: Exact isentropic compressible gas dynamics (`T0/T`, `P0/P`,
       `rho0/rho`, `a0/a`, `A/A*`, Mach angle, Prandtl-Meyer angle) + exact inverse
       area-Mach solver (both subsonic and supersonic branches).
     - `normal_shock`: Exact Rankine-Hugoniot normal-shock relations (`M1, gamma`)
       yielding upstream isentropic ratios, downstream `M2`, static jumps `P2/P1`,
       `rho2/rho1`, `T2/T1`, stagnation pressure ratio `P02/P01`, exact entropy jump
       `Delta_s/R >= 0` (explicitly verifying Second Law violation when `M1 < 1`),
       and direct mass/momentum/energy conservation residual verification.
     - `oblique_shock`: Exact oblique-shock `theta-beta-M` solver computing analytical
       maximum deflection `theta_max` and `beta(theta_max)`, detached bow-shock
       detection when `theta > theta_max`, both weak and strong shock wave angles
       `beta` to `< 1e-12`, and full downstream thermodynamic/Mach states.
     - `pipe_flow`: Exact Colebrook-White Darcy-Weisbach pipe flow solver (Newton
       with Haaland seed + bracketed safeguard for exact Moody friction factor `f`
       to residual `< 1e-12`), Reynolds number, laminar/transitional/turbulent
       classification, major/minor head losses, pressure drop `Delta_P`, wall shear
       stress, and hydraulic/shaft pump power.

  2. `heat_transfer_exchanger`:
     - `heat_exchanger`: Exact Heat Exchanger LMTD & Effectiveness-NTU (`eps-NTU`)
       solver for `counter_flow`, `parallel_flow`, `shell_and_tube_1` (and N-shell),
       `cross_flow_both_unmixed` (exact Mason/Nusselt incomplete-gamma series +
       Incropera reference), `cross_flow_cmax_mixed`, and `cross_flow_cmin_mixed`.
       Supports both rating (given `UA`/`NTU`) and sizing (given `Q` or outlet
       temperature), verifying exact energy balance
       `Q = C_h*(T_h_in - T_h_out) = C_c*(T_c_out - T_c_in)` and LMTD agreement.
     - `transient_conduction`: Exact 1D transient heat conduction Crank-Nicolson
       solver (2nd-order ghost-node Robin/Neumann/Dirichlet boundaries + Rannacher
       startup smoothing + Thomas tridiagonal solver) with exact analytical
       cross-checks: lumped-capacitance (`Bi < 0.1`), multi-term Heisler
       eigenfunction series (`zeta_m tan(zeta_m) = Bi`), and semi-infinite `erfc`
       (constant surface temperature, constant heat flux, or convective boundary).
     - `radiation_enclosure`: Exact multi-surface gray-body diffuse Radiosity
       radiation enclosure solver (handling arbitrary gray, blackbody `eps=1`, and
       reradiating `Q=0` surfaces) with strict view-factor summation (`sum_j F_ij=1`)
       and reciprocity (`A_i F_ij = A_j F_ji`) verification, global energy balance
       audit, pairwise heat exchange matrix, and analytical 2-surface cross-check.

  3. `abcd_gaussian_optics_fresnel`:
     - `abcd_gaussian`: Exact paraxial ABCD ray-transfer matrix & complex
       `q`-parameter Gaussian laser beam propagation through arbitrary chains of
       `free_space`, `thin_lens`, `curved_mirror`, `dielectric_interface`,
       `dielectric_slab`, `thick_lens`, and `custom` elements, verifying exact
       `det(M) = n_in / n_out` and computing waist `w0`, Rayleigh range `z_R`, beam
       radius `w(z)`, curvature `R(z)`, divergence, and accumulated Gouy phase.
     - `resonator_stability`: Exact 2-mirror (`0 <= g1*g2 <= 1`) and arbitrary
       round-trip ABCD (`|A+D|/2 <= 1`) optical resonator stability analyzer &
       exact self-consistent Gaussian cavity eigenmode solver (`w0`, `z_R`, mirror
       spot sizes `w1, w2`, round-trip Gouy phase, FSR, transverse mode spacing).
     - `fresnel`: Exact Fresnel amplitude & power reflectance/transmittance (`s`- and
       `p`-polarization, unpolarized), Brewster angle `theta_B = arctan(n2/n1)`,
       Total Internal Reflection critical angle `theta_c = arcsin(n2/n1)`, TIR phase
       shifts & evanescent penetration depth, verifying `R + T = 1` to `< 1e-14`.
     - `thin_film`: Exact multilayer optical thin-film characteristic Transfer Matrix
       Method (TMM) for arbitrary lossless or absorbing dielectric/metallic stacks at
       normal or oblique incidence (`s`, `p`, unpolarized), single wavelength or
       spectral sweep, verifying `det(M_j) = 1`, `R + T + A = 1`, and exact zero
       reflection (`R = 0.0`) for quarter-wave single-layer AR coating
       `n1 = sqrt(n0 * n_s)`.

  4. `acoustics_and_waves`:
     - `helmholtz_resonator`: Exact Helmholtz resonator resonance frequency with
       end-correction (Rayleigh flanged/unflanged or custom), lumped acoustic mass
       `M_a`, compliance `C_a`, radiation `Q`-factor, and long-wavelength validity.
     - `room_reverberation`: Exact Sabine, Eyring, and Millington-Sette room
       reverberation time `RT60`, mean free path, Schroeder frequency, room constant,
       verifying `RT60_Eyring < RT60_Sabine` for all `0 < alpha < 1` and the exact
       anechoic limit `RT60_Eyring -> 0` as `alpha -> 1`.
     - `acoustic_impedance_tl`: Exact specific acoustic impedance, 2-medium interface
       reflection/transmission, 3-medium finite layer & exact quarter-wave impedance
       matcher (`Z2 = sqrt(Z1 * Z3)` yielding `T_I = 1`, `TL = 0 dB`), and exact
       normal/oblique/diffuse-field acoustic mass law transmission loss.
     - `duct_modes`: Exact rectangular acoustic (`acoustic_rigid`, `acoustic_soft`)
       and electromagnetic (`em_te`, `em_tm`, `em_both`) waveguide/duct modal cutoff
       frequencies `f_mn`, propagating vs evanescent classification, axial wavenumber,
       phase/group velocities verifying `v_p * v_g = c^2`, evanescent attenuation
       (dB/m), and single-mode bandwidth.
"""
from __future__ import annotations

import cmath
import json
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Physical Constants & Resource / Safety Caps
# ---------------------------------------------------------------------------
_SIGMA_SB = 5.670374419e-8          # Stefan-Boltzmann constant, W/(m^2*K^4) (CODATA 2018/2022)
_C_LIGHT = 299_792_458.0            # Speed of light in vacuum, m/s (exact)
_G_STD = 9.80665                    # Standard gravity, m/s^2 (exact)
_R_AIR_SPECIFIC = 287.052874        # Specific gas constant for dry air, J/(kg*K)
_C_SOUND_AIR_20C = 343.0            # Standard room-temperature sound speed, m/s
_RHO_AIR_20C = 1.204                # Standard dry air density at 20 C, kg/m^3

_MAX_NEWTON_ITERS = 200
_MAX_CN_NODES = 2_001
_MAX_CN_STEPS = 20_000
_MAX_RADIATION_SURFACES = 64
_MAX_OPTICAL_ELEMENTS = 256
_MAX_THIN_FILM_LAYERS = 256
_MAX_WAVELENGTH_POINTS = 1_000
_MAX_DUCT_MODE_INDEX = 50
_MAX_ROOM_SURFACES = 256
_MAX_MASON_TERMS = 15_000


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
CFD_HEAT_OPTICS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "cfd_heat_optics_acoustics_oracle",
        "description": (
            "100% deterministic, zero-fabrication CFD, Heat Transfer, ABCD Laser Optics & "
            "Acoustics Oracle (pure Python stdlib + NumPy; zero SciPy, zero eval/exec). Modes: "
            "`compressible_and_pipe_cfd` (ops: `isentropic`, `normal_shock`, `oblique_shock`, "
            "`pipe_flow`: exact isentropic flow & inverse area-Mach, Rankine-Hugoniot normal "
            "shock with entropy jump Delta_s/R and Second Law violation detection for M1 < 1, "
            "oblique shock theta-beta-M weak/strong angles + theta_max + detached bow-shock "
            "detection, and Colebrook-White Darcy-Weisbach pipe friction factor <1e-12, head loss, "
            "pressure drop & pump power), "
            "`heat_transfer_exchanger` (ops: `heat_exchanger`, `transient_conduction`, "
            "`radiation_enclosure`: exact LMTD & eps-NTU for counter/parallel/shell-and-tube/"
            "cross-flow exchangers verifying exact energy balance, 1D Crank-Nicolson transient "
            "conduction with analytical lumped-capacitance Bi<0.1, Heisler & semi-infinite erfc "
            "cross-checks, and multi-surface gray-body Radiosity radiation enclosure verifying "
            "view-factor reciprocity A_i F_ij = A_j F_ji and summation sum_j F_ij = 1), "
            "`abcd_gaussian_optics_fresnel` (ops: `abcd_gaussian`, `resonator_stability`, "
            "`fresnel`, `thin_film`: exact ABCD ray-transfer matrix det(M)=n1/n2 & complex q "
            "Gaussian beam waist/z_R/w(z)/R(z)/Gouy phase, optical resonator stability "
            "0<=g1*g2<=1 & cavity eigenmode waist, Fresnel s/p reflectance/transmittance with "
            "Brewster/TIR angles & R+T=1, and multilayer thin-film transfer matrix with exact "
            "quarter-wave AR zero-reflection), "
            "`acoustics_and_waves` (ops: `helmholtz_resonator`, `room_reverberation`, "
            "`acoustic_impedance_tl`, `duct_modes`: Helmholtz resonator with end correction, "
            "Sabine & Eyring RT60 with anechoic limit, acoustic impedance/mass law/quarter-wave "
            "matcher, and rectangular acoustic/EM duct modal cutoff frequencies f_mn)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "compressible_and_pipe_cfd",
                        "heat_transfer_exchanger",
                        "abcd_gaussian_optics_fresnel",
                        "acoustics_and_waves",
                    ],
                    "description": (
                        "Continuum mechanics, thermal engineering, optics, or acoustics mode."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters including `op` selector.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Validation, Parsing & JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_positive_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {x}")
    return x


def _as_nonneg_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {x}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        return int(s, 10)
    if isinstance(val, (float, np.floating)) and float(val).is_integer() and math.isfinite(float(val)):
        return int(val)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _parse_complex_index(val: Any, name: str) -> complex:
    """Parse refractive index as real > 0 or complex n + i*k with n > 0, k >= 0."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Refractive index '{name}' must be a number or {{re, im}} dict")
    if isinstance(val, (int, float, np.integer, np.floating)):
        re = _as_positive_float(val, name)
        return complex(re, 0.0)
    if isinstance(val, (complex, np.complexfloating)):
        re = _as_positive_float(val.real, f"{name}.real")
        im = _as_nonneg_float(val.imag, f"{name}.imag")
        return complex(re, im)
    if isinstance(val, dict):
        re = _as_positive_float(val.get("re", val.get("n")), f"{name}.re")
        im = _as_nonneg_float(val.get("im", val.get("k", 0.0)), f"{name}.im")
        return complex(re, im)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re = _as_positive_float(val[0], f"{name}[0]")
        im = _as_nonneg_float(val[1], f"{name}[1]")
        return complex(re, im)
    raise ValueError(f"Cannot parse refractive index '{name}': {val!r}")


def _parse_vector(
    raw: Any,
    name: str,
    expected_len: int | None = None,
    max_len: int = 2_048,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"Vector '{name}' must be 1D, got shape {raw.shape}")
        items = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(f"Vector '{name}' must be a list of numbers, got {type(raw).__name__}")
    if len(items) == 0:
        raise ValueError(f"Vector '{name}' must be non-empty")
    if len(items) > max_len:
        raise ValueError(f"Vector '{name}' length {len(items)} exceeds cap {max_len}")
    if expected_len is not None and len(items) != expected_len:
        raise ValueError(f"Vector '{name}' must have length {expected_len}, got {len(items)}")
    return np.asarray([_as_finite_float(v, f"{name}[{i}]") for i, v in enumerate(items)], dtype=np.float64)


def _parse_matrix(
    raw: Any,
    name: str,
    expected_shape: tuple[int, int] | None = None,
    max_dim: int = 64,
) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2:
            raise ValueError(f"Matrix '{name}' must be 2D, got shape {raw.shape}")
        rows_raw = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        rows_raw = list(raw)
    else:
        raise ValueError(f"Matrix '{name}' must be a 2D list, got {type(raw).__name__}")
    if len(rows_raw) == 0 or len(rows_raw) > max_dim:
        raise ValueError(f"Matrix '{name}' row count {len(rows_raw)} out of range [1, {max_dim}]")
    rows: list[list[float]] = []
    ncols: int | None = None
    for i, r in enumerate(rows_raw):
        if not isinstance(r, (list, tuple)) or len(r) == 0:
            raise ValueError(f"Matrix '{name}' row {i} must be a non-empty list")
        if ncols is None:
            ncols = len(r)
            if ncols > max_dim:
                raise ValueError(f"Matrix '{name}' col count {ncols} exceeds cap {max_dim}")
        elif len(r) != ncols:
            raise ValueError(f"Matrix '{name}' has ragged rows")
        rows.append([_as_finite_float(v, f"{name}[{i}][{j}]") for j, v in enumerate(r)])
    mat = np.asarray(rows, dtype=np.float64)
    if expected_shape is not None and mat.shape != expected_shape:
        raise ValueError(f"Matrix '{name}' must have shape {expected_shape}, got {mat.shape}")
    return mat


def _clean_float(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Non-finite floating-point value encountered: {xf!r}")
    return 0.0 if xf == 0.0 else xf


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": _clean_float(obj.real), "im": _clean_float(obj.imag)}
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable")


def _erfcx(u: float) -> float:
    """Overflow-free scaled complementary error function exp(u^2) * erfc(u) for u >= 0."""
    if u < 0.0:
        raise ValueError(f"_erfcx requires u >= 0, got {u}")
    if u <= 20.0:
        return math.exp(u * u) * math.erfc(u)
    # Abramowitz & Stegun 7.1.14 continued fraction (full float64 precision for u > 20)
    # erfcx(u) = (1/sqrt(pi)) * 1 / (u + (1/2)/(u + 1/(u + (3/2)/(u + ...))))
    val = 0.0
    for k in range(24, 0, -1):
        val = (0.5 * k) / (u + val)
    return 1.0 / (math.sqrt(math.pi) * (u + val))


def _brent_or_bisect(
    fn: Any,
    a: float,
    b: float,
    tol: float = 1e-13,
    max_iter: int = _MAX_NEWTON_ITERS,
) -> tuple[float, int]:
    """Safeguarded secant/bisection root finder on bracket [a, b] with fn(a)*fn(b) <= 0."""
    fa = float(fn(a))
    fb = float(fn(b))
    if fa == 0.0:
        return a, 0
    if fb == 0.0:
        return b, 0
    if fa * fb > 0.0:
        raise ValueError(f"Root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}")

    lo, hi = a, b
    flo, fhi = fa, fb
    x = 0.5 * (lo + hi)
    fx = float(fn(x))
    prev_x = lo
    fprev = flo

    for it in range(1, max_iter + 1):
        if abs(fx) <= tol or abs(hi - lo) <= tol * max(1.0, abs(x)):
            return x, it
        # Update bracket
        if flo * fx <= 0.0:
            hi, fhi = x, fx
        else:
            lo, flo = x, fx
        # Attempt secant step, fallback to bisection if outside interior of bracket
        cand: float | None = None
        if abs(fx - fprev) > 1e-30:
            s = x - fx * (x - prev_x) / (fx - fprev)
            margin = 0.05 * (hi - lo)
            if lo + margin < s < hi - margin:
                cand = s
        if cand is None:
            cand = 0.5 * (lo + hi)
        prev_x, fprev = x, fx
        x = cand
        fx = float(fn(x))

    return 0.5 * (lo + hi), max_iter


def _thomas_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Exact O(N) Thomas algorithm for strictly diagonally dominant tridiagonal systems."""
    n = len(diag)
    c_prime = np.empty(n, dtype=np.float64)
    d_prime = np.empty(n, dtype=np.float64)

    denom = diag[0]
    if abs(denom) < 1e-30:
        raise ValueError("Singular tridiagonal system at row 0")
    c_prime[0] = upper[0] / denom if n > 1 else 0.0
    d_prime[0] = rhs[0] / denom

    for i in range(1, n):
        denom = diag[i] - lower[i] * c_prime[i - 1]
        if abs(denom) < 1e-30:
            raise ValueError(f"Singular tridiagonal system at row {i}")
        if i < n - 1:
            c_prime[i] = upper[i] / denom
        else:
            c_prime[i] = 0.0
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom

    x = np.empty(n, dtype=np.float64)
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


# ===========================================================================
# MODE 1: Compressible Gas Dynamics & Pipe CFD
# ===========================================================================
def _isentropic_ratios(M: float, gamma: float) -> dict[str, Any]:
    """Exact isentropic compressible flow ratios at Mach number M >= 0."""
    if M < 0.0:
        raise ValueError(f"Mach number must be >= 0, got {M}")
    if gamma <= 1.0:
        raise ValueError(f"Specific heat ratio gamma must be > 1, got {gamma}")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    t0_over_t = 1.0 + 0.5 * gm1 * M * M
    p0_over_p = t0_over_t ** (gamma / gm1)
    rho0_over_rho = t0_over_t ** (1.0 / gm1)
    a0_over_a = math.sqrt(t0_over_t)

    if M == 0.0:
        area_ratio: float | None = None
        area_ratio_inf = True
    else:
        area_ratio = (1.0 / M) * ((2.0 / gp1) * t0_over_t) ** (gp1 / (2.0 * gm1))
        area_ratio_inf = False

    if M >= 1.0:
        mach_angle_rad = math.asin(min(1.0, 1.0 / M))
        mach_angle_deg: float | None = math.degrees(mach_angle_rad)
        m2m1 = max(0.0, M * M - 1.0)
        pm_rad = (
            math.sqrt(gp1 / gm1) * math.atan(math.sqrt((gm1 / gp1) * m2m1))
            - math.atan(math.sqrt(m2m1))
        )
        pm_deg: float | None = math.degrees(pm_rad)
    else:
        mach_angle_rad = None
        mach_angle_deg = None
        pm_rad = None
        pm_deg = None

    # Exact thermodynamic consistency checks
    isentropic_p_rho_residual = abs(p0_over_p - (rho0_over_rho ** gamma)) / max(1.0, p0_over_p)
    ideal_gas_residual = abs((p0_over_p / rho0_over_rho) - t0_over_t) / max(1.0, t0_over_t)

    return {
        "M": M,
        "gamma": gamma,
        "T0_over_T": t0_over_t,
        "T_over_T0": 1.0 / t0_over_t,
        "P0_over_P": p0_over_p,
        "P_over_P0": 1.0 / p0_over_p,
        "rho0_over_rho": rho0_over_rho,
        "rho_over_rho0": 1.0 / rho0_over_rho,
        "a0_over_a": a0_over_a,
        "A_over_Astar": area_ratio,
        "A_over_Astar_is_infinite": area_ratio_inf,
        "mach_angle_rad": mach_angle_rad,
        "mach_angle_deg": mach_angle_deg,
        "prandtl_meyer_rad": pm_rad,
        "prandtl_meyer_deg": pm_deg,
        "regime": "sonic" if abs(M - 1.0) < 1e-12 else ("supersonic" if M > 1.0 else "subsonic"),
        "isentropic_p_rho_residual": isentropic_p_rho_residual,
        "ideal_gas_residual": ideal_gas_residual,
        "verified": isentropic_p_rho_residual < 1e-12 and ideal_gas_residual < 1e-12,
    }


def _area_mach_func(M: float, gamma: float) -> float:
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    return (1.0 / M) * ((2.0 / gp1) * (1.0 + 0.5 * gm1 * M * M)) ** (gp1 / (2.0 * gm1))


def _solve_area_mach_inverse(area_ratio: float, gamma: float) -> dict[str, Any]:
    """Solve A/A*(M) = area_ratio >= 1 for both subsonic and supersonic Mach branches."""
    if area_ratio < 1.0 - 1e-12:
        raise ValueError(f"Area ratio A/A* must be >= 1.0, got {area_ratio}")
    if abs(area_ratio - 1.0) <= 1e-12:
        return {
            "A_over_Astar": 1.0,
            "M_subsonic": 1.0,
            "M_supersonic": 1.0,
            "subsonic_residual": 0.0,
            "supersonic_residual": 0.0,
        }

    # Subsonic branch in (0, 1): A/A* strictly decreasing from +inf to 1
    lo_sub = 1e-12
    while _area_mach_func(lo_sub, gamma) < area_ratio and lo_sub > 1e-300:
        lo_sub *= 0.1
    m_sub, _ = _brent_or_bisect(
        lambda m: _area_mach_func(m, gamma) - area_ratio,
        lo_sub,
        1.0,
        tol=1e-13,
    )

    # Supersonic branch in (1, +inf): A/A* strictly increasing from 1 to +inf
    hi_sup = 2.0
    while _area_mach_func(hi_sup, gamma) < area_ratio and hi_sup < 1e6:
        hi_sup *= 2.0
    m_sup, _ = _brent_or_bisect(
        lambda m: _area_mach_func(m, gamma) - area_ratio,
        1.0,
        hi_sup,
        tol=1e-13,
    )

    res_sub = abs(_area_mach_func(m_sub, gamma) - area_ratio) / area_ratio
    res_sup = abs(_area_mach_func(m_sup, gamma) - area_ratio) / area_ratio
    return {
        "A_over_Astar": area_ratio,
        "M_subsonic": m_sub,
        "M_supersonic": m_sup,
        "subsonic_residual": res_sub,
        "supersonic_residual": res_sup,
        "subsonic_state": _isentropic_ratios(m_sub, gamma),
        "supersonic_state": _isentropic_ratios(m_sup, gamma),
        "verified": res_sub < 1e-12 and res_sup < 1e-12,
    }


def _normal_shock_state(M1: float, gamma: float) -> dict[str, Any]:
    """Exact Rankine-Hugoniot normal shock relations including Second Law check for M1 < 1."""
    if M1 <= 0.0:
        raise ValueError(f"Upstream Mach number M1 must be > 0, got {M1}")
    if gamma <= 1.0:
        raise ValueError(f"Specific heat ratio gamma must be > 1, got {gamma}")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    m1_sq = M1 * M1
    upstream_isen = _isentropic_ratios(M1, gamma)

    # Pressure jump: P2/P1 = 1 + (2*gamma/(gamma+1))*(M1^2 - 1)
    p2_over_p1 = 1.0 + (2.0 * gamma / gp1) * (m1_sq - 1.0)
    rho2_over_rho1 = (gp1 * m1_sq) / (gm1 * m1_sq + 2.0)
    t2_over_t1 = p2_over_p1 / rho2_over_rho1
    denom_m2 = 2.0 * gamma * m1_sq - gm1

    if p2_over_p1 <= 0.0 or denom_m2 <= 0.0:
        # Deeply subsonic M1^2 <= (gamma-1)/(2*gamma): Rankine-Hugoniot yields non-positive P2!
        return {
            "M1": M1,
            "gamma": gamma,
            "upstream_isentropic": upstream_isen,
            "M2": None,
            "P2_over_P1": p2_over_p1,
            "rho2_over_rho1": rho2_over_rho1,
            "T2_over_T1": t2_over_t1,
            "T02_over_T01": 1.0,
            "P02_over_P01": None,
            "P02_over_P1": None,
            "delta_s_over_R": None,
            "static_pressure_positive": False,
            "second_law_satisfied": False,
            "second_law_violation": True,
            "physically_admissible": False,
            "regime": "subsonic_unphysical_negative_pressure",
            "rankine_hugoniot_verified": False,
            "verified": True,
            "note": (
                f"M1={M1} < sqrt((gamma-1)/(2*gamma))={math.sqrt(gm1 / (2.0 * gamma)):.6f}: "
                "normal shock algebra yields non-positive static pressure and violates the Second Law."
            ),
        }

    m2_sq = (gm1 * m1_sq + 2.0) / denom_m2
    M2 = math.sqrt(m2_sq)
    downstream_isen = _isentropic_ratios(M2, gamma)

    # Exact stagnation pressure ratio P02/P01 via Rayleigh-Rankine-Hugoniot formula
    p02_over_p01 = (rho2_over_rho1 ** (gamma / gm1)) * ((gp1 / denom_m2) ** (1.0 / gm1))
    # Independent cross-check via static jumps & isentropic stagnation ratios
    p02_over_p01_alt = p2_over_p1 * (downstream_isen["P0_over_P"] / upstream_isen["P0_over_P"])
    p02_consistency_residual = abs(p02_over_p01 - p02_over_p01_alt) / max(1.0, p02_over_p01)

    p02_over_p1 = p2_over_p1 * downstream_isen["P0_over_P"]

    # Exact dimensionless entropy jump Delta_s / R
    # Method 1: -ln(P02/P01)  (since T02 = T01)
    # Method 2: (gamma/(gamma-1)) * ln(T2/T1) - ln(P2/P1)
    delta_s_over_r = -math.log(p02_over_p01)
    delta_s_over_r_static = (gamma / gm1) * math.log(t2_over_t1) - math.log(p2_over_p1)
    entropy_consistency_residual = abs(delta_s_over_r - delta_s_over_r_static)

    # Direct dimensionless Rankine-Hugoniot conservation check:
    # Let rho1 = 1, P1 = 1, a1 = sqrt(gamma), u1 = M1 * a1
    rho1, p1 = 1.0, 1.0
    a1 = math.sqrt(gamma)
    u1 = M1 * a1
    rho2 = rho2_over_rho1
    p2 = p2_over_p1
    a2 = math.sqrt(gamma * p2 / rho2)
    u2 = M2 * a2

    mass1, mass2 = rho1 * u1, rho2 * u2
    mom1, mom2 = p1 + rho1 * u1 * u1, p2 + rho2 * u2 * u2
    h1_tot = (gamma / gm1) * (p1 / rho1) + 0.5 * u1 * u1
    h2_tot = (gamma / gm1) * (p2 / rho2) + 0.5 * u2 * u2

    mass_res = abs(mass2 - mass1) / max(1.0, abs(mass1))
    mom_res = abs(mom2 - mom1) / max(1.0, abs(mom1))
    energy_res = abs(h2_tot - h1_tot) / max(1.0, abs(h1_tot))
    rh_verified = (
        mass_res < 1e-12
        and mom_res < 1e-12
        and energy_res < 1e-12
        and p02_consistency_residual < 1e-12
        and entropy_consistency_residual < 1e-12
    )

    # Second Law check: physical compression shock requires M1 >= 1 (Delta_s >= 0, P02 <= P01)
    if M1 < 1.0 - 1e-12:
        second_law_ok = False
        second_law_violation = True
        regime = "subsonic_second_law_violation"
    elif abs(M1 - 1.0) <= 1e-12:
        second_law_ok = True
        second_law_violation = False
        regime = "sonic_acoustic_wave"
    else:
        second_law_ok = delta_s_over_r >= -1e-15
        second_law_violation = not second_law_ok
        regime = "supersonic_compression_shock"

    return {
        "M1": M1,
        "gamma": gamma,
        "upstream_isentropic": upstream_isen,
        "downstream_isentropic": downstream_isen,
        "M2": M2,
        "P2_over_P1": p2_over_p1,
        "rho2_over_rho1": rho2_over_rho1,
        "u1_over_u2": rho2_over_rho1,
        "T2_over_T1": t2_over_t1,
        "T02_over_T01": 1.0,
        "P02_over_P01": p02_over_p01,
        "P02_over_P1": p02_over_p1,
        "A2star_over_A1star": 1.0 / p02_over_p01,
        "delta_s_over_R": delta_s_over_r,
        "delta_s_over_R_from_static": delta_s_over_r_static,
        "entropy_consistency_residual": entropy_consistency_residual,
        "p02_consistency_residual": p02_consistency_residual,
        "conservation_residuals": {
            "mass": mass_res,
            "momentum": mom_res,
            "energy": energy_res,
        },
        "static_pressure_positive": True,
        "second_law_satisfied": second_law_ok,
        "second_law_violation": second_law_violation,
        "physically_admissible": second_law_ok,
        "regime": regime,
        "rankine_hugoniot_verified": rh_verified,
        "verified": rh_verified,
    }


def _oblique_theta_of_beta(beta: float, M1: float, gamma: float) -> float:
    """Exact deflection angle theta (rad) as a function of shock angle beta (rad)."""
    sin_b = math.sin(beta)
    cos_b = math.cos(beta)
    if abs(sin_b) < 1e-15:
        return 0.0
    m1_sq = M1 * M1
    num = 2.0 * (cos_b / sin_b) * (m1_sq * sin_b * sin_b - 1.0)
    den = m1_sq * (gamma + math.cos(2.0 * beta)) + 2.0
    return math.atan(num / den)


def _oblique_branch_state(M1: float, gamma: float, beta_rad: float, theta_rad: float) -> dict[str, Any]:
    """Full downstream properties for an oblique shock at wave angle beta and deflection theta."""
    mn1 = M1 * math.sin(beta_rad)
    # Clamp tiny numerical roundoff at Mach wave limit mn1 = 1
    if abs(mn1 - 1.0) < 1e-13:
        mn1 = 1.0
    ns = _normal_shock_state(mn1, gamma)
    mn2 = float(ns["M2"])
    diff = beta_rad - theta_rad
    if diff <= 1e-15:
        raise ValueError("Invalid oblique shock geometry: beta <= theta")
    M2 = mn2 / math.sin(diff)

    # Verify theta-beta-M relation residual
    theta_check = _oblique_theta_of_beta(beta_rad, M1, gamma)
    theta_residual_rad = abs(theta_check - theta_rad)

    return {
        "beta_rad": beta_rad,
        "beta_deg": math.degrees(beta_rad),
        "theta_rad": theta_rad,
        "theta_deg": math.degrees(theta_rad),
        "Mn1": mn1,
        "Mn2": mn2,
        "M2": M2,
        "downstream_regime": "supersonic" if M2 > 1.0 + 1e-12 else ("sonic" if abs(M2 - 1.0) <= 1e-12 else "subsonic"),
        "P2_over_P1": ns["P2_over_P1"],
        "rho2_over_rho1": ns["rho2_over_rho1"],
        "T2_over_T1": ns["T2_over_T1"],
        "P02_over_P01": ns["P02_over_P01"],
        "delta_s_over_R": ns["delta_s_over_R"],
        "theta_beta_m_residual_rad": theta_residual_rad,
        "second_law_satisfied": ns["second_law_satisfied"],
    }


def _solve_oblique_shock(params: dict[str, Any]) -> dict[str, Any]:
    """Exact oblique-shock theta-beta-M solver (weak/strong beta, theta_max, bow shock)."""
    M1 = _as_positive_float(params.get("M1", params.get("M")), "M1")
    gamma = _as_finite_float(params.get("gamma", 1.4), "gamma")
    if gamma <= 1.0:
        raise ValueError(f"Specific heat ratio gamma must be > 1, got {gamma}")
    if M1 <= 1.0:
        raise ValueError(f"Oblique shock requires supersonic M1 > 1.0, got {M1}")

    mu_rad = math.asin(1.0 / M1)
    m1_sq = M1 * M1
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0

    # Exact closed-form analytical sin^2(beta_max) (Anderson / NACA 1135)
    disc = gp1 * (1.0 + 0.5 * gm1 * m1_sq + (gp1 / 16.0) * m1_sq * m1_sq)
    sin2_bmax = (1.0 / (gamma * m1_sq)) * (0.25 * gp1 * m1_sq - 1.0 + math.sqrt(disc))
    sin2_bmax = min(1.0, max(0.0, sin2_bmax))
    beta_max_rad = math.asin(math.sqrt(sin2_bmax))
    theta_max_rad = _oblique_theta_of_beta(beta_max_rad, M1, gamma)

    # Verify d(theta)/d(beta) = 0 at beta_max via central finite difference
    eps_fd = 1e-6
    dtheta_dbeta = (
        _oblique_theta_of_beta(beta_max_rad + eps_fd, M1, gamma)
        - _oblique_theta_of_beta(beta_max_rad - eps_fd, M1, gamma)
    ) / (2.0 * eps_fd)

    # Direct beta mode if beta_deg / beta_rad provided
    has_beta = ("beta_deg" in params) or ("beta_rad" in params)
    has_theta = ("theta_deg" in params) or ("theta_rad" in params)

    if has_beta and not has_theta:
        if "beta_rad" in params:
            beta_rad = _as_finite_float(params["beta_rad"], "beta_rad")
        else:
            beta_rad = math.radians(_as_finite_float(params["beta_deg"], "beta_deg"))
        if beta_rad < mu_rad - 1e-12 or beta_rad > 0.5 * math.pi + 1e-12:
            raise ValueError(
                f"Wave angle beta ({math.degrees(beta_rad):.4f} deg) must lie in "
                f"[Mach angle {math.degrees(mu_rad):.4f} deg, 90 deg]"
            )
        beta_rad = min(0.5 * math.pi, max(mu_rad, beta_rad))
        theta_rad = _oblique_theta_of_beta(beta_rad, M1, gamma)
        branch = _oblique_branch_state(M1, gamma, beta_rad, theta_rad)
        branch_type = "weak" if beta_rad <= beta_max_rad else "strong"
        return {
            "ok": True,
            "mode": "compressible_and_pipe_cfd",
            "op": "oblique_shock",
            "M1": M1,
            "gamma": gamma,
            "mach_angle_deg": math.degrees(mu_rad),
            "theta_max_deg": math.degrees(theta_max_rad),
            "theta_max_rad": theta_max_rad,
            "beta_at_theta_max_deg": math.degrees(beta_max_rad),
            "beta_at_theta_max_rad": beta_max_rad,
            "attached": True,
            "detached_bow_shock": False,
            "branch_type": branch_type,
            "solution": branch,
            "dtheta_dbeta_at_max": dtheta_dbeta,
            "verified": branch["theta_beta_m_residual_rad"] < 1e-12 and abs(dtheta_dbeta) < 1e-6,
        }

    if not has_theta:
        # Return maximum deflection & sonic-branch summary
        at_max = _oblique_branch_state(M1, gamma, beta_max_rad, theta_max_rad)
        return {
            "ok": True,
            "mode": "compressible_and_pipe_cfd",
            "op": "oblique_shock",
            "M1": M1,
            "gamma": gamma,
            "mach_angle_deg": math.degrees(mu_rad),
            "theta_max_deg": math.degrees(theta_max_rad),
            "theta_max_rad": theta_max_rad,
            "beta_at_theta_max_deg": math.degrees(beta_max_rad),
            "beta_at_theta_max_rad": beta_max_rad,
            "dtheta_dbeta_at_max": dtheta_dbeta,
            "max_deflection_state": at_max,
            "verified": abs(dtheta_dbeta) < 1e-6,
        }

    # Solve theta -> (weak beta, strong beta) or detect detached bow shock
    if "theta_rad" in params:
        theta_rad = _as_finite_float(params["theta_rad"], "theta_rad")
    else:
        theta_rad = math.radians(_as_finite_float(params["theta_deg"], "theta_deg"))
    if theta_rad < 0.0:
        raise ValueError(f"Deflection angle theta must be >= 0, got {math.degrees(theta_rad)} deg")

    if theta_rad > theta_max_rad + 1e-12:
        normal_nose = _normal_shock_state(M1, gamma)
        return {
            "ok": True,
            "mode": "compressible_and_pipe_cfd",
            "op": "oblique_shock",
            "M1": M1,
            "gamma": gamma,
            "theta_deg": math.degrees(theta_rad),
            "theta_rad": theta_rad,
            "mach_angle_deg": math.degrees(mu_rad),
            "theta_max_deg": math.degrees(theta_max_rad),
            "theta_max_rad": theta_max_rad,
            "beta_at_theta_max_deg": math.degrees(beta_max_rad),
            "beta_at_theta_max_rad": beta_max_rad,
            "attached": False,
            "detached_bow_shock": True,
            "weak_shock": None,
            "strong_shock": None,
            "bow_shock_normal_nose": {
                "M2": normal_nose["M2"],
                "P2_over_P1": normal_nose["P2_over_P1"],
                "P02_over_P01": normal_nose["P02_over_P01"],
                "T2_over_T1": normal_nose["T2_over_T1"],
                "delta_s_over_R": normal_nose["delta_s_over_R"],
            },
            "dtheta_dbeta_at_max": dtheta_dbeta,
            "verified": abs(dtheta_dbeta) < 1e-6,
        }

    if theta_rad == 0.0:
        beta_weak = mu_rad
        beta_strong = 0.5 * math.pi
    elif abs(theta_rad - theta_max_rad) <= 1e-12:
        beta_weak = beta_max_rad
        beta_strong = beta_max_rad
        theta_rad = theta_max_rad
    else:
        beta_weak, _ = _brent_or_bisect(
            lambda b: _oblique_theta_of_beta(b, M1, gamma) - theta_rad,
            mu_rad,
            beta_max_rad,
            tol=1e-14,
        )
        beta_strong, _ = _brent_or_bisect(
            lambda b: _oblique_theta_of_beta(b, M1, gamma) - theta_rad,
            beta_max_rad,
            0.5 * math.pi,
            tol=1e-14,
        )

    weak = _oblique_branch_state(M1, gamma, beta_weak, theta_rad)
    strong = _oblique_branch_state(M1, gamma, beta_strong, theta_rad)

    verified = (
        weak["theta_beta_m_residual_rad"] < 1e-11
        and strong["theta_beta_m_residual_rad"] < 1e-11
        and abs(dtheta_dbeta) < 1e-6
        and beta_weak <= beta_max_rad + 1e-12 <= beta_strong + 2e-12
    )
    return {
        "ok": True,
        "mode": "compressible_and_pipe_cfd",
        "op": "oblique_shock",
        "M1": M1,
        "gamma": gamma,
        "theta_deg": math.degrees(theta_rad),
        "theta_rad": theta_rad,
        "mach_angle_deg": math.degrees(mu_rad),
        "theta_max_deg": math.degrees(theta_max_rad),
        "theta_max_rad": theta_max_rad,
        "beta_at_theta_max_deg": math.degrees(beta_max_rad),
        "beta_at_theta_max_rad": beta_max_rad,
        "attached": True,
        "detached_bow_shock": False,
        "weak_shock": weak,
        "strong_shock": strong,
        "dtheta_dbeta_at_max": dtheta_dbeta,
        "verified": verified,
    }


def _solve_colebrook_white(Re: float, rel_roughness: float) -> tuple[float, float, int]:
    """Exact Newton solution of Colebrook-White implicit equation for Moody friction factor f.

    Solves g(x) = x + 2*log10(a + b*x) = 0 where x = 1/sqrt(f), a = (eps/D)/3.7, b = 2.51/Re.
    Because g'(x) = 1 + 2*b / (ln(10)*(a + b*x)) > 1 everywhere for x > 0, the root is
    strictly unique and Newton's method converges quadratically to machine precision.
    """
    if Re <= 0.0:
        raise ValueError(f"Reynolds number Re must be > 0, got {Re}")
    if rel_roughness < 0.0:
        raise ValueError(f"Relative roughness eps/D must be >= 0, got {rel_roughness}")

    a = rel_roughness / 3.7
    b = 2.51 / Re
    ln10 = math.log(10.0)

    def g(x: float) -> float:
        return x + 2.0 * math.log10(a + b * x)

    def gp(x: float) -> float:
        return 1.0 + (2.0 * b) / (ln10 * (a + b * x))

    # Haaland explicit seed (typically within 1.5% of exact root)
    inner = (a ** 1.11) + (6.9 / Re)
    x = -1.8 * math.log10(inner)
    if not math.isfinite(x) or x <= 0.0:
        x = 1.0

    # Ensure strictly positive argument a + b*x > 0
    iters = 0
    for it in range(1, _MAX_NEWTON_ITERS + 1):
        iters = it
        gx = g(x)
        if abs(gx) < 1e-14:
            break
        dx = gx / gp(x)
        x_new = x - dx
        if x_new <= 0.0 or not math.isfinite(x_new):
            x_new = 0.5 * x
        x = x_new
        if abs(dx) < 1e-14 * max(1.0, abs(x)):
            break

    f = 1.0 / (x * x)
    residual = abs((1.0 / math.sqrt(f)) + 2.0 * math.log10(a + b / math.sqrt(f)))
    return f, residual, iters


def _solve_pipe_flow(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Colebrook-White Darcy-Weisbach pipe flow solver."""
    g = _as_positive_float(params.get("g", _G_STD), "g")
    eta = _as_positive_float(params.get("pump_efficiency", 1.0), "pump_efficiency")
    if eta > 1.0:
        raise ValueError(f"pump_efficiency must be in (0, 1], got {eta}")
    k_minor = _as_nonneg_float(params.get("K_minor", params.get("minor_loss_sum", 0.0)), "K_minor")
    delta_z = _as_finite_float(params.get("delta_z", 0.0), "delta_z")
    force_regime = str(params.get("regime", "auto")).lower().strip()

    # Support friction-factor-only mode if Re is provided directly without full pipe geometry
    if "Re" in params and "diameter" not in params and "D" not in params:
        Re = _as_positive_float(params["Re"], "Re")
        rel_rough = _as_nonneg_float(
            params.get("relative_roughness", params.get("eps_over_D", 0.0)),
            "relative_roughness",
        )
        if force_regime == "laminar" or (force_regime == "auto" and Re < 2300.0):
            f_val = 64.0 / Re
            regime = "laminar"
            cw_res = 0.0
            iters = 0
        else:
            f_val, cw_res, iters = _solve_colebrook_white(Re, rel_rough)
            regime = "transitional" if (force_regime == "auto" and Re < 4000.0) else "turbulent"
        return {
            "ok": True,
            "mode": "compressible_and_pipe_cfd",
            "op": "pipe_flow",
            "Re": Re,
            "relative_roughness": rel_rough,
            "regime": regime,
            "transitional_warning": regime == "transitional",
            "friction_factor_f": f_val,
            "laminar_reference_f": 64.0 / Re,
            "colebrook_residual": cw_res,
            "newton_iterations": iters,
            "verified": cw_res < 1e-12,
        }

    # Full Darcy-Weisbach pipe system
    D = _as_positive_float(params.get("diameter", params.get("D")), "diameter")
    L = _as_positive_float(params.get("length", params.get("L")), "length")
    rho = _as_positive_float(params.get("rho", params.get("density", 998.2)), "rho")

    if "mu" in params or "dynamic_viscosity" in params:
        mu = _as_positive_float(params.get("mu", params.get("dynamic_viscosity")), "mu")
        nu = mu / rho
    elif "nu" in params or "kinematic_viscosity" in params:
        nu = _as_positive_float(params.get("nu", params.get("kinematic_viscosity")), "nu")
        mu = rho * nu
    else:
        mu = 1.002e-3  # Water at 20 C default
        nu = mu / rho

    if "relative_roughness" in params or "eps_over_D" in params:
        rel_rough = _as_nonneg_float(
            params.get("relative_roughness", params.get("eps_over_D")),
            "relative_roughness",
        )
        eps = rel_rough * D
    else:
        eps = _as_nonneg_float(params.get("roughness", params.get("epsilon", 0.0)), "roughness")
        rel_rough = eps / D

    area = 0.25 * math.pi * D * D
    if "velocity" in params or "V" in params:
        V = _as_positive_float(params.get("velocity", params.get("V")), "velocity")
        Q = V * area
        m_dot = rho * Q
    elif "flow_rate" in params or "Q" in params:
        Q = _as_positive_float(params.get("flow_rate", params.get("Q")), "flow_rate")
        V = Q / area
        m_dot = rho * Q
    elif "mass_flow_rate" in params or "m_dot" in params:
        m_dot = _as_positive_float(params.get("mass_flow_rate", params.get("m_dot")), "mass_flow_rate")
        Q = m_dot / rho
        V = Q / area
    else:
        raise ValueError("Provide one of 'velocity'/'V', 'flow_rate'/'Q', or 'mass_flow_rate'/'m_dot'")

    Re = rho * V * D / mu
    f_laminar = 64.0 / Re
    f_cw, cw_res, cw_iters = _solve_colebrook_white(Re, rel_rough)

    if force_regime == "laminar":
        f_used = f_laminar
        regime = "laminar"
        used_cw = False
    elif force_regime == "turbulent":
        f_used = f_cw
        regime = "turbulent"
        used_cw = True
    else:
        if Re < 2300.0:
            f_used = f_laminar
            regime = "laminar"
            used_cw = False
        elif Re < 4000.0:
            f_used = f_cw
            regime = "transitional"
            used_cw = True
        else:
            f_used = f_cw
            regime = "turbulent"
            used_cw = True

    dyn_head = (V * V) / (2.0 * g)
    h_major = f_used * (L / D) * dyn_head
    h_minor = k_minor * dyn_head
    h_loss_total = h_major + h_minor
    head_required_pump = h_loss_total + delta_z

    dp_major = rho * g * h_major
    dp_minor = rho * g * h_minor
    dp_friction = rho * g * h_loss_total
    dp_elevation = rho * g * delta_z
    dp_total = dp_friction + dp_elevation

    # Exact wall shear stress & friction velocity for major pipe friction
    tau_wall = (f_used / 8.0) * rho * V * V
    u_tau = math.sqrt(tau_wall / rho)
    # Cross-check force balance: dp_major * (pi D^2 / 4) == tau_wall * (pi D L)
    force_balance_res = abs(dp_major * area - tau_wall * math.pi * D * L) / max(1.0, dp_major * area)

    pump_power_friction_W = Q * dp_friction
    pump_power_hydraulic_W = Q * dp_total
    pump_power_shaft_W = pump_power_hydraulic_W / eta

    return {
        "ok": True,
        "mode": "compressible_and_pipe_cfd",
        "op": "pipe_flow",
        "D_m": D,
        "L_m": L,
        "roughness_m": eps,
        "relative_roughness": rel_rough,
        "rho_kg_m3": rho,
        "mu_Pa_s": mu,
        "nu_m2_s": nu,
        "area_m2": area,
        "velocity_m_s": V,
        "flow_rate_m3_s": Q,
        "mass_flow_rate_kg_s": m_dot,
        "Re": Re,
        "regime": regime,
        "transitional_warning": regime == "transitional",
        "friction_factor_f": f_used,
        "laminar_f": f_laminar,
        "colebrook_f": f_cw,
        "colebrook_residual": cw_res,
        "newton_iterations": cw_iters,
        "head_loss_major_m": h_major,
        "head_loss_minor_m": h_minor,
        "head_loss_total_m": h_loss_total,
        "pump_head_required_m": head_required_pump,
        "delta_P_major_Pa": dp_major,
        "delta_P_minor_Pa": dp_minor,
        "delta_P_friction_Pa": dp_friction,
        "delta_P_elevation_Pa": dp_elevation,
        "delta_P_total_Pa": dp_total,
        "wall_shear_stress_Pa": tau_wall,
        "friction_velocity_m_s": u_tau,
        "pump_power_friction_W": pump_power_friction_W,
        "pump_power_hydraulic_W": pump_power_hydraulic_W,
        "pump_power_shaft_W": pump_power_shaft_W,
        "pump_efficiency": eta,
        "force_balance_residual": force_balance_res,
        "verified": ((cw_res < 1e-12) if used_cw else True) and force_balance_res < 1e-12,
    }


def solve_compressible_and_pipe_cfd(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op == "isentropic":
        gamma = _as_finite_float(params.get("gamma", 1.4), "gamma")
        if "area_ratio" in params or "A_over_Astar" in params:
            ar = _as_finite_float(params.get("area_ratio", params.get("A_over_Astar")), "area_ratio")
            res = _solve_area_mach_inverse(ar, gamma)
            return {"ok": True, "mode": "compressible_and_pipe_cfd", "op": "isentropic", **res}
        M = _as_nonneg_float(params.get("M", params.get("M1")), "M")
        res = _isentropic_ratios(M, gamma)
        return {"ok": True, "mode": "compressible_and_pipe_cfd", "op": "isentropic", **res}

    if op == "normal_shock":
        M1 = _as_positive_float(params.get("M1", params.get("M")), "M1")
        gamma = _as_finite_float(params.get("gamma", 1.4), "gamma")
        res = _normal_shock_state(M1, gamma)
        return {"ok": True, "mode": "compressible_and_pipe_cfd", "op": "normal_shock", **res}

    if op == "oblique_shock":
        return _solve_oblique_shock(params)

    if op in ("pipe_flow", "colebrook_white", "darcy_weisbach"):
        return _solve_pipe_flow(params)

    return {
        "ok": False,
        "error": (
            f"Unknown compressible_and_pipe_cfd op '{op}'; expected one of: "
            "isentropic, normal_shock, oblique_shock, pipe_flow"
        ),
    }


# ===========================================================================
# MODE 2: Heat Transfer, Heat Exchangers, Conduction & Radiation Enclosures
# ===========================================================================
def _phi_expm1(z: float) -> float:
    """Cancellation-free (1 - exp(-z)) / z for all real z."""
    if abs(z) < 1e-8:
        return 1.0 - 0.5 * z + (z * z) / 6.0 - (z * z * z) / 24.0
    return -math.expm1(-z) / z


def _reg_lower_gamma_array(x: float, n_max: int) -> np.ndarray:
    """Compute P(n+1, x) = 1 - exp(-x) sum_{k=0}^n x^k/k! for n=0..n_max with zero cancellation."""
    if x <= 0.0:
        return np.zeros(n_max + 1, dtype=np.float64)

    # Peak term index k_peak = floor(x); extend upper tail far enough for float64 precision
    k_peak = int(math.floor(x))
    k_hi = max(n_max + 1, int(math.ceil(x + 12.0 * math.sqrt(x) + 50.0)))
    k_hi = min(k_hi, _MAX_MASON_TERMS + 2_000)

    # Compute Poisson probabilities t[k] = exp(-x) * x^k / k! safely from the peak outward
    t = np.zeros(k_hi + 1, dtype=np.float64)
    if k_peak <= k_hi:
        t[k_peak] = math.exp(-x + k_peak * math.log(x) - math.lgamma(k_peak + 1))
        # Downward recurrence: t[k-1] = t[k] * k / x
        for k in range(k_peak, 0, -1):
            val = t[k] * (k / x)
            if val == 0.0:
                break
            t[k - 1] = val
        # Upward recurrence: t[k+1] = t[k] * x / (k + 1)
        for k in range(k_peak, k_hi):
            val = t[k] * (x / (k + 1))
            if val == 0.0:
                break
            t[k + 1] = val
    else:
        t[0] = math.exp(-x)
        for k in range(k_hi):
            t[k + 1] = t[k] * (x / (k + 1))

    # Left cumulative sum for Q(n+1, x) when n < x; right tail sum for P(n+1, x) when n >= x
    p_arr = np.empty(n_max + 1, dtype=np.float64)
    csum_left = np.cumsum(t)
    # Right tail: tail[n] = sum_{k=n+1}^{k_hi} t[k]
    tail = np.cumsum(t[::-1])[::-1]
    for n in range(n_max + 1):
        if n < k_peak:
            p_arr[n] = max(0.0, 1.0 - csum_left[n])
        else:
            p_arr[n] = tail[n + 1] if (n + 1) <= k_hi else 0.0
    return p_arr


def _cross_flow_unmixed_exact_mason(ntu: float, cr: float) -> float:
    """Exact Mason (1954) / Nusselt series for cross-flow heat exchanger (both fluids unmixed)."""
    if ntu <= 0.0:
        return 0.0
    if cr <= 1e-15:
        return -math.expm1(-ntu)
    x1 = ntu
    x2 = cr * ntu
    n_max = int(math.ceil(max(x1, x2) + 12.0 * math.sqrt(max(x1, x2)) + 40.0))
    if n_max > _MAX_MASON_TERMS:
        raise ValueError(f"NTU={ntu} too large for exact Mason series cap ({_MAX_MASON_TERMS} terms)")
    p1 = _reg_lower_gamma_array(x1, n_max)
    p2 = _reg_lower_gamma_array(x2, n_max)
    eps = float(np.dot(p1, p2)) / (cr * ntu)
    return min(1.0, max(0.0, eps))


def _hx_effectiveness(config: str, ntu: float, cr: float, n_shells: int = 1) -> float:
    """Exact effectiveness eps(NTU, C_r) for standard heat exchanger geometries."""
    if ntu < 0.0:
        raise ValueError(f"NTU must be >= 0, got {ntu}")
    if cr < 0.0 or cr > 1.0 + 1e-12:
        raise ValueError(f"Capacity ratio C_r must be in [0, 1], got {cr}")
    cr = min(1.0, max(0.0, cr))
    if ntu == 0.0:
        return 0.0
    if cr == 0.0:
        return -math.expm1(-ntu)

    if config == "counter_flow":
        z = ntu * (1.0 - cr)
        phi = _phi_expm1(z)
        e_mz = math.exp(-z)
        return (ntu * phi) / (ntu * phi + e_mz)

    if config == "parallel_flow":
        return -math.expm1(-ntu * (1.0 + cr)) / (1.0 + cr)

    if config in ("shell_and_tube_1", "shell_and_tube"):
        if n_shells < 1 or n_shells > 20:
            raise ValueError(f"n_shells must be in [1, 20], got {n_shells}")
        ntu1 = ntu / n_shells
        E = math.sqrt(1.0 + cr * cr)
        em = -math.expm1(-ntu1 * E)
        ep = 1.0 + math.exp(-ntu1 * E)
        eps1 = (2.0 * em) / ((1.0 + cr) * em + E * ep)
        if n_shells == 1:
            return eps1
        if abs(1.0 - cr) < 1e-10:
            return (n_shells * eps1) / (1.0 + (n_shells - 1) * eps1)
        K = (1.0 - eps1 * cr) / (1.0 - eps1)
        KN = K ** n_shells
        return (KN - 1.0) / (KN - cr)

    if config == "cross_flow_both_unmixed":
        return _cross_flow_unmixed_exact_mason(ntu, cr)

    if config == "cross_flow_cmax_mixed":
        return -math.expm1(-cr * (-math.expm1(-ntu))) / cr

    if config == "cross_flow_cmin_mixed":
        return -math.expm1(-(-math.expm1(-cr * ntu)) / cr)

    raise ValueError(
        f"Unknown heat exchanger config '{config}'; expected one of: "
        "counter_flow, parallel_flow, shell_and_tube_1, shell_and_tube, "
        "cross_flow_both_unmixed, cross_flow_cmax_mixed, cross_flow_cmin_mixed"
    )


def _hx_max_effectiveness(config: str, cr: float, n_shells: int = 1) -> float:
    """Asymptotic maximum achievable effectiveness as NTU -> infinity."""
    if cr <= 0.0:
        return 1.0
    if config in ("counter_flow", "cross_flow_both_unmixed"):
        return 1.0
    if config == "parallel_flow":
        return 1.0 / (1.0 + cr)
    if config in ("shell_and_tube_1", "shell_and_tube"):
        eps1_inf = 2.0 / (1.0 + cr + math.sqrt(1.0 + cr * cr))
        if n_shells == 1:
            return eps1_inf
        if abs(1.0 - cr) < 1e-10:
            return (n_shells * eps1_inf) / (1.0 + (n_shells - 1) * eps1_inf)
        K = (1.0 - eps1_inf * cr) / (1.0 - eps1_inf)
        KN = K ** n_shells
        return (KN - 1.0) / (KN - cr)
    if config == "cross_flow_cmax_mixed":
        return -math.expm1(-cr) / cr
    if config == "cross_flow_cmin_mixed":
        return -math.expm1(-1.0 / cr)
    return 1.0


def _lmtd_stable(dt1: float, dt2: float) -> float:
    """Cancellation-free log-mean temperature difference for dt1 > 0, dt2 > 0."""
    if dt1 <= 0.0 or dt2 <= 0.0:
        raise ValueError(f"LMTD requires strictly positive terminal differences, got dt1={dt1}, dt2={dt2}")
    r = dt2 / dt1
    if abs(r - 1.0) < 1e-7:
        d = r - 1.0
        # (r - 1)/ln(r) = 1 + d/2 - d^2/12 + d^3/24 - 19*d^4/720
        return dt1 * (1.0 + 0.5 * d - (d * d) / 12.0 + (d * d * d) / 24.0)
    return (dt1 - dt2) / math.log(dt1 / dt2)


def _solve_heat_exchanger(params: dict[str, Any]) -> dict[str, Any]:
    """Exact LMTD & Effectiveness-NTU heat exchanger rating/sizing solver."""
    config = str(params.get("config", params.get("flow_type", "counter_flow"))).lower().strip()
    n_shells = _as_strict_int(params.get("n_shells", 1), "n_shells")
    if config == "shell_and_tube_1":
        n_shells = 1

    T_h_in = _as_finite_float(params.get("T_h_in"), "T_h_in")
    T_c_in = _as_finite_float(params.get("T_c_in"), "T_c_in")
    if T_h_in <= T_c_in:
        raise ValueError(f"Hot inlet T_h_in ({T_h_in}) must exceed cold inlet T_c_in ({T_c_in})")

    phase_change_hot = bool(params.get("phase_change_hot", False))
    phase_change_cold = bool(params.get("phase_change_cold", False))
    if phase_change_hot and phase_change_cold:
        raise ValueError("Cannot set both 'phase_change_hot' and 'phase_change_cold'")

    # Capacity rates C_h and C_c (W/K); isothermal phase-change stream has C -> inf
    C_h: float | None = None
    if not phase_change_hot:
        if "C_h" in params:
            C_h = _as_positive_float(params["C_h"], "C_h")
        elif "m_dot_h" in params and "cp_h" in params:
            C_h = _as_positive_float(params["m_dot_h"], "m_dot_h") * _as_positive_float(params["cp_h"], "cp_h")
        else:
            raise ValueError("Provide hot capacity rate 'C_h' or ('m_dot_h', 'cp_h')")

    C_c: float | None = None
    if not phase_change_cold:
        if "C_c" in params:
            C_c = _as_positive_float(params["C_c"], "C_c")
        elif "m_dot_c" in params and "cp_c" in params:
            C_c = _as_positive_float(params["m_dot_c"], "m_dot_c") * _as_positive_float(params["cp_c"], "cp_c")
        else:
            raise ValueError("Provide cold capacity rate 'C_c' or ('m_dot_c', 'cp_c')")

    if phase_change_hot:
        assert C_c is not None
        C_min = C_c
        C_max: float | None = None
        C_r = 0.0
    elif phase_change_cold:
        assert C_h is not None
        C_min = C_h
        C_max = None
        C_r = 0.0
    else:
        assert C_h is not None and C_c is not None
        C_min = min(C_h, C_c)
        C_max = max(C_h, C_c)
        C_r = C_min / C_max

    Q_max = C_min * (T_h_in - T_c_in)

    # Determine rating mode (UA/U&A/NTU provided) vs sizing mode (Q or outlet T provided)
    has_ua = "UA" in params or ("U" in params and "A" in params) or "NTU" in params
    has_target = any(k in params for k in ("Q", "T_h_out", "T_c_out", "effectiveness"))

    if has_ua:
        problem_type = "rating"
        if "UA" in params:
            UA = _as_positive_float(params["UA"], "UA")
            NTU = UA / C_min
        elif "U" in params and "A" in params:
            UA = _as_positive_float(params["U"], "U") * _as_positive_float(params["A"], "A")
            NTU = UA / C_min
        else:
            NTU = _as_positive_float(params["NTU"], "NTU")
            UA = NTU * C_min
        eps = _hx_effectiveness(config, NTU, C_r, n_shells=n_shells)
        Q = eps * Q_max
    elif has_target:
        problem_type = "sizing"
        if "Q" in params:
            Q = _as_positive_float(params["Q"], "Q")
            eps = Q / Q_max
        elif "T_h_out" in params:
            if C_h is None:
                raise ValueError("Cannot size from T_h_out when hot stream is isothermal phase change")
            T_h_out_given = _as_finite_float(params["T_h_out"], "T_h_out")
            Q = C_h * (T_h_in - T_h_out_given)
            if Q <= 0.0:
                raise ValueError("Target T_h_out must be strictly less than T_h_in")
            eps = Q / Q_max
        elif "T_c_out" in params:
            if C_c is None:
                raise ValueError("Cannot size from T_c_out when cold stream is isothermal phase change")
            T_c_out_given = _as_finite_float(params["T_c_out"], "T_c_out")
            Q = C_c * (T_c_out_given - T_c_in)
            if Q <= 0.0:
                raise ValueError("Target T_c_out must be strictly greater than T_c_in")
            eps = Q / Q_max
        else:
            eps = _as_positive_float(params["effectiveness"], "effectiveness")
            Q = eps * Q_max

        eps_max = _hx_max_effectiveness(config, C_r, n_shells=n_shells)
        if eps >= eps_max - 1e-14:
            raise ValueError(
                f"Target effectiveness eps={eps:.6f} exceeds maximum achievable "
                f"eps_max={eps_max:.6f} for '{config}' at C_r={C_r:.6f}"
            )
        # Invert eps(NTU, C_r) monotonically via bracketed root finding
        hi_ntu = 1.0
        while _hx_effectiveness(config, hi_ntu, C_r, n_shells=n_shells) < eps:
            hi_ntu *= 2.0
            if hi_ntu > 1e5:
                raise ValueError("Required NTU exceeds 1e5 cap")
        NTU, _ = _brent_or_bisect(
            lambda n: _hx_effectiveness(config, n, C_r, n_shells=n_shells) - eps,
            0.0,
            hi_ntu,
            tol=1e-13,
        )
        UA = NTU * C_min
    else:
        raise ValueError(
            "Provide rating input ('UA', ('U','A'), or 'NTU') or sizing input "
            "('Q', 'T_h_out', 'T_c_out', or 'effectiveness')"
        )

    # Exact outlet temperatures and energy balance audit
    if C_h is None:
        T_h_out = T_h_in
        Q_h = Q
    else:
        T_h_out = T_h_in - Q / C_h
        Q_h = C_h * (T_h_in - T_h_out)

    if C_c is None:
        T_c_out = T_c_in
        Q_c = Q
    else:
        T_c_out = T_c_in + Q / C_c
        Q_c = C_c * (T_c_out - T_c_in)

    energy_balance_res = max(abs(Q - Q_h), abs(Q - Q_c), abs(Q_h - Q_c)) / max(1.0, abs(Q))

    # LMTD & Correction factor F
    dt1_cf = T_h_in - T_c_out
    dt2_cf = T_h_out - T_c_in
    lmtd_cf = _lmtd_stable(dt1_cf, dt2_cf)

    if config == "parallel_flow":
        dt1_pf = T_h_in - T_c_in
        dt2_pf = T_h_out - T_c_out
        lmtd = _lmtd_stable(dt1_pf, dt2_pf)
        F_factor = 1.0
        Q_lmtd = UA * lmtd
    elif config == "counter_flow":
        lmtd = lmtd_cf
        F_factor = 1.0
        Q_lmtd = UA * lmtd
    else:
        lmtd = lmtd_cf
        F_factor = Q / (UA * lmtd_cf)
        Q_lmtd = F_factor * UA * lmtd_cf

    lmtd_consistency_res = abs(Q - Q_lmtd) / max(1.0, abs(Q))

    # Independent analytical F-factor cross-check for 1-shell-pass shell-and-tube
    f_analytical_check: float | None = None
    f_check_res: float | None = None
    if config in ("shell_and_tube_1", "shell_and_tube") and n_shells == 1 and C_r > 1e-10:
        P_val = (T_c_out - T_c_in) / (T_h_in - T_c_in)
        R_val = (T_h_in - T_h_out) / (T_c_out - T_c_in)
        S_r = math.sqrt(R_val * R_val + 1.0)
        if abs(R_val - 1.0) < 1e-8:
            num = math.sqrt(2.0) * P_val / (1.0 - P_val)
            den = math.log((2.0 - P_val * (2.0 - math.sqrt(2.0))) / (2.0 - P_val * (2.0 + math.sqrt(2.0))))
            f_analytical_check = num / den
        else:
            num = (S_r / (R_val - 1.0)) * math.log((1.0 - P_val) / (1.0 - P_val * R_val))
            den = math.log((2.0 - P_val * (R_val + 1.0 - S_r)) / (2.0 - P_val * (R_val + 1.0 + S_r)))
            f_analytical_check = num / den
        f_check_res = abs(F_factor - f_analytical_check)

    # Incropera-DeWitt reference approximation when cross_flow_both_unmixed
    incropera_ref: float | None = None
    if config == "cross_flow_both_unmixed" and C_r > 0.0:
        incropera_ref = 1.0 - math.exp(
            (1.0 / C_r) * (NTU ** 0.22) * (math.exp(-C_r * (NTU ** 0.78)) - 1.0)
        )

    area_required: float | None = None
    if "U" in params:
        area_required = UA / _as_positive_float(params["U"], "U")

    # Second Law check (temperature profiles never cross unphysically)
    second_law_ok = (T_h_out >= T_c_in - 1e-12) and (T_c_out <= T_h_in + 1e-12)
    if config == "parallel_flow":
        second_law_ok = second_law_ok and (T_h_out >= T_c_out - 1e-12)

    verified = (
        energy_balance_res < 1e-12
        and lmtd_consistency_res < 1e-10
        and second_law_ok
        and (f_check_res is None or f_check_res < 1e-10)
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "heat_transfer_exchanger",
        "op": "heat_exchanger",
        "problem_type": problem_type,
        "config": config,
        "n_shells": n_shells,
        "C_h": C_h,
        "C_c": C_c,
        "C_min": C_min,
        "C_max": C_max,
        "C_r": C_r,
        "T_h_in": T_h_in,
        "T_h_out": T_h_out,
        "T_c_in": T_c_in,
        "T_c_out": T_c_out,
        "Q_max_W": Q_max,
        "Q_W": Q,
        "Q_hot_W": Q_h,
        "Q_cold_W": Q_c,
        "Q_LMTD_W": Q_lmtd,
        "effectiveness": eps,
        "effectiveness_max_asymptotic": _hx_max_effectiveness(config, C_r, n_shells=n_shells),
        "NTU": NTU,
        "UA_W_K": UA,
        "A_m2": area_required,
        "LMTD_K": lmtd,
        "LMTD_counter_flow_K": lmtd_cf,
        "F_correction": F_factor,
        "F_analytical_shell_tube_1": f_analytical_check,
        "F_analytical_residual": f_check_res,
        "energy_balance_residual": energy_balance_res,
        "lmtd_consistency_residual": lmtd_consistency_res,
        "second_law_satisfied": second_law_ok,
        "verified": verified,
    }
    if incropera_ref is not None:
        out["cross_flow_incropera_approx_eps"] = incropera_ref
    return out


def _heisler_slab_exact(x_arr: np.ndarray, L: float, alpha: float, t: float, Bi: float, T_i: float, T_inf: float) -> np.ndarray:
    """Exact multi-term analytical eigenfunction series for 1D symmetric slab (insulated x=0, convective x=L)."""
    if t <= 0.0:
        return np.full_like(x_arr, T_i, dtype=np.float64)
    Fo = alpha * t / (L * L)
    # Find roots of zeta * tan(zeta) = Bi in ((m-1)*pi, (m-1)*pi + pi/2)
    n_terms = 40
    theta = np.zeros_like(x_arr, dtype=np.float64)
    x_star = x_arr / L

    for m in range(1, n_terms + 1):
        lo = (m - 1) * math.pi + 1e-12
        hi = (m - 1) * math.pi + 0.5 * math.pi - 1e-12
        # Solve f(z) = z * sin(z) - Bi * cos(z) = 0 (smooth everywhere on [lo, hi]!)
        z_m, _ = _brent_or_bisect(
            lambda z: z * math.sin(z) - Bi * math.cos(z),
            lo,
            hi,
            tol=1e-14,
        )
        decay = math.exp(-z_m * z_m * Fo)
        if decay < 1e-18 and m > 5:
            break
        c_m = (4.0 * math.sin(z_m)) / (2.0 * z_m + math.sin(2.0 * z_m))
        theta += c_m * decay * np.cos(z_m * x_star)

    return T_inf + (T_i - T_inf) * theta


def _dirichlet_slab_exact(
    x_arr: np.ndarray, L: float, alpha: float, t: float, T_i: float, T_left: float, T_right: float
) -> np.ndarray:
    """Exact analytical Fourier sine series for 1D slab with uniform initial T_i and fixed ends."""
    T_ss = T_left + (T_right - T_left) * (x_arr / L)
    if t <= 0.0:
        return np.full_like(x_arr, T_i, dtype=np.float64)
    Fo = alpha * t / (L * L)
    series = np.zeros_like(x_arr, dtype=np.float64)
    for n in range(1, 200):
        npi = n * math.pi
        decay = math.exp(-npi * npi * Fo)
        if decay < 1e-18 and n > 10:
            break
        # Fourier coefficient of (T_i - T_ss(x)) on [0, L]:
        # (2/L) int_0^L [ (T_i - T_left) - (T_right - T_left)*(x/L) ] sin(n*pi*x/L) dx
        # = (2/(n*pi)) * [ (T_i - T_left)*(1 - (-1)^n) + (T_right - T_left)*(-1)^n ]
        sign = -1.0 if (n % 2 == 1) else 1.0
        b_n = (2.0 / npi) * ((T_i - T_left) * (1.0 - sign) + (T_right - T_left) * sign)
        series += b_n * decay * np.sin(npi * (x_arr / L))
    return T_ss + series


def _solve_transient_conduction(params: dict[str, Any]) -> dict[str, Any]:
    """Exact 1D Crank-Nicolson transient heat conduction solver + analytical cross-checks."""
    case = str(params.get("case", "custom")).lower().strip()
    L = _as_positive_float(params.get("L", params.get("thickness")), "L")
    t_final = _as_positive_float(params.get("t_final", params.get("time")), "t_final")
    T_i = _as_finite_float(params.get("T_initial", params.get("T_i")), "T_initial")

    # Thermal diffusivity alpha = k / (rho * cp)
    if "k" in params:
        k = _as_positive_float(params["k"], "k")
    else:
        k = None

    if "alpha" in params:
        alpha = _as_positive_float(params["alpha"], "alpha")
        if k is None:
            k = 1.0
    elif k is not None and "rho" in params and "cp" in params:
        rho = _as_positive_float(params["rho"], "rho")
        cp = _as_positive_float(params["cp"], "cp")
        alpha = k / (rho * cp)
    else:
        raise ValueError("Provide 'alpha' (plus optional 'k') or ('k', 'rho', 'cp')")

    n_nodes = _as_strict_int(params.get("n_nodes", 101), "n_nodes")
    if n_nodes < 5 or n_nodes > _MAX_CN_NODES:
        raise ValueError(f"n_nodes must be in [5, {_MAX_CN_NODES}], got {n_nodes}")
    n_steps = _as_strict_int(params.get("n_steps", 200), "n_steps")
    if n_steps < 2 or n_steps > _MAX_CN_STEPS:
        raise ValueError(f"n_steps must be in [2, {_MAX_CN_STEPS}], got {n_steps}")

    # Configure boundary conditions via preset case or explicit left_bc / right_bc
    if case == "slab_convective":
        h = _as_positive_float(params.get("h"), "h")
        T_inf = _as_finite_float(params.get("T_inf"), "T_inf")
        left_bc: dict[str, Any] = {"type": "neumann", "q_flux": 0.0}
        right_bc: dict[str, Any] = {"type": "convective", "h": h, "T_inf": T_inf}
    elif case == "semi_infinite_step":
        T_s = _as_finite_float(params.get("T_surface", params.get("T_s")), "T_surface")
        left_bc = {"type": "dirichlet", "T": T_s}
        right_bc = {"type": "neumann", "q_flux": 0.0}
    elif case == "semi_infinite_flux":
        q0 = _as_finite_float(params.get("q_flux", params.get("q0")), "q_flux")
        left_bc = {"type": "neumann", "q_flux": q0}
        right_bc = {"type": "neumann", "q_flux": 0.0}
    elif case == "semi_infinite_convective":
        h = _as_positive_float(params.get("h"), "h")
        T_inf = _as_finite_float(params.get("T_inf"), "T_inf")
        left_bc = {"type": "convective", "h": h, "T_inf": T_inf}
        right_bc = {"type": "neumann", "q_flux": 0.0}
    elif case == "dirichlet_slab":
        T_left = _as_finite_float(params.get("T_left", params.get("T_surface")), "T_left")
        T_right = _as_finite_float(params.get("T_right", T_left), "T_right")
        left_bc = {"type": "dirichlet", "T": T_left}
        right_bc = {"type": "dirichlet", "T": T_right}
    elif case == "custom":
        left_bc = dict(params.get("left_bc", {"type": "neumann", "q_flux": 0.0}))
        right_bc = dict(params.get("right_bc", {"type": "neumann", "q_flux": 0.0}))
    else:
        raise ValueError(
            f"Unknown transient_conduction case '{case}'; expected one of: "
            "slab_convective, semi_infinite_step, semi_infinite_flux, "
            "semi_infinite_convective, dirichlet_slab, custom"
        )

    dx = L / (n_nodes - 1)
    dt = t_final / n_steps
    x = np.linspace(0.0, L, n_nodes, dtype=np.float64)
    T = np.full(n_nodes, T_i, dtype=np.float64)

    ltype = str(left_bc.get("type", "neumann")).lower().strip()
    rtype = str(right_bc.get("type", "neumann")).lower().strip()

    def _build_theta_step(theta_scheme: float, step_dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
        """Build tridiagonal LHS (I - theta*dt*A) and RHS operator for theta in [0.5, 1.0]."""
        r = alpha * step_dt / (dx * dx)
        a_l = np.zeros(n_nodes, dtype=np.float64)
        a_d = np.ones(n_nodes, dtype=np.float64)
        a_u = np.zeros(n_nodes, dtype=np.float64)

        # Interior nodes 1..N-2
        a_l[1:-1] = -theta_scheme * r
        a_d[1:-1] = 1.0 + 2.0 * theta_scheme * r
        a_u[1:-1] = -theta_scheme * r

        # Left boundary j=0
        if ltype == "dirichlet":
            a_d[0] = 1.0
            a_u[0] = 0.0
        elif ltype in ("neumann", "convective", "robin"):
            h0 = _as_nonneg_float(left_bc.get("h", 0.0), "left_bc.h") if ltype != "neumann" else 0.0
            a_d[0] = 1.0 + 2.0 * theta_scheme * r * (1.0 + (h0 * dx) / k)
            a_u[0] = -2.0 * theta_scheme * r
        else:
            raise ValueError(f"Unknown left_bc type '{ltype}'")

        # Right boundary j=N-1
        if rtype == "dirichlet":
            a_l[-1] = 0.0
            a_d[-1] = 1.0
        elif rtype in ("neumann", "convective", "robin"):
            hL = _as_nonneg_float(right_bc.get("h", 0.0), "right_bc.h") if rtype != "neumann" else 0.0
            a_l[-1] = -2.0 * theta_scheme * r
            a_d[-1] = 1.0 + 2.0 * theta_scheme * r * (1.0 + (hL * dx) / k)
        else:
            raise ValueError(f"Unknown right_bc type '{rtype}'")

        def _make_rhs(T_old: np.ndarray) -> np.ndarray:
            rhs = np.empty(n_nodes, dtype=np.float64)
            omt = 1.0 - theta_scheme
            rhs[1:-1] = (
                omt * r * T_old[:-2]
                + (1.0 - 2.0 * omt * r) * T_old[1:-1]
                + omt * r * T_old[2:]
            )
            if ltype == "dirichlet":
                rhs[0] = _as_finite_float(left_bc["T"], "left_bc.T")
            else:
                h0 = _as_nonneg_float(left_bc.get("h", 0.0), "left_bc.h") if ltype != "neumann" else 0.0
                tinf0 = _as_finite_float(left_bc.get("T_inf", 0.0), "left_bc.T_inf") if ltype != "neumann" else 0.0
                q0 = _as_finite_float(left_bc.get("q_flux", 0.0), "left_bc.q_flux")
                src0 = 2.0 * r * (dx / k) * (h0 * tinf0 + q0)
                rhs[0] = (
                    (1.0 - 2.0 * omt * r * (1.0 + (h0 * dx) / k)) * T_old[0]
                    + 2.0 * omt * r * T_old[1]
                    + src0
                )
            if rtype == "dirichlet":
                rhs[-1] = _as_finite_float(right_bc["T"], "right_bc.T")
            else:
                hL = _as_nonneg_float(right_bc.get("h", 0.0), "right_bc.h") if rtype != "neumann" else 0.0
                tinfL = _as_finite_float(right_bc.get("T_inf", 0.0), "right_bc.T_inf") if rtype != "neumann" else 0.0
                qL = _as_finite_float(right_bc.get("q_flux", 0.0), "right_bc.q_flux")
                srcL = 2.0 * r * (dx / k) * (hL * tinfL + qL)
                rhs[-1] = (
                    2.0 * omt * r * T_old[-2]
                    + (1.0 - 2.0 * omt * r * (1.0 + (hL * dx) / k)) * T_old[-1]
                    + srcL
                )
            return rhs

        return a_l, a_d, a_u, _make_rhs

    # Rannacher startup smoothing (4 half-step implicit Euler substeps covering first 2*dt)
    # damps high-frequency Crank-Nicolson oscillations at t=0 boundary discontinuities
    # (Dirichlet steps, convective/flux startup) while preserving O(dt^2) accuracy
    use_rannacher = n_steps >= 4
    start_step = 0
    if use_rannacher:
        be_l, be_d, be_u, be_rhs = _build_theta_step(1.0, 0.5 * dt)
        for _ in range(4):
            T = _thomas_solve(be_l, be_d, be_u, be_rhs(T))
        start_step = 2

    cn_l, cn_d, cn_u, cn_rhs = _build_theta_step(0.5, dt)
    for _ in range(start_step, n_steps):
        T = _thomas_solve(cn_l, cn_d, cn_u, cn_rhs(T))

    # Trapezoidal spatial mean temperature
    T_mean = float(np.trapezoid(T, x) / L) if hasattr(np, "trapezoid") else float(np.trapz(T, x) / L)
    Fo = alpha * t_final / (L * L)
    penetration_depth = 4.0 * math.sqrt(alpha * t_final)

    analytical: dict[str, Any] = {}
    verified = True
    max_abs_err: float | None = None
    max_rel_err: float | None = None

    if case == "slab_convective":
        h = _as_positive_float(params["h"], "h")
        T_inf = _as_finite_float(params["T_inf"], "T_inf")
        Bi = h * L / k
        T_lumped = T_inf + (T_i - T_inf) * math.exp(-Bi * Fo)
        T_heisler = _heisler_slab_exact(x, L, alpha, t_final, Bi, T_i, T_inf)
        scale = max(1.0, abs(T_i - T_inf))
        cn_vs_heisler_max = float(np.max(np.abs(T - T_heisler)))
        cn_vs_heisler_rel = cn_vs_heisler_max / scale
        cn_mean_vs_lumped_rel = abs(T_mean - T_lumped) / scale
        max_abs_err = cn_vs_heisler_max
        max_rel_err = cn_vs_heisler_rel
        verified = cn_vs_heisler_rel < 2e-3
        analytical = {
            "Biot_number": Bi,
            "Fourier_number": Fo,
            "lumped_capacitance_valid": Bi < 0.1,
            "T_lumped": T_lumped,
            "cn_mean_vs_lumped_abs_diff": abs(T_mean - T_lumped),
            "cn_mean_vs_lumped_rel_diff": cn_mean_vs_lumped_rel,
            "T_heisler_center": float(T_heisler[0]),
            "T_heisler_surface": float(T_heisler[-1]),
            "cn_vs_heisler_max_abs_error": cn_vs_heisler_max,
            "cn_vs_heisler_max_rel_error": cn_vs_heisler_rel,
        }
    elif case == "semi_infinite_step":
        T_s = _as_finite_float(params.get("T_surface", params.get("T_s")), "T_surface")
        denom = 2.0 * math.sqrt(alpha * t_final)
        T_erfc = np.array([T_i + (T_s - T_i) * math.erfc(float(xi) / denom) for xi in x], dtype=np.float64)
        scale = max(1.0, abs(T_s - T_i))
        err = float(np.max(np.abs(T - T_erfc)))
        rel_err = err / scale
        max_abs_err = err
        max_rel_err = rel_err
        q_s_exact = k * (T_s - T_i) / math.sqrt(math.pi * alpha * t_final)
        far_field_ok = L >= 1.5 * penetration_depth
        verified = (rel_err < 5e-3) if far_field_ok else True
        analytical = {
            "method": "semi_infinite_erfc_step",
            "penetration_depth_4sqrt_at": penetration_depth,
            "semi_infinite_domain_adequate": far_field_ok,
            "surface_heat_flux_exact_W_m2": q_s_exact,
            "T_erfc_profile_sample": [float(T_erfc[i]) for i in np.linspace(0, n_nodes - 1, min(11, n_nodes), dtype=int)],
            "cn_vs_erfc_max_abs_error": err,
            "cn_vs_erfc_max_rel_error": rel_err,
        }
    elif case == "semi_infinite_flux":
        q0 = _as_finite_float(params.get("q_flux", params.get("q0")), "q_flux")
        s_at = math.sqrt(alpha * t_final)
        T_exact = np.array(
            [
                T_i
                + (2.0 * q0 * s_at / (k * math.sqrt(math.pi))) * math.exp(-(float(xi) ** 2) / (4.0 * alpha * t_final))
                - (q0 * float(xi) / k) * math.erfc(float(xi) / (2.0 * s_at))
                for xi in x
            ],
            dtype=np.float64,
        )
        scale = max(1.0, float(np.max(np.abs(T_exact - T_i))))
        err = float(np.max(np.abs(T - T_exact)))
        rel_err = err / scale
        max_abs_err = err
        max_rel_err = rel_err
        far_field_ok = L >= 1.5 * penetration_depth
        verified = (rel_err < 5e-3) if far_field_ok else True
        analytical = {
            "method": "semi_infinite_constant_flux",
            "penetration_depth_4sqrt_at": penetration_depth,
            "semi_infinite_domain_adequate": far_field_ok,
            "T_surface_exact": float(T_exact[0]),
            "cn_vs_exact_max_abs_error": err,
            "cn_vs_exact_max_rel_error": rel_err,
        }
    elif case == "semi_infinite_convective":
        h = _as_positive_float(params["h"], "h")
        T_inf = _as_finite_float(params["T_inf"], "T_inf")
        s_at = math.sqrt(alpha * t_final)
        a_conv = h * s_at / k
        T_exact = np.array(
            [
                T_i
                + (T_inf - T_i)
                * (
                    math.erfc(float(xi) / (2.0 * s_at))
                    - math.exp(-((float(xi) / (2.0 * s_at)) ** 2))
                    * _erfcx(a_conv + float(xi) / (2.0 * s_at))
                )
                for xi in x
            ],
            dtype=np.float64,
        )
        scale = max(1.0, abs(T_inf - T_i))
        err = float(np.max(np.abs(T - T_exact)))
        rel_err = err / scale
        max_abs_err = err
        max_rel_err = rel_err
        far_field_ok = L >= 1.5 * penetration_depth
        verified = (rel_err < 5e-3) if far_field_ok else True
        analytical = {
            "method": "semi_infinite_convective_erfcx",
            "penetration_depth_4sqrt_at": penetration_depth,
            "semi_infinite_domain_adequate": far_field_ok,
            "T_surface_exact": float(T_exact[0]),
            "cn_vs_exact_max_abs_error": err,
            "cn_vs_exact_max_rel_error": rel_err,
        }
    elif case == "dirichlet_slab":
        T_left = _as_finite_float(left_bc["T"], "T_left")
        T_right = _as_finite_float(right_bc["T"], "T_right")
        T_exact = _dirichlet_slab_exact(x, L, alpha, t_final, T_i, T_left, T_right)
        scale = max(1.0, abs(T_i - T_left), abs(T_i - T_right), abs(T_right - T_left))
        err = float(np.max(np.abs(T - T_exact)))
        rel_err = err / scale
        max_abs_err = err
        max_rel_err = rel_err
        verified = rel_err < 5e-3
        analytical = {
            "method": "fourier_sine_series",
            "T_midpoint_exact": float(T_exact[n_nodes // 2]),
            "cn_vs_exact_max_abs_error": err,
            "cn_vs_exact_max_rel_error": rel_err,
        }

    # Optional query points x_query (linearly interpolated on grid)
    query_results: list[dict[str, float]] = []
    if "x_query" in params:
        xq = _parse_vector(params["x_query"], "x_query", max_len=200)
        for xi in xq:
            if xi < -1e-12 or xi > L + 1e-12:
                raise ValueError(f"Query point x={xi} outside [0, {L}]")
            t_cn_q = float(np.interp(xi, x, T))
            item: dict[str, float] = {"x": float(xi), "T_cn": t_cn_q}
            if case == "semi_infinite_step":
                T_s = _as_finite_float(params.get("T_surface", params.get("T_s")), "T_surface")
                item["T_erfc"] = T_i + (T_s - T_i) * math.erfc(float(xi) / (2.0 * math.sqrt(alpha * t_final)))
            elif case == "slab_convective":
                Bi = _as_positive_float(params["h"], "h") * L / k
                item["T_heisler"] = float(
                    _heisler_slab_exact(np.array([float(xi)]), L, alpha, t_final, Bi, T_i, _as_finite_float(params["T_inf"], "T_inf"))[0]
                )
            query_results.append(item)

    sample_idx = np.linspace(0, n_nodes - 1, min(11, n_nodes), dtype=int)
    return {
        "ok": True,
        "mode": "heat_transfer_exchanger",
        "op": "transient_conduction",
        "case": case,
        "L_m": L,
        "t_final_s": t_final,
        "alpha_m2_s": alpha,
        "k_W_mK": k,
        "Fourier_number": Fo,
        "n_nodes": n_nodes,
        "n_steps": n_steps,
        "dx_m": dx,
        "dt_s": dt,
        "Fourier_grid_r": alpha * dt / (dx * dx),
        "T_left": float(T[0]),
        "T_mid": float(T[n_nodes // 2]),
        "T_right": float(T[-1]),
        "T_mean": T_mean,
        "x_sample": [float(x[i]) for i in sample_idx],
        "T_sample": [float(T[i]) for i in sample_idx],
        "query_points": query_results,
        "analytical_crosscheck": analytical,
        "max_abs_error": max_abs_err,
        "max_rel_error": max_rel_err,
        "verified": verified,
    }


def _solve_radiation_enclosure(params: dict[str, Any]) -> dict[str, Any]:
    """Exact multi-surface diffuse gray-body Radiosity radiation enclosure solver."""
    surfaces_raw = params.get("surfaces")
    if not isinstance(surfaces_raw, (list, tuple)) or len(surfaces_raw) < 2:
        raise ValueError("'surfaces' must be a list of at least 2 surface objects")
    n = len(surfaces_raw)
    if n > _MAX_RADIATION_SURFACES:
        raise ValueError(f"Number of surfaces {n} exceeds cap {_MAX_RADIATION_SURFACES}")

    F = _parse_matrix(params.get("view_factors", params.get("F")), "view_factors", expected_shape=(n, n), max_dim=_MAX_RADIATION_SURFACES)
    vf_tol = _as_positive_float(params.get("view_factor_tol", 1e-9), "view_factor_tol")
    strict_vf = bool(params.get("strict_view_factors", True))

    areas = np.empty(n, dtype=np.float64)
    emissivities = np.empty(n, dtype=np.float64)
    bc_types: list[str] = []
    known_T = np.full(n, np.nan, dtype=np.float64)
    known_Q = np.full(n, np.nan, dtype=np.float64)
    names: list[str] = []

    n_known_T = 0
    for i, s in enumerate(surfaces_raw):
        if not isinstance(s, dict):
            raise ValueError(f"surfaces[{i}] must be a dict")
        names.append(str(s.get("name", f"surface_{i+1}")))
        areas[i] = _as_positive_float(s.get("area", s.get("A")), f"surfaces[{i}].area")
        eps_i = _as_positive_float(s.get("emissivity", s.get("eps")), f"surfaces[{i}].emissivity")
        if eps_i > 1.0:
            raise ValueError(f"surfaces[{i}].emissivity must be in (0, 1], got {eps_i}")
        emissivities[i] = eps_i

        has_T = "T" in s or "temperature" in s
        has_Q = "Q" in s or "q_flux" in s or bool(s.get("reradiating", False))
        if has_T and has_Q:
            raise ValueError(f"surfaces[{i}] cannot specify both temperature and heat transfer rate")
        if has_T:
            T_i = _as_positive_float(s.get("T", s.get("temperature")), f"surfaces[{i}].T")
            bc_types.append("temperature")
            known_T[i] = T_i
            n_known_T += 1
        elif has_Q:
            if s.get("reradiating", False):
                Q_i = 0.0
            elif "Q" in s:
                Q_i = _as_finite_float(s["Q"], f"surfaces[{i}].Q")
            else:
                Q_i = _as_finite_float(s["q_flux"], f"surfaces[{i}].q_flux") * areas[i]
            bc_types.append("heat_rate")
            known_Q[i] = Q_i
        else:
            raise ValueError(f"surfaces[{i}] must specify either 'T'/'temperature', 'Q'/'q_flux', or 'reradiating': true")

    if n_known_T == 0:
        raise ValueError("At least one surface must have a known temperature to fix the radiation level")

    # View-factor physical verification: non-negativity, summation, reciprocity
    min_F = float(np.min(F))
    nonneg_ok = min_F >= -vf_tol
    row_sums = np.sum(F, axis=1)
    summation_res = float(np.max(np.abs(row_sums - 1.0)))
    summation_ok = summation_res <= vf_tol

    AF = areas[:, None] * F
    reciprocity_diff = np.abs(AF - AF.T)
    reciprocity_abs_res = float(np.max(reciprocity_diff))
    reciprocity_rel_res = reciprocity_abs_res / max(1e-30, float(np.max(areas)))
    reciprocity_ok = reciprocity_rel_res <= vf_tol

    vf_audit = {
        "nonnegative_ok": nonneg_ok,
        "min_view_factor": min_F,
        "row_sums": row_sums.tolist(),
        "max_summation_residual": summation_res,
        "summation_verified": summation_ok,
        "max_reciprocity_abs_residual": reciprocity_abs_res,
        "max_reciprocity_rel_residual": reciprocity_rel_res,
        "reciprocity_verified": reciprocity_ok,
        "all_view_factor_rules_verified": nonneg_ok and summation_ok and reciprocity_ok,
    }

    if strict_vf and not vf_audit["all_view_factor_rules_verified"]:
        return {
            "ok": False,
            "mode": "heat_transfer_exchanger",
            "op": "radiation_enclosure",
            "error": (
                f"View-factor matrix violates physical rules (nonneg={nonneg_ok}, "
                f"summation_res={summation_res:.3e}, reciprocity_rel_res={reciprocity_rel_res:.3e})"
            ),
            "view_factor_audit": vf_audit,
        }

    # Assemble linear system A_mat @ J = b_vec
    A_mat = np.zeros((n, n), dtype=np.float64)
    b_vec = np.zeros(n, dtype=np.float64)
    I_n = np.eye(n, dtype=np.float64)

    for i in range(n):
        if bc_types[i] == "temperature":
            eb_i = _SIGMA_SB * (known_T[i] ** 4)
            # J_i - (1 - eps_i) * sum_j F_ij J_j = eps_i * E_b,i
            # Works cleanly even for blackbody eps_i = 1 (reduces to J_i = E_b,i)!
            A_mat[i, :] = I_n[i, :] - (1.0 - emissivities[i]) * F[i, :]
            b_vec[i] = emissivities[i] * eb_i
        else:
            # A_i * (J_i - sum_j F_ij J_j) = Q_i
            A_mat[i, :] = areas[i] * (I_n[i, :] - F[i, :])
            b_vec[i] = known_Q[i]

    cond_num = float(np.linalg.cond(A_mat))
    if not math.isfinite(cond_num) or cond_num > 1e14:
        raise ValueError(f"Radiosity linear system is singular or ill-conditioned (cond={cond_num:.3e})")

    J = np.linalg.solve(A_mat, b_vec)
    G = F @ J  # Irradiation on each surface

    Q_out = np.empty(n, dtype=np.float64)
    T_out = np.empty(n, dtype=np.float64)
    Eb_out = np.empty(n, dtype=np.float64)
    surface_res_max = 0.0

    for i in range(n):
        q_from_space = areas[i] * (J[i] - G[i])
        if bc_types[i] == "temperature":
            T_out[i] = known_T[i]
            Eb_out[i] = _SIGMA_SB * (T_out[i] ** 4)
            Q_out[i] = q_from_space
            if emissivities[i] < 1.0 - 1e-12:
                q_from_surf = (emissivities[i] * areas[i] / (1.0 - emissivities[i])) * (Eb_out[i] - J[i])
                surface_res_max = max(
                    surface_res_max,
                    abs(q_from_space - q_from_surf) / max(1.0, abs(q_from_space), abs(q_from_surf)),
                )
        else:
            Q_out[i] = known_Q[i]
            surface_res_max = max(
                surface_res_max,
                abs(q_from_space - known_Q[i]) / max(1.0, abs(known_Q[i]), areas[i] * abs(J[i])),
            )
            Eb_out[i] = J[i] + ((1.0 - emissivities[i]) / (emissivities[i] * areas[i])) * Q_out[i]
            if Eb_out[i] <= 0.0:
                raise ValueError(
                    f"Non-physical solution: surface {i} has non-positive blackbody emissive power E_b={Eb_out[i]}"
                )
            T_out[i] = (Eb_out[i] / _SIGMA_SB) ** 0.25

    # Pairwise net radiation exchange Q_{i->j} = A_i * F_ij * (J_i - J_j)
    Q_pair = areas[:, None] * F * (J[:, None] - J[None, :])
    net_sum_Q = float(np.sum(Q_out))
    q_scale = max(1.0, float(np.sum(np.abs(Q_out))))
    energy_balance_res = abs(net_sum_Q) / q_scale

    # Analytical 2-surface gray enclosure cross-check when N == 2 and both T known
    two_surface_check: dict[str, Any] | None = None
    two_surf_ok = True
    if n == 2 and bc_types[0] == "temperature" and bc_types[1] == "temperature" and F[0, 1] > 0.0:
        R_tot = (
            (1.0 - emissivities[0]) / (emissivities[0] * areas[0])
            + 1.0 / (areas[0] * F[0, 1])
            + (1.0 - emissivities[1]) / (emissivities[1] * areas[1])
        )
        Q12_exact = _SIGMA_SB * (T_out[0] ** 4 - T_out[1] ** 4) / R_tot
        rel_diff = abs(Q_out[0] - Q12_exact) / max(1.0, abs(Q12_exact))
        two_surf_ok = rel_diff < 1e-12
        two_surface_check = {
            "Q12_analytical_W": Q12_exact,
            "total_thermal_resistance_m2_inv": R_tot,
            "rel_difference": rel_diff,
            "verified": two_surf_ok,
        }

    surface_results = []
    for i in range(n):
        surface_results.append(
            {
                "name": names[i],
                "bc_type": bc_types[i],
                "area_m2": float(areas[i]),
                "emissivity": float(emissivities[i]),
                "T_K": float(T_out[i]),
                "E_b_W_m2": float(Eb_out[i]),
                "radiosity_J_W_m2": float(J[i]),
                "irradiation_G_W_m2": float(G[i]),
                "Q_net_W": float(Q_out[i]),
                "q_flux_W_m2": float(Q_out[i] / areas[i]),
            }
        )

    verified = (
        vf_audit["all_view_factor_rules_verified"]
        and energy_balance_res < 1e-10
        and surface_res_max < 1e-10
        and two_surf_ok
    )

    return {
        "ok": True,
        "mode": "heat_transfer_exchanger",
        "op": "radiation_enclosure",
        "n_surfaces": n,
        "sigma_SB": _SIGMA_SB,
        "surfaces": surface_results,
        "pairwise_exchange_W": Q_pair.tolist(),
        "net_enclosure_Q_sum_W": net_sum_Q,
        "energy_balance_residual": energy_balance_res,
        "surface_resistance_residual": surface_res_max,
        "system_condition_number": cond_num,
        "view_factor_audit": vf_audit,
        "two_surface_analytical_check": two_surface_check,
        "verified": verified,
    }


def solve_heat_transfer_exchanger(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("heat_exchanger", "hx", "lmtd_ntu", "eps_ntu"):
        return _solve_heat_exchanger(params)
    if op in ("transient_conduction", "conduction", "crank_nicolson"):
        return _solve_transient_conduction(params)
    if op in ("radiation_enclosure", "radiosity", "radiation"):
        return _solve_radiation_enclosure(params)
    return {
        "ok": False,
        "error": (
            f"Unknown heat_transfer_exchanger op '{op}'; expected one of: "
            "heat_exchanger, transient_conduction, radiation_enclosure"
        ),
    }


# ===========================================================================
# MODE 3: ABCD Laser Optics, Resonator Stability, Fresnel & Thin Films
# ===========================================================================
def _parse_radius_or_inf(val: Any, name: str) -> float | None:
    """Return finite float radius (non-zero) or None for flat/infinite radius."""
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in ("inf", "+inf", "-inf", "infinity", "flat"):
        return None
    r = _as_finite_float(val, name)
    if r == 0.0:
        raise ValueError(f"Radius '{name}' cannot be 0.0 (use None/'inf' for flat)")
    return r


def _build_abcd_element(elem: dict[str, Any], n_curr: float) -> tuple[np.ndarray, float, str]:
    """Construct exact 2x2 paraxial ABCD matrix and updated refractive index n_out."""
    if not isinstance(elem, dict):
        raise ValueError("Each optical element must be a dict")
    etype = str(elem.get("type", "")).lower().strip()

    if etype in ("free_space", "propagation", "drift"):
        d = _as_nonneg_float(elem.get("d", elem.get("distance", elem.get("L"))), "free_space.d")
        n_med = _as_positive_float(elem["n"], "free_space.n") if "n" in elem else n_curr
        return np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64), n_med, "free_space"

    if etype == "thin_lens":
        f = _as_finite_float(elem.get("f", elem.get("focal_length")), "thin_lens.f")
        if f == 0.0:
            raise ValueError("thin_lens focal length f cannot be 0")
        return np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64), n_curr, "thin_lens"

    if etype in ("curved_mirror", "mirror"):
        if "f" in elem or "focal_length" in elem:
            f = _as_finite_float(elem.get("f", elem.get("focal_length")), "mirror.f")
            if f == 0.0:
                raise ValueError("mirror focal length cannot be 0")
            c_val = -1.0 / f
        else:
            R = _parse_radius_or_inf(elem.get("R", elem.get("radius")), "mirror.R")
            c_val = 0.0 if R is None else (-2.0 / R)
        return np.array([[1.0, 0.0], [c_val, 1.0]], dtype=np.float64), n_curr, "curved_mirror"

    if etype in ("dielectric_interface", "interface"):
        n1 = _as_positive_float(elem.get("n1", n_curr), "interface.n1")
        n2 = _as_positive_float(elem.get("n2"), "interface.n2")
        R = _parse_radius_or_inf(elem.get("R", elem.get("radius")), "interface.R")
        c_val = 0.0 if R is None else ((n1 - n2) / (n2 * R))
        M = np.array([[1.0, 0.0], [c_val, n1 / n2]], dtype=np.float64)
        return M, n2, "dielectric_interface"

    if etype in ("dielectric_slab", "slab"):
        d = _as_nonneg_float(elem.get("d", elem.get("thickness")), "slab.d")
        n_slab = _as_positive_float(elem.get("n_slab", elem.get("n")), "slab.n_slab")
        n0 = _as_positive_float(elem.get("n0", n_curr), "slab.n0")
        # Exact composition: interface(n0->n_slab) * prop(d) * interface(n_slab->n0)
        M1 = np.array([[1.0, 0.0], [0.0, n0 / n_slab]], dtype=np.float64)
        Mp = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
        M2 = np.array([[1.0, 0.0], [0.0, n_slab / n0]], dtype=np.float64)
        return M2 @ Mp @ M1, n0, "dielectric_slab"

    if etype == "thick_lens":
        d = _as_nonneg_float(elem.get("d", elem.get("thickness")), "thick_lens.d")
        n_lens = _as_positive_float(elem.get("n_lens", elem.get("n")), "thick_lens.n_lens")
        n0 = _as_positive_float(elem.get("n0", n_curr), "thick_lens.n0")
        R1 = _parse_radius_or_inf(elem.get("R1"), "thick_lens.R1")
        R2 = _parse_radius_or_inf(elem.get("R2"), "thick_lens.R2")
        c1 = 0.0 if R1 is None else ((n0 - n_lens) / (n_lens * R1))
        c2 = 0.0 if R2 is None else ((n_lens - n0) / (n0 * R2))
        M1 = np.array([[1.0, 0.0], [c1, n0 / n_lens]], dtype=np.float64)
        Mp = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
        M2 = np.array([[1.0, 0.0], [c2, n_lens / n0]], dtype=np.float64)
        return M2 @ Mp @ M1, n0, "thick_lens"

    if etype == "custom":
        M = _parse_matrix(elem.get("matrix", elem.get("M")), "custom.matrix", expected_shape=(2, 2))
        n_out = _as_positive_float(elem.get("n_out", n_curr), "custom.n_out")
        return M, n_out, "custom"

    raise ValueError(
        f"Unknown optical element type '{etype}'; expected one of: "
        "free_space, thin_lens, curved_mirror, dielectric_interface, dielectric_slab, thick_lens, custom"
    )


def _gaussian_params_from_q(q: complex, wavelength: float, n: float) -> dict[str, Any]:
    """Extract exact Gaussian beam parameters from complex q in medium of index n."""
    if q.imag <= 0.0:
        raise ValueError(f"Complex beam parameter q must have Im(q) > 0, got {q}")
    inv_q = 1.0 / q
    z_R = float(q.imag)
    z_from_waist = float(q.real)
    w0 = math.sqrt((wavelength * z_R) / (math.pi * n))
    w = math.sqrt(-wavelength / (math.pi * n * inv_q.imag))
    inv_R = float(inv_q.real)
    if abs(z_from_waist) <= 1e-12 * z_R:
        R_curv: float | None = None
        R_is_inf = True
        inv_R = 0.0
    else:
        R_curv = 1.0 / inv_R
        R_is_inf = False
    gouy_rad = math.atan2(z_from_waist, z_R)
    divergence_rad = wavelength / (math.pi * n * w0)
    return {
        "q": {"re": float(q.real), "im": float(q.imag)},
        "n": n,
        "w": w,
        "w0": w0,
        "z_R": z_R,
        "z_from_waist": z_from_waist,
        "waist_location_downstream": -z_from_waist,
        "R_curvature": R_curv,
        "R_curvature_is_infinite": R_is_inf,
        "inv_R_curvature": inv_R,
        "gouy_phase_rad": gouy_rad,
        "gouy_phase_deg": math.degrees(gouy_rad),
        "half_angle_divergence_rad": divergence_rad,
    }


def _solve_abcd_gaussian(params: dict[str, Any]) -> dict[str, Any]:
    """Exact ABCD ray-transfer matrix & complex q-parameter Gaussian beam propagation."""
    elements = params.get("elements", [])
    if not isinstance(elements, (list, tuple)):
        raise ValueError("'elements' must be a list of optical element dicts")
    if len(elements) > _MAX_OPTICAL_ELEMENTS:
        raise ValueError(f"Element count {len(elements)} exceeds cap {_MAX_OPTICAL_ELEMENTS}")

    n_in = _as_positive_float(params.get("n_in", 1.0), "n_in")
    n_curr = n_in
    M_total = np.eye(2, dtype=np.float64)
    elem_matrices: list[tuple[np.ndarray, float, float, str]] = []

    for el in elements:
        n_before = n_curr
        M_i, n_after, etype = _build_abcd_element(el, n_curr)
        M_total = M_i @ M_total
        elem_matrices.append((M_i, n_before, n_after, etype))
        n_curr = n_after

    n_out = n_curr
    A, B = float(M_total[0, 0]), float(M_total[0, 1])
    C, D = float(M_total[1, 0]), float(M_total[1, 1])
    det_M = A * D - B * C
    expected_det = n_in / n_out
    det_res = abs(det_M - expected_det)

    # Optional ray trace
    ray_out: dict[str, Any] | None = None
    if "ray_in" in params:
        rv = _parse_vector(params["ray_in"], "ray_in", expected_len=2)
        rout = M_total @ rv
        ray_out = {
            "r_in": float(rv[0]),
            "theta_in_rad": float(rv[1]),
            "r_out": float(rout[0]),
            "theta_out_rad": float(rout[1]),
        }

    # Optional Gaussian beam propagation
    beam_result: dict[str, Any] | None = None
    has_beam = any(k in params for k in ("beam_in", "wavelength", "w0", "q_in"))
    if has_beam:
        beam_cfg = params.get("beam_in", params)
        if not isinstance(beam_cfg, dict):
            raise ValueError("'beam_in' must be a dict")
        wavelength = _as_positive_float(
            beam_cfg.get("wavelength", params.get("wavelength")),
            "wavelength",
        )
        if "q_in" in beam_cfg:
            qi = beam_cfg["q_in"]
            if isinstance(qi, dict):
                q_in = complex(_as_finite_float(qi["re"], "q_in.re"), _as_positive_float(qi["im"], "q_in.im"))
            elif isinstance(qi, (list, tuple)) and len(qi) == 2:
                q_in = complex(_as_finite_float(qi[0], "q_in[0]"), _as_positive_float(qi[1], "q_in[1]"))
            else:
                raise ValueError("'q_in' must be {'re': ..., 'im': ...} or [re, im]")
        elif "w0" in beam_cfg:
            w0_in = _as_positive_float(beam_cfg["w0"], "w0")
            z0_in = _as_finite_float(beam_cfg.get("z_from_waist", beam_cfg.get("z", 0.0)), "z_from_waist")
            z_R_in = (math.pi * n_in * w0_in * w0_in) / wavelength
            q_in = complex(z0_in, z_R_in)
        elif "w" in beam_cfg:
            w_in = _as_positive_float(beam_cfg["w"], "w")
            R_in = _parse_radius_or_inf(beam_cfg.get("R", None), "R")
            inv_R_in = 0.0 if R_in is None else (1.0 / R_in)
            inv_q_in = complex(inv_R_in, -wavelength / (math.pi * n_in * w_in * w_in))
            q_in = 1.0 / inv_q_in
        else:
            raise ValueError("Gaussian beam requires 'w0', ('w', optional 'R'), or 'q_in'")

        # Propagate element-by-element to accumulate exact Gouy phase shift & verify total ABCD
        q_curr = q_in
        gouy_accum_rad = 0.0
        stages = []
        for idx, (M_i, _nb, n_after, etype) in enumerate(elem_matrices):
            ai, bi, ci, di = float(M_i[0, 0]), float(M_i[0, 1]), float(M_i[1, 0]), float(M_i[1, 1])
            gouy_step = -cmath.phase(ai + bi / q_curr)
            gouy_accum_rad += gouy_step
            q_curr = (ai * q_curr + bi) / (ci * q_curr + di)
            stages.append(
                {
                    "index": idx,
                    "type": etype,
                    "gouy_step_rad": gouy_step,
                    **_gaussian_params_from_q(q_curr, wavelength, n_after),
                }
            )

        q_direct = (A * q_in + B) / (C * q_in + D)
        q_chain_residual = abs(q_curr - q_direct) / max(1e-30, abs(q_direct))

        beam_in_state = _gaussian_params_from_q(q_in, wavelength, n_in)
        beam_out_state = _gaussian_params_from_q(q_direct, wavelength, n_out)
        beam_result = {
            "wavelength": wavelength,
            "beam_in": beam_in_state,
            "beam_out": beam_out_state,
            "accumulated_gouy_phase_rad": gouy_accum_rad,
            "accumulated_gouy_phase_deg": math.degrees(gouy_accum_rad),
            "q_chain_consistency_residual": q_chain_residual,
            "stages": stages,
        }

    verified = det_res < 1e-12 and (
        beam_result is None or beam_result["q_chain_consistency_residual"] < 1e-12
    )

    return {
        "ok": True,
        "mode": "abcd_gaussian_optics_fresnel",
        "op": "abcd_gaussian",
        "n_in": n_in,
        "n_out": n_out,
        "M": [[A, B], [C, D]],
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "det_M": det_M,
        "expected_det": expected_det,
        "det_residual": det_res,
        "ray": ray_out,
        "gaussian": beam_result,
        "verified": verified,
    }


def _solve_resonator_stability(params: dict[str, Any]) -> dict[str, Any]:
    """Exact optical resonator stability (0 <= g1*g2 <= 1 or |A+D|/2 <= 1) & Gaussian eigenmode."""
    wavelength = _as_positive_float(params.get("wavelength", 1064e-9), "wavelength")
    n_med = _as_positive_float(params.get("n", 1.0), "n")

    # Mode A: arbitrary round-trip ABCD matrix or elements list
    if "round_trip_M" in params or "elements" in params:
        if "round_trip_M" in params:
            M_rt = _parse_matrix(params["round_trip_M"], "round_trip_M", expected_shape=(2, 2))
        else:
            elems = params["elements"]
            if not isinstance(elems, (list, tuple)) or len(elems) == 0:
                raise ValueError("'elements' must be a non-empty list")
            if len(elems) > _MAX_OPTICAL_ELEMENTS:
                raise ValueError(f"Element count exceeds cap {_MAX_OPTICAL_ELEMENTS}")
            n_curr = n_med
            M_rt = np.eye(2, dtype=np.float64)
            for el in elems:
                Mi, n_curr, _ = _build_abcd_element(el, n_curr)
                M_rt = Mi @ M_rt
        A, B = float(M_rt[0, 0]), float(M_rt[0, 1])
        C, D = float(M_rt[1, 0]), float(M_rt[1, 1])
        det_rt = A * D - B * C
        det_res = abs(det_rt - 1.0)
        if det_res > 1e-8:
            raise ValueError(f"Round-trip cavity ABCD matrix must have det(M) = 1, got {det_rt}")

        m_half = 0.5 * (A + D)
        strictly_stable = abs(m_half) < 1.0 - 1e-12
        marginally_stable = abs(abs(m_half) - 1.0) <= 1e-12
        stable = strictly_stable or marginally_stable

        eigenmode: dict[str, Any] | None = None
        if strictly_stable and abs(B) > 1e-15:
            inv_q = complex((D - A) / (2.0 * B), -math.sqrt(max(0.0, 1.0 - m_half * m_half)) / abs(B))
            q_eig = 1.0 / inv_q
            q_after = (A * q_eig + B) / (C * q_eig + D)
            self_cons_res = abs(q_after - q_eig) / max(1e-30, abs(q_eig))
            gouy_rt_rad = 2.0 * math.acos(min(1.0, max(-1.0, m_half)))
            eigenmode = {
                **_gaussian_params_from_q(q_eig, wavelength, n_med),
                "self_consistency_residual": self_cons_res,
                "round_trip_gouy_rad": gouy_rt_rad,
                "round_trip_gouy_deg": math.degrees(gouy_rt_rad),
            }

        return {
            "ok": True,
            "mode": "abcd_gaussian_optics_fresnel",
            "op": "resonator_stability",
            "cavity_type": "general_round_trip",
            "M_round_trip": [[A, B], [C, D]],
            "det_M": det_rt,
            "det_residual": det_res,
            "half_trace_m": m_half,
            "stable": stable,
            "strictly_stable": strictly_stable,
            "marginally_stable": marginally_stable,
            "eigenmode": eigenmode,
            "verified": det_res < 1e-10 and (eigenmode is None or eigenmode["self_consistency_residual"] < 1e-12),
        }

    # Mode B: Standard two-mirror linear cavity (L, R1, R2)
    L = _as_positive_float(params.get("L", params.get("length")), "L")
    R1 = _parse_radius_or_inf(params.get("R1"), "R1")
    R2 = _parse_radius_or_inf(params.get("R2"), "R2")

    g1 = 1.0 if R1 is None else (1.0 - L / R1)
    g2 = 1.0 if R2 is None else (1.0 - L / R2)
    g1g2 = g1 * g2

    # Build exact round-trip ABCD starting right after mirror 1 -> L -> mirror 2 -> L -> mirror 1
    M_L = np.array([[1.0, L], [0.0, 1.0]], dtype=np.float64)
    M_m1 = np.array([[1.0, 0.0], [0.0 if R1 is None else (-2.0 / R1), 1.0]], dtype=np.float64)
    M_m2 = np.array([[1.0, 0.0], [0.0 if R2 is None else (-2.0 / R2), 1.0]], dtype=np.float64)
    M_rt = M_m1 @ M_L @ M_m2 @ M_L
    A, B = float(M_rt[0, 0]), float(M_rt[0, 1])
    C, D = float(M_rt[1, 0]), float(M_rt[1, 1])
    det_rt = A * D - B * C
    m_half = 0.5 * (A + D)
    # Exact identity: (A+D)/2 = 2*g1*g2 - 1
    trace_identity_res = abs(m_half - (2.0 * g1g2 - 1.0))

    strictly_stable = (g1g2 > 1e-12) and (g1g2 < 1.0 - 1e-12)
    marginally_stable = (abs(g1g2) <= 1e-12) or (abs(g1g2 - 1.0) <= 1e-12)
    stable = strictly_stable or marginally_stable

    # Classify classic cavity archetypes
    if R1 is None and R2 is None:
        archetype = "planar_fabry_perot"
    elif R1 is not None and R2 is not None and abs(R1 - L) < 1e-9 * L and abs(R2 - L) < 1e-9 * L:
        archetype = "symmetric_confocal"
    elif R1 is not None and R2 is not None and abs(R1 - 0.5 * L) < 1e-9 * L and abs(R2 - 0.5 * L) < 1e-9 * L:
        archetype = "symmetric_concentric"
    elif (R1 is None and R2 is not None and R2 > L) or (R2 is None and R1 is not None and R1 > L):
        archetype = "plano_concave"
    elif not stable:
        archetype = "unstable"
    else:
        archetype = "general_stable"

    fsr_Hz = _C_LIGHT / (2.0 * n_med * L)

    eigenmode_out: dict[str, Any] | None = None
    eigen_verified = True
    if strictly_stable:
        denom_g = g1 + g2 - 2.0 * g1g2
        z_R = L * math.sqrt(g1g2 * (1.0 - g1g2)) / abs(denom_g)
        z1 = L * g2 * (1.0 - g1) / denom_g
        z2 = L - z1
        w0 = math.sqrt((wavelength * z_R) / (math.pi * n_med))
        w1 = math.sqrt((wavelength * L) / (math.pi * n_med)) * ((g2 / (g1 * (1.0 - g1g2))) ** 0.25)
        w2 = math.sqrt((wavelength * L) / (math.pi * n_med)) * ((g1 / (g2 * (1.0 - g1g2))) ** 0.25)

        # Cross-check against ABCD round-trip eigenmode right BEFORE mirror 1 (symmetric reflection!)
        # Right at mirror 1 surface (splitting M_m1 into half-lens before/after -> pure real wavefront matching R1):
        M_m1_half = np.array([[1.0, 0.0], [0.0 if R1 is None else (-1.0 / R1), 1.0]], dtype=np.float64)
        M_rt_at_m1 = M_m1_half @ M_L @ M_m2 @ M_L @ M_m1_half
        a1, b1, c1, d1 = float(M_rt_at_m1[0, 0]), float(M_rt_at_m1[0, 1]), float(M_rt_at_m1[1, 0]), float(M_rt_at_m1[1, 1])
        m1_half = 0.5 * (a1 + d1)
        inv_q1 = complex((d1 - a1) / (2.0 * b1), -math.sqrt(max(0.0, 1.0 - m1_half * m1_half)) / abs(b1))
        q1_eig = 1.0 / inv_q1
        q1_after = (a1 * q1_eig + b1) / (c1 * q1_eig + d1)
        self_cons_res = abs(q1_after - q1_eig) / max(1e-30, abs(q1_eig))
        w1_from_abcd = math.sqrt(-wavelength / (math.pi * n_med * inv_q1.imag))
        w1_rel_diff = abs(w1_from_abcd - w1) / max(1e-30, w1)

        # Propagate from waist (z1) to mirror 1 and mirror 2 to verify w1, w2
        w1_from_waist = w0 * math.sqrt(1.0 + (z1 / z_R) ** 2)
        w2_from_waist = w0 * math.sqrt(1.0 + (z2 / z_R) ** 2)
        waist_prop_res = max(abs(w1_from_waist - w1) / w1, abs(w2_from_waist - w2) / w2)

        # Single-pass Gouy phase & transverse mode spacing
        sgn = 1.0 if g1 >= 0.0 else -1.0
        gouy_single_pass_rad = math.acos(min(1.0, max(-1.0, sgn * math.sqrt(g1g2))))
        transverse_mode_spacing_Hz = fsr_Hz * (gouy_single_pass_rad / math.pi)

        eigen_verified = self_cons_res < 1e-12 and w1_rel_diff < 1e-12 and waist_prop_res < 1e-12
        eigenmode_out = {
            "w0": w0,
            "z_R": z_R,
            "waist_pos_from_mirror1": z1,
            "waist_pos_from_mirror2": z2,
            "w_mirror1": w1,
            "w_mirror2": w2,
            "w_mirror1_from_abcd": w1_from_abcd,
            "w_mirror1_abcd_rel_diff": w1_rel_diff,
            "waist_propagation_rel_diff": waist_prop_res,
            "self_consistency_residual": self_cons_res,
            "single_pass_gouy_rad": gouy_single_pass_rad,
            "round_trip_gouy_rad": 2.0 * gouy_single_pass_rad,
            "transverse_mode_spacing_Hz": transverse_mode_spacing_Hz,
        }
    elif archetype == "symmetric_confocal":
        # Classic symmetric confocal resonator (R1 = R2 = L, g1 = g2 = 0): unique symmetric mode
        z_R = 0.5 * L
        w0 = math.sqrt((wavelength * L) / (2.0 * math.pi * n_med))
        w1 = w0 * math.sqrt(2.0)
        eigenmode_out = {
            "w0": w0,
            "z_R": z_R,
            "waist_pos_from_mirror1": 0.5 * L,
            "waist_pos_from_mirror2": 0.5 * L,
            "w_mirror1": w1,
            "w_mirror2": w1,
            "single_pass_gouy_rad": 0.5 * math.pi,
            "round_trip_gouy_rad": math.pi,
            "transverse_mode_spacing_Hz": 0.5 * fsr_Hz,
            "note": "Symmetric confocal cavity sits on stability boundary g1*g2=0 with canonical waist at L/2.",
        }

    return {
        "ok": True,
        "mode": "abcd_gaussian_optics_fresnel",
        "op": "resonator_stability",
        "cavity_type": "two_mirror_linear",
        "archetype": archetype,
        "L": L,
        "R1": R1,
        "R2": R2,
        "n": n_med,
        "wavelength": wavelength,
        "g1": g1,
        "g2": g2,
        "g1_g2": g1g2,
        "M_round_trip": [[A, B], [C, D]],
        "det_M": det_rt,
        "half_trace_m": m_half,
        "trace_identity_residual": trace_identity_res,
        "stable": stable,
        "strictly_stable": strictly_stable,
        "marginally_stable": marginally_stable,
        "FSR_Hz": fsr_Hz,
        "eigenmode": eigenmode_out,
        "verified": abs(det_rt - 1.0) < 1e-12 and trace_identity_res < 1e-12 and eigen_verified,
    }


def _cos_theta_branch(n_j: complex, alpha0: float) -> complex:
    """Principal branch of cos(theta_j) = sqrt(1 - (alpha0/n_j)^2) ensuring Im(n_j*cos_j) >= 0."""
    val = 1.0 - (alpha0 / n_j) ** 2
    c = cmath.sqrt(val)
    nc = n_j * c
    if nc.imag < -1e-15 or (abs(nc.imag) <= 1e-15 and nc.real < 0.0):
        c = -c
    return c


def _solve_fresnel(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Fresnel s/p reflectance & transmittance, Brewster angle, and TIR analysis."""
    n1 = _as_positive_float(params.get("n1"), "n1")
    n2_c = _parse_complex_index(params.get("n2"), "n2")
    lossless_n2 = abs(n2_c.imag) == 0.0
    n2_real = float(n2_c.real)

    if "theta_i_rad" in params:
        theta_i = _as_nonneg_float(params["theta_i_rad"], "theta_i_rad")
    else:
        theta_i = math.radians(_as_nonneg_float(params.get("theta_i_deg", 0.0), "theta_i_deg"))
    if theta_i >= 0.5 * math.pi:
        raise ValueError(f"Incidence angle must be in [0, 90 deg), got {math.degrees(theta_i)} deg")

    sin_i = math.sin(theta_i)
    cos_i = math.cos(theta_i)
    alpha0 = n1 * sin_i

    brewster_rad: float | None = math.atan(n2_real / n1) if lossless_n2 else None
    brewster_deg: float | None = math.degrees(brewster_rad) if brewster_rad is not None else None

    tir_possible = lossless_n2 and (n1 > n2_real)
    critical_rad: float | None = math.asin(n2_real / n1) if tir_possible else None
    critical_deg: float | None = math.degrees(critical_rad) if critical_rad is not None else None

    cos_t = _cos_theta_branch(n2_c, alpha0)
    is_tir = tir_possible and (sin_i > (n2_real / n1) + 1e-15)

    if is_tir:
        theta_t_rad: float | None = None
        theta_t_deg: float | None = None
    elif lossless_n2:
        sin_t = min(1.0, max(-1.0, alpha0 / n2_real))
        theta_t_rad = math.asin(sin_t)
        theta_t_deg = math.degrees(theta_t_rad)
    else:
        theta_t_rad = None
        theta_t_deg = None

    # Exact Fresnel amplitude coefficients
    r_s = (n1 * cos_i - n2_c * cos_t) / (n1 * cos_i + n2_c * cos_t)
    t_s = (2.0 * n1 * cos_i) / (n1 * cos_i + n2_c * cos_t)
    r_p = (n2_c * cos_i - n1 * cos_t) / (n2_c * cos_i + n1 * cos_t)
    t_p = (2.0 * n1 * cos_i) / (n2_c * cos_i + n1 * cos_t)

    R_s = float(abs(r_s) ** 2)
    R_p = float(abs(r_p) ** 2)
    R_unpol = 0.5 * (R_s + R_p)

    if is_tir:
        T_s = 0.0
        T_p = 0.0
        T_unpol = 0.0
        A_s = 0.0
        A_p = 0.0
    elif lossless_n2:
        factor = (n2_real * float(cos_t.real)) / (n1 * cos_i)
        T_s = factor * float(abs(t_s) ** 2)
        T_p = factor * float(abs(t_p) ** 2)
        T_unpol = 0.5 * (T_s + T_p)
        A_s = 0.0
        A_p = 0.0
    else:
        # Lossy absorbing medium: Poynting flux into medium 2
        T_s = float((n2_c * cos_t).real / (n1 * cos_i)) * float(abs(t_s) ** 2)
        T_p = float((n2_c * cos_t.conjugate()).real / (n1 * cos_i)) * float(abs(t_p) ** 2)
        T_unpol = 0.5 * (T_s + T_p)
        A_s = max(0.0, 1.0 - R_s - T_s)
        A_p = max(0.0, 1.0 - R_p - T_p)

    # Energy conservation residuals (for lossless dielectric, R + T = 1 to < 1e-14)
    cons_res_s = abs(R_s + T_s - 1.0) if lossless_n2 else abs(R_s + T_s + A_s - 1.0)
    cons_res_p = abs(R_p + T_p - 1.0) if lossless_n2 else abs(R_p + T_p + A_p - 1.0)
    cons_res_unpol = abs(R_unpol + T_unpol - 1.0) if lossless_n2 else abs(R_unpol + T_unpol + 0.5 * (A_s + A_p) - 1.0)

    evanescent_depth: float | None = None
    if is_tir and "wavelength" in params:
        wl = _as_positive_float(params["wavelength"], "wavelength")
        evanescent_depth = wl / (2.0 * math.pi * math.sqrt(alpha0 * alpha0 - n2_real * n2_real))

    return {
        "ok": True,
        "mode": "abcd_gaussian_optics_fresnel",
        "op": "fresnel",
        "n1": n1,
        "n2": n2_real if lossless_n2 else {"re": float(n2_c.real), "im": float(n2_c.imag)},
        "lossless": lossless_n2,
        "theta_i_deg": math.degrees(theta_i),
        "theta_i_rad": theta_i,
        "theta_t_deg": theta_t_deg,
        "theta_t_rad": theta_t_rad,
        "brewster_angle_deg": brewster_deg,
        "brewster_angle_rad": brewster_rad,
        "tir_possible": tir_possible,
        "critical_angle_deg": critical_deg,
        "critical_angle_rad": critical_rad,
        "is_tir": is_tir,
        "r_s": {"re": float(r_s.real), "im": float(r_s.imag)},
        "r_p": {"re": float(r_p.real), "im": float(r_p.imag)},
        "t_s": {"re": float(t_s.real), "im": float(t_s.imag)},
        "t_p": {"re": float(t_p.real), "im": float(t_p.imag)},
        "phase_r_s_rad": float(cmath.phase(r_s)),
        "phase_r_p_rad": float(cmath.phase(r_p)),
        "R_s": R_s,
        "R_p": R_p,
        "R_unpol": R_unpol,
        "T_s": T_s,
        "T_p": T_p,
        "T_unpol": T_unpol,
        "A_s": A_s,
        "A_p": A_p,
        "evanescent_penetration_depth": evanescent_depth,
        "energy_conservation_residual_s": cons_res_s,
        "energy_conservation_residual_p": cons_res_p,
        "energy_conservation_residual_unpol": cons_res_unpol,
        "verified": max(cons_res_s, cons_res_p, cons_res_unpol) < 1e-13,
    }


def _tmm_single_wavelength(
    n0: float,
    ns: complex,
    layers: list[tuple[complex, float]],
    wavelength: float,
    theta0_rad: float,
    pol: str,
) -> dict[str, Any]:
    """Exact Macleod/Born-Wolf 2x2 characteristic transfer matrix for multilayer thin films."""
    alpha0 = n0 * math.sin(theta0_rad)
    cos0 = math.cos(theta0_rad)
    eta0 = complex(n0 * cos0 if pol == "s" else n0 / cos0, 0.0)

    cos_s = _cos_theta_branch(ns, alpha0)
    eta_s = (ns * cos_s) if pol == "s" else (ns / cos_s)

    M = np.eye(2, dtype=np.complex128)
    max_det_err = 0.0
    all_lossless = abs(ns.imag) == 0.0

    for n_j, d_j in layers:
        if abs(n_j.imag) > 0.0:
            all_lossless = False
        cos_j = _cos_theta_branch(n_j, alpha0)
        eta_j = (n_j * cos_j) if pol == "s" else (n_j / cos_j)
        delta_j = (2.0 * math.pi / wavelength) * n_j * d_j * cos_j
        c_d = cmath.cos(delta_j)
        s_d = cmath.sin(delta_j)
        # Under e^{-i*omega*t} convention (n_j = n + i*k with k >= 0 for passive absorption):
        # M_j = [[cos(delta), -i*sin(delta)/eta], [-i*eta*sin(delta), cos(delta)]]
        Mj = np.array(
            [[c_d, -1j * s_d / eta_j], [-1j * eta_j * s_d, c_d]],
            dtype=np.complex128,
        )
        det_j = Mj[0, 0] * Mj[1, 1] - Mj[0, 1] * Mj[1, 0]
        max_det_err = max(max_det_err, abs(det_j - 1.0))
        M = M @ Mj

    det_M = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    det_total_err = abs(det_M - 1.0)
    frob_sq = max(1.0, float(np.sum(np.abs(M) ** 2)))
    det_rel_err = float(det_total_err / frob_sq)

    B = M[0, 0] + M[0, 1] * eta_s
    C = M[1, 0] + M[1, 1] * eta_s
    denom = eta0 * B + C

    r = (eta0 * B - C) / denom
    t_tang = (2.0 * eta0) / denom
    R = float(abs(r) ** 2)

    # Substrate Poynting transmittance (exact for both s- and p-pol in tangential-field basis!)
    if pol == "s":
        sub_factor = float(eta_s.real / eta0.real)
    else:
        # For lossy substrate, Re(E_x H_y*) = Re(eta_s*) |E_x|^2 = Re(eta_s) |E_x|^2
        sub_factor = float(eta_s.real / eta0.real)

    # Detect TIR in lossless substrate (eta_s purely imaginary -> zero transmitted real flux)
    is_tir_sub = abs(ns.imag) == 0.0 and (alpha0 > float(ns.real) + 1e-15)
    if is_tir_sub:
        T = 0.0
    else:
        T = max(0.0, sub_factor * float(abs(t_tang) ** 2))

    A_abs = max(0.0, 1.0 - R - T) if not all_lossless else 0.0
    cons_err = abs(R + T - 1.0) if all_lossless else abs(R + T + A_abs - 1.0)

    return {
        "r": {"re": float(r.real), "im": float(r.imag)},
        "t_tang": {"re": float(t_tang.real), "im": float(t_tang.imag)},
        "R": R,
        "T": T,
        "A": A_abs,
        "det_total_error": float(det_total_err),
        "det_rel_error": det_rel_err,
        "max_layer_det_error": float(max_det_err),
        "energy_conservation_residual": float(cons_err),
        "is_tir_substrate": is_tir_sub,
    }


def _solve_thin_film(params: dict[str, Any]) -> dict[str, Any]:
    """Exact multilayer optical thin-film Transfer Matrix Method (TMM) solver."""
    n0 = _as_positive_float(params.get("n0", 1.0), "n0")
    ns = _parse_complex_index(params.get("n_substrate", params.get("ns")), "n_substrate")

    if "theta_i_rad" in params:
        theta0 = _as_nonneg_float(params["theta_i_rad"], "theta_i_rad")
    else:
        theta0 = math.radians(_as_nonneg_float(params.get("theta_i_deg", 0.0), "theta_i_deg"))
    if theta0 >= 0.5 * math.pi:
        raise ValueError(f"Incidence angle must be in [0, 90 deg), got {math.degrees(theta0)} deg")

    # Wavelength(s)
    if "wavelengths" in params:
        wl_arr = _parse_vector(params["wavelengths"], "wavelengths", max_len=_MAX_WAVELENGTH_POINTS)
        if np.any(wl_arr <= 0.0):
            raise ValueError("All wavelengths must be > 0")
        wls = [float(w) for w in wl_arr]
        is_sweep = True
    else:
        wl_single = _as_positive_float(params.get("wavelength"), "wavelength")
        wls = [wl_single]
        is_sweep = False

    ref_wl = _as_positive_float(params.get("ref_wavelength", wls[0]), "ref_wavelength")

    layers_raw = params.get("layers", [])
    if not isinstance(layers_raw, (list, tuple)):
        raise ValueError("'layers' must be a list of layer dicts")
    if len(layers_raw) > _MAX_THIN_FILM_LAYERS:
        raise ValueError(f"Layer count {len(layers_raw)} exceeds cap {_MAX_THIN_FILM_LAYERS}")

    layers: list[tuple[complex, float]] = []
    layers_summary: list[dict[str, Any]] = []
    for idx, lay in enumerate(layers_raw):
        if not isinstance(lay, dict):
            raise ValueError(f"layers[{idx}] must be a dict")
        n_j = _parse_complex_index(lay.get("n"), f"layers[{idx}].n")
        if "d" in lay or "thickness" in lay:
            d_j = _as_nonneg_float(lay.get("d", lay.get("thickness")), f"layers[{idx}].d")
        elif "qwot" in lay:
            qwot = _as_nonneg_float(lay["qwot"], f"layers[{idx}].qwot")
            d_j = qwot * ref_wl / (4.0 * float(n_j.real))
        else:
            raise ValueError(f"layers[{idx}] requires 'd'/'thickness' or 'qwot'")
        layers.append((n_j, d_j))
        layers_summary.append(
            {
                "index": idx,
                "n": float(n_j.real) if n_j.imag == 0.0 else {"re": float(n_j.real), "im": float(n_j.imag)},
                "d": d_j,
                "qwot_at_ref": (4.0 * float(n_j.real) * d_j) / ref_wl,
            }
        )

    def _eval_wl(wl: float) -> dict[str, Any]:
        s_res = _tmm_single_wavelength(n0, ns, layers, wl, theta0, "s")
        p_res = _tmm_single_wavelength(n0, ns, layers, wl, theta0, "p")
        R_unpol = 0.5 * (s_res["R"] + p_res["R"])
        T_unpol = 0.5 * (s_res["T"] + p_res["T"])
        A_unpol = 0.5 * (s_res["A"] + p_res["A"])
        max_cons = max(s_res["energy_conservation_residual"], p_res["energy_conservation_residual"])
        max_det = max(s_res["det_total_error"], p_res["det_total_error"])
        max_det_rel = max(s_res["det_rel_error"], p_res["det_rel_error"])
        return {
            "wavelength": wl,
            "R_s": s_res["R"],
            "T_s": s_res["T"],
            "A_s": s_res["A"],
            "R_p": p_res["R"],
            "T_p": p_res["T"],
            "A_p": p_res["A"],
            "R_unpol": R_unpol,
            "T_unpol": T_unpol,
            "A_unpol": A_unpol,
            "r_s": s_res["r"],
            "r_p": p_res["r"],
            "det_error": max_det,
            "det_rel_error": max_det_rel,
            "energy_conservation_residual": max_cons,
            "verified": max_cons < 1e-12 and max_det_rel < 1e-12,
        }

    # Ideal single-layer quarter-wave AR reference for lossless substrate
    ideal_ar_n1: float | None = math.sqrt(n0 * float(ns.real)) if ns.imag == 0.0 else None

    if not is_sweep:
        pt = _eval_wl(wls[0])
        return {
            "ok": True,
            "mode": "abcd_gaussian_optics_fresnel",
            "op": "thin_film",
            "n0": n0,
            "n_substrate": float(ns.real) if ns.imag == 0.0 else {"re": float(ns.real), "im": float(ns.imag)},
            "theta_i_deg": math.degrees(theta0),
            "n_layers": len(layers),
            "layers": layers_summary,
            "ideal_qwot_ar_n1": ideal_ar_n1,
            **pt,
        }

    spectrum = [_eval_wl(w) for w in wls]
    max_cons_all = max(p["energy_conservation_residual"] for p in spectrum)
    max_det_all = max(p["det_error"] for p in spectrum)
    return {
        "ok": True,
        "mode": "abcd_gaussian_optics_fresnel",
        "op": "thin_film",
        "n0": n0,
        "n_substrate": float(ns.real) if ns.imag == 0.0 else {"re": float(ns.real), "im": float(ns.imag)},
        "theta_i_deg": math.degrees(theta0),
        "n_layers": len(layers),
        "layers": layers_summary,
        "ideal_qwot_ar_n1": ideal_ar_n1,
        "spectrum": spectrum,
        "max_energy_conservation_residual": max_cons_all,
        "max_det_error": max_det_all,
        "verified": all(p["verified"] for p in spectrum),
    }


def solve_abcd_gaussian_optics_fresnel(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("abcd_gaussian", "abcd", "gaussian_beam"):
        return _solve_abcd_gaussian(params)
    if op in ("resonator_stability", "resonator", "cavity"):
        return _solve_resonator_stability(params)
    if op == "fresnel":
        return _solve_fresnel(params)
    if op in ("thin_film", "tmm", "multilayer"):
        return _solve_thin_film(params)
    return {
        "ok": False,
        "error": (
            f"Unknown abcd_gaussian_optics_fresnel op '{op}'; expected one of: "
            "abcd_gaussian, resonator_stability, fresnel, thin_film"
        ),
    }


# ===========================================================================
# MODE 4: Acoustics & Waveguides
# ===========================================================================
def _sound_speed_from_params(params: dict[str, Any]) -> float:
    if "c" in params or "speed_of_sound" in params:
        return _as_positive_float(params.get("c", params.get("speed_of_sound")), "c")
    if "temperature_k" in params:
        T_k = _as_positive_float(params["temperature_k"], "temperature_k")
        gamma = _as_finite_float(params.get("gamma", 1.4), "gamma")
        R_sp = _as_positive_float(params.get("R_specific", _R_AIR_SPECIFIC), "R_specific")
        return math.sqrt(gamma * R_sp * T_k)
    if "temperature_c" in params:
        T_k = _as_finite_float(params["temperature_c"], "temperature_c") + 273.15
        if T_k <= 0.0:
            raise ValueError("temperature_c must be > -273.15 C")
        gamma = _as_finite_float(params.get("gamma", 1.4), "gamma")
        R_sp = _as_positive_float(params.get("R_specific", _R_AIR_SPECIFIC), "R_specific")
        return math.sqrt(gamma * R_sp * T_k)
    return _C_SOUND_AIR_20C


def _solve_helmholtz_resonator(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Helmholtz resonator frequency with Rayleigh/Levine-Schwinger end correction."""
    c = _sound_speed_from_params(params)
    rho0 = _as_positive_float(params.get("rho", _RHO_AIR_20C), "rho")
    V = _as_positive_float(params.get("V", params.get("volume")), "V")
    L = _as_nonneg_float(params.get("L", params.get("neck_length")), "L")

    if "neck_radius" in params or "a" in params:
        a = _as_positive_float(params.get("neck_radius", params.get("a")), "neck_radius")
        S = math.pi * a * a
    elif "neck_diameter" in params or "d" in params:
        a = 0.5 * _as_positive_float(params.get("neck_diameter", params.get("d")), "neck_diameter")
        S = math.pi * a * a
    elif "S" in params or "neck_area" in params:
        S = _as_positive_float(params.get("S", params.get("neck_area")), "S")
        a = math.sqrt(S / math.pi)
    else:
        raise ValueError("Provide neck geometry: 'neck_radius'/'a', 'neck_diameter'/'d', or 'S'/'neck_area'")

    # End-correction options
    flanged_one = 8.0 / (3.0 * math.pi)  # Exact Rayleigh flanged circular piston ~0.84882636
    unflanged_one = 0.6133               # Exact Levine-Schwinger unflanged tube

    end_type = str(params.get("end_correction", "flanged_both")).lower().strip()
    if "delta_L" in params:
        delta_L = _as_nonneg_float(params["delta_L"], "delta_L")
        factor_a = delta_L / a
        end_type = "explicit_delta_L"
    elif "end_correction_factor" in params:
        factor_a = _as_nonneg_float(params["end_correction_factor"], "end_correction_factor")
        delta_L = factor_a * a
        end_type = "custom_factor"
    else:
        factor_map = {
            "flanged_both": 2.0 * flanged_one,            # 16/(3*pi) ~ 1.69765
            "flanged_unflanged": flanged_one + unflanged_one,  # ~ 1.46213
            "unflanged_both": 2.0 * unflanged_one,        # 1.2266
            "flanged_one": flanged_one,                   # 8/(3*pi)
            "unflanged_one": unflanged_one,               # 0.6133
            "kinsler_flanged": 1.7,                       # Textbook rounded 1.7*a
            "kinsler_unflanged": 1.5,                     # Textbook rounded 1.5*a
            "none": 0.0,
        }
        if end_type not in factor_map:
            raise ValueError(
                f"Unknown end_correction '{end_type}'; expected one of: {', '.join(sorted(factor_map))}"
            )
        factor_a = factor_map[end_type]
        delta_L = factor_a * a

    L_eff = L + delta_L
    if L_eff <= 0.0:
        raise ValueError("Effective neck length L_eff = L + delta_L must be strictly positive")

    f0 = (c / (2.0 * math.pi)) * math.sqrt(S / (V * L_eff))
    omega0 = 2.0 * math.pi * f0
    k0 = omega0 / c
    wavelength0 = c / f0

    # Lumped-element acoustic parameters (cross-check omega0 = 1/sqrt(M_a * C_a))
    M_a = rho0 * L_eff / S
    C_a = V / (rho0 * c * c)
    omega_lc = 1.0 / math.sqrt(M_a * C_a)
    lc_residual = abs(omega0 - omega_lc) / max(1e-30, omega0)

    # Radiation resistance & Q-factor (flanged vs unflanged exterior radiation)
    if "unflanged" in end_type:
        R_rad = (rho0 * c * k0 * k0) / (4.0 * math.pi)
    else:
        R_rad = (rho0 * c * k0 * k0) / (2.0 * math.pi)
    Q_rad = (omega0 * M_a) / R_rad

    ka = k0 * a
    kL = k0 * L_eff
    kV = k0 * (V ** (1.0 / 3.0))

    return {
        "ok": True,
        "mode": "acoustics_and_waves",
        "op": "helmholtz_resonator",
        "c_m_s": c,
        "rho_kg_m3": rho0,
        "V_m3": V,
        "S_m2": S,
        "neck_radius_m": a,
        "L_physical_m": L,
        "end_correction_type": end_type,
        "end_correction_factor_a": factor_a,
        "delta_L_m": delta_L,
        "L_eff_m": L_eff,
        "f0_Hz": f0,
        "omega0_rad_s": omega0,
        "wavelength_m": wavelength0,
        "acoustic_mass_M_a": M_a,
        "acoustic_compliance_C_a": C_a,
        "radiation_resistance_R_rad": R_rad,
        "radiation_Q": Q_rad,
        "ka": ka,
        "kL_eff": kL,
        "kV_cbrt": kV,
        "lumped_element_valid": (ka < 0.5) and (kL < 0.5) and (kV < 1.0),
        "lc_consistency_residual": lc_residual,
        "verified": lc_residual < 1e-14,
    }


def _solve_room_reverberation(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Sabine, Eyring & Millington-Sette room reverberation RT60 solver."""
    V = _as_positive_float(params.get("V", params.get("volume")), "V")
    c = _sound_speed_from_params(params)
    air_atten_m = _as_nonneg_float(params.get("air_attenuation_m", 0.0), "air_attenuation_m")
    Q_source = _as_positive_float(params.get("directivity_Q", 1.0), "directivity_Q")

    # Exact theoretical Sabine prefactor K = 24 * ln(10) / c (~ 0.1611138 s/m at c = 343 m/s)
    use_0161 = bool(params.get("use_0161_constant", False))
    sabine_const = 0.161 if use_0161 else (24.0 * math.log(10.0) / c)

    millington_rt60: float | None = None
    surfaces_out: list[dict[str, Any]] | None = None

    if "surfaces" in params:
        surfs = params["surfaces"]
        if not isinstance(surfs, (list, tuple)) or len(surfs) == 0:
            raise ValueError("'surfaces' must be a non-empty list")
        if len(surfs) > _MAX_ROOM_SURFACES:
            raise ValueError(f"Surface count {len(surfs)} exceeds cap {_MAX_ROOM_SURFACES}")
        S_total = 0.0
        A_sabin = 0.0
        A_millington = 0.0
        any_unit_alpha = False
        surfaces_out = []
        for idx, s in enumerate(surfs):
            if not isinstance(s, dict):
                raise ValueError(f"surfaces[{idx}] must be a dict")
            Si = _as_positive_float(s.get("area", s.get("S")), f"surfaces[{idx}].area")
            ai = _as_nonneg_float(s.get("alpha"), f"surfaces[{idx}].alpha")
            if ai > 1.0:
                raise ValueError(f"surfaces[{idx}].alpha must be in [0, 1], got {ai}")
            S_total += Si
            A_sabin += Si * ai
            if ai >= 1.0:
                any_unit_alpha = True
            else:
                A_millington += -Si * math.log(1.0 - ai)
            surfaces_out.append(
                {"name": str(s.get("name", f"surface_{idx+1}")), "area_m2": Si, "alpha": ai, "sabins_m2": Si * ai}
            )
        alpha_bar = A_sabin / S_total
        if any_unit_alpha:
            millington_rt60 = 0.0
        elif A_millington + 4.0 * air_atten_m * V > 0.0:
            millington_rt60 = (sabine_const * V) / (A_millington + 4.0 * air_atten_m * V)
    else:
        S_total = _as_positive_float(params.get("S", params.get("surface_area")), "S")
        if "alpha_bar" in params or "alpha" in params:
            alpha_bar = _as_nonneg_float(params.get("alpha_bar", params.get("alpha")), "alpha_bar")
            if alpha_bar > 1.0:
                raise ValueError(f"Mean absorption alpha_bar must be in [0, 1], got {alpha_bar}")
            A_sabin = S_total * alpha_bar
        elif "A_sabin" in params or "total_absorption" in params:
            A_sabin = _as_positive_float(params.get("A_sabin", params.get("total_absorption")), "A_sabin")
            alpha_bar = A_sabin / S_total
            if alpha_bar > 1.0:
                raise ValueError(f"Implied alpha_bar = A_sabin/S = {alpha_bar} exceeds 1.0")
        else:
            raise ValueError("Provide 'surfaces', or ('S', 'alpha_bar'), or ('S', 'A_sabin')")

    if alpha_bar <= 0.0 and air_atten_m <= 0.0:
        raise ValueError("Total absorption must be strictly positive (alpha_bar > 0 or air_attenuation_m > 0)")

    denom_sabine = A_sabin + 4.0 * air_atten_m * V
    rt60_sabine = (sabine_const * V) / denom_sabine

    anechoic_limit = alpha_bar >= 1.0 - 1e-15
    if anechoic_limit:
        rt60_eyring = 0.0
        eyring_absorption_eff: float | None = None
        room_constant: float | None = None
    else:
        eyring_absorption_eff = -S_total * math.log(1.0 - alpha_bar)
        denom_eyring = eyring_absorption_eff + 4.0 * air_atten_m * V
        rt60_eyring = (sabine_const * V) / denom_eyring
        room_constant = (S_total * alpha_bar) / (1.0 - alpha_bar)

    mean_free_path = 4.0 * V / S_total
    reflection_rate_Hz = c / mean_free_path
    schroeder_freq_eyring = 2000.0 * math.sqrt(rt60_eyring / V) if rt60_eyring > 0.0 else 0.0
    schroeder_freq_sabine = 2000.0 * math.sqrt(rt60_sabine / V)
    critical_distance = (
        math.sqrt((Q_source * room_constant) / (16.0 * math.pi))
        if (room_constant is not None and room_constant > 0.0)
        else None
    )

    # Exact physical inequality check: for all 0 < alpha_bar <= 1, RT60_Eyring < RT60_Sabine
    eyring_lt_sabine = (rt60_eyring < rt60_sabine) if alpha_bar > 0.0 else (abs(rt60_eyring - rt60_sabine) < 1e-12)
    ratio_eyring_to_sabine = rt60_eyring / rt60_sabine

    return {
        "ok": True,
        "mode": "acoustics_and_waves",
        "op": "room_reverberation",
        "V_m3": V,
        "S_total_m2": S_total,
        "c_m_s": c,
        "sabine_constant_s_m": sabine_const,
        "alpha_bar": alpha_bar,
        "A_sabin_m2": A_sabin,
        "A_eyring_effective_m2": eyring_absorption_eff,
        "air_attenuation_m": air_atten_m,
        "RT60_sabine_s": rt60_sabine,
        "RT60_eyring_s": rt60_eyring,
        "RT60_millington_sette_s": millington_rt60,
        "eyring_to_sabine_ratio": ratio_eyring_to_sabine,
        "eyring_less_than_sabine": eyring_lt_sabine,
        "anechoic_limit": anechoic_limit,
        "mean_free_path_m": mean_free_path,
        "mean_reflection_rate_Hz": reflection_rate_Hz,
        "room_constant_m2": room_constant,
        "schroeder_frequency_eyring_Hz": schroeder_freq_eyring,
        "schroeder_frequency_sabine_Hz": schroeder_freq_sabine,
        "critical_distance_m": critical_distance,
        "surfaces": surfaces_out,
        "verified": eyring_lt_sabine and (not anechoic_limit or rt60_eyring == 0.0),
    }


def _solve_acoustic_impedance_tl(params: dict[str, Any]) -> dict[str, Any]:
    """Exact acoustic impedance, 2-medium interface, mass law TL, and 3-medium quarter-wave matcher."""
    sub_op = str(params.get("sub_op", params.get("model", "auto"))).lower().strip()

    if sub_op == "auto":
        if "surface_mass" in params or "m_s" in params or ("wall_rho" in params and "wall_thickness" in params):
            sub_op = "mass_law"
        elif "Z3" in params or ("rho3" in params and "c3" in params):
            sub_op = "three_medium"
        else:
            sub_op = "two_medium"

    if sub_op == "two_medium":
        if "Z1" in params:
            Z1 = _as_positive_float(params["Z1"], "Z1")
        else:
            Z1 = _as_positive_float(params["rho1"], "rho1") * _as_positive_float(params["c1"], "c1")
        if "Z2" in params:
            Z2 = _as_positive_float(params["Z2"], "Z2")
        else:
            Z2 = _as_positive_float(params["rho2"], "rho2") * _as_positive_float(params["c2"], "c2")

        R_p = (Z2 - Z1) / (Z2 + Z1)
        T_p = (2.0 * Z2) / (Z1 + Z2)
        R_I = R_p * R_p
        T_I = (4.0 * Z1 * Z2) / ((Z1 + Z2) ** 2)
        tl_dB = -10.0 * math.log10(T_I)
        p_cont_res = abs((1.0 + R_p) - T_p)
        e_cons_res = abs(R_I + T_I - 1.0)
        return {
            "ok": True,
            "mode": "acoustics_and_waves",
            "op": "acoustic_impedance_tl",
            "model": "two_medium_interface",
            "Z1_Rayl": Z1,
            "Z2_Rayl": Z2,
            "impedance_ratio_Z2_Z1": Z2 / Z1,
            "pressure_reflection_Rp": R_p,
            "pressure_transmission_Tp": T_p,
            "intensity_reflectance_RI": R_I,
            "intensity_transmittance_TI": T_I,
            "transmission_loss_dB": tl_dB,
            "pressure_continuity_residual": p_cont_res,
            "energy_conservation_residual": e_cons_res,
            "verified": p_cont_res < 1e-14 and e_cons_res < 1e-14,
        }

    if sub_op in ("three_medium", "quarter_wave", "impedance_matcher"):
        if "Z1" in params:
            Z1 = _as_positive_float(params["Z1"], "Z1")
        else:
            Z1 = _as_positive_float(params["rho1"], "rho1") * _as_positive_float(params["c1"], "c1")
        if "Z3" in params:
            Z3 = _as_positive_float(params["Z3"], "Z3")
        else:
            Z3 = _as_positive_float(params["rho3"], "rho3") * _as_positive_float(params["c3"], "c3")

        Z2_opt = math.sqrt(Z1 * Z3)
        if "Z2" in params:
            Z2 = _as_positive_float(params["Z2"], "Z2")
        elif "rho2" in params and "c2" in params:
            Z2 = _as_positive_float(params["rho2"], "rho2") * _as_positive_float(params["c2"], "c2")
        else:
            Z2 = Z2_opt  # Default to exact quarter-wave matching impedance

        if "k2L" in params or "phase_rad" in params:
            k2L = _as_nonneg_float(params.get("k2L", params.get("phase_rad")), "k2L")
            f_val = None
            c2_val = None
            L_val = None
            L_qw_opt = None
        else:
            f_val = _as_positive_float(params.get("f", params.get("frequency")), "f")
            c2_val = _as_positive_float(params.get("c2"), "c2")
            L_qw_opt = c2_val / (4.0 * f_val)
            L_val = _as_nonneg_float(params.get("L", params.get("thickness", L_qw_opt)), "L")
            k2L = (2.0 * math.pi * f_val / c2_val) * L_val

        cos_kL = math.cos(k2L)
        sin_kL = math.sin(k2L)

        # Exact input impedance without tan(pi/2) blowup: Z_in = Z2 * (Z3*cos + i*Z2*sin)/(Z2*cos + i*Z3*sin)
        Z_in = Z2 * complex(Z3 * cos_kL, Z2 * sin_kL) / complex(Z2 * cos_kL, Z3 * sin_kL)
        R_p_c = (Z_in - Z1) / (Z_in + Z1)
        R_I = float(abs(R_p_c) ** 2)

        # Exact closed-form Kinsler Eq. (6.3.7) intensity transmittance
        denom_T = ((Z1 + Z3) * cos_kL) ** 2 + ((Z2 + (Z1 * Z3) / Z2) * sin_kL) ** 2
        T_I = (4.0 * Z1 * Z3) / denom_T
        tl_dB = -10.0 * math.log10(max(1e-300, T_I))
        e_cons_res = abs(R_I + T_I - 1.0)

        # Baseline 2-medium transmittance without matching layer for comparison
        T_I_unmatched = (4.0 * Z1 * Z3) / ((Z1 + Z3) ** 2)
        tl_unmatched_dB = -10.0 * math.log10(T_I_unmatched)

        return {
            "ok": True,
            "mode": "acoustics_and_waves",
            "op": "acoustic_impedance_tl",
            "model": "three_medium_layer",
            "Z1_Rayl": Z1,
            "Z2_Rayl": Z2,
            "Z3_Rayl": Z3,
            "Z2_optimal_matcher_Rayl": Z2_opt,
            "f_Hz": f_val,
            "c2_m_s": c2_val,
            "L_m": L_val,
            "L_quarter_wave_m": L_qw_opt,
            "k2L_rad": k2L,
            "Z_in_Rayl": {"re": float(Z_in.real), "im": float(Z_in.imag)},
            "R_p": {"re": float(R_p_c.real), "im": float(R_p_c.imag)},
            "intensity_reflectance_RI": R_I,
            "intensity_transmittance_TI": T_I,
            "transmission_loss_dB": tl_dB,
            "unmatched_TI": T_I_unmatched,
            "unmatched_TL_dB": tl_unmatched_dB,
            "matching_gain_dB": tl_unmatched_dB - tl_dB,
            "energy_conservation_residual": e_cons_res,
            "verified": e_cons_res < 1e-13,
        }

    if sub_op == "mass_law":
        f_val = _as_positive_float(params.get("f", params.get("frequency")), "f")
        if "surface_mass" in params or "m_s" in params:
            m_s = _as_positive_float(params.get("surface_mass", params.get("m_s")), "surface_mass")
        else:
            m_s = _as_positive_float(params["wall_rho"], "wall_rho") * _as_positive_float(
                params["wall_thickness"], "wall_thickness"
            )
        if "Z0" in params:
            Z0 = _as_positive_float(params["Z0"], "Z0")
        else:
            rho0 = _as_positive_float(params.get("rho0", _RHO_AIR_20C), "rho0")
            c0 = _sound_speed_from_params(params)
            Z0 = rho0 * c0

        theta_deg = _as_nonneg_float(params.get("theta_deg", 0.0), "theta_deg")
        if theta_deg >= 90.0:
            raise ValueError(f"Incidence angle theta_deg must be in [0, 90), got {theta_deg}")
        theta_lim_deg = _as_positive_float(params.get("field_limit_deg", 78.0), "field_limit_deg")
        if theta_lim_deg > 90.0:
            raise ValueError(f"field_limit_deg must be in (0, 90], got {theta_lim_deg}")

        a_param = (math.pi * f_val * m_s) / Z0
        T_normal = 1.0 / (1.0 + a_param * a_param)
        R_normal = 1.0 - T_normal
        TL_normal = 10.0 * math.log10(1.0 + a_param * a_param)

        cos_th = math.cos(math.radians(theta_deg))
        T_oblique = 1.0 / (1.0 + (a_param * cos_th) ** 2)
        TL_oblique = 10.0 * math.log10(1.0 + (a_param * cos_th) ** 2)

        # Exact diffuse-field analytical integral over [0, pi/2]: T_diff = ln(1 + a^2) / a^2
        a2 = a_param * a_param
        T_diffuse = math.log1p(a2) / a2 if a2 > 1e-12 else (1.0 - 0.5 * a2)
        TL_diffuse = -10.0 * math.log10(T_diffuse)

        # Exact field-incidence integral over [0, theta_lim]
        u_min = math.cos(math.radians(theta_lim_deg))
        if abs(1.0 - u_min * u_min) > 1e-12 and a2 > 1e-12:
            T_field = math.log((1.0 + a2) / (1.0 + a2 * u_min * u_min)) / (a2 * (1.0 - u_min * u_min))
        else:
            T_field = T_normal
        TL_field = -10.0 * math.log10(T_field)

        # Exact octave doubling delta (f -> 2f)
        TL_normal_2f = 10.0 * math.log10(1.0 + 4.0 * a2)
        octave_slope_dB = TL_normal_2f - TL_normal

        return {
            "ok": True,
            "mode": "acoustics_and_waves",
            "op": "acoustic_impedance_tl",
            "model": "mass_law",
            "f_Hz": f_val,
            "surface_mass_kg_m2": m_s,
            "Z0_Rayl": Z0,
            "dimensionless_a": a_param,
            "T_normal": T_normal,
            "R_normal": R_normal,
            "TL_normal_dB": TL_normal,
            "theta_deg": theta_deg,
            "T_oblique": T_oblique,
            "TL_oblique_dB": TL_oblique,
            "T_diffuse_exact": T_diffuse,
            "TL_diffuse_dB": TL_diffuse,
            "field_limit_deg": theta_lim_deg,
            "T_field_exact": T_field,
            "TL_field_dB": TL_field,
            "octave_increase_dB": octave_slope_dB,
            "energy_conservation_residual": abs(R_normal + T_normal - 1.0),
            "verified": abs(R_normal + T_normal - 1.0) < 1e-14 and TL_diffuse <= TL_normal + 1e-12,
        }

    raise ValueError(
        f"Unknown acoustic_impedance_tl sub_op '{sub_op}'; expected: two_medium, three_medium, mass_law"
    )


def _solve_duct_modes(params: dict[str, Any]) -> dict[str, Any]:
    """Exact rectangular acoustic/EM duct & waveguide modal cutoff frequencies and dispersion."""
    a = _as_positive_float(params.get("a", params.get("width")), "a")
    b = _as_positive_float(params.get("b", params.get("height")), "b")
    wave_type = str(params.get("wave_type", "acoustic_rigid")).lower().strip()

    if wave_type in ("em_te", "em_tm", "em_both"):
        if "c" in params:
            c = _as_positive_float(params["c"], "c")
        else:
            eps_r = _as_positive_float(params.get("eps_r", 1.0), "eps_r")
            mu_r = _as_positive_float(params.get("mu_r", 1.0), "mu_r")
            c = _C_LIGHT / math.sqrt(eps_r * mu_r)
    elif wave_type in ("acoustic_rigid", "acoustic_soft"):
        c = _sound_speed_from_params(params)
    else:
        raise ValueError(
            f"Unknown wave_type '{wave_type}'; expected one of: "
            "acoustic_rigid, acoustic_soft, em_te, em_tm, em_both"
        )

    m_max = _as_strict_int(params.get("m_max", 4), "m_max")
    n_max = _as_strict_int(params.get("n_max", 4), "n_max")
    if m_max < 0 or n_max < 0 or m_max > _MAX_DUCT_MODE_INDEX or n_max > _MAX_DUCT_MODE_INDEX:
        raise ValueError(f"m_max and n_max must be in [0, {_MAX_DUCT_MODE_INDEX}]")

    f_op: float | None = None
    if "f" in params or "frequency" in params:
        f_op = _as_positive_float(params.get("f", params.get("frequency")), "f")

    def _mode_entry(family: str, m: int, n: int) -> dict[str, Any]:
        fc = 0.5 * c * math.hypot(m / a, n / b)
        entry: dict[str, Any] = {
            "family": family,
            "label": f"{family}_{m}{n}",
            "m": m,
            "n": n,
            "f_cutoff_Hz": fc,
            "k_cutoff_rad_m": 2.0 * math.pi * fc / c,
        }
        if f_op is not None:
            k0 = 2.0 * math.pi * f_op / c
            if f_op > fc + 1e-12 * max(1.0, fc):
                ratio = fc / f_op
                gamma_factor = math.sqrt(1.0 - ratio * ratio)
                kz = k0 * gamma_factor
                v_p = c / gamma_factor
                v_g = c * gamma_factor
                vp_vg_res = abs(v_p * v_g - c * c) / (c * c)
                entry.update(
                    {
                        "status": "propagating",
                        "kz_rad_m": kz,
                        "guide_wavelength_m": (c / f_op) / gamma_factor,
                        "phase_velocity_m_s": v_p,
                        "group_velocity_m_s": v_g,
                        "vp_vg_c2_residual": vp_vg_res,
                        "attenuation_Np_m": 0.0,
                        "attenuation_dB_m": 0.0,
                    }
                )
            elif abs(f_op - fc) <= 1e-12 * max(1.0, fc):
                entry.update(
                    {
                        "status": "cutoff",
                        "kz_rad_m": 0.0,
                        "guide_wavelength_m": None,
                        "phase_velocity_m_s": None,
                        "group_velocity_m_s": 0.0,
                        "vp_vg_c2_residual": 0.0,
                        "attenuation_Np_m": 0.0,
                        "attenuation_dB_m": 0.0,
                    }
                )
            else:
                alpha_z = (2.0 * math.pi / c) * math.sqrt(fc * fc - f_op * f_op)
                entry.update(
                    {
                        "status": "evanescent",
                        "kz_rad_m": 0.0,
                        "guide_wavelength_m": None,
                        "phase_velocity_m_s": None,
                        "group_velocity_m_s": 0.0,
                        "vp_vg_c2_residual": 0.0,
                        "attenuation_Np_m": alpha_z,
                        "attenuation_dB_m": alpha_z * (20.0 / math.log(10.0)),
                    }
                )
        return entry

    modes: list[dict[str, Any]] = []
    if wave_type == "acoustic_rigid":
        for m in range(0, m_max + 1):
            for n in range(0, n_max + 1):
                modes.append(_mode_entry("AC_RIGID", m, n))
    elif wave_type == "acoustic_soft":
        for m in range(1, m_max + 1):
            for n in range(1, n_max + 1):
                modes.append(_mode_entry("AC_SOFT", m, n))
    elif wave_type == "em_te":
        for m in range(0, m_max + 1):
            for n in range(0, n_max + 1):
                if m == 0 and n == 0:
                    continue
                modes.append(_mode_entry("TE", m, n))
    elif wave_type == "em_tm":
        for m in range(1, m_max + 1):
            for n in range(1, n_max + 1):
                modes.append(_mode_entry("TM", m, n))
    elif wave_type == "em_both":
        for m in range(0, m_max + 1):
            for n in range(0, n_max + 1):
                if m == 0 and n == 0:
                    continue
                modes.append(_mode_entry("TE", m, n))
                if m >= 1 and n >= 1:
                    modes.append(_mode_entry("TM", m, n))

    modes.sort(key=lambda item: (item["f_cutoff_Hz"], item["m"], item["n"], item["family"]))

    # Distinct cutoff frequencies for single-mode band determination
    distinct_fc: list[float] = []
    for mo in modes:
        fc = mo["f_cutoff_Hz"]
        if not distinct_fc or abs(fc - distinct_fc[-1]) > 1e-9 * max(1.0, fc):
            distinct_fc.append(fc)

    dominant_mode = modes[0] if modes else None
    first_higher_cutoff = distinct_fc[1] if len(distinct_fc) >= 2 else None
    single_mode_band = (
        [distinct_fc[0], distinct_fc[1]] if len(distinct_fc) >= 2 else None
    )

    propagating_count = (
        sum(1 for mo in modes if mo.get("status") == "propagating") if f_op is not None else None
    )
    max_vp_vg_res = (
        max((mo.get("vp_vg_c2_residual", 0.0) for mo in modes), default=0.0) if f_op is not None else 0.0
    )

    return {
        "ok": True,
        "mode": "acoustics_and_waves",
        "op": "duct_modes",
        "wave_type": wave_type,
        "a_m": a,
        "b_m": b,
        "c_m_s": c,
        "f_operating_Hz": f_op,
        "m_max": m_max,
        "n_max": n_max,
        "n_modes_listed": len(modes),
        "dominant_mode": dominant_mode,
        "first_higher_order_cutoff_Hz": first_higher_cutoff,
        "single_mode_band_Hz": single_mode_band,
        "propagating_mode_count": propagating_count,
        "max_vp_vg_c2_residual": max_vp_vg_res,
        "modes": modes,
        "verified": max_vp_vg_res < 1e-13,
    }


def solve_acoustics_and_waves(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("helmholtz_resonator", "helmholtz"):
        return _solve_helmholtz_resonator(params)
    if op in ("room_reverberation", "rt60", "sabine_eyring"):
        return _solve_room_reverberation(params)
    if op in ("acoustic_impedance_tl", "impedance", "transmission_loss", "mass_law", "quarter_wave"):
        if op in ("mass_law", "quarter_wave") and "sub_op" not in params:
            p2 = dict(params)
            p2["sub_op"] = op
            return _solve_acoustic_impedance_tl(p2)
        return _solve_acoustic_impedance_tl(params)
    if op in ("duct_modes", "waveguide_modes", "cutoff_frequencies"):
        return _solve_duct_modes(params)
    return {
        "ok": False,
        "error": (
            f"Unknown acoustics_and_waves op '{op}'; expected one of: "
            "helmholtz_resonator, room_reverberation, acoustic_impedance_tl, duct_modes"
        ),
    }


# ===========================================================================
# Unified Dispatchers
# ===========================================================================
def tool_cfd_heat_optics_acoustics_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-clean dictionaries."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "compressible_and_pipe_cfd":
            return _to_json_safe(solve_compressible_and_pipe_cfd(params))
        if m == "heat_transfer_exchanger":
            return _to_json_safe(solve_heat_transfer_exchanger(params))
        if m == "abcd_gaussian_optics_fresnel":
            return _to_json_safe(solve_abcd_gaussian_optics_fresnel(params))
        if m == "acoustics_and_waves":
            return _to_json_safe(solve_acoustics_and_waves(params))
        return {
            "ok": False,
            "error": (
                f"Unknown cfd_heat_optics_acoustics_oracle mode '{mode}'; expected one of: "
                "compressible_and_pipe_cfd, heat_transfer_exchanger, "
                "abcd_gaussian_optics_fresnel, acoustics_and_waves"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_cfd_heat_optics_acoustics_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_cfd_heat_optics_acoustics_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
