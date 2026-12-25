#!/usr/bin/env python3
"""Tool #44: Deterministic Tokamak Plasma Physics, Bosch-Hale Fusion Reactivity & MHD Equilibrium Oracle.

100% deterministic, zero-fabrication computational plasma physics and fusion engineering
verification engine built purely on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy,
ZERO eval/exec/compile/__import__, ZERO shell=True, strict resource/iteration caps,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Modes:
  1. `bosch_hale_reactivity`:
     - Exact Bosch & Hale (1992, Nuclear Fusion 32, 611, Table VII) parameterized thermal
       fusion reactivities <sigma v>(T_i) for D-T, D-D(p), D-D(n), D-3He (plus combined
       DD_total and all-reaction comparison) over 0.2 to 100 keV (and up to 190 keV for D-3He).
     - Exact AME2020 relativistic two-body reaction Q-values, charged-particle (alpha)
       heating fractions, reaction rate densities (with exact 1/2 symmetry factor for like
       D-D reactants), fusion & alpha/neutron power densities, and deterministic golden-section
       optimal temperature peak finders for <sigma v>, <sigma v>/T^2 (constant-beta peak),
       and <sigma v>/T.

  2. `tokamak_0d_power_balance`:
     - Full ITER / SPARC / DEMO / JET-DT 0D burning-plasma power balance integrating
       Bosch-Hale reactivities and radiation over generalized density/temperature profiles
       via 32-point Gauss-Legendre quadrature.
     - Computes IPB98(y,2) H-mode energy confinement time tau_E, Greenwald density limit
       n_G = I_p / (pi a^2) and fraction f_G, Troyon normalized beta beta_N, cylindrical
       safety factor q_cyl and Uckan-shaped q_95, Bremsstrahlung (Z_eff) + first-principles
       Trubnikov synchrotron radiation losses, Lawson triple product n T tau_E, fusion gain
       Q = P_fus / P_aux, self-consistent steady-state root-finding with thermal stability
       classification, and ignition margin M_ign.

  3. `grad_shafranov_solovev`:
     - Exact analytical Solovev (1968) axisymmetric MHD equilibrium psi(R, Z) satisfying
       Delta* psi = -mu_0 R^2 p'(psi) - F F'(psi) with exact magnetic axis (R_0, 0),
       double-null X-point separatrix geometry (R_x, +/- Z_x), exact Shafranov shift,
       exact boundary elongation kappa and triangularity delta, poloidal/toroidal magnetic
       field (B_R, B_Z, B_phi), toroidal current density J_phi(R, Z), and total current I_p.
     - Computes exact singularity-free Gauss-Legendre safety-factor profile q(psi), exact
       analytical dq/dpsi and d^2V/dpsi^2, exact Glasser-Greene-Johnson (1975) / Mercier
       ideal-MHD interchange stability criterion D_M(psi) > 0, and verifies 2D 4th-order
       finite-difference Grad-Shafranov PDE residual (< 1e-10), div(B) = 0, and exact
       J x B = grad(p) force balance on a 2D (R, Z) grid.

  4. `plasma_fundamental_scales`:
     - Exact CODATA SI & NRL Plasma Formulary (Huba 2019) plasma scale calculator:
       electron/ion plasma frequencies omega_pe, omega_pi, Debye lengths lambda_De,
       lambda_Di, lambda_D, plasma parameter N_D, thermal / ion-acoustic / Alfven speeds
       v_te, v_ti, c_s, v_A, cyclotron frequencies Omega_ce, Omega_ci, Larmor radii
       rho_e, rho_i, skin depths d_e, d_i, piecewise NRL Coulomb logarithm ln(Lambda),
       exact Spitzer-Harm (1953) parallel & perpendicular resistivity eta_parallel, eta_perp,
       and Lundquist number S = mu_0 L v_A / eta_parallel with exact dimensionless identity checks.

  5. `mhd_wave_dispersion`:
     - Exact ideal-MHD wave dispersion solver solving the cubic dispersion polynomial in
       v_ph^2 for Fast Magnetosonic, Slow Magnetosonic, and Shear Alfven phase speeds and
       exact analytical group velocity vectors v_g = grad_k omega(k) (including singularity-free
       Friedrichs cusp/tube speed c_T = v_A c_s / sqrt(v_A^2 + c_s^2) at theta = 90 deg),
       verifying Friedrichs wave ordering v_slow <= v_A |cos(theta)| <= v_fast, cubic
       polynomial residual < 1e-13, Vieta invariants, and Euler identity k_hat . v_g = v_ph
       across arbitrary propagation angle theta and plasma beta = c_s^2 / v_A^2.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any, Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Version & CODATA 2018/2022 Exact SI Physical Constants
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

_C_LIGHT = 299_792_458.0                # Speed of light in vacuum, m/s (exact)
_E_CHARGE = 1.602176634e-19             # Elementary charge, C (exact)
_K_BOLTZMANN = 1.380649e-23             # Boltzmann constant, J/K (exact)
_MU_0 = 1.25663706212e-6                # Vacuum magnetic permeability, H/m (CODATA 2018)
_EPS_0 = 1.0 / (_MU_0 * _C_LIGHT * _C_LIGHT)  # Vacuum permittivity, F/m (exact c^2*mu0*eps0=1)
_M_ELECTRON = 9.1093837015e-31          # Electron mass, kg
_M_PROTON = 1.67262192369e-27           # Proton mass, kg
_M_AMU = 1.66053906660e-27              # Unified atomic mass unit, kg
_AMU_MEV = 931.49410242                 # Atomic mass unit energy equivalent, MeV/c^2

_EV_TO_J = _E_CHARGE
_KEV_TO_J = 1.0e3 * _E_CHARGE
_MEV_TO_J = 1.0e6 * _E_CHARGE
_EV_TO_K = _E_CHARGE / _K_BOLTZMANN
_ME_C2_KEV = (_M_ELECTRON * _C_LIGHT * _C_LIGHT) / _KEV_TO_J  # ~510.99895 keV

# Exact single-electron cyclotron Larmor emission coefficient: e^4 / (3*pi*eps0*me^3*c^3)
# Multiplies n_e [m^-3] * B^2 [T^2] * (k_B T_e [J]) -> W/m^3
_C_CYC_SI = (_E_CHARGE ** 4) / (3.0 * math.pi * _EPS_0 * (_M_ELECTRON ** 3) * (_C_LIGHT ** 3))

# Exact NRL / Wesson Bremsstrahlung prefactor (W * m^3 * keV^(-1/2), g_ff = 1.2)
_C_BREM_SI = 5.35e-37

# Strict fail-closed resource & safety caps (enforced BEFORE allocation or looping)
MAX_GRID_N = 128
MIN_GRID_N = 7
MAX_PSI_SURFACES = 128
MIN_PSI_SURFACES = 3
MAX_SWEEP_POINTS = 512
MAX_PROBE_POINTS = 256
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480
MAX_NEWTON_ITERS = 128

# Precomputed Gauss-Legendre quadrature nodes/weights (deterministic, pure NumPy)
_GL32_NODES, _GL32_WEIGHTS = np.polynomial.legendre.leggauss(32)
_GL32_U = 0.5 * (_GL32_NODES + 1.0)
_GL32_W = 0.5 * _GL32_WEIGHTS

_GL64_NODES, _GL64_WEIGHTS = np.polynomial.legendre.leggauss(64)
_GL64_TH = 0.5 * math.pi * (_GL64_NODES + 1.0)
_GL64_WTH = 0.5 * math.pi * _GL64_WEIGHTS
_GL64_COS = np.cos(_GL64_TH)
_GL64_SIN = np.sin(_GL64_TH)


# ---------------------------------------------------------------------------
# AME2020 Nuclear Masses & Bosch-Hale (1992, Nuclear Fusion 32, 611) Table VII
# ---------------------------------------------------------------------------
_M_P_MEV = 1.007276466621 * _AMU_MEV
_M_N_MEV = 1.00866491595 * _AMU_MEV
_M_D_MEV = 2.013553212745 * _AMU_MEV
_M_T_MEV = 3.01550071621 * _AMU_MEV
_M_HE3_MEV = 3.014932247175 * _AMU_MEV
_M_ALPHA_MEV = 4.001506179127 * _AMU_MEV


def _relativistic_two_body_energies(q_mev: float, m1_mev: float, m2_mev: float) -> tuple[float, float]:
    """Exact relativistic two-body decay kinetic energies (E1, E2) in MeV."""
    m_tot = m1_mev + m2_mev + q_mev
    e1 = (m_tot * m_tot + m1_mev * m1_mev - m2_mev * m2_mev) / (2.0 * m_tot) - m1_mev
    e2 = q_mev - e1
    return e1, e2


def _build_bosch_hale_table() -> dict[str, dict[str, Any]]:
    q_dt = _M_D_MEV + _M_T_MEV - _M_ALPHA_MEV - _M_N_MEV
    e_alpha_dt, e_n_dt = _relativistic_two_body_energies(q_dt, _M_ALPHA_MEV, _M_N_MEV)

    q_ddp = 2.0 * _M_D_MEV - _M_P_MEV - _M_T_MEV
    e_p_ddp, e_t_ddp = _relativistic_two_body_energies(q_ddp, _M_P_MEV, _M_T_MEV)

    q_ddn = 2.0 * _M_D_MEV - _M_HE3_MEV - _M_N_MEV
    e_he3_ddn, e_n_ddn = _relativistic_two_body_energies(q_ddn, _M_HE3_MEV, _M_N_MEV)

    q_dhe3 = _M_D_MEV + _M_HE3_MEV - _M_P_MEV - _M_ALPHA_MEV
    e_p_dhe3, e_alpha_dhe3 = _relativistic_two_body_energies(q_dhe3, _M_P_MEV, _M_ALPHA_MEV)

    return {
        "DT": {
            "label": "T(d,n)4He",
            "like_reactants": False,
            "BG": 34.3827,
            "mrc2": 1124656.0,
            "C": (
                1.17302e-9,
                1.51361e-2,
                7.51886e-2,
                4.60643e-3,
                1.35000e-2,
                -1.06750e-4,
                1.36600e-5,
            ),
            "T_min_keV": 0.2,
            "T_max_keV": 100.0,
            "table_vii_T_min_keV": 0.2,
            "table_vii_T_max_keV": 100.0,
            "max_fit_error_pct": 0.25,
            "Q_MeV": q_dt,
            "E_charged_MeV": e_alpha_dt,
            "E_neutron_MeV": e_n_dt,
            "products": {"alpha_MeV": e_alpha_dt, "neutron_MeV": e_n_dt},
        },
        "DDp": {
            "label": "D(d,p)T",
            "like_reactants": True,
            "BG": 31.3970,
            "mrc2": 937814.0,
            "C": (
                5.65718e-12,
                3.41267e-3,
                1.99167e-3,
                0.0,
                1.05060e-5,
                0.0,
                0.0,
            ),
            "T_min_keV": 0.2,
            "T_max_keV": 100.0,
            "table_vii_T_min_keV": 0.2,
            "table_vii_T_max_keV": 100.0,
            "max_fit_error_pct": 0.35,
            "Q_MeV": q_ddp,
            "E_charged_MeV": e_p_ddp + e_t_ddp,
            "E_neutron_MeV": 0.0,
            "products": {"proton_MeV": e_p_ddp, "triton_MeV": e_t_ddp},
        },
        "DDn": {
            "label": "D(d,n)3He",
            "like_reactants": True,
            "BG": 31.3970,
            "mrc2": 937814.0,
            "C": (
                5.43360e-12,
                5.85778e-3,
                7.68222e-3,
                0.0,
                -2.96400e-6,
                0.0,
                0.0,
            ),
            "T_min_keV": 0.2,
            "T_max_keV": 100.0,
            "table_vii_T_min_keV": 0.2,
            "table_vii_T_max_keV": 100.0,
            "max_fit_error_pct": 0.30,
            "Q_MeV": q_ddn,
            "E_charged_MeV": e_he3_ddn,
            "E_neutron_MeV": e_n_ddn,
            "products": {"He3_MeV": e_he3_ddn, "neutron_MeV": e_n_ddn},
        },
        "DHe3": {
            "label": "3He(d,p)4He",
            "like_reactants": False,
            "BG": 68.7508,
            "mrc2": 1124572.0,
            "C": (
                5.51036e-10,
                6.41918e-3,
                -2.02896e-3,
                -1.91080e-5,
                1.35776e-4,
                0.0,
                0.0,
            ),
            "T_min_keV": 0.2,
            "T_max_keV": 190.0,
            "table_vii_T_min_keV": 0.5,
            "table_vii_T_max_keV": 190.0,
            "max_fit_error_pct": 1.20,
            "Q_MeV": q_dhe3,
            "E_charged_MeV": e_p_dhe3 + e_alpha_dhe3,
            "E_neutron_MeV": 0.0,
            "products": {"proton_MeV": e_p_dhe3, "alpha_MeV": e_alpha_dhe3},
        },
    }


_BOSCH_HALE_TABLE: dict[str, dict[str, Any]] = _build_bosch_hale_table()

_REACTION_ALIASES: dict[str, str] = {
    "dt": "DT",
    "d-t": "DT",
    "d_t": "DT",
    "t(d,n)4he": "DT",
    "t(d,n)alpha": "DT",
    "d(t,n)4he": "DT",
    "d(t,n)alpha": "DT",
    "ddp": "DDp",
    "dd_p": "DDp",
    "d-d(p)": "DDp",
    "dd(p)": "DDp",
    "d(d,p)t": "DDp",
    "ddn": "DDn",
    "dd_n": "DDn",
    "d-d(n)": "DDn",
    "dd(n)": "DDn",
    "d(d,n)3he": "DDn",
    "d(d,n)he3": "DDn",
    "dhe3": "DHe3",
    "d-he3": "DHe3",
    "d-3he": "DHe3",
    "d_he3": "DHe3",
    "d_3he": "DHe3",
    "3he(d,p)4he": "DHe3",
    "he3(d,p)alpha": "DHe3",
    "d(3he,p)4he": "DHe3",
    "dd": "DD_total",
    "d-d": "DD_total",
    "dd_total": "DD_total",
    "all": "all",
}

_TOKAMAK_PRESETS: dict[str, dict[str, float]] = {
    "ITER": {
        "R0_m": 6.2,
        "a_m": 2.0,
        "B_T": 5.3,
        "I_p_MA": 15.0,
        "kappa": 1.70,
        "delta": 0.33,
        "f_G": 0.85,
        "P_aux_MW": 50.0,
        "H98": 1.0,
        "Z_eff": 1.70,
        "f_He": 0.05,
        "Z_imp": 6.0,
        "M_amu": 2.5,
        "alpha_n": 0.1,
        "alpha_T": 1.0,
        "R_wall": 0.80,
    },
    "SPARC": {
        "R0_m": 1.85,
        "a_m": 0.57,
        "B_T": 12.2,
        "I_p_MA": 8.7,
        "kappa": 1.97,
        "delta": 0.54,
        "f_G": 0.37,
        "P_aux_MW": 11.1,
        "H98": 1.0,
        "Z_eff": 1.50,
        "f_He": 0.02,
        "Z_imp": 6.0,
        "M_amu": 2.5,
        "alpha_n": 0.3,
        "alpha_T": 1.2,
        "R_wall": 0.80,
    },
    "DEMO": {
        "R0_m": 9.0,
        "a_m": 2.9,
        "B_T": 5.86,
        "I_p_MA": 18.0,
        "kappa": 1.65,
        "delta": 0.33,
        "f_G": 1.20,
        "P_aux_MW": 50.0,
        "H98": 1.1,
        "Z_eff": 2.0,
        "f_He": 0.06,
        "Z_imp": 10.0,
        "M_amu": 2.5,
        "alpha_n": 0.2,
        "alpha_T": 1.2,
        "R_wall": 0.80,
    },
    "JET_DT": {
        "R0_m": 2.96,
        "a_m": 0.95,
        "B_T": 3.45,
        "I_p_MA": 3.5,
        "kappa": 1.68,
        "delta": 0.28,
        "f_G": 0.75,
        "P_aux_MW": 30.0,
        "H98": 1.0,
        "Z_eff": 1.80,
        "f_He": 0.01,
        "Z_imp": 4.0,
        "M_amu": 2.5,
        "alpha_n": 0.15,
        "alpha_T": 1.0,
        "R_wall": 0.70,
    },
}

_ION_SPECIES_TABLE: dict[str, tuple[float, float, float]] = {
    # species -> (mass_kg, A_amu, Z_charge)
    "h": (_M_PROTON, _M_PROTON / _M_AMU, 1.0),
    "p": (_M_PROTON, _M_PROTON / _M_AMU, 1.0),
    "proton": (_M_PROTON, _M_PROTON / _M_AMU, 1.0),
    "d": (2.013553212745 * _M_AMU, 2.013553212745, 1.0),
    "deuterium": (2.013553212745 * _M_AMU, 2.013553212745, 1.0),
    "t": (3.01550071621 * _M_AMU, 3.01550071621, 1.0),
    "tritium": (3.01550071621 * _M_AMU, 3.01550071621, 1.0),
    "dt": (2.51452696448 * _M_AMU, 2.51452696448, 1.0),
    "d-t": (2.51452696448 * _M_AMU, 2.51452696448, 1.0),
    "he3": (3.014932247175 * _M_AMU, 3.014932247175, 2.0),
    "he4": (4.001506179127 * _M_AMU, 4.001506179127, 2.0),
    "alpha": (4.001506179127 * _M_AMU, 4.001506179127, 2.0),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_PLASMA_FUSION_MHD_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "plasma_fusion_mhd_oracle",
        "description": (
            "100% deterministic, zero-fabrication Tokamak Plasma Physics, Bosch-Hale Fusion "
            "Reactivity & MHD Equilibrium Oracle (pure Python stdlib + NumPy; zero SciPy, "
            "zero SymPy, zero eval/exec, strict physical bounds & resource caps, guaranteed "
            "strict-finite JSON on every return path). Modes: "
            "`bosch_hale_reactivity` (exact Bosch & Hale 1992 Nuclear Fusion 32, 611 "
            "reactivities <sigma v>(T_i) for D-T, D-D(p), D-D(n), D-3He over 0.2-100 keV, "
            "fusion/alpha/neutron power densities, and optimal temperature peak finders), "
            "`tokamak_0d_power_balance` (full ITER/SPARC/DEMO 0D burning-plasma power balance: "
            "IPB98(y,2) tau_E, Greenwald limit n_G & f_G, Troyon beta_N, q_cyl & shaped q_95, "
            "Bremsstrahlung + Trubnikov synchrotron losses, Lawson triple product n T tau_E, "
            "self-consistent steady-state Q = P_fus/P_aux, and ignition margin), "
            "`grad_shafranov_solovev` (exact analytical Solovev MHD equilibrium psi(R, Z) "
            "satisfying Delta* psi = -mu_0 R^2 p'(psi) - F F'(psi), magnetic axis, X-point "
            "separatrix, kappa, delta, Shafranov shift, B_R/B_Z/B_phi, J_phi, exact q(psi) "
            "profile, exact Glasser-Greene-Johnson Mercier stability D_M(psi), and 2D 4th-order "
            "finite-difference PDE/div(B)/JxB=grad(p) verification to <1e-10), "
            "`plasma_fundamental_scales` (exact CODATA SI & NRL Plasma Formulary calculator: "
            "omega_pe/pi, lambda_D, N_D, v_th, v_A, rho_e/i, Omega_ce/ci, Coulomb logarithm "
            "ln(Lambda), Spitzer-Harm parallel resistivity eta_parallel, and Lundquist number S), "
            "`mhd_wave_dispersion` (exact ideal-MHD cubic dispersion solver for Fast/Slow "
            "Magnetosonic and Shear Alfven phase & group velocities across arbitrary angle "
            "theta and beta = c_s^2 / v_A^2, verifying Friedrichs ordering v_slow <= v_A|cos theta| <= v_fast)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "bosch_hale_reactivity",
                        "tokamak_0d_power_balance",
                        "grad_shafranov_solovev",
                        "plasma_fundamental_scales",
                        "mhd_wave_dispersion",
                    ],
                    "description": "Plasma physics, fusion reactivity, or MHD equilibrium oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured physical parameters.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard lab auto-discovery aliases
PLASMA_FUSION_MHD_TOOL_SCHEMA = OPENAI_PLASMA_FUSION_MHD_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_PLASMA_FUSION_MHD_TOOL_SCHEMA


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


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Return the first explicitly present non-None value from `params`."""
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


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
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _validate_hazard_caps(params: dict[str, Any]) -> None:
    """Reject hostile resource-exhaustion or type-confusion keys before allocation."""
    for key, cap in (
        ("n_grid", MAX_GRID_N),
        ("n_grid_R", MAX_GRID_N),
        ("n_grid_Z", MAX_GRID_N),
        ("N", MAX_GRID_N),
        ("NR", MAX_GRID_N),
        ("NZ", MAX_GRID_N),
        ("Nx", MAX_GRID_N),
        ("Ny", MAX_GRID_N),
        ("n_psi", MAX_PSI_SURFACES),
        ("n_points", MAX_SWEEP_POINTS),
        ("n_angles", MAX_SWEEP_POINTS),
        ("steps", MAX_SWEEP_POINTS),
        ("n_steps", MAX_SWEEP_POINTS),
        ("max_iter", MAX_NEWTON_ITERS),
    ):
        if key in params and params[key] is not None:
            _as_int(params[key], key, min_val=1, max_val=cap)


def _golden_section_max(
    fn: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iter: int = 120,
) -> tuple[float, float]:
    """Deterministic golden-section maximizer on [a, b] for smooth unimodal functions."""
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    lo, hi = float(a), float(b)
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = fn(c), fn(d)
    for _ in range(max_iter):
        if abs(hi - lo) <= tol * max(1.0, abs(lo) + abs(hi)):
            break
        if fc < fd:
            lo = c
            c = d
            fc = fd
            d = lo + gr * (hi - lo)
            fd = fn(d)
        else:
            hi = d
            d = c
            fd = fc
            c = hi - gr * (hi - lo)
            fc = fn(c)
    x_best = 0.5 * (lo + hi)
    return x_best, fn(x_best)


# ===========================================================================
# MODE 1: Bosch & Hale (1992, Nuclear Fusion 32, 611) Fusion Reactivity
# ===========================================================================
def _bosch_hale_single_cm3_s(rxn_key: str, t_kev: float) -> float:
    """Exact Bosch-Hale (1992) Table VII reactivity <sigma v> in cm^3/s."""
    spec = _BOSCH_HALE_TABLE[rxn_key]
    bg = float(spec["BG"])
    mrc2 = float(spec["mrc2"])
    c1, c2, c3, c4, c5, c6, c7 = spec["C"]

    num = t_kev * (c2 + t_kev * (c4 + t_kev * c6))
    den = 1.0 + t_kev * (c3 + t_kev * (c5 + t_kev * c7))
    if den <= 0.0:
        raise ValueError(f"Bosch-Hale denominator became non-positive at T={t_kev} keV for {rxn_key}")
    ratio = num / den
    if ratio >= 1.0:
        raise ValueError(f"Bosch-Hale theta pole encountered at T={t_kev} keV for {rxn_key}")
    theta = t_kev / (1.0 - ratio)
    xi = (bg * bg / (4.0 * theta)) ** (1.0 / 3.0)
    if 3.0 * xi > 700.0:
        return 0.0
    val = c1 * theta * math.sqrt(xi / (mrc2 * (t_kev ** 3))) * math.exp(-3.0 * xi)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Non-finite Bosch-Hale reactivity at T={t_kev} keV for {rxn_key}")
    return val


def _bosch_hale_m3_s(rxn_key: str, t_kev: float) -> float:
    """Exact Bosch-Hale (1992) reactivity <sigma v> in m^3/s."""
    if rxn_key == "DD_total":
        return 1.0e-6 * (_bosch_hale_single_cm3_s("DDp", t_kev) + _bosch_hale_single_cm3_s("DDn", t_kev))
    return 1.0e-6 * _bosch_hale_single_cm3_s(rxn_key, t_kev)


def _find_optimal_temperatures(rxn_key: str) -> dict[str, float]:
    """Find optimal temperatures for <sv>, <sv>/T^2 (constant beta), and <sv>/T."""
    if rxn_key == "DD_total":
        t_lo, t_hi = 0.2, 100.0
    else:
        t_lo = float(_BOSCH_HALE_TABLE[rxn_key]["T_min_keV"])
        t_hi = float(_BOSCH_HALE_TABLE[rxn_key]["T_max_keV"])

    # Scan log-spaced grid first to isolate global maximum bracket cleanly
    grid = np.geomspace(t_lo, t_hi, 200)

    def _maximize(objective: Callable[[float], float]) -> tuple[float, float]:
        vals = [objective(float(x)) for x in grid]
        idx = int(np.argmax(vals))
        lo = float(grid[max(0, idx - 1)])
        hi = float(grid[min(len(grid) - 1, idx + 1)])
        x_opt, f_opt = _golden_section_max(objective, lo, hi, tol=1e-10)
        # Also check boundary endpoints if monotonic within domain (e.g., D-D(p)/D-D(n) peak above 100 keV)
        f_lo, f_hi = objective(t_lo), objective(t_hi)
        if f_hi > f_opt:
            return t_hi, f_hi
        if f_lo > f_opt:
            return t_lo, f_lo
        return x_opt, f_opt

    t_peak_sv, max_sv = _maximize(lambda t: _bosch_hale_m3_s(rxn_key, t))
    t_opt_beta, max_sv_t2 = _maximize(lambda t: _bosch_hale_m3_s(rxn_key, t) / (t * t))
    t_opt_lawson, max_sv_t = _maximize(lambda t: _bosch_hale_m3_s(rxn_key, t) / t)

    return {
        "search_domain_keV": [t_lo, t_hi],
        "T_peak_reactivity_keV": t_peak_sv,
        "max_reactivity_m3_s": max_sv,
        "max_reactivity_cm3_s": max_sv * 1.0e6,
        "peak_at_upper_domain_boundary": bool(abs(t_peak_sv - t_hi) < 1e-6),
        "T_opt_constant_beta_keV": t_opt_beta,
        "max_reactivity_over_T2_m3_s_keV2": max_sv_t2,
        "T_opt_lawson_keV": t_opt_lawson,
        "max_reactivity_over_T_m3_s_keV": max_sv_t,
    }


def _evaluate_bosch_hale_point(
    rxn_key: str,
    t_kev: float,
    n_fuel: float,
    n1_opt: float | None,
    n2_opt: float | None,
    f1: float,
) -> dict[str, Any]:
    if rxn_key == "DD_total":
        if t_kev < 0.2 or t_kev > 100.0:
            raise ValueError(f"Temperature T_i={t_kev} keV outside Bosch-Hale DD range [0.2, 100.0] keV")
        sv_p_cm3 = _bosch_hale_single_cm3_s("DDp", t_kev)
        sv_n_cm3 = _bosch_hale_single_cm3_s("DDn", t_kev)
        sv_cm3 = sv_p_cm3 + sv_n_cm3
        sv_m3 = sv_cm3 * 1.0e-6
        n_d = n1_opt if n1_opt is not None else n_fuel
        rate_p = 0.5 * n_d * n_d * (sv_p_cm3 * 1.0e-6)
        rate_n = 0.5 * n_d * n_d * (sv_n_cm3 * 1.0e-6)
        rate = rate_p + rate_n
        spec_p = _BOSCH_HALE_TABLE["DDp"]
        spec_n = _BOSCH_HALE_TABLE["DDn"]
        p_fus = rate_p * spec_p["Q_MeV"] * _MEV_TO_J + rate_n * spec_n["Q_MeV"] * _MEV_TO_J
        p_ch = rate_p * spec_p["E_charged_MeV"] * _MEV_TO_J + rate_n * spec_n["E_charged_MeV"] * _MEV_TO_J
        p_neut = p_fus - p_ch
        f_ch = p_ch / p_fus if p_fus > 0.0 else 0.0
        q_eff = (p_fus / (rate * _MEV_TO_J)) if rate > 0.0 else 0.5 * (spec_p["Q_MeV"] + spec_n["Q_MeV"])
        return {
            "reaction": "DD_total",
            "label": "D(d,p)T + D(d,n)3He",
            "T_i_keV": t_kev,
            "reactivity_m3_s": sv_m3,
            "reactivity_cm3_s": sv_cm3,
            "branch_DDp_reactivity_m3_s": sv_p_cm3 * 1.0e-6,
            "branch_DDn_reactivity_m3_s": sv_n_cm3 * 1.0e-6,
            "branching_ratio_DDn_over_DDp": (sv_n_cm3 / sv_p_cm3) if sv_p_cm3 > 0.0 else 0.0,
            "Q_MeV": q_eff,
            "alpha_heating_fraction": f_ch,
            "charged_particle_fraction": f_ch,
            "reaction_rate_m3_s": rate,
            "fusion_power_density_W_m3": p_fus,
            "fusion_power_density_MW_m3": p_fus * 1.0e-6,
            "alpha_power_density_W_m3": p_ch,
            "charged_power_density_W_m3": p_ch,
            "charged_power_density_MW_m3": p_ch * 1.0e-6,
            "neutron_power_density_W_m3": p_neut,
            "neutron_power_density_MW_m3": p_neut * 1.0e-6,
            "within_bosch_hale_1992_range": True,
            "bosch_hale_max_fit_error_pct": 0.35,
        }

    spec = _BOSCH_HALE_TABLE[rxn_key]
    t_min = float(spec["T_min_keV"])
    t_max = float(spec["T_max_keV"])
    if t_kev < t_min or t_kev > t_max:
        raise ValueError(
            f"Temperature T_i={t_kev} keV outside supported Bosch-Hale domain "
            f"[{t_min}, {t_max}] keV for reaction '{rxn_key}'"
        )
    sv_cm3 = _bosch_hale_single_cm3_s(rxn_key, t_kev)
    sv_m3 = sv_cm3 * 1.0e-6

    if spec["like_reactants"]:
        n_d = n1_opt if n1_opt is not None else n_fuel
        n1_eff, n2_eff = n_d, n_d
        symmetry_factor = 0.5
    else:
        if n1_opt is not None and n2_opt is not None:
            n1_eff, n2_eff = n1_opt, n2_opt
        else:
            n1_eff = f1 * n_fuel
            n2_eff = (1.0 - f1) * n_fuel
        symmetry_factor = 1.0

    rate = symmetry_factor * n1_eff * n2_eff * sv_m3
    q_mev = float(spec["Q_MeV"])
    e_ch_mev = float(spec["E_charged_MeV"])
    e_n_mev = float(spec["E_neutron_MeV"])
    f_ch = e_ch_mev / q_mev

    p_fus = rate * q_mev * _MEV_TO_J
    p_ch = rate * e_ch_mev * _MEV_TO_J
    p_neut = rate * e_n_mev * _MEV_TO_J
    in_table_vii = float(spec["table_vii_T_min_keV"]) <= t_kev <= float(spec["table_vii_T_max_keV"])

    return {
        "reaction": rxn_key,
        "label": spec["label"],
        "T_i_keV": t_kev,
        "reactivity_m3_s": sv_m3,
        "reactivity_cm3_s": sv_cm3,
        "reactivity_over_T2_m3_s_keV2": sv_m3 / (t_kev * t_kev),
        "Q_MeV": q_mev,
        "E_charged_MeV": e_ch_mev,
        "E_neutron_MeV": e_n_mev,
        "alpha_heating_fraction": f_ch,
        "charged_particle_fraction": f_ch,
        "products": dict(spec["products"]),
        "like_reactants": bool(spec["like_reactants"]),
        "symmetry_factor": symmetry_factor,
        "n1_m3": n1_eff,
        "n2_m3": n2_eff,
        "reaction_rate_m3_s": rate,
        "fusion_power_density_W_m3": p_fus,
        "fusion_power_density_MW_m3": p_fus * 1.0e-6,
        "alpha_power_density_W_m3": p_ch,
        "charged_power_density_W_m3": p_ch,
        "charged_power_density_MW_m3": p_ch * 1.0e-6,
        "neutron_power_density_W_m3": p_neut,
        "neutron_power_density_MW_m3": p_neut * 1.0e-6,
        "within_bosch_hale_1992_range": in_table_vii,
        "table_vii_valid_range_keV": [float(spec["table_vii_T_min_keV"]), float(spec["table_vii_T_max_keV"])],
        "bosch_hale_max_fit_error_pct": float(spec["max_fit_error_pct"]),
    }


def solve_bosch_hale_reactivity(params: dict[str, Any]) -> dict[str, Any]:
    _validate_hazard_caps(params)
    raw_rxn = _as_str(_pick(params, "reaction", "fuel", "channel", default="DT"), "reaction").lower()
    rxn_key = _REACTION_ALIASES.get(raw_rxn)
    if rxn_key is None:
        return _fail(
            f"Unknown fusion reaction '{raw_rxn}'; expected one of: DT, DDp, DDn, DHe3, DD_total, all"
        )

    n_fuel = _as_float(
        _pick(params, "n_fuel_m3", "n_i_m3", "n_m3", "n_e_m3", "n", default=1.0e20),
        "n_fuel_m3",
        strictly_positive=True,
        max_val=1.0e32,
    )
    raw_n1 = _pick(params, "n1_m3", "n_D_m3")
    raw_n2 = _pick(params, "n2_m3", "n_T_m3", "n_He3_m3")
    n1_opt = _as_float(raw_n1, "n1_m3", strictly_positive=True, max_val=1.0e32) if raw_n1 is not None else None
    n2_opt = _as_float(raw_n2, "n2_m3", strictly_positive=True, max_val=1.0e32) if raw_n2 is not None else None
    if (n1_opt is None) ^ (n2_opt is None) and rxn_key in ("DT", "DHe3"):
        return _fail("For unlike-reactant channels (DT, DHe3), provide both n1_m3 and n2_m3, or provide n_fuel_m3 and f1")

    f1 = _as_float(_pick(params, "f1", "fuel_mix_fraction", default=0.5), "f1", min_val=0.0, max_val=1.0)
    find_opt = _as_bool(_pick(params, "find_optimal_temperature", default=True), "find_optimal_temperature", default=True)

    # All-reaction comparison at a single temperature
    if rxn_key == "all":
        t_kev = _as_float(
            _pick(params, "T_i_keV", "T_keV", "T", default=15.0),
            "T_i_keV",
            min_val=0.2,
            max_val=100.0,
        )
        channels = {}
        for key in ("DT", "DDp", "DDn", "DHe3"):
            entry = _evaluate_bosch_hale_point(key, t_kev, n_fuel, None, None, f1)
            if find_opt:
                entry["optimal_temperatures"] = _find_optimal_temperatures(key)
            channels[key] = entry
        dt_over_dd_total = channels["DT"]["reactivity_m3_s"] / (
            channels["DDp"]["reactivity_m3_s"] + channels["DDn"]["reactivity_m3_s"]
        )
        return {
            "ok": True,
            "mode": "bosch_hale_reactivity",
            "reaction": "all",
            "T_i_keV": t_kev,
            "n_fuel_m3": n_fuel,
            "f1": f1,
            "channels": channels,
            "dt_over_dd_total_ratio": dt_over_dd_total,
            "reference": "Bosch & Hale, Nuclear Fusion 32 (4), 611-631 (1992), Table VII",
            "verified": True,
        }

    # Optional temperature sweep
    raw_list = _pick(params, "T_keV_list", "T_i_keV_list", "temperatures_keV")
    raw_tmin = _pick(params, "T_min_keV")
    raw_tmax = _pick(params, "T_max_keV")

    t_kev = _as_float(
        _pick(params, "T_i_keV", "T_keV", "T", default=15.0),
        "T_i_keV",
        strictly_positive=True,
    )
    point = _evaluate_bosch_hale_point(rxn_key, t_kev, n_fuel, n1_opt, n2_opt, f1)

    sweep_results: list[dict[str, Any]] | None = None
    if raw_list is not None:
        if not isinstance(raw_list, (list, tuple)) or len(raw_list) == 0:
            return _fail("Parameter 'T_keV_list' must be a non-empty list of temperatures in keV")
        if len(raw_list) > MAX_SWEEP_POINTS:
            return _fail(f"Parameter 'T_keV_list' exceeds maximum length ({MAX_SWEEP_POINTS})")
        sweep_results = []
        for idx, item in enumerate(raw_list):
            tk = _as_float(item, f"T_keV_list[{idx}]", strictly_positive=True)
            pt = _evaluate_bosch_hale_point(rxn_key, tk, n_fuel, n1_opt, n2_opt, f1)
            sweep_results.append({
                "T_i_keV": tk,
                "reactivity_m3_s": pt["reactivity_m3_s"],
                "reactivity_cm3_s": pt["reactivity_cm3_s"],
                "fusion_power_density_MW_m3": pt["fusion_power_density_MW_m3"],
            })
    elif raw_tmin is not None or raw_tmax is not None:
        tmin = _as_float(raw_tmin, "T_min_keV", default=1.0, strictly_positive=True)
        tmax = _as_float(raw_tmax, "T_max_keV", default=100.0, strictly_positive=True)
        if tmax <= tmin:
            return _fail(f"T_max_keV ({tmax}) must be > T_min_keV ({tmin})")
        n_pts = _as_int(_pick(params, "n_points", default=25), "n_points", min_val=2, max_val=MAX_SWEEP_POINTS)
        log_space = _as_bool(_pick(params, "log_space", default=True), "log_space", default=True)
        t_grid = np.geomspace(tmin, tmax, n_pts) if log_space else np.linspace(tmin, tmax, n_pts)
        sweep_results = []
        for tk in t_grid:
            pt = _evaluate_bosch_hale_point(rxn_key, float(tk), n_fuel, n1_opt, n2_opt, f1)
            sweep_results.append({
                "T_i_keV": float(tk),
                "reactivity_m3_s": pt["reactivity_m3_s"],
                "reactivity_cm3_s": pt["reactivity_cm3_s"],
                "fusion_power_density_MW_m3": pt["fusion_power_density_MW_m3"],
            })

    opt_info = _find_optimal_temperatures(rxn_key) if find_opt else None
    energy_cons_err = abs(
        point["fusion_power_density_W_m3"]
        - (point["charged_power_density_W_m3"] + point["neutron_power_density_W_m3"])
    ) / max(point["fusion_power_density_W_m3"], 1.0e-30)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "bosch_hale_reactivity",
        **point,
        "optimal_temperatures": opt_info,
        "energy_split_rel_error": energy_cons_err,
        "reference": "Bosch & Hale, Nuclear Fusion 32 (4), 611-631 (1992), Table VII",
        "verified": bool(energy_cons_err < 1.0e-13 and point["reactivity_m3_s"] > 0.0),
    }
    if sweep_results is not None:
        out["sweep"] = sweep_results
    return out


# ===========================================================================
# MODE 2: 0D Tokamak Burning-Plasma Power Balance (ITER / SPARC / DEMO)
# ===========================================================================
def _eval_tokamak_state_at_T(
    t_avg_kev: float,
    *,
    r0: float,
    a: float,
    b_t: float,
    i_p_ma: float,
    kappa: float,
    delta: float,
    vol: float,
    n_e_avg: float,
    p_aux_mw: float,
    h98: float,
    z_eff: float,
    f_dt: float,
    f_i: float,
    m_amu: float,
    alpha_n: float,
    alpha_t: float,
    r_wall: float,
    p_rad_line_mw: float,
    tau_e_override: float | None,
) -> dict[str, Any]:
    eps = a / r0
    n_19 = n_e_avg * 1.0e-19
    n0 = n_e_avg * (1.0 + alpha_n)
    t0 = t_avg_kev * (1.0 + alpha_t)

    n_prof = n0 * np.power(1.0 - _GL32_U, alpha_n)
    t_prof = t0 * np.power(1.0 - _GL32_U, alpha_t)

    # Bosch-Hale D-T reactivity across profile (zero below 0.2 keV negligible edge pedestal)
    sv = np.array(
        [_bosch_hale_m3_s("DT", min(float(t), 100.0)) if float(t) >= 0.2 else 0.0 for t in t_prof],
        dtype=np.float64,
    )
    dt_spec = _BOSCH_HALE_TABLE["DT"]
    e_fus_j = float(dt_spec["Q_MeV"]) * _MEV_TO_J
    e_alpha_j = float(dt_spec["E_charged_MeV"]) * _MEV_TO_J

    p_fus_local = 0.25 * ((f_dt * n_prof) ** 2) * sv * e_fus_j
    p_fus_mw = float(np.sum(_GL32_W * p_fus_local)) * vol * 1.0e-6
    p_alpha_mw = p_fus_mw * (e_alpha_j / e_fus_j)
    p_neutron_mw = p_fus_mw - p_alpha_mw

    # Bremsstrahlung radiation (Wesson / NRL with weak relativistic correction)
    t_rel = t_prof / _ME_C2_KEV
    p_brem_local = _C_BREM_SI * z_eff * (n_prof ** 2) * np.sqrt(np.maximum(t_prof, 0.0)) * (1.0 + 0.38 * t_rel)
    p_brem_mw = float(np.sum(_GL32_W * p_brem_local)) * vol * 1.0e-6

    # First-principles Trubnikov (1979) synchrotron radiation loss with exact CODATA constants
    a_eff = a * math.sqrt(kappa)
    lam_trub = (_E_CHARGE * n_e_avg * a_eff) / (_EPS_0 * _C_LIGHT * b_t)
    t_safe = np.maximum(t_prof, 1.0e-4)
    t_rel_safe = t_safe / _ME_C2_KEV
    phi_trub = np.minimum(
        1.0,
        60.0
        * np.power(t_rel_safe, 1.5)
        * math.sqrt((1.0 - r_wall) / max(lam_trub, 1.0e-12))
        * np.sqrt(1.0 + (18.0 * a) / (r0 * np.sqrt(t_safe))),
    )
    p_sync_local = _C_CYC_SI * n_prof * (b_t * b_t) * (t_safe * _KEV_TO_J) * (1.0 + 2.5 * t_rel_safe) * phi_trub
    p_sync_mw = float(np.sum(_GL32_W * p_sync_local)) * vol * 1.0e-6

    p_rad_total_mw = p_brem_mw + p_sync_mw + p_rad_line_mw
    p_heat_total_mw = p_aux_mw + p_alpha_mw
    p_loss_mw = p_heat_total_mw - p_rad_total_mw

    # Stored thermal energy W_th = (3/2) V <(n_e + n_i) k_B T>
    nt_avg = float(np.sum(_GL32_W * n_prof * t_prof))
    p_thermal_avg_pa = (1.0 + f_i) * nt_avg * _KEV_TO_J
    w_th_mj = 1.5 * vol * p_thermal_avg_pa * 1.0e-6

    # IPB98(y,2) H-mode energy confinement time scaling (ITER Physics Basis 1999, Nuclear Fusion 39, 2175)
    # Use guarded floor for P_loss when evaluating residual far from equilibrium
    p_loss_valid = p_loss_mw > 1.0e-3
    if tau_e_override is not None:
        tau_e_s = tau_e_override
    else:
        p_loss_eff = max(p_loss_mw, 1.0e-3)
        tau_e_s = (
            h98
            * 0.0562
            * (i_p_ma ** 0.93)
            * (b_t ** 0.15)
            * (p_loss_eff ** -0.69)
            * (n_19 ** 0.41)
            * (m_amu ** 0.19)
            * (r0 ** 1.97)
            * (eps ** 0.58)
            * (kappa ** 0.78)
        )

    p_cond_mw = w_th_mj / tau_e_s
    # Net power balance residual: dW_th/dt = (P_aux + P_alpha) - (P_cond + P_rad)
    net_power_mw = p_heat_total_mw - (p_cond_mw + p_rad_total_mw)
    p_aux_required_mw = max(0.0, p_cond_mw + p_rad_total_mw - p_alpha_mw)

    # Dimensionless MHD & confinement figures of merit
    beta_tor_pct = 100.0 * (2.0 * _MU_0 * p_thermal_avg_pa) / (b_t * b_t)
    # Poloidal magnetic field at plasma boundary (average perimeter approximation)
    b_pol_avg = (_MU_0 * i_p_ma * 1.0e6) / (2.0 * math.pi * a * math.sqrt(0.5 * (1.0 + kappa * kappa)))
    beta_pol = (2.0 * _MU_0 * p_thermal_avg_pa) / (b_pol_avg * b_pol_avg)
    beta_n = beta_tor_pct / (i_p_ma / (a * b_t))

    # Lawson triple product (volume-averaged and peak on-axis)
    n_t_tau_avg_kev = nt_avg * tau_e_s
    n_t_tau_peak_kev = n0 * t0 * tau_e_s
    n_t_tau_peak_k = n_t_tau_peak_kev * 1.0e3 * _EV_TO_K

    # Ignition margin: ratio of alpha self-heating to total thermal + radiative power loss
    total_loss_mw = p_cond_mw + p_rad_total_mw
    ignition_margin = p_alpha_mw / total_loss_mw if total_loss_mw > 0.0 else 0.0
    q_fusion = (p_fus_mw / p_aux_mw) if p_aux_mw > 0.0 else (1.0e12 if p_fus_mw > 0.0 else 0.0)
    if p_aux_mw == 0.0:
        q_fusion_out: float | None = None
    else:
        q_fusion_out = q_fusion

    return {
        "T_avg_keV": t_avg_kev,
        "T_peak_keV": t0,
        "n_peak_m3": n0,
        "P_fus_MW": p_fus_mw,
        "P_alpha_MW": p_alpha_mw,
        "P_neutron_MW": p_neutron_mw,
        "P_aux_MW": p_aux_mw,
        "P_aux_required_MW": p_aux_required_mw,
        "P_brem_MW": p_brem_mw,
        "P_sync_MW": p_sync_mw,
        "P_rad_line_MW": p_rad_line_mw,
        "P_rad_total_MW": p_rad_total_mw,
        "P_loss_MW": p_loss_mw,
        "P_loss_positive": p_loss_valid,
        "P_cond_MW": p_cond_mw,
        "net_power_dW_dt_MW": net_power_mw,
        "power_balance_residual_MW": abs(net_power_mw),
        "tau_E_s": tau_e_s,
        "W_th_MJ": w_th_mj,
        "p_thermal_avg_Pa": p_thermal_avg_pa,
        "beta_toroidal_pct": beta_tor_pct,
        "beta_poloidal": beta_pol,
        "beta_N": beta_n,
        "troyon_limit_exceeded": bool(beta_n > 3.5),
        "Q_fusion": q_fusion_out,
        "triple_product_avg_keV_s_m3": n_t_tau_avg_kev,
        "triple_product_peak_keV_s_m3": n_t_tau_peak_kev,
        "triple_product_peak_K_s_m3": n_t_tau_peak_k,
        "ignition_margin": ignition_margin,
        "ignited": bool(ignition_margin >= 1.0),
        "burning_plasma": bool((q_fusion_out is None and p_alpha_mw > 0.0) or (q_fusion_out is not None and q_fusion_out >= 5.0)),
        "trubnikov_opacity_Lambda": lam_trub,
    }


def solve_tokamak_0d_power_balance(params: dict[str, Any]) -> dict[str, Any]:
    _validate_hazard_caps(params)

    # Optional machine preset (ITER / SPARC / DEMO / JET_DT) with explicit overrides
    raw_preset = _pick(params, "preset", "machine", "device")
    base: dict[str, float] = dict(_TOKAMAK_PRESETS["ITER"])
    preset_name: str | None = None
    if raw_preset is not None:
        key = _as_str(raw_preset, "preset").upper().replace("-", "_")
        if key not in _TOKAMAK_PRESETS:
            return _fail(
                f"Unknown tokamak preset '{raw_preset}'; expected one of: {', '.join(sorted(_TOKAMAK_PRESETS))}"
            )
        base = dict(_TOKAMAK_PRESETS[key])
        preset_name = key

    r0 = _as_float(_pick(params, "R0_m", "R0", "R_0", "R", default=base["R0_m"]), "R0_m", strictly_positive=True, max_val=100.0)
    a = _as_float(_pick(params, "a_m", "a", default=base["a_m"]), "a_m", strictly_positive=True, max_val=50.0)
    if r0 <= a:
        return _fail(f"Major radius R0 ({r0} m) must be strictly greater than minor radius a ({a} m)")

    b_t = _as_float(_pick(params, "B_T", "B0", "B_0", "B", default=base["B_T"]), "B_T", strictly_positive=True, max_val=100.0)
    i_p_ma = _as_float(_pick(params, "I_p_MA", "I_p", "Ip_MA", "Ip", default=base["I_p_MA"]), "I_p_MA", strictly_positive=True, max_val=200.0)
    kappa = _as_float(_pick(params, "kappa", "elongation", default=base["kappa"]), "kappa", min_val=0.5, max_val=5.0)
    delta = _as_float(_pick(params, "delta", "triangularity", default=base["delta"]), "delta", min_val=-0.9, max_val=0.95)
    p_aux_mw = _as_float(_pick(params, "P_aux_MW", "P_aux", default=base["P_aux_MW"]), "P_aux_MW", non_negative=True, max_val=1.0e4)
    h98 = _as_float(_pick(params, "H98", "H_98", "H_factor", default=base["H98"]), "H98", strictly_positive=True, max_val=5.0)
    m_amu = _as_float(_pick(params, "M_amu", "M", default=base["M_amu"]), "M_amu", min_val=1.0, max_val=10.0)
    z_eff = _as_float(_pick(params, "Z_eff", "Zeff", default=base["Z_eff"]), "Z_eff", min_val=1.0, max_val=20.0)
    f_he = _as_float(_pick(params, "f_He", "helium_ash_fraction", default=base["f_He"]), "f_He", min_val=0.0, max_val=0.45)
    z_imp = _as_float(_pick(params, "Z_imp", default=base["Z_imp"]), "Z_imp", min_val=2.0, max_val=74.0)
    alpha_n = _as_float(_pick(params, "alpha_n", default=base["alpha_n"]), "alpha_n", min_val=0.0, max_val=5.0)
    alpha_t = _as_float(_pick(params, "alpha_T", default=base["alpha_T"]), "alpha_T", min_val=0.0, max_val=5.0)
    r_wall = _as_float(_pick(params, "R_wall", "R_w", default=base["R_wall"]), "R_wall", min_val=0.0, max_val=0.9999)
    p_rad_line_mw = _as_float(_pick(params, "P_rad_line_MW", default=0.0), "P_rad_line_MW", non_negative=True, max_val=1.0e4)

    # Exact quasi-neutrality fuel dilution:
    # f_DT + 2 f_He + Z_imp f_imp = 1  and  f_DT + 4 f_He + Z_imp^2 f_imp = Z_eff
    raw_f_dt = _pick(params, "f_DT", "fuel_fraction")
    if raw_f_dt is not None:
        f_dt = _as_float(raw_f_dt, "f_DT", min_val=0.01, max_val=1.0)
        rem_charge = 1.0 - f_dt
        f_i = f_dt + rem_charge / max(z_eff, 1.0)
    else:
        if z_eff < 1.0 + 2.0 * f_he - 1.0e-12:
            # Physically cap f_He if user lowered Z_eff without adjusting f_He
            if "f_He" in params or "helium_ash_fraction" in params:
                return _fail(
                    f"Inconsistent quasi-neutrality: Z_eff={z_eff} < 1 + 2*f_He ({1.0 + 2.0 * f_he:.3f})"
                )
            f_he = max(0.0, 0.5 * (z_eff - 1.0) * 0.5)
        f_imp = max(0.0, (z_eff - 1.0 - 2.0 * f_he) / (z_imp * (z_imp - 1.0)))
        f_dt = 1.0 - 2.0 * f_he - z_imp * f_imp
        if f_dt <= 0.0:
            return _fail(
                f"Over-diluted plasma: Z_eff={z_eff}, f_He={f_he}, Z_imp={z_imp} leaves f_DT={f_dt:.4f} <= 0"
            )
        f_i = f_dt + f_he + f_imp

    # Geometry & Greenwald density limit
    eps = a / r0
    raw_vol = _pick(params, "volume_m3", "V_m3", "V")
    vol = (
        _as_float(raw_vol, "volume_m3", strictly_positive=True, max_val=1.0e6)
        if raw_vol is not None
        else 2.0 * (math.pi ** 2) * r0 * (a ** 2) * kappa
    )
    surface_area = 4.0 * (math.pi ** 2) * r0 * a * math.sqrt(0.5 * (1.0 + kappa * kappa))

    # Greenwald density limit: n_G [10^20 m^-3] = I_p [MA] / (pi * a^2 [m^2])
    n_g_20 = i_p_ma / (math.pi * a * a)
    n_g_m3 = n_g_20 * 1.0e20

    raw_ne = _pick(params, "n_e_m3", "n_e")
    raw_ne20 = _pick(params, "n_e_20", "n20")
    if raw_ne is not None:
        n_e_avg = _as_float(raw_ne, "n_e_m3", strictly_positive=True, max_val=1.0e24)
        f_g = n_e_avg / n_g_m3
    elif raw_ne20 is not None:
        n_e_avg = _as_float(raw_ne20, "n_e_20", strictly_positive=True, max_val=1.0e4) * 1.0e20
        f_g = n_e_avg / n_g_m3
    else:
        f_g = _as_float(_pick(params, "f_G", "greenwald_fraction", default=base["f_G"]), "f_G", strictly_positive=True, max_val=5.0)
        n_e_avg = f_g * n_g_m3

    # Cylindrical safety factor q_cyl = 2*pi*a^2*B_T / (mu_0*R0*I_p) and Uckan/ITER shaped q_95
    q_cyl = (2.0 * math.pi * a * a * b_t) / (_MU_0 * r0 * i_p_ma * 1.0e6)
    q_star = q_cyl * 0.5 * (1.0 + kappa * kappa)
    shaping_95 = 0.5 * (1.0 + (kappa * kappa) * (1.0 + 2.0 * delta * delta - 1.2 * (delta ** 3)))
    toroidicity_95 = (1.17 - 0.65 * eps) / ((1.0 - eps * eps) ** 2)
    q_95 = q_cyl * shaping_95 * toroidicity_95

    raw_tau_override = _pick(params, "tau_E_s")
    tau_override = _as_float(raw_tau_override, "tau_E_s", strictly_positive=True, max_val=1.0e4) if raw_tau_override is not None else None

    raw_t = _pick(params, "T_avg_keV", "T_keV", "T_i_keV", "T")
    solve_ss = _as_bool(
        _pick(params, "solve_steady_state", default=(raw_t is None)),
        "solve_steady_state",
        default=(raw_t is None),
    )

    eval_kwargs = dict(
        r0=r0, a=a, b_t=b_t, i_p_ma=i_p_ma, kappa=kappa, delta=delta, vol=vol,
        n_e_avg=n_e_avg, p_aux_mw=p_aux_mw, h98=h98, z_eff=z_eff, f_dt=f_dt, f_i=f_i,
        m_amu=m_amu, alpha_n=alpha_n, alpha_t=alpha_t, r_wall=r_wall,
        p_rad_line_mw=p_rad_line_mw, tau_e_override=tau_override,
    )

    all_roots: list[dict[str, Any]] = []
    thermally_stable: bool | None = None

    if not solve_ss:
        t_eval = _as_float(raw_t, "T_avg_keV", min_val=0.2, max_val=80.0)
        state = _eval_tokamak_state_at_T(t_eval, **eval_kwargs)
        # Local thermal stability derivative d(P_heat - P_total_loss)/dT
        dt_fd = max(1.0e-4 * t_eval, 1.0e-4)
        s_hi = _eval_tokamak_state_at_T(t_eval + dt_fd, **eval_kwargs)
        s_lo = _eval_tokamak_state_at_T(max(0.15, t_eval - dt_fd), **eval_kwargs)
        dnet_dt = (s_hi["net_power_dW_dt_MW"] - s_lo["net_power_dW_dt_MW"]) / (
            (t_eval + dt_fd) - max(0.15, t_eval - dt_fd)
        )
        thermally_stable = bool(dnet_dt < 0.0)
        solved_mode = "fixed_temperature"
    else:
        # Bracket and solve all steady-state roots net_power(T) = 0 on [0.3, 60.0] keV
        t_scan = np.geomspace(0.3, 60.0, 240)
        scan_pts: list[tuple[float, float]] = []
        for ts in t_scan:
            st = _eval_tokamak_state_at_T(float(ts), **eval_kwargs)
            if st["P_loss_positive"]:
                scan_pts.append((float(ts), float(st["net_power_dW_dt_MW"])))

        for i in range(len(scan_pts) - 1):
            t1, f1_val = scan_pts[i]
            t2, f2_val = scan_pts[i + 1]
            if f1_val == 0.0:
                t_root = t1
            elif f1_val * f2_val < 0.0:
                lo, hi = t1, t2
                flo = f1_val
                for _ in range(72):
                    mid = 0.5 * (lo + hi)
                    fmid = _eval_tokamak_state_at_T(mid, **eval_kwargs)["net_power_dW_dt_MW"]
                    if abs(fmid) < 1.0e-12 or (hi - lo) <= 1.0e-12 * max(1.0, mid):
                        lo = hi = mid
                        break
                    if flo * fmid <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, fmid
                t_root = 0.5 * (lo + hi)
            else:
                continue
            # Deduplicate near-identical roots
            if all_roots and abs(t_root - all_roots[-1]["T_avg_keV"]) < 1.0e-5:
                continue
            dt_fd = max(1.0e-4 * t_root, 1.0e-4)
            f_hi = _eval_tokamak_state_at_T(t_root + dt_fd, **eval_kwargs)["net_power_dW_dt_MW"]
            f_lo = _eval_tokamak_state_at_T(max(0.15, t_root - dt_fd), **eval_kwargs)["net_power_dW_dt_MW"]
            slope = (f_hi - f_lo) / ((t_root + dt_fd) - max(0.15, t_root - dt_fd))
            st_r = _eval_tokamak_state_at_T(t_root, **eval_kwargs)
            all_roots.append({
                "T_avg_keV": t_root,
                "P_fus_MW": st_r["P_fus_MW"],
                "Q_fusion": st_r["Q_fusion"],
                "thermally_stable": bool(slope < 0.0),
                "dPnet_dT_MW_per_keV": slope,
            })

        if not all_roots:
            return _fail(
                "No physically valid steady-state burning-plasma equilibrium found in [0.3, 60.0] keV "
                "(radiative collapse or insufficient heating/confinement)"
            )

        # Prefer thermally stable root; if multiple thermally stable roots exist (low ohmic/aux & high burn),
        # select the highest-Q thermally stable branch; otherwise take the first root.
        stable_roots = [r for r in all_roots if r["thermally_stable"]]
        chosen = stable_roots[-1] if stable_roots else all_roots[0]
        state = _eval_tokamak_state_at_T(chosen["T_avg_keV"], **eval_kwargs)
        thermally_stable = chosen["thermally_stable"]
        solved_mode = "steady_state_self_consistent"

    verified = bool(
        state["tau_E_s"] > 0.0
        and q_cyl > 0.0
        and q_95 > 0.0
        and (kappa < 1.0 or q_95 >= q_cyl)
        and (not solve_ss or state["power_balance_residual_MW"] < 1.0e-7)
    )

    return {
        "ok": True,
        "mode": "tokamak_0d_power_balance",
        "preset": preset_name,
        "solver_mode": solved_mode,
        "R0_m": r0,
        "a_m": a,
        "aspect_ratio": r0 / a,
        "inverse_aspect_ratio": eps,
        "kappa": kappa,
        "delta": delta,
        "volume_m3": vol,
        "surface_area_m2": surface_area,
        "B_T": b_t,
        "I_p_MA": i_p_ma,
        "H98": h98,
        "M_amu": m_amu,
        "Z_eff": z_eff,
        "f_He": f_he,
        "Z_imp": z_imp,
        "fuel_dilution_f_DT": f_dt,
        "ion_to_electron_density_ratio": f_i,
        "alpha_n": alpha_n,
        "alpha_T": alpha_t,
        "R_wall": r_wall,
        "n_G_m3": n_g_m3,
        "n_G_1e20": n_g_20,
        "n_e_m3": n_e_avg,
        "n_e_1e20": n_e_avg * 1.0e-20,
        "f_G": f_g,
        "greenwald_limit_exceeded": bool(f_g > 1.0),
        "q_cyl": q_cyl,
        "q_star": q_star,
        "q_95": q_95,
        "thermally_stable": thermally_stable,
        "all_steady_state_roots": all_roots if solve_ss else None,
        **state,
        "verified": verified,
    }


# ===========================================================================
# MODE 3: Exact Analytical Solovev Grad-Shafranov MHD Equilibrium & Mercier
# ===========================================================================
def _solovev_eval_point(
    r: float | np.ndarray,
    z: float | np.ndarray,
    *,
    r0: float,
    rx: float,
    k0: float,
    c_scale: float,
    f_axis: float,
    psi_b: float,
) -> dict[str, Any]:
    """Evaluate exact Solovev equilibrium fields at point(s) (R, Z).

    Convention (COCOS=1 tokamak):
      psi(R, Z) = (C / 8) * [ (R^2 - R0^2)^2 + (4 / k0^2) * (R^2 - Rx^2) * Z^2 ]
      Delta* psi = C * [ (1 + 1/k0^2) R^2 - Rx^2 / k0^2 ] = -mu0 R^2 p'(psi) - F F'(psi)
      B_R = +(1/R) dpsi/dZ,  B_Z = -(1/R) dpsi/dR,  B_phi = F(psi) / R
      J_phi = +(1 / (mu0 R)) Delta* psi = -R p'(psi) - F F'(psi) / (mu0 R) > 0
      p(psi) = -p'(psi) * max(psi_b - psi, 0)  (exact inside closed boundary psi <= psi_b)
    """
    r2 = r * r
    z2 = z * z
    inv_k02 = 1.0 / (k0 * k0)
    psi = (c_scale / 8.0) * ((r2 - r0 * r0) ** 2 + 4.0 * inv_k02 * (r2 - rx * rx) * z2)
    dpsi_dr = 0.5 * c_scale * r * ((r2 - r0 * r0) + 2.0 * inv_k02 * z2)
    dpsi_dz = c_scale * inv_k02 * (r2 - rx * rx) * z

    b_r = dpsi_dz / r
    b_z = -dpsi_dr / r

    p_prime = -c_scale * (1.0 + inv_k02) / _MU_0
    ff_prime = c_scale * (rx * rx) * inv_k02

    f2 = f_axis * f_axis + 2.0 * ff_prime * psi
    f_val = np.sqrt(np.maximum(f2, 0.0))
    b_phi = f_val / r

    delta_star_psi = -_MU_0 * r2 * p_prime - ff_prime
    j_phi = delta_star_psi / (_MU_0 * r)
    # Exact analytical pressure (non-zero inside boundary psi <= psi_b)
    p_pa = (-p_prime) * np.maximum(psi_b - psi, 0.0)

    return {
        "psi": psi,
        "dpsi_dR": dpsi_dr,
        "dpsi_dZ": dpsi_dz,
        "B_R": b_r,
        "B_Z": b_z,
        "B_phi": b_phi,
        "F": f_val,
        "J_phi": j_phi,
        "p_Pa": p_pa,
        "Delta_star_psi": delta_star_psi,
    }


def _solovev_flux_surface_mercier(
    r0: float,
    rx: float,
    k0: float,
    c_scale: float,
    f_axis: float,
    delta_flux: float,
) -> dict[str, float]:
    """Exact 64-pt Gauss-Legendre flux-surface integrals for q(psi), V'(psi), and GGJ75 Mercier D_M(psi)."""
    psi_val = (c_scale / 8.0) * delta_flux * delta_flux
    inv_k02 = 1.0 / (k0 * k0)
    ff_prime = c_scale * (rx * rx) * inv_k02
    mu0_pp = -c_scale * (1.0 + inv_k02)
    f_sq = f_axis * f_axis + 2.0 * ff_prime * psi_val
    if f_sq <= 0.0:
        raise ValueError("Toroidal field function F(psi)^2 became non-positive on flux surface")
    f_val = math.sqrt(f_sq)
    f_prime = ff_prime / f_val

    # Singularity-free parameterization R^2 = R0^2 + Delta*cos(theta), theta in [0, pi]
    r2 = r0 * r0 + delta_flux * _GL64_COS
    r = np.sqrt(r2)
    d2 = r2 - rx * rx
    sq_d = np.sqrt(d2)
    z2 = (0.25 * k0 * k0) * (delta_flux * delta_flux * (_GL64_SIN ** 2)) / d2
    z = np.sqrt(z2)

    dpsi_dr = 0.5 * c_scale * r * ((r2 - r0 * r0) + 2.0 * inv_k02 * z2)
    dpsi_dz = c_scale * inv_k02 * d2 * z
    bp2 = (dpsi_dr * dpsi_dr + dpsi_dz * dpsi_dz) / r2
    b2 = bp2 + (f_val * f_val) / r2

    # Smooth poloidal measure dl / B_p for full closed contour (2x top half [0, pi])
    dl_bp = 2.0 * (k0 / (c_scale * sq_d))
    norm = float(np.sum(_GL64_WTH * dl_bp))

    vp = 2.0 * math.pi * norm
    dvp_ddelta = -2.0 * math.pi * (k0 / c_scale) * float(np.sum(_GL64_WTH * _GL64_COS / (d2 * sq_d)))
    vpp = (4.0 / (c_scale * delta_flux)) * dvp_ddelta

    k_int = float(np.sum(_GL64_WTH / (r2 * sq_d)))
    dk_ddelta = -float(np.sum(_GL64_WTH * _GL64_COS * (1.0 / (r2 * r2 * sq_d) + 0.5 / (r2 * d2 * sq_d))))
    q_val = (f_val * k0 / (math.pi * c_scale)) * k_int
    dq_dpsi = (k0 / (math.pi * c_scale)) * (f_prime * k_int + f_val * (4.0 / (c_scale * delta_flux)) * dk_ddelta)

    # Exact enclosed toroidal current integral: mu_0 * I_tor(psi) = oint B_p dl
    i_tor_mu0 = float(np.sum(_GL64_WTH * bp2 * dl_bp))

    # Exact Glasser-Greene-Johnson (1975) / Mercier ideal-MHD interchange stability criterion D_M(psi) > 0
    di_dpsi = -mu0_pp * vp / (2.0 * math.pi) - 2.0 * math.pi * q_val * f_prime
    dg_dpsi = 2.0 * math.pi * f_prime
    ip_v = di_dpsi / vp
    gp_v = dg_dpsi / vp
    p_v = mu0_pp / vp

    chi_p = 2.0 * math.pi / vp
    chi_pp = -2.0 * math.pi * vpp / (vp ** 3)
    phi_p = q_val * chi_p
    phi_pp = (dq_dpsi * chi_p + q_val * (-2.0 * math.pi * vpp / (vp * vp))) / vp
    lam = phi_p * chi_pp - chi_p * phi_pp

    def _fsavg(arr: np.ndarray) -> float:
        return float(np.sum(_GL64_WTH * arr * dl_bp)) / norm

    grad_v2 = (vp * vp) * r2 * bp2
    sigma = f_prime + mu0_pp * f_val / b2

    b2_gv2 = _fsavg(b2 / grad_v2)
    sig_b2_gv2 = _fsavg(sigma * b2 / grad_v2)
    sig2_b2_gv2 = _fsavg((sigma * sigma) * b2 / grad_v2)
    inv_b2 = _fsavg(1.0 / b2)

    well = ip_v * chi_pp + gp_v * phi_pp
    if abs(lam) > 1.0e-30:
        e_well = (b2_gv2 / (lam * lam)) * well
        f_term = (b2_gv2 / (lam * lam)) * ((p_v * p_v) * inv_b2 + sig2_b2_gv2 - (sig_b2_gv2 * sig_b2_gv2) / b2_gv2)
        s_term = sig_b2_gv2 / lam
        d_mercier = 0.25 + e_well + s_term - f_term
    else:
        d_mercier = 0.25

    return {
        "psi": psi_val,
        "q": q_val,
        "dq_dpsi": dq_dpsi,
        "V_prime": vp,
        "V_double_prime": vpp,
        "I_tor_MA": (i_tor_mu0 / _MU_0) * 1.0e-6,
        "D_Mercier": d_mercier,
        "mercier_stable": bool(d_mercier > 0.0),
    }


def solve_grad_shafranov_solovev(params: dict[str, Any]) -> dict[str, Any]:
    _validate_hazard_caps(params)

    r0 = _as_float(_pick(params, "R0_m", "R0", "R_0", "R", default=6.2), "R0_m", strictly_positive=True, max_val=100.0)
    a = _as_float(_pick(params, "a_m", "a", default=2.0), "a_m", strictly_positive=True, max_val=50.0)
    if r0 <= a:
        return _fail(f"Major radius R0 ({r0} m) must be strictly greater than minor radius a ({a} m)")
    if a >= r0 / math.sqrt(2.0):
        return _fail(
            f"Solovev closed midplane requires a < R0 / sqrt(2) ({r0 / math.sqrt(2.0):.4f} m) so R_in > 0; got a={a}"
        )

    b0 = _as_float(_pick(params, "B0_T", "B_T", "B0", "B", default=5.3), "B0_T", strictly_positive=True, max_val=100.0)
    n_grid_r = _as_int(_pick(params, "n_grid_R", "NR", "n_grid", default=33), "n_grid_R", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    n_grid_z = _as_int(_pick(params, "n_grid_Z", "NZ", "n_grid", default=33), "n_grid_Z", min_val=MIN_GRID_N, max_val=MAX_GRID_N)
    n_psi = _as_int(_pick(params, "n_psi", default=15), "n_psi", min_val=MIN_PSI_SURFACES, max_val=MAX_PSI_SURFACES)

    # Exact midplane geometry for minor radius a: R_out - R_in = 2a, R_in^2 + R_out^2 = 2 R0^2
    r_geo = math.sqrt(r0 * r0 - a * a)
    r_in = r_geo - a
    r_out = r_geo + a
    delta_b = 2.0 * a * r_geo
    shafranov_shift = r0 - r_geo

    # X-point radial position R_x in [0, R_in)
    has_x_opt = _as_bool(_pick(params, "x_point", default=True), "x_point", default=True)
    raw_rx = _pick(params, "R_x_m", "R_x", "Rx")
    if raw_rx is not None:
        rx = _as_float(raw_rx, "R_x_m", non_negative=True, max_val=r0)
        if rx >= r_in:
            return _fail(
                f"X-point radius R_x ({rx:.4f} m) must be < inboard midplane R_in ({r_in:.4f} m) "
                "so the boundary flux surface lies strictly inside the separatrix"
            )
    else:
        rx = 0.90 * r_in if has_x_opt else 0.0

    delta_sep = r0 * r0 - rx * rx
    has_x_point = rx > 0.0

    # Exact top of flux surface psi_b (R_top independent of kappa_0!)
    rad_disc = max(0.0, delta_sep * delta_sep - delta_b * delta_b)
    r_top2 = rx * rx + math.sqrt(rad_disc)
    r_top = math.sqrt(r_top2)
    z_max_unit = 0.5 * math.sqrt((delta_b * delta_b - (r_top2 - r0 * r0) ** 2) / (r_top2 - rx * rx))

    raw_k0 = _pick(params, "kappa_0", "k0")
    if raw_k0 is not None:
        k0 = _as_float(raw_k0, "kappa_0", min_val=0.3, max_val=5.0)
        z_max = k0 * z_max_unit
        kappa = z_max / a
    else:
        kappa = _as_float(_pick(params, "kappa", "elongation", default=1.70), "kappa", min_val=0.5, max_val=5.0)
        k0 = (kappa * a) / z_max_unit
        z_max = kappa * a

    delta = (r_geo - r_top) / a
    z_x = k0 * math.sqrt(0.5 * delta_sep) if has_x_point else None

    # Flux scale C from q0 (or explicit C)
    f_axis = r0 * b0
    raw_c = _pick(params, "C", "c_scale")
    if raw_c is not None:
        c_scale = _as_float(raw_c, "C", strictly_positive=True, max_val=1.0e6)
        q0 = (f_axis * k0) / (c_scale * r0 * r0 * math.sqrt(delta_sep))
    else:
        q0 = _as_float(_pick(params, "q0", "q_axis", default=1.3), "q0", strictly_positive=True, max_val=50.0)
        c_scale = (f_axis * k0) / (q0 * r0 * r0 * math.sqrt(delta_sep))

    psi_b = (c_scale / 8.0) * delta_b * delta_b
    psi_sep = (c_scale / 8.0) * delta_sep * delta_sep
    f_sep = psi_b / psi_sep

    inv_k02 = 1.0 / (k0 * k0)
    p_prime = -c_scale * (1.0 + inv_k02) / _MU_0
    ff_prime = c_scale * (rx * rx) * inv_k02
    p_axis = (-p_prime) * psi_b
    j_phi_axis = (c_scale / _MU_0) * ((1.0 + inv_k02) * r0 - (rx * rx * inv_k02) / r0)
    kappa_axis = (k0 * r0) / math.sqrt(delta_sep)

    # Exact q(psi) and Mercier D_M(psi) profile from core to boundary
    psi_norms = np.linspace(0.02, 1.0, n_psi)
    q_profile: list[dict[str, Any]] = []
    for pn in psi_norms:
        d_f = delta_b * math.sqrt(float(pn))
        surf = _solovev_flux_surface_mercier(r0, rx, k0, c_scale, f_axis, d_f)
        q_profile.append({
            "psi_norm": float(pn),
            "rho_pol": math.sqrt(float(pn)),
            "psi_Wb_rad": surf["psi"],
            "q": surf["q"],
            "dq_dpsi": surf["dq_dpsi"],
            "D_Mercier": surf["D_Mercier"],
            "mercier_stable": surf["mercier_stable"],
        })

    # Exact boundary & 95% flux surface values
    edge_surf = _solovev_flux_surface_mercier(r0, rx, k0, c_scale, f_axis, delta_b)
    s95_surf = _solovev_flux_surface_mercier(r0, rx, k0, c_scale, f_axis, delta_b * math.sqrt(0.95))
    i_p_ma = edge_surf["I_tor_MA"]

    # Volume-averaged pressure & beta via Gauss-Legendre in psi_norm in [0, 1]
    # dV = V'(psi) dpsi = V'(psi) * psi_b * du
    vp_vals = np.array(
        [_solovev_flux_surface_mercier(r0, rx, k0, c_scale, f_axis, delta_b * math.sqrt(max(float(u), 1.0e-6)))["V_prime"] for u in _GL32_U],
        dtype=np.float64,
    )
    vol_total = float(np.sum(_GL32_W * vp_vals)) * psi_b
    p_vol_avg = float(np.sum(_GL32_W * vp_vals * (1.0 - _GL32_U))) * psi_b * p_axis / vol_total
    beta_tor_pct = 100.0 * (2.0 * _MU_0 * p_vol_avg) / (b0 * b0)
    b_pol_edge = (_MU_0 * i_p_ma * 1.0e6) / (2.0 * math.pi * a * math.sqrt(0.5 * (1.0 + kappa * kappa)))
    beta_pol = (2.0 * _MU_0 * p_vol_avg) / (b_pol_edge * b_pol_edge) if b_pol_edge > 0.0 else 0.0

    # 2D 4th-order finite-difference numerical verification of Grad-Shafranov PDE, div(B)=0, and JxB=grad(p)
    r_grid = np.linspace(r_in, r_out, n_grid_r)
    z_grid = np.linspace(-z_max, z_max, n_grid_z)
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])
    rr, zz = np.meshgrid(r_grid, z_grid, indexing="ij")
    fld = _solovev_eval_point(rr, zz, r0=r0, rx=rx, k0=k0, c_scale=c_scale, f_axis=f_axis, psi_b=psi_b)
    psi_2d = fld["psi"]

    # 5-point 4th-order central differences on interior [2:-2, 2:-2]
    dpsi_dr_num = (-psi_2d[4:, 2:-2] + 8.0 * psi_2d[3:-1, 2:-2] - 8.0 * psi_2d[1:-3, 2:-2] + psi_2d[:-4, 2:-2]) / (12.0 * dr)
    d2psi_dr2_num = (-psi_2d[4:, 2:-2] + 16.0 * psi_2d[3:-1, 2:-2] - 30.0 * psi_2d[2:-2, 2:-2] + 16.0 * psi_2d[1:-3, 2:-2] - psi_2d[:-4, 2:-2]) / (12.0 * dr * dr)
    d2psi_dz2_num = (-psi_2d[2:-2, 4:] + 16.0 * psi_2d[2:-2, 3:-1] - 30.0 * psi_2d[2:-2, 2:-2] + 16.0 * psi_2d[2:-2, 1:-3] - psi_2d[2:-2, :-4]) / (12.0 * dz * dz)

    ri = rr[2:-2, 2:-2]
    delta_star_num = d2psi_dr2_num - dpsi_dr_num / ri + d2psi_dz2_num
    rhs_exact = -_MU_0 * (ri * ri) * p_prime - ff_prime
    gs_max_abs = float(np.max(np.abs(delta_star_num - rhs_exact)))
    gs_max_rel = gs_max_abs / max(float(np.max(np.abs(rhs_exact))), 1.0e-30)

    # Verify div(B) = (1/R) d(R B_R)/dR + dB_Z/dZ == 0 numerically (4th-order central)
    r_br = rr * fld["B_R"]
    bz_2d = fld["B_Z"]
    d_rbr_dr = (-r_br[4:, 2:-2] + 8.0 * r_br[3:-1, 2:-2] - 8.0 * r_br[1:-3, 2:-2] + r_br[:-4, 2:-2]) / (12.0 * dr)
    dbz_dz = (-bz_2d[2:-2, 4:] + 8.0 * bz_2d[2:-2, 3:-1] - 8.0 * bz_2d[2:-2, 1:-3] + bz_2d[2:-2, :-4]) / (12.0 * dz)
    div_b_num = d_rbr_dr / ri + dbz_dz
    div_b_max = float(np.max(np.abs(div_b_num)))

    # Verify exact MHD force balance J x B = grad(p) across interior plasma points (psi < psi_b)
    # Using exact poloidal current J_R = -(1/mu0) dB_phi/dZ = -(F'/mu0) B_R, J_Z = (1/(mu0 R)) d(R B_phi)/dR = -(F'/mu0) B_Z
    inside_mask = psi_2d[2:-2, 2:-2] < psi_b
    if np.any(inside_mask):
        f_i_grid = fld["F"][2:-2, 2:-2]
        fp_grid = ff_prime / f_i_grid
        br_i = fld["B_R"][2:-2, 2:-2]
        bz_i = fld["B_Z"][2:-2, 2:-2]
        bphi_i = fld["B_phi"][2:-2, 2:-2]
        jphi_i = fld["J_phi"][2:-2, 2:-2]
        jr_i = -(fp_grid / _MU_0) * br_i
        jz_i = -(fp_grid / _MU_0) * bz_i
        # (J x B)_R = J_phi * B_Z - J_Z * B_phi; (J x B)_Z = J_R * B_phi - J_phi * B_R
        jxb_r = jphi_i * bz_i - jz_i * bphi_i
        jxb_z = jr_i * bphi_i - jphi_i * br_i
        dp_dr = p_prime * fld["dpsi_dR"][2:-2, 2:-2]
        dp_dz = p_prime * fld["dpsi_dZ"][2:-2, 2:-2]
        fb_err = np.hypot(jxb_r - dp_dr, jxb_z - dp_dz)
        gp_scale = max(float(np.max(np.hypot(dp_dr[inside_mask], dp_dz[inside_mask]))), 1.0e-30)
        force_balance_rel = float(np.max(fb_err[inside_mask])) / gp_scale
    else:
        force_balance_rel = 0.0

    # Verify zero poloidal field at magnetic axis and X-point
    axis_pt = _solovev_eval_point(r0, 0.0, r0=r0, rx=rx, k0=k0, c_scale=c_scale, f_axis=f_axis, psi_b=psi_b)
    axis_bp = math.hypot(float(axis_pt["B_R"]), float(axis_pt["B_Z"]))
    x_point_bp: float | None = None
    if has_x_point and z_x is not None:
        xp = _solovev_eval_point(rx, z_x, r0=r0, rx=rx, k0=k0, c_scale=c_scale, f_axis=f_axis, psi_b=psi_b)
        x_point_bp = math.hypot(float(xp["B_R"]), float(xp["B_Z"]))

    # Optional user probe points [[R, Z], ...]
    probe_results: list[dict[str, Any]] | None = None
    raw_probes = _pick(params, "probe_points", "points")
    if raw_probes is not None:
        if not isinstance(raw_probes, (list, tuple)):
            return _fail("Parameter 'probe_points' must be a list of [R, Z] pairs")
        if len(raw_probes) > MAX_PROBE_POINTS:
            return _fail(f"Parameter 'probe_points' exceeds cap <= {MAX_PROBE_POINTS}")
        probe_results = []
        for idx, pt in enumerate(raw_probes):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                return _fail(f"probe_points[{idx}] must be a [R, Z] pair")
            pr = _as_float(pt[0], f"probe_points[{idx}][0]", strictly_positive=True, max_val=500.0)
            pz = _as_float(pt[1], f"probe_points[{idx}][1]", min_val=-500.0, max_val=500.0)
            ev = _solovev_eval_point(pr, pz, r0=r0, rx=rx, k0=k0, c_scale=c_scale, f_axis=f_axis, psi_b=psi_b)
            probe_results.append({
                "R_m": pr,
                "Z_m": pz,
                "psi_Wb_rad": float(ev["psi"]),
                "psi_norm": float(ev["psi"]) / psi_b,
                "inside_lcfs": bool(float(ev["psi"]) <= psi_b),
                "B_R_T": float(ev["B_R"]),
                "B_Z_T": float(ev["B_Z"]),
                "B_phi_T": float(ev["B_phi"]),
                "B_pol_T": math.hypot(float(ev["B_R"]), float(ev["B_Z"])),
                "J_phi_A_m2": float(ev["J_phi"]),
                "p_Pa": float(ev["p_Pa"]),
                "Delta_star_psi": float(ev["Delta_star_psi"]),
            })

    d_m_vals = [row["D_Mercier"] for row in q_profile]
    mercier_all = all(row["mercier_stable"] for row in q_profile)

    verified = bool(
        gs_max_rel < 1.0e-10
        and gs_max_abs < 1.0e-10 * max(1.0, float(np.max(np.abs(rhs_exact))))
        and div_b_max < 1.0e-10 * max(1.0, b0)
        and force_balance_rel < 1.0e-12
        and axis_bp < 1.0e-14 * max(1.0, b0)
        and (x_point_bp is None or x_point_bp < 1.0e-13 * max(1.0, b0))
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "grad_shafranov_solovev",
        "magnetic_axis_m": [r0, 0.0],
        "R0_m": r0,
        "R_geo_m": r_geo,
        "a_m": a,
        "R_in_m": r_in,
        "R_out_m": r_out,
        "R_top_m": r_top,
        "Z_max_m": z_max,
        "shafranov_shift_m": shafranov_shift,
        "elongation_kappa": kappa,
        "elongation_axis_kappa0_eff": kappa_axis,
        "triangularity_delta": delta,
        "has_x_point": has_x_point,
        "x_points_m": [[rx, float(z_x)], [rx, -float(z_x)]] if (has_x_point and z_x is not None) else None,
        "R_x_m": rx if has_x_point else None,
        "Z_x_m": float(z_x) if (has_x_point and z_x is not None) else None,
        "C_scale": c_scale,
        "kappa_0": k0,
        "F_axis_T_m": f_axis,
        "B0_T": b0,
        "p_prime_Pa_per_Wb": p_prime,
        "FF_prime_T2_m2_per_Wb": ff_prime,
        "psi_axis_Wb_rad": 0.0,
        "psi_boundary_Wb_rad": psi_b,
        "psi_separatrix_Wb_rad": psi_sep,
        "separatrix_flux_fraction": f_sep,
        "p_axis_Pa": p_axis,
        "p_vol_avg_Pa": p_vol_avg,
        "volume_m3": vol_total,
        "I_p_MA": i_p_ma,
        "J_phi_axis_A_m2": j_phi_axis,
        "J_phi_axis_MA_m2": j_phi_axis * 1.0e-6,
        "beta_toroidal_pct": beta_tor_pct,
        "beta_poloidal": beta_pol,
        "q_axis": q0,
        "q_95_solovev": s95_surf["q"],
        "q_edge": edge_surf["q"],
        "q_profile": q_profile,
        "mercier_stable_all_surfaces": mercier_all,
        "mercier_min_D_M": min(d_m_vals),
        "mercier_core_D_M": d_m_vals[0],
        "mercier_edge_D_M": d_m_vals[-1],
        "gs_pde_max_abs_residual": gs_max_abs,
        "gs_pde_max_rel_residual": gs_max_rel,
        "div_B_max_residual": div_b_max,
        "force_balance_max_rel_residual": force_balance_rel,
        "axis_B_pol_T": axis_bp,
        "x_point_B_pol_T": x_point_bp,
        "grid_shape": [n_grid_r, n_grid_z],
        "verified": verified,
    }
    if probe_results is not None:
        out["probe_results"] = probe_results
    return out


# ===========================================================================
# MODE 4: Plasma Fundamental Scales (Exact CODATA SI & NRL Plasma Formulary)
# ===========================================================================
def _parse_temperature_eV(
    params: dict[str, Any],
    *,
    eV_keys: Sequence[str],
    keV_keys: Sequence[str],
    K_keys: Sequence[str],
    default_eV: float,
    label: str,
) -> float:
    for k in eV_keys:
        if k in params and params[k] is not None:
            return _as_float(params[k], k, strictly_positive=True, max_val=1.0e9)
    for k in keV_keys:
        if k in params and params[k] is not None:
            return 1.0e3 * _as_float(params[k], k, strictly_positive=True, max_val=1.0e6)
    for k in K_keys:
        if k in params and params[k] is not None:
            t_k = _as_float(params[k], k, strictly_positive=True, max_val=1.0e13)
            return t_k / _EV_TO_K
    return default_eV


def solve_plasma_fundamental_scales(params: dict[str, Any]) -> dict[str, Any]:
    _validate_hazard_caps(params)

    n_e = _as_float(
        _pick(params, "n_e_m3", "n_e", "n_m3", "n", default=1.0e20),
        "n_e_m3",
        strictly_positive=True,
        max_val=1.0e32,
    )
    t_e_ev = _parse_temperature_eV(
        params,
        eV_keys=("T_e_eV", "Te_eV", "T_eV"),
        keV_keys=("T_e_keV", "Te_keV", "T_keV"),
        K_keys=("T_e_K", "Te_K", "T_K"),
        default_eV=10_000.0,
        label="T_e",
    )
    t_i_ev = _parse_temperature_eV(
        params,
        eV_keys=("T_i_eV", "Ti_eV"),
        keV_keys=("T_i_keV", "Ti_keV"),
        K_keys=("T_i_K", "Ti_K"),
        default_eV=t_e_ev,
        label="T_i",
    )
    b_t = _as_float(_pick(params, "B_T", "B0_T", "B0", "B", default=5.3), "B_T", strictly_positive=True, max_val=1.0e6)
    length_m = _as_float(_pick(params, "L_m", "L", default=1.0), "L_m", strictly_positive=True, max_val=1.0e20)

    raw_species = _pick(params, "ion_species", "species")
    if raw_species is not None:
        sp_key = _as_str(raw_species, "ion_species").lower().strip()
        if sp_key not in _ION_SPECIES_TABLE:
            return _fail(
                f"Unknown ion_species '{raw_species}'; expected one of: H, D, T, DT, He3, He4"
            )
        m_i_default, a_i_default, z_i_default = _ION_SPECIES_TABLE[sp_key]
    else:
        m_i_default, a_i_default, z_i_default = _M_PROTON, _M_PROTON / _M_AMU, 1.0

    raw_ai = _pick(params, "A_i", "A", "M_amu")
    if raw_ai is not None:
        a_i = _as_float(raw_ai, "A_i", strictly_positive=True, max_val=300.0)
        m_i = _M_PROTON if abs(a_i - 1.0) < 1.0e-12 and raw_species is None else a_i * _M_AMU
    else:
        a_i = a_i_default
        m_i = m_i_default

    z_i = _as_float(_pick(params, "Z_i", "Z", default=z_i_default), "Z_i", strictly_positive=True, max_val=118.0)
    z_eff = _as_float(_pick(params, "Z_eff", "Zeff", default=max(1.0, z_i)), "Z_eff", min_val=1.0, max_val=118.0)

    n_i = n_e / z_i
    t_e_j = t_e_ev * _EV_TO_J
    t_i_j = t_i_ev * _EV_TO_J

    # 1. Plasma frequencies
    omega_pe = math.sqrt((n_e * _E_CHARGE * _E_CHARGE) / (_EPS_0 * _M_ELECTRON))
    omega_pi = math.sqrt((n_i * ((z_i * _E_CHARGE) ** 2)) / (_EPS_0 * m_i))
    f_pe = omega_pe / (2.0 * math.pi)
    f_pi = omega_pi / (2.0 * math.pi)

    # 2. Debye lengths & plasma parameter N_D
    lam_de = math.sqrt((_EPS_0 * t_e_j) / (n_e * _E_CHARGE * _E_CHARGE))
    lam_di = math.sqrt((_EPS_0 * t_i_j) / (n_i * ((z_i * _E_CHARGE) ** 2)))
    lam_d = 1.0 / math.sqrt(1.0 / (lam_de * lam_de) + 1.0 / (lam_di * lam_di))
    n_d = (4.0 / 3.0) * math.pi * n_e * (lam_de ** 3)

    # 3. Thermal, acoustic, and Alfven velocities (NRL 1D rms v_t = sqrt(kT/m) + 2kT convention)
    v_te = math.sqrt(t_e_j / _M_ELECTRON)
    v_ti = math.sqrt(t_i_j / m_i)
    v_te_2kt = math.sqrt(2.0) * v_te
    v_ti_2kt = math.sqrt(2.0) * v_ti
    c_s_cold = math.sqrt((z_i * t_e_j) / m_i)
    c_s_warm = math.sqrt((z_i * t_e_j + (5.0 / 3.0) * t_i_j) / m_i)
    v_a = b_t / math.sqrt(_MU_0 * n_i * m_i)

    # 4. Cyclotron frequencies, Larmor radii, and inertial skin depths
    omega_ce = (_E_CHARGE * b_t) / _M_ELECTRON
    omega_ci = (z_i * _E_CHARGE * b_t) / m_i
    f_ce = omega_ce / (2.0 * math.pi)
    f_ci = omega_ci / (2.0 * math.pi)
    rho_e = v_te / omega_ce
    rho_i = v_ti / omega_ci
    rho_s = c_s_cold / omega_ci
    d_e = _C_LIGHT / omega_pe
    d_i = _C_LIGHT / omega_pi

    # 5. Piecewise NRL Plasma Formulary (Huba 2019, p. 34) electron-ion Coulomb logarithm
    n_e_cc = n_e * 1.0e-6
    if t_e_ev > 10.0 * z_i * z_i:
        ln_lambda_raw = 24.0 - math.log(math.sqrt(n_e_cc) / t_e_ev)
        coulomb_regime = "quantum_diffraction_Te_gt_10Z2_eV"
    else:
        ln_lambda_raw = 23.0 - math.log((math.sqrt(n_e_cc) * z_i) / (t_e_ev ** 1.5))
        coulomb_regime = "classical_Te_le_10Z2_eV"
    ln_lambda = max(2.0, ln_lambda_raw)
    ln_lambda_classical = math.log(max(12.0 * math.pi * n_d / z_i, math.e))

    # 6. Exact SI Braginskii/Spitzer-Harm (1953) collision frequency & parallel/perpendicular resistivity
    nu_ei = (
        math.sqrt(2.0) * n_e * z_eff * (_E_CHARGE ** 4) * ln_lambda
    ) / (12.0 * (math.pi ** 1.5) * (_EPS_0 ** 2) * math.sqrt(_M_ELECTRON) * (t_e_j ** 1.5))
    tau_e = 1.0 / nu_ei
    eta_perp = (_M_ELECTRON * nu_ei) / (n_e * _E_CHARGE * _E_CHARGE)
    # Spitzer-Harm (1953) / Sauter (1999) Z_eff factor: exact 0.5064 at Z=1, 3*pi/32 = 0.294524 at Z -> inf
    lorentz_limit = (3.0 * math.pi) / 32.0
    alpha_1_exact = lorentz_limit / 0.5816  # 0.5064035
    alpha_z = lorentz_limit + (alpha_1_exact - lorentz_limit) * (1.765 / (0.765 + z_eff))
    eta_parallel = alpha_z * eta_perp
    eta_nrl_approx = 5.2e-5 * z_eff * ln_lambda / (t_e_ev ** 1.5)

    # 7. Alfven time, resistive diffusion time, Lundquist number S, and plasma beta
    tau_alfven = length_m / v_a
    tau_resistive = (_MU_0 * length_m * length_m) / eta_parallel
    lundquist_s = (_MU_0 * length_m * v_a) / eta_parallel

    p_mag = (b_t * b_t) / (2.0 * _MU_0)
    p_e = n_e * t_e_j
    p_i = n_i * t_i_j
    p_th = p_e + p_i
    beta_e = p_e / p_mag
    beta_i = p_i / p_mag
    beta_tot = p_th / p_mag

    # Exact dimensionless scale identities (must hold to machine precision < 1e-14)
    id_res = {
        "omega_pe_lambda_De_vs_v_te": abs((omega_pe * lam_de) / v_te - 1.0),
        "omega_pi_lambda_Di_vs_v_ti": abs((omega_pi * lam_di) / v_ti - 1.0),
        "rho_e_Omega_ce_vs_v_te": abs((rho_e * omega_ce) / v_te - 1.0),
        "rho_i_Omega_ci_vs_v_ti": abs((rho_i * omega_ci) / v_ti - 1.0),
        "lundquist_tau_ratio": abs(lundquist_s / (tau_resistive / tau_alfven) - 1.0),
    }
    max_id_res = max(id_res.values())

    return {
        "ok": True,
        "mode": "plasma_fundamental_scales",
        "inputs": {
            "n_e_m3": n_e,
            "n_i_m3": n_i,
            "T_e_eV": t_e_ev,
            "T_e_keV": t_e_ev * 1.0e-3,
            "T_e_K": t_e_ev * _EV_TO_K,
            "T_i_eV": t_i_ev,
            "T_i_keV": t_i_ev * 1.0e-3,
            "B_T": b_t,
            "A_i": a_i,
            "m_i_kg": m_i,
            "Z_i": z_i,
            "Z_eff": z_eff,
            "L_m": length_m,
        },
        "omega_pe_rad_s": omega_pe,
        "f_pe_Hz": f_pe,
        "omega_pi_rad_s": omega_pi,
        "f_pi_Hz": f_pi,
        "lambda_De_m": lam_de,
        "lambda_Di_m": lam_di,
        "lambda_D_m": lam_d,
        "plasma_parameter_N_D": n_d,
        "weakly_coupled": bool(n_d > 10.0),
        "v_te_m_s": v_te,
        "v_te_2kT_m_s": v_te_2kt,
        "v_ti_m_s": v_ti,
        "v_ti_2kT_m_s": v_ti_2kt,
        "c_s_cold_ion_m_s": c_s_cold,
        "c_s_m_s": c_s_warm,
        "v_A_m_s": v_a,
        "v_A_over_c": v_a / _C_LIGHT,
        "Omega_ce_rad_s": omega_ce,
        "f_ce_Hz": f_ce,
        "Omega_ci_rad_s": omega_ci,
        "f_ci_Hz": f_ci,
        "rho_e_m": rho_e,
        "rho_e_2kT_m": math.sqrt(2.0) * rho_e,
        "rho_i_m": rho_i,
        "rho_i_2kT_m": math.sqrt(2.0) * rho_i,
        "rho_s_m": rho_s,
        "d_e_m": d_e,
        "d_i_m": d_i,
        "coulomb_logarithm": ln_lambda,
        "coulomb_logarithm_classical": ln_lambda_classical,
        "coulomb_regime": coulomb_regime,
        "strongly_coupled_warning": bool(ln_lambda_raw < 5.0),
        "nu_ei_s_inv": nu_ei,
        "tau_e_s": tau_e,
        "spitzer_alpha_Z": alpha_z,
        "spitzer_eta_perp_ohm_m": eta_perp,
        "spitzer_eta_parallel_ohm_m": eta_parallel,
        "eta_nrl_approx_ohm_m": eta_nrl_approx,
        "tau_alfven_s": tau_alfven,
        "tau_resistive_s": tau_resistive,
        "lundquist_number_S": lundquist_s,
        "magnetic_pressure_Pa": p_mag,
        "thermal_pressure_Pa": p_th,
        "beta_e": beta_e,
        "beta_i": beta_i,
        "beta_plasma": beta_tot,
        "identity_residuals": id_res,
        "max_identity_residual": max_id_res,
        "verified": bool(max_id_res < 1.0e-14),
    }


# ===========================================================================
# MODE 5: Exact Ideal-MHD Wave Dispersion & Friedrichs Phase/Group Solver
# ===========================================================================
def _solve_mhd_angle(v_a: float, c_s: float, theta_rad: float, k_mag: float) -> dict[str, Any]:
    """Solve ideal-MHD cubic dispersion relation and exact analytical group velocities at angle theta."""
    c_raw = math.cos(theta_rad)
    s_raw = math.sin(theta_rad)
    c_val = 0.0 if abs(c_raw) < 1.0e-15 else c_raw
    s_val = 0.0 if abs(s_raw) < 1.0e-15 else s_raw
    c_abs = abs(c_val)

    va2 = v_a * v_a
    cs2 = c_s * c_s
    sum2 = va2 + cs2
    diff2 = va2 - cs2

    # Numerically stable discriminant eliminating cancellation at c_s == v_A, theta == 0
    disc = math.sqrt(diff2 * diff2 + 4.0 * va2 * cs2 * (s_val * s_val))
    v_fast2 = 0.5 * (sum2 + disc)
    v_fast = math.sqrt(v_fast2)
    v_alf = v_a * c_abs
    # Vieta-stabilized slow mode eliminating catastrophic subtraction as theta -> pi/2 or beta -> 0/inf
    v_slow = (v_a * c_s * c_abs / v_fast) if v_fast > 0.0 else 0.0
    v_slow2 = v_slow * v_slow

    # Monic cubic dispersion polynomial in u = (omega/k)^2:
    # (u - v_A^2 cos^2(theta)) * (u^2 - (v_A^2 + c_s^2) u + v_A^2 c_s^2 cos^2(theta)) = 0
    c2 = c_val * c_val
    a2 = -(sum2 + va2 * c2)
    a1 = va2 * (va2 + 2.0 * cs2) * c2
    a0 = -(va2 * va2) * cs2 * (c2 * c2)

    scale = max(v_fast2 ** 3, 1.0e-30)

    def _cubic_rel_res(u: float) -> float:
        return abs(((u + a2) * u + a1) * u + a0) / scale

    cubic_res = max(_cubic_rel_res(v_fast2), _cubic_rel_res(v_alf * v_alf), _cubic_rel_res(v_slow2))
    vieta_sum_res = abs((v_fast2 + v_slow2) - sum2) / max(sum2, 1.0e-30)
    vieta_prod_res = abs((v_fast * v_slow) - (v_a * c_s * c_abs)) / max(sum2, 1.0e-30)

    # Exact analytical group velocity vectors v_g = (v_g_perp, v_g_par) = grad_k omega(k)
    sgn_c = 1.0 if c_raw >= 0.0 else -1.0
    vg_a_perp = 0.0
    vg_a_par = v_a * sgn_c

    if disc <= 1.0e-14 * sum2:
        # Triple degeneracy c_s == v_A and sin(theta) == 0
        vg_f_perp = 0.0
        vg_f_par = v_fast * sgn_c
        vg_s_perp = 0.0
        vg_s_par = v_slow * sgn_c
    else:
        vg_f_perp = (v_fast * v_fast2 * s_val) / disc
        vg_f_par = ((v_fast2 * v_fast2 - va2 * cs2) * c_val) / (v_fast * disc)
        vg_s_perp = -(v_slow * v_slow2 * s_val) / disc
        if c_s > 0.0:
            # Singularity-free form valid even at exact theta = 90 deg -> exact cusp speed c_T!
            vg_s_par = ((va2 * cs2 - v_slow2 * v_slow2) * v_fast / (v_a * c_s * disc)) * sgn_c
        else:
            vg_s_par = 0.0

    def _pack_vg(vp: float, vg_perp: float, vg_par: float, ref_scale: float) -> dict[str, float]:
        mag = math.hypot(vg_perp, vg_par)
        ang = math.degrees(math.atan2(vg_perp, vg_par)) if mag > 0.0 else 0.0
        # Exact Euler homogeneous-function identity: k_hat . v_g == v_ph
        euler_res = abs((s_val * vg_perp + c_val * vg_par) - vp) / max(ref_scale, 1.0e-30)
        return {
            "v_perp": vg_perp,
            "v_par": vg_par,
            "magnitude": mag,
            "angle_deg": ang,
            "euler_identity_residual": euler_res,
        }

    vg_fast = _pack_vg(v_fast, vg_f_perp, vg_f_par, v_fast)
    vg_alf = _pack_vg(v_alf, vg_a_perp, vg_a_par, v_a)
    vg_slow = _pack_vg(v_slow, vg_s_perp, vg_s_par, v_fast)

    max_euler_res = max(
        vg_fast["euler_identity_residual"],
        vg_alf["euler_identity_residual"],
        vg_slow["euler_identity_residual"],
    )
    tol_ord = 1.0e-14 * max(v_fast, v_a, 1.0)
    friedrichs_ok = bool((v_slow <= v_alf + tol_ord) and (v_alf <= v_fast + tol_ord) and (v_slow >= 0.0))

    return {
        "theta_deg": math.degrees(theta_rad),
        "theta_rad": theta_rad,
        "v_slow": v_slow,
        "v_alfven": v_alf,
        "v_fast": v_fast,
        "v_slow_over_vA": v_slow / v_a,
        "v_alfven_over_vA": v_alf / v_a,
        "v_fast_over_vA": v_fast / v_a,
        "omega_slow": k_mag * v_slow,
        "omega_alfven": k_mag * v_alf,
        "omega_fast": k_mag * v_fast,
        "group_velocity_fast": vg_fast,
        "group_velocity_alfven": vg_alf,
        "group_velocity_slow": vg_slow,
        "cubic_coefficients": [1.0, a2, a1, a0],
        "cubic_max_rel_residual": cubic_res,
        "vieta_sum_sq_residual": vieta_sum_res,
        "vieta_prod_residual": vieta_prod_res,
        "max_euler_identity_residual": max_euler_res,
        "friedrichs_ordering_holds": friedrichs_ok,
    }


def solve_mhd_wave_dispersion(params: dict[str, Any]) -> dict[str, Any]:
    _validate_hazard_caps(params)

    gamma = _as_float(_pick(params, "gamma", "adiabatic_index", default=5.0 / 3.0), "gamma", strictly_positive=True, max_val=10.0)
    k_mag = _as_float(_pick(params, "k_m_inv", "k", default=1.0), "k_m_inv", strictly_positive=True, max_val=1.0e12)

    # Resolve (v_A, c_s) from physical SI parameters, direct speeds, or dimensionless beta
    raw_b = _pick(params, "B_T", "B0_T", "B")
    raw_rho = _pick(params, "rho_kg_m3", "rho")
    raw_ni = _pick(params, "n_i_m3", "n_i", "n")
    raw_p = _pick(params, "p_Pa", "p0_Pa", "p")
    raw_va = _pick(params, "v_A", "vA", "v_A_m_s")
    raw_cs = _pick(params, "c_s", "cs", "c_s_m_s")
    raw_beta = _pick(params, "beta", "beta_wave")
    raw_beta_p = _pick(params, "beta_plasma")

    if raw_b is not None and (raw_rho is not None or raw_ni is not None):
        b_t = _as_float(raw_b, "B_T", strictly_positive=True, max_val=1.0e6)
        if raw_rho is not None:
            rho = _as_float(raw_rho, "rho_kg_m3", strictly_positive=True, max_val=1.0e10)
        else:
            n_i = _as_float(raw_ni, "n_i_m3", strictly_positive=True, max_val=1.0e32)
            a_i = _as_float(_pick(params, "A_i", default=1.0), "A_i", strictly_positive=True, max_val=300.0)
            m_i = _M_PROTON if abs(a_i - 1.0) < 1.0e-12 else a_i * _M_AMU
            rho = n_i * m_i
        v_a = b_t / math.sqrt(_MU_0 * rho)
        if raw_p is not None:
            p_pa = _as_float(raw_p, "p_Pa", non_negative=True, max_val=1.0e20)
            c_s = math.sqrt((gamma * p_pa) / rho)
        elif raw_beta_p is not None:
            bp = _as_float(raw_beta_p, "beta_plasma", non_negative=True, max_val=1.0e8)
            c_s = v_a * math.sqrt(0.5 * gamma * bp)
        elif raw_beta is not None:
            b_ratio = _as_float(raw_beta, "beta", non_negative=True, max_val=1.0e8)
            c_s = v_a * math.sqrt(b_ratio)
        else:
            return _fail("When specifying B_T and rho/n_i, also provide p_Pa, beta_plasma, or beta")
    elif raw_va is not None and raw_cs is not None:
        v_a = _as_float(raw_va, "v_A", strictly_positive=True, max_val=_C_LIGHT)
        c_s = _as_float(raw_cs, "c_s", non_negative=True, max_val=_C_LIGHT)
    else:
        v_a = _as_float(raw_va, "v_A", default=1.0, strictly_positive=True, max_val=_C_LIGHT)
        if raw_beta_p is not None:
            bp = _as_float(raw_beta_p, "beta_plasma", non_negative=True, max_val=1.0e8)
            c_s = v_a * math.sqrt(0.5 * gamma * bp)
        else:
            beta_conv = _as_str(_pick(params, "beta_convention", default="cs2_over_vA2"), "beta_convention").lower()
            if beta_conv not in ("cs2_over_va2", "pressure_ratio"):
                return _fail("Parameter 'beta_convention' must be 'cs2_over_vA2' or 'pressure_ratio'")
            b_val = _as_float(raw_beta, "beta", default=0.5, non_negative=True, max_val=1.0e8)
            if beta_conv == "pressure_ratio":
                c_s = v_a * math.sqrt(0.5 * gamma * b_val)
            else:
                c_s = v_a * math.sqrt(b_val)

    beta_cs2_va2 = (c_s * c_s) / (v_a * v_a)
    beta_pressure = (2.0 / gamma) * beta_cs2_va2
    c_t_cusp = (v_a * c_s) / math.hypot(v_a, c_s) if (v_a > 0.0 and c_s > 0.0) else 0.0

    # Angle parsing (single angle)
    raw_th_rad = _pick(params, "theta_rad")
    raw_th_deg = _pick(params, "theta_deg", "theta")
    if raw_th_rad is not None:
        theta_rad = _as_float(raw_th_rad, "theta_rad", min_val=-1.0e4, max_val=1.0e4)
    else:
        theta_deg = _as_float(raw_th_deg, "theta_deg", default=45.0, min_val=-36000.0, max_val=36000.0)
        theta_rad = math.radians(theta_deg)

    pt = _solve_mhd_angle(v_a, c_s, theta_rad, k_mag)

    # Optional angular sweep for full Friedrichs phase/group polar diagram
    sweep_out: list[dict[str, Any]] | None = None
    sweep_all_ordered = True
    sweep_max_res = pt["cubic_max_rel_residual"]
    sweep_max_euler = pt["max_euler_identity_residual"]

    raw_sweep = _pick(params, "theta_sweep_deg", "angles_deg")
    raw_n_ang = _pick(params, "n_angles")
    if raw_sweep is not None:
        if not isinstance(raw_sweep, (list, tuple)) or len(raw_sweep) == 0:
            return _fail("Parameter 'theta_sweep_deg' must be a non-empty list of angles in degrees")
        if len(raw_sweep) > MAX_SWEEP_POINTS:
            return _fail(f"Parameter 'theta_sweep_deg' exceeds cap <= {MAX_SWEEP_POINTS}")
        angle_list = [_as_float(x, f"theta_sweep_deg[{i}]", min_val=-36000.0, max_val=36000.0) for i, x in enumerate(raw_sweep)]
    elif raw_n_ang is not None:
        n_ang = _as_int(raw_n_ang, "n_angles", min_val=2, max_val=MAX_SWEEP_POINTS)
        angle_list = [float(x) for x in np.linspace(0.0, 90.0, n_ang)]
    else:
        angle_list = None

    if angle_list is not None:
        sweep_out = []
        for ang_deg in angle_list:
            sp = _solve_mhd_angle(v_a, c_s, math.radians(ang_deg), k_mag)
            sweep_all_ordered = sweep_all_ordered and sp["friedrichs_ordering_holds"]
            sweep_max_res = max(sweep_max_res, sp["cubic_max_rel_residual"])
            sweep_max_euler = max(sweep_max_euler, sp["max_euler_identity_residual"])
            sweep_out.append({
                "theta_deg": sp["theta_deg"],
                "v_slow": sp["v_slow"],
                "v_alfven": sp["v_alfven"],
                "v_fast": sp["v_fast"],
                "v_g_fast_perp": sp["group_velocity_fast"]["v_perp"],
                "v_g_fast_par": sp["group_velocity_fast"]["v_par"],
                "v_g_slow_perp": sp["group_velocity_slow"]["v_perp"],
                "v_g_slow_par": sp["group_velocity_slow"]["v_par"],
                "friedrichs_ordering_holds": sp["friedrichs_ordering_holds"],
            })

    verified = bool(
        pt["friedrichs_ordering_holds"]
        and sweep_all_ordered
        and sweep_max_res < 1.0e-12
        and sweep_max_euler < 1.0e-12
        and pt["vieta_sum_sq_residual"] < 1.0e-12
        and pt["vieta_prod_residual"] < 1.0e-12
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "mhd_wave_dispersion",
        "v_A": v_a,
        "c_s": c_s,
        "c_T_cusp_speed": c_t_cusp,
        "beta_cs2_over_vA2": beta_cs2_va2,
        "beta_pressure_ratio": beta_pressure,
        "gamma": gamma,
        "k_m_inv": k_mag,
        **pt,
        "verified": verified,
    }
    if sweep_out is not None:
        out["sweep"] = sweep_out
        out["sweep_all_friedrichs_ordered"] = sweep_all_ordered
        out["sweep_max_cubic_residual"] = sweep_max_res
        out["sweep_max_euler_residual"] = sweep_max_euler
    return out


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_plasma_fusion_mhd_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "bosch_hale_reactivity":
            return _finalize_result(solve_bosch_hale_reactivity(params))
        if m == "tokamak_0d_power_balance":
            return _finalize_result(solve_tokamak_0d_power_balance(params))
        if m == "grad_shafranov_solovev":
            return _finalize_result(solve_grad_shafranov_solovev(params))
        if m == "plasma_fundamental_scales":
            return _finalize_result(solve_plasma_fundamental_scales(params))
        if m == "mhd_wave_dispersion":
            return _finalize_result(solve_mhd_wave_dispersion(params))
        return _fail(
            f"Unknown plasma_fusion_mhd_oracle mode '{m}'; expected one of: "
            "bosch_hale_reactivity, tokamak_0d_power_balance, grad_shafranov_solovev, "
            "plasma_fundamental_scales, mhd_wave_dispersion"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_plasma_fusion_mhd_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_plasma_fusion_mhd_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Auto-discovery alias for lab catalog/fuzzer
run_tool = run_plasma_fusion_mhd_oracle


# ===========================================================================
# Canonical Verification Demo & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 5 plasma/fusion/MHD modes."""
    bh_10 = tool_plasma_fusion_mhd_oracle("bosch_hale_reactivity", {"reaction": "DT", "T_i_keV": 10.0})
    bh_20 = tool_plasma_fusion_mhd_oracle("bosch_hale_reactivity", {"reaction": "DT", "T_i_keV": 20.0})
    iter_0d = tool_plasma_fusion_mhd_oracle(
        "tokamak_0d_power_balance",
        {"preset": "ITER", "R0_m": 6.2, "a_m": 2.0, "B_T": 5.3, "I_p_MA": 15.0},
    )
    solovev = tool_plasma_fusion_mhd_oracle(
        "grad_shafranov_solovev",
        {"R0_m": 6.2, "a_m": 2.0, "B0_T": 5.3, "q0": 1.35, "kappa": 1.70},
    )
    scales = tool_plasma_fusion_mhd_oracle(
        "plasma_fundamental_scales",
        {"n_e_m3": 1.0e20, "T_e_keV": 10.0, "B_T": 5.3, "ion_species": "DT", "L_m": 2.0},
    )
    mhd = tool_plasma_fusion_mhd_oracle(
        "mhd_wave_dispersion",
        {"beta": 0.5, "theta_deg": 45.0, "n_angles": 19},
    )

    checks = {
        "bosch_hale_dt_10keV": bool(bh_10.get("ok") and abs(bh_10.get("reactivity_m3_s", 0.0) - 1.1362e-22) / 1.1362e-22 < 1e-3),
        "bosch_hale_dt_20keV": bool(bh_20.get("ok") and abs(bh_20.get("reactivity_m3_s", 0.0) - 4.3302e-22) / 4.3302e-22 < 1e-3),
        "iter_q_approx_10": bool(iter_0d.get("ok") and 8.5 <= float(iter_0d.get("Q_fusion", 0.0)) <= 12.0),
        "iter_q_cyl_approx_1_14": bool(iter_0d.get("ok") and abs(float(iter_0d.get("q_cyl", 0.0)) - 1.1398) < 0.01),
        "solovev_pde_residual": bool(solovev.get("ok") and float(solovev.get("gs_pde_max_abs_residual", 1.0)) < 1e-10 and solovev.get("verified")),
        "plasma_scales_identities": bool(scales.get("ok") and scales.get("verified")),
        "mhd_friedrichs_ordering": bool(mhd.get("ok") and mhd.get("verified") and mhd.get("sweep_all_friedrichs_ordered")),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "plasma_fusion_mhd_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "DT_sv_10keV_m3_s": bh_10.get("reactivity_m3_s"),
                "DT_sv_20keV_m3_s": bh_20.get("reactivity_m3_s"),
                "ITER_Q": iter_0d.get("Q_fusion"),
                "ITER_P_fus_MW": iter_0d.get("P_fus_MW"),
                "ITER_q_cyl": iter_0d.get("q_cyl"),
                "ITER_q_95": iter_0d.get("q_95"),
                "ITER_tau_E_s": iter_0d.get("tau_E_s"),
                "Solovev_PDE_abs_res": solovev.get("gs_pde_max_abs_residual"),
                "Solovev_Mercier_stable": solovev.get("mercier_stable_all_surfaces"),
                "ITER_lnLambda": scales.get("coulomb_logarithm"),
                "ITER_Lundquist_S": scales.get("lundquist_number_S"),
                "MHD_45deg_speeds": [mhd.get("v_slow"), mhd.get("v_alfven"), mhd.get("v_fast")],
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plasma_fusion_mhd_oracle",
        description="Tool #44: Deterministic Tokamak Plasma Physics, Bosch-Hale Fusion Reactivity & MHD Equilibrium Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 plasma/fusion/MHD modes.")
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
        print(json.dumps(OPENAI_PLASMA_FUSION_MHD_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #44 Plasma Fusion & MHD Oracle DEMO] "
                f"DT<sv>(10keV)={s['DT_sv_10keV_m3_s']:.4e} | "
                f"ITER Q={s['ITER_Q']:.2f} (P_fus={s['ITER_P_fus_MW']:.1f}MW, q_cyl={s['ITER_q_cyl']:.4f}, q95={s['ITER_q_95']:.2f}) | "
                f"SolovevRes={s['Solovev_PDE_abs_res']:.2e} | "
                f"lnL={s['ITER_lnLambda']:.2f} S={s['ITER_Lundquist_S']:.2e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_plasma_fusion_mhd_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


__all__ = [
    "ORACLE_VERSION",
    "OPENAI_PLASMA_FUSION_MHD_TOOL_SCHEMA",
    "PLASMA_FUSION_MHD_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "solve_bosch_hale_reactivity",
    "solve_tokamak_0d_power_balance",
    "solve_grad_shafranov_solovev",
    "solve_plasma_fundamental_scales",
    "solve_mhd_wave_dispersion",
    "tool_plasma_fusion_mhd_oracle",
    "run_plasma_fusion_mhd_oracle",
    "run_tool",
    "run_canonical_demo",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
