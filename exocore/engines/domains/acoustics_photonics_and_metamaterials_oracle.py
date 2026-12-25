#!/usr/bin/env python3
"""Wave 22D Tool #75: Deterministic Computational Electromagnetics, Photonics,
Acoustics & Metamaterials Oracle.

100% deterministic, zero-fabrication computational wave-physics engine built
purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO
eval/exec/compile/__import__, ZERO subprocess/shell=True, ZERO network/socket,
strict resource/iteration caps, guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Consistent harmonic time convention across all 6 actions: exp(-i * omega * t),
so forward-propagating waves vary as exp(+i * k_z * z), passive media satisfy
Im(n) >= 0, Im(eps) >= 0, Im(mu) >= 0 for omega > 0, and forward evanescent
modes satisfy Im(k_z) > 0.

Six Deep Computational Wave-Physics Actions:
  1. `multilayer_transfer_matrix_tmm`:
     - Exact 2x2 Abeles characteristic Transfer-Matrix Method for arbitrary
       N-layer dielectric/lossy/magnetic planar stacks at normal & oblique
       incidence for BOTH TE (s) and TM (p) polarizations (plus unpolarized).
     - Overflow-safe imaginary-phase rescaling for arbitrarily thick lossy or
       evanescent layers, analytical grazing-limit handling, Quarter-Wave Bragg
       mirror, anti-reflection coating, and Fabry-Perot cavity presets.
     - Exact lossless energy conservation audit (|R + T - 1| < 1e-12), exact
       passive absorptance A = 1 - R - T >= 0 for complex n + i*k, exact
       unimodularity |det(M) - 1|, group delay, and peak stopband reflectivity.

  2. `photonic_crystal_bloch_bands`:
     - Exact 1D periodic bilayer / multi-layer photonic crystal Kronig-Penney /
       Floquet-Bloch dispersion relation cos(K * a) = 0.5 * Tr(M_unit) for
       normal and oblique TE/TM polarizations.
     - Analytic trace derivative d(chi)/d(Omega) + bracketed bisection/Newton
       locating exact photonic bandgaps (|0.5 * Tr(M_unit)| > 1) to < 1e-12,
       exact gap-midgap ratio (verified against analytic quarter-wave formula),
       exact group velocity v_g = d(omega)/dK, Bloch evanescent decay constant
       kappa_B, effective phase/group index, and long-wavelength Rytov limit.

  3. `fresnel_brewster_tir_solver`:
     - Exact complex-angle Fresnel reflection/transmission amplitudes
       (r_s, t_s, r_p, t_p) and power coefficients (R_s, T_s, R_p, T_p) for
       lossless and absorbing media with exact interface flux conservation.
     - Exact Brewster angle arctan(n2/n1) verification (|R_p(theta_B)| == 0)
       and pseudo-Brewster angle minimization for absorbing media.
     - Exact Total Internal Reflection (TIR) critical angle arcsin(n2/n1),
       exact reflection phase shifts (phi_s, phi_p, Fresnel rhomb retardance),
       exact Artmann Goos-Hanchen lateral beam shifts (analytically derived &
       cross-checked via numerical phase derivative), and exact evanescent
       field & intensity penetration depths.

  4. `acoustic_waveguide_and_helmholtz`:
     - Exact rectangular & cylindrical acoustic/microwave waveguide cutoff
       frequencies (TE_mn, TM_mn, rigid-wall Neumann, soft-wall Dirichlet)
       using pure-NumPy machine-precision Miller downward-recurrence Bessel
       functions J_m(x), J'_m(x) and bracketed Newton root finding (ZERO SciPy).
     - Exact propagating dispersion (beta, guide wavelength lambda_g, phase &
       group velocities with exact v_p * v_g == c^2 verification, wave
       impedances) and evanescent attenuation constant alpha (Np/m & dB/m)
       below cutoff.
     - Exact 3D rectangular & cylindrical room/cavity eigenfrequencies
       (axial/tangential/oblique classification) and Helmholtz resonator
       eigenfrequencies (with flanged/unflanged end corrections, acoustic
       inertance/compliance verification, and radiation Q).

  5. `fdtd_wave_dispersion_and_pml`:
     - Exact 1D/2D/3D Yee FDTD numerical dispersion relation & Courant-
       Friedrichs-Lewy (CFL) von Neumann stability analyzer
       (S = c * dt / dx <= 1 / sqrt(d)), proving exact zero numerical
       dispersion at the 1D magic time step S = 1 and 2D 45-deg diagonal at
       S = 1/sqrt(2).
     - Exact phase-velocity anisotropy vs propagation angle and points-per-
       wavelength (N_lambda) with empirical O(N_lambda^-2) convergence order
       and numerical group velocity vector.
     - Graded-sigma Perfectly Matched Layer (PML) continuum reflection audit
       plus optional live 1D impedance-matched Yee FDTD pulse-reflection
       verification.

  6. `metamaterial_drude_lorentz_dispersion`:
     - Exact causal multi-pole Drude-Lorentz permittivity eps(omega) and
       Pendry SRR / Lorentz permeability mu(omega) models.
     - Exact unwrapped causal refractive index branch selection detecting
       Veselago double-negative (DNG: Re(eps) < 0 and Re(mu) < 0 -> Re(n) < 0,
       Im(n) >= 0) frequency bands, DPS/ENG/MNG/DNG classification, wave
       impedance z = sqrt(mu/eps) with Re(z) >= 0, and negative-index FOM.
     - Exact Kramers-Kronig passivity audit (Im(eps) >= 0, Im(mu) >= 0 for
       omega > 0), pole-causality check (Im(omega_pole) <= 0), f-sum rule, and
       mapped Gauss-Legendre Cauchy Principal Value Hilbert transform check.
     - Exact Surface Plasmon Polariton (SPP) dispersion k_SPP(omega), exact
       TM interface boundary condition residual, bound frequency limit
       omega_sp = omega_p / sqrt(eps_inf + eps_d), propagation length, and
       metal/dielectric skin depths.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Physical Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "acoustics_photonics_and_metamaterials_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 75
SCHEMA_VERSION = "exocore.acoustics_photonics_and_metamaterials_oracle.v1"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "multilayer_transfer_matrix_tmm",
    "photonic_crystal_bloch_bands",
    "fresnel_brewster_tir_solver",
    "acoustic_waveguide_and_helmholtz",
    "fdtd_wave_dispersion_and_pml",
    "metamaterial_drude_lorentz_dispersion",
)

# Exact SI physical constants (CODATA 2018 / 2022 SI definitions)
C0_M_S = 299_792_458.0
MU0_H_M = 4.0 * math.pi * 1.0e-7
EPS0_F_M = 1.0 / (MU0_H_M * C0_M_S * C0_M_S)
ETA0_OHM = MU0_H_M * C0_M_S  # ~376.730313668 ohms
AIR_SOUND_SPEED_M_S = 343.0
AIR_DENSITY_KG_M3 = 1.225

# Strict resource caps enforced BEFORE allocations or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_SERIALIZE_ARRAY = 32_768
MAX_INPUT_LIST = 8_192

MAX_TMM_LAYERS = 512
MAX_TMM_SWEEP = 2_048
MAX_PC_CELL_LAYERS = 64
MAX_PC_FREQ_POINTS = 4_096
MAX_FRESNEL_ANGLES = 2_048
MAX_WG_MODES = 128
MAX_BESSEL_ORDER = 40
MAX_BESSEL_ROOT_INDEX = 30
MAX_CAVITY_INDEX = 30
MAX_FDTD_ANGLES = 721
MAX_FDTD_PPW_LIST = 64
MAX_FDTD_PML_LAYERS = 256
MAX_FDTD_GRID = 2_048
MAX_FDTD_STEPS = 4_000
MAX_META_FREQ_POINTS = 4_096
MAX_LORENTZ_POLES = 32


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "acoustics_photonics_and_metamaterials_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 22D Tool #75: Computational "
            "Electromagnetics, Photonics, Acoustics & Metamaterials Oracle (pure Python "
            "stdlib + NumPy ONLY; zero SciPy/SymPy/eval/exec/compile/shell=True; "
            "guaranteed strict-finite JSON on every return path). "
            "Actions/Modes: "
            "`multilayer_transfer_matrix_tmm` (exact 2x2 Abeles Transfer-Matrix Method "
            "for arbitrary N-layer dielectric/lossy/magnetic stacks at normal & oblique "
            "incidence for TE/s and TM/p polarizations; presets: `bragg_mirror`, "
            "`ar_coating`, `fabry_perot`; verifies lossless |R+T-1| < 1e-12, passive "
            "absorptance A=1-R-T >= 0, unimodularity |det(M)-1|, peak stopband R); "
            "`photonic_crystal_bloch_bands` (exact 1D periodic bilayer/multilayer "
            "Kronig-Penney / Floquet-Bloch dispersion cos(K*a) = 0.5*Tr(M_unit), exact "
            "bandgap localization |0.5*Tr(M)| > 1, gap-midgap ratio, group velocity "
            "v_g = d(omega)/dK, Bloch decay kappa_B, and effective refractive index); "
            "`fresnel_brewster_tir_solver` (exact complex-angle Fresnel r_s, t_s, r_p, t_p, "
            "Brewster angle arctan(n2/n1) with R_p==0, pseudo-Brewster angle for lossy "
            "media, TIR critical angle arcsin(n2/n1), reflection phase shifts, Artmann "
            "Goos-Hanchen shift, and evanescent penetration depth); "
            "`acoustic_waveguide_and_helmholtz` (exact rectangular & cylindrical "
            "TE_mn/TM_mn/acoustic waveguide cutoff frequencies via pure-NumPy Miller "
            "Bessel J_m/J'_m roots, phase/group velocity v_p*v_g == c^2 verification, "
            "evanescent attenuation below cutoff, plus 3D room/cavity & Helmholtz "
            "resonator eigenfrequencies); "
            "`fdtd_wave_dispersion_and_pml` (exact 1D/2D/3D Yee FDTD numerical dispersion "
            "& CFL stability S <= 1/sqrt(d), magic time step S=1 zero-dispersion check, "
            "phase-velocity anisotropy vs points-per-wavelength, and graded-sigma PML "
            "continuum + live 1D Yee FDTD reflection audit); "
            "`metamaterial_drude_lorentz_dispersion` (exact causal Drude-Lorentz eps(omega) "
            "& Pendry SRR/Lorentz mu(omega), Veselago double-negative Re(n)<0 band "
            "detector, Kramers-Kronig passivity & Hilbert transform audit, and Surface "
            "Plasmon Polariton k_SPP(omega) dispersion)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Wave-physics / photonics / acoustics / metamaterials action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`multilayer_transfer_matrix_tmm` -> {preset?, layers?, repeat?, n_inc?, n_sub?, k_sub?, mu_inc?, mu_sub?, wavelength?, wavelengths?, wavelength_min?, wavelength_max?, num_points?, angle_deg?, angle_rad?, angles_deg?, polarization?, n_high?, n_low?, num_pairs?, lambda_design?, high_first?, n_film?, n_cav?, cavity_order?, mirror_pairs?, k_cav?}; "
                        "`photonic_crystal_bloch_bands` -> {n1?, n2?, d1?, d2?, layers?, angle_deg?, polarization?, norm_freq_min?, norm_freq_max?, num_points?, query_norm_freqs?, c?}; "
                        "`fresnel_brewster_tir_solver` -> {n1, n2, k2?, angle_deg?, angle_rad?, angles_deg?, wavelength?, verify_goos_hanchen_fd?}; "
                        "`acoustic_waveguide_and_helmholtz` -> {op?, geometry?, medium?, mode_type?, a?, b?, radius?, m?, n?, p?, frequency?, frequencies?, wave_speed?, c?, epsilon_r?, mu_r?, num_modes?, Lx?, Ly?, Lz?, height?, boundary?, volume?, neck_area?, neck_radius?, neck_length?, end_correction_model?, end_correction?, density?, T60?}; "
                        "`fdtd_wave_dispersion_and_pml` -> {op?, dim?, courant?, S?, dx?, dy?, dz?, dt?, c?, ppw?, ppw_list?, wavelength?, num_angles?, angle_deg?, theta_deg?, phi_deg?, pml_layers?, pml_order?, target_R0?, sigma_max?, pml_angles_deg?, run_1d_fdtd_verify?}; "
                        "`metamaterial_drude_lorentz_dispersion` -> {preset?, eps_inf?, omega_pe?, gamma_e?, lorentz_eps?, mu_inf?, mu_model?, F_srr?, omega_0m?, gamma_m?, lorentz_mu?, omega_min?, omega_max?, num_points?, query_omegas?, eps_dielectric?, check_kramers_kronig?, kk_test_omegas?, c?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard catalog & Wave 17-22 discovery aliases
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_ACOUSTICS_PHOTONICS_AND_METAMATERIALS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
ACOUSTICS_PHOTONICS_AND_METAMATERIALS_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean copy of the OpenAI function-calling schema for Tool #75."""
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
    max_len: int = MAX_TMM_SWEEP,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> list[float]:
    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of numbers, got {type(val).__name__}")
    if len(val) < min_len:
        raise ValueError(f"Parameter '{name}' must have at least {min_len} element(s)")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_len} elements, got {len(val)}")
    out: list[float] = []
    for idx, item in enumerate(val):
        out.append(
            _as_float(
                item,
                f"{name}[{idx}]",
                min_val=min_val,
                max_val=max_val,
                strict_min=strict_min,
                strict_max=strict_max,
            )
        )
    return out


def _cplx_dict(z: complex) -> dict[str, float]:
    zc = complex(z)
    re = 0.0 if zc.real == 0.0 else float(zc.real)
    im = 0.0 if zc.imag == 0.0 else float(zc.imag)
    mag = float(abs(zc))
    phase = float(math.atan2(im, re))
    if not (math.isfinite(re) and math.isfinite(im) and math.isfinite(mag) and math.isfinite(phase)):
        raise ValueError(f"Non-finite complex value encountered: {zc!r}")
    return {"re": re, "im": im, "abs": mag, "phase_rad": phase}


def _physical_sqrt(z: complex) -> complex:
    """Return the causal/passive branch of sqrt(z) with Im(r) > 0, or Im == 0 & Re >= 0."""
    zc = complex(z)
    # Normalize -0.0 imaginary parts to +0.0 so negative reals map to +i*sqrt(|x|)
    if zc.imag == 0.0:
        zc = complex(zc.real, 0.0)
    r = complex(np.sqrt(zc))
    if r.imag < 0.0 or (r.imag == 0.0 and r.real < 0.0):
        r = -r
    if r.real == 0.0:
        r = complex(0.0, r.imag)
    if r.imag == 0.0:
        r = complex(r.real, 0.0)
    return r


def _parse_polarization(val: Any, *, allow_both: bool = True) -> str:
    raw = _as_str(val, "polarization", default="TE").lower()
    aliases = {
        "te": "TE",
        "s": "TE",
        "tm": "TM",
        "p": "TM",
        "both": "both",
        "unpolarized": "unpolarized",
    }
    if raw not in aliases:
        allowed = "TE/s, TM/p, both, unpolarized" if allow_both else "TE/s, TM/p"
        raise ValueError(f"Invalid polarization '{val}'; expected one of: {allowed}")
    pol = aliases[raw]
    if not allow_both and pol in ("both", "unpolarized"):
        raise ValueError(f"Polarization '{val}' not allowed here; expected TE/s or TM/p")
    return pol


# ---------------------------------------------------------------------------
# Action 1: Exact 2x2 Abeles Transfer-Matrix Method (TMM)
# ---------------------------------------------------------------------------
def _parse_tmm_layers(params: dict[str, Any]) -> tuple[list[dict[str, Any]], float, complex, float, float, dict[str, Any]]:
    """Build layer stack and incident/substrate media from explicit layers or preset."""
    preset = _as_str(params.get("preset"), "preset", default="").lower()
    n_inc = _as_float(params.get("n_inc"), "n_inc", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
    mu_inc = _as_float(params.get("mu_inc"), "mu_inc", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
    mu_sub = _as_float(params.get("mu_sub"), "mu_sub", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)

    meta: dict[str, Any] = {"preset": preset or "custom"}

    if preset == "bragg_mirror":
        n_high = _as_float(params.get("n_high"), "n_high", default=2.30, min_val=0.0, strict_min=True, max_val=100.0)
        n_low = _as_float(params.get("n_low"), "n_low", default=1.45, min_val=0.0, strict_min=True, max_val=100.0)
        num_pairs = _as_int(params.get("num_pairs"), "num_pairs", default=10, min_val=1, max_val=MAX_TMM_LAYERS // 2)
        lam_d = _as_float(params.get("lambda_design"), "lambda_design", default=600.0, min_val=0.0, strict_min=True)
        high_first = _as_bool(params.get("high_first"), "high_first", default=True)
        cap_high = _as_bool(params.get("cap_high"), "cap_high", default=False)
        n_sub_r = _as_float(params.get("n_sub"), "n_sub", default=1.52, min_val=0.0, strict_min=True, max_val=100.0)
        k_sub = _as_float(params.get("k_sub"), "k_sub", default=0.0, min_val=0.0, max_val=100.0)
        k_high = _as_float(params.get("k_high"), "k_high", default=0.0, min_val=0.0, max_val=100.0)
        k_low = _as_float(params.get("k_low"), "k_low", default=0.0, min_val=0.0, max_val=100.0)

        d_high = lam_d / (4.0 * n_high)
        d_low = lam_d / (4.0 * n_low)
        l_high = {"n": n_high, "k": k_high, "d": d_high, "mu": 1.0, "name": "H"}
        l_low = {"n": n_low, "k": k_low, "d": d_low, "mu": 1.0, "name": "L"}
        pair = [l_high, l_low] if high_first else [l_low, l_high]
        layers: list[dict[str, Any]] = []
        for _ in range(num_pairs):
            layers.append(dict(pair[0]))
            layers.append(dict(pair[1]))
        if cap_high:
            if len(layers) + 1 > MAX_TMM_LAYERS:
                raise ValueError(f"Bragg stack layer count exceeds cap ({MAX_TMM_LAYERS})")
            layers.append(dict(l_high))

        # Exact normal-incidence lossless analytical DBR reflectance at lambda_design
        if k_high == 0.0 and k_low == 0.0 and k_sub == 0.0 and mu_inc == 1.0 and mu_sub == 1.0:
            if not cap_high:
                ratio = (n_high / n_low) if high_first else (n_low / n_high)
                term = (n_sub_r / n_inc) * (ratio ** (2 * num_pairs))
                r_ana = ((1.0 - term) / (1.0 + term)) ** 2
            else:
                if high_first:
                    term = (n_high * n_high / (n_inc * n_sub_r)) * ((n_high / n_low) ** (2 * num_pairs))
                else:
                    term = (n_high * n_high / (n_inc * n_sub_r)) * ((n_low / n_high) ** (2 * num_pairs))
                r_ana = ((1.0 - term) / (1.0 + term)) ** 2
            bw_frac = (4.0 / math.pi) * math.asin(abs(n_high - n_low) / (n_high + n_low))
            meta.update(
                {
                    "n_high": n_high,
                    "n_low": n_low,
                    "d_high": d_high,
                    "d_low": d_low,
                    "num_pairs": num_pairs,
                    "high_first": high_first,
                    "cap_high": cap_high,
                    "lambda_design": lam_d,
                    "analytic_normal_peak_R": float(r_ana),
                    "analytic_stopband_fractional_bandwidth": float(bw_frac),
                }
            )
        return layers, n_inc, complex(n_sub_r, k_sub), mu_inc, mu_sub, meta

    if preset == "ar_coating":
        n_sub_r = _as_float(params.get("n_sub"), "n_sub", default=1.52, min_val=0.0, strict_min=True, max_val=100.0)
        k_sub = _as_float(params.get("k_sub"), "k_sub", default=0.0, min_val=0.0, max_val=100.0)
        n_film_opt = math.sqrt(n_inc * n_sub_r)
        n_film = _as_float(params.get("n_film"), "n_film", default=n_film_opt, min_val=0.0, strict_min=True, max_val=100.0)
        k_film = _as_float(params.get("k_film"), "k_film", default=0.0, min_val=0.0, max_val=100.0)
        lam_d = _as_float(params.get("lambda_design"), "lambda_design", default=550.0, min_val=0.0, strict_min=True)
        d_film = lam_d / (4.0 * n_film)
        layers = [{"n": n_film, "k": k_film, "d": d_film, "mu": 1.0, "name": "AR"}]
        r_design = ((n_inc * n_sub_r - n_film * n_film) / (n_inc * n_sub_r + n_film * n_film)) ** 2
        meta.update(
            {
                "n_film": n_film,
                "n_film_optimal": n_film_opt,
                "d_film": d_film,
                "lambda_design": lam_d,
                "analytic_normal_design_R": float(r_design),
            }
        )
        return layers, n_inc, complex(n_sub_r, k_sub), mu_inc, mu_sub, meta

    if preset == "fabry_perot":
        n_sub_r = _as_float(params.get("n_sub"), "n_sub", default=n_inc, min_val=0.0, strict_min=True, max_val=100.0)
        k_sub = _as_float(params.get("k_sub"), "k_sub", default=0.0, min_val=0.0, max_val=100.0)
        lam_d = _as_float(params.get("lambda_design"), "lambda_design", default=1550.0, min_val=0.0, strict_min=True)
        n_cav = _as_float(params.get("n_cav"), "n_cav", default=1.50, min_val=0.0, strict_min=True, max_val=100.0)
        k_cav = _as_float(params.get("k_cav"), "k_cav", default=0.0, min_val=0.0, max_val=100.0)
        cavity_order = _as_int(params.get("cavity_order"), "cavity_order", default=1, min_val=1, max_val=100)
        mirror_pairs = _as_int(params.get("mirror_pairs"), "mirror_pairs", default=3, min_val=0, max_val=MAX_TMM_LAYERS // 4)
        n_high = _as_float(params.get("n_high"), "n_high", default=2.30, min_val=0.0, strict_min=True, max_val=100.0)
        n_low = _as_float(params.get("n_low"), "n_low", default=1.45, min_val=0.0, strict_min=True, max_val=100.0)

        d_cav = cavity_order * lam_d / (2.0 * n_cav)
        d_high = lam_d / (4.0 * n_high)
        d_low = lam_d / (4.0 * n_low)
        layers = []
        # Symmetric DBR mirrors: (H L)^p + Cavity (m*lambda/2) + (L H)^p
        for _ in range(mirror_pairs):
            layers.append({"n": n_high, "k": 0.0, "d": d_high, "mu": 1.0, "name": "H"})
            layers.append({"n": n_low, "k": 0.0, "d": d_low, "mu": 1.0, "name": "L"})
        layers.append({"n": n_cav, "k": k_cav, "d": d_cav, "mu": 1.0, "name": "Cavity"})
        for _ in range(mirror_pairs):
            layers.append({"n": n_low, "k": 0.0, "d": d_low, "mu": 1.0, "name": "L"})
            layers.append({"n": n_high, "k": 0.0, "d": d_high, "mu": 1.0, "name": "H"})
        meta.update(
            {
                "lambda_design": lam_d,
                "n_cav": n_cav,
                "d_cav": d_cav,
                "cavity_order": cavity_order,
                "mirror_pairs": mirror_pairs,
                "n_high": n_high,
                "n_low": n_low,
                "symmetric_media": bool(abs(n_inc - n_sub_r) < 1e-14 and k_sub == 0.0),
            }
        )
        return layers, n_inc, complex(n_sub_r, k_sub), mu_inc, mu_sub, meta

    if preset != "":
        raise ValueError(
            f"Unknown TMM preset '{preset}'; expected one of: bragg_mirror, ar_coating, fabry_perot (or omit preset and pass 'layers')"
        )

    # Custom layer list
    raw_layers = params.get("layers")
    if not isinstance(raw_layers, (list, tuple)):
        raise ValueError("Custom TMM requires a 'layers' list of dicts (or a 'preset')")
    repeat = _as_int(params.get("repeat"), "repeat", default=1, min_val=1, max_val=MAX_TMM_LAYERS)
    if len(raw_layers) * repeat > MAX_TMM_LAYERS:
        raise ValueError(
            f"Expanded layer count ({len(raw_layers)} * {repeat}) exceeds resource cap ({MAX_TMM_LAYERS})"
        )
    parsed_unit: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_layers):
        if not isinstance(entry, dict):
            raise ValueError(f"layers[{idx}] must be a dict")
        if "n_complex" in entry:
            nc = entry["n_complex"]
            if not isinstance(nc, (list, tuple)) or len(nc) != 2:
                raise ValueError(f"layers[{idx}].n_complex must be [n, k]")
            nr = _as_float(nc[0], f"layers[{idx}].n_complex[0]", min_val=0.0, max_val=1000.0)
            ki = _as_float(nc[1], f"layers[{idx}].n_complex[1]", min_val=0.0, max_val=1000.0)
        else:
            nr = _as_float(entry.get("n"), f"layers[{idx}].n", min_val=0.0, max_val=1000.0)
            ki = _as_float(entry.get("k"), f"layers[{idx}].k", default=0.0, min_val=0.0, max_val=1000.0)
        if nr == 0.0 and ki == 0.0:
            raise ValueError(f"layers[{idx}] cannot have zero complex refractive index n = 0 + 0j")
        dj = _as_float(entry.get("d"), f"layers[{idx}].d", min_val=0.0, max_val=1.0e12)
        muj = _as_float(entry.get("mu"), f"layers[{idx}].mu", default=1.0, min_val=0.0, strict_min=True, max_val=1000.0)
        name = _as_str(entry.get("name"), f"layers[{idx}].name", default=f"L{idx+1}", max_len=64)
        parsed_unit.append({"n": nr, "k": ki, "d": dj, "mu": muj, "name": name})

    layers = []
    for _ in range(repeat):
        for item in parsed_unit:
            layers.append(dict(item))

    n_sub_r = _as_float(params.get("n_sub"), "n_sub", default=1.0, min_val=0.0, max_val=1000.0)
    k_sub = _as_float(params.get("k_sub"), "k_sub", default=0.0, min_val=0.0, max_val=1000.0)
    if n_sub_r == 0.0 and k_sub == 0.0:
        raise ValueError("Substrate refractive index cannot be 0 + 0j")
    meta["repeat"] = repeat
    return layers, n_inc, complex(n_sub_r, k_sub), mu_inc, mu_sub, meta


def _tmm_single_point(
    layers: list[dict[str, Any]],
    n_inc: float,
    n_sub: complex,
    mu_inc: float,
    mu_sub: float,
    wavelength: float,
    angle_rad: float,
    pol: str,
) -> dict[str, Any]:
    """Exact 2x2 Abeles TMM with overflow-safe imaginary-phase rescaling."""
    k0 = 2.0 * math.pi / wavelength
    alpha = n_inc * math.sin(angle_rad)
    cos_inc = math.cos(angle_rad)
    q0 = n_inc * cos_inc
    if q0 <= 1e-15:
        raise ValueError("Incident angle must be strictly less than 90 degrees (grazing incidence excluded)")

    eta0 = (q0 / mu_inc) if pol == "TE" else ((n_inc * n_inc / mu_inc) / q0)
    qs = _physical_sqrt(n_sub * n_sub - alpha * alpha)

    # Exact grazing in lossless substrate (qs == 0)
    substrate_grazing = abs(qs) < 1e-14
    if not substrate_grazing:
        etas = (qs / mu_sub) if pol == "TE" else ((n_sub * n_sub / mu_sub) / qs)
    else:
        etas = 0.0j if pol == "TE" else complex(1.0e30, 0.0)

    # Accumulate scaled Abeles matrix M_tilde = exp(-total_im_delta) * M
    m11 = 1.0 + 0.0j
    m12 = 0.0 + 0.0j
    m21 = 0.0 + 0.0j
    m22 = 1.0 + 0.0j
    total_im_delta = 0.0

    for lay in layers:
        nj = complex(lay["n"], lay["k"])
        muj = float(lay["mu"])
        dj = float(lay["d"])
        qj = _physical_sqrt(nj * nj - alpha * alpha)

        if dj == 0.0:
            continue

        if abs(qj) < 1e-14:
            # Exact analytical limit as q_j -> 0 (layer at critical angle):
            # TE: cos(delta)->1, -i*sin(delta)/eta -> -i*mu*k0*d, -i*eta*sin(delta)->0
            # TM: cos(delta)->1, -i*sin(delta)/eta -> 0, -i*eta*sin(delta)->-i*eps*k0*d
            eps_j = (nj * nj) / muj
            a11 = 1.0 + 0.0j
            a22 = 1.0 + 0.0j
            if pol == "TE":
                a12 = -1.0j * muj * k0 * dj
                a21 = 0.0j
            else:
                a12 = 0.0j
                a21 = -1.0j * eps_j * k0 * dj
        else:
            delta = k0 * qj * dj
            dr = delta.real
            di = delta.imag  # >= 0 by _physical_sqrt
            if di < 0.0:
                di = 0.0
            total_im_delta += di
            # Bounded scaled trigonometric entries: exp(-di) * cos(delta), exp(-di) * sin(delta)
            exp_pos = complex(math.cos(dr), math.sin(dr)) * math.exp(-2.0 * di) if di < 350.0 else 0.0j
            exp_neg = complex(math.cos(dr), -math.sin(dr))
            c_scaled = 0.5 * (exp_pos + exp_neg)
            s_scaled = -0.5j * (exp_pos - exp_neg)

            etaj = (qj / muj) if pol == "TE" else ((nj * nj / muj) / qj)
            a11 = c_scaled
            a12 = -1.0j * s_scaled / etaj
            a21 = -1.0j * etaj * s_scaled
            a22 = c_scaled

        # Matrix multiply M_tilde = M_tilde @ A
        n11 = m11 * a11 + m12 * a21
        n12 = m11 * a12 + m12 * a22
        n21 = m21 * a11 + m22 * a21
        n22 = m21 * a12 + m22 * a22
        m11, m12, m21, m22 = n11, n12, n21, n22

    if substrate_grazing:
        if pol == "TE":
            # etas = 0 -> denominator = eta0 * m11 + m21
            denom = eta0 * m11 + m21
            r_u = (eta0 * m11 - m21) / denom
        else:
            # etas -> inf -> divide numerator and denominator by etas
            denom = eta0 * m12 + m22
            r_u = (eta0 * m12 - m22) / denom
        t_u = 0.0j
        R = float(abs(r_u) ** 2)
        T = 0.0
    else:
        denom = eta0 * m11 + eta0 * etas * m12 + m21 + etas * m22
        r_u = (eta0 * m11 + eta0 * etas * m12 - m21 - etas * m22) / denom
        scale_t = math.exp(-total_im_delta) if total_im_delta < 700.0 else 0.0
        t_u = (2.0 * eta0 * scale_t) / denom
        R = float(abs(r_u) ** 2)
        re_etas = float(etas.real)
        T = float((re_etas / eta0) * (abs(t_u) ** 2)) if re_etas > 0.0 else 0.0

    # Standard Fresnel field amplitude convention:
    # TE: U = E_y -> r_field = r_u, t_field = t_u
    # TM: U = E_x = E_p * cos(theta) -> r_p = -r_u, t_p = (cos(theta_0)/cos(theta_s)) * t_u
    if pol == "TE":
        r_amp = r_u
        t_amp = t_u
    else:
        r_amp = -r_u
        if substrate_grazing:
            t_amp = 0.0j
        else:
            cos_sub = qs / n_sub
            t_amp = (cos_inc / cos_sub) * t_u

    A = 1.0 - R - T

    # Unimodularity check when unscaled matrix did not overflow
    det_err: float | None = None
    unscaled_matrix: list[list[dict[str, float]]] | None = None
    if total_im_delta < 250.0:
        scale_up = math.exp(total_im_delta)
        u11, u12, u21, u22 = m11 * scale_up, m12 * scale_up, m21 * scale_up, m22 * scale_up
        det_m = u11 * u22 - u12 * u21
        det_err = float(abs(det_m - 1.0))
        if total_im_delta < 20.0:
            unscaled_matrix = [
                [_cplx_dict(u11), _cplx_dict(u12)],
                [_cplx_dict(u21), _cplx_dict(u22)],
            ]

    return {
        "wavelength": float(wavelength),
        "angle_deg": float(math.degrees(angle_rad)),
        "polarization": pol,
        "R": R,
        "T": T,
        "A": A,
        "R_plus_T": R + T,
        "r": _cplx_dict(r_amp),
        "t": _cplx_dict(t_amp),
        "det_M_error": det_err,
        "abeles_matrix": unscaled_matrix,
    }


def solve_multilayer_transfer_matrix_tmm(params: dict[str, Any]) -> dict[str, Any]:
    layers, n_inc, n_sub, mu_inc, mu_sub, meta = _parse_tmm_layers(params)
    pol_req = _parse_polarization(params.get("polarization"), allow_both=True)

    # Determine wavelengths
    if "wavelengths" in params and params["wavelengths"] is not None:
        wavelengths = _as_float_list(
            params["wavelengths"],
            "wavelengths",
            min_len=1,
            max_len=MAX_TMM_SWEEP,
            min_val=0.0,
            strict_min=True,
        )
    elif "wavelength_min" in params or "wavelength_max" in params:
        w_min = _as_float(params.get("wavelength_min"), "wavelength_min", min_val=0.0, strict_min=True)
        w_max = _as_float(params.get("wavelength_max"), "wavelength_max", min_val=0.0, strict_min=True)
        if w_max <= w_min:
            raise ValueError("wavelength_max must be strictly greater than wavelength_min")
        n_pts = _as_int(params.get("num_points"), "num_points", default=101, min_val=2, max_val=MAX_TMM_SWEEP)
        wavelengths = [float(x) for x in np.linspace(w_min, w_max, n_pts)]
    else:
        default_lam = float(meta.get("lambda_design", 600.0))
        lam = _as_float(params.get("wavelength"), "wavelength", default=default_lam, min_val=0.0, strict_min=True)
        wavelengths = [lam]

    # Determine incident angle(s)
    if "angles_deg" in params and params["angles_deg"] is not None:
        angles_deg = _as_float_list(
            params["angles_deg"],
            "angles_deg",
            min_len=1,
            max_len=MAX_TMM_SWEEP,
            min_val=0.0,
            max_val=90.0,
            strict_max=True,
        )
        angles_rad = [math.radians(a) for a in angles_deg]
    elif "angle_rad" in params and params["angle_rad"] is not None:
        a_rad = _as_float(params.get("angle_rad"), "angle_rad", min_val=0.0, max_val=math.pi / 2.0, strict_max=True)
        angles_rad = [a_rad]
    else:
        a_deg = _as_float(params.get("angle_deg"), "angle_deg", default=0.0, min_val=0.0, max_val=90.0, strict_max=True)
        angles_rad = [math.radians(a_deg)]

    if len(wavelengths) * len(angles_rad) > MAX_TMM_SWEEP:
        raise ValueError(
            f"Total TMM grid points ({len(wavelengths)} x {len(angles_rad)}) exceeds resource cap ({MAX_TMM_SWEEP})"
        )

    is_lossless = all(lay["k"] == 0.0 for lay in layers) and (n_sub.imag == 0.0)
    pols_to_run = ["TE", "TM"] if pol_req in ("both", "unpolarized") else [pol_req]

    results_by_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in pols_to_run}
    max_energy_err = 0.0
    min_absorptance = float("inf")
    max_absorptance = float("-inf")
    max_det_err = 0.0
    det_checked = 0
    bounds_ok = True

    for w in wavelengths:
        for a_rad in angles_rad:
            for p in pols_to_run:
                pt = _tmm_single_point(layers, n_inc, n_sub, mu_inc, mu_sub, w, a_rad, p)
                results_by_pol[p].append(pt)
                R, T, A = pt["R"], pt["T"], pt["A"]
                if R < -1e-12 or R > 1.0 + 1e-12 or T < -1e-12 or T > 1.0 + 1e-12:
                    bounds_ok = False
                if is_lossless:
                    max_energy_err = max(max_energy_err, abs(R + T - 1.0))
                min_absorptance = min(min_absorptance, A)
                max_absorptance = max(max_absorptance, A)
                if pt["det_M_error"] is not None:
                    max_det_err = max(max_det_err, pt["det_M_error"])
                    det_checked += 1

    # Summarize per-polarization & unpolarized spectra
    pol_summaries: dict[str, dict[str, Any]] = {}
    for p, pts in results_by_pol.items():
        R_arr = [x["R"] for x in pts]
        T_arr = [x["T"] for x in pts]
        A_arr = [x["A"] for x in pts]
        idx_max_r = int(np.argmax(R_arr))
        idx_max_t = int(np.argmax(T_arr))
        summary_p: dict[str, Any] = {
            "peak_reflectivity": R_arr[idx_max_r],
            "peak_reflectivity_wavelength": pts[idx_max_r]["wavelength"],
            "peak_reflectivity_angle_deg": pts[idx_max_r]["angle_deg"],
            "min_reflectivity": min(R_arr),
            "peak_transmittance": T_arr[idx_max_t],
            "peak_transmittance_wavelength": pts[idx_max_t]["wavelength"],
            "peak_transmittance_angle_deg": pts[idx_max_t]["angle_deg"],
            "max_absorptance": max(A_arr),
            "min_absorptance": min(A_arr),
            "R": R_arr,
            "T": T_arr,
            "A": A_arr,
        }
        if len(pts) == 1:
            summary_p["single_point"] = pts[0]
        else:
            # Compact r/t amplitudes if sweep is moderate
            summary_p["r_abs"] = [x["r"]["abs"] for x in pts]
            summary_p["r_phase_rad"] = [x["r"]["phase_rad"] for x in pts]
            summary_p["t_abs"] = [x["t"]["abs"] for x in pts]
            summary_p["t_phase_rad"] = [x["t"]["phase_rad"] for x in pts]
        pol_summaries[p] = summary_p

    # Unpolarized average if both TE & TM computed
    unpol_summary: dict[str, Any] | None = None
    if pol_req in ("both", "unpolarized"):
        te_pts = results_by_pol["TE"]
        tm_pts = results_by_pol["TM"]
        R_u = [0.5 * (a["R"] + b["R"]) for a, b in zip(te_pts, tm_pts)]
        T_u = [0.5 * (a["T"] + b["T"]) for a, b in zip(te_pts, tm_pts)]
        A_u = [0.5 * (a["A"] + b["A"]) for a, b in zip(te_pts, tm_pts)]
        idx_r = int(np.argmax(R_u))
        idx_t = int(np.argmax(T_u))
        unpol_summary = {
            "peak_reflectivity": R_u[idx_r],
            "peak_reflectivity_wavelength": te_pts[idx_r]["wavelength"],
            "peak_transmittance": T_u[idx_t],
            "peak_transmittance_wavelength": te_pts[idx_t]["wavelength"],
            "R": R_u,
            "T": T_u,
            "A": A_u,
        }

    # Convenience top-level scalars for single polarization / single point
    primary_pol = "TE" if pol_req in ("both", "unpolarized") else pol_req
    primary = pol_summaries[primary_pol]

    # Stopband width estimation (contiguous interval around peak with R >= 0.9) on wavelength sweep
    stopband_info: dict[str, Any] | None = None
    if len(wavelengths) >= 5 and len(angles_rad) == 1:
        R_list = primary["R"]
        if max(R_list) >= 0.9:
            peak_i = int(np.argmax(R_list))
            lo = peak_i
            while lo > 0 and R_list[lo - 1] >= 0.9:
                lo -= 1
            hi = peak_i
            while hi < len(R_list) - 1 and R_list[hi + 1] >= 0.9:
                hi += 1
            stopband_info = {
                "threshold_R": 0.9,
                "wavelength_low": wavelengths[lo],
                "wavelength_high": wavelengths[hi],
                "bandwidth": abs(wavelengths[hi] - wavelengths[lo]),
                "peak_R": R_list[peak_i],
                "peak_wavelength": wavelengths[peak_i],
            }

    lossless_ok = (not is_lossless) or (max_energy_err < 1e-12)
    absorptance_nonnegative = min_absorptance >= -1e-12
    det_ok = (det_checked == 0) or (max_det_err < 1e-10)
    verified = bool(bounds_ok and lossless_ok and absorptance_nonnegative and det_ok)

    out: dict[str, Any] = {
        "ok": True,
        "action": "multilayer_transfer_matrix_tmm",
        "verified": verified,
        "preset_meta": meta,
        "num_layers": len(layers),
        "n_inc": n_inc,
        "n_sub": _cplx_dict(n_sub),
        "is_lossless": is_lossless,
        "polarization_requested": pol_req,
        "wavelengths": wavelengths,
        "angles_deg": [math.degrees(a) for a in angles_rad],
        "peak_reflectivity": primary["peak_reflectivity"],
        "peak_reflectivity_wavelength": primary["peak_reflectivity_wavelength"],
        "peak_transmittance": primary["peak_transmittance"],
        "peak_transmittance_wavelength": primary["peak_transmittance_wavelength"],
        "max_energy_conservation_error": max_energy_err if is_lossless else None,
        "lossless_energy_conserved": lossless_ok if is_lossless else None,
        "min_absorptance": min_absorptance,
        "max_absorptance": max_absorptance,
        "absorptance_nonnegative": absorptance_nonnegative,
        "max_abeles_det_error": max_det_err if det_checked > 0 else None,
        "stopband_R90": stopband_info,
        "by_polarization": pol_summaries,
    }
    if unpol_summary is not None:
        out["unpolarized"] = unpol_summary
    if len(wavelengths) == 1 and len(angles_rad) == 1 and pol_req in ("TE", "TM"):
        pt0 = results_by_pol[pol_req][0]
        out["R"] = pt0["R"]
        out["T"] = pt0["T"]
        out["A"] = pt0["A"]
        out["r"] = pt0["r"]
        out["t"] = pt0["t"]
        out["abeles_matrix"] = pt0["abeles_matrix"]
    return out


# ---------------------------------------------------------------------------
# Action 2: 1D Periodic Photonic Crystal Floquet-Bloch Band Structure
# ---------------------------------------------------------------------------
def _pc_unit_trace_and_deriv(
    cell_layers: list[tuple[float, float]],
    lattice_a: float,
    norm_freq: float,
    alpha: float,
    pol: str,
) -> tuple[float, float, float]:
    """Return (chi, dchi_dOmega, det_error) for 1D lossless periodic unit cell.

    Here norm_freq = Omega = omega * a / (2 * pi * c) = a / lambda_0.
    Each layer tuple is (n_j, d_j). alpha = n_inc * sin(theta) is fixed
    (conserved Snell parameter across layers, with alpha < min(n_j) for propagating
    layers, or evanescent layers handled cleanly in real Abeles form!).
    """
    m11, m12, m21, m22 = 1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j
    d11, d12, d21, d22 = 0.0j, 0.0j, 0.0j, 0.0j

    for nj, dj in cell_layers:
        qj = _physical_sqrt(complex(nj * nj - alpha * alpha, 0.0))
        frac = dj / lattice_a
        # delta = 2 * pi * Omega * q_j * (d_j / a)
        ddelta = 2.0 * math.pi * qj * frac
        delta = ddelta * norm_freq

        if abs(qj) < 1e-14:
            # Grazing limit q_j -> 0
            a11, a22 = 1.0 + 0.0j, 1.0 + 0.0j
            da11, da22 = 0.0j, 0.0j
            if pol == "TE":
                a12 = -1.0j * (2.0 * math.pi * frac) * norm_freq
                da12 = -1.0j * (2.0 * math.pi * frac)
                a21, da21 = 0.0j, 0.0j
            else:
                a12, da12 = 0.0j, 0.0j
                a21 = -1.0j * (nj * nj) * (2.0 * math.pi * frac) * norm_freq
                da21 = -1.0j * (nj * nj) * (2.0 * math.pi * frac)
        else:
            etaj = qj if pol == "TE" else ((nj * nj) / qj)
            cd = np.cos(delta)
            sd = np.sin(delta)
            a11 = complex(cd)
            a12 = complex(-1.0j * sd / etaj)
            a21 = complex(-1.0j * etaj * sd)
            a22 = complex(cd)

            da11 = complex(-sd * ddelta)
            da12 = complex(-1.0j * cd * ddelta / etaj)
            da21 = complex(-1.0j * etaj * cd * ddelta)
            da22 = complex(-sd * ddelta)

        # Product rule: d(M @ A) = dM @ A + M @ dA
        nd11 = (d11 * a11 + d12 * a21) + (m11 * da11 + m12 * da21)
        nd12 = (d11 * a12 + d12 * a22) + (m11 * da12 + m12 * da22)
        nd21 = (d21 * a11 + d22 * a21) + (m21 * da11 + m22 * da21)
        nd22 = (d21 * a12 + d22 * a22) + (m21 * da12 + m22 * da22)

        nm11 = m11 * a11 + m12 * a21
        nm12 = m11 * a12 + m12 * a22
        nm21 = m21 * a11 + m22 * a21
        nm22 = m21 * a12 + m22 * a22

        m11, m12, m21, m22 = nm11, nm12, nm21, nm22
        d11, d12, d21, d22 = nd11, nd12, nd21, nd22

    chi_c = 0.5 * (m11 + m22)
    dchi_c = 0.5 * (d11 + d22)
    det_err = float(abs((m11 * m22 - m12 * m21) - 1.0))
    return float(chi_c.real), float(dchi_c.real), det_err


def _refine_pc_band_edge(
    cell_layers: list[tuple[float, float]],
    lattice_a: float,
    alpha: float,
    pol: str,
    lo: float,
    hi: float,
    target: float,
) -> tuple[float, float]:
    """Bracketed Newton + bisection solving chi(Omega) - target = 0 to < 1e-13."""
    f_lo = _pc_unit_trace_and_deriv(cell_layers, lattice_a, lo, alpha, pol)[0] - target
    f_hi = _pc_unit_trace_and_deriv(cell_layers, lattice_a, hi, alpha, pol)[0] - target
    if abs(f_lo) < 1e-15:
        return lo, abs(f_lo)
    if abs(f_hi) < 1e-15:
        return hi, abs(f_hi)

    a_b, b_b = lo, hi
    fa = f_lo
    x = 0.5 * (a_b + b_b)
    for _ in range(80):
        chi_x, dchi_x, _ = _pc_unit_trace_and_deriv(cell_layers, lattice_a, x, alpha, pol)
        fx = chi_x - target
        if abs(fx) < 1e-14 or abs(b_b - a_b) < 1e-14 * max(1.0, abs(x)):
            return x, abs(fx)
        if (fa <= 0.0 and fx <= 0.0) or (fa >= 0.0 and fx >= 0.0):
            a_b = x
            fa = fx
        else:
            b_b = x
        # Safeguarded Newton step inside (a_b, b_b)
        if abs(dchi_x) > 1e-14:
            x_new = x - fx / dchi_x
            if a_b < x_new < b_b:
                x = x_new
                continue
        x = 0.5 * (a_b + b_b)
    chi_f, _, _ = _pc_unit_trace_and_deriv(cell_layers, lattice_a, x, alpha, pol)
    return x, abs(chi_f - target)


def solve_photonic_crystal_bloch_bands(params: dict[str, Any]) -> dict[str, Any]:
    c_speed = _as_float(params.get("c"), "c", default=C0_M_S, min_val=0.0, strict_min=True)
    pol = _parse_polarization(params.get("polarization"), allow_both=False)
    n_inc = _as_float(params.get("n_inc"), "n_inc", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
    angle_deg = _as_float(params.get("angle_deg"), "angle_deg", default=0.0, min_val=0.0, max_val=90.0, strict_max=True)
    alpha = n_inc * math.sin(math.radians(angle_deg))

    # Build unit cell layers
    cell_layers: list[tuple[float, float]] = []
    if "layers" in params and params["layers"] is not None:
        raw_layers = params["layers"]
        if not isinstance(raw_layers, (list, tuple)) or len(raw_layers) < 1:
            raise ValueError("Parameter 'layers' must be a non-empty list of {n, d} dicts")
        if len(raw_layers) > MAX_PC_CELL_LAYERS:
            raise ValueError(f"Unit cell layers exceed resource cap ({MAX_PC_CELL_LAYERS})")
        for idx, entry in enumerate(raw_layers):
            if not isinstance(entry, dict):
                raise ValueError(f"layers[{idx}] must be a dict")
            nj = _as_float(entry.get("n"), f"layers[{idx}].n", min_val=0.0, strict_min=True, max_val=100.0)
            dj = _as_float(entry.get("d"), f"layers[{idx}].d", min_val=0.0, strict_min=True, max_val=1.0e12)
            cell_layers.append((nj, dj))
    else:
        n1 = _as_float(params.get("n1"), "n1", default=3.5, min_val=0.0, strict_min=True, max_val=100.0)
        n2 = _as_float(params.get("n2"), "n2", default=1.5, min_val=0.0, strict_min=True, max_val=100.0)
        # Default to quarter-wave balanced bilayer (n1*d1 = n2*d2) with lattice_a = 1.0
        default_d1 = n2 / (n1 + n2)
        default_d2 = n1 / (n1 + n2)
        d1 = _as_float(params.get("d1"), "d1", default=default_d1, min_val=0.0, strict_min=True, max_val=1.0e12)
        d2 = _as_float(params.get("d2"), "d2", default=default_d2, min_val=0.0, strict_min=True, max_val=1.0e12)
        cell_layers = [(n1, d1), (n2, d2)]

    lattice_a = sum(d for _, d in cell_layers)
    if lattice_a <= 0.0:
        raise ValueError("Unit cell lattice constant a must be positive")

    # Exact long-wavelength (Omega -> 0) Rytov effective index (normal incidence)
    avg_eps = sum((n * n) * (d / lattice_a) for n, d in cell_layers)
    n_eff_long_wavelength_normal = math.sqrt(avg_eps)

    # Check if bilayer is quarter-wave balanced (n1*d1 == n2*d2) at normal incidence
    is_qw_bilayer = False
    analytic_qw_gap_midgap: float | None = None
    analytic_qw_mid_omega: float | None = None
    if len(cell_layers) == 2 and abs(alpha) < 1e-14:
        (n1, d1), (n2, d2) = cell_layers
        if abs(n1 * d1 - n2 * d2) <= 1e-10 * (n1 * d1 + n2 * d2):
            is_qw_bilayer = True
            analytic_qw_gap_midgap = (4.0 / math.pi) * math.asin(abs(n1 - n2) / (n1 + n2))
            # First gap center: delta_1 = delta_2 = pi/2 -> 2*pi*Omega*(n1*d1/a) = pi/2
            analytic_qw_mid_omega = lattice_a / (4.0 * n1 * d1)

    omega_min = _as_float(params.get("norm_freq_min"), "norm_freq_min", default=1e-4, min_val=0.0, strict_min=True)
    omega_max = _as_float(params.get("norm_freq_max"), "norm_freq_max", default=1.0, min_val=0.0, strict_min=True)
    if omega_max <= omega_min:
        raise ValueError("norm_freq_max must be strictly greater than norm_freq_min")
    num_points = _as_int(params.get("num_points"), "num_points", default=601, min_val=11, max_val=MAX_PC_FREQ_POINTS)

    omegas = np.linspace(omega_min, omega_max, num_points)
    chis = np.empty(num_points, dtype=np.float64)
    dchis = np.empty(num_points, dtype=np.float64)
    max_det_err = 0.0

    for i, om in enumerate(omegas):
        chi_i, dchi_i, derr = _pc_unit_trace_and_deriv(cell_layers, lattice_a, float(om), alpha, pol)
        chis[i] = chi_i
        dchis[i] = dchi_i
        if derr > max_det_err:
            max_det_err = derr

    # Locate exact band edges where |chi(Omega)| crosses 1
    edges: list[dict[str, Any]] = []
    max_edge_res = 0.0
    for i in range(num_points - 1):
        c0, c1 = float(chis[i]), float(chis[i + 1])
        o0, o1 = float(omegas[i]), float(omegas[i + 1])
        for target in (-1.0, 1.0):
            g0 = c0 - target
            g1 = c1 - target
            if g0 == 0.0:
                edges.append({"norm_freq": o0, "target": target, "residual": 0.0})
            elif (g0 < 0.0 < g1) or (g0 > 0.0 > g1):
                root, res = _refine_pc_band_edge(cell_layers, lattice_a, alpha, pol, o0, o1, target)
                max_edge_res = max(max_edge_res, res)
                edges.append({"norm_freq": root, "target": target, "residual": res})

    # Deduplicate near-identical edges and sort
    edges.sort(key=lambda e: e["norm_freq"])
    clean_edges: list[dict[str, Any]] = []
    for e in edges:
        if not clean_edges or abs(e["norm_freq"] - clean_edges[-1]["norm_freq"]) > 1e-10:
            clean_edges.append(e)

    # Partition [omega_min, omega_max] by clean_edges into passbands and bandgaps
    breakpoints = [omega_min] + [e["norm_freq"] for e in clean_edges] + [omega_max]
    bandgaps: list[dict[str, Any]] = []
    passbands: list[dict[str, Any]] = []
    passband_idx = 0

    for k in range(len(breakpoints) - 1):
        seg_lo = breakpoints[k]
        seg_hi = breakpoints[k + 1]
        if seg_hi - seg_lo < 1e-12:
            continue
        mid = 0.5 * (seg_lo + seg_hi)
        chi_mid, _, _ = _pc_unit_trace_and_deriv(cell_layers, lattice_a, mid, alpha, pol)
        if abs(chi_mid) > 1.0 + 1e-12:
            # Sample inside bandgap to find peak |chi| and peak Bloch decay kappa_B * a
            sub_grid = np.linspace(seg_lo, seg_hi, 33)
            sub_chis = [abs(_pc_unit_trace_and_deriv(cell_layers, lattice_a, float(s), alpha, pol)[0]) for s in sub_grid]
            peak_abs_chi = max(sub_chis)
            peak_kappa_a = math.acosh(max(1.0, peak_abs_chi))
            om_mid = 0.5 * (seg_lo + seg_hi)
            om_width = seg_hi - seg_lo
            gap_ratio = om_width / om_mid if om_mid > 0.0 else 0.0
            brillouin_edge = "zone_boundary_Ka_pi" if chi_mid < -1.0 else "zone_center_Ka_0"
            bandgaps.append(
                {
                    "gap_index": len(bandgaps) + 1,
                    "norm_freq_low": seg_lo,
                    "norm_freq_high": seg_hi,
                    "norm_freq_mid": om_mid,
                    "width": om_width,
                    "gap_midgap_ratio": gap_ratio,
                    "max_abs_half_trace": peak_abs_chi,
                    "peak_bloch_decay_kappa_a": peak_kappa_a,
                    "brillouin_location": brillouin_edge,
                    "freq_low_hz": seg_lo * c_speed / lattice_a,
                    "freq_high_hz": seg_hi * c_speed / lattice_a,
                    "is_interior_complete": bool(seg_lo > omega_min + 1e-11 and seg_hi < omega_max - 1e-11),
                }
            )
        else:
            passband_idx += 1
            # Compute mid-band group velocity and effective index
            chi_m, dchi_m, _ = _pc_unit_trace_and_deriv(cell_layers, lattice_a, mid, alpha, pol)
            ka_m = math.acos(max(-1.0, min(1.0, chi_m)))
            sin_ka = math.sin(ka_m)
            vg_over_c = abs(2.0 * math.pi * sin_ka / dchi_m) if abs(dchi_m) > 1e-15 else 0.0
            passbands.append(
                {
                    "band_index": passband_idx,
                    "norm_freq_low": seg_lo,
                    "norm_freq_high": seg_hi,
                    "width": seg_hi - seg_lo,
                    "mid_Ka_rad": ka_m,
                    "mid_vg_over_c": vg_over_c,
                    "mid_group_index": (1.0 / vg_over_c) if vg_over_c > 1e-15 else None,
                }
            )

    # Compute dispersion arrays across grid
    Ka_real = np.zeros(num_points, dtype=np.float64)
    Ka_imag = np.zeros(num_points, dtype=np.float64)
    vg_over_c_arr = np.zeros(num_points, dtype=np.float64)
    in_gap = np.zeros(num_points, dtype=bool)

    for i in range(num_points):
        c_val = float(chis[i])
        dc_val = float(dchis[i])
        if abs(c_val) <= 1.0:
            ka = math.acos(max(-1.0, min(1.0, c_val)))
            Ka_real[i] = ka
            Ka_imag[i] = 0.0
            sin_ka = math.sin(ka)
            vg_over_c_arr[i] = abs(2.0 * math.pi * sin_ka / dc_val) if abs(dc_val) > 1e-15 else 0.0
        else:
            in_gap[i] = True
            Ka_real[i] = math.pi if c_val < -1.0 else 0.0
            Ka_imag[i] = math.acosh(abs(c_val))
            vg_over_c_arr[i] = 0.0

    # Verify low-frequency effective refractive index against exact Rytov limit (at normal incidence)
    om_probe = min(1e-4, 0.01 * omega_min) if omega_min > 0.0 else 1e-4
    chi_probe, dchi_probe, _ = _pc_unit_trace_and_deriv(cell_layers, lattice_a, om_probe, alpha, pol)
    n_eff_probe: float | None = None
    rytov_rel_err: float | None = None
    if abs(chi_probe) < 1.0:
        ka_probe = math.acos(max(-1.0, min(1.0, chi_probe)))
        n_eff_probe = ka_probe / (2.0 * math.pi * om_probe)
        if abs(alpha) < 1e-14:
            rytov_rel_err = abs(n_eff_probe - n_eff_long_wavelength_normal) / n_eff_long_wavelength_normal

    # Optional user query points
    query_results: list[dict[str, Any]] = []
    if "query_norm_freqs" in params and params["query_norm_freqs"] is not None:
        q_freqs = _as_float_list(
            params["query_norm_freqs"],
            "query_norm_freqs",
            min_len=1,
            max_len=256,
            min_val=0.0,
            strict_min=True,
        )
        for qom in q_freqs:
            cq, dcq, dq_err = _pc_unit_trace_and_deriv(cell_layers, lattice_a, qom, alpha, pol)
            if abs(cq) <= 1.0:
                ka_q = math.acos(max(-1.0, min(1.0, cq)))
                vg_q = abs(2.0 * math.pi * math.sin(ka_q) / dcq) if abs(dcq) > 1e-15 else 0.0
                query_results.append(
                    {
                        "norm_freq": qom,
                        "half_trace": cq,
                        "in_bandgap": False,
                        "Ka_real": ka_q,
                        "Ka_imag": 0.0,
                        "vg_over_c": vg_q,
                        "group_index": (1.0 / vg_q) if vg_q > 1e-15 else None,
                        "reduced_phase_index": ka_q / (2.0 * math.pi * qom),
                        "det_M_error": dq_err,
                    }
                )
            else:
                query_results.append(
                    {
                        "norm_freq": qom,
                        "half_trace": cq,
                        "in_bandgap": True,
                        "Ka_real": math.pi if cq < -1.0 else 0.0,
                        "Ka_imag": math.acosh(abs(cq)),
                        "vg_over_c": 0.0,
                        "group_index": None,
                        "reduced_phase_index": None,
                        "det_M_error": dq_err,
                    }
                )

    # Quarter-wave exact analytic comparison on first complete interior bandgap
    qw_analytic_err: float | None = None
    if is_qw_bilayer and analytic_qw_gap_midgap is not None and analytic_qw_gap_midgap > 0.0 and bandgaps:
        first_gap = bandgaps[0]
        if first_gap["is_interior_complete"]:
            qw_analytic_err = abs(first_gap["gap_midgap_ratio"] - analytic_qw_gap_midgap)

    verified = bool(
        max_det_err < 1e-11
        and max_edge_res < 1e-11
        and (rytov_rel_err is None or rytov_rel_err < 1e-4)
        and (qw_analytic_err is None or qw_analytic_err < 1e-10)
    )

    return {
        "ok": True,
        "action": "photonic_crystal_bloch_bands",
        "verified": verified,
        "lattice_constant_a": lattice_a,
        "unit_cell_layers": [{"n": n, "d": d, "fill_fraction": d / lattice_a} for n, d in cell_layers],
        "polarization": pol,
        "angle_deg": angle_deg,
        "n_eff_long_wavelength_rytov": n_eff_long_wavelength_normal if abs(alpha) < 1e-14 else None,
        "n_eff_low_freq_numerical": n_eff_probe,
        "rytov_limit_rel_error": rytov_rel_err,
        "is_quarter_wave_bilayer": is_qw_bilayer,
        "analytic_qw_gap_midgap_ratio": analytic_qw_gap_midgap,
        "analytic_qw_first_mid_norm_freq": analytic_qw_mid_omega,
        "qw_gap_midgap_error": qw_analytic_err,
        "num_bandgaps": len(bandgaps),
        "num_passbands": len(passbands),
        "bandgaps": bandgaps,
        "passbands": passbands,
        "max_unit_matrix_det_error": max_det_err,
        "max_band_edge_residual": max_edge_res,
        "query_results": query_results,
        "dispersion_curve": {
            "norm_freqs": omegas.tolist(),
            "half_trace": chis.tolist(),
            "Ka_real": Ka_real.tolist(),
            "Ka_imag": Ka_imag.tolist(),
            "vg_over_c": vg_over_c_arr.tolist(),
            "in_bandgap": in_gap.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Action 3: Exact Complex-Angle Fresnel, Brewster, TIR & Goos-Hanchen Solver
# ---------------------------------------------------------------------------
def _fresnel_single_angle(
    n1: float,
    n2_cplx: complex,
    theta_rad: float,
    wavelength: float,
    verify_gh_fd: bool = False,
) -> dict[str, Any]:
    """Exact complex-angle Fresnel amplitudes, powers, TIR phases, penetration depth & Goos-Hanchen."""
    sin_i = math.sin(theta_rad)
    cos_i = math.cos(theta_rad)
    if cos_i <= 1e-15:
        raise ValueError("Incident angle must be strictly less than 90 degrees")

    q1 = n1 * cos_i
    alpha = n1 * sin_i
    q2 = _physical_sqrt(n2_cplx * n2_cplx - alpha * alpha)
    sin_t = complex(alpha, 0.0) / n2_cplx
    cos_t = q2 / n2_cplx

    # Exact s (TE) Fresnel amplitudes
    r_s = (q1 - q2) / (q1 + q2)
    t_s = (2.0 * q1) / (q1 + q2)

    # Exact p (TM) Fresnel amplitudes (Born & Wolf / Griffiths convention: r_p = (n2*cos_i - n1*cos_t)/(n2*cos_i + n1*cos_t))
    denom_p = n2_cplx * n2_cplx * q1 + n1 * n1 * q2
    r_p = (n2_cplx * n2_cplx * q1 - n1 * n1 * q2) / denom_p
    t_p = (2.0 * n1 * n2_cplx * q1) / denom_p

    # Exact power reflectances & transmittances
    R_s = float(abs(r_s) ** 2)
    R_p = float(abs(r_p) ** 2)
    T_s = float((q2.real / q1) * (abs(t_s) ** 2)) if q2.real > 0.0 else 0.0

    # Exact TM power transmittance (valid for BOTH lossless and lossy n2!)
    if abs(q2) < 1e-15:
        T_p = 0.0
    else:
        eta2_p = (n2_cplx * n2_cplx) / q2
        eta1_p = (n1 * n1) / q1
        t_u_p = (cos_t / cos_i) * t_p
        T_p = float((eta2_p.real / eta1_p) * (abs(t_u_p) ** 2)) if eta2_p.real > 0.0 else 0.0

    R_unpol = 0.5 * (R_s + R_p)
    T_unpol = 0.5 * (T_s + T_p)

    # Exact interface flux conservation residuals (hold for lossless AND absorbing semi-infinite medium 2!)
    err_s = abs(R_s + T_s - 1.0)
    err_p = abs(R_p + T_p - 1.0)
    # Boundary amplitude identities: 1 + r_s == t_s and n1*(1 + r_p) == n2*t_p
    bc_err_s = float(abs((1.0 + r_s) - t_s))
    bc_err_p = float(abs(n1 * (1.0 + r_p) - n2_cplx * t_p))

    # TIR, evanescent penetration depth & Artmann Goos-Hanchen shift
    is_lossless = n2_cplx.imag == 0.0
    n2_r = n2_cplx.real
    is_tir = bool(is_lossless and n1 > n2_r and alpha > n2_r + 1e-15)
    at_critical = bool(is_lossless and n1 > n2_r and abs(alpha - n2_r) <= 1e-15)

    k0 = 2.0 * math.pi / wavelength
    k1 = k0 * n1
    gamma_evan = float(k0 * q2.imag)  # 1/m (or 1/length unit)
    pen_depth_field: float | None = None
    pen_depth_intensity: float | None = None
    pen_depth_over_lambda: float | None = None
    if gamma_evan > 1e-15:
        pen_depth_field = 1.0 / gamma_evan
        pen_depth_intensity = 0.5 / gamma_evan
        pen_depth_over_lambda = pen_depth_field / wavelength

    gh_s: float | None = None
    gh_p: float | None = None
    gh_s_over_lam: float | None = None
    gh_p_over_lam: float | None = None
    gh_fd_rel_err_s: float | None = None
    gh_fd_rel_err_p: float | None = None
    phi_s = float(math.atan2(r_s.imag, r_s.real))
    phi_p = float(math.atan2(r_p.imag, r_p.real))
    delta_phi_sp = phi_s - phi_p

    if is_tir:
        n_rel = n2_r / n1
        beta = math.sqrt(sin_i * sin_i - n_rel * n_rel)
        # Artmann exact closed-form Goos-Hanchen shifts
        gh_s = 2.0 * (1.0 / gamma_evan) * math.tan(theta_rad)
        denom_artmann = (sin_i * sin_i) / (n_rel * n_rel) - (cos_i * cos_i)
        gh_p = gh_s / denom_artmann
        gh_s_over_lam = gh_s / wavelength
        gh_p_over_lam = gh_p / wavelength

        if verify_gh_fd:
            # Independent numerical check: Delta_GH = -(1 / (k1 * cos_i)) * d(phi)/d(theta)
            theta_c = math.asin(n_rel)
            eps_th = min(1e-6, 0.1 * (theta_rad - theta_c), 0.1 * (math.pi / 2.0 - theta_rad))
            if eps_th > 1e-12:
                def _tir_phases(th: float) -> tuple[float, float]:
                    b = math.sqrt(math.sin(th) ** 2 - n_rel ** 2)
                    c = math.cos(th)
                    return -2.0 * math.atan2(b, c), -2.0 * math.atan2(b, n_rel * n_rel * c)

                ps_p, pp_p = _tir_phases(theta_rad + eps_th)
                ps_m, pp_m = _tir_phases(theta_rad - eps_th)
                gh_s_fd = -(ps_p - ps_m) / (2.0 * eps_th * k1 * cos_i)
                gh_p_fd = -(pp_p - pp_m) / (2.0 * eps_th * k1 * cos_i)
                gh_fd_rel_err_s = abs(gh_s_fd - gh_s) / max(abs(gh_s), 1e-30)
                gh_fd_rel_err_p = abs(gh_p_fd - gh_p) / max(abs(gh_p), 1e-30)

    return {
        "angle_deg": float(math.degrees(theta_rad)),
        "angle_rad": float(theta_rad),
        "sin_theta_t": _cplx_dict(sin_t),
        "cos_theta_t": _cplx_dict(cos_t),
        "r_s": _cplx_dict(r_s),
        "t_s": _cplx_dict(t_s),
        "r_p": _cplx_dict(r_p),
        "t_p": _cplx_dict(t_p),
        "R_s": R_s,
        "T_s": T_s,
        "R_p": R_p,
        "T_p": T_p,
        "R_unpol": R_unpol,
        "T_unpol": T_unpol,
        "energy_error_s": err_s,
        "energy_error_p": err_p,
        "bc_identity_error_s": bc_err_s,
        "bc_identity_error_p": bc_err_p,
        "is_tir": is_tir,
        "at_critical_angle": at_critical,
        "reflection_phase_s_rad": phi_s,
        "reflection_phase_p_rad": phi_p,
        "phase_retardance_s_minus_p_rad": delta_phi_sp,
        "evanescent_decay_constant_gamma": gamma_evan,
        "penetration_depth_field_1_over_e": pen_depth_field,
        "penetration_depth_intensity_1_over_e": pen_depth_intensity,
        "penetration_depth_over_lambda": pen_depth_over_lambda,
        "goos_hanchen_shift_s": gh_s,
        "goos_hanchen_shift_p": gh_p,
        "goos_hanchen_shift_s_over_lambda": gh_s_over_lam,
        "goos_hanchen_shift_p_over_lambda": gh_p_over_lam,
        "goos_hanchen_fd_rel_error_s": gh_fd_rel_err_s,
        "goos_hanchen_fd_rel_error_p": gh_fd_rel_err_p,
    }


def _find_pseudo_brewster_angle(n1: float, n2_cplx: complex) -> tuple[float, float]:
    """Golden-section search on (0, pi/2) for the exact minimum of R_p(theta)."""
    def _rp(th: float) -> float:
        q1 = n1 * math.cos(th)
        alpha = n1 * math.sin(th)
        q2 = _physical_sqrt(n2_cplx * n2_cplx - alpha * alpha)
        denom = n2_cplx * n2_cplx * q1 + n1 * n1 * q2
        rp = (n2_cplx * n2_cplx * q1 - n1 * n1 * q2) / denom
        return float(abs(rp) ** 2)

    # Coarse scan to bracket global minimum safely
    grid = np.linspace(1e-6, math.pi / 2.0 - 1e-6, 181)
    vals = [_rp(float(t)) for t in grid]
    idx = int(np.argmin(vals))
    a = float(grid[max(0, idx - 1)])
    b = float(grid[min(len(grid) - 1, idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = _rp(c), _rp(d)
    for _ in range(90):
        if abs(b - a) < 1e-14:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _rp(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _rp(d)
    th_opt = 0.5 * (a + b)
    return th_opt, _rp(th_opt)


def solve_fresnel_brewster_tir_solver(params: dict[str, Any]) -> dict[str, Any]:
    n1 = _as_float(params.get("n1"), "n1", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
    n2_r = _as_float(params.get("n2"), "n2", default=1.5, min_val=0.0, max_val=1000.0)
    k2 = _as_float(params.get("k2"), "k2", default=0.0, min_val=0.0, max_val=1000.0)
    if n2_r == 0.0 and k2 == 0.0:
        raise ValueError("Medium 2 complex refractive index cannot be 0 + 0j")
    n2_cplx = complex(n2_r, k2)
    wavelength = _as_float(params.get("wavelength"), "wavelength", default=632.8e-9, min_val=0.0, strict_min=True)
    verify_gh_fd = _as_bool(params.get("verify_goos_hanchen_fd"), "verify_goos_hanchen_fd", default=True)

    # Angle(s) to evaluate
    if "angles_deg" in params and params["angles_deg"] is not None:
        angles_deg = _as_float_list(
            params["angles_deg"],
            "angles_deg",
            min_len=1,
            max_len=MAX_FRESNEL_ANGLES,
            min_val=0.0,
            max_val=90.0,
            strict_max=True,
        )
        angles_rad = [math.radians(a) for a in angles_deg]
    elif "angle_rad" in params and params["angle_rad"] is not None:
        a_rad = _as_float(params.get("angle_rad"), "angle_rad", min_val=0.0, max_val=math.pi / 2.0, strict_max=True)
        angles_rad = [a_rad]
    else:
        a_deg = _as_float(params.get("angle_deg"), "angle_deg", default=45.0, min_val=0.0, max_val=90.0, strict_max=True)
        angles_rad = [math.radians(a_deg)]

    is_lossless = k2 == 0.0

    # Exact Brewster angle verification (lossless) or pseudo-Brewster angle (lossy)
    brewster_rad: float | None = None
    brewster_deg: float | None = None
    rp_at_brewster: float | None = None
    brewster_orthogonality_err: float | None = None
    pseudo_brewster_deg: float | None = None
    rp_at_pseudo_brewster: float | None = None

    if is_lossless and n2_r > 0.0:
        brewster_rad = math.atan(n2_r / n1)
        brewster_deg = math.degrees(brewster_rad)
        pt_b = _fresnel_single_angle(n1, n2_cplx, brewster_rad, wavelength, verify_gh_fd=False)
        rp_at_brewster = pt_b["R_p"]
        theta_t_b = math.asin(min(1.0, (n1 / n2_r) * math.sin(brewster_rad)))
        brewster_orthogonality_err = abs((brewster_rad + theta_t_b) - math.pi / 2.0)
    else:
        th_pb, rp_pb = _find_pseudo_brewster_angle(n1, n2_cplx)
        pseudo_brewster_deg = math.degrees(th_pb)
        rp_at_pseudo_brewster = rp_pb

    # Exact TIR critical angle (when lossless & n1 > n2)
    has_tir = bool(is_lossless and n1 > n2_r and n2_r > 0.0)
    critical_rad: float | None = math.asin(n2_r / n1) if has_tir else None
    critical_deg: float | None = math.degrees(critical_rad) if critical_rad is not None else None

    points = [_fresnel_single_angle(n1, n2_cplx, th, wavelength, verify_gh_fd=verify_gh_fd) for th in angles_rad]
    max_energy_err = max(max(p["energy_error_s"], p["energy_error_p"]) for p in points)
    max_bc_err = max(max(p["bc_identity_error_s"], p["bc_identity_error_p"]) for p in points)
    gh_errs = [
        e
        for p in points
        for e in (p["goos_hanchen_fd_rel_error_s"], p["goos_hanchen_fd_rel_error_p"])
        if e is not None
    ]
    max_gh_fd_err = max(gh_errs) if gh_errs else None

    tir_ok = all(
        (not p["is_tir"]) or (abs(p["R_s"] - 1.0) < 1e-12 and abs(p["R_p"] - 1.0) < 1e-12 and p["T_s"] == 0.0 and p["T_p"] == 0.0)
        for p in points
    )
    brewster_ok = (rp_at_brewster is None) or (rp_at_brewster < 1e-24 and (brewster_orthogonality_err or 0.0) < 1e-13)
    gh_ok = (max_gh_fd_err is None) or (max_gh_fd_err < 1e-5)

    verified = bool(max_energy_err < 1e-12 and max_bc_err < 1e-12 and tir_ok and brewster_ok and gh_ok)

    out: dict[str, Any] = {
        "ok": True,
        "action": "fresnel_brewster_tir_solver",
        "verified": verified,
        "n1": n1,
        "n2": _cplx_dict(n2_cplx),
        "is_lossless": is_lossless,
        "wavelength": wavelength,
        "brewster_angle_deg": brewster_deg,
        "brewster_angle_rad": brewster_rad,
        "R_p_at_brewster": rp_at_brewster,
        "brewster_orthogonality_error_rad": brewster_orthogonality_err,
        "pseudo_brewster_angle_deg": pseudo_brewster_deg,
        "R_p_at_pseudo_brewster": rp_at_pseudo_brewster,
        "has_tir": has_tir,
        "critical_angle_deg": critical_deg,
        "critical_angle_rad": critical_rad,
        "max_energy_conservation_error": max_energy_err,
        "max_boundary_identity_error": max_bc_err,
        "max_goos_hanchen_fd_rel_error": max_gh_fd_err,
        "points": points,
    }
    if len(points) == 1:
        p0 = points[0]
        for k in (
            "angle_deg",
            "r_s",
            "t_s",
            "r_p",
            "t_p",
            "R_s",
            "T_s",
            "R_p",
            "T_p",
            "R_unpol",
            "T_unpol",
            "is_tir",
            "reflection_phase_s_rad",
            "reflection_phase_p_rad",
            "phase_retardance_s_minus_p_rad",
            "evanescent_decay_constant_gamma",
            "penetration_depth_field_1_over_e",
            "penetration_depth_intensity_1_over_e",
            "penetration_depth_over_lambda",
            "goos_hanchen_shift_s",
            "goos_hanchen_shift_p",
            "goos_hanchen_shift_s_over_lambda",
            "goos_hanchen_shift_p_over_lambda",
        ):
            out[k] = p0[k]
    return out


# ---------------------------------------------------------------------------
# Action 4: Acoustic/Microwave Waveguides (Exact Pure-NumPy Bessel Roots) &
#           Room / Cavity / Helmholtz Resonance Eigenfrequencies
# ---------------------------------------------------------------------------
def _bessel_j_and_deriv(m: int, x: float) -> tuple[float, float, float]:
    """Machine-precision J_m(x), J'_m(x), J''_m(x) via Miller downward recurrence (ZERO SciPy)."""
    if m < 0:
        raise ValueError("Bessel order m must be >= 0")
    if x < 0.0:
        raise ValueError("Bessel argument x must be >= 0")

    if x == 0.0:
        j0 = 1.0 if m == 0 else 0.0
        jp0 = 0.5 if m == 1 else 0.0
        jpp0 = -0.5 if m == 0 else (0.25 if m == 2 else 0.0)
        return j0, jp0, jpp0

    if x < 1e-4:
        # Exact rapidly convergent power series for tiny x
        def _series_j(order: int, xv: float) -> float:
            half_x = 0.5 * xv
            term = (half_x ** order) / math.factorial(order)
            s = term
            x2 = -half_x * half_x
            for k in range(1, 25):
                term *= x2 / (k * (order + k))
                s += term
                if abs(term) <= abs(s) * 1e-17:
                    break
            return s

        jm = _series_j(m, x)
        jm_p1 = _series_j(m + 1, x)
        if m == 0:
            jpm = -jm_p1
        else:
            jm_m1 = _series_j(m - 1, x)
            jpm = 0.5 * (jm_m1 - jm_p1)
        jppm = -(jpm / x) - (1.0 - (m * m) / (x * x)) * jm
        return jm, jpm, jppm

    # Miller's downward recurrence: unconditionally stable for all x > 0
    m_need = m + 1
    n_start = max(m_need, int(math.ceil(x))) + 45 + int(math.ceil(2.5 * math.sqrt(x)))
    # Ensure n_start is even for clean even-index normalization J_0 + 2*sum J_{2k} = 1
    if n_start % 2 == 1:
        n_start += 1

    y_next = 0.0
    y_curr = 1.0e-30
    even_sum = 0.0

    vals: dict[int, float] = {}
    targets = {0, m, m + 1}
    if m > 0:
        targets.add(m - 1)

    for k in range(n_start, 0, -1):
        if k in targets:
            vals[k] = y_curr
        if k % 2 == 0:
            even_sum += y_curr
        y_prev = (2.0 * k / x) * y_curr - y_next
        y_next = y_curr
        y_curr = y_prev
        if abs(y_curr) > 1.0e100:
            scale = 1.0e-100
            y_curr *= scale
            y_next *= scale
            even_sum *= scale
            for tk in list(vals.keys()):
                vals[tk] *= scale

    vals[0] = y_curr
    norm = vals[0] + 2.0 * even_sum
    jm = vals[m] / norm
    jm_p1 = vals[m + 1] / norm
    if m == 0:
        jpm = -jm_p1
    else:
        jm_m1 = vals[m - 1] / norm
        jpm = 0.5 * (jm_m1 - jm_p1)
    jppm = -(jpm / x) - (1.0 - (m * m) / (x * x)) * jm
    return jm, jpm, jppm


def _bessel_positive_roots(m: int, count: int, *, derivative: bool) -> list[tuple[float, float]]:
    """Find the first `count` strictly positive roots of J_m(x)=0 or J'_m(x)=0 to <1e-14."""
    if m < 0 or m > MAX_BESSEL_ORDER:
        raise ValueError(f"Bessel order m must be in [0, {MAX_BESSEL_ORDER}]")
    if count < 1 or count > MAX_BESSEL_ROOT_INDEX:
        raise ValueError(f"Bessel root index p must be in [1, {MAX_BESSEL_ROOT_INDEX}]")

    # For m=0, J'_0(x) = -J_1(x), so positive roots of J'_0 are exact positive roots of J_1!
    if derivative and m == 0:
        raw = _bessel_positive_roots(1, count, derivative=False)
        out0: list[tuple[float, float]] = []
        for r, _ in raw:
            _, jp0, _ = _bessel_j_and_deriv(0, r)
            out0.append((r, abs(jp0)))
        return out0

    def _eval(xv: float) -> tuple[float, float]:
        jm, jpm, jppm = _bessel_j_and_deriv(m, xv)
        return (jpm, jppm) if derivative else (jm, jpm)

    roots: list[tuple[float, float]] = []
    # Lower bound: for m >= 1, first positive root of J'_m is > m (and > 1.84 for m=1)
    x_prev = max(0.05, float(m) - 0.15) if m >= 1 else 0.1
    f_prev, _ = _eval(x_prev)
    step = 0.25
    max_x = float(m) + (count + 5) * math.pi + 25.0

    x_curr = x_prev
    while len(roots) < count and x_curr < max_x:
        x_curr = x_prev + step
        f_curr, _ = _eval(x_curr)
        if f_prev == 0.0:
            roots.append((x_prev, 0.0))
        elif (f_prev < 0.0 < f_curr) or (f_prev > 0.0 > f_curr):
            # Safeguarded Newton + bisection inside [x_prev, x_curr]
            a_b, b_b = x_prev, x_curr
            fa = f_prev
            xr = 0.5 * (a_b + b_b)
            for _ in range(80):
                fx, dfx = _eval(xr)
                if abs(fx) < 1e-15 or abs(b_b - a_b) < 1e-15 * max(1.0, xr):
                    break
                if (fa <= 0.0 and fx <= 0.0) or (fa >= 0.0 and fx >= 0.0):
                    a_b, fa = xr, fx
                else:
                    b_b = xr
                if abs(dfx) > 1e-15:
                    xn = xr - fx / dfx
                    if a_b < xn < b_b:
                        xr = xn
                        continue
                xr = 0.5 * (a_b + b_b)
            res = abs(_eval(xr)[0])
            roots.append((xr, res))
        x_prev, f_prev = x_curr, f_curr

    if len(roots) < count:
        raise ValueError(f"Failed to locate {count} Bessel roots for m={m}")
    return roots


def _waveguide_dispersion_at_freq(
    f: float,
    fc: float,
    c: float,
    eta_med: float,
    mode_kind: str,
) -> dict[str, Any]:
    """Evaluate exact propagating / evanescent waveguide dispersion at frequency f."""
    k = 2.0 * math.pi * f / c
    kc = 2.0 * math.pi * fc / c
    lam0 = c / f

    if f > fc * (1.0 + 1e-14):
        ratio = fc / f
        rad = math.sqrt(max(0.0, 1.0 - ratio * ratio))
        beta = k * rad
        lam_g = lam0 / rad
        v_p = c / rad
        v_g = c * rad
        vp_vg_rel_err = abs(v_p * v_g - c * c) / (c * c)
        if mode_kind == "TE":
            z_wave: float | None = eta_med / rad
        elif mode_kind == "TM":
            z_wave = eta_med * rad
        else:
            z_wave = None
        return {
            "frequency_hz": f,
            "cutoff_frequency_hz": fc,
            "regime": "propagating",
            "is_propagating": True,
            "beta_rad_per_m": beta,
            "alpha_np_per_m": 0.0,
            "attenuation_db_per_m": 0.0,
            "evanescent_decay_length_m": None,
            "free_space_wavelength_m": lam0,
            "guide_wavelength_m": lam_g,
            "phase_velocity_m_s": v_p,
            "group_velocity_m_s": v_g,
            "vp_times_vg": v_p * v_g,
            "c_squared": c * c,
            "vp_vg_c2_rel_error": vp_vg_rel_err,
            "wave_impedance_ohm": z_wave,
        }
    if f < fc * (1.0 - 1e-14):
        alpha = math.sqrt(max(0.0, kc * kc - k * k))
        alpha_db = 20.0 * math.log10(math.e) * alpha
        return {
            "frequency_hz": f,
            "cutoff_frequency_hz": fc,
            "regime": "evanescent",
            "is_propagating": False,
            "beta_rad_per_m": 0.0,
            "alpha_np_per_m": alpha,
            "attenuation_db_per_m": alpha_db,
            "evanescent_decay_length_m": (1.0 / alpha) if alpha > 0.0 else None,
            "free_space_wavelength_m": lam0,
            "guide_wavelength_m": None,
            "phase_velocity_m_s": None,
            "group_velocity_m_s": 0.0,
            "vp_times_vg": None,
            "c_squared": c * c,
            "vp_vg_c2_rel_error": None,
            "wave_impedance_ohm": None,
        }
    return {
        "frequency_hz": f,
        "cutoff_frequency_hz": fc,
        "regime": "cutoff",
        "is_propagating": False,
        "beta_rad_per_m": 0.0,
        "alpha_np_per_m": 0.0,
        "attenuation_db_per_m": 0.0,
        "evanescent_decay_length_m": None,
        "free_space_wavelength_m": lam0,
        "guide_wavelength_m": None,
        "phase_velocity_m_s": None,
        "group_velocity_m_s": 0.0,
        "vp_times_vg": None,
        "c_squared": c * c,
        "vp_vg_c2_rel_error": None,
        "wave_impedance_ohm": None,
    }


def solve_acoustic_waveguide_and_helmholtz(params: dict[str, Any]) -> dict[str, Any]:
    op = _as_str(params.get("op"), "op", default="waveguide").lower()
    medium = _as_str(params.get("medium"), "medium", default="electromagnetic").lower()
    if medium not in ("electromagnetic", "em", "microwave", "acoustic"):
        raise ValueError(f"Invalid medium '{medium}'; expected electromagnetic or acoustic")
    is_acoustic = medium == "acoustic"

    if op == "helmholtz":
        c_s = _as_float(
            params.get("c", params.get("wave_speed")),
            "c",
            default=AIR_SOUND_SPEED_M_S,
            min_val=0.0,
            strict_min=True,
        )
        rho = _as_float(params.get("density"), "density", default=AIR_DENSITY_KG_M3, min_val=0.0, strict_min=True)
        V = _as_float(params.get("volume"), "volume", min_val=0.0, strict_min=True)
        L_neck = _as_float(params.get("neck_length"), "neck_length", default=0.0, min_val=0.0)

        if "neck_radius" in params and params["neck_radius"] is not None:
            r_neck = _as_float(params.get("neck_radius"), "neck_radius", min_val=0.0, strict_min=True)
            S_neck = math.pi * r_neck * r_neck
        elif "neck_area" in params and params["neck_area"] is not None:
            S_neck = _as_float(params.get("neck_area"), "neck_area", min_val=0.0, strict_min=True)
            r_neck = math.sqrt(S_neck / math.pi)
        else:
            raise ValueError("Helmholtz resonator requires either 'neck_radius' or 'neck_area'")

        ec_model = _as_str(params.get("end_correction_model"), "end_correction_model", default="flanged").lower()
        if "end_correction" in params and params["end_correction"] is not None:
            delta_L = _as_float(params.get("end_correction"), "end_correction", min_val=0.0)
            ec_model = "explicit"
        elif ec_model == "none":
            delta_L = 0.0
        elif ec_model == "flanged":
            # Both ends flanged: 2 * (8 / (3*pi)) * r = (16 / (3*pi)) * r ~= 1.69765 * r
            delta_L = (16.0 / (3.0 * math.pi)) * r_neck
        elif ec_model == "flanged_approx":
            # Classic engineering 1.7 * r (0.85 * r per flanged end)
            delta_L = 1.7 * r_neck
        elif ec_model == "unflanged":
            # Both ends unflanged: 2 * 0.6133 * r (Levine & Schwinger)
            delta_L = 2.0 * 0.6133 * r_neck
        elif ec_model == "flanged_unflanged":
            # One flanged (inner cavity) + one unflanged (outer)
            delta_L = (8.0 / (3.0 * math.pi) + 0.6133) * r_neck
        else:
            raise ValueError(
                f"Unknown end_correction_model '{ec_model}'; expected none, flanged, flanged_approx, unflanged, or flanged_unflanged"
            )

        L_eff = L_neck + delta_L
        if L_eff <= 0.0:
            raise ValueError("Effective neck length L_eff = neck_length + end_correction must be > 0")

        f_H = (c_s / (2.0 * math.pi)) * math.sqrt(S_neck / (V * L_eff))
        omega_H = 2.0 * math.pi * f_H
        # Lumped acoustic element cross-check
        M_a = rho * L_eff / S_neck  # acoustic inertance (kg / m^4)
        C_a = V / (rho * c_s * c_s)  # acoustic compliance (m^4 s^2 / kg)
        f_H_lumped = 1.0 / (2.0 * math.pi * math.sqrt(M_a * C_a))
        lumped_rel_err = abs(f_H - f_H_lumped) / f_H

        # Radiation resistance & Q (flanged hemisphere vs unflanged sphere)
        k_H = omega_H / c_s
        r_rad = (rho * c_s * k_H * k_H) / (2.0 * math.pi if "flanged" in ec_model else 4.0 * math.pi)
        q_rad = (omega_H * M_a) / r_rad if r_rad > 0.0 else None

        # Validity check: cavity dimensions should be small compared to wavelength (lumped regime)
        lam_H = c_s / f_H
        char_len = V ** (1.0 / 3.0)
        lumped_ratio = char_len / lam_H

        return {
            "ok": True,
            "action": "acoustic_waveguide_and_helmholtz",
            "op": "helmholtz",
            "verified": bool(lumped_rel_err < 1e-13 and f_H > 0.0),
            "wave_speed_m_s": c_s,
            "density_kg_m3": rho,
            "volume_m3": V,
            "neck_radius_m": r_neck,
            "neck_area_m2": S_neck,
            "neck_length_m": L_neck,
            "end_correction_model": ec_model,
            "end_correction_m": delta_L,
            "effective_neck_length_m": L_eff,
            "resonance_frequency_hz": f_H,
            "angular_resonance_rad_s": omega_H,
            "resonance_wavelength_m": lam_H,
            "acoustic_inertance_kg_m4": M_a,
            "acoustic_compliance_m4_s2_kg": C_a,
            "lumped_lc_freq_rel_error": lumped_rel_err,
            "radiation_resistance_pa_s_m3": r_rad,
            "radiation_quality_factor_Q": q_rad,
            "lumped_validity_L_over_lambda": lumped_ratio,
        }

    if op in ("room_cavity", "cavity", "room"):
        geom = _as_str(params.get("geometry"), "geometry", default="rectangular").lower()
        default_c = AIR_SOUND_SPEED_M_S if (is_acoustic or op == "room") else C0_M_S
        eps_r = _as_float(params.get("epsilon_r"), "epsilon_r", default=1.0, min_val=0.0, strict_min=True)
        mu_r = _as_float(params.get("mu_r"), "mu_r", default=1.0, min_val=0.0, strict_min=True)
        c_s = _as_float(
            params.get("c", params.get("wave_speed")),
            "c",
            default=default_c / math.sqrt(eps_r * mu_r),
            min_val=0.0,
            strict_min=True,
        )
        num_modes = _as_int(params.get("num_modes"), "num_modes", default=15, min_val=1, max_val=MAX_WG_MODES)
        boundary = _as_str(
            params.get("boundary"),
            "boundary",
            default="neumann" if (is_acoustic or op == "room") else "em_cavity",
        ).lower()

        if geom == "rectangular":
            Lx = _as_float(params.get("Lx", params.get("a")), "Lx", min_val=0.0, strict_min=True)
            Ly = _as_float(params.get("Ly", params.get("b")), "Ly", min_val=0.0, strict_min=True)
            Lz = _as_float(params.get("Lz", params.get("height")), "Lz", min_val=0.0, strict_min=True)
            n_max = _as_int(params.get("max_index"), "max_index", default=8, min_val=1, max_val=MAX_CAVITY_INDEX)
            modes_list: list[dict[str, Any]] = []
            for nx in range(0, n_max + 1):
                for ny in range(0, n_max + 1):
                    for nz in range(0, n_max + 1):
                        nz_count = int(nx > 0) + int(ny > 0) + int(nz > 0)
                        if boundary == "neumann":
                            if nz_count == 0:
                                continue
                            mode_label = f"({nx},{ny},{nz})"
                            mode_class = ("axial", "tangential", "oblique")[nz_count - 1]
                        elif boundary == "dirichlet":
                            if nz_count < 3:
                                continue
                            mode_label = f"({nx},{ny},{nz})"
                            mode_class = "oblique"
                        elif boundary == "em_cavity":
                            # EM rectangular PEC cavity: TE_mnp (at least 2 nonzero, p>=1) & TM_mnp (m>=1, n>=1, p>=0)
                            if nz_count < 2:
                                continue
                            mode_label = f"EM({nx},{ny},{nz})"
                            mode_class = "degenerate_TE_TM" if nz_count == 3 else "single_pol"
                        else:
                            raise ValueError(f"Unknown cavity boundary '{boundary}'; expected neumann, dirichlet, or em_cavity")

                        freq = 0.5 * c_s * math.sqrt((nx / Lx) ** 2 + (ny / Ly) ** 2 + (nz / Lz) ** 2)
                        modes_list.append(
                            {
                                "indices": [nx, ny, nz],
                                "label": mode_label,
                                "classification": mode_class,
                                "frequency_hz": freq,
                                "wavenumber_rad_m": 2.0 * math.pi * freq / c_s,
                            }
                        )
            modes_list.sort(key=lambda d: (d["frequency_hz"], d["indices"]))
            top_modes = modes_list[:num_modes]
            volume = Lx * Ly * Lz
            schroeder_hz: float | None = None
            if "T60" in params and params["T60"] is not None:
                t60 = _as_float(params.get("T60"), "T60", min_val=0.0, strict_min=True)
                schroeder_hz = 2000.0 * math.sqrt(t60 / volume)
            return {
                "ok": True,
                "action": "acoustic_waveguide_and_helmholtz",
                "op": "room_cavity",
                "geometry": "rectangular",
                "boundary": boundary,
                "verified": bool(len(top_modes) > 0 and top_modes[0]["frequency_hz"] > 0.0),
                "dimensions_m": {"Lx": Lx, "Ly": Ly, "Lz": Lz},
                "volume_m3": volume,
                "wave_speed_m_s": c_s,
                "fundamental_frequency_hz": top_modes[0]["frequency_hz"],
                "schroeder_frequency_hz": schroeder_hz,
                "modes": top_modes,
            }

        if geom == "cylindrical":
            R = _as_float(params.get("radius"), "radius", min_val=0.0, strict_min=True)
            H = _as_float(params.get("height", params.get("Lz")), "height", min_val=0.0, strict_min=True)
            m_max = _as_int(params.get("max_m"), "max_m", default=4, min_val=0, max_val=15)
            p_max = _as_int(params.get("max_p"), "max_p", default=4, min_val=1, max_val=15)
            q_max = _as_int(params.get("max_q"), "max_q", default=4, min_val=0, max_val=15)
            modes_c: list[dict[str, Any]] = []
            max_root_res = 0.0
            for m_i in range(0, m_max + 1):
                roots_te = _bessel_positive_roots(m_i, p_max, derivative=True)
                roots_tm = _bessel_positive_roots(m_i, p_max, derivative=False)
                for p_i in range(1, p_max + 1):
                    r_te, res_te = roots_te[p_i - 1]
                    r_tm, res_tm = roots_tm[p_i - 1]
                    max_root_res = max(max_root_res, res_te, res_tm)
                    for q_i in range(0, q_max + 1):
                        if boundary in ("em_cavity", "te"):
                            if q_i >= 1:
                                kc_te = math.hypot(r_te / R, q_i * math.pi / H)
                                modes_c.append(
                                    {
                                        "mode_type": "TE",
                                        "indices": [m_i, p_i, q_i],
                                        "label": f"TE_{m_i}{p_i}{q_i}",
                                        "bessel_root": r_te,
                                        "bessel_residual": res_te,
                                        "frequency_hz": c_s * kc_te / (2.0 * math.pi),
                                    }
                                )
                        if boundary in ("em_cavity", "tm", "dirichlet"):
                            if boundary != "dirichlet" or q_i >= 1:
                                kc_tm = math.hypot(r_tm / R, q_i * math.pi / H)
                                modes_c.append(
                                    {
                                        "mode_type": "TM" if boundary != "dirichlet" else "Dirichlet",
                                        "indices": [m_i, p_i, q_i],
                                        "label": f"TM_{m_i}{p_i}{q_i}" if boundary != "dirichlet" else f"D_{m_i}{p_i}{q_i}",
                                        "bessel_root": r_tm,
                                        "bessel_residual": res_tm,
                                        "frequency_hz": c_s * kc_tm / (2.0 * math.pi),
                                    }
                                )
                        if boundary == "neumann":
                            kc_n = math.hypot(r_te / R, q_i * math.pi / H)
                            modes_c.append(
                                {
                                    "mode_type": "Neumann",
                                    "indices": [m_i, p_i, q_i],
                                    "label": f"N_{m_i}{p_i}{q_i}",
                                    "bessel_root": r_te,
                                    "bessel_residual": res_te,
                                    "frequency_hz": c_s * kc_n / (2.0 * math.pi),
                                }
                            )
            # Also include pure axial (0,0,q) modes for rigid-wall acoustic cylindrical cavity
            if boundary == "neumann":
                for q_i in range(1, q_max + 1):
                    modes_c.append(
                        {
                            "mode_type": "Neumann_axial",
                            "indices": [0, 0, q_i],
                            "label": f"N_00{q_i}",
                            "bessel_root": 0.0,
                            "bessel_residual": 0.0,
                            "frequency_hz": q_i * c_s / (2.0 * H),
                        }
                    )
            modes_c.sort(key=lambda d: (d["frequency_hz"], d["indices"]))
            top_c = modes_c[:num_modes]
            return {
                "ok": True,
                "action": "acoustic_waveguide_and_helmholtz",
                "op": "room_cavity",
                "geometry": "cylindrical",
                "boundary": boundary,
                "verified": bool(len(top_c) > 0 and max_root_res < 1e-13),
                "radius_m": R,
                "height_m": H,
                "volume_m3": math.pi * R * R * H,
                "wave_speed_m_s": c_s,
                "max_bessel_root_residual": max_root_res,
                "fundamental_frequency_hz": top_c[0]["frequency_hz"],
                "modes": top_c,
            }

        raise ValueError(f"Unknown cavity geometry '{geom}'; expected rectangular or cylindrical")

    if op != "waveguide":
        raise ValueError(f"Unknown acoustic_waveguide_and_helmholtz op '{op}'; expected waveguide, helmholtz, or room_cavity")

    # Waveguide mode analysis (rectangular or cylindrical)
    geom = _as_str(params.get("geometry"), "geometry", default="rectangular").lower()
    eps_r = _as_float(params.get("epsilon_r"), "epsilon_r", default=1.0, min_val=0.0, strict_min=True)
    mu_r = _as_float(params.get("mu_r"), "mu_r", default=1.0, min_val=0.0, strict_min=True)
    default_c = AIR_SOUND_SPEED_M_S if is_acoustic else (C0_M_S / math.sqrt(eps_r * mu_r))
    c_s = _as_float(params.get("c", params.get("wave_speed")), "c", default=default_c, min_val=0.0, strict_min=True)
    eta_med = (AIR_DENSITY_KG_M3 * c_s) if is_acoustic else (ETA0_OHM * math.sqrt(mu_r / eps_r))
    num_modes = _as_int(params.get("num_modes"), "num_modes", default=8, min_val=1, max_val=MAX_WG_MODES)

    mode_type_raw = _as_str(
        params.get("mode_type"),
        "mode_type",
        default="acoustic_hard" if is_acoustic else "TE",
    ).lower()
    mode_map = {
        "te": "TE",
        "tm": "TM",
        "both": "both",
        "acoustic_hard": "acoustic_hard",
        "neumann": "acoustic_hard",
        "rigid": "acoustic_hard",
        "acoustic_soft": "acoustic_soft",
        "dirichlet": "acoustic_soft",
    }
    if mode_type_raw not in mode_map:
        raise ValueError(f"Invalid mode_type '{mode_type_raw}'; expected TE, TM, both, acoustic_hard, or acoustic_soft")
    mode_type = mode_map[mode_type_raw]

    # Frequencies to evaluate (optional)
    freqs: list[float] = []
    if "frequencies" in params and params["frequencies"] is not None:
        freqs = _as_float_list(params["frequencies"], "frequencies", min_len=1, max_len=256, min_val=0.0, strict_min=True)
    elif "frequency" in params and params["frequency"] is not None:
        freqs = [_as_float(params.get("frequency"), "frequency", min_val=0.0, strict_min=True)]

    if geom == "rectangular":
        a = _as_float(params.get("a"), "a", default=0.02286, min_val=0.0, strict_min=True)  # WR-90 default
        b = _as_float(params.get("b"), "b", default=0.01016, min_val=0.0, strict_min=True)

        # Build mode spectrum
        scan_max = min(20, max(6, int(math.ceil(math.sqrt(num_modes * 4)))))
        spectrum: list[dict[str, Any]] = []
        for m_i in range(0, scan_max + 1):
            for n_i in range(0, scan_max + 1):
                kc = math.hypot(m_i * math.pi / a, n_i * math.pi / b)
                fc = c_s * kc / (2.0 * math.pi)
                if mode_type in ("TE", "both") and not (m_i == 0 and n_i == 0):
                    spectrum.append({"mode_type": "TE", "m": m_i, "n": n_i, "label": f"TE_{m_i}{n_i}", "kc_rad_m": kc, "fc_hz": fc})
                if mode_type in ("TM", "both") and (m_i >= 1 and n_i >= 1):
                    spectrum.append({"mode_type": "TM", "m": m_i, "n": n_i, "label": f"TM_{m_i}{n_i}", "kc_rad_m": kc, "fc_hz": fc})
                if mode_type == "acoustic_hard":
                    spectrum.append({"mode_type": "acoustic_hard", "m": m_i, "n": n_i, "label": f"N_{m_i}{n_i}", "kc_rad_m": kc, "fc_hz": fc})
                if mode_type == "acoustic_soft" and (m_i >= 1 and n_i >= 1):
                    spectrum.append({"mode_type": "acoustic_soft", "m": m_i, "n": n_i, "label": f"D_{m_i}{n_i}", "kc_rad_m": kc, "fc_hz": fc})
        spectrum.sort(key=lambda d: (d["fc_hz"], d["mode_type"], d["m"], d["n"]))
        top_modes = spectrum[:num_modes]

        # Selected mode for dispersion evaluation
        if "m" in params or "n" in params:
            sel_m = _as_int(params.get("m"), "m", default=1, min_val=0, max_val=MAX_BESSEL_ORDER)
            sel_n = _as_int(params.get("n"), "n", default=0, min_val=0, max_val=MAX_BESSEL_ORDER)
            sel_kind = "TE" if mode_type == "both" else mode_type
            if sel_kind == "TE" and sel_m == 0 and sel_n == 0:
                raise ValueError("TE_00 mode does not exist in a rectangular EM waveguide")
            if sel_kind in ("TM", "acoustic_soft") and (sel_m < 1 or sel_n < 1):
                raise ValueError(f"{sel_kind} mode requires m >= 1 and n >= 1, got ({sel_m}, {sel_n})")
            sel_kc = math.hypot(sel_m * math.pi / a, sel_n * math.pi / b)
            sel_fc = c_s * sel_kc / (2.0 * math.pi)
            selected_mode = {
                "mode_type": sel_kind,
                "m": sel_m,
                "n": sel_n,
                "label": f"{sel_kind}_{sel_m}{sel_n}",
                "kc_rad_m": sel_kc,
                "fc_hz": sel_fc,
            }
        else:
            selected_mode = top_modes[0]

        # Single-mode operating band [fc_dominant, fc_next_distinct]
        dom_fc = top_modes[0]["fc_hz"]
        next_fc = next((md["fc_hz"] for md in top_modes[1:] if md["fc_hz"] > dom_fc * (1.0 + 1e-12)), None)

        disp_list = [
            _waveguide_dispersion_at_freq(f, selected_mode["fc_hz"], c_s, eta_med, selected_mode["mode_type"])
            for f in freqs
        ]
        vp_vg_errs = [d["vp_vg_c2_rel_error"] for d in disp_list if d["vp_vg_c2_rel_error"] is not None]
        max_vp_vg_err = max(vp_vg_errs) if vp_vg_errs else None

        out_r: dict[str, Any] = {
            "ok": True,
            "action": "acoustic_waveguide_and_helmholtz",
            "op": "waveguide",
            "geometry": "rectangular",
            "medium": medium,
            "verified": bool(max_vp_vg_err is None or max_vp_vg_err < 1e-13),
            "dimensions_m": {"a": a, "b": b},
            "wave_speed_m_s": c_s,
            "intrinsic_impedance": eta_med,
            "dominant_mode": top_modes[0],
            "single_mode_band_hz": [dom_fc, next_fc] if next_fc is not None else None,
            "selected_mode": selected_mode,
            "cutoff_frequency_hz": selected_mode["fc_hz"],
            "cutoff_wavenumber_rad_m": selected_mode["kc_rad_m"],
            "modes": top_modes,
            "dispersion": disp_list,
            "max_vp_vg_c2_rel_error": max_vp_vg_err,
        }
        if len(disp_list) == 1:
            out_r["single_frequency_dispersion"] = disp_list[0]
        return out_r

    if geom == "cylindrical":
        R = _as_float(params.get("radius"), "radius", default=0.01, min_val=0.0, strict_min=True)
        m_scan = _as_int(params.get("max_m"), "max_m", default=6, min_val=1, max_val=15)
        p_scan = _as_int(params.get("max_p"), "max_p", default=4, min_val=1, max_val=12)

        spectrum_c: list[dict[str, Any]] = []
        max_bessel_res = 0.0
        for m_i in range(0, m_scan + 1):
            if mode_type in ("TE", "both", "acoustic_hard"):
                roots_d = _bessel_positive_roots(m_i, p_scan, derivative=True)
                for p_i, (rt, res) in enumerate(roots_d, start=1):
                    max_bessel_res = max(max_bessel_res, res)
                    kc = rt / R
                    fc = c_s * kc / (2.0 * math.pi)
                    lbl_pre = "TE" if mode_type != "acoustic_hard" else "N"
                    spectrum_c.append(
                        {
                            "mode_type": "TE" if mode_type != "acoustic_hard" else "acoustic_hard",
                            "m": m_i,
                            "p": p_i,
                            "label": f"{lbl_pre}_{m_i}{p_i}",
                            "bessel_root": rt,
                            "bessel_residual": res,
                            "kc_rad_m": kc,
                            "fc_hz": fc,
                        }
                    )
            if mode_type in ("TM", "both", "acoustic_soft"):
                roots_j = _bessel_positive_roots(m_i, p_scan, derivative=False)
                for p_i, (rt, res) in enumerate(roots_j, start=1):
                    max_bessel_res = max(max_bessel_res, res)
                    kc = rt / R
                    fc = c_s * kc / (2.0 * math.pi)
                    lbl_pre = "TM" if mode_type != "acoustic_soft" else "D"
                    spectrum_c.append(
                        {
                            "mode_type": "TM" if mode_type != "acoustic_soft" else "acoustic_soft",
                            "m": m_i,
                            "p": p_i,
                            "label": f"{lbl_pre}_{m_i}{p_i}",
                            "bessel_root": rt,
                            "bessel_residual": res,
                            "kc_rad_m": kc,
                            "fc_hz": fc,
                        }
                    )
        if mode_type == "acoustic_hard":
            spectrum_c.append(
                {
                    "mode_type": "acoustic_hard",
                    "m": 0,
                    "p": 0,
                    "label": "N_00_plane",
                    "bessel_root": 0.0,
                    "bessel_residual": 0.0,
                    "kc_rad_m": 0.0,
                    "fc_hz": 0.0,
                }
            )
        spectrum_c.sort(key=lambda d: (d["fc_hz"], d["mode_type"], d["m"], d["p"]))
        top_c = spectrum_c[:num_modes]

        if "m" in params or "p" in params or "n" in params:
            sel_m = _as_int(params.get("m"), "m", default=1, min_val=0, max_val=MAX_BESSEL_ORDER)
            sel_p = _as_int(params.get("p", params.get("n")), "p", default=1, min_val=0, max_val=MAX_BESSEL_ROOT_INDEX)
            sel_kind = "TE" if mode_type == "both" else mode_type
            if sel_p == 0:
                if sel_kind == "acoustic_hard" and sel_m == 0:
                    rt_sel, res_sel = 0.0, 0.0
                else:
                    raise ValueError(f"Cylindrical {sel_kind} mode requires radial index p >= 1")
            else:
                is_deriv = sel_kind in ("TE", "acoustic_hard")
                rt_sel, res_sel = _bessel_positive_roots(sel_m, sel_p, derivative=is_deriv)[-1]
                max_bessel_res = max(max_bessel_res, res_sel)
            sel_kc = rt_sel / R
            sel_fc = c_s * sel_kc / (2.0 * math.pi)
            selected_c = {
                "mode_type": sel_kind,
                "m": sel_m,
                "p": sel_p,
                "label": f"{sel_kind}_{sel_m}{sel_p}",
                "bessel_root": rt_sel,
                "bessel_residual": res_sel,
                "kc_rad_m": sel_kc,
                "fc_hz": sel_fc,
            }
        else:
            selected_c = top_c[0]

        dom_fc_c = top_c[0]["fc_hz"]
        next_fc_c = next((md["fc_hz"] for md in top_c[1:] if md["fc_hz"] > dom_fc_c * (1.0 + 1e-12)), None)
        disp_c = [
            _waveguide_dispersion_at_freq(f, selected_c["fc_hz"], c_s, eta_med, selected_c["mode_type"])
            for f in freqs
        ]
        vp_vg_errs_c = [d["vp_vg_c2_rel_error"] for d in disp_c if d["vp_vg_c2_rel_error"] is not None]
        max_vp_vg_err_c = max(vp_vg_errs_c) if vp_vg_errs_c else None

        out_c: dict[str, Any] = {
            "ok": True,
            "action": "acoustic_waveguide_and_helmholtz",
            "op": "waveguide",
            "geometry": "cylindrical",
            "medium": medium,
            "verified": bool(max_bessel_res < 1e-13 and (max_vp_vg_err_c is None or max_vp_vg_err_c < 1e-13)),
            "radius_m": R,
            "wave_speed_m_s": c_s,
            "intrinsic_impedance": eta_med,
            "dominant_mode": top_c[0],
            "single_mode_band_hz": [dom_fc_c, next_fc_c] if next_fc_c is not None else None,
            "selected_mode": selected_c,
            "cutoff_frequency_hz": selected_c["fc_hz"],
            "cutoff_wavenumber_rad_m": selected_c["kc_rad_m"],
            "bessel_root": selected_c["bessel_root"],
            "max_bessel_root_residual": max_bessel_res,
            "modes": top_c,
            "dispersion": disp_c,
            "max_vp_vg_c2_rel_error": max_vp_vg_err_c,
        }
        if len(disp_c) == 1:
            out_c["single_frequency_dispersion"] = disp_c[0]
        return out_c

    raise ValueError(f"Unknown waveguide geometry '{geom}'; expected rectangular or cylindrical")


# ---------------------------------------------------------------------------
# Action 5: Yee FDTD Numerical Dispersion, CFL Stability & Graded-Sigma PML
# ---------------------------------------------------------------------------
def _fdtd_solve_k_tilde(
    d_steps: tuple[float, ...],
    u_vec: tuple[float, ...],
    dt: float,
    c: float,
    omega: float,
) -> tuple[float | None, float, bool]:
    """Solve sum_i (1/dx_i^2) * sin^2(k_tilde * u_i * dx_i / 2) = (1/(c*dt)^2) * sin^2(omega*dt/2).

    Returns (k_tilde_real, residual, is_propagating).
    """
    rhs = (math.sin(0.5 * omega * dt) / (c * dt)) ** 2
    max_lhs = sum(1.0 / (dx * dx) for dx in d_steps)
    # Also compute upper bound along this ray for first Brillouin zone
    u_abs_max = max(abs(u * dx) for u, dx in zip(u_vec, d_steps))
    if u_abs_max <= 1e-15:
        raise ValueError("Propagation unit vector cannot be zero")

    # 1D exact closed form
    if len(d_steps) == 1:
        dx = d_steps[0]
        arg = (dx / (c * dt)) * abs(math.sin(0.5 * omega * dt))
        if arg > 1.0 + 1e-14:
            return None, 0.0, False
        arg_c = min(1.0, arg)
        kt = (2.0 / dx) * math.asin(arg_c)
        res = abs((math.sin(0.5 * kt * dx) / dx) ** 2 - rhs)
        return kt, res, True

    def _f_df(kt: float) -> tuple[float, float]:
        lhs = 0.0
        dlhs = 0.0
        for dx, u in zip(d_steps, u_vec):
            arg = 0.5 * kt * u * dx
            s = math.sin(arg)
            co = math.cos(arg)
            inv_dx2 = 1.0 / (dx * dx)
            lhs += inv_dx2 * s * s
            dlhs += (u / dx) * s * co
        return lhs - rhs, dlhs

    # Upper bracket at first Brillouin zone edge along direction u: max_i |kt * u_i * dx_i| = pi
    kt_bz = math.pi / u_abs_max
    f_bz, _ = _f_df(kt_bz)
    if f_bz < -1e-14:
        # Beyond numerical grid cutoff along this ray (evanescent numerical wave)
        return None, 0.0, False

    a_b = 0.0
    b_b = kt_bz
    kt = min(omega / c, 0.99 * kt_bz)
    if kt <= 0.0:
        kt = 0.5 * b_b

    for _ in range(80):
        fv, dfv = _f_df(kt)
        if abs(fv) < 1e-15 * max(1.0, rhs) or abs(b_b - a_b) < 1e-15 * max(1.0, kt):
            break
        if fv < 0.0:
            a_b = kt
        else:
            b_b = kt
        if abs(dfv) > 1e-18:
            kn = kt - fv / dfv
            if a_b < kn < b_b:
                kt = kn
                continue
        kt = 0.5 * (a_b + b_b)

    res_final = abs(_f_df(kt)[0]) / max(1.0, rhs)
    return kt, res_final, True


def _run_1d_fdtd_pml_verification(
    n_pml: int,
    pml_order: float,
    sigma_max: float,
    dx: float,
    courant: float,
    c: float,
) -> dict[str, Any]:
    """Run live 1D impedance-matched Yee FDTD pulse simulation with exponential time-differencing PML."""
    # Scale to dimensionless natural grid units (c_nat = 1, dx_nat = 1, eps0_nat = 1, mu0_nat = 1)
    # Physical dimensionless damping per step: alpha_e = (sigma_e * dt) / eps0 = (eta0 * sigma_e * dx) * S
    # This preserves exact physical equivalence for ANY dx (nm to m) without numerical scaling artifacts.
    S = min(1.0, max(0.05, courant))
    n_interior = 120
    n_test = min(MAX_FDTD_GRID, n_interior + n_pml)
    n_pml_eff = max(1, n_test - n_interior)
    # Time steps long enough for full pulse round-trip through PML and back to probe
    t0 = 85.0
    spread = 10.0  # Smoothly resolved (~20+ PPW), exp(-0.5*(t0/spread)^2) < 2e-16 at n=0
    raw_steps = int(math.ceil((2.0 * (n_interior - 40) + 2.0 * n_pml_eff + t0 + 130.0) / S))
    n_steps = min(MAX_FDTD_STEPS, max(360, raw_steps))
    # Reference domain long enough that right-boundary reflection never reaches probe_idx
    n_ref = min(MAX_FDTD_GRID, max(n_test + 240, int(math.ceil(0.55 * n_steps * S)) + n_interior + 160))
    # Ensure n_steps never exceeds clean reflection-free window of reference domain
    max_clean_steps = int(math.floor((2.0 * n_ref - 40.0 - (n_interior - 10) - 90.0) / S))
    if max_clean_steps > 240:
        n_steps = min(n_steps, max_clean_steps)

    src_idx = 40
    probe_idx = n_interior - 10  # 10 cells in front of PML interface
    d_pml_phys = n_pml_eff * dx

    # Graded conductivity profile on staggered E (integer i) and H (half-integer i+1/2)
    alpha_e = np.zeros(n_test, dtype=np.float64)
    alpha_h = np.zeros(n_test, dtype=np.float64)
    for j in range(n_pml_eff):
        idx = n_interior + j
        xe = (j + 0.5) * dx
        xh = (j + 1.0) * dx
        sig_e = sigma_max * ((xe / d_pml_phys) ** pml_order)
        sig_h = sigma_max * ((xh / d_pml_phys) ** pml_order)
        alpha_e[idx] = ETA0_OHM * sig_e * dx * S
        alpha_h[idx] = ETA0_OHM * sig_h * dx * S

    # Exponential time-differencing coefficients (unconditionally stable for all alpha >= 0)
    ca = np.exp(-alpha_e)
    cb = np.where(alpha_e > 1e-12, S * (1.0 - ca) / np.where(alpha_e > 1e-12, alpha_e, 1.0), S)
    da = np.exp(-alpha_h)
    db = np.where(alpha_h > 1e-12, S * (1.0 - da) / np.where(alpha_h > 1e-12, alpha_h, 1.0), S)

    E_test = np.zeros(n_test, dtype=np.float64)
    H_test = np.zeros(n_test, dtype=np.float64)
    E_ref = np.zeros(n_ref, dtype=np.float64)
    H_ref = np.zeros(n_ref, dtype=np.float64)

    # Exact unidirectional right-going 1D Yee TFSF Gaussian pulse:
    # E_inc(src, n*S) = g(n*S), H_inc(src - 1/2, (n + 1/2)*S) = g((n + 1/2)*S + 1/2)
    max_inc = 0.0
    max_refl_err = 0.0
    max_left_leak = 0.0

    for n in range(n_steps):
        t_e = n * S
        t_h = (n + 0.5) * S + 0.5
        e_src = math.exp(-0.5 * (((t_e - t0) / spread) ** 2))
        h_src = math.exp(-0.5 * (((t_h - t0) / spread) ** 2))

        H_test[:-1] = da[:-1] * H_test[:-1] - db[:-1] * (E_test[1:] - E_test[:-1])
        H_test[src_idx - 1] += S * e_src

        H_ref[:-1] = H_ref[:-1] - S * (E_ref[1:] - E_ref[:-1])
        H_ref[src_idx - 1] += S * e_src

        E_test[1:-1] = ca[1:-1] * E_test[1:-1] - cb[1:-1] * (H_test[1:-1] - H_test[:-2])
        E_test[src_idx] += S * h_src

        E_ref[1:-1] = E_ref[1:-1] - S * (H_ref[1:-1] - H_ref[:-2])
        E_ref[src_idx] += S * h_src

        val_ref = abs(float(E_ref[probe_idx]))
        if val_ref > max_inc:
            max_inc = val_ref
        diff = abs(float(E_test[probe_idx] - E_ref[probe_idx]))
        if diff > max_refl_err:
            max_refl_err = diff
        leak = abs(float(E_ref[10]))
        if leak > max_left_leak:
            max_left_leak = leak

    r_measured = max_refl_err / max(max_inc, 1e-30)
    r_measured_db = 20.0 * math.log10(max(r_measured, 1e-16))
    energy_stable = bool(math.isfinite(r_measured) and np.all(np.isfinite(E_test)) and float(np.max(np.abs(E_test))) < 10.0)

    return {
        "n_interior_cells": n_interior,
        "n_pml_cells": n_pml_eff,
        "n_time_steps": n_steps,
        "courant_used": S,
        "peak_incident_amplitude": max_inc,
        "peak_reflected_amplitude": max_refl_err,
        "measured_reflection_R": r_measured,
        "measured_reflection_dB": r_measured_db,
        "tfsf_backward_leakage": max_left_leak,
        "simulation_stable": energy_stable,
    }


def solve_fdtd_wave_dispersion_and_pml(params: dict[str, Any]) -> dict[str, Any]:
    op = _as_str(params.get("op"), "op", default="full").lower()
    if op not in ("full", "dispersion", "cfl", "pml"):
        raise ValueError(f"Unknown fdtd_wave_dispersion_and_pml op '{op}'; expected full, dispersion, cfl, or pml")

    dim = _as_int(params.get("dim"), "dim", default=2, min_val=1, max_val=3)
    c_s = _as_float(params.get("c"), "c", default=C0_M_S, min_val=0.0, strict_min=True)

    dx = _as_float(params.get("dx"), "dx", default=1.0e-3, min_val=0.0, strict_min=True)
    dy = _as_float(params.get("dy"), "dy", default=dx, min_val=0.0, strict_min=True) if dim >= 2 else None
    dz = _as_float(params.get("dz"), "dz", default=dx, min_val=0.0, strict_min=True) if dim >= 3 else None

    d_steps: tuple[float, ...] = (dx,) if dim == 1 else ((dx, dy) if dim == 2 else (dx, dy, dz))  # type: ignore[assignment]
    inv_sq_sum = sum(1.0 / (h * h) for h in d_steps)
    dt_max = 1.0 / (c_s * math.sqrt(inv_sq_sum))
    S_max_iso = 1.0 / math.sqrt(float(dim))

    if "dt" in params and params["dt"] is not None:
        dt = _as_float(params.get("dt"), "dt", min_val=0.0, strict_min=True)
        S = c_s * dt / dx
    else:
        raw_s = params.get("courant", params.get("S"))
        S = _as_float(raw_s, "courant", default=S_max_iso, min_val=0.0, strict_min=True, max_val=10.0)
        dt = S * dx / c_s

    cfl_ratio = dt / dt_max  # <= 1.0 for exact von Neumann stability!
    is_cfl_stable = bool(cfl_ratio <= 1.0 + 1e-14)
    # Exact von Neumann worst-case amplification factor at Nyquist mode (sin(k_i dx_i/2) = 1):
    gamma_nyq = cfl_ratio * cfl_ratio
    if gamma_nyq <= 1.0 + 1e-14:
        max_amp_factor = 1.0
    else:
        b_quad = 1.0 - 2.0 * gamma_nyq
        disc = max(0.0, b_quad * b_quad - 1.0)
        max_amp_factor = abs(b_quad) + math.sqrt(disc)

    is_isotropic = all(abs(h - dx) <= 1e-14 * dx for h in d_steps)
    is_1d_magic = bool(dim == 1 and abs(S - 1.0) < 1e-13)

    cfl_audit: dict[str, Any] = {
        "dim": dim,
        "c_m_s": c_s,
        "grid_spacings_m": list(d_steps),
        "is_isotropic_grid": is_isotropic,
        "dt_s": dt,
        "dt_max_cfl_s": dt_max,
        "courant_S": S,
        "courant_limit_isotropic": S_max_iso,
        "cfl_ratio_dt_over_dt_max": cfl_ratio,
        "is_cfl_stable": is_cfl_stable,
        "von_neumann_max_amplification": max_amp_factor,
        "is_1d_magic_time_step": is_1d_magic,
    }

    dispersion_out: dict[str, Any] | None = None
    ppw_sweep_out: list[dict[str, Any]] = []
    max_disp_res = 0.0

    if op in ("full", "dispersion"):
        if "wavelength" in params and params["wavelength"] is not None:
            lam0 = _as_float(params.get("wavelength"), "wavelength", min_val=0.0, strict_min=True)
            ppw = lam0 / dx
        else:
            ppw = _as_float(params.get("ppw"), "ppw", default=20.0, min_val=1.0, strict_min=True, max_val=1e6)
            lam0 = ppw * dx

        omega = 2.0 * math.pi * c_s / lam0
        k_exact = 2.0 * math.pi / lam0
        num_angles = _as_int(params.get("num_angles"), "num_angles", default=37, min_val=2, max_val=MAX_FDTD_ANGLES)

        angle_samples: list[dict[str, Any]] = []
        if dim == 1:
            kt, res, prop = _fdtd_solve_k_tilde(d_steps, (1.0,), dt, c_s, omega)
            max_disp_res = max(max_disp_res, res)
            vp_ratio = (k_exact / kt) if (prop and kt is not None and kt > 0.0) else None
            vel_err = (vp_ratio - 1.0) if vp_ratio is not None else None
            vg_ratio = (
                (c_s * dt / dx) * (math.sin(kt * dx) / math.sin(omega * dt))
                if (prop and kt is not None and abs(math.sin(omega * dt)) > 1e-15)
                else None
            )
            angle_samples.append(
                {
                    "phi_deg": 0.0,
                    "is_propagating": prop,
                    "k_exact": k_exact,
                    "k_numerical": kt,
                    "vp_over_c": vp_ratio,
                    "phase_velocity_rel_error": vel_err,
                    "phase_error_deg_per_wavelength": (360.0 * (kt / k_exact - 1.0)) if (prop and kt is not None) else None,
                    "vg_over_c": vg_ratio,
                    "dispersion_residual": res,
                }
            )
        elif dim == 2:
            if "angle_deg" in params and params["angle_deg"] is not None:
                phis = [_as_float(params.get("angle_deg"), "angle_deg", min_val=0.0, max_val=360.0)]
            else:
                phis = [float(a) for a in np.linspace(0.0, 90.0, num_angles)]
                if 45.0 not in phis:
                    phis.append(45.0)
                    phis.sort()
            for phi_d in phis:
                phi_r = math.radians(phi_d)
                u = (math.cos(phi_r), math.sin(phi_r))
                kt, res, prop = _fdtd_solve_k_tilde(d_steps, u, dt, c_s, omega)
                max_disp_res = max(max_disp_res, res)
                vp_ratio = (k_exact / kt) if (prop and kt is not None and kt > 0.0) else None
                vel_err = (vp_ratio - 1.0) if vp_ratio is not None else None
                vg_mag: float | None = None
                if prop and kt is not None and abs(math.sin(omega * dt)) > 1e-15:
                    vgx = (c_s * dt / dx) * math.sin(kt * u[0] * dx) / math.sin(omega * dt)
                    vgy = (c_s * dt / dy) * math.sin(kt * u[1] * dy) / math.sin(omega * dt)  # type: ignore[operator]
                    vg_mag = math.hypot(vgx, vgy)
                angle_samples.append(
                    {
                        "phi_deg": phi_d,
                        "is_propagating": prop,
                        "k_exact": k_exact,
                        "k_numerical": kt,
                        "vp_over_c": vp_ratio,
                        "phase_velocity_rel_error": vel_err,
                        "phase_error_deg_per_wavelength": (360.0 * (kt / k_exact - 1.0)) if (prop and kt is not None) else None,
                        "vg_over_c": vg_mag,
                        "dispersion_residual": res,
                    }
                )
        else:
            # 3D canonical rays: axial [1,0,0], face-diagonal [1,1,0], body-diagonal [1,1,1] + optional (theta, phi)
            rays_3d: list[tuple[str, tuple[float, float, float]]] = [
                ("axial_100", (1.0, 0.0, 0.0)),
                ("axial_010", (0.0, 1.0, 0.0)),
                ("axial_001", (0.0, 0.0, 1.0)),
                ("face_diag_110", (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0)),
                ("body_diag_111", (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))),
            ]
            if "theta_deg" in params or "phi_deg" in params:
                th_r = math.radians(_as_float(params.get("theta_deg"), "theta_deg", default=54.735610317245346, min_val=0.0, max_val=180.0))
                ph_r = math.radians(_as_float(params.get("phi_deg"), "phi_deg", default=45.0, min_val=0.0, max_val=360.0))
                rays_3d.append(("custom", (math.sin(th_r) * math.cos(ph_r), math.sin(th_r) * math.sin(ph_r), math.cos(th_r))))
            for lbl, u in rays_3d:
                kt, res, prop = _fdtd_solve_k_tilde(d_steps, u, dt, c_s, omega)
                max_disp_res = max(max_disp_res, res)
                vp_ratio = (k_exact / kt) if (prop and kt is not None and kt > 0.0) else None
                vel_err = (vp_ratio - 1.0) if vp_ratio is not None else None
                angle_samples.append(
                    {
                        "direction": lbl,
                        "unit_vector": list(u),
                        "is_propagating": prop,
                        "k_exact": k_exact,
                        "k_numerical": kt,
                        "vp_over_c": vp_ratio,
                        "phase_velocity_rel_error": vel_err,
                        "phase_error_deg_per_wavelength": (360.0 * (kt / k_exact - 1.0)) if (prop and kt is not None) else None,
                        "dispersion_residual": res,
                    }
                )

        vp_vals = [s["vp_over_c"] for s in angle_samples if s["vp_over_c"] is not None]
        abs_errs = [abs(s["phase_velocity_rel_error"]) for s in angle_samples if s["phase_velocity_rel_error"] is not None]
        vp_min = min(vp_vals) if vp_vals else None
        vp_max = max(vp_vals) if vp_vals else None
        anisotropy_ratio = ((vp_max / vp_min) - 1.0) if (vp_min is not None and vp_max is not None and vp_min > 0.0) else None

        # Points-per-wavelength convergence sweep
        raw_ppw_list = params.get("ppw_list")
        if raw_ppw_list is not None:
            ppw_list = _as_float_list(raw_ppw_list, "ppw_list", min_len=1, max_len=MAX_FDTD_PPW_LIST, min_val=2.01, max_val=1e6)
        else:
            ppw_list = [5.0, 10.0, 20.0, 40.0]

        u_axis = (1.0,) if dim == 1 else ((1.0, 0.0) if dim == 2 else (1.0, 0.0, 0.0))
        u_diag = (1.0,) if dim == 1 else (
            (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
            if dim == 2
            else (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        )

        for n_lam in ppw_list:
            om_p = 2.0 * math.pi * c_s / (n_lam * dx)
            ke_p = 2.0 * math.pi / (n_lam * dx)
            kt_ax, res_ax, prop_ax = _fdtd_solve_k_tilde(d_steps, u_axis, dt, c_s, om_p)
            kt_dg, res_dg, prop_dg = _fdtd_solve_k_tilde(d_steps, u_diag, dt, c_s, om_p)
            max_disp_res = max(max_disp_res, res_ax, res_dg)
            err_ax = abs(ke_p / kt_ax - 1.0) if (prop_ax and kt_ax) else None
            err_dg = abs(ke_p / kt_dg - 1.0) if (prop_dg and kt_dg) else None
            aniso_p = (
                abs((ke_p / kt_dg) / (ke_p / kt_ax) - 1.0)
                if (prop_ax and prop_dg and kt_ax and kt_dg)
                else None
            )
            ppw_sweep_out.append(
                {
                    "ppw": n_lam,
                    "axial_vp_over_c": (ke_p / kt_ax) if (prop_ax and kt_ax) else None,
                    "diagonal_vp_over_c": (ke_p / kt_dg) if (prop_dg and kt_dg) else None,
                    "axial_abs_vel_error": err_ax,
                    "diagonal_abs_vel_error": err_dg,
                    "anisotropy_ratio": aniso_p,
                }
            )

        # Empirical convergence order from last two PPW entries (should be ~2.0 for 2nd-order Yee!)
        empirical_order: float | None = None
        if len(ppw_sweep_out) >= 2:
            p_prev, p_last = ppw_sweep_out[-2], ppw_sweep_out[-1]
            e1, e2 = p_prev["axial_abs_vel_error"], p_last["axial_abs_vel_error"]
            if e1 is not None and e2 is not None and e1 > 1e-13 and e2 > 1e-13 and p_last["ppw"] != p_prev["ppw"]:
                empirical_order = math.log(e1 / e2) / math.log(p_last["ppw"] / p_prev["ppw"])

        dispersion_out = {
            "ppw": ppw,
            "wavelength_m": lam0,
            "vp_min_over_c": vp_min,
            "vp_max_over_c": vp_max,
            "max_abs_phase_velocity_error": max(abs_errs) if abs_errs else None,
            "phase_velocity_anisotropy": anisotropy_ratio,
            "max_dispersion_residual": max_disp_res,
            "empirical_convergence_order": empirical_order,
            "angle_samples": angle_samples,
            "ppw_sweep": ppw_sweep_out,
        }

    # Graded-sigma PML audit
    pml_out: dict[str, Any] | None = None
    if op in ("full", "pml"):
        n_pml = _as_int(params.get("pml_layers"), "pml_layers", default=12, min_val=1, max_val=MAX_FDTD_PML_LAYERS)
        pml_order = _as_float(params.get("pml_order"), "pml_order", default=3.0, min_val=0.0, max_val=10.0)
        d_pml = n_pml * dx
        sigma_opt = 0.8 * (pml_order + 1.0) / (ETA0_OHM * dx)

        if "sigma_max" in params and params["sigma_max"] is not None:
            sigma_max = _as_float(params.get("sigma_max"), "sigma_max", min_val=0.0)
            target_R0 = math.exp(-2.0 * ETA0_OHM * sigma_max * d_pml / (pml_order + 1.0))
        else:
            target_R0 = _as_float(params.get("target_R0"), "target_R0", default=1.0e-8, min_val=1.0e-30, max_val=1.0, strict_max=True)
            sigma_max = -(pml_order + 1.0) * math.log(target_R0) / (2.0 * ETA0_OHM * d_pml)

        # Continuum reflection at normal and oblique angles
        raw_pml_angles = params.get("pml_angles_deg")
        if raw_pml_angles is not None:
            pml_angles = _as_float_list(raw_pml_angles, "pml_angles_deg", min_len=1, max_len=64, min_val=0.0, max_val=90.0, strict_max=True)
        else:
            pml_angles = [0.0, 30.0, 45.0, 60.0, 75.0]

        r0_exact = math.exp(-2.0 * ETA0_OHM * sigma_max * d_pml / (pml_order + 1.0))
        angle_refl = []
        for ang in pml_angles:
            c_th = math.cos(math.radians(ang))
            r_th = math.exp(-2.0 * ETA0_OHM * sigma_max * d_pml * c_th / (pml_order + 1.0))
            angle_refl.append(
                {
                    "angle_deg": ang,
                    "R_continuum": r_th,
                    "R_continuum_dB": 20.0 * math.log10(max(r_th, 1e-300)),
                }
            )

        run_1d_verify = _as_bool(params.get("run_1d_fdtd_verify"), "run_1d_fdtd_verify", default=(op == "pml" or dim == 1))
        fdtd_1d_res: dict[str, Any] | None = None
        if run_1d_verify:
            fdtd_1d_res = _run_1d_fdtd_pml_verification(
                n_pml=n_pml,
                pml_order=pml_order,
                sigma_max=sigma_max,
                dx=dx,
                courant=min(S, 1.0),
                c=c_s,
            )

        pml_out = {
            "pml_layers": n_pml,
            "pml_thickness_m": d_pml,
            "pml_polynomial_order_m": pml_order,
            "sigma_max_S_per_m": sigma_max,
            "sigma_optimal_taflove_S_per_m": sigma_opt,
            "sigma_max_over_sigma_opt": sigma_max / sigma_opt if sigma_opt > 0.0 else 0.0,
            "R_continuum_normal": r0_exact,
            "R_continuum_normal_dB": 20.0 * math.log10(max(r0_exact, 1e-300)),
            "target_R0": target_R0,
            "oblique_reflection": angle_refl,
            "fdtd_1d_live_verification": fdtd_1d_res,
        }

    verified = bool(
        max_disp_res < 1e-12
        and (pml_out is None or pml_out["fdtd_1d_live_verification"] is None or pml_out["fdtd_1d_live_verification"]["simulation_stable"])
    )

    return {
        "ok": True,
        "action": "fdtd_wave_dispersion_and_pml",
        "op": op,
        "verified": verified,
        "cfl_audit": cfl_audit,
        "dispersion": dispersion_out,
        "pml_audit": pml_out,
    }


# ---------------------------------------------------------------------------
# Action 6: Metamaterial Drude-Lorentz Dispersion, Veselago DNG,
#           Kramers-Kronig Passivity & Surface Plasmon Polariton (SPP)
# ---------------------------------------------------------------------------
def _parse_lorentz_poles(raw: Any, name: str) -> list[dict[str, float]]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of pole dicts")
    if len(raw) > MAX_LORENTZ_POLES:
        raise ValueError(f"Parameter '{name}' exceeds resource cap ({MAX_LORENTZ_POLES} poles)")
    out: list[dict[str, float]] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"{name}[{idx}] must be a dict")
        # Support either strength f_k (with numerator f_k * omega_0^2) or explicit omega_p_k
        w0 = _as_float(entry.get("omega_0"), f"{name}[{idx}].omega_0", min_val=0.0, strict_min=True)
        gam = _as_float(entry.get("gamma", entry.get("Gamma")), f"{name}[{idx}].gamma", default=0.0, min_val=0.0)
        if "f" in entry and entry["f"] is not None:
            fk = _as_float(entry.get("f"), f"{name}[{idx}].f", min_val=0.0)
            num_coeff = fk * w0 * w0
        elif "omega_p" in entry and entry["omega_p"] is not None:
            wpk = _as_float(entry.get("omega_p"), f"{name}[{idx}].omega_p", min_val=0.0)
            num_coeff = wpk * wpk
            fk = num_coeff / (w0 * w0)
        else:
            raise ValueError(f"{name}[{idx}] requires either 'f' (oscillator strength) or 'omega_p'")
        out.append({"f": fk, "omega_0": w0, "gamma": gam, "num_coeff": num_coeff})
    return out


def _eval_eps_mu(
    omega: float,
    eps_inf: float,
    omega_pe: float,
    gamma_e: float,
    lorentz_eps: list[dict[str, float]],
    mu_inf: float,
    mu_model: str,
    F_srr: float,
    omega_0m: float,
    gamma_m: float,
    lorentz_mu: list[dict[str, float]],
) -> tuple[complex, complex]:
    """Evaluate exact causal eps(omega) and mu(omega) in exp(-i*omega*t) convention."""
    eps = complex(eps_inf, 0.0)
    if omega_pe > 0.0:
        eps -= (omega_pe * omega_pe) / (omega * complex(omega, gamma_e))
    for p in lorentz_eps:
        w0 = p["omega_0"]
        gam = p["gamma"]
        eps += p["num_coeff"] / complex(w0 * w0 - omega * omega, -gam * omega)

    mu = complex(mu_inf, 0.0)
    if mu_model == "pendry_srr" and F_srr > 0.0:
        # Pendry SRR causal permeability: mu(w) = mu_inf + F*w^2 / (w0m^2 - w^2 - i*gamma_m*w)
        # Note: Im(mu) = F * gamma_m * w^3 / ((w0m^2 - w^2)^2 + (gamma_m*w)^2) >= 0 for w > 0!
        mu += (F_srr * omega * omega) / complex(omega_0m * omega_0m - omega * omega, -gamma_m * omega)
    elif mu_model == "drude_lorentz" and F_srr > 0.0:
        # Pure Lorentz form: mu_inf + F*w0m^2 / (w0m^2 - w^2 - i*gamma_m*w)
        mu += (F_srr * omega_0m * omega_0m) / complex(omega_0m * omega_0m - omega * omega, -gamma_m * omega)
    for p in lorentz_mu:
        w0 = p["omega_0"]
        gam = p["gamma"]
        mu += p["num_coeff"] / complex(w0 * w0 - omega * omega, -gam * omega)

    return eps, mu


def _causal_n_and_z(eps: complex, mu: complex) -> tuple[complex, complex, str]:
    """Exact causal refractive index n and wave impedance z with Veselago DNG branch.

    For passive media (Im(eps) >= 0, Im(mu) >= 0), angles phi_eps, phi_mu lie in [0, pi].
    Unwrapped phase sum phi_n = 0.5*(phi_eps + phi_mu) lies in [0, pi], guaranteeing:
      - Im(n) >= 0 (passive wave decay in +z)
      - Re(n) < 0 whenever phi_eps + phi_mu > pi (exact Veselago DNG & Depine-Lakhtakia!)
      - Re(z) >= 0 (positive Poynting flux)
      - n * z == mu and n / z == eps to machine precision!
    """
    # Map angles into [0, pi] for upper half-plane passive values (handle tiny -0.0 cleanly)
    e_im = 0.0 if abs(eps.imag) == 0.0 else eps.imag
    m_im = 0.0 if abs(mu.imag) == 0.0 else mu.imag
    phi_e = math.atan2(e_im, eps.real)
    phi_m = math.atan2(m_im, mu.real)
    if phi_e < 0.0 and abs(e_im) < 1e-15:
        phi_e = math.pi if eps.real < 0.0 else 0.0
    if phi_m < 0.0 and abs(m_im) < 1e-15:
        phi_m = math.pi if mu.real < 0.0 else 0.0

    mag_e = abs(eps)
    mag_m = abs(mu)
    mag_n = math.sqrt(mag_e * mag_m)
    phi_n = 0.5 * (phi_e + phi_m)
    n_cplx = complex(mag_n * math.cos(phi_n), mag_n * math.sin(phi_n))

    if mag_e > 1e-30:
        mag_z = math.sqrt(mag_m / mag_e)
        phi_z = 0.5 * (phi_m - phi_e)
        z_cplx = complex(mag_z * math.cos(phi_z), mag_z * math.sin(phi_z))
    else:
        z_cplx = complex(0.0, 0.0)

    if eps.real < 0.0 and mu.real < 0.0:
        regime = "DNG"
    elif eps.real < 0.0 and mu.real >= 0.0:
        regime = "ENG"
    elif eps.real >= 0.0 and mu.real < 0.0:
        regime = "MNG"
    else:
        regime = "DPS"
    return n_cplx, z_cplx, regime


def _kramers_kronig_re_eps(
    omega_eval: float,
    eps_inf: float,
    omega_pe: float,
    gamma_e: float,
    lorentz_eps: list[dict[str, float]],
    scale_omega: float,
) -> float:
    """Compute Re[eps(omega)] from Im[eps(omega')] via mapped Gauss-Legendre Cauchy PV integral.

    Uses singularity subtraction:
      (2/pi) * P.V. int_0^inf [ w'*Im(eps(w')) / (w'^2 - w^2) ] dw'
      = (2/pi) * int_0^inf [ (w'*Im(eps(w')) - w*Im(eps(w))) / (w'^2 - w^2) ] dw'
    since P.V. int_0^inf [ 1 / (w'^2 - w^2) ] dw' == 0 identically!
    Substitution w' = scale * tan(u), u in [0, pi/2), transforms [0, inf) cleanly to [0, pi/2).
    """
    def _im_eps(w: float) -> float:
        im_v = 0.0
        if omega_pe > 0.0 and gamma_e > 0.0:
            im_v += (omega_pe * omega_pe * gamma_e) / (w * (w * w + gamma_e * gamma_e))
        for p in lorentz_eps:
            w0 = p["omega_0"]
            gam = p["gamma"]
            if gam > 0.0:
                d = w0 * w0 - w * w
                im_v += (p["num_coeff"] * gam * w) / (d * d + (gam * w) ** 2)
        return im_v

    # Composite Gauss-Legendre on [0, pi/2) split at u_eval = atan(omega_eval / scale)
    # and resonant frequencies (+/- gamma half-width) for machine-level accuracy on sharp poles!
    s = max(scale_omega, 1e-6)
    u_breaks = [0.0, math.pi / 2.0]
    w_marks: list[float] = [omega_eval, gamma_e]
    for p in lorentz_eps:
        w0_p, g_p = p["omega_0"], p["gamma"]
        w_marks.extend([w0_p, max(1e-9, w0_p - g_p), w0_p + g_p, max(1e-9, w0_p - 3.0 * g_p), w0_p + 3.0 * g_p])
    for w_mark in w_marks:
        if w_mark > 0.0:
            u_m = math.atan(w_mark / s)
            if 1e-9 < u_m < math.pi / 2.0 - 1e-9:
                u_breaks.append(u_m)
    u_breaks = sorted(set(u_breaks))

    # 48-point Gauss-Legendre nodes/weights on [-1, 1] via pure NumPy Golub-Welsch
    gl_n = 48
    idx = np.arange(1, gl_n, dtype=np.float64)
    beta = idx / np.sqrt(4.0 * idx * idx - 1.0)
    J = np.diag(beta, 1) + np.diag(beta, -1)
    nodes, vecs = np.linalg.eigh(J)
    weights = 2.0 * (vecs[0, :] ** 2)

    w_im_w = omega_eval * _im_eps(omega_eval)
    total = 0.0
    for i in range(len(u_breaks) - 1):
        ua, ub = u_breaks[i], u_breaks[i + 1]
        if ub - ua < 1e-14:
            continue
        mid = 0.5 * (ua + ub)
        half = 0.5 * (ub - ua)
        for xi, wi in zip(nodes, weights):
            u = mid + half * float(xi)
            cu = math.cos(u)
            if cu < 1e-12:
                continue
            wp = s * math.tan(u)
            dwp_du = s / (cu * cu)
            denom = wp * wp - omega_eval * omega_eval
            if abs(denom) < 1e-12 * max(1.0, omega_eval * omega_eval):
                continue
            num = wp * _im_eps(wp) - w_im_w
            total += half * float(wi) * (num / denom) * dwp_du

    return eps_inf + (2.0 / math.pi) * total


def _spp_at_omega(omega: float, eps_m: complex, eps_d: float, c_s: float) -> dict[str, Any]:
    """Compute exact planar metal-dielectric Surface Plasmon Polariton (SPP) dispersion."""
    k0 = omega / c_s
    denom = eps_m + eps_d
    if abs(denom) < 1e-14:
        return {
            "omega": omega,
            "is_bound_spp": False,
            "near_resonance_pole": True,
            "k_spp_over_k0": None,
            "bc_residual": None,
        }
    n_spp_sq = (eps_m * eps_d) / denom
    n_spp = _physical_sqrt(n_spp_sq)
    # Physical forward propagating & decaying along interface: Re(n_spp) >= 0, Im(n_spp) >= 0
    if n_spp.real < 0.0:
        n_spp = -n_spp
    k_spp = k0 * n_spp

    # Transverse decay constants away from interface: kz^2 = k_spp^2 - k0^2 * eps, Re(kz) >= 0
    kz_d_sq = k_spp * k_spp - (k0 * k0) * eps_d
    kz_m_sq = k_spp * k_spp - (k0 * k0) * eps_m
    kz_d = complex(np.sqrt(kz_d_sq))
    if kz_d.real < 0.0:
        kz_d = -kz_d
    kz_m = complex(np.sqrt(kz_m_sq))
    if kz_m.real < 0.0:
        kz_m = -kz_m

    # Verify exact pole-free TM boundary condition: eps_d * kz_m + eps_m * kz_d == 0
    # (equivalent to kz_m/eps_m + kz_d/eps_d == 0, but well-defined even at lossless ENZ eps_m == 0!)
    # Note: for a bound SPP (Re(eps_m) < -eps_d), both kz_d and kz_m decay away from the interface (Re(kz) > 0),
    # whereas in radiative/bulk regions the same branch square-root has same sign for Re(kz_d) & Re(kz_m).
    bc_scale = max(abs(eps_d * kz_m) + abs(eps_m * kz_d), k0 * abs(eps_d), 1e-30)
    bc_res: float | None = float(abs(eps_d * kz_m + eps_m * kz_d) / bc_scale) if (eps_m.real < -eps_d) else None
    is_bound = bool(
        eps_m.real < -eps_d
        and n_spp.real > math.sqrt(eps_d) * (1.0 - 1e-9)
        and kz_d.real > 0.0
        and kz_m.real > 0.0
    )
    prop_len = (1.0 / (2.0 * k_spp.imag)) if k_spp.imag > 1e-18 else None
    skin_d = (1.0 / kz_d.real) if kz_d.real > 1e-18 else None
    skin_m = (1.0 / kz_m.real) if kz_m.real > 1e-18 else None

    return {
        "omega": omega,
        "is_bound_spp": is_bound,
        "near_resonance_pole": False,
        "k_spp_over_k0": _cplx_dict(n_spp),
        "k_spp": _cplx_dict(k_spp),
        "kz_dielectric": _cplx_dict(kz_d),
        "kz_metal": _cplx_dict(kz_m),
        "propagation_length": prop_len,
        "penetration_depth_dielectric": skin_d,
        "penetration_depth_metal": skin_m,
        "tm_bc_residual": bc_res,
    }


def solve_metamaterial_drude_lorentz_dispersion(params: dict[str, Any]) -> dict[str, Any]:
    preset = _as_str(params.get("preset"), "preset", default="").lower()
    c_s = _as_float(params.get("c"), "c", default=C0_M_S, min_val=0.0, strict_min=True)

    # Defaults optionally populated by canonical presets
    if preset == "veselago_smith_srr":
        # Classic Smith et al. (2000) / Pendry microwave split-ring + wire DNG metamaterial (normalized GHz units)
        def_eps_inf, def_wpe, def_ge = 1.0, 10.0, 0.2
        def_mu_inf, def_mu_model, def_F, def_w0m, def_gm = 1.0, "pendry_srr", 0.56, 4.0, 0.15
        def_wmin, def_wmax = 1.0, 12.0
    elif preset == "drude_silver":
        # Drude silver optical plasmonics (eV units: omega_p = 9.0 eV, gamma = 0.02 eV, eps_inf = 3.7)
        def_eps_inf, def_wpe, def_ge = 3.7, 9.0, 0.02
        def_mu_inf, def_mu_model, def_F, def_w0m, def_gm = 1.0, "nonmagnetic", 0.0, 1.0, 0.0
        def_wmin, def_wmax = 0.5, 6.0
    elif preset == "drude_ideal":
        # Ideal textbook Drude plasma (omega_p = 1.0, gamma = 0.05, eps_inf = 1.0)
        def_eps_inf, def_wpe, def_ge = 1.0, 1.0, 0.05
        def_mu_inf, def_mu_model, def_F, def_w0m, def_gm = 1.0, "nonmagnetic", 0.0, 1.0, 0.0
        def_wmin, def_wmax = 0.1, 2.0
    elif preset == "":
        def_eps_inf, def_wpe, def_ge = 1.0, 10.0, 0.2
        def_mu_inf, def_mu_model, def_F, def_w0m, def_gm = 1.0, "pendry_srr", 0.56, 4.0, 0.15
        def_wmin, def_wmax = 1.0, 12.0
    else:
        raise ValueError(
            f"Unknown metamaterial preset '{preset}'; expected veselago_smith_srr, drude_silver, drude_ideal, or omit preset"
        )

    eps_inf = _as_float(params.get("eps_inf"), "eps_inf", default=def_eps_inf, min_val=0.0, strict_min=True)
    omega_pe = _as_float(params.get("omega_pe", params.get("omega_p")), "omega_pe", default=def_wpe, min_val=0.0)
    gamma_e = _as_float(params.get("gamma_e"), "gamma_e", default=def_ge, min_val=0.0)
    lorentz_eps = _parse_lorentz_poles(params.get("lorentz_eps"), "lorentz_eps")

    mu_inf = _as_float(params.get("mu_inf"), "mu_inf", default=def_mu_inf, min_val=0.0, strict_min=True)
    mu_model = _as_str(params.get("mu_model"), "mu_model", default=def_mu_model).lower()
    if mu_model not in ("nonmagnetic", "pendry_srr", "drude_lorentz"):
        raise ValueError(f"Unknown mu_model '{mu_model}'; expected nonmagnetic, pendry_srr, or drude_lorentz")
    F_srr = _as_float(params.get("F_srr", params.get("F")), "F_srr", default=def_F, min_val=0.0, max_val=0.999999)
    if mu_model == "pendry_srr" and F_srr >= mu_inf:
        raise ValueError("For passive Pendry SRR model, F_srr must be strictly less than mu_inf so mu(inf) > 0")
    omega_0m = _as_float(params.get("omega_0m"), "omega_0m", default=def_w0m, min_val=0.0, strict_min=True)
    gamma_m = _as_float(params.get("gamma_m"), "gamma_m", default=def_gm, min_val=0.0)
    lorentz_mu = _parse_lorentz_poles(params.get("lorentz_mu"), "lorentz_mu")

    omega_min = _as_float(params.get("omega_min"), "omega_min", default=def_wmin, min_val=0.0, strict_min=True)
    omega_max = _as_float(params.get("omega_max"), "omega_max", default=def_wmax, min_val=0.0, strict_min=True)
    if omega_max <= omega_min:
        raise ValueError("omega_max must be strictly greater than omega_min")
    num_points = _as_int(params.get("num_points"), "num_points", default=401, min_val=5, max_val=MAX_META_FREQ_POINTS)
    eps_d = _as_float(params.get("eps_dielectric"), "eps_dielectric", default=1.0, min_val=0.0, strict_min=True)
    check_kk = _as_bool(params.get("check_kramers_kronig"), "check_kramers_kronig", default=True)

    omegas = np.linspace(omega_min, omega_max, num_points)
    # Collect any undamped (gamma == 0) resonance poles so a uniform sweep grid never hits 0/0
    undamped_poles: list[float] = []
    for p in lorentz_eps:
        if p["gamma"] == 0.0:
            undamped_poles.append(p["omega_0"])
    if mu_model in ("pendry_srr", "drude_lorentz") and F_srr > 0.0 and gamma_m == 0.0:
        undamped_poles.append(omega_0m)
    for p in lorentz_mu:
        if p["gamma"] == 0.0:
            undamped_poles.append(p["omega_0"])

    if undamped_poles:
        dw_step = (omega_max - omega_min) / max(1, num_points - 1)
        for i in range(num_points):
            om_i = float(omegas[i])
            for wp in undamped_poles:
                if abs(om_i - wp) <= 1e-11 * max(1.0, wp):
                    nudge = 1e-6 * min(dw_step, wp)
                    omegas[i] = om_i + nudge if om_i + nudge <= omega_max else om_i - nudge
                    break

    eps_re = np.empty(num_points, dtype=np.float64)
    eps_im = np.empty(num_points, dtype=np.float64)
    mu_re = np.empty(num_points, dtype=np.float64)
    mu_im = np.empty(num_points, dtype=np.float64)
    n_re = np.empty(num_points, dtype=np.float64)
    n_im = np.empty(num_points, dtype=np.float64)
    z_re = np.empty(num_points, dtype=np.float64)
    z_im = np.empty(num_points, dtype=np.float64)
    regimes: list[str] = []

    min_im_eps = float("inf")
    min_im_mu = float("inf")
    min_im_n = float("inf")
    min_re_z = float("inf")
    max_nz_id_err = 0.0

    for i, om in enumerate(omegas):
        ep, mu = _eval_eps_mu(
            float(om), eps_inf, omega_pe, gamma_e, lorentz_eps, mu_inf, mu_model, F_srr, omega_0m, gamma_m, lorentz_mu
        )
        nv, zv, reg = _causal_n_and_z(ep, mu)
        eps_re[i], eps_im[i] = ep.real, ep.imag
        mu_re[i], mu_im[i] = mu.real, mu.imag
        n_re[i], n_im[i] = nv.real, nv.imag
        z_re[i], z_im[i] = zv.real, zv.imag
        regimes.append(reg)

        min_im_eps = min(min_im_eps, ep.imag)
        min_im_mu = min(min_im_mu, mu.imag)
        min_im_n = min(min_im_n, nv.imag)
        min_re_z = min(min_re_z, zv.real)

        # Check exact algebraic consistency n*z == mu and n/z == eps (when |eps| > 0)
        if abs(ep) > 1e-12 and abs(zv) > 1e-12:
            err1 = abs(nv * zv - mu) / max(1.0, abs(mu))
            err2 = abs(nv / zv - ep) / max(1.0, abs(ep))
            max_nz_id_err = max(max_nz_id_err, err1, err2)

    # Detect contiguous Veselago Double-Negative (DNG) bands and refine boundaries via bisection
    dng_bands: list[dict[str, Any]] = []
    in_dng = False
    seg_start = 0

    def _dng_margin(w: float) -> float:
        w_safe = w
        for wp in undamped_poles:
            if abs(w_safe - wp) <= 1e-12 * max(1.0, wp):
                w_safe = wp + 1e-11 * max(1.0, wp)
                break
        ep_w, mu_w = _eval_eps_mu(
            w_safe, eps_inf, omega_pe, gamma_e, lorentz_eps, mu_inf, mu_model, F_srr, omega_0m, gamma_m, lorentz_mu
        )
        # Strictly negative inside DNG: max(Re(eps), Re(mu)) < 0
        return max(ep_w.real, mu_w.real)

    def _bisect_dng_edge(a_w: float, b_w: float) -> float:
        fa = _dng_margin(a_w)
        lo, hi = a_w, b_w
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if hi - lo < 1e-13 * max(1.0, mid):
                return mid
            fm = _dng_margin(mid)
            if (fa < 0.0 and fm < 0.0) or (fa >= 0.0 and fm >= 0.0):
                lo, fa = mid, fm
            else:
                hi = mid
        return 0.5 * (lo + hi)

    for i in range(num_points):
        is_d = regimes[i] == "DNG"
        if is_d and not in_dng:
            in_dng = True
            seg_start = i
        elif (not is_d or i == num_points - 1) and in_dng:
            seg_end = i if is_d else (i - 1)
            w_lo = _bisect_dng_edge(float(omegas[seg_start - 1]), float(omegas[seg_start])) if seg_start > 0 else float(omegas[0])
            w_hi = _bisect_dng_edge(float(omegas[seg_end]), float(omegas[seg_end + 1])) if seg_end < num_points - 1 else float(omegas[-1])
            slice_n_re = n_re[seg_start : seg_end + 1]
            slice_n_im = n_im[seg_start : seg_end + 1]
            slice_w = omegas[seg_start : seg_end + 1]
            idx_min_n = int(np.argmin(slice_n_re))
            foms = [(-float(nr) / float(ni)) for nr, ni in zip(slice_n_re, slice_n_im) if ni > 1e-15]
            peak_fom = max(foms) if foms else None
            # Check if Re(n) == -1 exists inside this DNG band (Veselago flat lens frequency!)
            w_n_minus_1: float | None = None
            for j in range(len(slice_n_re) - 1):
                g0 = float(slice_n_re[j]) + 1.0
                g1 = float(slice_n_re[j + 1]) + 1.0
                if (g0 <= 0.0 <= g1) or (g0 >= 0.0 >= g1):
                    lo_n, hi_n = float(slice_w[j]), float(slice_w[j + 1])
                    f_lo_n = g0
                    for _ in range(60):
                        m_n = 0.5 * (lo_n + hi_n)
                        ep_m, mu_m = _eval_eps_mu(
                            m_n, eps_inf, omega_pe, gamma_e, lorentz_eps, mu_inf, mu_model, F_srr, omega_0m, gamma_m, lorentz_mu
                        )
                        nv_m, _, _ = _causal_n_and_z(ep_m, mu_m)
                        fm_n = nv_m.real + 1.0
                        if (f_lo_n <= 0.0 and fm_n <= 0.0) or (f_lo_n >= 0.0 and fm_n >= 0.0):
                            lo_n, f_lo_n = m_n, fm_n
                        else:
                            hi_n = m_n
                    w_n_minus_1 = 0.5 * (lo_n + hi_n)
                    break

            dng_bands.append(
                {
                    "omega_low": w_lo,
                    "omega_high": w_hi,
                    "bandwidth": w_hi - w_lo,
                    "min_Re_n": float(slice_n_re[idx_min_n]),
                    "omega_at_min_Re_n": float(slice_w[idx_min_n]),
                    "all_Re_n_negative": bool(np.all(slice_n_re < 0.0)),
                    "peak_figure_of_merit": peak_fom,
                    "veselago_n_minus_1_omega": w_n_minus_1,
                }
            )
            in_dng = False

    # Pole-causality audit (all poles must satisfy Im(omega_pole) <= 0!)
    poles_im: list[float] = []
    if omega_pe > 0.0:
        poles_im.append(-gamma_e)
    for p in lorentz_eps:
        poles_im.append(-0.5 * p["gamma"])
    if mu_model in ("pendry_srr", "drude_lorentz") and F_srr > 0.0:
        poles_im.append(-0.5 * gamma_m)
    for p in lorentz_mu:
        poles_im.append(-0.5 * p["gamma"])
    all_poles_causal = all(im_p <= 1e-15 for im_p in poles_im)

    passivity_eps_ok = bool(min_im_eps >= -1e-14)
    passivity_mu_ok = bool(min_im_mu >= -1e-14)
    passivity_n_ok = bool(min_im_n >= -1e-14)
    passivity_z_ok = bool(min_re_z >= -1e-14)

    # Kramers-Kronig Hilbert transform numerical verification (when eps has nonzero damping)
    has_eps_damping = bool((omega_pe > 0.0 and gamma_e > 0.0) or any(p["gamma"] > 0.0 for p in lorentz_eps))
    kk_checks: list[dict[str, Any]] = []
    max_kk_err: float | None = None
    if check_kk and has_eps_damping:
        raw_kk_w = params.get("kk_test_omegas")
        if raw_kk_w is not None:
            kk_ws = _as_float_list(raw_kk_w, "kk_test_omegas", min_len=1, max_len=16, min_val=0.0, strict_min=True)
        else:
            kk_ws = [
                float(omega_min + 0.25 * (omega_max - omega_min)),
                float(omega_min + 0.55 * (omega_max - omega_min)),
                float(omega_min + 0.85 * (omega_max - omega_min)),
            ]
        scale_w = max([omega_pe, 1.0] + [p["omega_0"] for p in lorentz_eps])
        max_kk_err = 0.0
        for wk in kk_ws:
            ep_exact, _ = _eval_eps_mu(
                wk, eps_inf, omega_pe, gamma_e, lorentz_eps, mu_inf, mu_model, F_srr, omega_0m, gamma_m, lorentz_mu
            )
            re_kk = _kramers_kronig_re_eps(wk, eps_inf, omega_pe, gamma_e, lorentz_eps, scale_w)
            abs_e = abs(re_kk - ep_exact.real)
            rel_e = abs_e / max(1.0, abs(ep_exact.real))
            max_kk_err = max(max_kk_err, rel_e)
            kk_checks.append(
                {
                    "omega": wk,
                    "Re_eps_analytic": ep_exact.real,
                    "Re_eps_kramers_kronig": re_kk,
                    "abs_error": abs_e,
                    "rel_error": rel_e,
                }
            )

    # Surface Plasmon Polariton (SPP) dispersion relation across frequency grid
    omega_sp_drude: float | None = None
    if omega_pe > 0.0 and len(lorentz_eps) == 0:
        omega_sp_drude = omega_pe / math.sqrt(eps_inf + eps_d)

    spp_samples: list[dict[str, Any]] = []
    max_spp_bc_res = 0.0
    bound_spp_count = 0
    # Sample SPP on a representative subset of frequencies + query_omegas
    spp_indices = np.unique(np.linspace(0, num_points - 1, min(num_points, 41), dtype=int))
    for idx_i in spp_indices:
        om_s = float(omegas[idx_i])
        ep_s = complex(float(eps_re[idx_i]), float(eps_im[idx_i]))
        sp = _spp_at_omega(om_s, ep_s, eps_d, c_s)
        spp_samples.append(sp)
        if sp["is_bound_spp"]:
            bound_spp_count += 1
        if sp.get("tm_bc_residual") is not None:
            max_spp_bc_res = max(max_spp_bc_res, float(sp["tm_bc_residual"]))

    # Optional query_omegas evaluation (full constitutive + SPP details)
    query_points: list[dict[str, Any]] = []
    if "query_omegas" in params and params["query_omegas"] is not None:
        q_oms = _as_float_list(params["query_omegas"], "query_omegas", min_len=1, max_len=128, min_val=0.0, strict_min=True)
        for qom in q_oms:
            ep_q, mu_q = _eval_eps_mu(
                qom, eps_inf, omega_pe, gamma_e, lorentz_eps, mu_inf, mu_model, F_srr, omega_0m, gamma_m, lorentz_mu
            )
            n_q, z_q, reg_q = _causal_n_and_z(ep_q, mu_q)
            sp_q = _spp_at_omega(qom, ep_q, eps_d, c_s)
            if sp_q.get("tm_bc_residual") is not None:
                max_spp_bc_res = max(max_spp_bc_res, float(sp_q["tm_bc_residual"]))
            query_points.append(
                {
                    "omega": qom,
                    "regime": reg_q,
                    "eps": _cplx_dict(ep_q),
                    "mu": _cplx_dict(mu_q),
                    "n": _cplx_dict(n_q),
                    "z": _cplx_dict(z_q),
                    "spp": sp_q,
                }
            )

    # Analytic lossless magnetic plasma frequency for Pendry SRR
    omega_mp_srr: float | None = None
    if mu_model == "pendry_srr" and F_srr > 0.0:
        omega_mp_srr = omega_0m * math.sqrt(mu_inf / (mu_inf - F_srr))

    kk_ok = (max_kk_err is None) or (max_kk_err < 1e-4)
    verified = bool(
        all_poles_causal
        and passivity_eps_ok
        and passivity_mu_ok
        and passivity_n_ok
        and passivity_z_ok
        and max_nz_id_err < 1e-12
        and max_spp_bc_res < 1e-11
        and kk_ok
    )

    return {
        "ok": True,
        "action": "metamaterial_drude_lorentz_dispersion",
        "verified": verified,
        "preset": preset or "custom",
        "model_params": {
            "eps_inf": eps_inf,
            "omega_pe": omega_pe,
            "gamma_e": gamma_e,
            "lorentz_eps_count": len(lorentz_eps),
            "mu_inf": mu_inf,
            "mu_model": mu_model,
            "F_srr": F_srr,
            "omega_0m": omega_0m,
            "omega_mp_srr_lossless": omega_mp_srr,
            "gamma_m": gamma_m,
            "lorentz_mu_count": len(lorentz_mu),
            "eps_dielectric_spp": eps_d,
        },
        "passivity_and_causality": {
            "all_poles_lower_half_plane": all_poles_causal,
            "passivity_Im_eps_nonnegative": passivity_eps_ok,
            "passivity_Im_mu_nonnegative": passivity_mu_ok,
            "passivity_Im_n_nonnegative": passivity_n_ok,
            "passivity_Re_z_nonnegative": passivity_z_ok,
            "min_Im_eps": min_im_eps,
            "min_Im_mu": min_im_mu,
            "min_Im_n": min_im_n,
            "min_Re_z": min_re_z,
            "max_nz_constitutive_error": max_nz_id_err,
            "kramers_kronig_checked": len(kk_checks) > 0,
            "kramers_kronig_max_rel_error": max_kk_err,
            "kramers_kronig_checks": kk_checks,
        },
        "has_veselago_dng_band": len(dng_bands) > 0,
        "veselago_dng_bands": dng_bands,
        "regime_counts": {r: regimes.count(r) for r in ("DPS", "ENG", "MNG", "DNG")},
        "spp_summary": {
            "eps_dielectric": eps_d,
            "omega_sp_drude_lossless": omega_sp_drude,
            "bound_spp_samples_count": bound_spp_count,
            "max_tm_bc_residual": max_spp_bc_res,
            "samples": spp_samples,
        },
        "query_points": query_points,
        "spectrum": {
            "omegas": omegas.tolist(),
            "eps_re": eps_re.tolist(),
            "eps_im": eps_im.tolist(),
            "mu_re": mu_re.tolist(),
            "mu_im": mu_im.tolist(),
            "n_re": n_re.tolist(),
            "n_im": n_im.tolist(),
            "z_re": z_re.tolist(),
            "z_im": z_im.tolist(),
            "regimes": regimes,
        },
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers & OpenAI Tool Execution Entry Points
# ---------------------------------------------------------------------------
def tool_acoustics_photonics_and_metamaterials_oracle(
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

        if m == "multilayer_transfer_matrix_tmm":
            return _finalize_result(solve_multilayer_transfer_matrix_tmm(p))
        if m == "photonic_crystal_bloch_bands":
            return _finalize_result(solve_photonic_crystal_bloch_bands(p))
        if m == "fresnel_brewster_tir_solver":
            return _finalize_result(solve_fresnel_brewster_tir_solver(p))
        if m == "acoustic_waveguide_and_helmholtz":
            return _finalize_result(solve_acoustic_waveguide_and_helmholtz(p))
        if m == "fdtd_wave_dispersion_and_pml":
            return _finalize_result(solve_fdtd_wave_dispersion_and_pml(p))
        if m == "metamaterial_drude_lorentz_dispersion":
            return _finalize_result(solve_metamaterial_drude_lorentz_dispersion(p))
        return _fail(
            f"Unknown {ORACLE_NAME} action/mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_acoustics_photonics_and_metamaterials_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_acoustics_photonics_and_metamaterials_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, runner & Wave 17-22 discovery aliases
execute_tool = dispatch_acoustics_photonics_and_metamaterials_oracle
run_acoustics_photonics_and_metamaterials_oracle = dispatch_acoustics_photonics_and_metamaterials_oracle
run_tool = dispatch_acoustics_photonics_and_metamaterials_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 6 wave-physics actions."""
    r_bragg = tool_acoustics_photonics_and_metamaterials_oracle(
        "multilayer_transfer_matrix_tmm",
        {
            "preset": "bragg_mirror",
            "n_high": 2.30,
            "n_low": 1.45,
            "num_pairs": 12,
            "lambda_design": 600.0,
            "wavelength_min": 450.0,
            "wavelength_max": 750.0,
            "num_points": 61,
            "polarization": "both",
        },
    )
    r_fp = tool_acoustics_photonics_and_metamaterials_oracle(
        "multilayer_transfer_matrix_tmm",
        {
            "preset": "fabry_perot",
            "n_inc": 1.0,
            "n_sub": 1.0,
            "n_cav": 1.5,
            "mirror_pairs": 3,
            "lambda_design": 1550.0,
            "wavelength": 1550.0,
            "polarization": "TE",
        },
    )
    r_pc = tool_acoustics_photonics_and_metamaterials_oracle(
        "photonic_crystal_bloch_bands",
        {"n1": 3.5, "n2": 1.5, "norm_freq_min": 0.001, "norm_freq_max": 0.8, "num_points": 401},
    )
    r_fres = tool_acoustics_photonics_and_metamaterials_oracle(
        "fresnel_brewster_tir_solver",
        {"n1": 1.5, "n2": 1.0, "angle_deg": 50.0, "wavelength": 632.8e-9},
    )
    r_wg = tool_acoustics_photonics_and_metamaterials_oracle(
        "acoustic_waveguide_and_helmholtz",
        {"op": "waveguide", "geometry": "rectangular", "a": 0.02286, "b": 0.01016, "m": 1, "n": 0, "frequency": 10.0e9},
    )
    r_cwg = tool_acoustics_photonics_and_metamaterials_oracle(
        "acoustic_waveguide_and_helmholtz",
        {"op": "waveguide", "geometry": "cylindrical", "radius": 0.01, "mode_type": "TE", "m": 1, "p": 1, "frequency": 12.0e9},
    )
    r_helm = tool_acoustics_photonics_and_metamaterials_oracle(
        "acoustic_waveguide_and_helmholtz",
        {"op": "helmholtz", "volume": 1.0e-3, "neck_radius": 0.015, "neck_length": 0.05, "end_correction_model": "flanged"},
    )
    r_fdtd = tool_acoustics_photonics_and_metamaterials_oracle(
        "fdtd_wave_dispersion_and_pml",
        {"op": "full", "dim": 1, "courant": 1.0, "ppw": 10.0, "pml_layers": 16, "target_R0": 1e-8, "run_1d_fdtd_verify": True},
    )
    r_meta = tool_acoustics_photonics_and_metamaterials_oracle(
        "metamaterial_drude_lorentz_dispersion",
        {"preset": "veselago_smith_srr", "num_points": 401, "check_kramers_kronig": True},
    )

    def _lt(val: Any, tol: float) -> bool:
        return isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) < tol

    checks = {
        "tmm_bragg_stopband_and_lossless_conservation": bool(
            r_bragg.get("ok")
            and r_bragg.get("verified")
            and r_bragg.get("peak_reflectivity", 0.0) > 0.999
            and _lt(r_bragg.get("max_energy_conservation_error"), 1e-12)
        ),
        "tmm_fabry_perot_exact_resonance_T1": bool(
            r_fp.get("ok") and r_fp.get("verified") and abs(r_fp.get("T", 0.0) - 1.0) < 1e-12
        ),
        "photonic_crystal_exact_qw_bandgap": bool(
            r_pc.get("ok")
            and r_pc.get("verified")
            and r_pc.get("num_bandgaps", 0) >= 1
            and _lt(r_pc.get("qw_gap_midgap_error"), 1e-10)
        ),
        "fresnel_brewster_and_tir_goos_hanchen": bool(
            r_fres.get("ok")
            and r_fres.get("verified")
            and _lt(r_fres.get("R_p_at_brewster"), 1e-24)
            and r_fres.get("is_tir") is True
            and abs(r_fres.get("R_s", 0.0) - 1.0) < 1e-12
            and abs(r_fres.get("R_p", 0.0) - 1.0) < 1e-12
        ),
        "waveguide_rect_vp_vg_c2_and_bessel_te11": bool(
            r_wg.get("ok")
            and r_wg.get("verified")
            and _lt(r_wg.get("max_vp_vg_c2_rel_error"), 1e-13)
            and r_cwg.get("ok")
            and r_cwg.get("verified")
            and abs(r_cwg.get("bessel_root", 0.0) - 1.8411837813406593) < 1e-12
            and r_helm.get("ok")
            and r_helm.get("verified")
        ),
        "fdtd_magic_step_zero_dispersion_and_pml": bool(
            r_fdtd.get("ok")
            and r_fdtd.get("verified")
            and _lt(r_fdtd.get("dispersion", {}).get("max_abs_phase_velocity_error"), 1e-14)
            and _lt(r_fdtd.get("pml_audit", {}).get("fdtd_1d_live_verification", {}).get("measured_reflection_R"), 1e-4)
        ),
        "metamaterial_veselago_dng_and_kk_passivity": bool(
            r_meta.get("ok")
            and r_meta.get("verified")
            and r_meta.get("has_veselago_dng_band") is True
            and r_meta.get("passivity_and_causality", {}).get("passivity_Im_eps_nonnegative") is True
            and r_meta.get("passivity_and_causality", {}).get("passivity_Im_mu_nonnegative") is True
            and _lt(r_meta.get("passivity_and_causality", {}).get("kramers_kronig_max_rel_error"), 1e-4)
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": ORACLE_NAME,
            "tool_number": TOOL_NUMBER,
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "bragg_peak_R": r_bragg.get("peak_reflectivity"),
                "bragg_energy_err": r_bragg.get("max_energy_conservation_error"),
                "fabry_perot_T": r_fp.get("T"),
                "pc_first_gap_ratio": r_pc["bandgaps"][0]["gap_midgap_ratio"] if r_pc.get("bandgaps") else None,
                "pc_qw_gap_err": r_pc.get("qw_gap_midgap_error"),
                "fresnel_brewster_Rp": r_fres.get("R_p_at_brewster"),
                "fresnel_tir_gh_s_over_lam": r_fres.get("goos_hanchen_shift_s_over_lambda"),
                "wg_vp_vg_err": r_wg.get("max_vp_vg_c2_rel_error"),
                "cwg_te11_bessel_root": r_cwg.get("bessel_root"),
                "fdtd_magic_vel_err": r_fdtd.get("dispersion", {}).get("max_abs_phase_velocity_error"),
                "fdtd_pml_measured_R": r_fdtd.get("pml_audit", {}).get("fdtd_1d_live_verification", {}).get("measured_reflection_R"),
                "meta_dng_bands": len(r_meta.get("veselago_dng_bands", [])),
                "meta_kk_max_rel_err": r_meta.get("passivity_and_causality", {}).get("kramers_kronig_max_rel_error"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 22D Tool #75: Deterministic Computational Electromagnetics, "
            "Photonics, Acoustics & Metamaterials Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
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
                f"[Wave 22D Tool #75 Acoustics/Photonics/Metamaterials Oracle DEMO] "
                f"BraggR={s['bragg_peak_R']:.6f} | "
                f"FP_T={s['fabry_perot_T']:.6f} | "
                f"PC_GapErr={s['pc_qw_gap_err']:.2e} | "
                f"BrewsterRp={s['fresnel_brewster_Rp']:.2e} | "
                f"TE11_j'={s['cwg_te11_bessel_root']:.8f} | "
                f"FDTD_S1_Err={s['fdtd_magic_vel_err']:.2e} | "
                f"PML_R={s['fdtd_pml_measured_R']:.2e} | "
                f"KK_Err={s['meta_kk_max_rel_err']:.2e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_acoustics_photonics_and_metamaterials_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
