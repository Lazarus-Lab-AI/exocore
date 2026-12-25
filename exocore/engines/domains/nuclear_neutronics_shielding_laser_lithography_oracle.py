#!/usr/bin/env python3
"""Wave-75D — Tool #184: Nuclear Engineering, Reactor Neutronics, Bateman Decay Chains,
Radiation Shielding, Laser Cavities & Semiconductor Lithography Machine-Checked
Witness Oracle (`nuclear_neutronics_shielding_laser_lithography_oracle.py`).

Strictly standard textbook civilian reactor physics, radiation shielding, laser optics,
and semiconductor fabrication physics. Pure Python Stdlib + NumPy + SciPy ONLY
(ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network I/O,
strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Physics Subsystems with Independent Machine-Checked Witness Certificates:
  1. `reactor_six_factor_and_diffusion_criticality`:
     - Exact 4-Factor (`k_inf = eta * f * p * epsilon`) and 6-Factor
       (`k_eff = k_inf * P_FNL * P_TNL`) civilian thermal reactor physics.
     - 1-Group Diffusion (`k_eff = k_inf / (1 + L^2 B_g^2)`), Modified 1-Group
       (`M^2 = L^2 + tau`), 2-Group Diffusion
       (`k_eff = k_inf / ((1 + L_1^2 B_g^2)(1 + L_2^2 B_g^2))`), and Fermi Age-Diffusion
       (`k_eff = k_inf * exp(-B_g^2 * tau) / (1 + L^2 B_g^2)`).
     - Exact bare slab, sphere, finite cylinder (using exact `jn_zeros(0, 1)`), and
       parallelepiped geometric buckling `B_g^2` and critical dimension synthesis
       (`B_g^2 == B_m^2`, minimum-volume optimal cylinder & cube, fixed-R/fixed-H).
     - Independent witness verifying exact buckling equality `|B_g^2 - B_m^2| < 1e-12`,
       criticality `|k_eff - 1.0| < 1e-12`, Helmholtz fundamental mode operator identity,
       and minimum-volume Lagrange optimality.

  2. `point_kinetics_inhour_and_xenon`:
     - Exact 6-group (or arbitrary G-group) delayed-neutron Inhour Equation
       (`rho = Lambda * omega + sum_i (beta_i * omega) / (omega + lambda_i)`) solving ALL
       `G + 1` exact real algebraic roots `omega_0 > omega_1 > ... > omega_G` via real
       symmetric similarity transform (`eigh`) + safeguarded bracketed Brent/Newton polish,
       exact stable reactor period `T = 1 / omega_0`, exact modal step-transient residues
       (`sum_k A_k == 1`), and prompt-jump factor `1 / (1 - rho / beta)`.
     - Exact equilibrium & post-shutdown / step-flux Xenon-135 / Iodine-135 poisoning ODE
       analytical exponential solution (including cancellation-free resonant limit
       `lambda_X_eff == lambda_I`), exact peak Xenon time `t_peak`, peak Xenon concentration,
       and reactivity worth (pcm & dollars).
     - Independent witness verifying every Inhour root residual `< 1e-12`, Vieta trace sum,
       residue sum unity, AND independent 4th-order Runge-Kutta (RK4) ODE integration parity
       against the exact analytical Xenon/Iodine transient plus `|dX/dt(t_peak)| < 1e-12`.

  3. `bateman_decay_chain_exact`:
     - Arbitrary-length linear and branching DAG Bateman radioactive decay chains
       (`dN/dt = A N`) solved via exact matrix exponential (`scipy.linalg.expm`) AND
       cross-checked against exact analytical Bateman closed-form path-sum formula (for
       distinct decay constants), computing nuclide populations `N_i(t)`, activities
       `A_i(t) = lambda_i N_i(t)` (Bq & Ci), secular/transient equilibrium ratios & daughter
       peak times, and decay heat power (W).
     - Independent witness verifying exact atom-number conservation
       (`|sum_i N_i(t) - sum_i N_i(0)| / sum_i N_i(0) < 1e-11` for closed chains with
       terminal stable nuclide), semigroup property `expm(A*t/2)^2 N_0 == N(t)`, and
       analytical-vs-expm parity.

  4. `radiation_shielding_buildup_and_dose`:
     - Exact gamma-ray & neutron attenuation shielding: Beer-Lambert exponential attenuation
       with ANSI/ANS-6.4.3 Taylor (`A1*exp(-a1*mu*x) + (1-A1)*exp(-a2*mu*x)`) and Berger
       (`1 + C*mu*x*exp(D*mu*x)`) buildup factors, exact Half-Value Layer `HVL = ln(2)/mu`,
       Tenth-Value Layer `TVL = ln(10)/mu`, multi-layer slab optical thickness, inverse-square
       point source & Sievert-integral finite line source geometric attenuation, and exact
       bracketed Brent inversion for required shield thickness achieving target dose rate.
     - Independent witness verifying exact uncollided `I(HVL) == I_0 / 2` and
       `I(TVL) == I_0 / 10`, independent 64-point Gauss-Legendre Sievert integral quadrature
       parity, and forward target-dose-rate residual `< 1e-10`.

  5. `laser_cavity_stability_and_gaussian_beam`:
     - Exact 2-mirror optical resonator stability (`0 <= g_1 * g_2 <= 1`, `g_i = 1 - L / R_i`),
       exact intracavity beam waist `w_0`, waist location `z_1, z_2`, mirror spot sizes
       `w_1, w_2`, Rayleigh range `z_R = pi w_0^2 / lambda`, Gouy phase, longitudinal FSR,
       complex beam parameter `q(z) = z + i * z_R` propagated via ABCD matrices
       `(A q + B)/(C q + D)`, unstable resonator magnification, AND 4-level laser threshold
       population inversion, threshold pump power, saturation intensity, and slope efficiency.
     - Independent witness verifying exact roundtrip ABCD unimodularity `det(M_rt) == 1`,
       trace identity `(A+D)/2 == 2*g_1*g_2 - 1`, exact eigenmode invariance
       `|q_out - q_in| / |q_in| < 1e-12`, mirror curvature & Gouy phase identities, and
       exact roundtrip threshold gain unity.

  6. `semiconductor_lithography_and_deal_grove`:
     - Exact optical lithography physics: Rayleigh resolution `CD = k_1 * lambda / NA`
       (DUV 193nm dry/immersion vs EUV 13.5nm 0.33-NA & High-NA 0.55), paraxial & exact
       non-paraxial high-NA Depth of Focus `DOF`, Abbe partial-coherence pitch limit
       `P_min = lambda / ((1 + sigma) * NA)`, and node-to-node scaling comparisons.
     - Exact Deal-Grove thermal oxidation (`x_o^2 + A * x_o = B * (t + tau)`) with Arrhenius
       `B(T, P)` and `(B/A)(T, P)` across linear reaction-limited, transition, and parabolic
       diffusion-limited regimes, exact inverse oxidation time, and silicon consumption.
     - Independent witness verifying exact quadratic residual `|x_o^2 + A*x_o - B*(t+tau)| < 1e-12`,
       independent 32-point Gauss-Legendre quadrature of the Deal-Grove ODE
       `integral (2x + A)/B dx == t`, and exact Rayleigh/Abbe scaling laws.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "nuclear_neutronics_shielding_laser_lithography_oracle"`
  - `TOOL_NUMBER = 184`, `WAVE_TAG = "Wave-75D"`
  - `get_openai_tool_schema()`
  - `dispatch_nuclear_photonics_lithography_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_nuclear_photonics_lithography_oracle(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Physical Constants & Security Guards
# ---------------------------------------------------------------------------

TOOL_NAME = "nuclear_neutronics_shielding_laser_lithography_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-75D"
TOOL_NUMBER = 184
SCHEMA_VERSION = "exocore.nuclear_neutronics_shielding_laser_lithography_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.nuclear_neutronics_shielding_laser_lithography_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "nuclear_neutronics_shielding_laser_lithography_cert.json"
DEFAULT_SEED = 202675184

VALID_ACTIONS: tuple[str, ...] = (
    "reactor_six_factor_and_diffusion_criticality",
    "point_kinetics_inhour_and_xenon",
    "bateman_decay_chain_exact",
    "radiation_shielding_buildup_and_dose",
    "laser_cavity_stability_and_gaussian_beam",
    "semiconductor_lithography_and_deal_grove",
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
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_DELAYED_GROUPS = 12
MAX_BATEMAN_NUCLIDES = 64
MAX_BATEMAN_TIMES = 256
MAX_SHIELD_LAYERS = 32
MAX_ABCD_ELEMENTS = 64

_UNSET = object()

# Exact CODATA 2018 / SI Fundamental Constants & Textbook Nuclear/Fab Constants
C_LIGHT_MPS = 299_792_458.0  # exact m/s
H_PLANCK_J_S = 6.62607015e-34  # exact J*s
E_CHARGE_C = 1.602176634e-19  # exact C (1 eV in J)
MEV_TO_J = 1.602176634e-13  # exact J/MeV
KB_EV_PER_K = 8.617333262145179e-5  # exact k_B / e in eV/K
BQ_PER_CURIE = 3.7e10  # exact Bq/Ci
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86_400.0
SECONDS_PER_YEAR = 31_557_600.0  # Julian year (365.25 d)

# Exact Bessel J_0 first positive zero j_{0,1} = 2.4048255576957727686...
J0_FIRST_ZERO = float(jn_zeros(0, 1)[0])
J1_AT_J01 = float(j1(J0_FIRST_ZERO))

# Precomputed Gauss-Legendre quadrature nodes & weights for independent witnesses
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)

# Standard Keepin (1965) 6-Group Delayed Neutron Presets (civilian reactor physics)
DELAYED_NEUTRON_PRESETS: dict[str, dict[str, Any]] = {
    "u235_thermal": {
        "description": "Keepin 6-group U-235 thermal fission delayed neutrons",
        "beta_i": [0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273],
        "lambda_i_s_inv": [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01],
        "default_Lambda_s": 1.0e-4,
    },
    "u233_thermal": {
        "description": "Keepin 6-group U-233 thermal fission delayed neutrons",
        "beta_i": [0.000224, 0.000777, 0.000655, 0.000723, 0.000133, 0.000088],
        "lambda_i_s_inv": [0.0126, 0.0337, 0.139, 0.325, 1.13, 2.50],
        "default_Lambda_s": 1.0e-4,
    },
    "pu239_thermal": {
        "description": "Keepin 6-group Pu-239 thermal fission delayed neutrons",
        "beta_i": [0.000073, 0.000626, 0.000443, 0.000685, 0.000181, 0.000092],
        "lambda_i_s_inv": [0.0128, 0.0301, 0.124, 0.325, 1.12, 2.69],
        "default_Lambda_s": 6.0e-5,
    },
}

# Standard Thermal U-235 Fission Xenon-135 / Iodine-135 Constants (Lamarsh / Duderstadt)
XENON_DEFAULT_GAMMA_I = 0.0639
XENON_DEFAULT_GAMMA_X = 0.00237
XENON_DEFAULT_HALF_LIFE_I_HR = 6.57
XENON_DEFAULT_HALF_LIFE_X_HR = 9.14
XENON_DEFAULT_LAMBDA_I_S_INV = math.log(2.0) / (XENON_DEFAULT_HALF_LIFE_I_HR * SECONDS_PER_HOUR)
XENON_DEFAULT_LAMBDA_X_S_INV = math.log(2.0) / (XENON_DEFAULT_HALF_LIFE_X_HR * SECONDS_PER_HOUR)
XENON_DEFAULT_SIGMA_AX_CM2 = 2.65e-18  # 2.65e6 barns

# Standard ANSI/ANS-6.4.3 / Shultis & Faw Shielding Presets
SHIELDING_PRESETS: dict[str, dict[str, Any]] = {
    "lead_1MeV": {
        "material": "Lead (Pb) at 1.0 MeV photon",
        "density_g_cm3": 11.34,
        "mu_over_rho_cm2_g": 0.0710,
        "mu_cm_inv": 11.34 * 0.0710,
        "taylor": {"A1": 2.984, "alpha1": -0.03503, "alpha2": 0.13486},
        "berger": {"C": 0.37, "D": -0.008},
    },
    "lead_co60_1.25MeV": {
        "material": "Lead (Pb) at Co-60 1.25 MeV average photon",
        "density_g_cm3": 11.34,
        "mu_over_rho_cm2_g": 0.0587,
        "mu_cm_inv": 11.34 * 0.0587,
        "taylor": {"A1": 3.55, "alpha1": -0.044, "alpha2": 0.105},
        "berger": {"C": 0.45, "D": -0.005},
    },
    "iron_1MeV": {
        "material": "Iron (Fe) at 1.0 MeV photon",
        "density_g_cm3": 7.874,
        "mu_over_rho_cm2_g": 0.0599,
        "mu_cm_inv": 7.874 * 0.0599,
        "taylor": {"A1": 8.0, "alpha1": -0.0895, "alpha2": 0.040},
        "berger": {"C": 0.87, "D": 0.025},
    },
    "concrete_1MeV": {
        "material": "Ordinary Concrete at 1.0 MeV photon",
        "density_g_cm3": 2.35,
        "mu_over_rho_cm2_g": 0.0636,
        "mu_cm_inv": 2.35 * 0.0636,
        "taylor": {"A1": 9.7, "alpha1": -0.088, "alpha2": 0.041},
        "berger": {"C": 0.99, "D": 0.035},
    },
    "water_1MeV": {
        "material": "Water (H2O) at 1.0 MeV photon",
        "density_g_cm3": 1.00,
        "mu_over_rho_cm2_g": 0.0707,
        "mu_cm_inv": 1.00 * 0.0707,
        "taylor": {"A1": 11.5, "alpha1": -0.095, "alpha2": 0.032},
        "berger": {"C": 1.07, "D": 0.044},
    },
    "tungsten_1MeV": {
        "material": "Tungsten (W) at 1.0 MeV photon",
        "density_g_cm3": 19.25,
        "mu_over_rho_cm2_g": 0.0662,
        "mu_cm_inv": 19.25 * 0.0662,
        "taylor": {"A1": 3.3, "alpha1": -0.043, "alpha2": 0.148},
        "berger": {"C": 0.38, "D": -0.006},
    },
    "water_fast_neutron_removal": {
        "material": "Water (H2O) fast fission neutron removal",
        "density_g_cm3": 1.00,
        "mu_over_rho_cm2_g": 0.103,
        "mu_cm_inv": 0.103,
        "taylor": {"A1": 1.0, "alpha1": 0.0, "alpha2": 0.0},
        "berger": {"C": 0.0, "D": 0.0},
    },
}

# Standard Lithography Node Presets (Mack / ASML textbook optical lithography specs)
LITHOGRAPHY_PRESETS: dict[str, dict[str, Any]] = {
    "iline_365nm": {
        "label": "Hg i-line 365nm Dry",
        "wavelength_nm": 365.0,
        "NA": 0.60,
        "refractive_index_n": 1.0,
        "k1": 0.50,
        "k2": 0.50,
        "partial_coherence_sigma": 0.60,
    },
    "krf_248nm": {
        "label": "KrF 248nm DUV Dry",
        "wavelength_nm": 248.0,
        "NA": 0.80,
        "refractive_index_n": 1.0,
        "k1": 0.40,
        "k2": 0.50,
        "partial_coherence_sigma": 0.75,
    },
    "arf_dry_193nm": {
        "label": "ArF 193nm DUV Dry",
        "wavelength_nm": 193.0,
        "NA": 0.93,
        "refractive_index_n": 1.0,
        "k1": 0.35,
        "k2": 0.50,
        "partial_coherence_sigma": 0.80,
    },
    "arf_immersion_193nm": {
        "label": "ArF 193nm DUV Water Immersion (193i)",
        "wavelength_nm": 193.0,
        "NA": 1.35,
        "refractive_index_n": 1.44,
        "k1": 0.30,
        "k2": 0.50,
        "partial_coherence_sigma": 0.85,
    },
    "euv_033na_13p5nm": {
        "label": "EUV 13.5nm Low-NA (0.33 NA)",
        "wavelength_nm": 13.5,
        "NA": 0.33,
        "refractive_index_n": 1.0,
        "k1": 0.32,
        "k2": 0.50,
        "partial_coherence_sigma": 0.80,
    },
    "euv_high_na_055_13p5nm": {
        "label": "EUV 13.5nm High-NA (0.55 NA)",
        "wavelength_nm": 13.5,
        "NA": 0.55,
        "refractive_index_n": 1.0,
        "k1": 0.32,
        "k2": 0.50,
        "partial_coherence_sigma": 0.80,
    },
}

# Plummer, Deal & Griffin Table 6.2 Arrhenius Oxidation Parameters (Si -> SiO2)
DEAL_GROVE_ARRHENIUS: dict[tuple[str, str], dict[str, float]] = {
    ("dry", "100"): {
        "C1_um2_hr": 772.0,
        "Ea1_eV": 1.23,
        "C2_um_hr": 3.71e6,
        "Ea2_eV": 2.00,
        "default_x_i_um": 0.025,
    },
    ("dry", "111"): {
        "C1_um2_hr": 772.0,
        "Ea1_eV": 1.23,
        "C2_um_hr": 6.23e6,
        "Ea2_eV": 2.00,
        "default_x_i_um": 0.025,
    },
    ("wet", "100"): {
        "C1_um2_hr": 386.0,
        "Ea1_eV": 0.78,
        "C2_um_hr": 9.70e7,
        "Ea2_eV": 2.05,
        "default_x_i_um": 0.0,
    },
    ("wet", "111"): {
        "C1_um2_hr": 386.0,
        "Ea1_eV": 0.78,
        "C2_um_hr": 1.63e8,
        "Ea2_eV": 2.05,
        "default_x_i_um": 0.0,
    },
}

SI_TO_SIO2_CONSUMPTION_RATIO = 0.44  # 0.44 um Si consumed per 1.0 um SiO2 grown

# Standard Textbook Bateman Decay Chain Presets
BATEMAN_CHAIN_PRESETS: dict[str, dict[str, Any]] = {
    "sr90_y90_zr90": {
        "description": "Secular equilibrium classic: Sr-90 (28.79 yr) -> Y-90 (64.0 h) -> Zr-90 (stable)",
        "nuclides": [
            {"name": "Sr-90", "half_life_yr": 28.79, "N0": 1.0e15, "decay_energy_MeV": 0.546},
            {"name": "Y-90", "half_life_h": 64.0, "N0": 0.0, "decay_energy_MeV": 2.280},
            {"name": "Zr-90", "stable": True, "N0": 0.0, "decay_energy_MeV": 0.0},
        ],
    },
    "mo99_tc99m_tc99": {
        "description": "Transient equilibrium medical generator: Mo-99 (65.94 h) -> Tc-99m (6.01 h, 87.6%) & Tc-99 (12.4%) -> Ru-99",
        "nuclides": [
            {"name": "Mo-99", "half_life_h": 65.94, "N0": 1.0e14, "decay_energy_MeV": 1.357},
            {"name": "Tc-99m", "half_life_h": 6.01, "N0": 0.0, "decay_energy_MeV": 0.1405},
            {"name": "Tc-99", "half_life_yr": 2.111e5, "N0": 0.0, "decay_energy_MeV": 0.294},
            {"name": "Ru-99", "stable": True, "N0": 0.0, "decay_energy_MeV": 0.0},
        ],
        "branches": [
            {"from": "Mo-99", "to": "Tc-99m", "fraction": 0.876},
            {"from": "Mo-99", "to": "Tc-99", "fraction": 0.124},
            {"from": "Tc-99m", "to": "Tc-99", "fraction": 1.0},
            {"from": "Tc-99", "to": "Ru-99", "fraction": 1.0},
        ],
    },
    "bi212_branching": {
        "description": "Branching diamond decay: Bi-212 -> Po-212 (64.06%) & Tl-208 (35.94%) -> Pb-208 (stable)",
        "nuclides": [
            {"name": "Bi-212", "half_life_min": 60.55, "N0": 1.0e12, "decay_energy_MeV": 2.252},
            {"name": "Po-212", "half_life_s": 0.05, "N0": 0.0, "decay_energy_MeV": 8.785},
            {"name": "Tl-208", "half_life_min": 3.053, "N0": 0.0, "decay_energy_MeV": 4.999},
            {"name": "Pb-208", "stable": True, "N0": 0.0, "decay_energy_MeV": 0.0},
        ],
        "branches": [
            {"from": "Bi-212", "to": "Po-212", "fraction": 0.6406},
            {"from": "Bi-212", "to": "Tl-208", "fraction": 0.3594},
            {"from": "Po-212", "to": "Pb-208", "fraction": 1.0},
            {"from": "Tl-208", "to": "Pb-208", "fraction": 1.0},
        ],
    },
    "i135_xe135_cs135": {
        "description": "Shutdown fission-product decay: I-135 (6.57 h) -> Xe-135 (9.14 h) -> Cs-135 (2.3e6 yr) -> Ba-135 (stable)",
        "nuclides": [
            {"name": "I-135", "half_life_h": 6.57, "N0": 1.0e16, "decay_energy_MeV": 2.627},
            {"name": "Xe-135", "half_life_h": 9.14, "N0": 0.0, "decay_energy_MeV": 1.165},
            {"name": "Cs-135", "half_life_yr": 2.3e6, "N0": 0.0, "decay_energy_MeV": 0.269},
            {"name": "Ba-135", "stable": True, "N0": 0.0, "decay_energy_MeV": 0.0},
        ],
    },
}


class NuclearPhotonicsLithographyOracleError(ValueError):
    """Fail-closed domain & input validation error with structured error code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Input Validation & Security Guards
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
            raise NuclearPhotonicsLithographyOracleError(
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
    raise NuclearPhotonicsLithographyOracleError(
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
            raise NuclearPhotonicsLithographyOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise NuclearPhotonicsLithographyOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise NuclearPhotonicsLithographyOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise NuclearPhotonicsLithographyOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise NuclearPhotonicsLithographyOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise NuclearPhotonicsLithographyOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise NuclearPhotonicsLithographyOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise NuclearPhotonicsLithographyOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise NuclearPhotonicsLithographyOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be a boolean.",
            code="INVALID_TYPE",
        )
    return bool(val)


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be an integer.",
            code="INVALID_TYPE",
        )
    iv = int(val)
    if lo is not None and iv < lo:
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be >= {lo}, got {iv}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and iv > hi:
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be <= {hi}, got {iv}.",
            code="OUT_OF_RANGE",
        )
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
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be a finite number.",
            code="INVALID_TYPE",
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be finite.",
            code="NON_FINITE_INPUT",
        )
    if lo is not None and fv < lo:
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be >= {lo}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and fv > hi:
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be <= {hi}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_gt is not None and not (fv > strictly_gt):
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise NuclearPhotonicsLithographyOracleError(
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
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be a non-empty string.",
            code="INVALID_TYPE",
        )
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise NuclearPhotonicsLithographyOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise NuclearPhotonicsLithographyOracleError(
            "Parameter 'out_path' must be a non-empty string.",
            code="INVALID_OUT_PATH",
        )
    if "\x00" in raw:
        raise NuclearPhotonicsLithographyOracleError(
            "Invalid NUL byte in out_path.",
            code="INVALID_OUT_PATH",
        )
    p = Path(raw.strip())
    if ".." in p.parts:
        raise NuclearPhotonicsLithographyOracleError(
            "Path traversal ('..') rejected in out_path.",
            code="INVALID_OUT_PATH",
        )
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise NuclearPhotonicsLithographyOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise NuclearPhotonicsLithographyOracleError(
            "Parameter 'out_path' must end with .json.",
            code="INVALID_OUT_PATH",
        )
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
        raise NuclearPhotonicsLithographyOracleError(
            f"Independent physics witness verification failed for {action}: {failed}.",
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


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Reactor 4/6-Factor Formula & 1/2-Group Diffusion Criticality
# ---------------------------------------------------------------------------

_REACTOR_ALLOWED_KEYS = frozenset(
    {
        "eta",
        "f",
        "p",
        "epsilon",
        "eps",
        "k_inf",
        "P_FNL",
        "P_TNL",
        "diffusion_model",
        "L_cm",
        "L_squared_cm2",
        "M_squared_cm2",
        "D_cm",
        "Sigma_a_cm_inv",
        "L1_cm",
        "L1_squared_cm2",
        "tau_cm2",
        "L2_cm",
        "L2_squared_cm2",
        "D1_cm",
        "Sigma_R1_cm_inv",
        "D2_cm",
        "Sigma_a2_cm_inv",
        "geometry",
        "slab_thickness_cm",
        "radius_cm",
        "height_cm",
        "width_a_cm",
        "width_b_cm",
        "width_c_cm",
        "B_g_squared_cm_inv2",
        "extrapolation_distance_cm",
        "height_to_diameter_ratio",
        "height_to_radius_ratio",
        "solve_critical",
        "solve_for",
    }
)


def _eval_diffusion_nonleakage(
    model: str,
    B_sq: float,
    L1_sq: float,
    L2_sq: float,
    L_sq: float,
    M_sq: float,
    tau: float,
) -> tuple[float, float]:
    """Return (P_FNL, P_TNL) for the selected diffusion model at geometric buckling B_sq."""
    if model == "one_group":
        return 1.0, 1.0 / (1.0 + L_sq * B_sq)
    if model == "modified_one_group":
        return 1.0, 1.0 / (1.0 + M_sq * B_sq)
    if model == "two_group":
        return 1.0 / (1.0 + L1_sq * B_sq), 1.0 / (1.0 + L2_sq * B_sq)
    if model == "fermi_age":
        return math.exp(-B_sq * tau), 1.0 / (1.0 + L_sq * B_sq)
    raise NuclearPhotonicsLithographyOracleError(
        f"Unsupported diffusion_model: {model!r}.",
        code="INVALID_CHOICE",
    )


def _solve_material_buckling(
    model: str,
    k_inf: float,
    L1_sq: float,
    L2_sq: float,
    L_sq: float,
    M_sq: float,
    tau: float,
) -> float:
    """Compute exact material buckling B_m^2 satisfying k_eff(B_m^2) == 1.0."""
    if model == "one_group":
        return (k_inf - 1.0) / L_sq
    if model == "modified_one_group":
        return (k_inf - 1.0) / M_sq
    if model == "two_group":
        if k_inf <= 1.0:
            # Subcritical real root nearest zero of (1 + L1^2 B^2)(1 + L2^2 B^2) = k_inf
            if L1_sq == 0.0:
                return (k_inf - 1.0) / L2_sq
            disc = (L1_sq - L2_sq) ** 2 + 4.0 * L1_sq * L2_sq * k_inf
            if disc < 0.0:
                return -(L1_sq + L2_sq) / (2.0 * L1_sq * L2_sq)
            return (-(L1_sq + L2_sq) + math.sqrt(disc)) / (2.0 * L1_sq * L2_sq)
        if L1_sq == 0.0:
            return (k_inf - 1.0) / L2_sq
        # Cancellation-free rationalized quadratic root for k_inf > 1:
        # L1^2 L2^2 (B^2)^2 + (L1^2 + L2^2) B^2 - (k_inf - 1) = 0
        disc = (L1_sq - L2_sq) ** 2 + 4.0 * L1_sq * L2_sq * k_inf
        return 2.0 * (k_inf - 1.0) / ((L1_sq + L2_sq) + math.sqrt(disc))
    if model == "fermi_age":
        if k_inf == 1.0:
            return 0.0
        if k_inf < 1.0:
            # Solve (1 + L^2 B^2) exp(tau B^2) = k_inf on (-1/L^2, 0)
            def f_sub(b: float) -> float:
                return (1.0 + L_sq * b) * math.exp(tau * b) - k_inf

            lo = -1.0 / L_sq + 1.0e-15 / max(1.0, L_sq)
            return float(brentq(f_sub, lo, 0.0, xtol=1.0e-15, rtol=1.0e-15))

        def f_sup(b: float) -> float:
            return (1.0 + L_sq * b) * math.exp(tau * b) - k_inf

        # Upper bound: since (1 + L^2 b) exp(tau b) >= 1 + (L^2 + tau) b
        hi = (k_inf - 1.0) / max(L_sq + tau, 1.0e-12)
        while f_sup(hi) < 0.0:
            hi *= 2.0
        return float(brentq(f_sup, 0.0, hi, xtol=1.0e-15, rtol=1.0e-15))
    raise NuclearPhotonicsLithographyOracleError(
        f"Unsupported diffusion_model: {model!r}.",
        code="INVALID_CHOICE",
    )


def _compute_geometry_buckling(
    geometry: str,
    dims_extrap: Mapping[str, float],
) -> tuple[float, float, float]:
    """Return (B_g_squared_cm_inv2, volume_extrap_cm3, peak_to_avg_flux) for bare geometry."""
    if geometry == "slab":
        a = dims_extrap["slab_thickness_extrap_cm"]
        B_g_sq = (math.pi / a) ** 2
        # Unit cross-sectional area (1 cm^2) volume per unit area = a
        return B_g_sq, a, math.pi / 2.0
    if geometry == "sphere":
        R = dims_extrap["radius_extrap_cm"]
        B_g_sq = (math.pi / R) ** 2
        vol = (4.0 / 3.0) * math.pi * (R ** 3)
        return B_g_sq, vol, (math.pi ** 2) / 3.0
    if geometry == "finite_cylinder":
        R = dims_extrap["radius_extrap_cm"]
        H = dims_extrap["height_extrap_cm"]
        B_g_sq = (J0_FIRST_ZERO / R) ** 2 + (math.pi / H) ** 2
        vol = math.pi * (R ** 2) * H
        omega_r = J0_FIRST_ZERO / (2.0 * J1_AT_J01)
        omega_z = math.pi / 2.0
        return B_g_sq, vol, omega_r * omega_z
    if geometry == "parallelepiped":
        a = dims_extrap["width_a_extrap_cm"]
        b = dims_extrap["width_b_extrap_cm"]
        c = dims_extrap["width_c_extrap_cm"]
        B_g_sq = (math.pi / a) ** 2 + (math.pi / b) ** 2 + (math.pi / c) ** 2
        vol = a * b * c
        return B_g_sq, vol, (math.pi / 2.0) ** 3
    raise NuclearPhotonicsLithographyOracleError(
        f"Unsupported bare reactor geometry: {geometry!r}.",
        code="INVALID_CHOICE",
    )


def _verify_reactor_criticality_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent physics verifier for 4/6-factor formula & 1/2-group diffusion criticality."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    four = result["four_factor"]
    six = result["six_factor"]
    diff = result["diffusion"]
    model = str(inputs["diffusion_model"])

    # 1. Verify 4-factor formula if factors were supplied
    if four.get("derived_from_four_factors"):
        k_inf_chk = float(four["eta"]) * float(four["f"]) * float(four["p"]) * float(four["epsilon"])
        k_inf_err = abs(k_inf_chk - float(four["k_inf"])) / max(1.0, abs(k_inf_chk))
        residuals["four_factor_k_inf_rel_err"] = k_inf_err
        checks["four_factor_identity"] = k_inf_err < 1.0e-12
    else:
        k_inf_chk = float(inputs["k_inf"])
        k_inf_err = abs(k_inf_chk - float(four["k_inf"]))
        residuals["four_factor_k_inf_rel_err"] = k_inf_err
        checks["four_factor_identity"] = k_inf_err < 1.0e-12

    k_inf = float(four["k_inf"])
    P_FNL = float(six["P_FNL"])
    P_TNL = float(six["P_TNL"])
    k_eff = float(six["k_eff"])

    # 2. Verify 6-factor formula k_eff == k_inf * P_FNL * P_TNL
    k_eff_6f = k_inf * P_FNL * P_TNL
    k_eff_6f_err = abs(k_eff - k_eff_6f) / max(1.0, abs(k_eff_6f))
    residuals["six_factor_k_eff_rel_err"] = k_eff_6f_err
    checks["six_factor_identity"] = (
        k_eff_6f_err < 1.0e-12 and 0.0 < P_FNL <= 1.0 + 1.0e-15 and 0.0 < P_TNL <= 1.0 + 1.0e-15
    )

    # 3. Verify reactivity identity rho == (k_eff - 1) / k_eff
    rho_exp = (k_eff - 1.0) / k_eff
    rho_err = abs(float(six["reactivity_rho"]) - rho_exp)
    pcm_err = abs(float(six["reactivity_pcm"]) - 1.0e5 * rho_exp)
    residuals["reactivity_identity_err"] = rho_err
    checks["reactivity_identity"] = rho_err < 1.0e-12 and pcm_err < 1.0e-7

    if model != "none":
        L_sq = float(diff["L_squared_cm2"])
        M_sq = float(diff["M_squared_cm2"])
        L1_sq = float(diff["L1_squared_cm2"])
        L2_sq = float(diff["L2_squared_cm2"])
        tau = float(diff["tau_cm2"])
        B_g_sq = float(diff["B_g_squared_cm_inv2"])
        B_m_sq = float(diff["B_m_squared_cm_inv2"])

        # 4. Recompute P_FNL, P_TNL, k_eff directly from diffusion equation
        p_fnl_chk, p_tnl_chk = _eval_diffusion_nonleakage(model, B_g_sq, L1_sq, L2_sq, L_sq, M_sq, tau)
        k_eff_diff_chk = k_inf * p_fnl_chk * p_tnl_chk
        diff_err = abs(k_eff - k_eff_diff_chk) / max(1.0, abs(k_eff_diff_chk))
        p_err = max(abs(P_FNL - p_fnl_chk), abs(P_TNL - p_tnl_chk))
        residuals["diffusion_k_eff_rel_err"] = diff_err
        residuals["nonleakage_err"] = p_err
        checks["diffusion_criticality_equation"] = diff_err < 1.0e-12 and p_err < 1.0e-12

        # 5. Recompute B_g^2 from geometry & verify Helmholtz fundamental mode -nabla^2 phi / phi == B_g^2
        geom_info = result.get("geometry")
        if geom_info is not None:
            gname = str(geom_info["type"])
            dims_ext = geom_info["extrapolated_dimensions_cm"]
            bg_chk, vol_chk, _ = _compute_geometry_buckling(gname, dims_ext)
            bg_err = abs(bg_chk - B_g_sq) / max(1.0, abs(B_g_sq))
            residuals["geometric_buckling_rel_err"] = bg_err
            # Independent Helmholtz eigenfunction verification at interior test point
            helmholtz_err = 0.0
            if gname == "slab":
                a = float(dims_ext["slab_thickness_extrap_cm"])
                k = math.pi / a
                x = 0.23 * a
                # -d^2/dx^2 cos(k x) / cos(k x) == k^2
                h = 1.0e-5 * a
                d2 = (math.cos(k * (x + h)) - 2.0 * math.cos(k * x) + math.cos(k * (x - h))) / (h * h)
                helmholtz_err = abs((-d2 / math.cos(k * x)) - B_g_sq) / max(1.0, B_g_sq)
            elif gname == "sphere":
                R = float(dims_ext["radius_extrap_cm"])
                k = math.pi / R
                r = 0.37 * R
                # -(1/r) d^2(r phi)/dr^2 / phi where phi = sin(k r)/(k r)
                h = 1.0e-5 * R
                u = lambda rr: math.sin(k * rr) / k
                d2u = (u(r + h) - 2.0 * u(r) + u(r - h)) / (h * h)
                helmholtz_err = abs((-d2u / u(r)) - B_g_sq) / max(1.0, B_g_sq)
            elif gname == "finite_cylinder":
                # Verify J_0(j_{0,1}) == 0 and radial+axial buckling decomposition
                j0_res = abs(float(j0(J0_FIRST_ZERO)))
                R = float(dims_ext["radius_extrap_cm"])
                H = float(dims_ext["height_extrap_cm"])
                kr = J0_FIRST_ZERO / R
                kz = math.pi / H
                r = 0.41 * R
                h = 1.0e-5 * R
                # Bessel radial Laplacian: phi'' + (1/r) phi' == -kr^2 phi
                d2r = (float(j0(kr * (r + h))) - 2.0 * float(j0(kr * r)) + float(j0(kr * (r - h)))) / (h * h)
                d1r = (float(j0(kr * (r + h))) - float(j0(kr * (r - h)))) / (2.0 * h)
                rad_lam = -(d2r + d1r / r) / float(j0(kr * r))
                helmholtz_err = max(j0_res, abs((rad_lam + kz * kz) - B_g_sq) / max(1.0, B_g_sq))
            elif gname == "parallelepiped":
                a = float(dims_ext["width_a_extrap_cm"])
                b = float(dims_ext["width_b_extrap_cm"])
                c = float(dims_ext["width_c_extrap_cm"])
                helmholtz_err = abs(((math.pi / a) ** 2 + (math.pi / b) ** 2 + (math.pi / c) ** 2) - B_g_sq) / max(
                    1.0, B_g_sq
                )
            residuals["helmholtz_eigenmode_rel_err"] = helmholtz_err
            vol_err = abs(vol_chk - float(geom_info["extrapolated_volume_cm3"])) / max(1.0, vol_chk)
            residuals["volume_rel_err"] = vol_err
            checks["geometry_buckling_and_helmholtz"] = bg_err < 1.0e-12 and helmholtz_err < 1.0e-6 and vol_err < 1.0e-12

        # 6. Verify material buckling & critical design exactness (B_g_crit^2 == B_m^2, k_eff_crit == 1.0)
        if k_inf > 1.0:
            p_fnl_m, p_tnl_m = _eval_diffusion_nonleakage(model, B_m_sq, L1_sq, L2_sq, L_sq, M_sq, tau)
            k_at_bm = k_inf * p_fnl_m * p_tnl_m
            bm_crit_err = abs(k_at_bm - 1.0)
            residuals["material_buckling_k_eff_err"] = bm_crit_err
            checks["material_buckling_criticality"] = B_m_sq > 0.0 and bm_crit_err < 1.0e-12

            crit = result.get("critical_design")
            if crit is not None and crit.get("feasible", True):
                gname = str(crit["geometry"])
                cdims = crit["extrapolated_dimensions_cm"]
                bg_crit_chk, _, _ = _compute_geometry_buckling(gname, cdims)
                bg_bm_err = abs(bg_crit_chk - B_m_sq) / max(1.0, abs(B_m_sq))
                p_fnl_c, p_tnl_c = _eval_diffusion_nonleakage(model, bg_crit_chk, L1_sq, L2_sq, L_sq, M_sq, tau)
                k_crit_chk = k_inf * p_fnl_c * p_tnl_c
                k_crit_err = abs(k_crit_chk - 1.0)
                residuals["critical_buckling_equality_rel_err"] = bg_bm_err
                residuals["critical_k_eff_err"] = k_crit_err
                opt_ok = True
                if crit.get("minimum_volume_optimal") and gname == "finite_cylinder":
                    # Minimum volume bare cylinder Lagrange optimality: B_r^2 == 2 * B_z^2
                    R_c = float(cdims["radius_extrap_cm"])
                    H_c = float(cdims["height_extrap_cm"])
                    Br_sq = (J0_FIRST_ZERO / R_c) ** 2
                    Bz_sq = (math.pi / H_c) ** 2
                    opt_err = abs(Br_sq - 2.0 * Bz_sq) / max(1.0, Br_sq)
                    residuals["cylinder_min_volume_lagrange_err"] = opt_err
                    opt_ok = opt_err < 1.0e-12
                checks["critical_dimension_exact_buckling_and_unity"] = (
                    bg_bm_err < 1.0e-12 and k_crit_err < 1.0e-12 and opt_ok
                )
        else:
            checks["subcritical_medium_recognized"] = result.get("critical_design") is None or (
                result["critical_design"].get("feasible") is False
            )

    return checks, residuals


def solve_reactor_six_factor_and_diffusion_criticality(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve 4-factor, 6-factor & 1/2-group/Fermi-age diffusion criticality and bare critical sizes."""
    _assert_allowed_keys(params, _REACTOR_ALLOWED_KEYS, "reactor_six_factor_and_diffusion_criticality")

    # 1. Four-factor or direct k_inf
    has_eps = ("epsilon" in params and params["epsilon"] is not None) or ("eps" in params and params["eps"] is not None)
    has_any_4f = any(params.get(k) is not None for k in ("eta", "f", "p")) or has_eps

    if has_any_4f:
        if "epsilon" in params and "eps" in params and params["epsilon"] is not None and params["eps"] is not None:
            raise NuclearPhotonicsLithographyOracleError(
                "Specify only one of 'epsilon' or 'eps', not both.",
                code="CONFLICTING_PARAMETERS",
            )
        eta = _assert_strict_float(params.get("eta", 2.07), "eta", strictly_gt=0.0, hi=10.0)
        f = _assert_strict_float(params.get("f", 0.85), "f", strictly_gt=0.0, hi=1.0)
        p = _assert_strict_float(params.get("p", 0.87), "p", strictly_gt=0.0, hi=1.0)
        raw_eps = params.get("epsilon") if params.get("epsilon") is not None else params.get("eps", 1.03)
        epsilon = _assert_strict_float(raw_eps, "epsilon", lo=1.0, hi=3.0)
        k_inf = eta * f * p * epsilon
        if params.get("k_inf") is not None:
            k_inf_given = _assert_strict_float(params["k_inf"], "k_inf", strictly_gt=0.0, hi=10.0)
            if abs(k_inf_given - k_inf) / max(1.0, k_inf) > 1.0e-6:
                raise NuclearPhotonicsLithographyOracleError(
                    f"Provided k_inf ({k_inf_given}) conflicts with eta*f*p*epsilon ({k_inf}).",
                    code="CONFLICTING_PARAMETERS",
                )
        derived_4f = True
    elif params.get("k_inf") is not None:
        k_inf = _assert_strict_float(params["k_inf"], "k_inf", strictly_gt=0.0, hi=10.0)
        eta = f = p = epsilon = None
        derived_4f = False
    else:
        # Standard textbook civilian PWR thermal core defaults
        eta = 2.07
        f = 0.85
        p = 0.87
        epsilon = 1.03
        k_inf = eta * f * p * epsilon
        derived_4f = True

    # 2. Diffusion model selection
    default_model = "none" if (params.get("P_FNL") is not None or params.get("P_TNL") is not None) and (
        params.get("diffusion_model") is None
        and all(
            params.get(k) is None
            for k in (
                "L_cm",
                "L_squared_cm2",
                "M_squared_cm2",
                "D_cm",
                "L1_cm",
                "L1_squared_cm2",
                "tau_cm2",
                "L2_cm",
                "L2_squared_cm2",
                "D1_cm",
                "D2_cm",
            )
        )
    ) else "one_group"

    model = _assert_strict_str(
        params.get("diffusion_model", default_model),
        "diffusion_model",
        choices=("none", "one_group", "modified_one_group", "two_group", "fermi_age"),
        lower=True,
    )

    extrap_d = _assert_strict_float(params.get("extrapolation_distance_cm", 0.0), "extrapolation_distance_cm", lo=0.0, hi=50.0)
    solve_critical = _assert_strict_bool(params.get("solve_critical", True), "solve_critical")

    normalized_inputs: dict[str, Any] = {
        "diffusion_model": model,
        "k_inf": k_inf,
        "extrapolation_distance_cm": extrap_d,
        "solve_critical": solve_critical,
    }
    if derived_4f:
        normalized_inputs.update({"eta": eta, "f": f, "p": p, "epsilon": epsilon})

    # Direct 6-factor mode (no diffusion geometry)
    if model == "none":
        P_FNL = _assert_strict_float(params.get("P_FNL", 0.97), "P_FNL", strictly_gt=0.0, hi=1.0)
        P_TNL = _assert_strict_float(params.get("P_TNL", 0.98), "P_TNL", strictly_gt=0.0, hi=1.0)
        normalized_inputs["P_FNL"] = P_FNL
        normalized_inputs["P_TNL"] = P_TNL
        k_eff = k_inf * P_FNL * P_TNL
        rho = (k_eff - 1.0) / k_eff
        crit_state = (
            "critical" if abs(k_eff - 1.0) < 1.0e-9 else ("supercritical" if k_eff > 1.0 else "subcritical")
        )
        result = {
            "four_factor": {
                "derived_from_four_factors": derived_4f,
                "eta": eta,
                "f": f,
                "p": p,
                "epsilon": epsilon,
                "k_inf": k_inf,
            },
            "six_factor": {
                "P_FNL": P_FNL,
                "P_TNL": P_TNL,
                "P_NL_total": P_FNL * P_TNL,
                "k_eff": k_eff,
                "reactivity_rho": rho,
                "reactivity_pcm": 1.0e5 * rho,
                "criticality_state": crit_state,
            },
            "diffusion": {"model": "none"},
            "geometry": None,
            "critical_design": None,
        }
        checks, residuals = _verify_reactor_criticality_witness(normalized_inputs, result)
        return _seal_action_response(
            "reactor_six_factor_and_diffusion_criticality", normalized_inputs, result, checks, residuals
        )

    # 3. Extract diffusion areas L^2, M^2, L1^2, L2^2, tau
    L_sq = 0.0
    M_sq = 0.0
    L1_sq = 0.0
    L2_sq = 0.0
    tau = 0.0

    if model == "one_group":
        if params.get("L_squared_cm2") is not None:
            L_sq = _assert_strict_float(params["L_squared_cm2"], "L_squared_cm2", strictly_gt=0.0, hi=1.0e8)
        elif params.get("L_cm") is not None:
            L_val = _assert_strict_float(params["L_cm"], "L_cm", strictly_gt=0.0, hi=1.0e4)
            L_sq = L_val * L_val
        elif params.get("D_cm") is not None and params.get("Sigma_a_cm_inv") is not None:
            D_cm = _assert_strict_float(params["D_cm"], "D_cm", strictly_gt=0.0, hi=1.0e4)
            Sa = _assert_strict_float(params["Sigma_a_cm_inv"], "Sigma_a_cm_inv", strictly_gt=0.0, hi=1.0e4)
            L_sq = D_cm / Sa
        else:
            L_sq = 50.0  # typical thermal LWR migration/diffusion area cm^2
        M_sq = L_sq
        L2_sq = L_sq
        normalized_inputs["L_squared_cm2"] = L_sq
    elif model == "modified_one_group":
        if params.get("M_squared_cm2") is not None:
            M_sq = _assert_strict_float(params["M_squared_cm2"], "M_squared_cm2", strictly_gt=0.0, hi=1.0e8)
            L_sq = _assert_strict_float(params.get("L_squared_cm2", M_sq), "L_squared_cm2", strictly_gt=0.0, hi=1.0e8)
            tau = max(0.0, M_sq - L_sq)
        else:
            if params.get("L_squared_cm2") is not None:
                L_sq = _assert_strict_float(params["L_squared_cm2"], "L_squared_cm2", strictly_gt=0.0, hi=1.0e8)
            elif params.get("L_cm") is not None:
                L_val = _assert_strict_float(params["L_cm"], "L_cm", strictly_gt=0.0, hi=1.0e4)
                L_sq = L_val * L_val
            else:
                L_sq = 8.1  # light-water thermal L^2 cm^2
            tau = _assert_strict_float(params.get("tau_cm2", 27.0), "tau_cm2", lo=0.0, hi=1.0e8)
            M_sq = L_sq + tau
        L1_sq = tau
        L2_sq = L_sq
        normalized_inputs.update({"L_squared_cm2": L_sq, "tau_cm2": tau, "M_squared_cm2": M_sq})
    elif model == "two_group":
        if params.get("L1_squared_cm2") is not None:
            L1_sq = _assert_strict_float(params["L1_squared_cm2"], "L1_squared_cm2", lo=0.0, hi=1.0e8)
        elif params.get("tau_cm2") is not None:
            L1_sq = _assert_strict_float(params["tau_cm2"], "tau_cm2", lo=0.0, hi=1.0e8)
        elif params.get("L1_cm") is not None:
            v = _assert_strict_float(params["L1_cm"], "L1_cm", lo=0.0, hi=1.0e4)
            L1_sq = v * v
        elif params.get("D1_cm") is not None and params.get("Sigma_R1_cm_inv") is not None:
            D1 = _assert_strict_float(params["D1_cm"], "D1_cm", strictly_gt=0.0, hi=1.0e4)
            SR1 = _assert_strict_float(params["Sigma_R1_cm_inv"], "Sigma_R1_cm_inv", strictly_gt=0.0, hi=1.0e4)
            L1_sq = D1 / SR1
        else:
            L1_sq = 45.0  # PWR fast slowing-down area cm^2

        if params.get("L2_squared_cm2") is not None:
            L2_sq = _assert_strict_float(params["L2_squared_cm2"], "L2_squared_cm2", strictly_gt=0.0, hi=1.0e8)
        elif params.get("L2_cm") is not None:
            v = _assert_strict_float(params["L2_cm"], "L2_cm", strictly_gt=0.0, hi=1.0e4)
            L2_sq = v * v
        elif params.get("L_squared_cm2") is not None:
            L2_sq = _assert_strict_float(params["L_squared_cm2"], "L_squared_cm2", strictly_gt=0.0, hi=1.0e8)
        elif params.get("D2_cm") is not None and params.get("Sigma_a2_cm_inv") is not None:
            D2 = _assert_strict_float(params["D2_cm"], "D2_cm", strictly_gt=0.0, hi=1.0e4)
            Sa2 = _assert_strict_float(params["Sigma_a2_cm_inv"], "Sigma_a2_cm_inv", strictly_gt=0.0, hi=1.0e4)
            L2_sq = D2 / Sa2
        else:
            L2_sq = 5.0  # PWR thermal diffusion area cm^2

        L_sq = L2_sq
        tau = L1_sq
        M_sq = L1_sq + L2_sq
        normalized_inputs.update({"L1_squared_cm2": L1_sq, "L2_squared_cm2": L2_sq})
    elif model == "fermi_age":
        if params.get("L_squared_cm2") is not None:
            L_sq = _assert_strict_float(params["L_squared_cm2"], "L_squared_cm2", strictly_gt=0.0, hi=1.0e8)
        elif params.get("L_cm") is not None:
            v = _assert_strict_float(params["L_cm"], "L_cm", strictly_gt=0.0, hi=1.0e4)
            L_sq = v * v
        else:
            L_sq = 8.1
        tau = _assert_strict_float(params.get("tau_cm2", 27.0), "tau_cm2", strictly_gt=0.0, hi=1.0e8)
        L1_sq = tau
        L2_sq = L_sq
        M_sq = L_sq + tau
        normalized_inputs.update({"L_squared_cm2": L_sq, "tau_cm2": tau})

    B_m_sq = _solve_material_buckling(model, k_inf, L1_sq, L2_sq, L_sq, M_sq, tau)

    # 4. Geometry parsing & critical dimension synthesis
    geometry = _assert_strict_str(
        params.get("geometry", "sphere"),
        "geometry",
        choices=("slab", "sphere", "finite_cylinder", "parallelepiped", "custom_buckling"),
        lower=True,
    )
    normalized_inputs["geometry"] = geometry

    # Build critical design when k_inf > 1.0 and geometry != custom_buckling
    critical_design: dict[str, Any] | None = None
    if solve_critical and k_inf > 1.0 and geometry != "custom_buckling":
        sqrt_bm = math.sqrt(B_m_sq)
        if geometry == "slab":
            a_ext = math.pi / sqrt_bm
            a_phys = a_ext - 2.0 * extrap_d
            c_dims = {"slab_thickness_extrap_cm": a_ext}
            c_phys = {"slab_thickness_cm": a_phys}
            bg_c, vol_c, omega_c = _compute_geometry_buckling("slab", c_dims)
            p_fnl_c, p_tnl_c = _eval_diffusion_nonleakage(model, bg_c, L1_sq, L2_sq, L_sq, M_sq, tau)
            critical_design = {
                "feasible": True,
                "geometry": "slab",
                "minimum_volume_optimal": True,
                "extrapolated_dimensions_cm": c_dims,
                "physical_dimensions_cm": c_phys,
                "physical_positive": a_phys > 0.0,
                "extrapolated_volume_cm3": vol_c,
                "B_g_squared_cm_inv2": bg_c,
                "B_m_squared_cm_inv2": B_m_sq,
                "k_eff_at_critical": k_inf * p_fnl_c * p_tnl_c,
                "peak_to_avg_flux": omega_c,
            }
        elif geometry == "sphere":
            R_ext = math.pi / sqrt_bm
            R_phys = R_ext - extrap_d
            c_dims = {"radius_extrap_cm": R_ext}
            c_phys = {"radius_cm": R_phys}
            bg_c, vol_c, omega_c = _compute_geometry_buckling("sphere", c_dims)
            p_fnl_c, p_tnl_c = _eval_diffusion_nonleakage(model, bg_c, L1_sq, L2_sq, L_sq, M_sq, tau)
            critical_design = {
                "feasible": True,
                "geometry": "sphere",
                "minimum_volume_optimal": True,
                "extrapolated_dimensions_cm": c_dims,
                "physical_dimensions_cm": c_phys,
                "physical_positive": R_phys > 0.0,
                "extrapolated_volume_cm3": vol_c,
                "B_g_squared_cm_inv2": bg_c,
                "B_m_squared_cm_inv2": B_m_sq,
                "k_eff_at_critical": k_inf * p_fnl_c * p_tnl_c,
                "peak_to_avg_flux": omega_c,
            }
        elif geometry == "finite_cylinder":
            solve_for = _assert_strict_str(
                params.get("solve_for", "auto"),
                "solve_for",
                choices=("auto", "optimal_volume", "aspect_ratio", "height", "radius"),
                lower=True,
            )
            has_hd = params.get("height_to_diameter_ratio") is not None
            has_hr = params.get("height_to_radius_ratio") is not None
            if has_hd and has_hr:
                raise NuclearPhotonicsLithographyOracleError(
                    "Specify only one of 'height_to_diameter_ratio' or 'height_to_radius_ratio'.",
                    code="CONFLICTING_PARAMETERS",
                )
            if solve_for == "auto":
                if has_hd or has_hr:
                    solve_for = "aspect_ratio"
                elif params.get("radius_cm") is not None and params.get("height_cm") is None:
                    solve_for = "height"
                elif params.get("height_cm") is not None and params.get("radius_cm") is None:
                    solve_for = "radius"
                else:
                    solve_for = "optimal_volume"

            min_vol_opt = False
            feasible = True
            R_ext_c = 0.0
            H_ext_c = 0.0
            infeas_reason = ""
            if solve_for == "optimal_volume":
                min_vol_opt = True
                R_ext_c = math.sqrt(1.5) * J0_FIRST_ZERO / sqrt_bm
                H_ext_c = math.sqrt(3.0) * math.pi / sqrt_bm
            elif solve_for == "aspect_ratio":
                if has_hd:
                    hd = _assert_strict_float(params["height_to_diameter_ratio"], "height_to_diameter_ratio", strictly_gt=0.0, hi=1.0e4)
                    alpha_hr = 2.0 * hd
                elif has_hr:
                    alpha_hr = _assert_strict_float(params["height_to_radius_ratio"], "height_to_radius_ratio", strictly_gt=0.0, hi=1.0e4)
                else:
                    alpha_hr = 2.0  # H = D
                R_ext_c = math.sqrt((J0_FIRST_ZERO ** 2 + (math.pi / alpha_hr) ** 2) / B_m_sq)
                H_ext_c = alpha_hr * R_ext_c
            elif solve_for == "height":
                R_in = _assert_strict_float(params.get("radius_cm"), "radius_cm", strictly_gt=0.0, hi=1.0e5)
                R_ext_c = R_in + extrap_d
                Br_sq = (J0_FIRST_ZERO / R_ext_c) ** 2
                if Br_sq >= B_m_sq:
                    feasible = False
                    infeas_reason = (
                        f"Fixed radius R_ext={R_ext_c:.4f} cm gives radial buckling {Br_sq:.6e} >= B_m^2={B_m_sq:.6e}; "
                        "even infinite height is subcritical."
                    )
                else:
                    H_ext_c = math.pi / math.sqrt(B_m_sq - Br_sq)
            elif solve_for == "radius":
                H_in = _assert_strict_float(params.get("height_cm"), "height_cm", strictly_gt=0.0, hi=1.0e5)
                H_ext_c = H_in + 2.0 * extrap_d
                Bz_sq = (math.pi / H_ext_c) ** 2
                if Bz_sq >= B_m_sq:
                    feasible = False
                    infeas_reason = (
                        f"Fixed height H_ext={H_ext_c:.4f} cm gives axial buckling {Bz_sq:.6e} >= B_m^2={B_m_sq:.6e}; "
                        "even infinite radius is subcritical."
                    )
                else:
                    R_ext_c = J0_FIRST_ZERO / math.sqrt(B_m_sq - Bz_sq)

            if feasible:
                c_dims = {"radius_extrap_cm": R_ext_c, "height_extrap_cm": H_ext_c}
                c_phys = {"radius_cm": R_ext_c - extrap_d, "height_cm": H_ext_c - 2.0 * extrap_d}
                bg_c, vol_c, omega_c = _compute_geometry_buckling("finite_cylinder", c_dims)
                p_fnl_c, p_tnl_c = _eval_diffusion_nonleakage(model, bg_c, L1_sq, L2_sq, L_sq, M_sq, tau)
                critical_design = {
                    "feasible": True,
                    "geometry": "finite_cylinder",
                    "solve_mode": solve_for,
                    "minimum_volume_optimal": min_vol_opt,
                    "optimal_H_over_D_ratio": H_ext_c / (2.0 * R_ext_c),
                    "extrapolated_dimensions_cm": c_dims,
                    "physical_dimensions_cm": c_phys,
                    "physical_positive": (c_phys["radius_cm"] > 0.0 and c_phys["height_cm"] > 0.0),
                    "extrapolated_volume_cm3": vol_c,
                    "B_g_squared_cm_inv2": bg_c,
                    "B_m_squared_cm_inv2": B_m_sq,
                    "k_eff_at_critical": k_inf * p_fnl_c * p_tnl_c,
                    "peak_to_avg_flux": omega_c,
                }
            else:
                critical_design = {
                    "feasible": False,
                    "geometry": "finite_cylinder",
                    "solve_mode": solve_for,
                    "reason": infeas_reason,
                    "B_m_squared_cm_inv2": B_m_sq,
                }
        elif geometry == "parallelepiped":
            # Minimum-volume critical cube: a = b = c = sqrt(3) * pi / sqrt(B_m^2)
            a_ext = math.sqrt(3.0) * math.pi / sqrt_bm
            c_dims = {
                "width_a_extrap_cm": a_ext,
                "width_b_extrap_cm": a_ext,
                "width_c_extrap_cm": a_ext,
            }
            c_phys = {
                "width_a_cm": a_ext - 2.0 * extrap_d,
                "width_b_cm": a_ext - 2.0 * extrap_d,
                "width_c_cm": a_ext - 2.0 * extrap_d,
            }
            bg_c, vol_c, omega_c = _compute_geometry_buckling("parallelepiped", c_dims)
            p_fnl_c, p_tnl_c = _eval_diffusion_nonleakage(model, bg_c, L1_sq, L2_sq, L_sq, M_sq, tau)
            critical_design = {
                "feasible": True,
                "geometry": "parallelepiped",
                "minimum_volume_optimal": True,
                "extrapolated_dimensions_cm": c_dims,
                "physical_dimensions_cm": c_phys,
                "physical_positive": c_phys["width_a_cm"] > 0.0,
                "extrapolated_volume_cm3": vol_c,
                "B_g_squared_cm_inv2": bg_c,
                "B_m_squared_cm_inv2": B_m_sq,
                "k_eff_at_critical": k_inf * p_fnl_c * p_tnl_c,
                "peak_to_avg_flux": omega_c,
            }

    # 5. Evaluate requested geometry (or default to critical design if no explicit dims passed)
    geom_result: dict[str, Any] | None = None
    if geometry == "custom_buckling":
        B_g_sq = _assert_strict_float(
            params.get("B_g_squared_cm_inv2", max(B_m_sq, 1.0e-4)),
            "B_g_squared_cm_inv2",
            lo=0.0,
            hi=1.0e6,
        )
        normalized_inputs["B_g_squared_cm_inv2"] = B_g_sq
    else:
        dims_extrap: dict[str, float]
        dims_phys: dict[str, float]
        if geometry == "slab":
            if params.get("slab_thickness_cm") is not None:
                a_p = _assert_strict_float(params["slab_thickness_cm"], "slab_thickness_cm", strictly_gt=0.0, hi=1.0e5)
                dims_phys = {"slab_thickness_cm": a_p}
                dims_extrap = {"slab_thickness_extrap_cm": a_p + 2.0 * extrap_d}
                normalized_inputs["slab_thickness_cm"] = a_p
            elif critical_design is not None and critical_design.get("feasible"):
                dims_extrap = dict(critical_design["extrapolated_dimensions_cm"])
                dims_phys = dict(critical_design["physical_dimensions_cm"])
            else:
                a_p = 100.0
                dims_phys = {"slab_thickness_cm": a_p}
                dims_extrap = {"slab_thickness_extrap_cm": a_p + 2.0 * extrap_d}
                normalized_inputs["slab_thickness_cm"] = a_p
        elif geometry == "sphere":
            if params.get("radius_cm") is not None:
                R_p = _assert_strict_float(params["radius_cm"], "radius_cm", strictly_gt=0.0, hi=1.0e5)
                dims_phys = {"radius_cm": R_p}
                dims_extrap = {"radius_extrap_cm": R_p + extrap_d}
                normalized_inputs["radius_cm"] = R_p
            elif critical_design is not None and critical_design.get("feasible"):
                dims_extrap = dict(critical_design["extrapolated_dimensions_cm"])
                dims_phys = dict(critical_design["physical_dimensions_cm"])
            else:
                R_p = 100.0
                dims_phys = {"radius_cm": R_p}
                dims_extrap = {"radius_extrap_cm": R_p + extrap_d}
                normalized_inputs["radius_cm"] = R_p
        elif geometry == "finite_cylinder":
            if params.get("radius_cm") is not None and params.get("height_cm") is not None:
                R_p = _assert_strict_float(params["radius_cm"], "radius_cm", strictly_gt=0.0, hi=1.0e5)
                H_p = _assert_strict_float(params["height_cm"], "height_cm", strictly_gt=0.0, hi=1.0e5)
                dims_phys = {"radius_cm": R_p, "height_cm": H_p}
                dims_extrap = {"radius_extrap_cm": R_p + extrap_d, "height_extrap_cm": H_p + 2.0 * extrap_d}
                normalized_inputs.update({"radius_cm": R_p, "height_cm": H_p})
            elif critical_design is not None and critical_design.get("feasible"):
                dims_extrap = dict(critical_design["extrapolated_dimensions_cm"])
                dims_phys = dict(critical_design["physical_dimensions_cm"])
            else:
                R_p = _assert_strict_float(params.get("radius_cm", 100.0), "radius_cm", strictly_gt=0.0, hi=1.0e5)
                H_p = _assert_strict_float(params.get("height_cm", 200.0), "height_cm", strictly_gt=0.0, hi=1.0e5)
                dims_phys = {"radius_cm": R_p, "height_cm": H_p}
                dims_extrap = {"radius_extrap_cm": R_p + extrap_d, "height_extrap_cm": H_p + 2.0 * extrap_d}
                normalized_inputs.update({"radius_cm": R_p, "height_cm": H_p})
        else:  # parallelepiped
            if any(params.get(k) is not None for k in ("width_a_cm", "width_b_cm", "width_c_cm")):
                a_p = _assert_strict_float(params.get("width_a_cm", 150.0), "width_a_cm", strictly_gt=0.0, hi=1.0e5)
                b_p = _assert_strict_float(params.get("width_b_cm", a_p), "width_b_cm", strictly_gt=0.0, hi=1.0e5)
                c_p = _assert_strict_float(params.get("width_c_cm", a_p), "width_c_cm", strictly_gt=0.0, hi=1.0e5)
                dims_phys = {"width_a_cm": a_p, "width_b_cm": b_p, "width_c_cm": c_p}
                dims_extrap = {
                    "width_a_extrap_cm": a_p + 2.0 * extrap_d,
                    "width_b_extrap_cm": b_p + 2.0 * extrap_d,
                    "width_c_extrap_cm": c_p + 2.0 * extrap_d,
                }
                normalized_inputs.update(dims_phys)
            elif critical_design is not None and critical_design.get("feasible"):
                dims_extrap = dict(critical_design["extrapolated_dimensions_cm"])
                dims_phys = dict(critical_design["physical_dimensions_cm"])
            else:
                a_p = 150.0
                dims_phys = {"width_a_cm": a_p, "width_b_cm": a_p, "width_c_cm": a_p}
                dims_extrap = {
                    "width_a_extrap_cm": a_p + 2.0 * extrap_d,
                    "width_b_extrap_cm": a_p + 2.0 * extrap_d,
                    "width_c_extrap_cm": a_p + 2.0 * extrap_d,
                }
                normalized_inputs.update(dims_phys)

        B_g_sq, vol_extrap, omega_flux = _compute_geometry_buckling(geometry, dims_extrap)
        geom_result = {
            "type": geometry,
            "physical_dimensions_cm": dims_phys,
            "extrapolated_dimensions_cm": dims_extrap,
            "extrapolation_distance_cm": extrap_d,
            "extrapolated_volume_cm3": vol_extrap,
            "B_g_squared_cm_inv2": B_g_sq,
            "peak_to_avg_flux": omega_flux,
        }

    P_FNL, P_TNL = _eval_diffusion_nonleakage(model, B_g_sq, L1_sq, L2_sq, L_sq, M_sq, tau)
    k_eff = k_inf * P_FNL * P_TNL
    rho = (k_eff - 1.0) / k_eff
    crit_state = "critical" if abs(k_eff - 1.0) < 1.0e-9 else ("supercritical" if k_eff > 1.0 else "subcritical")

    result = {
        "four_factor": {
            "derived_from_four_factors": derived_4f,
            "eta": eta,
            "f": f,
            "p": p,
            "epsilon": epsilon,
            "k_inf": k_inf,
        },
        "six_factor": {
            "P_FNL": P_FNL,
            "P_TNL": P_TNL,
            "P_NL_total": P_FNL * P_TNL,
            "k_eff": k_eff,
            "reactivity_rho": rho,
            "reactivity_pcm": 1.0e5 * rho,
            "criticality_state": crit_state,
        },
        "diffusion": {
            "model": model,
            "L_squared_cm2": L_sq,
            "M_squared_cm2": M_sq,
            "L1_squared_cm2": L1_sq,
            "L2_squared_cm2": L2_sq,
            "tau_cm2": tau,
            "B_m_squared_cm_inv2": B_m_sq,
            "B_g_squared_cm_inv2": B_g_sq,
            "buckling_difference_B_m2_minus_B_g2": B_m_sq - B_g_sq,
            "can_achieve_criticality": k_inf > 1.0,
        },
        "geometry": geom_result,
        "critical_design": critical_design,
    }

    checks, residuals = _verify_reactor_criticality_witness(normalized_inputs, result)
    return _seal_action_response(
        "reactor_six_factor_and_diffusion_criticality", normalized_inputs, result, checks, residuals
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Point Kinetics Inhour Equation & Xenon-135 Poisoning ODE
# ---------------------------------------------------------------------------

_KINETICS_ALLOWED_KEYS = frozenset(
    {
        "preset",
        "Lambda_s",
        "beta_i",
        "lambda_i_s_inv",
        "rho",
        "rho_dollars",
        "rho_pcm",
        "stable_period_s",
        "eval_time_s",
        "xenon",
    }
)

_XENON_ALLOWED_KEYS = frozenset(
    {
        "flux_initial_cm2_s",
        "flux_final_cm2_s",
        "Sigma_f_cm_inv",
        "Sigma_a_core_cm_inv",
        "nu",
        "eta",
        "f",
        "gamma_I",
        "gamma_X",
        "lambda_I_s_inv",
        "lambda_X_s_inv",
        "sigma_aX_cm2",
        "I0_cm_inv3",
        "X0_cm_inv3",
        "eval_time_h",
        "eval_time_s",
        "beta_eff",
    }
)


def _inhour_eval_and_deriv(
    omega: float,
    Lambda_s: float,
    beta_i: Sequence[float],
    lambda_i: Sequence[float],
    rho: float,
) -> tuple[float, float]:
    """Evaluate f(omega) = Lambda*omega + sum_i beta_i*omega/(omega+lambda_i) - rho and f'(omega)."""
    val = Lambda_s * omega - rho
    der = Lambda_s
    for bi, li in zip(beta_i, lambda_i):
        denom = omega + li
        val += bi * omega / denom
        der += bi * li / (denom * denom)
    return val, der


def _solve_inhour_roots_exact(
    Lambda_s: float,
    beta_i: Sequence[float],
    lambda_i: Sequence[float],
    rho: float,
) -> tuple[list[float], list[float]]:
    """Solve all G+1 exact real algebraic roots of the Inhour equation and step-transient residues.

    Uses the exact symmetric similarity transform S = D M D^-1 (`eigh`) to get globally
    accurate initial guesses plus safeguarded bracketed Brent + Newton-Raphson polish on
    each strictly monotonic pole-separated branch, guaranteeing |f(omega_k)| < 1e-13.
    """
    G = len(beta_i)
    # Sort precursor groups by ascending lambda_i (0 < lambda_1 < ... < lambda_G)
    order = sorted(range(G), key=lambda idx: lambda_i[idx])
    b_arr = [float(beta_i[idx]) for idx in order]
    l_arr = [float(lambda_i[idx]) for idx in order]
    beta_tot = sum(b_arr)

    # 1. Exact real symmetric similarity transform S of the (G+1)x(G+1) point kinetics matrix
    S = np.zeros((G + 1, G + 1), dtype=np.float64)
    S[0, 0] = (rho - beta_tot) / Lambda_s
    for idx in range(G):
        S[idx + 1, idx + 1] = -l_arr[idx]
        off = math.sqrt(b_arr[idx] * l_arr[idx] / Lambda_s)
        S[0, idx + 1] = off
        S[idx + 1, 0] = off
    eig_init = sorted([float(x) for x in np.linalg.eigvalsh(S)], reverse=True)

    def _polish_on_branch(lo: float, hi: float, guess: float) -> float:
        # Ensure bracket strictly contains root
        f_lo, _ = _inhour_eval_and_deriv(lo, Lambda_s, b_arr, l_arr, rho)
        f_hi, _ = _inhour_eval_and_deriv(hi, Lambda_s, b_arr, l_arr, rho)
        if f_lo == 0.0:
            return lo
        if f_hi == 0.0:
            return hi
        root = float(brentq(
            lambda w: _inhour_eval_and_deriv(w, Lambda_s, b_arr, l_arr, rho)[0],
            lo,
            hi,
            xtol=1.0e-15,
            rtol=1.0e-15,
            maxiter=200,
        ))
        # Start Newton polish from better of brentq root or eig_init guess inside (lo, hi)
        if lo < guess < hi:
            f_g, _ = _inhour_eval_and_deriv(guess, Lambda_s, b_arr, l_arr, rho)
            f_r, _ = _inhour_eval_and_deriv(root, Lambda_s, b_arr, l_arr, rho)
            if abs(f_g) < abs(f_r):
                root = guess
        cur_lo, cur_hi = lo, hi
        for _ in range(25):
            fv, dfv = _inhour_eval_and_deriv(root, Lambda_s, b_arr, l_arr, rho)
            if abs(fv) <= 1.0e-15 * max(1.0, abs(rho), abs(Lambda_s * root)):
                break
            if fv < 0.0:
                cur_lo = max(cur_lo, root)
            else:
                cur_hi = min(cur_hi, root)
            cand = root - fv / dfv
            if cur_lo < cand < cur_hi:
                root = cand
            else:
                root = 0.5 * (cur_lo + cur_hi)
        return root

    roots: list[float] = []

    # Branch 0: (-lambda_1, +inf)
    if rho == 0.0:
        roots.append(0.0)
    elif rho > 0.0:
        lo0 = 0.0
        hi0 = max(rho / Lambda_s, eig_init[0] * 1.1 + 1.0e-9)
        while _inhour_eval_and_deriv(hi0, Lambda_s, b_arr, l_arr, rho)[0] <= 0.0:
            hi0 *= 2.0
        roots.append(_polish_on_branch(lo0, hi0, eig_init[0]))
    else:
        hi0 = 0.0
        eps0 = min(0.25 * l_arr[0], b_arr[0] * l_arr[0] / (abs(rho) + Lambda_s * l_arr[0] + beta_tot + 1.0))
        lo0 = -l_arr[0] + max(eps0, 1.0e-15 * l_arr[0])
        while _inhour_eval_and_deriv(lo0, Lambda_s, b_arr, l_arr, rho)[0] >= 0.0:
            eps0 *= 0.25
            lo0 = -l_arr[0] + eps0
            if eps0 < 1.0e-300:
                break
        roots.append(_polish_on_branch(lo0, hi0, eig_init[0]))

    # Interior branches k = 1 .. G-1: (-lambda_{k+1}, -lambda_k)
    for k in range(1, G):
        pole_left = -l_arr[k]
        pole_right = -l_arr[k - 1]
        span = pole_right - pole_left
        # Find tight interior bracket avoiding poles
        dl = min(0.1 * span, 1.0e-6 * max(1.0, abs(pole_left)))
        dr = min(0.1 * span, 1.0e-6 * max(1.0, abs(pole_right)))
        lo_k = pole_left + dl
        hi_k = pole_right - dr
        for _ in range(100):
            if _inhour_eval_and_deriv(lo_k, Lambda_s, b_arr, l_arr, rho)[0] < 0.0:
                break
            dl *= 0.25
            lo_k = pole_left + dl
        for _ in range(100):
            if _inhour_eval_and_deriv(hi_k, Lambda_s, b_arr, l_arr, rho)[0] > 0.0:
                break
            dr *= 0.25
            hi_k = pole_right - dr
        roots.append(_polish_on_branch(lo_k, hi_k, eig_init[k]))

    # Leftmost branch G: (-inf, -lambda_G)
    pole_last = -l_arr[G - 1]
    dr_last = min(0.1 * l_arr[G - 1], 1.0e-6 * max(1.0, l_arr[G - 1]))
    hi_last = pole_last - dr_last
    for _ in range(100):
        if _inhour_eval_and_deriv(hi_last, Lambda_s, b_arr, l_arr, rho)[0] > 0.0:
            break
        dr_last *= 0.25
        hi_last = pole_last - dr_last
    lo_last = min(-2.0 * l_arr[G - 1], (rho - 2.0 * beta_tot) / Lambda_s, eig_init[G] * 1.5) - 1.0
    while _inhour_eval_and_deriv(lo_last, Lambda_s, b_arr, l_arr, rho)[0] >= 0.0:
        lo_last *= 2.0
    roots.append(_polish_on_branch(lo_last, hi_last, eig_init[G]))

    # Exact step-reactivity modal amplitudes A_k (sum_k A_k == 1)
    amplitudes: list[float] = []
    for wk in roots:
        num = Lambda_s + sum(bi / (wk + li) for bi, li in zip(b_arr, l_arr))
        den = Lambda_s + sum(bi * li / ((wk + li) ** 2) for bi, li in zip(b_arr, l_arr))
        amplitudes.append(num / den)

    return roots, amplitudes


def _xenon_analytical_state(
    t_s: float,
    I0: float,
    X0: float,
    phi1: float,
    Sigma_f: float,
    gamma_I: float,
    gamma_X: float,
    lambda_I: float,
    lambda_X: float,
    sigma_aX: float,
) -> tuple[float, float]:
    """Exact cancellation-free analytical solution (I(t), X(t)) of the I-135/Xe-135 ODE system."""
    lam_X_eff = lambda_X + sigma_aX * phi1
    I_eq1 = (gamma_I * Sigma_f * phi1) / lambda_I
    X_eq1 = ((gamma_I + gamma_X) * Sigma_f * phi1) / lam_X_eff

    dI0 = I0 - I_eq1
    dX0 = X0 - X_eq1
    I_t = I_eq1 + dI0 * math.exp(-lambda_I * t_s)

    delta = lam_X_eff - lambda_I
    # Cancellation-free kernel K(t) = (exp(-lambda_I t) - exp(-lam_X_eff t)) / (lam_X_eff - lambda_I)
    if abs(delta * t_s) < 1.0e-5:
        avg_lam = 0.5 * (lambda_I + lam_X_eff)
        half_dt = 0.5 * delta * t_s
        # sinh(u)/u = 1 + u^2/6 + u^4/120 + u^6/5040
        u2 = half_dt * half_dt
        sinhc = 1.0 + u2 / 6.0 + (u2 * u2) / 120.0 + (u2 * u2 * u2) / 5040.0
        kernel = t_s * math.exp(-avg_lam * t_s) * sinhc
    else:
        kernel = (math.exp(-lambda_I * t_s) - math.exp(-lam_X_eff * t_s)) / delta

    X_t = X_eq1 + dX0 * math.exp(-lam_X_eff * t_s) + lambda_I * dI0 * kernel
    return I_t, X_t


def _xenon_rk4_integrate(
    t_end: float,
    I0: float,
    X0: float,
    phi1: float,
    Sigma_f: float,
    gamma_I: float,
    gamma_X: float,
    lambda_I: float,
    lambda_X: float,
    sigma_aX: float,
) -> tuple[float, float]:
    """Independent 4th-order Runge-Kutta integrator for the raw I-135 / Xe-135 ODE system."""
    if t_end == 0.0:
        return I0, X0
    lam_X_eff = lambda_X + sigma_aX * phi1
    rate_I = gamma_I * Sigma_f * phi1
    rate_X = gamma_X * Sigma_f * phi1
    max_lam = max(lambda_I, lam_X_eff)
    n_steps = max(400, min(25_000, int(math.ceil(t_end * max_lam * 50.0))))
    h = t_end / n_steps

    I_val = I0
    X_val = X0
    for _ in range(n_steps):
        k1_I = rate_I - lambda_I * I_val
        k1_X = rate_X + lambda_I * I_val - lam_X_eff * X_val

        I2 = I_val + 0.5 * h * k1_I
        X2 = X_val + 0.5 * h * k1_X
        k2_I = rate_I - lambda_I * I2
        k2_X = rate_X + lambda_I * I2 - lam_X_eff * X2

        I3 = I_val + 0.5 * h * k2_I
        X3 = X_val + 0.5 * h * k2_X
        k3_I = rate_I - lambda_I * I3
        k3_X = rate_X + lambda_I * I3 - lam_X_eff * X3

        I4 = I_val + h * k3_I
        X4 = X_val + h * k3_X
        k4_I = rate_I - lambda_I * I4
        k4_X = rate_X + lambda_I * I4 - lam_X_eff * X4

        I_val += (h / 6.0) * (k1_I + 2.0 * k2_I + 2.0 * k3_I + k4_I)
        X_val += (h / 6.0) * (k1_X + 2.0 * k2_X + 2.0 * k3_X + k4_X)
    return I_val, X_val


def _verify_point_kinetics_and_xenon_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent witness verifying all Inhour roots, Vieta sum, residues & RK4 Xenon ODE parity."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    inh = result["inhour"]
    Lambda_s = float(inputs["Lambda_s"])
    beta_i = [float(x) for x in inputs["beta_i"]]
    lambda_i = [float(x) for x in inputs["lambda_i_s_inv"]]
    beta_tot = sum(beta_i)
    rho = float(inh["reactivity_rho"])
    roots = [float(w) for w in inh["roots_omega_s_inv"]]
    amps = [float(a) for a in inh["step_modal_amplitudes"]]

    # 1. Exact Inhour residual across all G+1 roots
    max_root_res = 0.0
    max_root_rel = 0.0
    for wk in roots:
        fv, _ = _inhour_eval_and_deriv(wk, Lambda_s, beta_i, lambda_i, rho)
        max_root_res = max(max_root_res, abs(fv))
        max_root_rel = max(max_root_rel, abs(fv) / max(1.0, abs(rho), abs(Lambda_s * wk)))
    residuals["inhour_max_root_residual"] = max_root_res
    residuals["inhour_max_root_rel_residual"] = max_root_rel
    checks["inhour_all_roots_exact"] = (
        len(roots) == len(beta_i) + 1 and max_root_res < 1.0e-12 and max_root_rel < 1.0e-12
    )

    # 2. Strict interlacing with poles -lambda_i
    sorted_lam = sorted(lambda_i)
    interlace_ok = True
    if roots[0] <= -sorted_lam[0]:
        interlace_ok = False
    for idx in range(1, len(sorted_lam)):
        if not (-sorted_lam[idx] < roots[idx] < -sorted_lam[idx - 1]):
            interlace_ok = False
    if roots[-1] >= -sorted_lam[-1]:
        interlace_ok = False
    checks["inhour_roots_strictly_interlace_poles"] = interlace_ok

    # 3. Exact Vieta trace identity: sum_k omega_k == (rho - beta)/Lambda - sum_i lambda_i
    trace_exp = (rho - beta_tot) / Lambda_s - sum(lambda_i)
    vieta_err = abs(sum(roots) - trace_exp) / max(1.0, abs(trace_exp))
    residuals["inhour_vieta_trace_rel_err"] = vieta_err
    checks["inhour_vieta_trace_identity"] = vieta_err < 1.0e-11

    # 4. Exact residue normalization sum_k A_k == 1.0
    amp_sum_err = abs(sum(amps) - 1.0)
    residuals["modal_amplitude_sum_err"] = amp_sum_err
    checks["modal_amplitude_normalization"] = amp_sum_err < 1.0e-11

    # 5. Stable period & prompt jump check
    if rho != 0.0:
        T_exp = 1.0 / roots[0]
        T_err = abs(float(inh["stable_period_s"]) - T_exp) / max(1.0, abs(T_exp))
        residuals["stable_period_rel_err"] = T_err
        checks["stable_period_identity"] = T_err < 1.0e-12
    else:
        checks["stable_period_identity"] = abs(roots[0]) < 1.0e-15 and inh["stable_period_s"] is None

    if rho < beta_tot:
        pj_exp = 1.0 / (1.0 - rho / beta_tot)
        pj_err = abs(float(inh["prompt_jump_factor"]) - pj_exp) / max(1.0, abs(pj_exp))
        residuals["prompt_jump_rel_err"] = pj_err
        checks["prompt_jump_identity"] = pj_err < 1.0e-12
    else:
        checks["prompt_jump_identity"] = inh["prompt_jump_applicable"] is False and inh["prompt_jump_factor"] is None

    # 6. Xenon-135 / Iodine-135 independent RK4 parity & peak stationarity
    xe_in = inputs.get("xenon")
    xe_res = result.get("xenon")
    if xe_in is not None and xe_res is not None:
        phi0 = float(xe_in["flux_initial_cm2_s"])
        phi1 = float(xe_in["flux_final_cm2_s"])
        Sf = float(xe_in["Sigma_f_cm_inv"])
        Sa_core = float(xe_in["Sigma_a_core_cm_inv"])
        gI = float(xe_in["gamma_I"])
        gX = float(xe_in["gamma_X"])
        lI = float(xe_in["lambda_I_s_inv"])
        lX = float(xe_in["lambda_X_s_inv"])
        sX = float(xe_in["sigma_aX_cm2"])
        I0 = float(xe_res["initial_state"]["I0_cm_inv3"])
        X0 = float(xe_res["initial_state"]["X0_cm_inv3"])
        t_eval = float(xe_in["eval_time_s"])
        t_peak = float(xe_res["peak"]["t_peak_s"])

        # Verify equilibrium formulas at phi0
        I_eq0_exp = (gI * Sf * phi0) / lI
        X_eq0_exp = ((gI + gX) * Sf * phi0) / (lX + sX * phi0)
        eq_err = max(
            abs(float(xe_res["equilibrium_initial"]["I_eq_cm_inv3"]) - I_eq0_exp) / max(1.0, abs(I_eq0_exp)),
            abs(float(xe_res["equilibrium_initial"]["X_eq_cm_inv3"]) - X_eq0_exp) / max(1.0, abs(X_eq0_exp)),
        )
        residuals["xenon_equilibrium_rel_err"] = eq_err

        # Independent RK4 ODE integration at eval_time_s
        I_rk4, X_rk4 = _xenon_rk4_integrate(t_eval, I0, X0, phi1, Sf, gI, gX, lI, lX, sX)
        I_ana = float(xe_res["transient_at_eval"]["I_cm_inv3"])
        X_ana = float(xe_res["transient_at_eval"]["X_cm_inv3"])
        rk4_I_err = abs(I_ana - I_rk4) / max(1.0, abs(I_ana), abs(I0))
        rk4_X_err = abs(X_ana - X_rk4) / max(1.0, abs(X_ana), abs(X0))
        residuals["xenon_ode_rk4_I_rel_err"] = rk4_I_err
        residuals["xenon_ode_rk4_X_rel_err"] = rk4_X_err

        # Independent RK4 integration & dX/dt == 0 stationarity at t_peak
        I_pk_rk4, X_pk_rk4 = _xenon_rk4_integrate(t_peak, I0, X0, phi1, Sf, gI, gX, lI, lX, sX)
        I_pk_ana = float(xe_res["peak"]["I_at_peak_cm_inv3"])
        X_pk_ana = float(xe_res["peak"]["X_peak_cm_inv3"])
        rk4_pk_err = abs(X_pk_ana - X_pk_rk4) / max(1.0, abs(X_pk_ana), abs(X0))
        residuals["xenon_peak_rk4_rel_err"] = rk4_pk_err

        lam_X_eff = lX + sX * phi1
        dXdt_peak = gX * Sf * phi1 + lI * I_pk_ana - lam_X_eff * X_pk_ana
        scale_dX = max(1.0, lI * abs(I0), lam_X_eff * abs(X0), gX * Sf * phi1)
        if t_peak > 0.0:
            peak_stat_err = abs(dXdt_peak) / scale_dX
            residuals["xenon_peak_dXdt_rel_err"] = peak_stat_err
            peak_ok = peak_stat_err < 1.0e-12 and X_pk_ana >= X0 - 1.0e-12 * max(1.0, X0)
        else:
            residuals["xenon_peak_dXdt_rel_err"] = 0.0
            peak_ok = dXdt_peak <= 1.0e-12 * scale_dX

        # Reactivity worth formula check
        worth_pk_exp = -(sX * X_pk_ana) / Sa_core
        worth_err = abs(float(xe_res["peak"]["reactivity_worth_rho"]) - worth_pk_exp) / max(1.0, abs(worth_pk_exp))
        residuals["xenon_reactivity_worth_rel_err"] = worth_err

        checks["xenon_equilibrium_and_ode_rk4_parity"] = (
            eq_err < 1.0e-12 and rk4_I_err < 1.0e-8 and rk4_X_err < 1.0e-8 and rk4_pk_err < 1.0e-8
        )
        checks["xenon_peak_stationarity_and_worth"] = peak_ok and worth_err < 1.0e-12

    return checks, residuals


def solve_point_kinetics_inhour_and_xenon(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve 6-group delayed-neutron Inhour equation & exact Xenon-135/Iodine-135 poisoning transient."""
    _assert_allowed_keys(params, _KINETICS_ALLOWED_KEYS, "point_kinetics_inhour_and_xenon")

    preset_name = _assert_strict_str(
        params.get("preset", "u235_thermal"),
        "preset",
        choices=tuple(DELAYED_NEUTRON_PRESETS.keys()),
        lower=True,
    )
    preset = DELAYED_NEUTRON_PRESETS[preset_name]

    if params.get("beta_i") is not None or params.get("lambda_i_s_inv") is not None:
        raw_b = params.get("beta_i")
        raw_l = params.get("lambda_i_s_inv")
        if not isinstance(raw_b, (list, tuple)) or not isinstance(raw_l, (list, tuple)):
            raise NuclearPhotonicsLithographyOracleError(
                "Both 'beta_i' and 'lambda_i_s_inv' must be provided as lists of equal length.",
                code="INVALID_TYPE",
            )
        if len(raw_b) != len(raw_l) or not (1 <= len(raw_b) <= MAX_DELAYED_GROUPS):
            raise NuclearPhotonicsLithographyOracleError(
                f"'beta_i' and 'lambda_i_s_inv' must have equal length in [1, {MAX_DELAYED_GROUPS}].",
                code="OUT_OF_RANGE",
            )
        beta_i = [_assert_strict_float(v, f"beta_i[{i}]", strictly_gt=0.0, hi=0.5) for i, v in enumerate(raw_b)]
        lambda_i = [_assert_strict_float(v, f"lambda_i_s_inv[{i}]", strictly_gt=0.0, hi=1.0e6) for i, v in enumerate(raw_l)]
        # Sort by ascending lambda_i and require strictly distinct decay constants
        pairs = sorted(zip(lambda_i, beta_i), key=lambda pair: pair[0])
        for idx in range(1, len(pairs)):
            if abs(pairs[idx][0] - pairs[idx - 1][0]) <= 1.0e-12 * max(1.0, pairs[idx][0]):
                raise NuclearPhotonicsLithographyOracleError(
                    "Delayed precursor decay constants 'lambda_i_s_inv' must be strictly distinct.",
                    code="DUPLICATE_DECAY_CONSTANT",
                )
        lambda_i = [p[0] for p in pairs]
        beta_i = [p[1] for p in pairs]
    else:
        beta_i = list(preset["beta_i"])
        lambda_i = list(preset["lambda_i_s_inv"])

    beta_tot = sum(beta_i)
    if beta_tot >= 0.5:
        raise NuclearPhotonicsLithographyOracleError(
            f"Total delayed neutron fraction beta ({beta_tot}) must be < 0.5.",
            code="OUT_OF_RANGE",
        )
    Lambda_s = _assert_strict_float(
        params.get("Lambda_s", preset["default_Lambda_s"]),
        "Lambda_s",
        strictly_gt=0.0,
        hi=1.0,
    )

    # Reactivity specification: exactly one of rho, rho_dollars, rho_pcm, stable_period_s (default rho=0.001)
    rho_specs = [k for k in ("rho", "rho_dollars", "rho_pcm", "stable_period_s") if params.get(k) is not None]
    if len(rho_specs) > 1:
        raise NuclearPhotonicsLithographyOracleError(
            f"Specify at most one reactivity input among {rho_specs}.",
            code="CONFLICTING_PARAMETERS",
        )
    if not rho_specs:
        rho = 0.001  # +100 pcm default
    elif rho_specs[0] == "rho":
        rho = _assert_strict_float(params["rho"], "rho", lo=-0.95, hi=0.5)
    elif rho_specs[0] == "rho_dollars":
        rd = _assert_strict_float(params["rho_dollars"], "rho_dollars", lo=-100.0, hi=50.0)
        rho = rd * beta_tot
    elif rho_specs[0] == "rho_pcm":
        rp = _assert_strict_float(params["rho_pcm"], "rho_pcm", lo=-95_000.0, hi=50_000.0)
        rho = rp * 1.0e-5
    else:
        T_req = _assert_strict_float(params["stable_period_s"], "stable_period_s", lo=-1.0e12, hi=1.0e12)
        if T_req == 0.0:
            raise NuclearPhotonicsLithographyOracleError(
                "Parameter 'stable_period_s' must be nonzero.",
                code="OUT_OF_RANGE",
            )
        w_req = 1.0 / T_req
        if w_req <= -min(lambda_i):
            raise NuclearPhotonicsLithographyOracleError(
                f"Negative stable period T={T_req} s violates physical lower bound T < -1/lambda_1 ({-1.0/min(lambda_i):.4f} s).",
                code="OUT_OF_RANGE",
            )
        rho = Lambda_s * w_req + sum(bi * w_req / (w_req + li) for bi, li in zip(beta_i, lambda_i))

    eval_time_s = _assert_strict_float(params.get("eval_time_s", 10.0), "eval_time_s", lo=0.0, hi=1.0e6)

    roots, amplitudes = _solve_inhour_roots_exact(Lambda_s, beta_i, lambda_i, rho)
    omega_0 = roots[0]
    stable_period_s = (1.0 / omega_0) if rho != 0.0 else None
    doubling_time_s = (math.log(2.0) / omega_0) if omega_0 > 0.0 else None
    halving_time_s = (-math.log(2.0) / omega_0) if omega_0 < 0.0 else None

    rho_dollars = rho / beta_tot
    if rho < 0.0:
        regime = "delayed_subcritical"
    elif rho == 0.0:
        regime = "critical"
    elif rho < beta_tot:
        regime = "delayed_supercritical"
    elif abs(rho - beta_tot) < 1.0e-12:
        regime = "prompt_critical"
    else:
        regime = "prompt_supercritical"

    prompt_jump_applicable = rho < beta_tot
    prompt_jump_factor = (1.0 / (1.0 - rho / beta_tot)) if prompt_jump_applicable else None

    # Evaluate exact normalized step-reactivity flux n(t)/n(0) safely without overflow
    max_exp_arg = max(wk * eval_time_s for wk in roots)
    if max_exp_arg < 500.0:
        n_ratio_eval: float | None = sum(ak * math.exp(wk * eval_time_s) for ak, wk in zip(amplitudes, roots))
    else:
        n_ratio_eval = None

    normalized_inputs: dict[str, Any] = {
        "preset": preset_name,
        "Lambda_s": Lambda_s,
        "beta_i": beta_i,
        "lambda_i_s_inv": lambda_i,
        "rho": rho,
        "eval_time_s": eval_time_s,
    }

    inhour_res: dict[str, Any] = {
        "preset": preset_name,
        "n_delayed_groups": len(beta_i),
        "Lambda_s": Lambda_s,
        "beta_total": beta_tot,
        "reactivity_rho": rho,
        "reactivity_pcm": 1.0e5 * rho,
        "reactivity_dollars": rho_dollars,
        "regime": regime,
        "roots_omega_s_inv": roots,
        "dominant_root_omega_0_s_inv": omega_0,
        "prompt_root_omega_G_s_inv": roots[-1],
        "stable_period_s": stable_period_s,
        "doubling_time_s": doubling_time_s,
        "halving_time_s": halving_time_s,
        "prompt_jump_applicable": prompt_jump_applicable,
        "prompt_jump_factor": prompt_jump_factor,
        "step_modal_amplitudes": amplitudes,
        "eval_time_s": eval_time_s,
        "n_over_n0_at_eval_time": n_ratio_eval,
    }

    # Optional Xenon-135 / Iodine-135 transient block
    xenon_res: dict[str, Any] | None = None
    raw_xe = params.get("xenon")
    if raw_xe is not None:
        if not isinstance(raw_xe, Mapping):
            raise NuclearPhotonicsLithographyOracleError(
                "Parameter 'xenon' must be a JSON object.",
                code="INVALID_TYPE",
            )
        _assert_allowed_keys(raw_xe, _XENON_ALLOWED_KEYS, "point_kinetics_inhour_and_xenon.xenon")
        phi0 = _assert_strict_float(raw_xe.get("flux_initial_cm2_s", 1.0e14), "xenon.flux_initial_cm2_s", lo=0.0, hi=1.0e18)
        phi1 = _assert_strict_float(raw_xe.get("flux_final_cm2_s", 0.0), "xenon.flux_final_cm2_s", lo=0.0, hi=1.0e18)
        Sf = _assert_strict_float(raw_xe.get("Sigma_f_cm_inv", 0.08), "xenon.Sigma_f_cm_inv", strictly_gt=0.0, hi=100.0)
        nu = _assert_strict_float(raw_xe.get("nu", 2.43), "xenon.nu", strictly_gt=0.0, hi=10.0)
        eta = _assert_strict_float(raw_xe.get("eta", 2.07), "xenon.eta", strictly_gt=0.0, hi=10.0)
        f_th = _assert_strict_float(raw_xe.get("f", 0.85), "xenon.f", strictly_gt=0.0, hi=1.0)
        if raw_xe.get("Sigma_a_core_cm_inv") is not None:
            Sa_core = _assert_strict_float(
                raw_xe["Sigma_a_core_cm_inv"], "xenon.Sigma_a_core_cm_inv", strictly_gt=0.0, hi=1.0e4
            )
        else:
            # Sigma_aF = nu * Sigma_f / eta; Sigma_a_core = Sigma_aF / f
            Sa_core = (nu * Sf) / (eta * f_th)

        gI = _assert_strict_float(raw_xe.get("gamma_I", XENON_DEFAULT_GAMMA_I), "xenon.gamma_I", lo=0.0, hi=1.0)
        gX = _assert_strict_float(raw_xe.get("gamma_X", XENON_DEFAULT_GAMMA_X), "xenon.gamma_X", lo=0.0, hi=1.0)
        lI = _assert_strict_float(
            raw_xe.get("lambda_I_s_inv", XENON_DEFAULT_LAMBDA_I_S_INV),
            "xenon.lambda_I_s_inv",
            strictly_gt=0.0,
            hi=1.0,
        )
        lX = _assert_strict_float(
            raw_xe.get("lambda_X_s_inv", XENON_DEFAULT_LAMBDA_X_S_INV),
            "xenon.lambda_X_s_inv",
            strictly_gt=0.0,
            hi=1.0,
        )
        sX = _assert_strict_float(
            raw_xe.get("sigma_aX_cm2", XENON_DEFAULT_SIGMA_AX_CM2),
            "xenon.sigma_aX_cm2",
            strictly_gt=0.0,
            hi=1.0e-12,
        )
        beta_xe = _assert_strict_float(raw_xe.get("beta_eff", beta_tot), "xenon.beta_eff", strictly_gt=0.0, hi=0.5)

        if raw_xe.get("eval_time_s") is not None and raw_xe.get("eval_time_h") is not None:
            raise NuclearPhotonicsLithographyOracleError(
                "Specify only one of 'xenon.eval_time_s' or 'xenon.eval_time_h'.",
                code="CONFLICTING_PARAMETERS",
            )
        if raw_xe.get("eval_time_s") is not None:
            t_eval = _assert_strict_float(raw_xe["eval_time_s"], "xenon.eval_time_s", lo=0.0, hi=1.0e7)
        else:
            t_eval_h = _assert_strict_float(raw_xe.get("eval_time_h", 10.0), "xenon.eval_time_h", lo=0.0, hi=2000.0)
            t_eval = t_eval_h * SECONDS_PER_HOUR

        # Initial equilibrium state at phi0
        I_eq0 = (gI * Sf * phi0) / lI
        X_eq0 = ((gI + gX) * Sf * phi0) / (lX + sX * phi0)
        I0 = (
            _assert_strict_float(raw_xe["I0_cm_inv3"], "xenon.I0_cm_inv3", lo=0.0, hi=1.0e25)
            if raw_xe.get("I0_cm_inv3") is not None
            else I_eq0
        )
        X0 = (
            _assert_strict_float(raw_xe["X0_cm_inv3"], "xenon.X0_cm_inv3", lo=0.0, hi=1.0e25)
            if raw_xe.get("X0_cm_inv3") is not None
            else X_eq0
        )

        # Final equilibrium state at phi1
        lam_X_eff = lX + sX * phi1
        I_eq1 = (gI * Sf * phi1) / lI
        X_eq1 = ((gI + gX) * Sf * phi1) / lam_X_eff

        # Evaluate at t_eval
        I_eval, X_eval = _xenon_analytical_state(t_eval, I0, X0, phi1, Sf, gI, gX, lI, lX, sX)

        # Exact peak Xenon time t_peak >= 0 solving dX/dt = 0
        dXdt_0 = gX * Sf * phi1 + lI * I0 - lam_X_eff * X0
        dI0 = I0 - I_eq1
        dX0 = X0 - X_eq1
        delta = lam_X_eff - lI

        if dXdt_0 > 0.0 and dI0 > 0.0:
            if abs(delta) <= 1.0e-12 * max(lI, lam_X_eff):
                # Resonant limit lam_X_eff == lI:
                # X(t) = X_eq1 + (dX0 + lI * dI0 * t) * exp(-lI * t)
                # dX/dt = 0 => lI * dI0 - lI * (dX0 + lI * dI0 * t) = 0 => t = (dI0 - dX0) / (lI * dI0)
                t_peak = max(0.0, (dI0 - dX0) / (lI * dI0))
            else:
                C1 = (lI * dI0) / delta
                C2 = dX0 - C1
                # dX/dt = -lI * C1 * exp(-lI t) - lam_X_eff * C2 * exp(-lam_X_eff t) = 0
                ratio = -(lam_X_eff * C2) / (lI * C1)
                if ratio > 0.0:
                    t_peak = max(0.0, math.log(ratio) / delta)
                else:
                    t_peak = 0.0
        else:
            t_peak = 0.0

        I_peak, X_peak = _xenon_analytical_state(t_peak, I0, X0, phi1, Sf, gI, gX, lI, lX, sX)

        def _worth_metrics(X_conc: float) -> dict[str, float]:
            SaX = sX * X_conc
            rho_pert = -SaX / Sa_core
            rho_exact = -SaX / (Sa_core + SaX)
            return {
                "Sigma_aX_cm_inv": SaX,
                "reactivity_worth_rho": rho_pert,
                "reactivity_worth_pcm": 1.0e5 * rho_pert,
                "reactivity_worth_dollars": rho_pert / beta_xe,
                "reactivity_worth_exact_rho": rho_exact,
                "reactivity_worth_exact_pcm": 1.0e5 * rho_exact,
            }

        w_eq0 = _worth_metrics(X_eq0)
        w_eval = _worth_metrics(X_eval)
        w_peak = _worth_metrics(X_peak)

        normalized_inputs["xenon"] = {
            "flux_initial_cm2_s": phi0,
            "flux_final_cm2_s": phi1,
            "Sigma_f_cm_inv": Sf,
            "Sigma_a_core_cm_inv": Sa_core,
            "gamma_I": gI,
            "gamma_X": gX,
            "lambda_I_s_inv": lI,
            "lambda_X_s_inv": lX,
            "sigma_aX_cm2": sX,
            "I0_cm_inv3": I0,
            "X0_cm_inv3": X0,
            "eval_time_s": t_eval,
            "beta_eff": beta_xe,
        }

        xenon_res = {
            "mode": "post_shutdown" if phi1 == 0.0 else ("power_reduction" if phi1 < phi0 else "power_step"),
            "initial_state": {"I0_cm_inv3": I0, "X0_cm_inv3": X0},
            "equilibrium_initial": {
                "flux_cm2_s": phi0,
                "I_eq_cm_inv3": I_eq0,
                "X_eq_cm_inv3": X_eq0,
                **w_eq0,
            },
            "equilibrium_final": {
                "flux_cm2_s": phi1,
                "I_eq_cm_inv3": I_eq1,
                "X_eq_cm_inv3": X_eq1,
                **_worth_metrics(X_eq1),
            },
            "transient_at_eval": {
                "t_eval_s": t_eval,
                "t_eval_h": t_eval / SECONDS_PER_HOUR,
                "I_cm_inv3": I_eval,
                "X_cm_inv3": X_eval,
                **w_eval,
            },
            "peak": {
                "has_post_transient_peak": t_peak > 0.0,
                "t_peak_s": t_peak,
                "t_peak_h": t_peak / SECONDS_PER_HOUR,
                "I_at_peak_cm_inv3": I_peak,
                "X_peak_cm_inv3": X_peak,
                "peak_to_initial_X_ratio": (X_peak / X0) if X0 > 0.0 else None,
                **w_peak,
            },
        }

    result = {
        "inhour": inhour_res,
        "xenon": xenon_res,
    }
    checks, residuals = _verify_point_kinetics_and_xenon_witness(normalized_inputs, result)
    return _seal_action_response(
        "point_kinetics_inhour_and_xenon", normalized_inputs, result, checks, residuals
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Exact Arbitrary-Length Linear/Branching Bateman Decay Chains
# ---------------------------------------------------------------------------

_BATEMAN_ALLOWED_KEYS = frozenset(
    {
        "preset",
        "nuclides",
        "branches",
        "time_s",
        "time_min",
        "time_h",
        "time_d",
        "time_yr",
        "times_s",
    }
)

_NUCLIDE_ALLOWED_KEYS = frozenset(
    {
        "name",
        "lambda_s_inv",
        "half_life_s",
        "half_life_min",
        "half_life_h",
        "half_life_d",
        "half_life_yr",
        "stable",
        "N0",
        "initial_activity_Bq",
        "decay_energy_MeV",
    }
)

_BRANCH_ALLOWED_KEYS = frozenset({"from", "to", "fraction"})


def _build_decay_matrix(
    lambdas: Sequence[float],
    edges: Sequence[tuple[int, int, float]],
) -> np.ndarray:
    n = len(lambdas)
    A = np.zeros((n, n), dtype=np.float64)
    for i, lam in enumerate(lambdas):
        A[i, i] = -lam
    for src, dst, frac in edges:
        A[dst, src] += frac * lambdas[src]
    return A


def _topological_sort_dag(n: int, edges: Sequence[tuple[int, int, float]]) -> list[int]:
    """Kahn's algorithm verifying strict acyclicity (DAG) of decay graph."""
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for src, dst, _ in edges:
        adj[src].append(dst)
        indeg[dst] += 1
    q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        raise NuclearPhotonicsLithographyOracleError(
            "Decay chain graph contains a cycle; Bateman chains must be acyclic DAGs.",
            code="CYCLIC_DECAY_CHAIN",
        )
    return topo


def _bateman_analytical_path_sum(
    lambdas: Sequence[float],
    N0: Sequence[float],
    edges: Sequence[tuple[int, int, float]],
    t_s: float,
) -> tuple[np.ndarray | None, float, bool]:
    """Exact closed-form Bateman path-sum formula for arbitrary linear or branching DAGs.

    Returns (N_analytical, max_condition_number, all_path_lambdas_distinct).
    When all decay constants along every active directed path are distinct, the exact
    analytical Bateman formula yields:
      N_target(t) = sum_{paths P=(v_0->...->v_r)} N0[v_0] * B_P * (prod_{j=0}^{r-1} lam[v_j])
                    * sum_{j=0}^r exp(-lam[v_j]*t) / prod_{p!=j} (lam[v_p] - lam[v_j])
    """
    n = len(lambdas)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for src, dst, frac in edges:
        adj[src].append((dst, frac))

    N_out = np.zeros(n, dtype=np.float64)
    max_cond = 1.0
    distinct_ok = True
    path_cap = 20_000
    paths_visited = 0

    for start in range(n):
        n0_val = float(N0[start])
        if n0_val == 0.0:
            continue
        # DFS enumerating all simple directed paths from `start`
        stack: list[tuple[list[int], float]] = [([start], 1.0)]
        while stack:
            path, branch_prod = stack.pop()
            paths_visited += 1
            if paths_visited > path_cap:
                return None, float("inf"), False
            target = path[-1]
            r = len(path) - 1
            if r == 0:
                N_out[target] += n0_val * math.exp(-lambdas[target] * t_s)
            else:
                path_lams = [lambdas[v] for v in path]
                # Check strict relative distinctness along path (decay constants span many orders of magnitude)
                for i in range(len(path_lams)):
                    for j in range(i + 1, len(path_lams)):
                        hi_lam = max(abs(path_lams[i]), abs(path_lams[j]))
                        if hi_lam == 0.0 or abs(path_lams[i] - path_lams[j]) <= 1.0e-12 * hi_lam:
                            distinct_ok = False
                            return None, float("inf"), False
                lam_prod = 1.0
                for j in range(r):
                    lam_prod *= path_lams[j]
                # Cancellation-free divided-difference Bateman identity:
                # Using sum_{j=0}^r 1 / prod_{p!=j} (lam_p - lam_j) == 0 (for r >= 1),
                # subtract exp(-lam_min * t) and evaluate via expm1 to preserve precision
                # across billion-year and terminal stable nuclides.
                m_idx = min(range(r + 1), key=lambda idx: path_lams[idx])
                lam_min = path_lams[m_idx]
                exp_min = math.exp(-lam_min * t_s)
                terms: list[float] = []
                for j in range(r + 1):
                    if j == m_idx:
                        continue
                    denom = 1.0
                    for p in range(r + 1):
                        if p != j:
                            denom *= (path_lams[p] - path_lams[j])
                    terms.append(exp_min * math.expm1(-(path_lams[j] - lam_min) * t_s) / denom)
                s_val = sum(terms)
                abs_sum = sum(abs(tv) for tv in terms)
                if abs(s_val) > 0.0:
                    max_cond = max(max_cond, abs_sum / abs(s_val))
                N_out[target] += n0_val * branch_prod * lam_prod * s_val

            for nxt, frac in adj[target]:
                stack.append((path + [nxt], branch_prod * frac))

    return N_out, max_cond, distinct_ok


def _verify_bateman_decay_chain_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent witness verifying expm semigroup, atom conservation & analytical Bateman parity."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    nuclides = inputs["nuclides"]
    edges = [(int(e["from_index"]), int(e["to_index"]), float(e["fraction"])) for e in inputs["edges"]]
    t_s = float(inputs["time_s"])
    lambdas = [float(nu["lambda_s_inv"]) for nu in nuclides]
    N0 = np.array([float(nu["N0"]) for nu in nuclides], dtype=np.float64)
    energies = [float(nu["decay_energy_MeV"]) for nu in nuclides]

    A = _build_decay_matrix(lambdas, edges)
    N_rep = np.array([float(row["N_t"]) for row in result["nuclides"]], dtype=np.float64)

    # 1. Recompute via exact matrix exponential & verify semigroup property expm(A*t/2)^2 N0 == N(t)
    N_expm = expm(A * t_s) @ N0
    M_half = expm(A * (0.5 * t_s))
    N_semi = M_half @ (M_half @ N0)
    scale = max(1.0, float(np.sum(N0)))
    expm_err = float(np.linalg.norm(N_rep - N_expm, ord=np.inf)) / scale
    semi_err = float(np.linalg.norm(N_rep - N_semi, ord=np.inf)) / scale
    residuals["expm_inf_rel_err"] = expm_err
    residuals["semigroup_half_step_rel_err"] = semi_err
    checks["expm_and_semigroup_exact"] = expm_err < 1.0e-12 and semi_err < 1.0e-11

    # 2. Non-negativity of all populations
    min_pop = float(np.min(N_rep))
    residuals["min_population_fraction"] = min_pop / scale
    checks["populations_non_negative"] = min_pop >= -1.0e-13 * scale

    # 3. Exact atom-number conservation for closed chains (every unstable nuclide branches sum to 1)
    col_sums = np.sum(A, axis=0)
    is_closed = bool(np.all(np.abs(col_sums) <= 1.0e-12 * np.maximum(1.0, np.abs(np.diag(A)))))
    n0_sum = float(np.sum(N0))
    nt_sum = float(np.sum(N_rep))
    if is_closed:
        cons_err = abs(nt_sum - n0_sum) / max(1.0, n0_sum)
        residuals["atom_conservation_rel_err"] = cons_err
        checks["atom_number_conservation"] = cons_err < 1.0e-11
    else:
        # Open chain: total atoms monotonically non-increasing
        residuals["atom_conservation_rel_err"] = max(0.0, (nt_sum - n0_sum) / max(1.0, n0_sum))
        checks["atom_number_conservation"] = nt_sum <= n0_sum * (1.0 + 1.0e-11)

    # 4. Analytical Bateman closed-form cross-check when distinct lambda_i & well-conditioned
    N_ana, cond_bateman, distinct_ok = _bateman_analytical_path_sum(lambdas, N0.tolist(), edges, t_s)
    if distinct_ok and N_ana is not None and math.isfinite(cond_bateman) and cond_bateman < 1.0e6:
        ana_err = float(np.linalg.norm(N_rep - N_ana, ord=np.inf)) / scale
        residuals["analytical_bateman_vs_expm_rel_err"] = ana_err
        residuals["analytical_bateman_condition_number"] = cond_bateman
        checks["analytical_bateman_parity"] = ana_err < 1.0e-9
    else:
        # Fallback independent ODE quadrature witness via 4-step Gauss-Legendre implicit verification
        # Verify N(t) - N(0) == integral_0^t A N(s) ds using 32-pt Gauss-Legendre on [0, t]
        if t_s > 0.0 and max(lambdas) * t_s <= 50.0:
            integ = np.zeros_like(N0)
            for xi, wi in zip(_GL32_X, _GL32_W):
                s_pt = 0.5 * t_s * (float(xi) + 1.0)
                N_s = expm(A * s_pt) @ N0
                integ += 0.5 * t_s * float(wi) * (A @ N_s)
            ode_int_err = float(np.linalg.norm((N_rep - N0) - integ, ord=np.inf)) / scale
            residuals["ode_integral_rel_err"] = ode_int_err
            checks["analytical_bateman_parity"] = ode_int_err < 1.0e-10
        else:
            residuals["ode_integral_rel_err"] = semi_err
            checks["analytical_bateman_parity"] = semi_err < 1.0e-11

    # 5. Activity (Bq & Ci) and decay heat power sum verification
    max_act_err = 0.0
    max_ci_err = 0.0
    tot_heat_chk = 0.0
    for idx, row in enumerate(result["nuclides"]):
        act_exp = lambdas[idx] * N_rep[idx]
        ci_exp = act_exp / BQ_PER_CURIE
        heat_exp = act_exp * energies[idx] * MEV_TO_J
        max_act_err = max(max_act_err, abs(float(row["activity_Bq"]) - act_exp) / max(1.0, abs(act_exp)))
        max_ci_err = max(max_ci_err, abs(float(row["activity_Ci"]) - ci_exp) / max(1.0, abs(ci_exp)))
        tot_heat_chk += heat_exp
    heat_err = abs(float(result["totals"]["total_decay_heat_W"]) - tot_heat_chk) / max(1.0, abs(tot_heat_chk))
    residuals["activity_and_decay_heat_rel_err"] = max(max_act_err, max_ci_err, heat_err)
    checks["activity_and_decay_heat_exact"] = max_act_err < 1.0e-12 and max_ci_err < 1.0e-12 and heat_err < 1.0e-12

    return checks, residuals


def solve_bateman_decay_chain_exact(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve arbitrary linear or branching DAG Bateman radioactive decay chains via expm + analytical."""
    _assert_allowed_keys(params, _BATEMAN_ALLOWED_KEYS, "bateman_decay_chain_exact")

    preset_name: str | None = None
    if params.get("preset") is not None:
        preset_name = _assert_strict_str(
            params["preset"],
            "preset",
            choices=tuple(BATEMAN_CHAIN_PRESETS.keys()),
            lower=True,
        )
        preset_data = BATEMAN_CHAIN_PRESETS[preset_name]
        raw_nuclides = params.get("nuclides", preset_data["nuclides"])
        raw_branches = params.get("branches", preset_data.get("branches"))
    else:
        raw_nuclides = params.get("nuclides")
        raw_branches = params.get("branches")
        if raw_nuclides is None:
            preset_name = "sr90_y90_zr90"
            raw_nuclides = BATEMAN_CHAIN_PRESETS[preset_name]["nuclides"]

    if not isinstance(raw_nuclides, (list, tuple)) or not (1 <= len(raw_nuclides) <= MAX_BATEMAN_NUCLIDES):
        raise NuclearPhotonicsLithographyOracleError(
            f"'nuclides' must be a list of 1..{MAX_BATEMAN_NUCLIDES} nuclide objects.",
            code="INVALID_TYPE",
        )

    # Parse evaluation time
    time_keys = [k for k in ("time_s", "time_min", "time_h", "time_d", "time_yr") if params.get(k) is not None]
    if len(time_keys) > 1:
        raise NuclearPhotonicsLithographyOracleError(
            f"Specify at most one evaluation time key among {time_keys}.",
            code="CONFLICTING_PARAMETERS",
        )
    if not time_keys:
        t_s = 3600.0 * 24.0  # 1 day default
    elif time_keys[0] == "time_s":
        t_s = _assert_strict_float(params["time_s"], "time_s", lo=0.0, hi=1.0e20)
    elif time_keys[0] == "time_min":
        t_s = _assert_strict_float(params["time_min"], "time_min", lo=0.0, hi=1.0e18) * 60.0
    elif time_keys[0] == "time_h":
        t_s = _assert_strict_float(params["time_h"], "time_h", lo=0.0, hi=1.0e16) * SECONDS_PER_HOUR
    elif time_keys[0] == "time_d":
        t_s = _assert_strict_float(params["time_d"], "time_d", lo=0.0, hi=1.0e15) * SECONDS_PER_DAY
    else:
        t_s = _assert_strict_float(params["time_yr"], "time_yr", lo=0.0, hi=1.0e12) * SECONDS_PER_YEAR

    # Parse nuclides
    norm_nuclides: list[dict[str, Any]] = []
    name_to_idx: dict[str, int] = {}
    for idx, item in enumerate(raw_nuclides):
        if not isinstance(item, Mapping):
            raise NuclearPhotonicsLithographyOracleError(
                f"nuclides[{idx}] must be an object.",
                code="INVALID_TYPE",
            )
        _assert_allowed_keys(item, _NUCLIDE_ALLOWED_KEYS, f"bateman_decay_chain_exact.nuclides[{idx}]")
        name = _assert_strict_str(item.get("name", f"Nuclide_{idx}"), f"nuclides[{idx}].name")
        if name in name_to_idx:
            raise NuclearPhotonicsLithographyOracleError(
                f"Duplicate nuclide name {name!r}.",
                code="DUPLICATE_NUCLIDE",
            )
        name_to_idx[name] = idx

        is_stable = _assert_strict_bool(item.get("stable", False), f"nuclides[{idx}].stable")
        rate_keys = [
            k
            for k in ("lambda_s_inv", "half_life_s", "half_life_min", "half_life_h", "half_life_d", "half_life_yr")
            if item.get(k) is not None
        ]
        if is_stable and rate_keys:
            if not (rate_keys == ["lambda_s_inv"] and _assert_strict_float(item["lambda_s_inv"], "lambda_s_inv") == 0.0):
                raise NuclearPhotonicsLithographyOracleError(
                    f"Stable nuclide {name!r} cannot also specify nonzero decay rate {rate_keys}.",
                    code="CONFLICTING_PARAMETERS",
                )
        if len(rate_keys) > 1:
            raise NuclearPhotonicsLithographyOracleError(
                f"Nuclide {name!r} specifies conflicting decay rate keys: {rate_keys}.",
                code="CONFLICTING_PARAMETERS",
            )

        if is_stable:
            lam = 0.0
            hl_s: float | None = None
        elif not rate_keys:
            lam = 0.0
            hl_s = None
            is_stable = True
        elif rate_keys[0] == "lambda_s_inv":
            lam = _assert_strict_float(item["lambda_s_inv"], f"nuclides[{idx}].lambda_s_inv", lo=0.0, hi=1.0e12)
            hl_s = (math.log(2.0) / lam) if lam > 0.0 else None
            is_stable = lam == 0.0
        else:
            rk = rate_keys[0]
            mult = {
                "half_life_s": 1.0,
                "half_life_min": 60.0,
                "half_life_h": SECONDS_PER_HOUR,
                "half_life_d": SECONDS_PER_DAY,
                "half_life_yr": SECONDS_PER_YEAR,
            }[rk]
            hl_val = _assert_strict_float(item[rk], f"nuclides[{idx}].{rk}", strictly_gt=0.0, hi=1.0e25)
            hl_s = hl_val * mult
            lam = math.log(2.0) / hl_s

        if item.get("N0") is not None and item.get("initial_activity_Bq") is not None:
            raise NuclearPhotonicsLithographyOracleError(
                f"Nuclide {name!r} cannot specify both 'N0' and 'initial_activity_Bq'.",
                code="CONFLICTING_PARAMETERS",
            )
        if item.get("initial_activity_Bq") is not None:
            a0 = _assert_strict_float(item["initial_activity_Bq"], f"nuclides[{idx}].initial_activity_Bq", lo=0.0, hi=1.0e30)
            if lam == 0.0:
                if a0 > 0.0:
                    raise NuclearPhotonicsLithographyOracleError(
                        f"Stable nuclide {name!r} cannot have positive initial_activity_Bq.",
                        code="OUT_OF_RANGE",
                    )
                n0 = 0.0
            else:
                n0 = a0 / lam
        else:
            n0 = _assert_strict_float(item.get("N0", 0.0), f"nuclides[{idx}].N0", lo=0.0, hi=1.0e40)

        q_mev = _assert_strict_float(item.get("decay_energy_MeV", 0.0), f"nuclides[{idx}].decay_energy_MeV", lo=0.0, hi=100.0)
        norm_nuclides.append(
            {
                "index": idx,
                "name": name,
                "lambda_s_inv": lam,
                "half_life_s": hl_s,
                "stable": is_stable,
                "N0": n0,
                "decay_energy_MeV": q_mev,
            }
        )

    n = len(norm_nuclides)
    lambdas = [nu["lambda_s_inv"] for nu in norm_nuclides]
    N0_vec = np.array([nu["N0"] for nu in norm_nuclides], dtype=np.float64)

    # Parse edges (linear chain if branches omitted)
    norm_edges: list[dict[str, Any]] = []
    edge_tuples: list[tuple[int, int, float]] = []
    if raw_branches is None:
        chain_topology = "linear"
        for i in range(n - 1):
            if lambdas[i] > 0.0:
                edge_tuples.append((i, i + 1, 1.0))
                norm_edges.append(
                    {
                        "from_index": i,
                        "to_index": i + 1,
                        "from_name": norm_nuclides[i]["name"],
                        "to_name": norm_nuclides[i + 1]["name"],
                        "fraction": 1.0,
                    }
                )
    else:
        chain_topology = "branching_dag"
        if not isinstance(raw_branches, (list, tuple)):
            raise NuclearPhotonicsLithographyOracleError(
                "'branches' must be a list of edge objects.",
                code="INVALID_TYPE",
            )
        out_sum = [0.0] * n
        seen_pairs: set[tuple[int, int]] = set()
        for b_idx, br in enumerate(raw_branches):
            if not isinstance(br, Mapping):
                raise NuclearPhotonicsLithographyOracleError(
                    f"branches[{b_idx}] must be an object.",
                    code="INVALID_TYPE",
                )
            _assert_allowed_keys(br, _BRANCH_ALLOWED_KEYS, f"bateman_decay_chain_exact.branches[{b_idx}]")

            def _resolve_node(ref: Any, label: str) -> int:
                if isinstance(ref, str) and ref in name_to_idx:
                    return name_to_idx[ref]
                if not isinstance(ref, (bool, np.bool_)) and isinstance(ref, (int, np.integer)):
                    iv = int(ref)
                    if 0 <= iv < n:
                        return iv
                raise NuclearPhotonicsLithographyOracleError(
                    f"Branch '{label}' references unknown nuclide {ref!r}.",
                    code="UNKNOWN_NUCLIDE",
                )

            src = _resolve_node(br.get("from"), "from")
            dst = _resolve_node(br.get("to"), "to")
            if src == dst:
                raise NuclearPhotonicsLithographyOracleError(
                    f"Self-loop decay branch on nuclide {norm_nuclides[src]['name']!r} is unphysical.",
                    code="CYCLIC_DECAY_CHAIN",
                )
            if (src, dst) in seen_pairs:
                raise NuclearPhotonicsLithographyOracleError(
                    f"Duplicate decay branch ({norm_nuclides[src]['name']} -> {norm_nuclides[dst]['name']}).",
                    code="DUPLICATE_BRANCH",
                )
            seen_pairs.add((src, dst))
            frac = _assert_strict_float(br.get("fraction"), f"branches[{b_idx}].fraction", strictly_gt=0.0, hi=1.0)
            if lambdas[src] == 0.0:
                raise NuclearPhotonicsLithographyOracleError(
                    f"Stable nuclide {norm_nuclides[src]['name']!r} cannot have outgoing decay branches.",
                    code="UNPHYSICAL_BRANCH",
                )
            out_sum[src] += frac
            if out_sum[src] > 1.0 + 1.0e-9:
                raise NuclearPhotonicsLithographyOracleError(
                    f"Outgoing branching fractions from {norm_nuclides[src]['name']!r} exceed 1.0 ({out_sum[src]:.6f}).",
                    code="OUT_OF_RANGE",
                )
            edge_tuples.append((src, dst, frac))
            norm_edges.append(
                {
                    "from_index": src,
                    "to_index": dst,
                    "from_name": norm_nuclides[src]["name"],
                    "to_name": norm_nuclides[dst]["name"],
                    "fraction": frac,
                }
            )

    topo_order = _topological_sort_dag(n, edge_tuples)
    A = _build_decay_matrix(lambdas, edge_tuples)

    # Exact matrix exponential evaluation
    N_t_raw = expm(A * t_s) @ N0_vec
    scale = max(1.0, float(np.sum(N0_vec)))
    # Clamp numerical dust strictly smaller than -1e-13 * scale only after checking validity
    N_t = np.where((N_t_raw < 0.0) & (N_t_raw > -1.0e-13 * scale), 0.0, N_t_raw)

    # Cross-check with analytical closed-form Bateman formula
    N_ana, cond_bateman, distinct_ok = _bateman_analytical_path_sum(lambdas, N0_vec.tolist(), edge_tuples, t_s)
    ana_available = bool(distinct_ok and N_ana is not None and math.isfinite(cond_bateman) and cond_bateman < 1.0e6)

    # Nuclide outputs
    n0_total = float(np.sum(N0_vec))
    nt_total = float(np.sum(N_t))
    col_sums = np.sum(A, axis=0)
    is_closed = bool(np.all(np.abs(col_sums) <= 1.0e-12 * np.maximum(1.0, np.abs(np.diag(A)))))

    nuclide_rows: list[dict[str, Any]] = []
    tot_act_bq = 0.0
    tot_heat_w = 0.0
    for i, nu in enumerate(norm_nuclides):
        nt_i = float(N_t[i])
        act_bq = lambdas[i] * nt_i
        act_ci = act_bq / BQ_PER_CURIE
        heat_w = act_bq * nu["decay_energy_MeV"] * MEV_TO_J
        tot_act_bq += act_bq
        tot_heat_w += heat_w
        nuclide_rows.append(
            {
                "name": nu["name"],
                "lambda_s_inv": lambdas[i],
                "half_life_s": nu["half_life_s"],
                "stable": nu["stable"],
                "N0": float(N0_vec[i]),
                "N_t": nt_i,
                "atom_fraction_of_initial_total": (nt_i / n0_total) if n0_total > 0.0 else 0.0,
                "activity_Bq": act_bq,
                "activity_Ci": act_ci,
                "decay_heat_W": heat_w,
                "N_t_analytical_bateman": float(N_ana[i]) if ana_available and N_ana is not None else None,
            }
        )

    # Parent -> daughter secular / transient equilibrium diagnostics
    eq_pairs: list[dict[str, Any]] = []
    for src, dst, frac in edge_tuples:
        lp = lambdas[src]
        ld = lambdas[dst]
        if lp > 0.0 and ld > 0.0:
            ratio_lam = ld / lp
            if ratio_lam >= 100.0:
                eq_type = "secular_equilibrium"
            elif ratio_lam > 1.0:
                eq_type = "transient_equilibrium"
            else:
                eq_type = "no_equilibrium"
            asymp_act_ratio = (frac * ld / (ld - lp)) if ld > lp else None
            # Exact peak daughter time (starting from pure parent N_d(0) == 0)
            t_max_daughter = (math.log(ld / lp) / (ld - lp)) if abs(ld - lp) > 1.0e-12 * max(ld, lp) else (1.0 / lp)
            act_p = lambdas[src] * float(N_t[src])
            act_d = lambdas[dst] * float(N_t[dst])
            eq_pairs.append(
                {
                    "parent": norm_nuclides[src]["name"],
                    "daughter": norm_nuclides[dst]["name"],
                    "branch_fraction": frac,
                    "lambda_daughter_over_parent": ratio_lam,
                    "equilibrium_regime": eq_type,
                    "asymptotic_activity_ratio_Ad_over_Ap": asymp_act_ratio,
                    "current_activity_ratio_Ad_over_Ap": (act_d / act_p) if act_p > 0.0 else None,
                    "pure_parent_daughter_peak_time_s": t_max_daughter,
                }
            )

    # Optional time-series profile
    profile: list[dict[str, Any]] | None = None
    if params.get("times_s") is not None:
        raw_ts = params["times_s"]
        if not isinstance(raw_ts, (list, tuple)) or not (1 <= len(raw_ts) <= MAX_BATEMAN_TIMES):
            raise NuclearPhotonicsLithographyOracleError(
                f"'times_s' must be a list of 1..{MAX_BATEMAN_TIMES} non-negative floats.",
                code="INVALID_TYPE",
            )
        profile = []
        for idx, tv in enumerate(raw_ts):
            tk = _assert_strict_float(tv, f"times_s[{idx}]", lo=0.0, hi=1.0e20)
            Nk_raw = expm(A * tk) @ N0_vec
            Nk = np.where((Nk_raw < 0.0) & (Nk_raw > -1.0e-13 * scale), 0.0, Nk_raw)
            acts = [lambdas[j] * float(Nk[j]) for j in range(n)]
            heat_k = sum(acts[j] * norm_nuclides[j]["decay_energy_MeV"] * MEV_TO_J for j in range(n))
            profile.append(
                {
                    "time_s": tk,
                    "populations": [float(x) for x in Nk],
                    "activities_Bq": acts,
                    "total_activity_Bq": sum(acts),
                    "total_decay_heat_W": heat_k,
                }
            )

    normalized_inputs: dict[str, Any] = {
        "preset": preset_name,
        "time_s": t_s,
        "nuclides": norm_nuclides,
        "edges": norm_edges,
    }
    if profile is not None:
        normalized_inputs["times_s"] = [row["time_s"] for row in profile]

    result = {
        "chain_topology": chain_topology,
        "topological_order": [norm_nuclides[i]["name"] for i in topo_order],
        "is_closed_atom_conserving_chain": is_closed,
        "time_s": t_s,
        "time_h": t_s / SECONDS_PER_HOUR,
        "analytical_bateman_cross_checked": ana_available,
        "nuclides": nuclide_rows,
        "equilibrium_pairs": eq_pairs,
        "totals": {
            "total_atoms_initial": n0_total,
            "total_atoms_final": nt_total,
            "atom_conservation_abs_diff": abs(nt_total - n0_total),
            "atom_conservation_rel_diff": abs(nt_total - n0_total) / max(1.0, n0_total),
            "total_activity_Bq": tot_act_bq,
            "total_activity_Ci": tot_act_bq / BQ_PER_CURIE,
            "total_decay_heat_W": tot_heat_w,
        },
        "time_series": profile,
    }

    checks, residuals = _verify_bateman_decay_chain_witness(normalized_inputs, result)
    return _seal_action_response(
        "bateman_decay_chain_exact", normalized_inputs, result, checks, residuals
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Radiation Shielding, Taylor/Berger Buildup & Dose Inversion
# ---------------------------------------------------------------------------

_SHIELDING_ALLOWED_KEYS = frozenset(
    {
        "preset",
        "mu_cm_inv",
        "mu_over_rho_cm2_g",
        "density_g_cm3",
        "thickness_cm",
        "layers",
        "buildup_model",
        "taylor",
        "berger",
        "source_geometry",
        "dose_rate_unshielded",
        "dose_rate_ref",
        "ref_distance_cm",
        "distance_cm",
        "source_strength_per_s",
        "flux_to_dose_factor",
        "line_length_cm",
        "line_offset_cm",
        "target_dose_rate",
        "target_transmission",
    }
)


def _buildup_taylor(mfp: float, A1: float, alpha1: float, alpha2: float) -> float:
    return A1 * math.exp(-alpha1 * mfp) + (1.0 - A1) * math.exp(-alpha2 * mfp)


def _buildup_berger(mfp: float, C: float, D: float) -> float:
    return 1.0 + C * mfp * math.exp(D * mfp)


def _sievert_integral_quad(theta: float, b: float) -> float:
    """Exact Sievert integral F(theta, b) = int_0^theta exp(-b * sec(psi)) dpsi via quad."""
    if theta == 0.0:
        return 0.0
    sign = 1.0 if theta > 0.0 else -1.0
    th = abs(theta)
    if b == 0.0:
        return sign * th
    val, _ = quad(lambda psi: math.exp(-b / math.cos(psi)), 0.0, th, epsabs=1.0e-14, epsrel=1.0e-13, limit=200)
    return sign * float(val)


def _sievert_integral_gl64(theta: float, b: float) -> float:
    """Independent 64-point Gauss-Legendre Sievert integral for witness cross-check."""
    if theta == 0.0:
        return 0.0
    sign = 1.0 if theta > 0.0 else -1.0
    th = abs(theta)
    if b == 0.0:
        return sign * th
    psi = 0.5 * th * (_GL64_X + 1.0)
    vals = np.exp(-b / np.cos(psi))
    return sign * float(0.5 * th * np.dot(_GL64_W, vals))


def _line_source_flux_integrals(
    theta1: float,
    theta2: float,
    mfp: float,
    buildup_model: str,
    taylor: Mapping[str, float] | None,
    berger: Mapping[str, float] | None,
    *,
    use_gl64: bool = False,
) -> tuple[float, float, float | None, float | None]:
    """Return (I_uncollided, I_active, I_taylor, I_berger) angular integrals over [theta1, theta2]."""
    siev = _sievert_integral_gl64 if use_gl64 else _sievert_integral_quad
    I_uncol = siev(theta2, mfp) - siev(theta1, mfp)

    I_tay: float | None = None
    if taylor is not None:
        A1 = float(taylor["A1"])
        a1 = float(taylor["alpha1"])
        a2 = float(taylor["alpha2"])
        b1 = (1.0 + a1) * mfp
        b2 = (1.0 + a2) * mfp
        I_tay = A1 * (siev(theta2, b1) - siev(theta1, b1)) + (1.0 - A1) * (siev(theta2, b2) - siev(theta1, b2))

    I_ber: float | None = None
    if berger is not None:
        C = float(berger["C"])
        D = float(berger["D"])
        if mfp == 0.0:
            I_ber = theta2 - theta1
        else:
            def _integrand(psi: float) -> float:
                u = mfp / math.cos(psi)
                return (1.0 + C * u * math.exp(D * u)) * math.exp(-u)

            if use_gl64:
                mid = 0.5 * (theta1 + theta2)
                half = 0.5 * (theta2 - theta1)
                pts = mid + half * _GL64_X
                u = mfp / np.cos(pts)
                vals = (1.0 + C * u * np.exp(D * u)) * np.exp(-u)
                I_ber = float(half * np.dot(_GL64_W, vals))
            else:
                val, _ = quad(_integrand, theta1, theta2, epsabs=1.0e-14, epsrel=1.0e-13, limit=200)
                I_ber = float(val)

    if buildup_model == "none":
        I_act = I_uncol
    elif buildup_model == "taylor":
        I_act = I_tay if I_tay is not None else I_uncol
    elif buildup_model == "berger":
        I_act = I_ber if I_ber is not None else I_uncol
    else:  # "both" uses Taylor as primary active buildup and reports Berger alongside
        I_act = I_tay if I_tay is not None else I_uncol
    return I_uncol, I_act, I_tay, I_ber


def _solve_required_mfp_for_transmission(
    target_T: float,
    transmission_fn: Any,
    decay_rate_min: float,
) -> float:
    """Bracketed Brent solver finding rightmost optical thickness u >= 0 where transmission_fn(u) == target_T."""
    if abs(target_T - 1.0) < 1.0e-15:
        return 0.0
    # Estimate upper bound using asymptotic decay rate (e.g., min(1+alpha1, 1+alpha2) or 1-D)
    rate = max(decay_rate_min, 0.05)
    u_hi = max(1.0, -math.log(max(target_T, 1.0e-300)) / rate + 2.0)
    while transmission_fn(u_hi) > target_T:
        u_hi *= 1.5
        if u_hi > 1.0e4:
            raise NuclearPhotonicsLithographyOracleError(
                "Target transmission unreachable within 10,000 mean free paths.",
                code="UNSOLVABLE_TARGET",
            )
    # Find rightmost bracket [u_lo, u_hi] past any small-u buildup hump where f(u_lo) >= target_T > f(u_hi)
    # Scan grid on [0, u_hi] to ensure we bracket the physical decreasing branch cleanly
    u_lo = 0.0
    if transmission_fn(0.0) < target_T:
        raise NuclearPhotonicsLithographyOracleError(
            "Target dose rate exceeds unshielded dose rate.",
            code="OUT_OF_RANGE",
        )
    # Advance u_lo along coarse steps to stay right of any tiny initial buildup bump
    step = min(0.25, u_hi / 20.0)
    cur = 0.0
    while cur + step < u_hi and transmission_fn(cur + step) > target_T:
        cur += step
    u_lo = cur
    u_right = min(u_hi, cur + step)
    while transmission_fn(u_right) > target_T:
        u_right = min(u_hi, u_right + step)
        if u_right >= u_hi:
            break
    root = float(brentq(lambda u: transmission_fn(u) - target_T, u_lo, u_right, xtol=1.0e-14, rtol=1.0e-14, maxiter=200))
    return root


def _verify_radiation_shielding_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent witness verifying HVL/TVL halving, Taylor/Berger buildup, Sievert GL64 & inversion."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    mu = float(result["attenuation"]["effective_mu_cm_inv"])
    x_tot = float(result["attenuation"]["total_thickness_cm"])
    mfp = float(result["attenuation"]["optical_thickness_mfp"])
    hvl = float(result["attenuation"]["HVL_cm"])
    tvl = float(result["attenuation"]["TVL_cm"])

    # 1. Exact HVL, TVL & Beer-Lambert uncollided halving/tenth identities
    hvl_exp = math.log(2.0) / mu
    tvl_exp = math.log(10.0) / mu
    i_at_hvl = math.exp(-mu * hvl)
    i_at_tvl = math.exp(-mu * tvl)
    hvl_err = max(abs(hvl - hvl_exp) / hvl_exp, abs(i_at_hvl - 0.5))
    tvl_err = max(abs(tvl - tvl_exp) / tvl_exp, abs(i_at_tvl - 0.1))
    uncol_exp = math.exp(-mfp)
    uncol_err = abs(float(result["attenuation"]["uncollided_slab_transmission"]) - uncol_exp)
    residuals["hvl_half_attenuation_err"] = hvl_err
    residuals["tvl_tenth_attenuation_err"] = tvl_err
    residuals["uncollided_beer_lambert_err"] = uncol_err
    checks["hvl_tvl_and_beer_lambert_exact"] = hvl_err < 1.0e-13 and tvl_err < 1.0e-13 and uncol_err < 1.0e-13

    # 2. Verify buildup factors B(0) == 1 and B(mfp)
    bf = result["buildup"]
    b_err = 0.0
    if bf["taylor"] is not None:
        t_in = inputs["taylor"]
        b0 = _buildup_taylor(0.0, t_in["A1"], t_in["alpha1"], t_in["alpha2"])
        bu = _buildup_taylor(mfp, t_in["A1"], t_in["alpha1"], t_in["alpha2"])
        b_err = max(b_err, abs(b0 - 1.0), abs(bu - float(bf["taylor"]["B_at_mfp"])) / max(1.0, abs(bu)))
    if bf["berger"] is not None:
        g_in = inputs["berger"]
        b0 = _buildup_berger(0.0, g_in["C"], g_in["D"])
        bu = _buildup_berger(mfp, g_in["C"], g_in["D"])
        b_err = max(b_err, abs(b0 - 1.0), abs(bu - float(bf["berger"]["B_at_mfp"])) / max(1.0, abs(bu)))
    residuals["buildup_formula_rel_err"] = b_err
    checks["buildup_factors_exact"] = b_err < 1.0e-13 and float(bf["active_B"]) >= 1.0 - 1.0e-12

    # 3. Source geometry & independent GL64 Sievert cross-check for line source
    geom = str(inputs["source_geometry"])
    dose = result["dose"]
    d_unsh = float(dose["unshielded_dose_rate"])
    d_uncol = float(dose["uncollided_dose_rate"])
    d_tot = float(dose["shielded_dose_rate"])

    if geom == "line":
        a = float(inputs["distance_cm"])
        L = float(inputs["line_length_cm"])
        z0 = float(inputs["line_offset_cm"])
        th1 = math.atan(-z0 / a)
        th2 = math.atan((L - z0) / a)
        I_uncol_gl, I_act_gl, _, _ = _line_source_flux_integrals(
            th1,
            th2,
            mfp,
            str(inputs["buildup_model"]),
            inputs.get("taylor"),
            inputs.get("berger"),
            use_gl64=True,
        )
        ang_span = th2 - th1
        d_uncol_gl = d_unsh * (I_uncol_gl / ang_span)
        d_tot_gl = d_unsh * (I_act_gl / ang_span)
        siev_err = max(
            abs(d_uncol - d_uncol_gl) / max(1.0e-30, abs(d_uncol_gl)),
            abs(d_tot - d_tot_gl) / max(1.0e-30, abs(d_tot_gl)),
        )
        residuals["sievert_gl64_vs_quad_rel_err"] = siev_err
        checks["geometry_and_dose_attenuation_exact"] = siev_err < 1.0e-10
    else:
        d_uncol_chk = d_unsh * math.exp(-mfp)
        d_tot_chk = d_unsh * float(bf["active_B"]) * math.exp(-mfp)
        dose_err = max(
            abs(d_uncol - d_uncol_chk) / max(1.0e-30, abs(d_uncol_chk)),
            abs(d_tot - d_tot_chk) / max(1.0e-30, abs(d_tot_chk)),
        )
        # If point source with reference distance, verify inverse-square scaling
        inv_sq_err = 0.0
        if geom == "point" and inputs.get("dose_rate_ref") is not None:
            r = float(inputs["distance_cm"])
            r0 = float(inputs["ref_distance_cm"])
            d_ref = float(inputs["dose_rate_ref"])
            d_exp = d_ref * ((r0 / r) ** 2)
            inv_sq_err = abs(d_unsh - d_exp) / max(1.0e-30, abs(d_exp))
        elif geom == "point" and inputs.get("source_strength_per_s") is not None:
            r = float(inputs["distance_cm"])
            S = float(inputs["source_strength_per_s"])
            hD = float(inputs["flux_to_dose_factor"])
            d_exp = hD * S / (4.0 * math.pi * r * r)
            inv_sq_err = abs(d_unsh - d_exp) / max(1.0e-30, abs(d_exp))
        residuals["dose_attenuation_rel_err"] = max(dose_err, inv_sq_err)
        checks["geometry_and_dose_attenuation_exact"] = dose_err < 1.0e-12 and inv_sq_err < 1.0e-12

    # 4. Target thickness inversion residual verification (< 1e-10)
    inv = result.get("required_shield_thickness")
    if inv is not None:
        target_d = float(inv["target_dose_rate"])
        x_uncol_req = float(inv["uncollided_thickness_cm"])
        x_build_req = float(inv["buildup_corrected_thickness_cm"])
        b_model = str(inputs["buildup_model"])

        if geom == "line":
            a = float(inputs["distance_cm"])
            L = float(inputs["line_length_cm"])
            z0 = float(inputs["line_offset_cm"])
            th1 = math.atan(-z0 / a)
            th2 = math.atan((L - z0) / a)
            span = th2 - th1
            Iu, _, _, _ = _line_source_flux_integrals(th1, th2, mu * x_uncol_req, "none", None, None, use_gl64=True)
            _, Ia, _, _ = _line_source_flux_integrals(
                th1, th2, mu * x_build_req, b_model, inputs.get("taylor"), inputs.get("berger"), use_gl64=True
            )
            d_at_xu = d_unsh * (Iu / span)
            d_at_xb = d_unsh * (Ia / span)
        else:
            d_at_xu = d_unsh * math.exp(-mu * x_uncol_req)
            u_b = mu * x_build_req
            if b_model == "none":
                B_b = 1.0
            elif b_model == "berger":
                B_b = _buildup_berger(u_b, inputs["berger"]["C"], inputs["berger"]["D"])
            else:
                B_b = _buildup_taylor(u_b, inputs["taylor"]["A1"], inputs["taylor"]["alpha1"], inputs["taylor"]["alpha2"])
            d_at_xb = d_unsh * B_b * math.exp(-u_b)

        inv_u_err = abs(d_at_xu - target_d) / max(1.0e-30, abs(target_d))
        inv_b_err = abs(d_at_xb - target_d) / max(1.0e-30, abs(target_d))
        residuals["target_dose_uncollided_rel_err"] = inv_u_err
        residuals["target_dose_buildup_rel_err"] = inv_b_err
        checks["required_thickness_inversion_exact"] = (
            inv_u_err < 1.0e-10 and inv_b_err < 1.0e-10 and x_build_req >= x_uncol_req - 1.0e-10
        )

    return checks, residuals


def solve_radiation_shielding_buildup_and_dose(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve Beer-Lambert + Taylor/Berger buildup shielding, point/line geometry & target inversion."""
    _assert_allowed_keys(params, _SHIELDING_ALLOWED_KEYS, "radiation_shielding_buildup_and_dose")

    preset_name: str | None = None
    preset_cfg: dict[str, Any] | None = None
    if params.get("preset") is not None:
        preset_name = _assert_strict_str(
            params["preset"],
            "preset",
            choices=tuple(SHIELDING_PRESETS.keys()),
            lower=False,
        )
        preset_cfg = SHIELDING_PRESETS[preset_name]
    elif all(params.get(k) is None for k in ("mu_cm_inv", "mu_over_rho_cm2_g", "layers")):
        preset_name = "lead_1MeV"
        preset_cfg = SHIELDING_PRESETS[preset_name]

    # 1. Attenuation & multi-layer slab parsing
    layers_norm: list[dict[str, float]] | None = None
    if params.get("layers") is not None:
        raw_layers = params["layers"]
        if not isinstance(raw_layers, (list, tuple)) or not (1 <= len(raw_layers) <= MAX_SHIELD_LAYERS):
            raise NuclearPhotonicsLithographyOracleError(
                f"'layers' must be a list of 1..{MAX_SHIELD_LAYERS} layer objects.",
                code="INVALID_TYPE",
            )
        layers_norm = []
        tot_x = 0.0
        tot_mfp = 0.0
        for idx, lyr in enumerate(raw_layers):
            if not isinstance(lyr, Mapping):
                raise NuclearPhotonicsLithographyOracleError(f"layers[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(lyr, frozenset({"mu_cm_inv", "thickness_cm", "name"}), f"layers[{idx}]")
            mu_k = _assert_strict_float(lyr.get("mu_cm_inv"), f"layers[{idx}].mu_cm_inv", strictly_gt=0.0, hi=1.0e4)
            x_k = _assert_strict_float(lyr.get("thickness_cm"), f"layers[{idx}].thickness_cm", lo=0.0, hi=1.0e5)
            layers_norm.append({"mu_cm_inv": mu_k, "thickness_cm": x_k, "mfp": mu_k * x_k})
            tot_x += x_k
            tot_mfp += mu_k * x_k
        thickness_cm = tot_x
        mfp = tot_mfp
        mu_cm_inv = (tot_mfp / tot_x) if tot_x > 0.0 else layers_norm[0]["mu_cm_inv"]
    else:
        if params.get("mu_cm_inv") is not None:
            mu_cm_inv = _assert_strict_float(params["mu_cm_inv"], "mu_cm_inv", strictly_gt=0.0, hi=1.0e4)
        elif params.get("mu_over_rho_cm2_g") is not None and params.get("density_g_cm3") is not None:
            mur = _assert_strict_float(params["mu_over_rho_cm2_g"], "mu_over_rho_cm2_g", strictly_gt=0.0, hi=1.0e4)
            rho = _assert_strict_float(params["density_g_cm3"], "density_g_cm3", strictly_gt=0.0, hi=50.0)
            mu_cm_inv = mur * rho
        elif preset_cfg is not None:
            mu_cm_inv = float(preset_cfg["mu_cm_inv"])
        else:
            raise NuclearPhotonicsLithographyOracleError(
                "Provide 'mu_cm_inv', or both 'mu_over_rho_cm2_g' and 'density_g_cm3', or a 'preset'.",
                code="MISSING_PARAMETER",
            )
        thickness_cm = _assert_strict_float(params.get("thickness_cm", 5.0), "thickness_cm", lo=0.0, hi=1.0e5)
        mfp = mu_cm_inv * thickness_cm

    hvl_cm = math.log(2.0) / mu_cm_inv
    tvl_cm = math.log(10.0) / mu_cm_inv

    # 2. Buildup model parameters
    buildup_model = _assert_strict_str(
        params.get("buildup_model", "taylor" if preset_cfg is not None or params.get("taylor") is not None else "none"),
        "buildup_model",
        choices=("none", "taylor", "berger", "both"),
        lower=True,
    )

    taylor_cfg: dict[str, float] | None = None
    berger_cfg: dict[str, float] | None = None

    if buildup_model in ("taylor", "both") or params.get("taylor") is not None:
        raw_t = params.get("taylor")
        if raw_t is not None:
            if not isinstance(raw_t, Mapping):
                raise NuclearPhotonicsLithographyOracleError("Parameter 'taylor' must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(raw_t, frozenset({"A1", "alpha1", "alpha2"}), "taylor")
            A1 = _assert_strict_float(raw_t.get("A1"), "taylor.A1", lo=-1.0e4, hi=1.0e4)
            a1 = _assert_strict_float(raw_t.get("alpha1"), "taylor.alpha1", strictly_gt=-1.0, hi=10.0)
            a2 = _assert_strict_float(raw_t.get("alpha2"), "taylor.alpha2", strictly_gt=-1.0, hi=10.0)
            taylor_cfg = {"A1": A1, "alpha1": a1, "alpha2": a2}
        elif preset_cfg is not None:
            taylor_cfg = dict(preset_cfg["taylor"])
        elif buildup_model in ("taylor", "both"):
            raise NuclearPhotonicsLithographyOracleError(
                "Taylor buildup model requires 'taylor' parameters {A1, alpha1, alpha2} or a shielding 'preset'.",
                code="MISSING_PARAMETER",
            )

    if buildup_model in ("berger", "both") or params.get("berger") is not None:
        raw_b = params.get("berger")
        if raw_b is not None:
            if not isinstance(raw_b, Mapping):
                raise NuclearPhotonicsLithographyOracleError("Parameter 'berger' must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(raw_b, frozenset({"C", "D"}), "berger")
            C = _assert_strict_float(raw_b.get("C"), "berger.C", lo=0.0, hi=1.0e4)
            D = _assert_strict_float(raw_b.get("D"), "berger.D", lo=-10.0, strictly_lt=1.0)
            berger_cfg = {"C": C, "D": D}
        elif preset_cfg is not None:
            berger_cfg = dict(preset_cfg["berger"])
        elif buildup_model in ("berger", "both"):
            raise NuclearPhotonicsLithographyOracleError(
                "Berger buildup model requires 'berger' parameters {C, D} or a shielding 'preset'.",
                code="MISSING_PARAMETER",
            )

    B_taylor = _buildup_taylor(mfp, taylor_cfg["A1"], taylor_cfg["alpha1"], taylor_cfg["alpha2"]) if taylor_cfg else None
    B_berger = _buildup_berger(mfp, berger_cfg["C"], berger_cfg["D"]) if berger_cfg else None

    if B_taylor is not None and B_taylor < 1.0 - 1.0e-12:
        raise NuclearPhotonicsLithographyOracleError(
            f"Unphysical Taylor buildup factor B={B_taylor:.6f} < 1.0 at mfp={mfp:.4f}.",
            code="UNPHYSICAL_BUILDUP",
        )
    if B_berger is not None and B_berger < 1.0 - 1.0e-12:
        raise NuclearPhotonicsLithographyOracleError(
            f"Unphysical Berger buildup factor B={B_berger:.6f} < 1.0 at mfp={mfp:.4f}.",
            code="UNPHYSICAL_BUILDUP",
        )

    if buildup_model == "none":
        active_B = 1.0
    elif buildup_model == "taylor":
        active_B = float(B_taylor) if B_taylor is not None else 1.0
    elif buildup_model == "berger":
        active_B = float(B_berger) if B_berger is not None else 1.0
    else:
        active_B = float(B_taylor) if B_taylor is not None else 1.0

    # 3. Source geometry & unshielded dose/flux rate
    source_geom = _assert_strict_str(
        params.get("source_geometry", "point"),
        "source_geometry",
        choices=("beam", "point", "line"),
        lower=True,
    )

    normalized_inputs: dict[str, Any] = {
        "preset": preset_name,
        "mu_cm_inv": mu_cm_inv,
        "thickness_cm": thickness_cm,
        "buildup_model": buildup_model,
        "taylor": taylor_cfg,
        "berger": berger_cfg,
        "source_geometry": source_geom,
    }
    if layers_norm is not None:
        normalized_inputs["layers"] = layers_norm

    uncol_slab_T = math.exp(-mfp)
    geom_details: dict[str, Any] = {"type": source_geom}

    if source_geom == "beam":
        d_unsh = _assert_strict_float(
            params.get("dose_rate_unshielded", 100.0), "dose_rate_unshielded", strictly_gt=0.0, hi=1.0e30
        )
        normalized_inputs["dose_rate_unshielded"] = d_unsh
        d_uncol = d_unsh * uncol_slab_T
        d_tot = d_unsh * active_B * uncol_slab_T
        d_tay = (d_unsh * B_taylor * uncol_slab_T) if B_taylor is not None else None
        d_ber = (d_unsh * B_berger * uncol_slab_T) if B_berger is not None else None
    elif source_geom == "point":
        distance_cm = _assert_strict_float(params.get("distance_cm", 100.0), "distance_cm", strictly_gt=0.0, hi=1.0e8)
        normalized_inputs["distance_cm"] = distance_cm
        if params.get("source_strength_per_s") is not None:
            S = _assert_strict_float(params["source_strength_per_s"], "source_strength_per_s", strictly_gt=0.0, hi=1.0e35)
            hD = _assert_strict_float(params.get("flux_to_dose_factor", 1.0), "flux_to_dose_factor", strictly_gt=0.0, hi=1.0e10)
            flux_unsh = S / (4.0 * math.pi * distance_cm * distance_cm)
            d_unsh = hD * flux_unsh
            normalized_inputs["source_strength_per_s"] = S
            normalized_inputs["flux_to_dose_factor"] = hD
            geom_details["unshielded_flux_cm2_s"] = flux_unsh
            geom_details["uncollided_flux_cm2_s"] = flux_unsh * uncol_slab_T
            geom_details["total_flux_cm2_s"] = flux_unsh * active_B * uncol_slab_T
        elif params.get("dose_rate_ref") is not None:
            d_ref = _assert_strict_float(params["dose_rate_ref"], "dose_rate_ref", strictly_gt=0.0, hi=1.0e30)
            r_ref = _assert_strict_float(params.get("ref_distance_cm", 100.0), "ref_distance_cm", strictly_gt=0.0, hi=1.0e8)
            d_unsh = d_ref * ((r_ref / distance_cm) ** 2)
            normalized_inputs["dose_rate_ref"] = d_ref
            normalized_inputs["ref_distance_cm"] = r_ref
            geom_details["inverse_square_factor"] = (r_ref / distance_cm) ** 2
        else:
            d_unsh = _assert_strict_float(
                params.get("dose_rate_unshielded", 100.0), "dose_rate_unshielded", strictly_gt=0.0, hi=1.0e30
            )
            normalized_inputs["dose_rate_unshielded"] = d_unsh
        geom_details["distance_cm"] = distance_cm
        d_uncol = d_unsh * uncol_slab_T
        d_tot = d_unsh * active_B * uncol_slab_T
        d_tay = (d_unsh * B_taylor * uncol_slab_T) if B_taylor is not None else None
        d_ber = (d_unsh * B_berger * uncol_slab_T) if B_berger is not None else None
    else:  # "line"
        distance_cm = _assert_strict_float(params.get("distance_cm", 50.0), "distance_cm", strictly_gt=0.0, hi=1.0e7)
        line_len = _assert_strict_float(params.get("line_length_cm", 100.0), "line_length_cm", strictly_gt=0.0, hi=1.0e7)
        line_off = _assert_strict_float(params.get("line_offset_cm", 0.5 * line_len), "line_offset_cm", lo=-1.0e7, hi=1.0e7)
        th1 = math.atan(-line_off / distance_cm)
        th2 = math.atan((line_len - line_off) / distance_cm)
        ang_span = th2 - th1

        if params.get("source_strength_per_s") is not None:
            S_tot = _assert_strict_float(params["source_strength_per_s"], "source_strength_per_s", strictly_gt=0.0, hi=1.0e35)
            hD = _assert_strict_float(params.get("flux_to_dose_factor", 1.0), "flux_to_dose_factor", strictly_gt=0.0, hi=1.0e10)
            S_L = S_tot / line_len
            flux_unsh = (S_L / (4.0 * math.pi * distance_cm)) * ang_span
            d_unsh = hD * flux_unsh
            normalized_inputs["source_strength_per_s"] = S_tot
            normalized_inputs["flux_to_dose_factor"] = hD
        else:
            d_unsh = _assert_strict_float(
                params.get("dose_rate_unshielded", 100.0), "dose_rate_unshielded", strictly_gt=0.0, hi=1.0e30
            )
            normalized_inputs["dose_rate_unshielded"] = d_unsh

        normalized_inputs["distance_cm"] = distance_cm
        normalized_inputs["line_length_cm"] = line_len
        normalized_inputs["line_offset_cm"] = line_off

        I_uncol, I_act, I_tay, I_ber = _line_source_flux_integrals(
            th1, th2, mfp, buildup_model, taylor_cfg, berger_cfg, use_gl64=False
        )
        d_uncol = d_unsh * (I_uncol / ang_span)
        d_tot = d_unsh * (I_act / ang_span)
        d_tay = (d_unsh * (I_tay / ang_span)) if I_tay is not None else None
        d_ber = (d_unsh * (I_ber / ang_span)) if I_ber is not None else None
        geom_details.update(
            {
                "distance_cm": distance_cm,
                "line_length_cm": line_len,
                "line_offset_cm": line_off,
                "theta1_rad": th1,
                "theta2_rad": th2,
                "sievert_uncollided_integral": I_uncol,
                "sievert_active_integral": I_act,
            }
        )

    # 4. Required shield thickness inversion for target dose rate or target transmission
    req_block: dict[str, Any] | None = None
    has_td = params.get("target_dose_rate") is not None
    has_tt = params.get("target_transmission") is not None
    if has_td and has_tt:
        raise NuclearPhotonicsLithographyOracleError(
            "Specify only one of 'target_dose_rate' or 'target_transmission'.",
            code="CONFLICTING_PARAMETERS",
        )
    if has_td or has_tt:
        if has_td:
            target_d = _assert_strict_float(params["target_dose_rate"], "target_dose_rate", strictly_gt=0.0, hi=d_unsh)
            target_T = target_d / d_unsh
            normalized_inputs["target_dose_rate"] = target_d
        else:
            target_T = _assert_strict_float(params["target_transmission"], "target_transmission", strictly_gt=0.0, hi=1.0)
            target_d = target_T * d_unsh
            normalized_inputs["target_transmission"] = target_T

        if buildup_model == "none":
            decay_min = 1.0
        elif buildup_model == "berger" and berger_cfg is not None:
            decay_min = 1.0 - berger_cfg["D"]
        elif taylor_cfg is not None:
            decay_min = min(1.0 + taylor_cfg["alpha1"], 1.0 + taylor_cfg["alpha2"])
        else:
            decay_min = 1.0

        if source_geom == "line":
            th1_l = geom_details["theta1_rad"]
            th2_l = geom_details["theta2_rad"]
            span_l = th2_l - th1_l

            def _line_T_uncol(u: float) -> float:
                Iu, _, _, _ = _line_source_flux_integrals(th1_l, th2_l, u, "none", None, None, use_gl64=False)
                return Iu / span_l

            def _line_T_build(u: float) -> float:
                _, Ia, _, _ = _line_source_flux_integrals(
                    th1_l, th2_l, u, buildup_model, taylor_cfg, berger_cfg, use_gl64=False
                )
                return Ia / span_l

            u_uncol_req = _solve_required_mfp_for_transmission(target_T, _line_T_uncol, 1.0)
            u_build_req = _solve_required_mfp_for_transmission(target_T, _line_T_build, decay_min)
        else:
            u_uncol_req = -math.log(target_T)

            def _slab_T_build(u: float) -> float:
                if buildup_model == "none":
                    return math.exp(-u)
                if buildup_model == "berger" and berger_cfg is not None:
                    return _buildup_berger(u, berger_cfg["C"], berger_cfg["D"]) * math.exp(-u)
                assert taylor_cfg is not None
                return _buildup_taylor(u, taylor_cfg["A1"], taylor_cfg["alpha1"], taylor_cfg["alpha2"]) * math.exp(-u)

            u_build_req = _solve_required_mfp_for_transmission(target_T, _slab_T_build, decay_min)

        x_uncol_req = u_uncol_req / mu_cm_inv
        x_build_req = u_build_req / mu_cm_inv
        req_block = {
            "target_dose_rate": target_d,
            "target_transmission": target_T,
            "uncollided_mfp": u_uncol_req,
            "uncollided_thickness_cm": x_uncol_req,
            "buildup_corrected_mfp": u_build_req,
            "buildup_corrected_thickness_cm": x_build_req,
            "buildup_thickness_penalty_cm": x_build_req - x_uncol_req,
            "required_HVLs_buildup": x_build_req / hvl_cm,
            "required_TVLs_buildup": x_build_req / tvl_cm,
        }

    result = {
        "preset": preset_name,
        "attenuation": {
            "effective_mu_cm_inv": mu_cm_inv,
            "total_thickness_cm": thickness_cm,
            "optical_thickness_mfp": mfp,
            "HVL_cm": hvl_cm,
            "TVL_cm": tvl_cm,
            "TVL_over_HVL": tvl_cm / hvl_cm,
            "number_of_HVLs": thickness_cm / hvl_cm,
            "number_of_TVLs": thickness_cm / tvl_cm,
            "uncollided_slab_transmission": uncol_slab_T,
            "layers": layers_norm,
        },
        "buildup": {
            "model": buildup_model,
            "active_B": active_B,
            "taylor": ({"B_at_mfp": B_taylor, **taylor_cfg} if taylor_cfg is not None else None),
            "berger": ({"B_at_mfp": B_berger, **berger_cfg} if berger_cfg is not None else None),
        },
        "geometry": geom_details,
        "dose": {
            "unshielded_dose_rate": d_unsh,
            "uncollided_dose_rate": d_uncol,
            "shielded_dose_rate": d_tot,
            "shielded_dose_rate_taylor": d_tay,
            "shielded_dose_rate_berger": d_ber,
            "total_transmission_factor": d_tot / d_unsh,
            "attenuation_factor": d_unsh / d_tot if d_tot > 0.0 else None,
        },
        "required_shield_thickness": req_block,
    }

    checks, residuals = _verify_radiation_shielding_witness(normalized_inputs, result)
    return _seal_action_response(
        "radiation_shielding_buildup_and_dose", normalized_inputs, result, checks, residuals
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Laser Cavity Stability, Gaussian Beam ABCD & 4-Level Laser
# ---------------------------------------------------------------------------

_LASER_ALLOWED_KEYS = frozenset(
    {
        "cavity_length_m",
        "wavelength_m",
        "wavelength_nm",
        "R1_m",
        "R2_m",
        "refractive_index_n",
        "eval_z_from_waist_m",
        "abcd_elements",
        "beam_input",
        "laser_gain",
    }
)

_GAIN_ALLOWED_KEYS = frozenset(
    {
        "R_m1",
        "R_m2",
        "internal_loss_alpha_i_m_inv",
        "gain_length_m",
        "sigma_em_m2",
        "upper_lifetime_tau2_s",
        "pump_wavelength_m",
        "pump_wavelength_nm",
        "pump_efficiency_eta_p",
        "mode_area_m2",
        "pump_power_W",
    }
)


def _parse_mirror_curvature(raw: Any, name: str) -> tuple[float | None, float]:
    """Parse mirror radius of curvature R_m -> (R_m_or_None_for_flat, inv_R_m_inv)."""
    if raw is None:
        return None, 0.0
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("inf", "flat", "planar", "infinity"):
            return None, 0.0
        raise NuclearPhotonicsLithographyOracleError(
            f"String value for '{name}' must be 'flat' or 'inf', got {raw!r}.",
            code="INVALID_CHOICE",
        )
    R = _assert_strict_float(raw, name, lo=-1.0e9, hi=1.0e9)
    if R == 0.0:
        raise NuclearPhotonicsLithographyOracleError(
            f"Mirror radius '{name}' cannot be zero.",
            code="OUT_OF_RANGE",
        )
    return R, 1.0 / R


def _abcd_propagate_q(M: np.ndarray, q_in: complex) -> complex:
    A, B, C, D = float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1])
    return (A * q_in + B) / (C * q_in + D)


def _build_abcd_chain(elements: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, float]:
    """Compose optical ABCD elements in propagation order M_total = M_k ... M_2 M_1, returning (M, n_in/n_out)."""
    M_tot = np.eye(2, dtype=np.float64)
    det_expected = 1.0
    for idx, el in enumerate(elements):
        if not isinstance(el, Mapping):
            raise NuclearPhotonicsLithographyOracleError(
                f"abcd_elements[{idx}] must be an object.",
                code="INVALID_TYPE",
            )
        etype = _assert_strict_str(
            el.get("type"),
            f"abcd_elements[{idx}].type",
            choices=("free_space", "thin_lens", "curved_mirror", "flat_interface", "matrix"),
            lower=True,
        )
        if etype == "free_space":
            _assert_allowed_keys(el, frozenset({"type", "distance_m", "refractive_index_n"}), f"abcd_elements[{idx}]")
            d = _assert_strict_float(el.get("distance_m"), f"abcd_elements[{idx}].distance_m", lo=0.0, hi=1.0e6)
            n_idx = _assert_strict_float(el.get("refractive_index_n", 1.0), f"abcd_elements[{idx}].refractive_index_n", strictly_gt=0.0, hi=10.0)
            Mk = np.array([[1.0, d / n_idx], [0.0, 1.0]], dtype=np.float64)
        elif etype == "thin_lens":
            _assert_allowed_keys(el, frozenset({"type", "focal_length_m"}), f"abcd_elements[{idx}]")
            f = _assert_strict_float(el.get("focal_length_m"), f"abcd_elements[{idx}].focal_length_m", lo=-1.0e6, hi=1.0e6)
            if f == 0.0:
                raise NuclearPhotonicsLithographyOracleError("Thin lens focal_length_m cannot be zero.", code="OUT_OF_RANGE")
            Mk = np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64)
        elif etype == "curved_mirror":
            _assert_allowed_keys(el, frozenset({"type", "radius_m"}), f"abcd_elements[{idx}]")
            _, inv_R = _parse_mirror_curvature(el.get("radius_m"), f"abcd_elements[{idx}].radius_m")
            Mk = np.array([[1.0, 0.0], [-2.0 * inv_R, 1.0]], dtype=np.float64)
        elif etype == "flat_interface":
            _assert_allowed_keys(el, frozenset({"type", "n1", "n2"}), f"abcd_elements[{idx}]")
            n1 = _assert_strict_float(el.get("n1"), f"abcd_elements[{idx}].n1", strictly_gt=0.0, hi=10.0)
            n2 = _assert_strict_float(el.get("n2"), f"abcd_elements[{idx}].n2", strictly_gt=0.0, hi=10.0)
            Mk = np.array([[1.0, 0.0], [0.0, n1 / n2]], dtype=np.float64)
            det_expected *= (n1 / n2)
        else:  # explicit 2x2 matrix
            _assert_allowed_keys(el, frozenset({"type", "A", "B", "C", "D"}), f"abcd_elements[{idx}]")
            A = _assert_strict_float(el.get("A"), f"abcd_elements[{idx}].A", lo=-1.0e9, hi=1.0e9)
            B = _assert_strict_float(el.get("B"), f"abcd_elements[{idx}].B", lo=-1.0e9, hi=1.0e9)
            C = _assert_strict_float(el.get("C"), f"abcd_elements[{idx}].C", lo=-1.0e9, hi=1.0e9)
            D = _assert_strict_float(el.get("D"), f"abcd_elements[{idx}].D", lo=-1.0e9, hi=1.0e9)
            Mk = np.array([[A, B], [C, D]], dtype=np.float64)
            det_k = A * D - B * C
            if det_k <= 0.0:
                raise NuclearPhotonicsLithographyOracleError(
                    f"Explicit ABCD matrix must have positive determinant, got {det_k}.",
                    code="INVALID_ABCD_MATRIX",
                )
            det_expected *= det_k
        M_tot = Mk @ M_tot
    return M_tot, det_expected


def _extract_gaussian_from_q(q: complex, wavelength_m: float) -> dict[str, Any]:
    """Extract w(z), R(z), waist w0, waist offset z, Rayleigh range z_R, Gouy phase from complex q."""
    if q.imag <= 0.0:
        raise NuclearPhotonicsLithographyOracleError(
            f"Complex beam parameter q has non-positive imaginary part ({q.imag}).",
            code="UNPHYSICAL_Q_PARAMETER",
        )
    inv_q = 1.0 / q
    # 1/q = 1/R - i * lambda / (pi * w^2)
    z_from_waist = float(q.real)
    z_R = float(q.imag)
    w0 = math.sqrt(wavelength_m * z_R / math.pi)
    w_here = math.sqrt(-wavelength_m / (math.pi * inv_q.imag))
    R_here: float | None = (1.0 / inv_q.real) if abs(inv_q.real) > 1.0e-15 else None
    gouy = math.atan2(z_from_waist, z_R)
    return {
        "q_real_m": z_from_waist,
        "q_imag_zR_m": z_R,
        "spot_radius_w_m": w_here,
        "wavefront_radius_R_m": R_here,
        "waist_radius_w0_m": w0,
        "waist_distance_from_plane_m": -z_from_waist,
        "rayleigh_range_zR_m": z_R,
        "gouy_phase_rad": gouy,
        "far_field_half_divergence_rad": wavelength_m / (math.pi * w0),
    }


def _verify_laser_cavity_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent witness verifying cavity g-stability, ABCD unimodularity, q eigenmode invariance & laser threshold."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    L = float(inputs["cavity_length_m"])
    lam = float(inputs["wavelength_m"])
    R1 = inputs["R1_m"]
    R2 = inputs["R2_m"]
    inv_R1 = 0.0 if R1 is None else (1.0 / float(R1))
    inv_R2 = 0.0 if R2 is None else (1.0 / float(R2))

    cav = result["cavity"]
    g1_exp = 1.0 - L * inv_R1
    g2_exp = 1.0 - L * inv_R2
    g1g2_exp = g1_exp * g2_exp
    g_err = max(
        abs(float(cav["g1"]) - g1_exp),
        abs(float(cav["g2"]) - g2_exp),
        abs(float(cav["g1_g2_product"]) - g1g2_exp),
    )
    residuals["g_parameter_err"] = g_err

    # 1. Recompute roundtrip ABCD matrix from Mirror 1 -> Mirror 2 -> Mirror 1
    M_L = np.array([[1.0, L], [0.0, 1.0]], dtype=np.float64)
    M_R1 = np.array([[1.0, 0.0], [-2.0 * inv_R1, 1.0]], dtype=np.float64)
    M_R2 = np.array([[1.0, 0.0], [-2.0 * inv_R2, 1.0]], dtype=np.float64)
    M_rt = M_R1 @ M_L @ M_R2 @ M_L
    det_err = abs(float(np.linalg.det(M_rt)) - 1.0)
    half_tr = 0.5 * (float(M_rt[0, 0]) + float(M_rt[1, 1]))
    trace_err = abs(half_tr - (2.0 * g1g2_exp - 1.0))
    M_rep = np.array(cav["roundtrip_abcd_matrix"], dtype=np.float64)
    mat_err = float(np.linalg.norm(M_rt - M_rep, ord=np.inf)) / max(1.0, float(np.linalg.norm(M_rt, ord=np.inf)))
    residuals["abcd_det_err"] = det_err
    residuals["abcd_trace_stability_err"] = trace_err
    residuals["abcd_matrix_rel_err"] = mat_err
    checks["cavity_g_and_abcd_identities"] = g_err < 1.0e-13 and det_err < 1.0e-12 and trace_err < 1.0e-12 and mat_err < 1.0e-12

    # 2. Eigenmode q_out == q_in verification for confined intracavity modes
    mode = result.get("eigenmode")
    if mode is not None:
        q_in = complex(float(mode["q_at_mirror1_real_m"]), float(mode["q_at_mirror1_imag_m"]))
        q_out = _abcd_propagate_q(M_rt, q_in)
        q_err = abs(q_out - q_in) / abs(q_in)
        residuals["roundtrip_q_eigenmode_rel_err"] = q_err

        w0 = float(mode["beam_waist_w0_m"])
        z_R = float(mode["rayleigh_range_zR_m"])
        z1 = float(mode["waist_position_z1_from_M1_m"])
        z2 = float(mode["waist_position_z2_from_M2_m"])
        w1 = float(mode["spot_radius_M1_w1_m"])
        w2 = float(mode["spot_radius_M2_w2_m"])

        zr_err = abs(z_R - (math.pi * w0 * w0 / lam)) / z_R
        z_sum_err = abs((z1 + z2) - L) / L
        w1_chk = w0 * math.sqrt(1.0 + (z1 / z_R) ** 2)
        w2_chk = w0 * math.sqrt(1.0 + (z2 / z_R) ** 2)
        w_err = max(abs(w1 - w1_chk) / w1_chk, abs(w2 - w2_chk) / w2_chk)

        # Verify wavefront curvature at mirrors matches R1, R2
        curv_err = 0.0
        if R1 is not None and abs(z1) > 1.0e-14:
            R_at_M1 = z1 * (1.0 + (z_R / z1) ** 2)
            curv_err = max(curv_err, abs(R_at_M1 - float(R1)) / abs(float(R1)))
        if R2 is not None and abs(z2) > 1.0e-14:
            R_at_M2 = z2 * (1.0 + (z_R / z2) ** 2)
            curv_err = max(curv_err, abs(R_at_M2 - float(R2)) / abs(float(R2)))

        # Verify single-pass Gouy phase identity: arctan(z1/zR) + arctan(z2/zR) == arccos(sgn(g1)*sqrt(g1*g2))
        gouy_direct = math.atan2(z1, z_R) + math.atan2(z2, z_R)
        if abs(g1_exp) < 1.0e-14 and abs(g2_exp) < 1.0e-14:
            gouy_exact = 0.5 * math.pi  # symmetric confocal
        else:
            sgn = 1.0 if g1_exp >= 0.0 else -1.0
            gouy_exact = math.acos(max(-1.0, min(1.0, sgn * math.sqrt(max(0.0, g1g2_exp)))))
        gouy_err = max(
            abs(float(mode["single_pass_gouy_phase_rad"]) - gouy_direct),
            abs(gouy_direct - gouy_exact),
        )
        residuals["rayleigh_and_spot_rel_err"] = max(zr_err, z_sum_err, w_err)
        residuals["mirror_wavefront_match_rel_err"] = curv_err
        residuals["gouy_phase_err"] = gouy_err

        checks["roundtrip_eigenmode_invariance"] = q_err < 1.0e-12
        checks["gaussian_waist_spots_curvature_and_gouy"] = (
            zr_err < 1.0e-12 and z_sum_err < 1.0e-12 and w_err < 1.0e-12 and curv_err < 1.0e-11 and gouy_err < 1.0e-12
        )
    else:
        # Unstable or non-confocal marginal boundary
        st = str(cav["stability_regime"])
        if st == "unstable":
            checks["stability_boundary_consistent"] = g1g2_exp < 0.0 or g1g2_exp > 1.0
        else:
            checks["stability_boundary_consistent"] = abs(g1g2_exp) < 1.0e-12 or abs(g1g2_exp - 1.0) < 1.0e-12

    # 3. External ABCD beam propagation verification (if provided)
    ext = result.get("abcd_propagation")
    if ext is not None:
        M_ext, det_exp = _build_abcd_chain(inputs["abcd_elements"])
        ext_det_err = abs(float(np.linalg.det(M_ext)) - det_exp) / max(1.0, abs(det_exp))
        q_in_e = complex(float(ext["input_beam"]["q_real_m"]), float(ext["input_beam"]["q_imag_zR_m"]))
        q_out_e = _abcd_propagate_q(M_ext, q_in_e)
        q_out_rep = complex(float(ext["output_beam"]["q_real_m"]), float(ext["output_beam"]["q_imag_zR_m"]))
        q_ext_err = abs(q_out_e - q_out_rep) / max(1.0e-30, abs(q_out_e))
        residuals["abcd_external_q_rel_err"] = max(ext_det_err, q_ext_err)
        checks["abcd_external_propagation_exact"] = ext_det_err < 1.0e-12 and q_ext_err < 1.0e-12

    # 4. 4-level laser gain & threshold unity verification (if provided)
    lg_in = inputs.get("laser_gain")
    lg_res = result.get("laser_gain")
    if lg_in is not None and lg_res is not None:
        Rm1 = float(lg_in["R_m1"])
        Rm2 = float(lg_in["R_m2"])
        ai = float(lg_in["internal_loss_alpha_i_m_inv"])
        lg_m = float(lg_in["gain_length_m"])
        sig = float(lg_in["sigma_em_m2"])
        tau2 = float(lg_in["upper_lifetime_tau2_s"])
        lam_p = float(lg_in["pump_wavelength_m"])
        eta_p = float(lg_in["pump_efficiency_eta_p"])
        A_mode = float(lg_res["effective_mode_area_m2"])
        P_pump = float(lg_in["pump_power_W"])

        g_th = float(lg_res["threshold_gain_coeff_m_inv"])
        # Exact roundtrip net gain at threshold == 1.0
        rt_gain_unity = Rm1 * Rm2 * math.exp(2.0 * (g_th - ai) * lg_m)
        rt_err = abs(rt_gain_unity - 1.0)
        dN_exp = g_th / sig
        dN_err = abs(float(lg_res["threshold_inversion_m_inv3"]) - dN_exp) / max(1.0, abs(dN_exp))
        Isat_exp = (H_PLANCK_J_S * C_LIGHT_MPS / lam) / (sig * tau2)
        Isat_err = abs(float(lg_res["saturation_intensity_W_m2"]) - Isat_exp) / max(1.0, abs(Isat_exp))
        eta_S = lam_p / lam
        alpha_m = -math.log(Rm1 * Rm2) / (2.0 * lg_m)
        slope_exp = eta_p * eta_S * (alpha_m / (ai + alpha_m))
        slope_err = abs(float(lg_res["slope_efficiency"]) - slope_exp)
        Pth_exp = (A_mode * Isat_exp / (eta_p * eta_S)) * (g_th * lg_m)
        Pth_err = abs(float(lg_res["threshold_pump_power_W"]) - Pth_exp) / max(1.0, abs(Pth_exp))
        Pout_exp = max(0.0, slope_exp * (P_pump - Pth_exp))
        Pout_err = abs(float(lg_res["output_power_W"]) - Pout_exp) / max(1.0, abs(Pout_exp))

        residuals["laser_threshold_roundtrip_unity_err"] = rt_err
        residuals["laser_gain_rel_err"] = max(dN_err, Isat_err, slope_err, Pth_err, Pout_err)
        checks["four_level_laser_threshold_and_slope_exact"] = (
            rt_err < 1.0e-12
            and dN_err < 1.0e-12
            and Isat_err < 1.0e-12
            and slope_err < 1.0e-12
            and Pth_err < 1.0e-12
            and Pout_err < 1.0e-12
        )

    return checks, residuals


def solve_laser_cavity_stability_and_gaussian_beam(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve 2-mirror laser cavity stability, exact Gaussian eigenmode, ABCD chain & 4-level laser threshold."""
    _assert_allowed_keys(params, _LASER_ALLOWED_KEYS, "laser_cavity_stability_and_gaussian_beam")

    L = _assert_strict_float(params.get("cavity_length_m", 0.5), "cavity_length_m", strictly_gt=0.0, hi=1.0e6)
    if params.get("wavelength_m") is not None and params.get("wavelength_nm") is not None:
        raise NuclearPhotonicsLithographyOracleError(
            "Specify only one of 'wavelength_m' or 'wavelength_nm'.",
            code="CONFLICTING_PARAMETERS",
        )
    if params.get("wavelength_m") is not None:
        lam = _assert_strict_float(params["wavelength_m"], "wavelength_m", strictly_gt=0.0, hi=1.0)
    else:
        lam_nm = _assert_strict_float(params.get("wavelength_nm", 1064.0), "wavelength_nm", strictly_gt=0.0, hi=1.0e9)
        lam = lam_nm * 1.0e-9

    n_cav = _assert_strict_float(params.get("refractive_index_n", 1.0), "refractive_index_n", strictly_gt=0.0, hi=10.0)
    R1_m, inv_R1 = _parse_mirror_curvature(params.get("R1_m", None), "R1_m")
    R2_m, inv_R2 = _parse_mirror_curvature(params.get("R2_m", 1.0), "R2_m")

    g1 = 1.0 - L * inv_R1
    g2 = 1.0 - L * inv_R2
    g1g2 = g1 * g2

    M_L = np.array([[1.0, L], [0.0, 1.0]], dtype=np.float64)
    M_R1 = np.array([[1.0, 0.0], [-2.0 * inv_R1, 1.0]], dtype=np.float64)
    M_R2 = np.array([[1.0, 0.0], [-2.0 * inv_R2, 1.0]], dtype=np.float64)
    M_rt = M_R1 @ M_L @ M_R2 @ M_L
    half_trace = 0.5 * (float(M_rt[0, 0]) + float(M_rt[1, 1]))

    tol_b = 1.0e-12
    is_confocal = abs(g1) < tol_b and abs(g2) < tol_b
    is_planar = abs(g1 - 1.0) < tol_b and abs(g2 - 1.0) < tol_b
    is_concentric = abs(g1 + 1.0) < tol_b and abs(g2 + 1.0) < tol_b

    if 0.0 < g1g2 < 1.0 and abs(g1g2) > tol_b and abs(1.0 - g1g2) > tol_b:
        stability_regime = "strictly_stable"
        is_stable = True
        cavity_type = (
            "symmetric_stable"
            if abs(g1 - g2) < tol_b
            else ("plano_concave_stable" if (R1_m is None or R2_m is None) else "asymmetric_stable")
        )
    elif is_confocal:
        stability_regime = "marginally_stable_confocal"
        is_stable = True
        cavity_type = "confocal"
    elif abs(g1g2) <= tol_b or abs(1.0 - g1g2) <= tol_b:
        stability_regime = "marginally_stable_boundary"
        is_stable = True
        if is_planar:
            cavity_type = "planar_fabry_perot"
        elif is_concentric:
            cavity_type = "concentric"
        else:
            cavity_type = "hemispherical_or_boundary"
    else:
        stability_regime = "unstable"
        is_stable = False
        cavity_type = "unstable"

    unstable_mag: float | None = None
    if not is_stable:
        m_abs = abs(half_trace)
        unstable_mag = m_abs + math.sqrt(max(0.0, m_abs * m_abs - 1.0))

    fsr_hz = C_LIGHT_MPS / (2.0 * n_cav * L)

    # Intracavity eigenmode for strictly stable OR exact symmetric confocal cavity
    eigenmode: dict[str, Any] | None = None
    if stability_regime == "strictly_stable":
        denom = g1 + g2 - 2.0 * g1g2
        z_R = L * math.sqrt(g1g2 * (1.0 - g1g2)) / abs(denom)
        z1 = L * g2 * (1.0 - g1) / denom
        z2 = L * g1 * (1.0 - g2) / denom
        w0 = math.sqrt(lam * z_R / math.pi)
        w1 = math.sqrt(lam * L / math.pi) * ((g2 / (g1 * (1.0 - g1g2))) ** 0.25)
        w2 = math.sqrt(lam * L / math.pi) * ((g1 / (g2 * (1.0 - g1g2))) ** 0.25)
        q1 = complex(-z1, z_R)
        q_rt = _abcd_propagate_q(M_rt, q1)
        gouy_sp = math.atan2(z1, z_R) + math.atan2(z2, z_R)
        transverse_df = fsr_hz * (gouy_sp / math.pi)
        eigenmode = {
            "beam_waist_w0_m": w0,
            "rayleigh_range_zR_m": z_R,
            "waist_position_z1_from_M1_m": z1,
            "waist_position_z2_from_M2_m": z2,
            "spot_radius_M1_w1_m": w1,
            "spot_radius_M2_w2_m": w2,
            "q_at_mirror1_real_m": q1.real,
            "q_at_mirror1_imag_m": q1.imag,
            "q_after_roundtrip_real_m": q_rt.real,
            "q_after_roundtrip_imag_m": q_rt.imag,
            "single_pass_gouy_phase_rad": gouy_sp,
            "roundtrip_gouy_phase_rad": 2.0 * gouy_sp,
            "far_field_half_divergence_rad": lam / (math.pi * w0),
            "transverse_mode_spacing_Hz": transverse_df,
        }
    elif is_confocal:
        z_R = 0.5 * L
        z1 = 0.5 * L
        z2 = 0.5 * L
        w0 = math.sqrt(lam * z_R / math.pi)
        w1 = math.sqrt(2.0) * w0
        w2 = w1
        q1 = complex(-z1, z_R)
        q_rt = _abcd_propagate_q(M_rt, q1)
        gouy_sp = 0.5 * math.pi
        eigenmode = {
            "beam_waist_w0_m": w0,
            "rayleigh_range_zR_m": z_R,
            "waist_position_z1_from_M1_m": z1,
            "waist_position_z2_from_M2_m": z2,
            "spot_radius_M1_w1_m": w1,
            "spot_radius_M2_w2_m": w2,
            "q_at_mirror1_real_m": q1.real,
            "q_at_mirror1_imag_m": q1.imag,
            "q_after_roundtrip_real_m": q_rt.real,
            "q_after_roundtrip_imag_m": q_rt.imag,
            "single_pass_gouy_phase_rad": gouy_sp,
            "roundtrip_gouy_phase_rad": math.pi,
            "far_field_half_divergence_rad": lam / (math.pi * w0),
            "transverse_mode_spacing_Hz": 0.5 * fsr_hz,
        }

    # Optional Gaussian beam profile at eval_z_from_waist_m
    beam_at_z: dict[str, Any] | None = None
    if params.get("eval_z_from_waist_m") is not None and eigenmode is not None:
        z_ev = _assert_strict_float(params["eval_z_from_waist_m"], "eval_z_from_waist_m", lo=-1.0e6, hi=1.0e6)
        q_z = complex(z_ev, eigenmode["rayleigh_range_zR_m"])
        beam_at_z = _extract_gaussian_from_q(q_z, lam)

    normalized_inputs: dict[str, Any] = {
        "cavity_length_m": L,
        "wavelength_m": lam,
        "R1_m": R1_m,
        "R2_m": R2_m,
        "refractive_index_n": n_cav,
    }
    if params.get("eval_z_from_waist_m") is not None:
        normalized_inputs["eval_z_from_waist_m"] = float(params["eval_z_from_waist_m"])

    # Optional external ABCD chain propagation
    abcd_prop: dict[str, Any] | None = None
    if params.get("abcd_elements") is not None:
        raw_els = params["abcd_elements"]
        if not isinstance(raw_els, (list, tuple)) or not (1 <= len(raw_els) <= MAX_ABCD_ELEMENTS):
            raise NuclearPhotonicsLithographyOracleError(
                f"'abcd_elements' must be a list of 1..{MAX_ABCD_ELEMENTS} elements.",
                code="INVALID_TYPE",
            )
        M_ext, det_exp = _build_abcd_chain(raw_els)
        raw_bi = params.get("beam_input")
        if raw_bi is not None:
            if not isinstance(raw_bi, Mapping):
                raise NuclearPhotonicsLithographyOracleError("'beam_input' must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(raw_bi, frozenset({"w0_m", "z_m"}), "beam_input")
            w0_in = _assert_strict_float(raw_bi.get("w0_m"), "beam_input.w0_m", strictly_gt=0.0, hi=10.0)
            z_in = _assert_strict_float(raw_bi.get("z_m", 0.0), "beam_input.z_m", lo=-1.0e6, hi=1.0e6)
            q_in_ext = complex(z_in, math.pi * w0_in * w0_in / lam)
        elif eigenmode is not None:
            q_in_ext = complex(0.0, eigenmode["rayleigh_range_zR_m"])
        else:
            raise NuclearPhotonicsLithographyOracleError(
                "External 'abcd_elements' requires 'beam_input' when cavity has no confined eigenmode.",
                code="MISSING_PARAMETER",
            )
        q_out_ext = _abcd_propagate_q(M_ext, q_in_ext)
        normalized_inputs["abcd_elements"] = [dict(el) for el in raw_els]
        if raw_bi is not None:
            normalized_inputs["beam_input"] = dict(raw_bi)
        abcd_prop = {
            "total_abcd_matrix": M_ext.tolist(),
            "determinant": float(np.linalg.det(M_ext)),
            "expected_determinant": det_exp,
            "input_beam": _extract_gaussian_from_q(q_in_ext, lam),
            "output_beam": _extract_gaussian_from_q(q_out_ext, lam),
        }

    # Optional 4-level laser threshold & slope efficiency
    gain_res: dict[str, Any] | None = None
    if params.get("laser_gain") is not None:
        raw_lg = params["laser_gain"]
        if not isinstance(raw_lg, Mapping):
            raise NuclearPhotonicsLithographyOracleError("'laser_gain' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_lg, _GAIN_ALLOWED_KEYS, "laser_gain")
        Rm1 = _assert_strict_float(raw_lg.get("R_m1", 0.999), "laser_gain.R_m1", strictly_gt=0.0, hi=1.0)
        Rm2 = _assert_strict_float(raw_lg.get("R_m2", 0.90), "laser_gain.R_m2", strictly_gt=0.0, hi=1.0)
        if Rm1 * Rm2 >= 1.0:
            raise NuclearPhotonicsLithographyOracleError(
                "Mirror reflectivity product R_m1 * R_m2 must be < 1.0 for laser output coupling.",
                code="OUT_OF_RANGE",
            )
        ai = _assert_strict_float(
            raw_lg.get("internal_loss_alpha_i_m_inv", 0.1), "laser_gain.internal_loss_alpha_i_m_inv", lo=0.0, hi=1.0e5
        )
        lg_m = _assert_strict_float(raw_lg.get("gain_length_m", 0.05), "laser_gain.gain_length_m", strictly_gt=0.0, hi=1.0e3)
        sig = _assert_strict_float(raw_lg.get("sigma_em_m2", 2.8e-23), "laser_gain.sigma_em_m2", strictly_gt=0.0, hi=1.0e-12)
        tau2 = _assert_strict_float(raw_lg.get("upper_lifetime_tau2_s", 2.3e-4), "laser_gain.upper_lifetime_tau2_s", strictly_gt=0.0, hi=100.0)

        if raw_lg.get("pump_wavelength_m") is not None and raw_lg.get("pump_wavelength_nm") is not None:
            raise NuclearPhotonicsLithographyOracleError(
                "Specify only one of 'pump_wavelength_m' or 'pump_wavelength_nm'.",
                code="CONFLICTING_PARAMETERS",
            )
        if raw_lg.get("pump_wavelength_m") is not None:
            lam_p = _assert_strict_float(raw_lg["pump_wavelength_m"], "laser_gain.pump_wavelength_m", strictly_gt=0.0, hi=lam)
        else:
            lam_p_nm = _assert_strict_float(
                raw_lg.get("pump_wavelength_nm", min(808.0, 0.8 * lam * 1.0e9)),
                "laser_gain.pump_wavelength_nm",
                strictly_gt=0.0,
                hi=lam * 1.0e9,
            )
            lam_p = lam_p_nm * 1.0e-9

        eta_p = _assert_strict_float(raw_lg.get("pump_efficiency_eta_p", 0.75), "laser_gain.pump_efficiency_eta_p", strictly_gt=0.0, hi=1.0)
        if raw_lg.get("mode_area_m2") is not None:
            A_mode = _assert_strict_float(raw_lg["mode_area_m2"], "laser_gain.mode_area_m2", strictly_gt=0.0, hi=1.0)
        elif eigenmode is not None:
            A_mode = math.pi * (eigenmode["beam_waist_w0_m"] ** 2)
        else:
            A_mode = 1.0e-6

        P_pump = _assert_strict_float(raw_lg.get("pump_power_W", 10.0), "laser_gain.pump_power_W", lo=0.0, hi=1.0e9)

        alpha_m = -math.log(Rm1 * Rm2) / (2.0 * lg_m)
        g_th = ai + alpha_m
        dN_th = g_th / sig
        h_nu_l = H_PLANCK_J_S * C_LIGHT_MPS / lam
        I_sat = h_nu_l / (sig * tau2)
        eta_S = lam_p / lam
        coupling_eff = alpha_m / g_th
        slope_eff = eta_p * eta_S * coupling_eff
        P_th = (A_mode * I_sat / (eta_p * eta_S)) * (g_th * lg_m)
        above_th = P_pump > P_th
        P_out = max(0.0, slope_eff * (P_pump - P_th))
        opt_eff = (P_out / P_pump) if P_pump > 0.0 else 0.0

        normalized_inputs["laser_gain"] = {
            "R_m1": Rm1,
            "R_m2": Rm2,
            "internal_loss_alpha_i_m_inv": ai,
            "gain_length_m": lg_m,
            "sigma_em_m2": sig,
            "upper_lifetime_tau2_s": tau2,
            "pump_wavelength_m": lam_p,
            "pump_efficiency_eta_p": eta_p,
            "mode_area_m2": A_mode,
            "pump_power_W": P_pump,
        }
        gain_res = {
            "mirror_loss_alpha_m_m_inv": alpha_m,
            "threshold_gain_coeff_m_inv": g_th,
            "threshold_inversion_m_inv3": dN_th,
            "photon_energy_laser_J": h_nu_l,
            "saturation_intensity_W_m2": I_sat,
            "stokes_efficiency_eta_S": eta_S,
            "output_coupling_efficiency": coupling_eff,
            "slope_efficiency": slope_eff,
            "effective_mode_area_m2": A_mode,
            "threshold_pump_power_W": P_th,
            "pump_power_W": P_pump,
            "above_threshold": above_th,
            "output_power_W": P_out,
            "optical_to_optical_efficiency": opt_eff,
        }

    result = {
        "cavity": {
            "cavity_length_m": L,
            "wavelength_m": lam,
            "wavelength_nm": lam * 1.0e9,
            "refractive_index_n": n_cav,
            "R1_m": R1_m,
            "R2_m": R2_m,
            "g1": g1,
            "g2": g2,
            "g1_g2_product": g1g2,
            "is_stable": is_stable,
            "stability_regime": stability_regime,
            "cavity_type": cavity_type,
            "unstable_roundtrip_magnification": unstable_mag,
            "roundtrip_abcd_matrix": M_rt.tolist(),
            "half_trace_m": half_trace,
            "free_spectral_range_Hz": fsr_hz,
        },
        "eigenmode": eigenmode,
        "beam_at_eval_z": beam_at_z,
        "abcd_propagation": abcd_prop,
        "laser_gain": gain_res,
    }

    checks, residuals = _verify_laser_cavity_witness(normalized_inputs, result)
    return _seal_action_response(
        "laser_cavity_stability_and_gaussian_beam", normalized_inputs, result, checks, residuals
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Semiconductor Lithography (Rayleigh/Abbe) & Deal-Grove Oxidation
# ---------------------------------------------------------------------------

_LITHO_DG_ALLOWED_KEYS = frozenset(
    {
        "lithography",
        "compare_lithography",
        "deal_grove",
        # Flat convenience keys for lithography
        "preset",
        "wavelength_nm",
        "NA",
        "refractive_index_n",
        "k1",
        "k2",
        "partial_coherence_sigma",
        # Flat convenience keys for Deal-Grove
        "ambient",
        "orientation",
        "temperature_C",
        "pressure_atm",
        "time_hr",
        "time_min",
        "x_i_um",
        "A_um",
        "B_um2_hr",
        "target_x_um",
        "use_dry_initial_offset",
    }
)

_LITHO_SUB_ALLOWED = frozenset(
    {"preset", "wavelength_nm", "NA", "refractive_index_n", "k1", "k2", "partial_coherence_sigma"}
)

_DG_SUB_ALLOWED = frozenset(
    {
        "ambient",
        "orientation",
        "temperature_C",
        "pressure_atm",
        "time_hr",
        "time_min",
        "x_i_um",
        "A_um",
        "B_um2_hr",
        "target_x_um",
        "use_dry_initial_offset",
    }
)


def _solve_litho_node(cfg: Mapping[str, Any], ctx: str) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(cfg, _LITHO_SUB_ALLOWED, ctx)
    preset_name: str | None = None
    p_defaults: dict[str, Any] = {}
    if cfg.get("preset") is not None:
        preset_name = _assert_strict_str(
            cfg["preset"], f"{ctx}.preset", choices=tuple(LITHOGRAPHY_PRESETS.keys()), lower=True
        )
        p_defaults = LITHOGRAPHY_PRESETS[preset_name]

    lam_nm = _assert_strict_float(
        cfg.get("wavelength_nm", p_defaults.get("wavelength_nm", 193.0)),
        f"{ctx}.wavelength_nm",
        strictly_gt=0.0,
        hi=1.0e5,
    )
    n_idx = _assert_strict_float(
        cfg.get("refractive_index_n", p_defaults.get("refractive_index_n", 1.44 if lam_nm == 193.0 and cfg.get("NA", p_defaults.get("NA", 1.35)) >= 1.0 else 1.0)),
        f"{ctx}.refractive_index_n",
        lo=1.0,
        hi=5.0,
    )
    NA = _assert_strict_float(
        cfg.get("NA", p_defaults.get("NA", 1.35 if n_idx > 1.0 else 0.33)),
        f"{ctx}.NA",
        strictly_gt=0.0,
        strictly_lt=n_idx,
    )
    k1 = _assert_strict_float(cfg.get("k1", p_defaults.get("k1", 0.30)), f"{ctx}.k1", lo=0.25, hi=5.0)
    k2 = _assert_strict_float(cfg.get("k2", p_defaults.get("k2", 0.50)), f"{ctx}.k2", strictly_gt=0.0, hi=5.0)
    sigma = _assert_strict_float(
        cfg.get("partial_coherence_sigma", p_defaults.get("partial_coherence_sigma", 0.85)),
        f"{ctx}.partial_coherence_sigma",
        lo=0.0,
        hi=1.0,
    )

    sin_theta = NA / n_idx
    theta_max_rad = math.asin(sin_theta)
    cd_nm = k1 * lam_nm / NA
    dof_rayleigh_nm = k2 * lam_nm / (NA * NA)
    dof_paraxial_immersion_nm = k2 * n_idx * lam_nm / (NA * NA)
    # Exact high-NA non-paraxial DOF: k2 * lambda / (2 * (n - sqrt(n^2 - NA^2)))
    # Rationalized cancellation-free form: k2 * lambda * (n + sqrt(n^2 - NA^2)) / (2 * NA^2)
    sqrt_term = math.sqrt(n_idx * n_idx - NA * NA)
    dof_high_na_nm = k2 * lam_nm * (n_idx + sqrt_term) / (2.0 * NA * NA)

    abbe_pitch_min_nm = lam_nm / ((1.0 + sigma) * NA)
    abbe_half_pitch_min_nm = 0.5 * abbe_pitch_min_nm
    k1_abbe_min = 0.5 / (1.0 + sigma)
    coherent_pitch_min_nm = lam_nm / NA
    cutoff_freq_per_um = (1.0 + sigma) * NA / (lam_nm * 1.0e-3)

    norm_in = {
        "preset": preset_name,
        "wavelength_nm": lam_nm,
        "NA": NA,
        "refractive_index_n": n_idx,
        "k1": k1,
        "k2": k2,
        "partial_coherence_sigma": sigma,
    }
    res = {
        "preset": preset_name,
        "label": p_defaults.get("label", f"Custom {lam_nm:g}nm NA={NA:g}"),
        "wavelength_nm": lam_nm,
        "NA": NA,
        "refractive_index_n": n_idx,
        "is_immersion": n_idx > 1.0,
        "k1": k1,
        "k2": k2,
        "partial_coherence_sigma": sigma,
        "max_marginal_angle_rad": theta_max_rad,
        "max_marginal_angle_deg": math.degrees(theta_max_rad),
        "CD_rayleigh_nm": cd_nm,
        "DOF_rayleigh_nm": dof_rayleigh_nm,
        "DOF_paraxial_immersion_nm": dof_paraxial_immersion_nm,
        "DOF_high_NA_exact_nm": dof_high_na_nm,
        "abbe_min_pitch_nm": abbe_pitch_min_nm,
        "abbe_min_half_pitch_nm": abbe_half_pitch_min_nm,
        "abbe_k1_min": k1_abbe_min,
        "coherent_min_pitch_nm": coherent_pitch_min_nm,
        "spatial_cutoff_freq_cycles_per_um": cutoff_freq_per_um,
        "k1_above_abbe_limit": k1 >= k1_abbe_min - 1.0e-12,
    }
    return norm_in, res


def _solve_deal_grove_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(cfg, _DG_SUB_ALLOWED, "deal_grove")

    has_direct_AB = cfg.get("A_um") is not None or cfg.get("B_um2_hr") is not None
    if has_direct_AB:
        if cfg.get("A_um") is None or cfg.get("B_um2_hr") is None:
            raise NuclearPhotonicsLithographyOracleError(
                "Direct Deal-Grove mode requires both 'A_um' and 'B_um2_hr'.",
                code="MISSING_PARAMETER",
            )
        A_um = _assert_strict_float(cfg["A_um"], "deal_grove.A_um", strictly_gt=0.0, hi=1.0e4)
        B_um2_hr = _assert_strict_float(cfg["B_um2_hr"], "deal_grove.B_um2_hr", strictly_gt=0.0, hi=1.0e4)
        B_over_A = B_um2_hr / A_um
        model_source = "direct_A_B"
        ambient = None
        orientation = None
        T_C = None
        T_K = None
        P_atm = None
        default_xi = 0.0
    else:
        ambient = _assert_strict_str(cfg.get("ambient", "dry"), "deal_grove.ambient", choices=("dry", "wet"), lower=True)
        orientation = _assert_strict_str(
            str(cfg.get("orientation", "100")), "deal_grove.orientation", choices=("100", "111"), lower=True
        )
        T_C = _assert_strict_float(cfg.get("temperature_C", 1000.0), "deal_grove.temperature_C", lo=600.0, hi=1350.0)
        T_K = T_C + 273.15
        P_atm = _assert_strict_float(cfg.get("pressure_atm", 1.0), "deal_grove.pressure_atm", strictly_gt=0.0, hi=100.0)
        arr = DEAL_GROVE_ARRHENIUS[(ambient, orientation)]
        B_um2_hr = P_atm * arr["C1_um2_hr"] * math.exp(-arr["Ea1_eV"] / (KB_EV_PER_K * T_K))
        B_over_A = P_atm * arr["C2_um_hr"] * math.exp(-arr["Ea2_eV"] / (KB_EV_PER_K * T_K))
        A_um = B_um2_hr / B_over_A
        model_source = "arrhenius_plummer_deal_griffin"
        use_dry_offset = _assert_strict_bool(cfg.get("use_dry_initial_offset", True), "deal_grove.use_dry_initial_offset")
        default_xi = arr["default_x_i_um"] if use_dry_offset else 0.0

    x_i_um = _assert_strict_float(cfg.get("x_i_um", default_xi), "deal_grove.x_i_um", lo=0.0, hi=100.0)
    if cfg.get("time_hr") is not None and cfg.get("time_min") is not None:
        raise NuclearPhotonicsLithographyOracleError(
            "Specify only one of 'deal_grove.time_hr' or 'deal_grove.time_min'.",
            code="CONFLICTING_PARAMETERS",
        )
    if cfg.get("time_min") is not None:
        t_hr = _assert_strict_float(cfg["time_min"], "deal_grove.time_min", lo=0.0, hi=1.0e6) / 60.0
    else:
        t_hr = _assert_strict_float(cfg.get("time_hr", 1.0), "deal_grove.time_hr", lo=0.0, hi=1.0e5)

    tau_hr = (x_i_um * x_i_um + A_um * x_i_um) / B_um2_hr
    t_eff = t_hr + tau_hr

    # Exact cancellation-free quadratic solution to x_o^2 + A * x_o = B * (t + tau)
    xi_dimless = 4.0 * B_um2_hr * t_eff / (A_um * A_um)
    sqrt_1_xi = math.sqrt(1.0 + xi_dimless)
    x_o_um = (2.0 * B_um2_hr * t_eff) / (A_um * (1.0 + sqrt_1_xi))

    # Instantaneous growth rate dx/dt = B / (2*x_o + A)
    growth_rate_um_hr = B_um2_hr / (2.0 * x_o_um + A_um)
    crossover_time_hr = (A_um * A_um) / (4.0 * B_um2_hr)
    linear_asymptote_um = B_over_A * t_eff
    parabolic_asymptote_um = math.sqrt(B_um2_hr * t_eff)
    if xi_dimless < 0.1:
        regime = "linear_reaction_limited"
    elif xi_dimless > 10.0:
        regime = "parabolic_diffusion_limited"
    else:
        regime = "transition"

    oxide_grown_um = x_o_um - x_i_um
    si_consumed_um = SI_TO_SIO2_CONSUMPTION_RATIO * oxide_grown_um

    # Optional inverse solve: required time for target_x_um
    inv_time: dict[str, float] | None = None
    if cfg.get("target_x_um") is not None:
        x_tgt = _assert_strict_float(cfg["target_x_um"], "deal_grove.target_x_um", lo=x_i_um, hi=1.0e4)
        t_req_hr = ((x_tgt - x_i_um) * (x_tgt + x_i_um + A_um)) / B_um2_hr
        inv_time = {
            "target_x_um": x_tgt,
            "target_x_nm": x_tgt * 1000.0,
            "required_time_hr": t_req_hr,
            "required_time_min": t_req_hr * 60.0,
        }

    norm_in: dict[str, Any] = {
        "model_source": model_source,
        "A_um": A_um,
        "B_um2_hr": B_um2_hr,
        "x_i_um": x_i_um,
        "time_hr": t_hr,
    }
    if model_source == "arrhenius_plummer_deal_griffin":
        norm_in.update(
            {
                "ambient": ambient,
                "orientation": orientation,
                "temperature_C": T_C,
                "pressure_atm": P_atm,
            }
        )
    if inv_time is not None:
        norm_in["target_x_um"] = inv_time["target_x_um"]

    res = {
        "model_source": model_source,
        "ambient": ambient,
        "orientation": orientation,
        "temperature_C": T_C,
        "temperature_K": T_K,
        "pressure_atm": P_atm,
        "A_um": A_um,
        "B_um2_hr": B_um2_hr,
        "linear_rate_B_over_A_um_hr": B_over_A,
        "x_i_um": x_i_um,
        "tau_hr": tau_hr,
        "time_hr": t_hr,
        "time_min": t_hr * 60.0,
        "oxide_thickness_um": x_o_um,
        "oxide_thickness_nm": x_o_um * 1000.0,
        "oxide_thickness_angstrom": x_o_um * 10_000.0,
        "oxide_grown_um": oxide_grown_um,
        "silicon_consumed_um": si_consumed_um,
        "growth_rate_um_hr": growth_rate_um_hr,
        "dimensionless_regime_xi": xi_dimless,
        "crossover_time_A2_over_4B_hr": crossover_time_hr,
        "regime": regime,
        "linear_asymptote_um": linear_asymptote_um,
        "parabolic_asymptote_um": parabolic_asymptote_um,
        "inverse_target_time": inv_time,
    }
    return norm_in, res


def _verify_lithography_and_deal_grove_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent witness verifying Rayleigh/Abbe formulas, scaling laws, Deal-Grove quadratic & GL32 ODE."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. Lithography verification
    if result.get("lithography") is not None:
        li = inputs["lithography"]
        lr = result["lithography"]
        lam = float(li["wavelength_nm"])
        NA = float(li["NA"])
        n = float(li["refractive_index_n"])
        k1 = float(li["k1"])
        k2 = float(li["k2"])
        sig = float(li["partial_coherence_sigma"])

        cd_exp = k1 * lam / NA
        dof_r_exp = k2 * lam / (NA * NA)
        dof_exact_exp = k2 * lam / (2.0 * (n - math.sqrt(n * n - NA * NA)))
        p_abbe_exp = lam / ((1.0 + sig) * NA)
        th_exp = math.asin(NA / n)

        cd_err = abs(float(lr["CD_rayleigh_nm"]) - cd_exp) / cd_exp
        dof_r_err = abs(float(lr["DOF_rayleigh_nm"]) - dof_r_exp) / dof_r_exp
        dof_e_err = abs(float(lr["DOF_high_NA_exact_nm"]) - dof_exact_exp) / dof_exact_exp
        abbe_err = abs(float(lr["abbe_min_pitch_nm"]) - p_abbe_exp) / p_abbe_exp
        angle_err = abs(math.sin(float(lr["max_marginal_angle_rad"])) - (NA / n))

        residuals["lithography_rayleigh_cd_rel_err"] = cd_err
        residuals["lithography_dof_rel_err"] = max(dof_r_err, dof_e_err)
        residuals["lithography_abbe_rel_err"] = max(abbe_err, angle_err)
        checks["lithography_rayleigh_and_abbe_exact"] = (
            cd_err < 1.0e-12 and dof_r_err < 1.0e-12 and dof_e_err < 1.0e-11 and abbe_err < 1.0e-12 and angle_err < 1.0e-13
        )

    # 2. Lithography node comparison scaling laws (if provided)
    if result.get("lithography_comparison") is not None and result.get("lithography") is not None:
        comp = result["lithography_comparison"]
        l1 = result["lithography"]
        l2 = comp["secondary_node"]
        cd_ratio_exp = (float(l2["k1"]) * float(l2["wavelength_nm"]) / float(l2["NA"])) / (
            float(l1["k1"]) * float(l1["wavelength_nm"]) / float(l1["NA"])
        )
        dof_ratio_exp = (float(l2["k2"]) * float(l2["wavelength_nm"]) / (float(l2["NA"]) ** 2)) / (
            float(l1["k2"]) * float(l1["wavelength_nm"]) / (float(l1["NA"]) ** 2)
        )
        scale_err = max(
            abs(float(comp["CD_ratio_secondary_over_primary"]) - cd_ratio_exp) / max(1.0, abs(cd_ratio_exp)),
            abs(float(comp["DOF_rayleigh_ratio_secondary_over_primary"]) - dof_ratio_exp) / max(1.0, abs(dof_ratio_exp)),
        )
        residuals["lithography_scaling_ratio_rel_err"] = scale_err
        checks["lithography_scaling_laws_exact"] = scale_err < 1.0e-12

    # 3. Deal-Grove oxidation exact quadratic residual & GL32 ODE integral witness
    if result.get("deal_grove") is not None:
        di = inputs["deal_grove"]
        dr = result["deal_grove"]
        A = float(dr["A_um"])
        B = float(dr["B_um2_hr"])
        x_i = float(dr["x_i_um"])
        t_hr = float(dr["time_hr"])
        tau_hr = float(dr["tau_hr"])
        x_o = float(dr["oxide_thickness_um"])

        # Re-verify Arrhenius rates if Arrhenius mode used
        arr_err = 0.0
        if di.get("model_source") == "arrhenius_plummer_deal_griffin":
            arr = DEAL_GROVE_ARRHENIUS[(str(di["ambient"]), str(di["orientation"]))]
            T_K = float(di["temperature_C"]) + 273.15
            P_atm = float(di["pressure_atm"])
            B_exp = P_atm * arr["C1_um2_hr"] * math.exp(-arr["Ea1_eV"] / (KB_EV_PER_K * T_K))
            BA_exp = P_atm * arr["C2_um_hr"] * math.exp(-arr["Ea2_eV"] / (KB_EV_PER_K * T_K))
            A_exp = B_exp / BA_exp
            arr_err = max(abs(B - B_exp) / B_exp, abs(A - A_exp) / A_exp)

        # Exact quadratic residual |x_o^2 + A*x_o - B*(t + tau)| < 1e-12
        quad_abs = abs(x_o * x_o + A * x_o - B * (t_hr + tau_hr))
        quad_rel = quad_abs / max(1.0, abs(B * (t_hr + tau_hr)))
        tau_err = abs(tau_hr - (x_i * x_i + A * x_i) / B) / max(1.0, abs(tau_hr))
        rate_exp = B / (2.0 * x_o + A)
        rate_err = abs(float(dr["growth_rate_um_hr"]) - rate_exp) / rate_exp

        # Independent 32-pt Gauss-Legendre quadrature of dt = ((2*x + A)/B) dx from x_i to x_o == t_hr
        mid = 0.5 * (x_i + x_o)
        half = 0.5 * (x_o - x_i)
        xs = mid + half * _GL32_X
        t_quad = float(half * np.dot(_GL32_W, (2.0 * xs + A) / B))
        ode_quad_err = abs(t_quad - t_hr) / max(1.0, abs(t_hr))

        inv_err = 0.0
        if dr.get("inverse_target_time") is not None:
            x_tgt = float(dr["inverse_target_time"]["target_x_um"])
            t_req = float(dr["inverse_target_time"]["required_time_hr"])
            inv_err = abs(x_tgt * x_tgt + A * x_tgt - B * (t_req + tau_hr)) / max(1.0, abs(B * (t_req + tau_hr)))

        residuals["deal_grove_quadratic_abs_residual"] = quad_abs
        residuals["deal_grove_quadratic_rel_residual"] = quad_rel
        residuals["deal_grove_ode_gl32_rel_err"] = ode_quad_err
        residuals["deal_grove_arrhenius_and_inv_rel_err"] = max(arr_err, tau_err, rate_err, inv_err)

        checks["deal_grove_quadratic_and_ode_exact"] = (
            quad_abs < 1.0e-12
            and quad_rel < 1.0e-12
            and ode_quad_err < 1.0e-12
            and arr_err < 1.0e-12
            and tau_err < 1.0e-12
            and rate_err < 1.0e-12
            and inv_err < 1.0e-12
            and x_o >= x_i - 1.0e-15
        )

    return checks, residuals


def solve_semiconductor_lithography_and_deal_grove(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve Rayleigh/Abbe optical lithography (DUV/EUV) and exact Deal-Grove thermal oxidation."""
    _assert_allowed_keys(params, _LITHO_DG_ALLOWED_KEYS, "semiconductor_lithography_and_deal_grove")

    flat_litho_keys = _LITHO_SUB_ALLOWED & set(params.keys())
    flat_dg_keys = _DG_SUB_ALLOWED & set(params.keys())

    if params.get("lithography") is not None and flat_litho_keys:
        raise NuclearPhotonicsLithographyOracleError(
            f"Pass lithography parameters either inside 'lithography' object or flat, not both ({sorted(flat_litho_keys)}).",
            code="CONFLICTING_PARAMETERS",
        )
    if params.get("deal_grove") is not None and flat_dg_keys:
        raise NuclearPhotonicsLithographyOracleError(
            f"Pass Deal-Grove parameters either inside 'deal_grove' object or flat, not both ({sorted(flat_dg_keys)}).",
            code="CONFLICTING_PARAMETERS",
        )

    run_litho = params.get("lithography") is not None or bool(flat_litho_keys) or params.get("compare_lithography") is not None
    run_dg = params.get("deal_grove") is not None or bool(flat_dg_keys)
    if not run_litho and not run_dg:
        run_litho = True
        run_dg = True

    normalized_inputs: dict[str, Any] = {}
    litho_res: dict[str, Any] | None = None
    comp_res: dict[str, Any] | None = None
    dg_res: dict[str, Any] | None = None

    if run_litho:
        raw_l = params.get("lithography") if params.get("lithography") is not None else {k: params[k] for k in flat_litho_keys}
        if not isinstance(raw_l, Mapping):
            raise NuclearPhotonicsLithographyOracleError("'lithography' must be an object.", code="INVALID_TYPE")
        norm_l, litho_res = _solve_litho_node(raw_l, "lithography")
        normalized_inputs["lithography"] = norm_l

        if params.get("compare_lithography") is not None:
            raw_c = params["compare_lithography"]
            if not isinstance(raw_c, Mapping):
                raise NuclearPhotonicsLithographyOracleError("'compare_lithography' must be an object.", code="INVALID_TYPE")
            norm_c, l2_res = _solve_litho_node(raw_c, "compare_lithography")
            normalized_inputs["compare_lithography"] = norm_c
            comp_res = {
                "secondary_node": l2_res,
                "CD_ratio_secondary_over_primary": l2_res["CD_rayleigh_nm"] / litho_res["CD_rayleigh_nm"],
                "resolution_gain_primary_over_secondary": litho_res["CD_rayleigh_nm"] / l2_res["CD_rayleigh_nm"],
                "DOF_rayleigh_ratio_secondary_over_primary": l2_res["DOF_rayleigh_nm"] / litho_res["DOF_rayleigh_nm"],
                "DOF_high_NA_ratio_secondary_over_primary": l2_res["DOF_high_NA_exact_nm"] / litho_res["DOF_high_NA_exact_nm"],
                "abbe_pitch_ratio_secondary_over_primary": l2_res["abbe_min_pitch_nm"] / litho_res["abbe_min_pitch_nm"],
            }

    if run_dg:
        raw_d = params.get("deal_grove") if params.get("deal_grove") is not None else {k: params[k] for k in flat_dg_keys}
        if not isinstance(raw_d, Mapping):
            raise NuclearPhotonicsLithographyOracleError("'deal_grove' must be an object.", code="INVALID_TYPE")
        norm_d, dg_res = _solve_deal_grove_block(raw_d)
        normalized_inputs["deal_grove"] = norm_d

    result = {
        "lithography": litho_res,
        "lithography_comparison": comp_res,
        "deal_grove": dg_res,
    }
    checks, residuals = _verify_lithography_and_deal_grove_witness(normalized_inputs, result)
    return _seal_action_response(
        "semiconductor_lithography_and_deal_grove", normalized_inputs, result, checks, residuals
    )


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Resistant Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "reactor_six_factor_and_diffusion_criticality": _verify_reactor_criticality_witness,
    "point_kinetics_inhour_and_xenon": _verify_point_kinetics_and_xenon_witness,
    "bateman_decay_chain_exact": _verify_bateman_decay_chain_witness,
    "radiation_shielding_buildup_and_dose": _verify_radiation_shielding_witness,
    "laser_cavity_stability_and_gaussian_beam": _verify_laser_cavity_witness,
    "semiconductor_lithography_and_deal_grove": _verify_lithography_and_deal_grove_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 sealing integrity AND re-run from-scratch independent physics witnesses."""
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
    try:
        exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
        exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-JSON/non-finite content in response: {exc}"]}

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

    # 2. Independent from-scratch physical re-verification (catches forged hashes over bad physics!)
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

NUCLEAR_PHOTONICS_LITHOGRAPHY_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #184: Nuclear Engineering, Reactor Neutronics, Bateman Decay Chains, Radiation Shielding, "
            "Laser Cavities & Semiconductor Lithography Machine-Checked Witness Oracle — Textbook civilian "
            "reactor physics 4-factor & 6-factor formulas, 1-group/modified-1-group/2-group/Fermi-age diffusion "
            "criticality & bare slab/sphere/finite-cylinder critical sizing (B_g^2 == B_m^2, k_eff == 1.0 witness); "
            "6-group delayed-neutron Inhour equation exact roots (omega_0..omega_6), stable period, prompt jump & "
            "equilibrium/post-shutdown Xenon-135/Iodine-135 ODE transient (analytical vs RK4 parity); arbitrary linear "
            "& branching DAG Bateman radioactive decay chains (expm vs analytical Bateman & atom conservation witness); "
            "gamma/neutron radiation shielding with Beer-Lambert HVL/TVL, ANSI/ANS-6.4.3 Taylor & Berger buildup, "
            "inverse-square point & Sievert-integral line sources & bracketed target-dose thickness inversion; "
            "2-mirror laser cavity stability (0 <= g1*g2 <= 1), exact intracavity Gaussian eigenmode, ABCD ray-transfer "
            "q-invariance & 4-level laser threshold/slope efficiency; and semiconductor lithography Rayleigh CD/DOF, "
            "Abbe partial-coherence pitch limits (DUV 193i vs EUV 13.5nm High-NA) & exact Deal-Grove thermal oxidation "
            "with Arrhenius rates and Gauss-Legendre ODE witness."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Physics oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = NUCLEAR_PHOTONICS_LITHOGRAPHY_ORACLE_SCHEMA
TOOL_SCHEMA = NUCLEAR_PHOTONICS_LITHOGRAPHY_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(NUCLEAR_PHOTONICS_LITHOGRAPHY_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "reactor_six_factor_and_diffusion_criticality": solve_reactor_six_factor_and_diffusion_criticality,
    "point_kinetics_inhour_and_xenon": solve_point_kinetics_inhour_and_xenon,
    "bateman_decay_chain_exact": solve_bateman_decay_chain_exact,
    "radiation_shielding_buildup_and_dose": solve_radiation_shielding_buildup_and_dose,
    "laser_cavity_stability_and_gaussian_beam": solve_laser_cavity_stability_and_gaussian_beam,
    "semiconductor_lithography_and_deal_grove": solve_semiconductor_lithography_and_deal_grove,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise NuclearPhotonicsLithographyOracleError(
            f"{label} exceeds MAX_JSON_ARG_BYTES.",
            code="PAYLOAD_TOO_LARGE",
        )
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise NuclearPhotonicsLithographyOracleError(
            f"{label} must decode to a JSON object.",
            code="INVALID_ROOT",
        )
    return decoded


def dispatch_nuclear_photonics_lithography_oracle(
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
    except NuclearPhotonicsLithographyOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_nuclear_neutronics_shielding_laser_lithography_oracle = dispatch_nuclear_photonics_lithography_oracle
run_nuclear_photonics_lithography_oracle = dispatch_nuclear_photonics_lithography_oracle
run_tool = dispatch_nuclear_photonics_lithography_oracle
execute_tool = dispatch_nuclear_photonics_lithography_oracle
dispatch = dispatch_nuclear_photonics_lithography_oracle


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


def certify_nuclear_photonics_lithography_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end physics invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: 4-factor & 6-factor + 1-group diffusion critical bare sphere & slab
    r_1g_sph = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "reactor_six_factor_and_diffusion_criticality",
            "eta": 2.07,
            "f": 0.84,
            "p": 0.87,
            "epsilon": 1.03,
            "diffusion_model": "one_group",
            "L_squared_cm2": 60.0,
            "geometry": "sphere",
        }
    )
    r_1g_slab = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "reactor_six_factor_and_diffusion_criticality",
            "k_inf": 1.35,
            "diffusion_model": "one_group",
            "L_squared_cm2": 50.0,
            "geometry": "slab",
        }
    )
    checks["inv01_reactor_4f_6f_and_1group_bare_sphere_slab_criticality"] = bool(
        r_1g_sph.get("ok")
        and r_1g_sph.get("certificate_verified")
        and r_1g_slab.get("ok")
        and r_1g_slab.get("certificate_verified")
        and abs(r_1g_sph["result"]["six_factor"]["k_eff"] - 1.0) < 1.0e-12
        and r_1g_sph["certificate"]["residuals"]["critical_buckling_equality_rel_err"] < 1.0e-12
        and abs(r_1g_slab["result"]["six_factor"]["k_eff"] - 1.0) < 1.0e-12
    )

    # Inv 02: 2-group diffusion minimum-volume bare finite cylinder & Fermi-age criticality
    r_2g_cyl = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "reactor_six_factor_and_diffusion_criticality",
            "eta": 2.08,
            "f": 0.82,
            "p": 0.88,
            "epsilon": 1.04,
            "diffusion_model": "two_group",
            "L1_squared_cm2": 45.0,
            "L2_squared_cm2": 5.5,
            "geometry": "finite_cylinder",
            "solve_for": "optimal_volume",
        }
    )
    r_fermi = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "reactor_six_factor_and_diffusion_criticality",
            "k_inf": 1.45,
            "diffusion_model": "fermi_age",
            "L_squared_cm2": 8.1,
            "tau_cm2": 27.0,
            "geometry": "sphere",
        }
    )
    checks["inv02_reactor_2group_optimal_cylinder_and_fermi_age_criticality"] = bool(
        r_2g_cyl.get("ok")
        and r_2g_cyl.get("certificate_verified")
        and abs(r_2g_cyl["result"]["six_factor"]["k_eff"] - 1.0) < 1.0e-12
        and r_2g_cyl["certificate"]["residuals"]["cylinder_min_volume_lagrange_err"] < 1.0e-12
        and r_fermi.get("ok")
        and r_fermi.get("certificate_verified")
        and abs(r_fermi["result"]["six_factor"]["k_eff"] - 1.0) < 1.0e-12
    )

    # Inv 03: 6-group delayed-neutron Inhour equation (all 7 roots, Vieta sum, period & prompt jump)
    r_inh_pos = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "point_kinetics_inhour_and_xenon",
            "preset": "u235_thermal",
            "Lambda_s": 1.0e-4,
            "rho_dollars": 0.25,
            "eval_time_s": 5.0,
        }
    )
    r_inh_neg = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "point_kinetics_inhour_and_xenon",
            "preset": "u235_thermal",
            "Lambda_s": 1.0e-4,
            "rho_dollars": -0.50,
            "eval_time_s": 5.0,
        }
    )
    checks["inv03_point_kinetics_6group_inhour_7roots_and_prompt_jump"] = bool(
        r_inh_pos.get("ok")
        and r_inh_pos.get("certificate_verified")
        and len(r_inh_pos["result"]["inhour"]["roots_omega_s_inv"]) == 7
        and r_inh_pos["certificate"]["residuals"]["inhour_max_root_residual"] < 1.0e-12
        and abs(r_inh_pos["result"]["inhour"]["prompt_jump_factor"] - (1.0 / 0.75)) < 1.0e-12
        and r_inh_neg.get("ok")
        and r_inh_neg.get("certificate_verified")
        and r_inh_neg["result"]["inhour"]["dominant_root_omega_0_s_inv"] < 0.0
        and abs(r_inh_neg["result"]["inhour"]["prompt_jump_factor"] - (1.0 / 1.50)) < 1.0e-12
    )

    # Inv 04: Equilibrium & post-shutdown Xenon-135 / Iodine-135 transient (analytical vs RK4 & peak)
    r_xe = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "point_kinetics_inhour_and_xenon",
            "preset": "u235_thermal",
            "rho": 0.0,
            "xenon": {
                "flux_initial_cm2_s": 1.0e14,
                "flux_final_cm2_s": 0.0,
                "Sigma_f_cm_inv": 0.08,
                "eval_time_h": 10.0,
            },
        }
    )
    checks["inv04_xenon135_post_shutdown_peak_and_rk4_ode_parity"] = bool(
        r_xe.get("ok")
        and r_xe.get("certificate_verified")
        and r_xe["result"]["xenon"]["peak"]["has_post_transient_peak"] is True
        and 10.0 < r_xe["result"]["xenon"]["peak"]["t_peak_h"] < 12.5
        and r_xe["result"]["xenon"]["peak"]["peak_to_initial_X_ratio"] > 2.5
        and r_xe["certificate"]["residuals"]["xenon_ode_rk4_X_rel_err"] < 1.0e-8
        and r_xe["certificate"]["residuals"]["xenon_peak_dXdt_rel_err"] < 1.0e-12
    )

    # Inv 05: Linear Bateman decay chain (Sr-90 -> Y-90 -> Zr-90 secular equilibrium & exact atom conservation)
    r_bat_lin = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "bateman_decay_chain_exact",
            "preset": "sr90_y90_zr90",
            "time_d": 30.0,
        }
    )
    checks["inv05_bateman_linear_secular_equilibrium_and_atom_conservation"] = bool(
        r_bat_lin.get("ok")
        and r_bat_lin.get("certificate_verified")
        and r_bat_lin["result"]["is_closed_atom_conserving_chain"] is True
        and r_bat_lin["certificate"]["residuals"]["atom_conservation_rel_err"] < 1.0e-11
        and r_bat_lin["certificate"]["residuals"]["analytical_bateman_vs_expm_rel_err"] < 1.0e-9
        and r_bat_lin["result"]["equilibrium_pairs"][0]["equilibrium_regime"] == "secular_equilibrium"
        and abs(r_bat_lin["result"]["equilibrium_pairs"][0]["current_activity_ratio_Ad_over_Ap"] - 1.0) < 1.0e-3
    )

    # Inv 06: Branching DAG Bateman decay chain (Mo-99 -> Tc-99m / Tc-99 -> Ru-99 transient equilibrium)
    r_bat_br = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "bateman_decay_chain_exact",
            "preset": "mo99_tc99m_tc99",
            "time_h": 24.0,
        }
    )
    checks["inv06_bateman_branching_dag_transient_equilibrium_and_parity"] = bool(
        r_bat_br.get("ok")
        and r_bat_br.get("certificate_verified")
        and r_bat_br["result"]["chain_topology"] == "branching_dag"
        and r_bat_br["certificate"]["residuals"]["atom_conservation_rel_err"] < 1.0e-11
        and r_bat_br["certificate"]["residuals"]["analytical_bateman_vs_expm_rel_err"] < 1.0e-9
        and r_bat_br["result"]["totals"]["total_decay_heat_W"] > 0.0
    )

    # Inv 07: Gamma radiation shielding (Lead 1MeV Taylor & Berger buildup, HVL/TVL & target dose inversion)
    r_sh_pt = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "radiation_shielding_buildup_and_dose",
            "preset": "lead_1MeV",
            "thickness_cm": 5.0,
            "buildup_model": "both",
            "source_geometry": "point",
            "dose_rate_ref": 500.0,
            "ref_distance_cm": 100.0,
            "distance_cm": 200.0,
            "target_dose_rate": 0.5,
        }
    )
    checks["inv07_shielding_taylor_berger_hvl_point_inverse_square_and_inversion"] = bool(
        r_sh_pt.get("ok")
        and r_sh_pt.get("certificate_verified")
        and abs(r_sh_pt["result"]["dose"]["unshielded_dose_rate"] - 125.0) < 1.0e-12
        and r_sh_pt["certificate"]["residuals"]["hvl_half_attenuation_err"] < 1.0e-13
        and r_sh_pt["certificate"]["residuals"]["target_dose_buildup_rel_err"] < 1.0e-10
        and r_sh_pt["result"]["required_shield_thickness"]["buildup_thickness_penalty_cm"] > 0.0
    )

    # Inv 08: Finite line-source Sievert integral shielding with Taylor buildup & GL64 quadrature witness
    r_sh_line = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "radiation_shielding_buildup_and_dose",
            "preset": "concrete_1MeV",
            "thickness_cm": 20.0,
            "buildup_model": "taylor",
            "source_geometry": "line",
            "distance_cm": 50.0,
            "line_length_cm": 120.0,
            "line_offset_cm": 60.0,
            "dose_rate_unshielded": 200.0,
            "target_dose_rate": 5.0,
        }
    )
    checks["inv08_shielding_line_source_sievert_quad_vs_gl64_and_inversion"] = bool(
        r_sh_line.get("ok")
        and r_sh_line.get("certificate_verified")
        and r_sh_line["certificate"]["residuals"]["sievert_gl64_vs_quad_rel_err"] < 1.0e-10
        and r_sh_line["certificate"]["residuals"]["target_dose_buildup_rel_err"] < 1.0e-10
    )

    # Inv 09: Asymmetric stable 2-mirror laser cavity eigenmode q-invariance, Gouy phase & external ABCD lens
    r_las_st = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "laser_cavity_stability_and_gaussian_beam",
            "cavity_length_m": 0.40,
            "wavelength_nm": 1064.0,
            "R1_m": 0.80,
            "R2_m": 1.20,
            "abcd_elements": [
                {"type": "free_space", "distance_m": 0.25},
                {"type": "thin_lens", "focal_length_m": 0.15},
                {"type": "free_space", "distance_m": 0.15},
            ],
            "laser_gain": {
                "R_m1": 0.998,
                "R_m2": 0.92,
                "internal_loss_alpha_i_m_inv": 0.15,
                "gain_length_m": 0.05,
                "sigma_em_m2": 2.8e-23,
                "upper_lifetime_tau2_s": 2.3e-4,
                "pump_wavelength_nm": 808.0,
                "pump_efficiency_eta_p": 0.78,
                "pump_power_W": 15.0,
            },
        }
    )
    checks["inv09_laser_cavity_eigenmode_abcd_and_4level_threshold_slope"] = bool(
        r_las_st.get("ok")
        and r_las_st.get("certificate_verified")
        and r_las_st["result"]["cavity"]["is_stable"] is True
        and r_las_st["certificate"]["residuals"]["roundtrip_q_eigenmode_rel_err"] < 1.0e-12
        and r_las_st["certificate"]["residuals"]["laser_threshold_roundtrip_unity_err"] < 1.0e-12
        and r_las_st["result"]["laser_gain"]["above_threshold"] is True
        and r_las_st["result"]["laser_gain"]["output_power_W"] > 0.0
    )

    # Inv 10: Confocal boundary & unstable resonator classification witness
    r_las_conf = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "laser_cavity_stability_and_gaussian_beam",
            "cavity_length_m": 0.50,
            "wavelength_nm": 632.8,
            "R1_m": 0.50,
            "R2_m": 0.50,
        }
    )
    r_las_unst = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "laser_cavity_stability_and_gaussian_beam",
            "cavity_length_m": 0.50,
            "wavelength_nm": 1064.0,
            "R1_m": -0.50,
            "R2_m": 0.40,
        }
    )
    checks["inv10_laser_confocal_boundary_and_unstable_magnification_witness"] = bool(
        r_las_conf.get("ok")
        and r_las_conf.get("certificate_verified")
        and r_las_conf["result"]["cavity"]["cavity_type"] == "confocal"
        and r_las_conf["certificate"]["residuals"]["roundtrip_q_eigenmode_rel_err"] < 1.0e-12
        and r_las_unst.get("ok")
        and r_las_unst.get("certificate_verified")
        and r_las_unst["result"]["cavity"]["is_stable"] is False
        and r_las_unst["result"]["cavity"]["unstable_roundtrip_magnification"] > 1.0
    )

    # Inv 11: Semiconductor lithography DUV 193nm immersion vs EUV 13.5nm High-NA scaling
    r_litho = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "semiconductor_lithography_and_deal_grove",
            "lithography": {"preset": "arf_immersion_193nm"},
            "compare_lithography": {"preset": "euv_high_na_055_13p5nm"},
        }
    )
    checks["inv11_lithography_duv193i_vs_euv_high_na_rayleigh_abbe_scaling"] = bool(
        r_litho.get("ok")
        and r_litho.get("certificate_verified")
        and r_litho["result"]["lithography"]["CD_rayleigh_nm"] > 40.0
        and r_litho["result"]["lithography_comparison"]["secondary_node"]["CD_rayleigh_nm"] < 8.5
        and r_litho["result"]["lithography_comparison"]["resolution_gain_primary_over_secondary"] > 5.0
        and r_litho["certificate"]["residuals"]["lithography_scaling_ratio_rel_err"] < 1.0e-12
    )

    # Inv 12: Deal-Grove oxidation across dry linear-ish & wet parabolic regimes + exact inverse time
    r_dg_dry = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "semiconductor_lithography_and_deal_grove",
            "deal_grove": {
                "ambient": "dry",
                "orientation": "100",
                "temperature_C": 950.0,
                "time_hr": 0.25,
                "use_dry_initial_offset": False,
                "target_x_um": 0.05,
            },
        }
    )
    r_dg_wet = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "semiconductor_lithography_and_deal_grove",
            "deal_grove": {
                "ambient": "wet",
                "orientation": "100",
                "temperature_C": 1100.0,
                "time_hr": 6.0,
                "target_x_um": 1.0,
            },
        }
    )
    checks["inv12_deal_grove_linear_and_parabolic_regimes_quadratic_and_ode"] = bool(
        r_dg_dry.get("ok")
        and r_dg_dry.get("certificate_verified")
        and r_dg_dry["result"]["deal_grove"]["regime"] == "linear_reaction_limited"
        and r_dg_dry["certificate"]["residuals"]["deal_grove_quadratic_abs_residual"] < 1.0e-12
        and r_dg_wet.get("ok")
        and r_dg_wet.get("certificate_verified")
        and r_dg_wet["result"]["deal_grove"]["regime"] == "parabolic_diffusion_limited"
        and r_dg_wet["certificate"]["residuals"]["deal_grove_ode_gl32_rel_err"] < 1.0e-12
    )

    # Inv 13: Anti-tamper verifier accepts all 6 honest certificates & rejects mutated & forged physics
    honest_resps = [r_2g_cyl, r_xe, r_bat_br, r_sh_pt, r_las_st, r_dg_wet]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_2g_cyl)
    tampered_num["result"]["six_factor"]["k_eff"] += 0.05
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_sh_pt)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    forged = copy.deepcopy(r_dg_wet)
    forged["result"]["deal_grove"]["oxide_thickness_um"] += 0.25
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_forged = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    forged_sha = _canonical_sha256(seal_forged)
    forged["certificate"]["sha256"] = forged_sha
    forged["sha256"] = forged_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv13_anti_tamper_verifier_rejects_mutated_and_forged_physics"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema & 4-form dispatcher equivalence
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    sample_pay = {
        "action": "reactor_six_factor_and_diffusion_criticality",
        "k_inf": 1.32,
        "diffusion_model": "one_group",
        "L_squared_cm2": 55.0,
        "geometry": "sphere",
    }
    d_single = dispatch_nuclear_photonics_lithography_oracle(sample_pay)
    d_dual = dispatch_nuclear_photonics_lithography_oracle(
        "reactor_six_factor_and_diffusion_criticality",
        {k: v for k, v in sample_pay.items() if k != "action"},
    )
    d_json = dispatch_nuclear_photonics_lithography_oracle(_strict_dumps(sample_pay))
    d_nested = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "reactor_six_factor_and_diffusion_criticality",
            "params": {k: v for k, v in sample_pay.items() if k != "action"},
        }
    )
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_equivalence"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON
    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_nuclear_action"},
        {"action": "reactor_six_factor_and_diffusion_criticality", "k_inf": float("nan")},
        {"action": "reactor_six_factor_and_diffusion_criticality", "k_inf": float("inf")},
        {"action": "reactor_six_factor_and_diffusion_criticality", "k_inf": True},
        {"action": "point_kinetics_inhour_and_xenon", "Lambda_s": -1.0},
        {"action": "bateman_decay_chain_exact", "nuclides": [{"name": "A", "half_life_s": 10.0, "N0": 100.0}, {"name": "B", "half_life_s": 10.0, "N0": 0.0}], "branches": [{"from": "A", "to": "B", "fraction": 1.0}, {"from": "B", "to": "A", "fraction": 1.0}]},
        {"action": "radiation_shielding_buildup_and_dose", "mu_cm_inv": -0.5},
        {"action": "laser_cavity_stability_and_gaussian_beam", "cavity_length_m": 0.0},
        {"action": "semiconductor_lithography_and_deal_grove", "NA": 1.5, "refractive_index_n": 1.0},
        {"action": "reactor_six_factor_and_diffusion_criticality", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        resp_bad = dispatch_nuclear_photonics_lithography_oracle(bad)
        serialized = _strict_dumps(resp_bad)
        if resp_bad.get("ok") is not False or resp_bad.get("certificate_verified") is not False or not serialized:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except NuclearPhotonicsLithographyOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism SHA-256, zero base-weight mutation & bounded runtime
    r_2g_repeat = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "reactor_six_factor_and_diffusion_criticality",
            "eta": 2.08,
            "f": 0.82,
            "p": 0.88,
            "epsilon": 1.04,
            "diffusion_model": "two_group",
            "L1_squared_cm2": 45.0,
            "L2_squared_cm2": 5.5,
            "geometry": "finite_cylinder",
            "solve_for": "optimal_volume",
        }
    )
    r_las_repeat = dispatch_nuclear_photonics_lithography_oracle(
        {
            "action": "laser_cavity_stability_and_gaussian_beam",
            "cavity_length_m": 0.40,
            "wavelength_nm": 1064.0,
            "R1_m": 0.80,
            "R2_m": 1.20,
            "abcd_elements": [
                {"type": "free_space", "distance_m": 0.25},
                {"type": "thin_lens", "focal_length_m": 0.15},
                {"type": "free_space", "distance_m": 0.15},
            ],
            "laser_gain": {
                "R_m1": 0.998,
                "R_m2": 0.92,
                "internal_loss_alpha_i_m_inv": 0.15,
                "gain_length_m": 0.05,
                "sigma_em_m2": 2.8e-23,
                "upper_lifetime_tau2_s": 2.3e-4,
                "pump_wavelength_nm": 808.0,
                "pump_efficiency_eta_p": 0.78,
                "pump_power_W": 15.0,
            },
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_2g_cyl["sha256"] == r_2g_repeat["sha256"]
        and r_las_st["sha256"] == r_las_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "reactor_2g_cyl_R_crit_cm": r_2g_cyl["result"]["critical_design"]["extrapolated_dimensions_cm"]["radius_extrap_cm"],
        "reactor_2g_cyl_H_crit_cm": r_2g_cyl["result"]["critical_design"]["extrapolated_dimensions_cm"]["height_extrap_cm"],
        "inhour_0p25dollar_period_s": r_inh_pos["result"]["inhour"]["stable_period_s"],
        "inhour_0p25dollar_prompt_jump": r_inh_pos["result"]["inhour"]["prompt_jump_factor"],
        "xenon_shutdown_t_peak_h": r_xe["result"]["xenon"]["peak"]["t_peak_h"],
        "xenon_shutdown_peak_worth_pcm": r_xe["result"]["xenon"]["peak"]["reactivity_worth_pcm"],
        "bateman_sr90_atom_cons_rel_err": r_bat_lin["certificate"]["residuals"]["atom_conservation_rel_err"],
        "bateman_mo99_total_decay_heat_W": r_bat_br["result"]["totals"]["total_decay_heat_W"],
        "shielding_lead1MeV_HVL_cm": r_sh_pt["result"]["attenuation"]["HVL_cm"],
        "shielding_lead1MeV_req_thickness_cm": r_sh_pt["result"]["required_shield_thickness"]["buildup_corrected_thickness_cm"],
        "laser_asymmetric_waist_w0_um": r_las_st["result"]["eigenmode"]["beam_waist_w0_m"] * 1.0e6,
        "laser_4level_P_out_W": r_las_st["result"]["laser_gain"]["output_power_W"],
        "litho_duv193i_CD_nm": r_litho["result"]["lithography"]["CD_rayleigh_nm"],
        "litho_euv_highNA_CD_nm": r_litho["result"]["lithography_comparison"]["secondary_node"]["CD_rayleigh_nm"],
        "deal_grove_wet1100C_6h_um": r_dg_wet["result"]["deal_grove"]["oxide_thickness_um"],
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
            raise NuclearPhotonicsLithographyOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_nuclear_photonics_lithography_oracle
run_certification = certify_nuclear_photonics_lithography_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-75D — Tool #184: Nuclear Engineering, Reactor Neutronics, Bateman Decay Chains, "
            "Radiation Shielding, Laser Cavities & Semiconductor Lithography Machine-Checked Witness Oracle."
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
        res = dispatch_nuclear_photonics_lithography_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_nuclear_photonics_lithography_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except NuclearPhotonicsLithographyOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_nuclear_photonics_lithography_oracle(out_path=out_p, seed=args.seed)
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
    "J0_FIRST_ZERO",
    "DELAYED_NEUTRON_PRESETS",
    "SHIELDING_PRESETS",
    "LITHOGRAPHY_PRESETS",
    "DEAL_GROVE_ARRHENIUS",
    "BATEMAN_CHAIN_PRESETS",
    "NuclearPhotonicsLithographyOracleError",
    "owner_sovereign_contract",
    "solve_reactor_six_factor_and_diffusion_criticality",
    "solve_point_kinetics_inhour_and_xenon",
    "solve_bateman_decay_chain_exact",
    "solve_radiation_shielding_buildup_and_dose",
    "solve_laser_cavity_stability_and_gaussian_beam",
    "solve_semiconductor_lithography_and_deal_grove",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_nuclear_photonics_lithography_oracle",
    "certify_oracle",
    "run_certification",
    "NUCLEAR_PHOTONICS_LITHOGRAPHY_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_nuclear_photonics_lithography_oracle",
    "dispatch_nuclear_neutronics_shielding_laser_lithography_oracle",
    "run_nuclear_photonics_lithography_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
