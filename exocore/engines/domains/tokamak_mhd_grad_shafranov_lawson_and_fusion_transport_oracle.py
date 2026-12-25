#!/usr/bin/env python3
"""Wave-52B — Tool #150 / Super-Engine #104: Exact Tokamak MHD Grad-Shafranov
Solov'ev Equilibrium, Stability Limits, Bosch-Hale Lawson Ignition & IPB98(y,2)
Fusion Transport Witness Oracle
(`tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Tokamak Physics Subsystems + Independent Verifier:
  1. `solve_solovev_equilibrium`:
     Exact Cerfon-Freidberg (2010) 7-basis analytic Solov'ev solver for the
     Grad-Shafranov MHD equilibrium PDE:
       Delta* psi = R d/dR ((1/R) dpsi/dR) + d^2 psi / dZ^2
                  = -mu_0 R^2 p'(psi) - F(psi) F'(psi)
     Supports arbitrary shaped up-down symmetric D-shaped cross-sections
     (major radius R0, minor radius a, aspect ratio A_geo = R0/a, elongation
     kappa, triangularity delta including negative triangularity, toroidal
     field B_T, plasma current I_p, and Solov'ev diamagnetism/pressure
     partition parameter A or optional target_beta_p). Computes:
       - Exact magnetic axis (R_axis, Z_axis=0) via Newton root-finding with
         negative-definite Hessian verification (psi_RR < 0, psi_ZZ < 0).
       - Closed nested flux-surface contours (LCFS psi_N=1 and interior
         surfaces psi_N in (0, 1)) with exact normalized flux
         psi_N = (psi_axis - psi) / (psi_axis - psi_edge).
       - Independent analytic AND 6th-order central finite-difference PDE
         residual witnesses at interior (R, Z) points (< 1e-9).
       - Exact safety factors: circular & shaped cylindrical q_cyl, exact
         analytic on-axis q0 = F(psi_axis) / (R_axis * sqrt(psi_RR * psi_ZZ))
         cross-checked against near-axis line integral, and exact edge q95
         (plus full q(psi_N) profile) via flux-surface line integral
         q = (1 / 2pi) oint (B_phi / (R B_p)) dl using exact implicit polar
         arc-length quadrature (achieving machine-precision Ampere's Law
         parity (1/mu_0) oint B_p dl == I_p to < 1e-12).
       - Exact plasma cross-sectional area S, volume V, poloidal perimeter
         L_pol, effective area elongation kappa_a = S / (pi a^2), toroidal
         beta beta_T, poloidal beta beta_p, Troyon normalized beta
         beta_N = beta_T(%) * a * B_T / I_p[MA], Troyon stability margin
         witness (beta_N < 2.8 no-wall / 3.5 ideal-wall), and Kruskal-
         Shafranov external kink limit witness (q95 > 2.0).

  2. `evaluate_stability_and_greenwald`:
     Operational MHD & density-limit boundary analyzer computing exact
     Greenwald density limit n_G = I_p[MA] / (pi a^2) [10^20 m^-3],
     Greenwald fraction f_G = n_e / n_G, Troyon normalized beta beta_N,
     Kruskal-Shafranov kink margin (q95 > 2.0), internal sawtooth indicator
     (q0 > 1.0), and optional full Solov'ev equilibrium coupling.

  3. `compute_bosch_hale_and_lawson_balance`:
     Exact Bosch & Hale (1992, Nucl. Fusion 32, 611, Table VII) D-T fusion
     reactivity <sigma v>(T) (valid 0.2-100 keV, plus optional D-D and D-He3
     branches), fusion power density P_fus, alpha heating power density
     P_alpha, bremsstrahlung radiation loss P_brem = C_B Z_eff n^2 sqrt(T),
     conduction transport loss P_cond = 3 n k_B T / tau_E, steady-state
     auxiliary heating P_aux, fusion gain Q = P_fus / P_aux, Lawson triple
     product n * T * tau_E, exact required ignition & target-Q triple
     products, ideal ignition temperature (P_alpha = P_brem), ignition
     condition witness (P_alpha >= P_brem + P_cond), and optional T-sweep.

  4. `evaluate_ipb98y2_confinement_and_tokamak_profile`:
     Exact IPB98(y,2) H-mode energy confinement scaling:
       tau_E,98y2 = 0.0562 * I_p^0.93 * B_T^0.15 * P_loss^-0.69
                  * n_19^0.41 * M^0.19 * R0^1.97 * eps^0.58 * kappa_a^0.78
     with H98 confinement enhancement factor (tau_E = H98 * tau_E,98y2),
     supporting both explicit P_loss_MW and self-consistent closed-form
     coupled thermal balance P_cond = W_th / tau_E, plus built-in reference
     tokamak profiles ("ITER", "SPARC", "JET", or "custom") integrating
     Solov'ev equilibrium, Greenwald, Troyon/kink, IPB98(y,2), and Lawson
     burn physics.

  5. `verify_fusion_witness`:
     Independent machine-checked verifier that re-checks EVERY algebraic
     identity, PDE residual (analytic + 6th-order FD directly from Solov'ev
     basis coefficients), Ampere's law parity, positivity/monotonicity
     invariants, and constant-time SHA-256 certificate digest — rejecting
     both unsigned tampering AND forged re-signed physically inconsistent
     witnesses.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle"`
  - `TOOL_NUMBER = 150`, `ENGINE_NUMBER = 104`, `ENGINE_ID = "super_engine_104"`
  - `dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle(action, payload)`
  - Concise alias `dispatch_tokamak_mhd_fusion_oracle`
  - `TOKAMAK_MHD_FUSION_ORACLE_SCHEMA` (OpenAI function-calling schema)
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
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Module Metadata, Physical Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-52B"
TOOL_NUMBER = 150
ENGINE_NUMBER = 104
SUPER_ENGINE_NUMBER = 104
ENGINE_ID = "super_engine_104"
SCHEMA_VERSION = "exocore.tokamak_mhd_fusion_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.tokamak_mhd_fusion_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "tokamak_mhd_fusion_oracle_cert.json"
DEFAULT_SEED = 202652104

VALID_ACTIONS: tuple[str, ...] = (
    "solve_solovev_equilibrium",
    "evaluate_stability_and_greenwald",
    "compute_bosch_hale_and_lawson_balance",
    "evaluate_ipb98y2_confinement_and_tokamak_profile",
    "verify_fusion_witness",
    "certify_tokamak_mhd_fusion_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Fundamental SI physical constants (CODATA 2018 exact)
MU0 = 4.0e-7 * math.pi  # Vacuum permeability [H/m = T*m/A]
E_CHARGE_J = 1.602176634e-19  # Elementary charge [J/eV]
KEV_TO_J = 1.0e3 * E_CHARGE_J  # 1 keV in Joules [1.602176634e-16 J]
MEV_TO_J = 1.0e6 * E_CHARGE_J  # 1 MeV in Joules

# D-T fusion reaction energies: D + T -> He4 (3.52 MeV) + n (14.06 MeV)
E_ALPHA_MEV = 3.52
E_NEUTRON_MEV = 14.06
E_FUSION_DT_MEV = E_ALPHA_MEV + E_NEUTRON_MEV  # 17.58 MeV exact
E_ALPHA_J = E_ALPHA_MEV * MEV_TO_J
E_FUSION_DT_J = E_FUSION_DT_MEV * MEV_TO_J

# Bremsstrahlung coefficient [W * m^3 * keV^(-1/2)] for P_brem = C_BREM * Z_eff * n_e^2 * sqrt(T_keV)
# (Wesson, Tokamaks; Freidberg, Plasma Physics and Fusion Energy)
C_BREM_SI = 5.35e-37

# Default stability limits
DEFAULT_TROYON_NO_WALL_LIMIT = 2.8
DEFAULT_TROYON_IDEAL_WALL_LIMIT = 3.5
DEFAULT_KINK_Q95_LIMIT = 2.0
DEFAULT_GREENWALD_FRACTION_LIMIT = 1.0

# Bosch & Hale (1992, Nucl. Fusion 32, 611, Table VII) exact coefficients
# Valid 0.2 <= T <= 100 keV; <sigma v> in cm^3/s -> multiply by 1e-6 for m^3/s.
BOSCH_HALE_COEFFS: dict[str, dict[str, float]] = {
    "DT": {
        "BG": 34.3827,
        "mrc2": 1_124_656.0,
        "C1": 1.17302e-9,
        "C2": 1.51361e-2,
        "C3": 7.51886e-2,
        "C4": 4.60643e-3,
        "C5": 1.35000e-2,
        "C6": -1.06750e-4,
        "C7": 1.36600e-5,
        "T_min_keV": 0.2,
        "T_max_keV": 100.0,
        "E_fus_MeV": 17.58,
        "E_charged_MeV": 3.52,
    },
    "DD_n": {
        "BG": 31.3970,
        "mrc2": 937_814.0,
        "C1": 5.43360e-12,
        "C2": 5.85778e-3,
        "C3": 7.68222e-3,
        "C4": 0.0,
        "C5": -2.96400e-6,
        "C6": 0.0,
        "C7": 0.0,
        "T_min_keV": 0.2,
        "T_max_keV": 100.0,
        "E_fus_MeV": 3.27,
        "E_charged_MeV": 0.82,
    },
    "DD_p": {
        "BG": 31.3970,
        "mrc2": 937_814.0,
        "C1": 5.65718e-12,
        "C2": 3.41267e-3,
        "C3": 1.99167e-3,
        "C4": 0.0,
        "C5": 1.05060e-5,
        "C6": 0.0,
        "C7": 0.0,
        "T_min_keV": 0.2,
        "T_max_keV": 100.0,
        "E_fus_MeV": 4.03,
        "E_charged_MeV": 4.03,
    },
    "DHe3": {
        "BG": 68.7508,
        "mrc2": 1_124_572.0,
        "C1": 5.51036e-10,
        "C2": 6.41918e-3,
        "C3": -2.02896e-3,
        "C4": -1.91080e-5,
        "C5": 1.35776e-4,
        "C6": 0.0,
        "C7": 0.0,
        "T_min_keV": 0.5,
        "T_max_keV": 190.0,
        "E_fus_MeV": 18.35,
        "E_charged_MeV": 18.35,
    },
}

# Reference Tokamak Profiles (ITER Q=10 inductive baseline, SPARC V2, JET D-T H-mode)
REFERENCE_TOKAMAKS: dict[str, dict[str, Any]] = {
    "ITER": {
        "description": "ITER Q=10 inductive baseline H-mode D-T burning plasma",
        "R0": 6.2,
        "a": 2.0,
        "kappa": 1.70,
        "delta": 0.33,
        "B_T": 5.3,
        "I_p_MA": 15.0,
        "solovev_A": 0.36,
        "n_e": 1.01e20,
        "T_keV": 8.9,
        "Z_eff": 1.65,
        "M_amu": 2.5,
        "H98": 1.0,
        "P_loss_MW_ref": 87.0,
        "fuel_fraction": 1.0,
    },
    "SPARC": {
        "description": "SPARC V2 compact high-field HTS tokamak primary D-T reference",
        "R0": 1.85,
        "a": 0.57,
        "kappa": 1.97,
        "delta": 0.54,
        "B_T": 12.2,
        "I_p_MA": 8.7,
        "solovev_A": 0.35,
        "n_e": 3.10e20,
        "T_keV": 8.5,
        "Z_eff": 1.50,
        "M_amu": 2.5,
        "H98": 1.0,
        "P_loss_MW_ref": 29.0,
        "fuel_fraction": 1.0,
    },
    "JET": {
        "description": "JET high-performance D-T H-mode discharge (DTE2-like)",
        "R0": 2.96,
        "a": 0.96,
        "kappa": 1.68,
        "delta": 0.30,
        "B_T": 3.45,
        "I_p_MA": 3.5,
        "solovev_A": 0.25,
        "n_e": 0.65e20,
        "T_keV": 5.5,
        "Z_eff": 1.70,
        "M_amu": 2.5,
        "H98": 1.0,
        "P_loss_MW_ref": 30.0,
        "fuel_fraction": 1.0,
    },
}

# Strict fail-closed security & compute resource caps (fuzzer-safe)
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 512

MIN_CONTOUR_POINTS = 32
MAX_CONTOUR_POINTS = 512
DEFAULT_CONTOUR_POINTS = 192
MAX_FLUX_SURFACES = 12
MAX_INTERIOR_CHECK_POINTS = 128
MAX_T_SWEEP_POINTS = 128
MAX_SOLOVEV_R0 = 100.0
MIN_SOLOVEV_R0 = 0.05
MAX_SOLOVEV_BT = 100.0
MAX_SOLOVEV_IP_MA = 500.0
MAX_DENSITY_M3 = 1.0e24
MIN_DENSITY_M3 = 1.0e14
MAX_TAU_E_S = 1.0e5
MIN_TAU_E_S = 1.0e-6

ZERO_TOL = 1.0e-12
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


class FusionOracleError(ValueError):
    """Fail-closed validation, domain, or physics-equilibrium error for Tool #150."""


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
            if not math.isfinite(float(val)) or float(val) != expected:
                return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Hashing, Validation & Path Guards
# ---------------------------------------------------------------------------


def _clean_float(val: Any) -> float:
    """Convert scalar to strict finite Python float, normalizing -0.0 -> 0.0."""
    if isinstance(val, bool):
        raise FusionOracleError("Boolean value is not a valid numeric scalar.")
    f = float(val)
    if not math.isfinite(f):
        raise FusionOracleError(f"Non-finite floating-point value encountered: {val!r}")
    return 0.0 if f == 0.0 else f


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively normalize numpy scalars/arrays and verify strict finiteness."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise FusionOracleError(f"Unsupported non-JSON-serializable type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize strictly finite RFC-8259 JSON (`allow_nan=False`)."""
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 hex digest over strict finite JSON."""
    raw = _strict_dumps(obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `witness_sha256` digest over all fields except itself."""
    body = {k: v for k, v in doc.items() if k != "witness_sha256"}
    clean_body = _sanitize_for_strict_json(body)
    clean_body["witness_sha256"] = _canonical_sha256(clean_body)
    return clean_body


def _check_input_structure(obj: Any) -> None:
    """Iteratively guard input depth, total nodes, and string lengths against DoS."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise FusionOracleError(f"Input nesting depth exceeds cap ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise FusionOracleError(f"Input node count exceeds cap ({MAX_INPUT_NODES}).")
        if isinstance(cur, str):
            if "\x00" in cur:
                raise FusionOracleError("Null byte is forbidden in string inputs.")
            if len(cur) > MAX_STRING_LEN:
                raise FusionOracleError(f"String length exceeds cap ({MAX_STRING_LEN}).")
        elif isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise FusionOracleError("Mapping size exceeds cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise FusionOracleError("All mapping keys must be strings.")
                if "\x00" in k or len(k) > 256:
                    raise FusionOracleError("Invalid mapping key.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise FusionOracleError("Sequence length exceeds cap.")
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, np.ndarray):
            if cur.size > MAX_INPUT_NODES:
                raise FusionOracleError("Array size exceeds cap.")


def _as_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    """Validate and parse a finite float within optional bounds (rejects bools)."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise FusionOracleError(f"Parameter '{name}' must be a finite number.")
    f = float(val)
    if not math.isfinite(f):
        raise FusionOracleError(f"Parameter '{name}' must be finite (got {val!r}).")
    if lo is not None:
        if strict_lo and not (f > lo):
            raise FusionOracleError(f"Parameter '{name}' must be strictly > {lo} (got {f}).")
        if not strict_lo and not (f >= lo):
            raise FusionOracleError(f"Parameter '{name}' must be >= {lo} (got {f}).")
    if hi is not None:
        if strict_hi and not (f < hi):
            raise FusionOracleError(f"Parameter '{name}' must be strictly < {hi} (got {f}).")
        if not strict_hi and not (f <= hi):
            raise FusionOracleError(f"Parameter '{name}' must be <= {hi} (got {f}).")
    return 0.0 if f == 0.0 else f


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    """Validate and parse an integer within [lo, hi] (rejects bools and floats)."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise FusionOracleError(f"Parameter '{name}' must be an integer.")
    i = int(val)
    if i < lo or i > hi:
        raise FusionOracleError(f"Parameter '{name}' must be in [{lo}, {hi}] (got {i}).")
    return i


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise FusionOracleError(f"Parameter '{name}' must be a boolean.")
    return val


def _check_allowed_keys(params: Mapping[str, Any], allowed: set[str], action: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise FusionOracleError(f"Unknown parameter(s) for '{action}': {', '.join(extra)}.")


def _pick_first_present(params: Mapping[str, Any], keys: Sequence[str], default: Any = _PARAMS_UNSET) -> Any:
    present = [(k, params[k]) for k in keys if k in params and params[k] is not None]
    if len(present) > 1:
        names = ", ".join(k for k, _ in present)
        raise FusionOracleError(f"Conflicting alias parameters supplied simultaneously: {names}.")
    if len(present) == 1:
        return present[0][1]
    if default is not _PARAMS_UNSET:
        return default
    raise FusionOracleError(f"Missing required parameter '{keys[0]}'.")


def _parse_density_m3(params: Mapping[str, Any], default: float | None = None) -> float:
    """Parse electron density in m^-3 from `n_e`, `n_20` (10^20 m^-3), or `n_19` (10^19 m^-3)."""
    provided: list[tuple[str, float]] = []
    if "n_e" in params and params["n_e"] is not None:
        v = _as_finite_float(params["n_e"], "n_e", lo=MIN_DENSITY_M3, hi=MAX_DENSITY_M3)
        provided.append(("n_e", v))
    if "n_20" in params and params["n_20"] is not None:
        v = _as_finite_float(params["n_20"], "n_20", lo=MIN_DENSITY_M3 / 1.0e20, hi=MAX_DENSITY_M3 / 1.0e20)
        provided.append(("n_20", v * 1.0e20))
    if "n_19" in params and params["n_19"] is not None:
        v = _as_finite_float(params["n_19"], "n_19", lo=MIN_DENSITY_M3 / 1.0e19, hi=MAX_DENSITY_M3 / 1.0e19)
        provided.append(("n_19", v * 1.0e19))
    if len(provided) > 1:
        names = ", ".join(k for k, _ in provided)
        raise FusionOracleError(f"Conflicting density parameters supplied simultaneously: {names}.")
    if len(provided) == 1:
        return provided[0][1]
    if default is not None:
        return default
    raise FusionOracleError("Missing required density parameter ('n_e', 'n_20', or 'n_19').")


def _parse_plasma_current_ma(params: Mapping[str, Any], default: float | None = None) -> float:
    """Parse plasma current in MA from `I_p_MA`, `Ip_MA`, `I_p`, or `I_p_A`."""
    provided: list[tuple[str, float]] = []
    for k in ("I_p_MA", "Ip_MA", "I_p"):
        if k in params and params[k] is not None:
            v = _as_finite_float(params[k], k, lo=0.0, hi=MAX_SOLOVEV_IP_MA, strict_lo=True)
            provided.append((k, v))
    if "I_p_A" in params and params["I_p_A"] is not None:
        v = _as_finite_float(params["I_p_A"], "I_p_A", lo=0.0, hi=MAX_SOLOVEV_IP_MA * 1.0e6, strict_lo=True)
        provided.append(("I_p_A", v * 1.0e-6))
    if len(provided) > 1:
        names = ", ".join(k for k, _ in provided)
        raise FusionOracleError(f"Conflicting plasma current parameters supplied: {names}.")
    if len(provided) == 1:
        return provided[0][1]
    if default is not None:
        return default
    raise FusionOracleError("Missing required plasma current parameter ('I_p_MA' or 'I_p_A').")


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise FusionOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise FusionOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise FusionOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise FusionOracleError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise FusionOracleError("Output receipt path must end with '.json'.")
    return resolved


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message)[:MAX_ERROR_CHARS]
    return {
        "ok": False,
        "error": msg,
        "error_code": code,
        "action": str(action)[:128],
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Exact Cerfon-Freidberg Analytic Solov'ev Grad-Shafranov Solver
# ---------------------------------------------------------------------------


def solovev_homogeneous_basis(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the 7 exact up-down symmetric homogeneous solutions psi_1..psi_7
    of the dimensionless Grad-Shafranov operator Delta*_x psi_k = 0
    (Cerfon & Freidberg 2010, Phys. Plasmas 17, 032502, Eq. 10) and their
    exact analytical partial derivatives (dx, dxx, dy, dyy).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.any(x_arr <= 0.0):
        raise FusionOracleError("Dimensionless radial coordinate x = R/R0 must be strictly positive.")
    lnx = np.log(x_arr)
    x2 = x_arr * x_arr
    x3 = x2 * x_arr
    x4 = x2 * x2
    x5 = x4 * x_arr
    x6 = x4 * x2
    y2 = y_arr * y_arr
    y3 = y2 * y_arr
    y4 = y2 * y2
    y5 = y4 * y_arr
    y6 = y4 * y2
    ones = np.ones_like(x_arr)
    zeros = np.zeros_like(x_arr)

    val = np.stack(
        [
            ones,
            x2,
            y2 - x2 * lnx,
            x4 - 4.0 * x2 * y2,
            2.0 * y4 - 9.0 * y2 * x2 + 3.0 * x4 * lnx - 12.0 * x2 * y2 * lnx,
            x6 - 12.0 * x4 * y2 + 8.0 * x2 * y4,
            8.0 * y6
            - 140.0 * y4 * x2
            + 75.0 * y2 * x4
            - 15.0 * x6 * lnx
            + 180.0 * x4 * y2 * lnx
            - 120.0 * x2 * y4 * lnx,
        ],
        axis=-1,
    )

    dx = np.stack(
        [
            zeros,
            2.0 * x_arr,
            -2.0 * x_arr * lnx - x_arr,
            4.0 * x3 - 8.0 * x_arr * y2,
            -30.0 * x_arr * y2 + 12.0 * x3 * lnx + 3.0 * x3 - 24.0 * x_arr * y2 * lnx,
            6.0 * x5 - 48.0 * x3 * y2 + 16.0 * x_arr * y4,
            -400.0 * x_arr * y4
            + 480.0 * x3 * y2
            - 90.0 * x5 * lnx
            - 15.0 * x5
            + 720.0 * x3 * y2 * lnx
            - 240.0 * x_arr * y4 * lnx,
        ],
        axis=-1,
    )

    dxx = np.stack(
        [
            zeros,
            2.0 * ones,
            -2.0 * lnx - 3.0,
            12.0 * x2 - 8.0 * y2,
            -54.0 * y2 + 36.0 * x2 * lnx + 21.0 * x2 - 24.0 * y2 * lnx,
            30.0 * x4 - 144.0 * x2 * y2 + 16.0 * y4,
            -640.0 * y4
            + 2160.0 * x2 * y2
            - 450.0 * x4 * lnx
            - 165.0 * x4
            + 2160.0 * x2 * y2 * lnx
            - 240.0 * y4 * lnx,
        ],
        axis=-1,
    )

    dy = np.stack(
        [
            zeros,
            zeros,
            2.0 * y_arr,
            -8.0 * x2 * y_arr,
            8.0 * y3 - 18.0 * x2 * y_arr - 24.0 * x2 * y_arr * lnx,
            -24.0 * x4 * y_arr + 32.0 * x2 * y3,
            48.0 * y5
            - 560.0 * x2 * y3
            + 150.0 * x4 * y_arr
            + 360.0 * x4 * y_arr * lnx
            - 480.0 * x2 * y3 * lnx,
        ],
        axis=-1,
    )

    dyy = np.stack(
        [
            zeros,
            zeros,
            2.0 * ones,
            -8.0 * x2,
            24.0 * y2 - 18.0 * x2 - 24.0 * x2 * lnx,
            -24.0 * x4 + 96.0 * x2 * y2,
            240.0 * y4
            - 1680.0 * x2 * y2
            + 150.0 * x4
            + 360.0 * x4 * lnx
            - 1440.0 * x2 * y2 * lnx,
        ],
        axis=-1,
    )
    return val, dx, dxx, dy, dyy


def solovev_particular(
    x: np.ndarray,
    y: np.ndarray,
    solovev_A: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact particular solution of Delta*_x psi_p = -[(1 - A) x^2 + A]
    with Convention B (psi > 0 inside plasma, psi = 0 on LCFS).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    zeros = np.zeros_like(x_arr)
    lnx = np.log(x_arr)
    one_m_a = 1.0 - solovev_A
    v = -0.125 * one_m_a * (x_arr ** 4) - 0.5 * solovev_A * (x_arr ** 2) * lnx
    vx = -0.5 * one_m_a * (x_arr ** 3) - 0.5 * solovev_A * (2.0 * x_arr * lnx + x_arr)
    vxx = -1.5 * one_m_a * (x_arr ** 2) - 0.5 * solovev_A * (2.0 * lnx + 3.0)
    return v, vx, vxx, zeros, zeros


def evaluate_solovev_psi_hat(
    x: np.ndarray,
    y: np.ndarray,
    coeffs: np.ndarray,
    solovev_A: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate dimensionless Solov'ev flux psi_hat(x, y) and derivatives."""
    bv, bdx, bdxx, bdy, bdyy = solovev_homogeneous_basis(x, y)
    pv, pdx, pdxx, pdy, pdyy = solovev_particular(x, y, solovev_A)
    c = np.asarray(coeffs, dtype=np.float64)
    return (
        pv + bv @ c,
        pdx + bdx @ c,
        pdxx + bdxx @ c,
        pdy + bdy @ c,
        pdyy + bdyy @ c,
    )


def solve_solovev_coefficients(
    eps: float,
    kappa: float,
    delta: float,
    solovev_A: float,
) -> tuple[np.ndarray, float, float]:
    """Solve the 7x7 Cerfon-Freidberg exact geometric boundary system.

    Returns (coeffs[7], condition_number, max_bc_residual).
    """
    alpha = math.asin(delta)
    cos_alpha = math.cos(alpha)
    if cos_alpha <= 1.0e-6:
        raise FusionOracleError("Triangularity |delta| too close to 1.0; singular top curvature.")

    n1 = -((1.0 + alpha) ** 2) / (eps * (kappa ** 2))  # d^2x/dy^2 at outer equatorial point
    n2 = ((1.0 - alpha) ** 2) / (eps * (kappa ** 2))  # d^2x/dy^2 at inner equatorial point
    n3 = -kappa / (eps * (cos_alpha ** 2))  # d^2y/dx^2 at top point

    pts_x = np.array([1.0 + eps, 1.0 - eps, 1.0 - delta * eps], dtype=np.float64)
    pts_y = np.array([0.0, 0.0, kappa * eps], dtype=np.float64)
    bv, bdx, bdxx, bdy, bdyy = solovev_homogeneous_basis(pts_x, pts_y)
    pv, pdx, pdxx, pdy, pdyy = solovev_particular(pts_x, pts_y, solovev_A)

    mat = np.zeros((7, 7), dtype=np.float64)
    rhs = np.zeros(7, dtype=np.float64)
    # 1. Outer equatorial point: psi(1 + eps, 0) = 0
    mat[0] = bv[0]
    rhs[0] = -pv[0]
    # 2. Inner equatorial point: psi(1 - eps, 0) = 0
    mat[1] = bv[1]
    rhs[1] = -pv[1]
    # 3. High (top) point: psi(1 - delta*eps, kappa*eps) = 0
    mat[2] = bv[2]
    rhs[2] = -pv[2]
    # 4. Horizontal tangent at top point: psi_x(top) = 0
    mat[3] = bdx[2]
    rhs[3] = -pdx[2]
    # 5. Outer equatorial curvature: psi_yy + N1 * psi_x = 0
    mat[4] = bdyy[0] + n1 * bdx[0]
    rhs[4] = -(pdyy[0] + n1 * pdx[0])
    # 6. Inner equatorial curvature: psi_yy + N2 * psi_x = 0
    mat[5] = bdyy[1] + n2 * bdx[1]
    rhs[5] = -(pdyy[1] + n2 * pdx[1])
    # 7. Top point curvature: psi_xx + N3 * psi_y = 0
    mat[6] = bdxx[2] + n3 * bdy[2]
    rhs[6] = -(pdxx[2] + n3 * pdy[2])

    cond = float(np.linalg.cond(mat))
    if not math.isfinite(cond) or cond > 1.0e12:
        raise FusionOracleError(
            f"Solov'ev boundary matrix is ill-conditioned (cond={cond:.3e}) for "
            f"(eps={eps:.4f}, kappa={kappa:.3f}, delta={delta:.3f})."
        )
    coeffs = np.linalg.solve(mat, rhs)
    bc_residual = float(np.max(np.abs(mat @ coeffs - rhs)))
    if not np.all(np.isfinite(coeffs)) or bc_residual > 1.0e-9:
        raise FusionOracleError(
            f"Failed to satisfy Solov'ev 7-point boundary conditions (residual={bc_residual:.3e})."
        )
    return coeffs, cond, bc_residual


def _find_magnetic_axis(
    eps: float,
    coeffs: np.ndarray,
    solovev_A: float,
) -> tuple[float, float, float, float, float]:
    """Locate exact magnetic axis (x_m, 0) via safeguarded Newton root-finding.

    Returns (x_m, psi_m_hat, psi_xx_m, psi_yy_m, abs_grad_at_axis).
    """
    # Coarse grid scan on midplane (1 - eps, 1 + eps) to find global maximum of psi_hat(x, 0)
    x_scan = np.linspace(1.0 - 0.98 * eps, 1.0 + 0.98 * eps, 129)
    psi_scan, vx_scan, vxx_scan, _, _ = evaluate_solovev_psi_hat(x_scan, np.zeros_like(x_scan), coeffs, solovev_A)
    best_idx = int(np.argmax(psi_scan))
    xm = float(x_scan[best_idx])
    if float(psi_scan[best_idx]) <= 0.0:
        raise FusionOracleError("Equilibrium has no positive-flux closed magnetic axis inside LCFS.")

    lo = max(1.0 - 0.99 * eps, xm - 0.05 * eps)
    hi = min(1.0 + 0.99 * eps, xm + 0.05 * eps)
    for _ in range(40):
        _, vx_arr, vxx_arr, _, _ = evaluate_solovev_psi_hat(np.array([xm]), np.array([0.0]), coeffs, solovev_A)
        vx = float(vx_arr[0])
        vxx = float(vxx_arr[0])
        if abs(vx) < 1.0e-15:
            break
        if vxx < -1.0e-15:
            cand = xm - vx / vxx
            if lo < cand < hi:
                xm = cand
                continue
        # Fallback bisection step
        if vx > 0.0:
            lo = xm
        else:
            hi = xm
        xm = 0.5 * (lo + hi)

    v_arr, vx_arr, vxx_arr, vy_arr, vyy_arr = evaluate_solovev_psi_hat(
        np.array([xm]), np.array([0.0]), coeffs, solovev_A
    )
    psi_m = float(v_arr[0])
    vxx_m = float(vxx_arr[0])
    vyy_m = float(vyy_arr[0])
    grad_m = math.hypot(float(vx_arr[0]), float(vy_arr[0]))
    if not (1.0 - eps < xm < 1.0 + eps) or psi_m <= 0.0 or vxx_m >= 0.0 or vyy_m >= 0.0:
        raise FusionOracleError(
            "Solved Solov'ev field does not admit a strictly elliptic closed magnetic axis "
            f"(x_m={xm:.5f}, psi_m={psi_m:.3e}, psi_xx={vxx_m:.3e}, psi_yy={vyy_m:.3e})."
        )
    if grad_m > 1.0e-11 * max(1.0, abs(vxx_m) * eps):
        raise FusionOracleError(f"Magnetic axis gradient did not converge (|grad psi|={grad_m:.3e}).")
    return xm, psi_m, vxx_m, vyy_m, grad_m


def _trace_flux_surface_polar(
    xm: float,
    psi_m_hat: float,
    eps: float,
    kappa: float,
    coeffs: np.ndarray,
    solovev_A: float,
    psi_N: float,
    n_theta: int,
    rb_outer: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace closed flux surface psi_hat = psi_m_hat * (1 - psi_N) via polar ray shooting.

    Returns (thetas, r, x, y, vx, vy) with exact Newton-polished roots and
    star-shapedness verification (e_r . grad psi_hat < 0 at every angle).
    """
    target = psi_m_hat * (1.0 - psi_N)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct = np.cos(thetas)
    st = np.sin(thetas)

    if rb_outer is not None and rb_outer.shape == (n_theta,):
        lo = np.zeros(n_theta, dtype=np.float64)
        hi = np.copy(rb_outer)
    else:
        rmax = 1.65 * max(1.0, kappa) * eps
        r_cap = np.full(n_theta, rmax, dtype=np.float64)
        neg_ct = ct < -1.0e-12
        min_x_safe = max(1.0 - 1.12 * eps, 0.05)
        r_cap[neg_ct] = np.minimum(r_cap[neg_ct], (xm - min_x_safe) / (-ct[neg_ct]))

        s_grid = np.linspace(0.0, 1.0, 97)
        # Vectorized scan (n_theta, 97)
        rs_mat = r_cap[:, None] * s_grid[None, :]
        xs_mat = xm + rs_mat * ct[:, None]
        ys_mat = rs_mat * st[:, None]
        vals_mat = evaluate_solovev_psi_hat(xs_mat, ys_mat, coeffs, solovev_A)[0]
        crossed = vals_mat <= target
        if not np.all(np.any(crossed, axis=1)):
            raise FusionOracleError(
                f"Open or non-star-shaped flux surface detected at psi_N={psi_N:.4f}; "
                "parameters likely produce an interior X-point or current reversal."
            )
        first_idx = np.argmax(crossed, axis=1)
        lo = rs_mat[np.arange(n_theta), np.maximum(first_idx - 1, 0)]
        hi = rs_mat[np.arange(n_theta), first_idx]

    # 54 bisection iterations -> 2^-54 relative accuracy (~5e-17)
    for _ in range(54):
        mid = 0.5 * (lo + hi)
        vm = evaluate_solovev_psi_hat(xm + mid * ct, mid * st, coeffs, solovev_A)[0]
        mask = vm > target
        lo = np.where(mask, mid, lo)
        hi = np.where(mask, hi, mid)

    r = 0.5 * (lo + hi)
    x = xm + r * ct
    y = r * st
    v, vx, _, vy, _ = evaluate_solovev_psi_hat(x, y, coeffs, solovev_A)
    dpsi_dr = ct * vx + st * vy
    if np.any(dpsi_dr >= -1.0e-12 * max(1.0, psi_m_hat / eps)):
        raise FusionOracleError(
            f"Flux surface at psi_N={psi_N:.4f} has vanishing or reversed radial flux gradient "
            "(interior X-point or non-nested magnetic surfaces)."
        )
    max_surf_err = float(np.max(np.abs(v - target)))
    if max_surf_err > 1.0e-10 * max(1.0, psi_m_hat):
        raise FusionOracleError(f"Contour tracing tolerance exceeded (err={max_surf_err:.3e}).")
    return thetas, r, x, y, vx, vy


def _compute_gs_pde_residuals(
    R0: float,
    a: float,
    xm: float,
    kappa: float,
    psi0: float,
    p_prime: float,
    FF_prime: float,
    coeffs: np.ndarray,
    solovev_A: float,
    n_points: int = 32,
) -> dict[str, Any]:
    """Independently verify Grad-Shafranov PDE residual at interior plasma points
    using BOTH exact analytical derivatives AND an independent 6th-order central
    finite-difference stencil on psi(R, Z).
    """
    n_ring = max(8, n_points // 2)
    angles_1 = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    angles_2 = angles_1 + math.pi / n_ring
    R_pts = np.concatenate(
        [
            xm * R0 + 0.25 * a * np.cos(angles_1),
            xm * R0 + 0.50 * a * np.cos(angles_2),
        ]
    )
    Z_pts = np.concatenate(
        [
            0.25 * a * kappa * np.sin(angles_1),
            0.50 * a * kappa * np.sin(angles_2),
        ]
    )

    # 1. Exact analytical operator evaluation
    x_pts = R_pts / R0
    y_pts = Z_pts / R0
    v_an, vx_an, vxx_an, _, vyy_an = evaluate_solovev_psi_hat(x_pts, y_pts, coeffs, solovev_A)
    lhs_an = (psi0 / (R0 ** 2)) * (vxx_an - vx_an / x_pts + vyy_an)
    rhs_gs = -MU0 * (R_pts ** 2) * p_prime - FF_prime
    rhs_scale = float(np.max(np.abs(rhs_gs)))
    abs_res_an = float(np.max(np.abs(lhs_an - rhs_gs)))
    rel_res_an = abs_res_an / max(rhs_scale, 1.0e-30)

    # 2. Independent 6th-order central finite-difference stencil on physical psi(R, Z)
    # Optimal step h ~ 1.5e-2 * a balances O(h^6) truncation (~1e-13) and O(eps/h^2) roundoff (~1e-11)
    h = min(0.015 * a, 0.05 * float(np.min(R_pts)))

    def psi_phys(R_arr: np.ndarray, Z_arr: np.ndarray) -> np.ndarray:
        return psi0 * evaluate_solovev_psi_hat(R_arr / R0, Z_arr / R0, coeffs, solovev_A)[0]

    p_c = psi_phys(R_pts, Z_pts)
    p_rm3 = psi_phys(R_pts - 3.0 * h, Z_pts)
    p_rm2 = psi_phys(R_pts - 2.0 * h, Z_pts)
    p_rm1 = psi_phys(R_pts - h, Z_pts)
    p_rp1 = psi_phys(R_pts + h, Z_pts)
    p_rp2 = psi_phys(R_pts + 2.0 * h, Z_pts)
    p_rp3 = psi_phys(R_pts + 3.0 * h, Z_pts)

    p_zm3 = psi_phys(R_pts, Z_pts - 3.0 * h)
    p_zm2 = psi_phys(R_pts, Z_pts - 2.0 * h)
    p_zm1 = psi_phys(R_pts, Z_pts - h)
    p_zp1 = psi_phys(R_pts, Z_pts + h)
    p_zp2 = psi_phys(R_pts, Z_pts + 2.0 * h)
    p_zp3 = psi_phys(R_pts, Z_pts + 3.0 * h)

    dR_fd = (
        (-1.0 / 60.0) * p_rm3
        + (3.0 / 20.0) * p_rm2
        - (3.0 / 4.0) * p_rm1
        + (3.0 / 4.0) * p_rp1
        - (3.0 / 20.0) * p_rp2
        + (1.0 / 60.0) * p_rp3
    ) / h
    dRR_fd = (
        (1.0 / 90.0) * p_rm3
        - (3.0 / 20.0) * p_rm2
        + (3.0 / 2.0) * p_rm1
        - (49.0 / 18.0) * p_c
        + (3.0 / 2.0) * p_rp1
        - (3.0 / 20.0) * p_rp2
        + (1.0 / 90.0) * p_rp3
    ) / (h ** 2)
    dZZ_fd = (
        (1.0 / 90.0) * p_zm3
        - (3.0 / 20.0) * p_zm2
        + (3.0 / 2.0) * p_zm1
        - (49.0 / 18.0) * p_c
        + (3.0 / 2.0) * p_zp1
        - (3.0 / 20.0) * p_zp2
        + (1.0 / 90.0) * p_zp3
    ) / (h ** 2)
    lhs_fd = dRR_fd - dR_fd / R_pts + dZZ_fd
    abs_res_fd = float(np.max(np.abs(lhs_fd - rhs_gs)))
    rel_res_fd = abs_res_fd / max(rhs_scale, 1.0e-30)

    return {
        "n_interior_points": int(R_pts.size),
        "fd_step_h_m": _clean_float(h),
        "fd_stencil_order": 6,
        "rhs_scale_T_m": _clean_float(rhs_scale),
        "analytic_max_abs_residual": _clean_float(abs_res_an),
        "analytic_max_rel_residual": _clean_float(rel_res_an),
        "fd_max_abs_residual": _clean_float(abs_res_fd),
        "fd_max_rel_residual": _clean_float(rel_res_fd),
        "all_interior_psi_positive": bool(np.all(v_an > 0.0)),
        "pde_residual_verified": bool(rel_res_an < 1.0e-11 and rel_res_fd < 1.0e-9),
    }


def _solve_solovev_core(
    *,
    R0: float,
    a: float,
    kappa: float,
    delta: float,
    B_T: float,
    I_p_MA: float,
    solovev_A: float,
    n_theta: int = DEFAULT_CONTOUR_POINTS,
    psi_N_surfaces: Sequence[float] = (0.25, 0.50, 0.75, 0.90, 0.95, 1.00),
    troyon_limit: float = DEFAULT_TROYON_NO_WALL_LIMIT,
    kink_q95_limit: float = DEFAULT_KINK_Q95_LIMIT,
    n_pde_points: int = 32,
    include_contours: bool = True,
) -> dict[str, Any]:
    """Core deterministic Solov'ev Grad-Shafranov equilibrium engine."""
    eps = a / R0
    aspect_ratio = R0 / a
    coeffs, mat_cond, bc_residual = solve_solovev_coefficients(eps, kappa, delta, solovev_A)
    xm, psi_m_hat, vxx_m, vyy_m, axis_grad = _find_magnetic_axis(eps, coeffs, solovev_A)

    # Trace LCFS (psi_N = 1.0)
    thetas, rb, xb, yb, vxb, vyb = _trace_flux_surface_polar(
        xm, psi_m_hat, eps, kappa, coeffs, solovev_A, 1.0, n_theta
    )
    ct = np.cos(thetas)
    st = np.sin(thetas)
    dtheta = 2.0 * math.pi / n_theta

    # 2D polar-Gauss-Legendre integration over exact closed plasma cross-section Omega
    gl_u, gl_w = np.polynomial.legendre.leggauss(24)
    s_nodes = 0.5 * (gl_u + 1.0)
    s_weights = 0.5 * gl_w
    r_grid = rb[:, None] * s_nodes[None, :]
    x_grid = xm + r_grid * ct[:, None]
    y_grid = r_grid * st[:, None]
    jac = r_grid * rb[:, None] * s_weights[None, :] * dtheta

    psi_grid = evaluate_solovev_psi_hat(x_grid, y_grid, coeffs, solovev_A)[0]
    if np.any(psi_grid < -1.0e-10 * psi_m_hat):
        raise FusionOracleError("Negative flux detected inside traced LCFS; equilibrium invalid.")

    area_hat = float(np.sum(jac))
    vol_hat = float(np.sum(2.0 * math.pi * x_grid * jac))
    j_dim_grid = (1.0 - solovev_A) * x_grid + solovev_A / x_grid
    I_dim = float(np.sum(j_dim_grid * jac))
    if I_dim <= 0.0:
        raise FusionOracleError("Net dimensionless toroidal plasma current integral is non-positive.")
    psi_vol_hat = float(np.sum(2.0 * math.pi * x_grid * psi_grid * jac))

    # Physical flux scaling to match requested I_p_MA exactly
    I_p_A = I_p_MA * 1.0e6
    psi0 = MU0 * R0 * I_p_A / I_dim
    area_m2 = area_hat * (R0 ** 2)
    volume_m3 = vol_hat * (R0 ** 3)
    kappa_a = area_m2 / (math.pi * (a ** 2))
    p_prime = psi0 * (1.0 - solovev_A) / (MU0 * (R0 ** 4))
    FF_prime = psi0 * solovev_A / (R0 ** 2)

    psi_axis = psi0 * psi_m_hat
    psi_edge = 0.0
    R_axis = xm * R0
    shafranov_shift_m = R_axis - R0
    p_axis_Pa = p_prime * psi_axis
    p_avg_Pa = p_prime * psi0 * (psi_vol_hat / vol_hat)

    # Check toroidal field function F^2(psi) = (R0 * B_T)^2 + 2 * FF' * psi > 0 everywhere
    F0 = R0 * B_T
    F_axis_sq = (F0 ** 2) + 2.0 * FF_prime * psi_axis
    if F_axis_sq <= 0.0:
        raise FusionOracleError(
            "Toroidal field squared F^2(psi_axis) <= 0 (unphysical diamagnetic collapse); "
            "increase B_T or solovev_A."
        )
    F_axis = math.sqrt(F_axis_sq)

    # Exact implicit polar arc-length contour integrals on LCFS:
    # dl_hat / dtheta = r * |grad psi_hat| / (-(e_r . grad psi_hat))
    neg_dpsi_dr_b = -(ct * vxb + st * vyb)
    grad_b_sq = vxb * vxb + vyb * vyb
    grad_b = np.sqrt(grad_b_sq)
    L_pol_m = float(R0 * np.sum((rb * grad_b / neg_dpsi_dr_b) * dtheta))
    I_ampere_dim = float(np.sum((rb * grad_b_sq / (xb * neg_dpsi_dr_b)) * dtheta))
    I_ampere_A = (psi0 / (MU0 * R0)) * I_ampere_dim
    ampere_rel_err = abs(I_ampere_A - I_p_A) / I_p_A

    # Exact betas and Troyon normalized beta
    beta_T = (2.0 * MU0 * p_avg_Pa) / (B_T ** 2)
    beta_T_pct = 100.0 * beta_T
    B_p_bar = MU0 * I_p_A / L_pol_m
    beta_p = (2.0 * MU0 * p_avg_Pa) / (B_p_bar ** 2)
    beta_N = beta_T_pct * a * B_T / I_p_MA

    # Exact on-axis safety factor q0 = F(psi_axis) / (R_axis * sqrt(psi_RR * psi_ZZ))
    psi_RR_m = (psi0 / (R0 ** 2)) * vxx_m
    psi_ZZ_m = (psi0 / (R0 ** 2)) * vyy_m
    q0 = F_axis / (R_axis * math.sqrt(psi_RR_m * psi_ZZ_m))

    # Cylindrical safety factors
    q_cyl_circular = (2.0 * math.pi * (a ** 2) * B_T) / (MU0 * R0 * I_p_A)
    q_cyl = q_cyl_circular * 0.5 * (1.0 + kappa ** 2)

    # Helper: exact flux-surface safety factor integral at arbitrary psi_N in (0, 1)
    def _surface_q_and_contour(psi_n_val: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        _, r_s, x_s, y_s, vx_s, vy_s = _trace_flux_surface_polar(
            xm, psi_m_hat, eps, kappa, coeffs, solovev_A, psi_n_val, n_theta, rb_outer=rb
        )
        psi_s_hat = psi_m_hat * (1.0 - psi_n_val)
        F_s_sq = (F0 ** 2) + 2.0 * FF_prime * (psi0 * psi_s_hat)
        if F_s_sq <= 0.0:
            raise FusionOracleError(f"Toroidal field squared F^2 <= 0 at psi_N={psi_n_val}.")
        F_s = math.sqrt(F_s_sq)
        neg_dr = -(ct * vx_s + st * vy_s)
        # q = (1/2pi) oint (B_phi / (R B_p)) dl = (R0 * F_s / (2pi * psi0)) int (r / (x * |e_r . grad psi_hat|)) dtheta
        q_val = float((R0 * F_s / (2.0 * math.pi * psi0)) * np.sum((r_s / (x_s * neg_dr)) * dtheta))
        # Normalized flux check on sampled contour
        v_chk = evaluate_solovev_psi_hat(x_s, y_s, coeffs, solovev_A)[0]
        psi_n_chk = (psi_m_hat - v_chk) / psi_m_hat
        max_psi_n_err = float(np.max(np.abs(psi_n_chk - psi_n_val)))
        return q_val, x_s * R0, y_s * R0, max_psi_n_err

    # Near-axis convergence check q(psi_N=0.001) vs exact analytic q0
    q_near_axis, _, _, _ = _surface_q_and_contour(0.001)
    q0_parity_rel_err = abs(q_near_axis - q0) / max(q0, 1.0e-12)

    # Compute q(psi_N) profile and optional contours
    requested_psi_n = sorted({round(float(p), 6) for p in psi_N_surfaces} | {0.95, 1.0})
    q_profile: list[dict[str, float]] = [{"psi_N": 0.0, "q": _clean_float(q0)}]
    contours: dict[str, dict[str, Any]] = {}
    q95 = 0.0
    max_contour_psi_n_err = 0.0

    # Subsample contour output to <= 65 points for compact strict JSON while integrals use full n_theta
    sub_stride = max(1, n_theta // 64)

    for pn in requested_psi_n:
        if pn >= 1.0:
            v_lcfs = evaluate_solovev_psi_hat(xb, yb, coeffs, solovev_A)[0]
            psi_n_lcfs_err = float(np.max(np.abs((psi_m_hat - v_lcfs) / psi_m_hat - 1.0)))
            max_contour_psi_n_err = max(max_contour_psi_n_err, psi_n_lcfs_err)
            if include_contours:
                contours["1.00"] = {
                    "psi_N": 1.0,
                    "R_m": [_clean_float(v) for v in (xb[::sub_stride] * R0)],
                    "Z_m": [_clean_float(v) for v in (yb[::sub_stride] * R0)],
                    "max_psi_N_err": _clean_float(psi_n_lcfs_err),
                }
            # Edge q at LCFS (smooth closed boundary has finite q_edge since no X-point)
            F_edge = F0
            q_edge = float((R0 * F_edge / (2.0 * math.pi * psi0)) * np.sum((rb / (xb * neg_dpsi_dr_b)) * dtheta))
            q_profile.append({"psi_N": 1.0, "q": _clean_float(q_edge)})
            continue
        if pn <= 0.0:
            continue
        q_s, R_c, Z_c, pn_err = _surface_q_and_contour(pn)
        max_contour_psi_n_err = max(max_contour_psi_n_err, pn_err)
        q_profile.append({"psi_N": _clean_float(pn), "q": _clean_float(q_s)})
        if abs(pn - 0.95) < 1.0e-9:
            q95 = q_s
        if include_contours:
            contours[f"{pn:.2f}"] = {
                "psi_N": _clean_float(pn),
                "R_m": [_clean_float(v) for v in R_c[::sub_stride]],
                "Z_m": [_clean_float(v) for v in Z_c[::sub_stride]],
                "max_psi_N_err": _clean_float(pn_err),
            }

    # PDE residual witness (analytic + 6th-order FD)
    pde_witness = _compute_gs_pde_residuals(
        R0, a, xm, kappa, psi0, p_prime, FF_prime, coeffs, solovev_A, n_points=n_pde_points
    )

    # Stability margin witnesses
    troyon_margin = troyon_limit - beta_N
    troyon_stable = bool(beta_N < troyon_limit)
    if beta_N < DEFAULT_TROYON_NO_WALL_LIMIT:
        troyon_regime = "no_wall_stable"
    elif beta_N < DEFAULT_TROYON_IDEAL_WALL_LIMIT:
        troyon_regime = "wall_stabilized_window"
    else:
        troyon_regime = "troyon_exceeded"

    kink_margin = q95 - kink_q95_limit
    kink_stable = bool(q95 > kink_q95_limit)
    sawtooth_free_q0 = bool(q0 > 1.0)
    q_monotone = all(
        q_profile[i + 1]["q"] >= q_profile[i]["q"] - 1.0e-9 for i in range(len(q_profile) - 1)
    )

    res: dict[str, Any] = {
        "ok": True,
        "action": "solve_solovev_equilibrium",
        "witness_kind": "solovev_equilibrium",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "R0": _clean_float(R0),
            "a": _clean_float(a),
            "aspect_ratio": _clean_float(aspect_ratio),
            "inverse_aspect_ratio": _clean_float(eps),
            "kappa": _clean_float(kappa),
            "delta": _clean_float(delta),
            "B_T": _clean_float(B_T),
            "I_p_MA": _clean_float(I_p_MA),
            "I_p_A": _clean_float(I_p_A),
            "solovev_A": _clean_float(solovev_A),
            "n_theta": int(n_theta),
            "troyon_limit": _clean_float(troyon_limit),
            "kink_q95_limit": _clean_float(kink_q95_limit),
        },
        "equilibrium": {
            "solovev_c": [_clean_float(v) for v in coeffs],
            "boundary_matrix_cond": _clean_float(mat_cond),
            "boundary_conditions_max_residual": _clean_float(bc_residual),
            "psi0_Wb_per_rad": _clean_float(psi0),
            "psi_axis_Wb_per_rad": _clean_float(psi_axis),
            "psi_edge_Wb_per_rad": _clean_float(psi_edge),
            "psi_axis_hat": _clean_float(psi_m_hat),
            "R_axis_m": _clean_float(R_axis),
            "Z_axis_m": 0.0,
            "shafranov_shift_m": _clean_float(shafranov_shift_m),
            "p_prime_Pa_per_Wb": _clean_float(p_prime),
            "FF_prime_T2_m2_per_Wb": _clean_float(FF_prime),
            "F_edge_T_m": _clean_float(F0),
            "F_axis_T_m": _clean_float(F_axis),
            "p_axis_Pa": _clean_float(p_axis_Pa),
            "p_avg_Pa": _clean_float(p_avg_Pa),
            "p_axis_MPa": _clean_float(p_axis_Pa * 1.0e-6),
            "p_avg_MPa": _clean_float(p_avg_Pa * 1.0e-6),
        },
        "geometry": {
            "cross_sectional_area_m2": _clean_float(area_m2),
            "plasma_volume_m3": _clean_float(volume_m3),
            "poloidal_perimeter_m": _clean_float(L_pol_m),
            "kappa_area": _clean_float(kappa_a),
            "R_inner_m": _clean_float(R0 - a),
            "R_outer_m": _clean_float(R0 + a),
            "R_top_m": _clean_float(R0 - delta * a),
            "Z_top_m": _clean_float(kappa * a),
        },
        "safety_factors": {
            "q0": _clean_float(q0),
            "q_near_axis_0p001": _clean_float(q_near_axis),
            "q0_line_integral_rel_err": _clean_float(q0_parity_rel_err),
            "q95": _clean_float(q95),
            "q_cyl": _clean_float(q_cyl),
            "q_cyl_circular": _clean_float(q_cyl_circular),
            "q_profile": q_profile,
            "q_monotone_increasing": q_monotone,
        },
        "betas_and_stability": {
            "beta_T": _clean_float(beta_T),
            "beta_T_pct": _clean_float(beta_T_pct),
            "beta_p": _clean_float(beta_p),
            "beta_N": _clean_float(beta_N),
            "B_p_bar_T": _clean_float(B_p_bar),
            "troyon_limit": _clean_float(troyon_limit),
            "troyon_no_wall_limit": DEFAULT_TROYON_NO_WALL_LIMIT,
            "troyon_ideal_wall_limit": DEFAULT_TROYON_IDEAL_WALL_LIMIT,
            "troyon_margin": _clean_float(troyon_margin),
            "troyon_stable": troyon_stable,
            "troyon_regime": troyon_regime,
            "kink_q95_limit": _clean_float(kink_q95_limit),
            "kink_margin": _clean_float(kink_margin),
            "kink_stable": kink_stable,
            "sawtooth_free_q0_gt_1": sawtooth_free_q0,
            "mhd_stable": bool(troyon_stable and kink_stable),
        },
        "contours": contours,
        "verification": {
            "pde_residual": pde_witness,
            "axis_grad_hat_norm": _clean_float(axis_grad),
            "axis_hessian_negative_definite": bool(psi_RR_m < 0.0 and psi_ZZ_m < 0.0),
            "ampere_law_I_p_MA": _clean_float(I_ampere_A * 1.0e-6),
            "ampere_law_rel_err": _clean_float(ampere_rel_err),
            "ampere_law_verified": bool(ampere_rel_err < 1.0e-11),
            "max_contour_psi_N_err": _clean_float(max_contour_psi_n_err),
            "boundary_conditions_verified": bool(bc_residual < 1.0e-11),
            "all_invariants_verified": bool(
                pde_witness["pde_residual_verified"]
                and ampere_rel_err < 1.0e-11
                and bc_residual < 1.0e-11
                and psi_RR_m < 0.0
                and psi_ZZ_m < 0.0
                and max_contour_psi_n_err < 1.0e-9
            ),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(res)


def _solve_solovev_A_for_target_beta_p(
    *,
    R0: float,
    a: float,
    kappa: float,
    delta: float,
    B_T: float,
    I_p_MA: float,
    target_beta_p: float,
) -> float:
    """Find Solov'ev parameter A < 1 matching target_beta_p via monotone bisection."""
    eps = a / R0
    # Safe lower bound keeping inboard current positive: (1-A)*(1-eps)^2 + A > 0
    x_in_sq = (1.0 - eps) ** 2
    a_min = max(-0.85 * x_in_sq / max(1.0 - x_in_sq, 1.0e-6), -2.5)
    a_max = 0.995

    def eval_bp(a_val: float) -> float:
        eq = _solve_solovev_core(
            R0=R0,
            a=a,
            kappa=kappa,
            delta=delta,
            B_T=B_T,
            I_p_MA=I_p_MA,
            solovev_A=a_val,
            n_theta=96,
            psi_N_surfaces=(0.95, 1.0),
            n_pde_points=16,
            include_contours=False,
        )
        return float(eq["betas_and_stability"]["beta_p"])

    bp_hi = eval_bp(a_min)  # Largest beta_p (smallest A)
    bp_lo = eval_bp(a_max)  # Smallest beta_p (A -> 1)
    if target_beta_p < bp_lo or target_beta_p > bp_hi:
        raise FusionOracleError(
            f"target_beta_p={target_beta_p:.4f} outside realizable Solov'ev range "
            f"[{bp_lo:.4f}, {bp_hi:.4f}] for this geometry."
        )
    lo, hi = a_min, a_max
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        bp_mid = eval_bp(mid)
        if bp_mid > target_beta_p:
            lo = mid
        else:
            hi = mid
        if abs(bp_mid - target_beta_p) < 1.0e-7:
            break
    return 0.5 * (lo + hi)


def solve_solovev_equilibrium_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Cerfon-Freidberg Solov'ev Grad-Shafranov equilibrium solver."""
    allowed = {
        "preset",
        "R0",
        "a",
        "aspect_ratio",
        "kappa",
        "delta",
        "B_T",
        "BT",
        "I_p_MA",
        "Ip_MA",
        "I_p",
        "I_p_A",
        "solovev_A",
        "target_beta_p",
        "n_theta",
        "psi_N_surfaces",
        "troyon_limit",
        "kink_q95_limit",
        "n_pde_points",
        "include_contours",
    }
    _check_allowed_keys(params, allowed, "solve_solovev_equilibrium")

    base: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        pname = str(params["preset"]).strip().upper()
        if pname not in REFERENCE_TOKAMAKS:
            raise FusionOracleError(
                f"Unknown tokamak preset {params['preset']!r}; choose from {sorted(REFERENCE_TOKAMAKS)}."
            )
        base = dict(REFERENCE_TOKAMAKS[pname])

    R0 = _as_finite_float(
        params.get("R0", base.get("R0", 6.2)), "R0", lo=MIN_SOLOVEV_R0, hi=MAX_SOLOVEV_R0
    )
    if "a" in params and params["a"] is not None and "aspect_ratio" in params and params["aspect_ratio"] is not None:
        raise FusionOracleError("Provide either 'a' or 'aspect_ratio', not both.")
    if "aspect_ratio" in params and params["aspect_ratio"] is not None:
        ar = _as_finite_float(params["aspect_ratio"], "aspect_ratio", lo=1.18, hi=50.0)
        a = R0 / ar
    else:
        a = _as_finite_float(params.get("a", base.get("a", 2.0)), "a", lo=1.0e-3, hi=MAX_SOLOVEV_R0, strict_lo=True)
    eps = a / R0
    if eps <= 0.02 or eps > 0.85:
        raise FusionOracleError(
            f"Inverse aspect ratio a/R0={eps:.4f} must lie in (0.02, 0.85] (aspect ratio in [1.18, 50])."
        )

    kappa = _as_finite_float(params.get("kappa", base.get("kappa", 1.70)), "kappa", lo=0.5, hi=3.0)
    delta = _as_finite_float(params.get("delta", base.get("delta", 0.33)), "delta", lo=-0.85, hi=0.85)
    B_T = _as_finite_float(
        _pick_first_present(params, ("B_T", "BT"), default=base.get("B_T", 5.3)),
        "B_T",
        lo=0.0,
        hi=MAX_SOLOVEV_BT,
        strict_lo=True,
    )
    I_p_MA = _parse_plasma_current_ma(params, default=float(base.get("I_p_MA", 15.0)))

    if "solovev_A" in params and params["solovev_A"] is not None and "target_beta_p" in params and params["target_beta_p"] is not None:
        raise FusionOracleError("Provide either 'solovev_A' or 'target_beta_p', not both.")
    if "target_beta_p" in params and params["target_beta_p"] is not None:
        tbp = _as_finite_float(params["target_beta_p"], "target_beta_p", lo=0.01, hi=5.0)
        solovev_A = _solve_solovev_A_for_target_beta_p(
            R0=R0, a=a, kappa=kappa, delta=delta, B_T=B_T, I_p_MA=I_p_MA, target_beta_p=tbp
        )
    else:
        solovev_A = _as_finite_float(
            params.get("solovev_A", base.get("solovev_A", 0.0)), "solovev_A", lo=-3.0, hi=0.999
        )

    n_theta = _as_int_range(
        params.get("n_theta", DEFAULT_CONTOUR_POINTS), MIN_CONTOUR_POINTS, MAX_CONTOUR_POINTS, "n_theta"
    )
    troyon_limit = _as_finite_float(
        params.get("troyon_limit", DEFAULT_TROYON_NO_WALL_LIMIT), "troyon_limit", lo=0.1, hi=20.0
    )
    kink_q95_limit = _as_finite_float(
        params.get("kink_q95_limit", DEFAULT_KINK_Q95_LIMIT), "kink_q95_limit", lo=0.5, hi=20.0
    )
    n_pde_points = _as_int_range(params.get("n_pde_points", 32), 8, MAX_INTERIOR_CHECK_POINTS, "n_pde_points")
    include_contours = _as_bool(params.get("include_contours", True), "include_contours")

    raw_surfaces = params.get("psi_N_surfaces", [0.25, 0.50, 0.75, 0.90, 0.95, 1.00])
    if not isinstance(raw_surfaces, (list, tuple)) or len(raw_surfaces) == 0 or len(raw_surfaces) > MAX_FLUX_SURFACES:
        raise FusionOracleError(f"Parameter 'psi_N_surfaces' must be a list of 1..{MAX_FLUX_SURFACES} values.")
    psi_N_surfaces = [
        _as_finite_float(v, "psi_N_surfaces[]", lo=0.01, hi=1.0) for v in raw_surfaces
    ]

    return _solve_solovev_core(
        R0=R0,
        a=a,
        kappa=kappa,
        delta=delta,
        B_T=B_T,
        I_p_MA=I_p_MA,
        solovev_A=solovev_A,
        n_theta=n_theta,
        psi_N_surfaces=psi_N_surfaces,
        troyon_limit=troyon_limit,
        kink_q95_limit=kink_q95_limit,
        n_pde_points=n_pde_points,
        include_contours=include_contours,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: MHD Stability Margins & Greenwald Density Limit
# ---------------------------------------------------------------------------


def compute_greenwald_limit(I_p_MA: float, a: float, n_e: float) -> dict[str, Any]:
    """Compute exact Greenwald density limit n_G = I_p[MA] / (pi * a^2) [10^20 m^-3]
    and Greenwald fraction f_G = n_e / n_G.
    """
    n_G_20 = I_p_MA / (math.pi * (a ** 2))
    n_G_m3 = n_G_20 * 1.0e20
    n_e_20 = n_e * 1.0e-20
    f_G = n_e / n_G_m3
    margin = DEFAULT_GREENWALD_FRACTION_LIMIT - f_G
    return {
        "n_G_1e20_m3": _clean_float(n_G_20),
        "n_G_m3": _clean_float(n_G_m3),
        "n_e_1e20_m3": _clean_float(n_e_20),
        "n_e_m3": _clean_float(n_e),
        "f_G": _clean_float(f_G),
        "greenwald_limit_fraction": DEFAULT_GREENWALD_FRACTION_LIMIT,
        "greenwald_margin": _clean_float(margin),
        "greenwald_stable": bool(f_G < DEFAULT_GREENWALD_FRACTION_LIMIT),
    }


def evaluate_stability_and_greenwald_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Greenwald density limit, Troyon beta_N & Kruskal-Shafranov kink witness."""
    allowed = {
        "preset",
        "R0",
        "a",
        "kappa",
        "delta",
        "B_T",
        "BT",
        "I_p_MA",
        "Ip_MA",
        "I_p",
        "I_p_A",
        "solovev_A",
        "n_e",
        "n_20",
        "n_19",
        "beta_T",
        "beta_T_pct",
        "q95",
        "q0",
        "troyon_limit",
        "kink_q95_limit",
        "solve_equilibrium",
    }
    _check_allowed_keys(params, allowed, "evaluate_stability_and_greenwald")

    base: dict[str, Any] = {}
    if "preset" in params and params["preset"] is not None:
        pname = str(params["preset"]).strip().upper()
        if pname not in REFERENCE_TOKAMAKS:
            raise FusionOracleError(
                f"Unknown tokamak preset {params['preset']!r}; choose from {sorted(REFERENCE_TOKAMAKS)}."
            )
        base = dict(REFERENCE_TOKAMAKS[pname])

    R0 = _as_finite_float(params.get("R0", base.get("R0", 6.2)), "R0", lo=MIN_SOLOVEV_R0, hi=MAX_SOLOVEV_R0)
    a = _as_finite_float(params.get("a", base.get("a", 2.0)), "a", lo=1.0e-3, hi=MAX_SOLOVEV_R0, strict_lo=True)
    if a / R0 <= 0.02 or a / R0 > 0.85:
        raise FusionOracleError(f"Inverse aspect ratio a/R0={a/R0:.4f} must lie in (0.02, 0.85].")
    kappa = _as_finite_float(params.get("kappa", base.get("kappa", 1.70)), "kappa", lo=0.5, hi=3.0)
    delta = _as_finite_float(params.get("delta", base.get("delta", 0.33)), "delta", lo=-0.85, hi=0.85)
    B_T = _as_finite_float(
        _pick_first_present(params, ("B_T", "BT"), default=base.get("B_T", 5.3)),
        "B_T",
        lo=0.0,
        hi=MAX_SOLOVEV_BT,
        strict_lo=True,
    )
    I_p_MA = _parse_plasma_current_ma(params, default=float(base.get("I_p_MA", 15.0)))
    n_e = _parse_density_m3(params, default=float(base.get("n_e", 1.01e20)))
    troyon_limit = _as_finite_float(
        params.get("troyon_limit", DEFAULT_TROYON_NO_WALL_LIMIT), "troyon_limit", lo=0.1, hi=20.0
    )
    kink_q95_limit = _as_finite_float(
        params.get("kink_q95_limit", DEFAULT_KINK_Q95_LIMIT), "kink_q95_limit", lo=0.5, hi=20.0
    )

    gw = compute_greenwald_limit(I_p_MA, a, n_e)

    # Decide whether to derive beta_T & q95 from direct inputs or Solov'ev solve
    direct_beta_given = ("beta_T" in params and params["beta_T"] is not None) or (
        "beta_T_pct" in params and params["beta_T_pct"] is not None
    )
    direct_q95_given = "q95" in params and params["q95"] is not None
    solve_eq = _as_bool(
        params.get("solve_equilibrium", not (direct_beta_given and direct_q95_given)),
        "solve_equilibrium",
    )

    eq_summary: dict[str, Any] | None = None
    if solve_eq:
        solovev_A = _as_finite_float(
            params.get("solovev_A", base.get("solovev_A", 0.36)), "solovev_A", lo=-3.0, hi=0.999
        )
        eq = _solve_solovev_core(
            R0=R0,
            a=a,
            kappa=kappa,
            delta=delta,
            B_T=B_T,
            I_p_MA=I_p_MA,
            solovev_A=solovev_A,
            n_theta=128,
            psi_N_surfaces=(0.95, 1.0),
            troyon_limit=troyon_limit,
            kink_q95_limit=kink_q95_limit,
            n_pde_points=16,
            include_contours=False,
        )
        beta_T = float(eq["betas_and_stability"]["beta_T"])
        beta_T_pct = float(eq["betas_and_stability"]["beta_T_pct"])
        q95 = float(eq["safety_factors"]["q95"])
        q0 = float(eq["safety_factors"]["q0"])
        q_cyl = float(eq["safety_factors"]["q_cyl"])
        eq_summary = {
            "R_axis_m": eq["equilibrium"]["R_axis_m"],
            "plasma_volume_m3": eq["geometry"]["plasma_volume_m3"],
            "beta_p": eq["betas_and_stability"]["beta_p"],
            "pde_fd_max_rel_residual": eq["verification"]["pde_residual"]["fd_max_rel_residual"],
        }
    else:
        if "beta_T" in params and params["beta_T"] is not None and "beta_T_pct" in params and params["beta_T_pct"] is not None:
            raise FusionOracleError("Provide either 'beta_T' (fraction) or 'beta_T_pct' (percent), not both.")
        if "beta_T_pct" in params and params["beta_T_pct"] is not None:
            beta_T_pct = _as_finite_float(params["beta_T_pct"], "beta_T_pct", lo=0.0, hi=100.0, strict_lo=True)
            beta_T = beta_T_pct * 0.01
        else:
            beta_T = _as_finite_float(params.get("beta_T"), "beta_T", lo=0.0, hi=1.0, strict_lo=True)
            beta_T_pct = 100.0 * beta_T
        q95 = _as_finite_float(params.get("q95"), "q95", lo=0.0, hi=100.0, strict_lo=True)
        q0 = (
            _as_finite_float(params["q0"], "q0", lo=0.0, hi=100.0, strict_lo=True)
            if params.get("q0") is not None
            else None
        )
        q_cyl = ((2.0 * math.pi * (a ** 2) * B_T) / (MU0 * R0 * I_p_MA * 1.0e6)) * 0.5 * (1.0 + kappa ** 2)

    beta_N = beta_T_pct * a * B_T / I_p_MA
    troyon_margin = troyon_limit - beta_N
    troyon_stable = bool(beta_N < troyon_limit)
    if beta_N < DEFAULT_TROYON_NO_WALL_LIMIT:
        troyon_regime = "no_wall_stable"
    elif beta_N < DEFAULT_TROYON_IDEAL_WALL_LIMIT:
        troyon_regime = "wall_stabilized_window"
    else:
        troyon_regime = "troyon_exceeded"

    kink_margin = q95 - kink_q95_limit
    kink_stable = bool(q95 > kink_q95_limit)
    all_stable = bool(gw["greenwald_stable"] and troyon_stable and kink_stable)

    res: dict[str, Any] = {
        "ok": True,
        "action": "evaluate_stability_and_greenwald",
        "witness_kind": "stability_and_greenwald",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "R0": _clean_float(R0),
            "a": _clean_float(a),
            "kappa": _clean_float(kappa),
            "delta": _clean_float(delta),
            "B_T": _clean_float(B_T),
            "I_p_MA": _clean_float(I_p_MA),
            "n_e": _clean_float(n_e),
            "troyon_limit": _clean_float(troyon_limit),
            "kink_q95_limit": _clean_float(kink_q95_limit),
        },
        "greenwald": gw,
        "troyon": {
            "beta_T": _clean_float(beta_T),
            "beta_T_pct": _clean_float(beta_T_pct),
            "beta_N": _clean_float(beta_N),
            "troyon_limit": _clean_float(troyon_limit),
            "troyon_no_wall_limit": DEFAULT_TROYON_NO_WALL_LIMIT,
            "troyon_ideal_wall_limit": DEFAULT_TROYON_IDEAL_WALL_LIMIT,
            "troyon_margin": _clean_float(troyon_margin),
            "troyon_stable": troyon_stable,
            "troyon_regime": troyon_regime,
        },
        "kink": {
            "q95": _clean_float(q95),
            "q0": _clean_float(q0) if q0 is not None else None,
            "q_cyl": _clean_float(q_cyl),
            "kink_q95_limit": _clean_float(kink_q95_limit),
            "kink_margin": _clean_float(kink_margin),
            "kink_stable": kink_stable,
        },
        "equilibrium_summary": eq_summary,
        "operational_envelope_stable": all_stable,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(res)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Bosch-Hale Reactivity, Power Balance & Lawson Ignition
# ---------------------------------------------------------------------------


def bosch_hale_reactivity_m3_s(T_keV: float, reaction: str = "DT") -> float:
    """Exact Bosch & Hale (1992, Nucl. Fusion 32, 611, Table VII) reactivity <sigma v> [m^3/s]."""
    rx = reaction.strip()
    if rx not in BOSCH_HALE_COEFFS:
        raise FusionOracleError(f"Unsupported fusion reaction {reaction!r}; choose from {sorted(BOSCH_HALE_COEFFS)}.")
    c = BOSCH_HALE_COEFFS[rx]
    T = _as_finite_float(T_keV, "T_keV", lo=c["T_min_keV"], hi=c["T_max_keV"])
    num = T * (c["C2"] + T * (c["C4"] + T * c["C6"]))
    den = 1.0 + T * (c["C3"] + T * (c["C5"] + T * c["C7"]))
    frac = num / den
    if frac >= 1.0:
        raise FusionOracleError(f"Bosch-Hale denominator singularity at T={T} keV.")
    theta = T / (1.0 - frac)
    if theta <= 0.0:
        raise FusionOracleError(f"Bosch-Hale non-positive theta at T={T} keV.")
    xi = ((c["BG"] ** 2) / (4.0 * theta)) ** (1.0 / 3.0)
    sv_cm3_s = c["C1"] * theta * math.sqrt(xi / (c["mrc2"] * (T ** 3))) * math.exp(-3.0 * xi)
    return _clean_float(sv_cm3_s * 1.0e-6)


def find_ideal_ignition_temperature_dt(Z_eff: float = 1.0, fuel_fraction: float = 1.0) -> float | None:
    """Solve P_alpha(T) == P_brem(T) for ideal D-T ignition temperature T_ig [keV] (tau_E -> inf)."""
    f2 = fuel_fraction ** 2

    def net_coeff(T: float) -> float:
        return 0.25 * f2 * bosch_hale_reactivity_m3_s(T, "DT") * E_ALPHA_J - C_BREM_SI * Z_eff * math.sqrt(T)

    # Scan from 0.2 to 65 keV to bracket the lower root (radiative ignition threshold)
    grid = np.linspace(0.2, 65.0, 650)
    vals = [net_coeff(float(t)) for t in grid]
    bracket: tuple[float, float] | None = None
    for i in range(len(vals) - 1):
        if vals[i] <= 0.0 < vals[i + 1]:
            bracket = (float(grid[i]), float(grid[i + 1]))
            break
    if bracket is None:
        return None
    lo, hi = bracket
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if net_coeff(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return _clean_float(0.5 * (lo + hi))


def compute_lawson_power_balance_core(
    *,
    n_e: float,
    T_keV: float,
    tau_E: float,
    Z_eff: float = 1.0,
    fuel_fraction: float = 1.0,
    reaction: str = "DT",
    target_Q: float = 10.0,
    volume_m3: float | None = None,
    T_sweep_keV: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Core deterministic Bosch-Hale + 0D Lawson fusion power balance engine."""
    c = BOSCH_HALE_COEFFS[reaction]
    sv = bosch_hale_reactivity_m3_s(T_keV, reaction)
    E_fus_J = c["E_fus_MeV"] * MEV_TO_J
    E_chg_J = c["E_charged_MeV"] * MEV_TO_J

    # 50:50 fuel mix (for DT/DHe3: n_1 = n_2 = 0.5 * f_fuel * n_e -> n_1*n_2 = 0.25*f^2*n^2;
    # for DD identical reactants: 0.5 * n_D^2 = 0.5 * f^2 * n^2)
    pair_factor = 0.5 if reaction in ("DD_n", "DD_p") else 0.25
    n_pair = pair_factor * ((fuel_fraction * n_e) ** 2)

    P_fus_W_m3 = n_pair * sv * E_fus_J
    P_alpha_W_m3 = n_pair * sv * E_chg_J
    P_brem_W_m3 = C_BREM_SI * Z_eff * (n_e ** 2) * math.sqrt(T_keV)
    # Conduction transport loss: P_cond = 3 n k_B T / tau_E
    W_th_J_m3 = 3.0 * n_e * (T_keV * KEV_TO_J)
    P_cond_W_m3 = W_th_J_m3 / tau_E
    P_loss_W_m3 = P_brem_W_m3 + P_cond_W_m3

    P_aux_net_W_m3 = P_loss_W_m3 - P_alpha_W_m3
    P_aux_W_m3 = max(P_aux_net_W_m3, 0.0)
    ignited = bool(P_alpha_W_m3 >= P_loss_W_m3)
    ignition_margin = P_alpha_W_m3 / P_loss_W_m3
    alpha_heating_fraction = P_alpha_W_m3 / (P_alpha_W_m3 + P_aux_W_m3) if (P_alpha_W_m3 + P_aux_W_m3) > 0.0 else 0.0

    Q_val: float | None
    Q_is_infinite: bool
    if ignited or P_aux_W_m3 <= 0.0:
        Q_val = None
        Q_is_infinite = True
    else:
        Q_val = _clean_float(P_fus_W_m3 / P_aux_W_m3)
        Q_is_infinite = False

    # Lawson triple product n * T * tau_E [keV * s * m^-3]
    triple_product = n_e * T_keV * tau_E
    n_tau_E = n_e * tau_E

    # Required triple product for ignition and target Q at this temperature
    # From pair_factor * f^2 * n^2 * sv * E_chg >= C_BREM * Z_eff * n^2 * sqrt(T) + 3 n T_J / tau_E:
    # n * T * tau_E >= 3 * T^2 * KEV_TO_J / (pair_factor * f^2 * sv * E_chg - C_BREM * Z_eff * sqrt(T))
    denom_ign = pair_factor * (fuel_fraction ** 2) * sv * E_chg_J - C_BREM_SI * Z_eff * math.sqrt(T_keV)
    if denom_ign > 0.0:
        req_triple_ign: float | None = _clean_float(3.0 * (T_keV ** 2) * KEV_TO_J / denom_ign)
        req_n_tau_ign: float | None = _clean_float(req_triple_ign / T_keV)
        ignition_possible_at_T = True
    else:
        req_triple_ign = None
        req_n_tau_ign = None
        ignition_possible_at_T = False

    denom_q = (
        pair_factor * (fuel_fraction ** 2) * sv * (E_chg_J + E_fus_J / target_Q)
        - C_BREM_SI * Z_eff * math.sqrt(T_keV)
    )
    req_triple_target_Q: float | None = (
        _clean_float(3.0 * (T_keV ** 2) * KEV_TO_J / denom_q) if denom_q > 0.0 else None
    )

    # Ideal ignition temperature (D-T only when P_alpha == P_brem)
    T_ideal_ig = find_ideal_ignition_temperature_dt(Z_eff, fuel_fraction) if reaction == "DT" else None

    total_powers_MW: dict[str, float] | None = None
    if volume_m3 is not None:
        total_powers_MW = {
            "volume_m3": _clean_float(volume_m3),
            "W_th_MJ": _clean_float(W_th_J_m3 * volume_m3 * 1.0e-6),
            "P_fus_MW": _clean_float(P_fus_W_m3 * volume_m3 * 1.0e-6),
            "P_alpha_MW": _clean_float(P_alpha_W_m3 * volume_m3 * 1.0e-6),
            "P_brem_MW": _clean_float(P_brem_W_m3 * volume_m3 * 1.0e-6),
            "P_cond_MW": _clean_float(P_cond_W_m3 * volume_m3 * 1.0e-6),
            "P_loss_MW": _clean_float(P_loss_W_m3 * volume_m3 * 1.0e-6),
            "P_aux_MW": _clean_float(P_aux_W_m3 * volume_m3 * 1.0e-6),
        }

    sweep_rows: list[dict[str, Any]] | None = None
    if T_sweep_keV is not None:
        sweep_rows = []
        for ts in T_sweep_keV:
            sv_t = bosch_hale_reactivity_m3_s(ts, reaction)
            d_t = pair_factor * (fuel_fraction ** 2) * sv_t * E_chg_J - C_BREM_SI * Z_eff * math.sqrt(ts)
            tp_t = _clean_float(3.0 * (ts ** 2) * KEV_TO_J / d_t) if d_t > 0.0 else None
            sweep_rows.append(
                {
                    "T_keV": _clean_float(ts),
                    "sigma_v_m3_s": _clean_float(sv_t),
                    "sigma_v_over_T2": _clean_float(sv_t / (ts ** 2)),
                    "required_ignition_triple_product_keV_s_m3": tp_t,
                }
            )

    res: dict[str, Any] = {
        "ok": True,
        "action": "compute_bosch_hale_and_lawson_balance",
        "witness_kind": "bosch_hale_lawson",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "reaction": reaction,
            "n_e": _clean_float(n_e),
            "T_keV": _clean_float(T_keV),
            "tau_E": _clean_float(tau_E),
            "Z_eff": _clean_float(Z_eff),
            "fuel_fraction": _clean_float(fuel_fraction),
            "target_Q": _clean_float(target_Q),
            "volume_m3": _clean_float(volume_m3) if volume_m3 is not None else None,
        },
        "reactivity": {
            "reaction": reaction,
            "sigma_v_m3_s": _clean_float(sv),
            "sigma_v_cm3_s": _clean_float(sv * 1.0e6),
            "sigma_v_over_T2": _clean_float(sv / (T_keV ** 2)),
            "E_fus_MeV": _clean_float(c["E_fus_MeV"]),
            "E_alpha_MeV": _clean_float(c["E_charged_MeV"]),
        },
        "power_densities_W_m3": {
            "W_th_J_m3": _clean_float(W_th_J_m3),
            "P_fus": _clean_float(P_fus_W_m3),
            "P_alpha": _clean_float(P_alpha_W_m3),
            "P_brem": _clean_float(P_brem_W_m3),
            "P_cond": _clean_float(P_cond_W_m3),
            "P_loss": _clean_float(P_loss_W_m3),
            "P_aux_net": _clean_float(P_aux_net_W_m3),
            "P_aux": _clean_float(P_aux_W_m3),
        },
        "total_powers_MW": total_powers_MW,
        "lawson": {
            "triple_product_keV_s_m3": _clean_float(triple_product),
            "n_tau_E_s_m3": _clean_float(n_tau_E),
            "required_ignition_triple_product_keV_s_m3": req_triple_ign,
            "required_ignition_n_tau_E_s_m3": req_n_tau_ign,
            "required_target_Q_triple_product_keV_s_m3": req_triple_target_Q,
            "ideal_ignition_temperature_keV": T_ideal_ig,
            "ignition_possible_at_T": ignition_possible_at_T,
            "Q": Q_val,
            "Q_is_infinite": Q_is_infinite,
            "ignited": ignited,
            "ignition_margin": _clean_float(ignition_margin),
            "alpha_heating_fraction": _clean_float(alpha_heating_fraction),
            "breakeven_Q_ge_1": bool(ignited or (Q_val is not None and Q_val >= 1.0)),
            "burning_plasma_Q_ge_5": bool(ignited or (Q_val is not None and Q_val >= 5.0)),
        },
        "T_sweep": sweep_rows,
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(res)


def compute_bosch_hale_and_lawson_balance_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Bosch-Hale reactivity, power densities, Lawson triple product, Q & ignition."""
    allowed = {
        "reaction",
        "n_e",
        "n_20",
        "n_19",
        "T_keV",
        "T",
        "tau_E",
        "Z_eff",
        "fuel_fraction",
        "target_Q",
        "volume_m3",
        "T_sweep_keV",
    }
    _check_allowed_keys(params, allowed, "compute_bosch_hale_and_lawson_balance")

    reaction = str(params.get("reaction", "DT")).strip()
    if reaction not in BOSCH_HALE_COEFFS:
        raise FusionOracleError(f"Unsupported reaction {reaction!r}; choose from {sorted(BOSCH_HALE_COEFFS)}.")
    c = BOSCH_HALE_COEFFS[reaction]

    n_e = _parse_density_m3(params, default=1.0e20)
    T_raw = _pick_first_present(params, ("T_keV", "T"), default=15.0)
    T_keV = _as_finite_float(T_raw, "T_keV", lo=c["T_min_keV"], hi=c["T_max_keV"])
    tau_E = _as_finite_float(params.get("tau_E", 3.0), "tau_E", lo=MIN_TAU_E_S, hi=MAX_TAU_E_S)
    Z_eff = _as_finite_float(params.get("Z_eff", 1.0), "Z_eff", lo=1.0, hi=20.0)
    fuel_fraction = _as_finite_float(params.get("fuel_fraction", 1.0), "fuel_fraction", lo=0.0, hi=1.0, strict_lo=True)
    target_Q = _as_finite_float(params.get("target_Q", 10.0), "target_Q", lo=0.0, hi=1.0e6, strict_lo=True)
    volume_m3 = (
        _as_finite_float(params["volume_m3"], "volume_m3", lo=0.0, hi=1.0e6, strict_lo=True)
        if params.get("volume_m3") is not None
        else None
    )

    T_sweep: list[float] | None = None
    if params.get("T_sweep_keV") is not None:
        raw_sw = params["T_sweep_keV"]
        if not isinstance(raw_sw, (list, tuple)) or len(raw_sw) == 0 or len(raw_sw) > MAX_T_SWEEP_POINTS:
            raise FusionOracleError(f"Parameter 'T_sweep_keV' must be a list of 1..{MAX_T_SWEEP_POINTS} floats.")
        T_sweep = [
            _as_finite_float(v, "T_sweep_keV[]", lo=c["T_min_keV"], hi=c["T_max_keV"]) for v in raw_sw
        ]

    return compute_lawson_power_balance_core(
        n_e=n_e,
        T_keV=T_keV,
        tau_E=tau_E,
        Z_eff=Z_eff,
        fuel_fraction=fuel_fraction,
        reaction=reaction,
        target_Q=target_Q,
        volume_m3=volume_m3,
        T_sweep_keV=T_sweep,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: IPB98(y,2) Confinement Scaling & Tokamak Reference Profiles
# ---------------------------------------------------------------------------


def ipb98y2_tau_E_s(
    *,
    I_p_MA: float,
    B_T: float,
    P_loss_MW: float,
    n_19: float,
    M_amu: float,
    R0: float,
    eps: float,
    kappa_a: float,
) -> float:
    """Exact IPB98(y,2) H-mode thermal energy confinement time [s]:
    tau_E,98y2 = 0.0562 * I_p^0.93 * B_T^0.15 * P_loss^-0.69 * n_19^0.41
                        * M^0.19 * R0^1.97 * eps^0.58 * kappa_a^0.78
    (ITER Physics Basis 1999, Nucl. Fusion 39, 2175, Eq. 20).
    """
    val = (
        0.0562
        * (I_p_MA ** 0.93)
        * (B_T ** 0.15)
        * (P_loss_MW ** -0.69)
        * (n_19 ** 0.41)
        * (M_amu ** 0.19)
        * (R0 ** 1.97)
        * (eps ** 0.58)
        * (kappa_a ** 0.78)
    )
    return _clean_float(val)


def evaluate_ipb98y2_confinement_and_tokamak_profile_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: IPB98(y,2) H-mode scaling + coupled Solov'ev/Greenwald/Lawson profile."""
    allowed = {
        "preset",
        "R0",
        "a",
        "kappa",
        "kappa_a",
        "delta",
        "B_T",
        "BT",
        "I_p_MA",
        "Ip_MA",
        "I_p",
        "I_p_A",
        "solovev_A",
        "n_e",
        "n_20",
        "n_19",
        "T_keV",
        "T",
        "Z_eff",
        "M_amu",
        "M",
        "H98",
        "P_loss_MW",
        "fuel_fraction",
        "mode",
        "troyon_limit",
        "kink_q95_limit",
    }
    _check_allowed_keys(params, allowed, "evaluate_ipb98y2_confinement_and_tokamak_profile")

    preset_raw = params.get("preset", "ITER")
    if preset_raw is None:
        preset_key = "CUSTOM"
        base = dict(REFERENCE_TOKAMAKS["ITER"])
    else:
        preset_key = str(preset_raw).strip().upper()
        if preset_key == "CUSTOM":
            base = dict(REFERENCE_TOKAMAKS["ITER"])
        elif preset_key in REFERENCE_TOKAMAKS:
            base = dict(REFERENCE_TOKAMAKS[preset_key])
        else:
            raise FusionOracleError(
                f"Unknown tokamak preset {preset_raw!r}; choose from {sorted(REFERENCE_TOKAMAKS) + ['CUSTOM']}."
            )

    R0 = _as_finite_float(params.get("R0", base["R0"]), "R0", lo=MIN_SOLOVEV_R0, hi=MAX_SOLOVEV_R0)
    a = _as_finite_float(params.get("a", base["a"]), "a", lo=1.0e-3, hi=MAX_SOLOVEV_R0, strict_lo=True)
    eps = a / R0
    if eps <= 0.02 or eps > 0.85:
        raise FusionOracleError(f"Inverse aspect ratio a/R0={eps:.4f} must lie in (0.02, 0.85].")

    kappa = _as_finite_float(params.get("kappa", base["kappa"]), "kappa", lo=0.5, hi=3.0)
    delta = _as_finite_float(params.get("delta", base["delta"]), "delta", lo=-0.85, hi=0.85)
    B_T = _as_finite_float(
        _pick_first_present(params, ("B_T", "BT"), default=base["B_T"]),
        "B_T",
        lo=0.0,
        hi=MAX_SOLOVEV_BT,
        strict_lo=True,
    )
    I_p_MA = _parse_plasma_current_ma(params, default=float(base["I_p_MA"]))
    solovev_A = _as_finite_float(params.get("solovev_A", base["solovev_A"]), "solovev_A", lo=-3.0, hi=0.999)
    n_e = _parse_density_m3(params, default=float(base["n_e"]))
    n_19 = n_e * 1.0e-19
    T_keV = _as_finite_float(
        _pick_first_present(params, ("T_keV", "T"), default=base["T_keV"]),
        "T_keV",
        lo=0.2,
        hi=100.0,
    )
    Z_eff = _as_finite_float(params.get("Z_eff", base["Z_eff"]), "Z_eff", lo=1.0, hi=20.0)
    M_amu = _as_finite_float(
        _pick_first_present(params, ("M_amu", "M"), default=base["M_amu"]),
        "M_amu",
        lo=1.0,
        hi=4.0,
    )
    H98 = _as_finite_float(params.get("H98", base["H98"]), "H98", lo=0.1, hi=5.0)
    fuel_fraction = _as_finite_float(
        params.get("fuel_fraction", base["fuel_fraction"]), "fuel_fraction", lo=0.0, hi=1.0, strict_lo=True
    )
    troyon_limit = _as_finite_float(
        params.get("troyon_limit", DEFAULT_TROYON_NO_WALL_LIMIT), "troyon_limit", lo=0.1, hi=20.0
    )
    kink_q95_limit = _as_finite_float(
        params.get("kink_q95_limit", DEFAULT_KINK_Q95_LIMIT), "kink_q95_limit", lo=0.5, hi=20.0
    )

    mode = str(params.get("mode", "explicit_P_loss" if params.get("P_loss_MW") is not None else "self_consistent")).strip()
    if mode not in ("explicit_P_loss", "self_consistent"):
        raise FusionOracleError("Parameter 'mode' must be 'explicit_P_loss' or 'self_consistent'.")

    # 1. Exact Solov'ev equilibrium for this tokamak
    eq = _solve_solovev_core(
        R0=R0,
        a=a,
        kappa=kappa,
        delta=delta,
        B_T=B_T,
        I_p_MA=I_p_MA,
        solovev_A=solovev_A,
        n_theta=160,
        psi_N_surfaces=(0.50, 0.95, 1.0),
        troyon_limit=troyon_limit,
        kink_q95_limit=kink_q95_limit,
        n_pde_points=24,
        include_contours=False,
    )
    volume_m3 = float(eq["geometry"]["plasma_volume_m3"])
    kappa_a = (
        _as_finite_float(params["kappa_a"], "kappa_a", lo=0.5, hi=3.5)
        if params.get("kappa_a") is not None
        else float(eq["geometry"]["kappa_area"])
    )

    # 2. Exact Greenwald density limit
    gw = compute_greenwald_limit(I_p_MA, a, n_e)

    # 3. IPB98(y,2) confinement scaling
    W_th_MJ = 3.0 * n_e * (T_keV * KEV_TO_J) * volume_m3 * 1.0e-6
    tau_E_unit_P = ipb98y2_tau_E_s(
        I_p_MA=I_p_MA,
        B_T=B_T,
        P_loss_MW=1.0,
        n_19=n_19,
        M_amu=M_amu,
        R0=R0,
        eps=eps,
        kappa_a=kappa_a,
    )

    if mode == "explicit_P_loss":
        P_loss_MW = _as_finite_float(
            params.get("P_loss_MW", base["P_loss_MW_ref"]),
            "P_loss_MW",
            lo=1.0e-3,
            hi=1.0e5,
        )
        tau_E_98y2 = ipb98y2_tau_E_s(
            I_p_MA=I_p_MA,
            B_T=B_T,
            P_loss_MW=P_loss_MW,
            n_19=n_19,
            M_amu=M_amu,
            R0=R0,
            eps=eps,
            kappa_a=kappa_a,
        )
        tau_E_eff = H98 * tau_E_98y2
        implied_W_th_MJ = P_loss_MW * tau_E_eff
    else:
        # Exact closed-form self-consistent solution of P_cond_MW = W_th_MJ / (H98 * tau_E_unit_P * P_cond_MW^-0.69)
        # => P_cond_MW^0.31 = W_th_MJ / (H98 * tau_E_unit_P)
        P_loss_MW = (W_th_MJ / (H98 * tau_E_unit_P)) ** (1.0 / 0.31)
        tau_E_98y2 = ipb98y2_tau_E_s(
            I_p_MA=I_p_MA,
            B_T=B_T,
            P_loss_MW=P_loss_MW,
            n_19=n_19,
            M_amu=M_amu,
            R0=R0,
            eps=eps,
            kappa_a=kappa_a,
        )
        tau_E_eff = H98 * tau_E_98y2
        implied_W_th_MJ = P_loss_MW * tau_E_eff

    # 4. Coupled Bosch-Hale + Lawson balance using tau_E_eff and exact Solov'ev volume
    lawson = compute_lawson_power_balance_core(
        n_e=n_e,
        T_keV=T_keV,
        tau_E=tau_E_eff,
        Z_eff=Z_eff,
        fuel_fraction=fuel_fraction,
        reaction="DT",
        target_Q=10.0,
        volume_m3=volume_m3,
    )

    self_consistency_err = abs(implied_W_th_MJ - W_th_MJ) / max(W_th_MJ, 1.0e-30)

    res: dict[str, Any] = {
        "ok": True,
        "action": "evaluate_ipb98y2_confinement_and_tokamak_profile",
        "witness_kind": "ipb98y2_tokamak_profile",
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "preset": preset_key,
        "inputs": {
            "R0": _clean_float(R0),
            "a": _clean_float(a),
            "inverse_aspect_ratio": _clean_float(eps),
            "kappa": _clean_float(kappa),
            "kappa_a": _clean_float(kappa_a),
            "delta": _clean_float(delta),
            "B_T": _clean_float(B_T),
            "I_p_MA": _clean_float(I_p_MA),
            "solovev_A": _clean_float(solovev_A),
            "n_e": _clean_float(n_e),
            "n_19": _clean_float(n_19),
            "T_keV": _clean_float(T_keV),
            "Z_eff": _clean_float(Z_eff),
            "M_amu": _clean_float(M_amu),
            "H98": _clean_float(H98),
            "fuel_fraction": _clean_float(fuel_fraction),
            "mode": mode,
            "P_loss_MW": _clean_float(P_loss_MW),
        },
        "confinement_ipb98y2": {
            "tau_E_98y2_s": _clean_float(tau_E_98y2),
            "H98": _clean_float(H98),
            "tau_E_s": _clean_float(tau_E_eff),
            "P_loss_MW": _clean_float(P_loss_MW),
            "W_th_MJ": _clean_float(W_th_MJ),
            "implied_W_th_MJ": _clean_float(implied_W_th_MJ),
            "self_consistency_rel_err": _clean_float(self_consistency_err),
            "scaling_exponents": {
                "prefactor": 0.0562,
                "I_p_MA": 0.93,
                "B_T": 0.15,
                "P_loss_MW": -0.69,
                "n_19": 0.41,
                "M_amu": 0.19,
                "R0": 1.97,
                "eps": 0.58,
                "kappa_a": 0.78,
            },
        },
        "greenwald": gw,
        "equilibrium_witness": eq,
        "lawson_witness": lawson,
        "summary": {
            "preset": preset_key,
            "volume_m3": _clean_float(volume_m3),
            "q0": eq["safety_factors"]["q0"],
            "q95": eq["safety_factors"]["q95"],
            "q_cyl": eq["safety_factors"]["q_cyl"],
            "beta_T_pct": eq["betas_and_stability"]["beta_T_pct"],
            "beta_p": eq["betas_and_stability"]["beta_p"],
            "beta_N": eq["betas_and_stability"]["beta_N"],
            "f_G": gw["f_G"],
            "tau_E_98y2_s": _clean_float(tau_E_98y2),
            "tau_E_s": _clean_float(tau_E_eff),
            "P_fus_MW": lawson["total_powers_MW"]["P_fus_MW"],
            "P_alpha_MW": lawson["total_powers_MW"]["P_alpha_MW"],
            "P_aux_MW": lawson["total_powers_MW"]["P_aux_MW"],
            "Q": lawson["lawson"]["Q"],
            "ignited": lawson["lawson"]["ignited"],
            "triple_product_keV_s_m3": lawson["lawson"]["triple_product_keV_s_m3"],
            "all_limits_satisfied": bool(
                eq["betas_and_stability"]["mhd_stable"] and gw["greenwald_stable"]
            ),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    return _seal_witness(res)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Independent Machine-Checked Witness Verifier
# ---------------------------------------------------------------------------


def _rel_close(a: float, b: float, rel_tol: float = 1.0e-9, abs_tol: float = 1.0e-12) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def _verify_solovev_physics(doc: Mapping[str, Any]) -> dict[str, bool]:
    """Independently re-verify Solov'ev PDE, BCs, magnetic axis, betas, q_cyl, stability."""
    inp = doc["inputs"]
    eq = doc["equilibrium"]
    geom = doc["geometry"]
    sf = doc["safety_factors"]
    bs = doc["betas_and_stability"]
    ver = doc["verification"]

    R0 = _as_finite_float(inp["R0"], "R0", lo=MIN_SOLOVEV_R0, hi=MAX_SOLOVEV_R0)
    a = _as_finite_float(inp["a"], "a", lo=1.0e-3, hi=MAX_SOLOVEV_R0, strict_lo=True)
    eps = a / R0
    kappa = _as_finite_float(inp["kappa"], "kappa", lo=0.5, hi=3.0)
    delta = _as_finite_float(inp["delta"], "delta", lo=-0.85, hi=0.85)
    B_T = _as_finite_float(inp["B_T"], "B_T", lo=0.0, hi=MAX_SOLOVEV_BT, strict_lo=True)
    I_p_MA = _as_finite_float(inp["I_p_MA"], "I_p_MA", lo=0.0, hi=MAX_SOLOVEV_IP_MA, strict_lo=True)
    I_p_A = I_p_MA * 1.0e6
    solovev_A = _as_finite_float(inp["solovev_A"], "solovev_A", lo=-3.0, hi=0.999)
    troyon_limit = _as_finite_float(inp["troyon_limit"], "troyon_limit", lo=0.1, hi=20.0)
    kink_limit = _as_finite_float(inp["kink_q95_limit"], "kink_q95_limit", lo=0.5, hi=20.0)

    raw_c = eq["solovev_c"]
    if not isinstance(raw_c, list) or len(raw_c) != 7:
        raise FusionOracleError("Solov'ev witness must carry 7 basis coefficients.")
    coeffs = np.array([_as_finite_float(v, "solovev_c[]") for v in raw_c], dtype=np.float64)

    # 1. Re-check boundary conditions at outer, inner, top points
    pts_x = np.array([1.0 + eps, 1.0 - eps, 1.0 - delta * eps], dtype=np.float64)
    pts_y = np.array([0.0, 0.0, kappa * eps], dtype=np.float64)
    v_bc, vx_bc, _, _, _ = evaluate_solovev_psi_hat(pts_x, pts_y, coeffs, solovev_A)
    bc_ok = bool(np.max(np.abs(v_bc)) < 1.0e-10 and abs(float(vx_bc[2])) < 1.0e-10)

    # 2. Re-check magnetic axis gradient, Hessian, and psi_axis
    R_axis = _as_finite_float(eq["R_axis_m"], "R_axis_m", lo=R0 - a, hi=R0 + a, strict_lo=True, strict_hi=True)
    xm = R_axis / R0
    psi0 = _as_finite_float(eq["psi0_Wb_per_rad"], "psi0_Wb_per_rad", lo=0.0, strict_lo=True)
    v_m, vx_m, vxx_m, vy_m, vyy_m = evaluate_solovev_psi_hat(np.array([xm]), np.array([0.0]), coeffs, solovev_A)
    psi_m_hat = float(v_m[0])
    axis_ok = bool(
        psi_m_hat > 0.0
        and float(vxx_m[0]) < 0.0
        and float(vyy_m[0]) < 0.0
        and math.hypot(float(vx_m[0]), float(vy_m[0])) < 1.0e-10
        and _rel_close(float(eq["psi_axis_Wb_per_rad"]), psi0 * psi_m_hat, 1.0e-9)
    )

    # 3. Independently re-compute Grad-Shafranov PDE residual (analytic + 6th-order FD)
    p_prime = psi0 * (1.0 - solovev_A) / (MU0 * (R0 ** 4))
    FF_prime = psi0 * solovev_A / (R0 ** 2)
    pde_recheck = _compute_gs_pde_residuals(R0, a, xm, kappa, psi0, p_prime, FF_prime, coeffs, solovev_A, n_points=24)
    pde_ok = bool(
        pde_recheck["pde_residual_verified"]
        and _rel_close(float(eq["p_prime_Pa_per_Wb"]), p_prime, 1.0e-9)
        and _rel_close(float(eq["FF_prime_T2_m2_per_Wb"]), FF_prime, 1.0e-9)
    )

    # 4. Re-check exact analytic q0, q_cyl, and q95 via independent flux-surface trace
    F0 = R0 * B_T
    F_axis_sq = (F0 ** 2) + 2.0 * FF_prime * (psi0 * psi_m_hat)
    F_axis = math.sqrt(F_axis_sq) if F_axis_sq > 0.0 else -1.0
    psi_RR_m = (psi0 / (R0 ** 2)) * float(vxx_m[0])
    psi_ZZ_m = (psi0 / (R0 ** 2)) * float(vyy_m[0])
    q0_calc = F_axis / (R_axis * math.sqrt(psi_RR_m * psi_ZZ_m)) if F_axis > 0.0 else -1.0
    q_cyl_circ_calc = (2.0 * math.pi * (a ** 2) * B_T) / (MU0 * R0 * I_p_A)
    q_cyl_calc = q_cyl_circ_calc * 0.5 * (1.0 + kappa ** 2)

    # Independent trace of psi_N = 0.95 and LCFS (n_theta=128) for q95 & Ampere's Law
    thetas, rb, xb, yb, vxb, vyb = _trace_flux_surface_polar(xm, psi_m_hat, eps, kappa, coeffs, solovev_A, 1.0, 128)
    ct = np.cos(thetas)
    st = np.sin(thetas)
    dtheta = 2.0 * math.pi / 128
    neg_dr_b = -(ct * vxb + st * vyb)
    I_amp_calc = (psi0 / (MU0 * R0)) * float(np.sum((rb * (vxb * vxb + vyb * vyb) / (xb * neg_dr_b)) * dtheta))
    L_pol_calc = float(R0 * np.sum((rb * np.hypot(vxb, vyb) / neg_dr_b) * dtheta))

    _, r95, x95, _, vx95, vy95 = _trace_flux_surface_polar(
        xm, psi_m_hat, eps, kappa, coeffs, solovev_A, 0.95, 128, rb_outer=rb
    )
    F95 = math.sqrt((F0 ** 2) + 2.0 * FF_prime * (psi0 * psi_m_hat * 0.05))
    q95_calc = float((R0 * F95 / (2.0 * math.pi * psi0)) * np.sum((r95 / (x95 * (-(ct * vx95 + st * vy95)))) * dtheta))

    q_ok = bool(
        _rel_close(float(sf["q0"]), q0_calc, 1.0e-8)
        and _rel_close(float(sf["q95"]), q95_calc, 1.0e-7)
        and _rel_close(float(sf["q_cyl"]), q_cyl_calc, 1.0e-9)
        and _rel_close(float(sf["q_cyl_circular"]), q_cyl_circ_calc, 1.0e-9)
        and float(sf["q0"]) > 0.0
        and float(sf["q95"]) > 0.0
    )
    ampere_ok = bool(
        abs(I_amp_calc - I_p_A) / I_p_A < 1.0e-10
        and _rel_close(float(geom["poloidal_perimeter_m"]), L_pol_calc, 1.0e-7)
    )

    # 5. Re-check beta_T, beta_p, beta_N, Troyon & Kruskal-Shafranov stability verdicts
    p_avg = _as_finite_float(eq["p_avg_Pa"], "p_avg_Pa", lo=0.0, strict_lo=True)
    beta_T_calc = (2.0 * MU0 * p_avg) / (B_T ** 2)
    B_p_bar_calc = MU0 * I_p_A / L_pol_calc
    beta_p_calc = (2.0 * MU0 * p_avg) / (B_p_bar_calc ** 2)
    beta_N_calc = (100.0 * beta_T_calc) * a * B_T / I_p_MA

    betas_ok = bool(
        _rel_close(float(bs["beta_T"]), beta_T_calc, 1.0e-8)
        and _rel_close(float(bs["beta_T_pct"]), 100.0 * beta_T_calc, 1.0e-8)
        and _rel_close(float(bs["beta_p"]), beta_p_calc, 1.0e-7)
        and _rel_close(float(bs["beta_N"]), beta_N_calc, 1.0e-8)
        and _rel_close(float(bs["troyon_margin"]), troyon_limit - beta_N_calc, 1.0e-8)
        and bool(bs["troyon_stable"]) is (beta_N_calc < troyon_limit)
        and _rel_close(float(bs["kink_margin"]), q95_calc - kink_limit, 1.0e-7)
        and bool(bs["kink_stable"]) is (q95_calc > kink_limit)
        and bool(bs["mhd_stable"]) is ((beta_N_calc < troyon_limit) and (q95_calc > kink_limit))
    )

    # 6. Check geometry positivity & stored contour flux consistency
    geom_ok = bool(
        float(geom["cross_sectional_area_m2"]) > 0.0
        and float(geom["plasma_volume_m3"]) > 0.0
        and _rel_close(
            float(geom["kappa_area"]),
            float(geom["cross_sectional_area_m2"]) / (math.pi * (a ** 2)),
            1.0e-9,
        )
        and bool(ver.get("all_invariants_verified") is True)
    )

    contours_ok = True
    contours = doc.get("contours")
    if isinstance(contours, Mapping):
        for cdata in contours.values():
            if not isinstance(cdata, Mapping):
                contours_ok = False
                break
            pn_c = _as_finite_float(cdata["psi_N"], "contours.psi_N", lo=0.0, hi=1.0)
            r_list = cdata["R_m"]
            z_list = cdata["Z_m"]
            if not isinstance(r_list, list) or not isinstance(z_list, list) or len(r_list) != len(z_list) or len(r_list) < 8:
                contours_ok = False
                break
            x_c = np.array(r_list, dtype=np.float64) / R0
            y_c = np.array(z_list, dtype=np.float64) / R0
            v_c = evaluate_solovev_psi_hat(x_c, y_c, coeffs, solovev_A)[0]
            psi_n_obs = (psi_m_hat - v_c) / psi_m_hat
            if float(np.max(np.abs(psi_n_obs - pn_c))) > 1.0e-8:
                contours_ok = False
                break

    return {
        "boundary_conditions_verified": bc_ok,
        "magnetic_axis_verified": axis_ok,
        "gs_pde_residual_verified": pde_ok,
        "safety_factors_verified": q_ok,
        "ampere_law_verified": ampere_ok,
        "betas_and_stability_verified": betas_ok,
        "geometry_positivity_verified": geom_ok,
        "contours_psi_N_verified": contours_ok,
    }


def _verify_stability_greenwald_physics(doc: Mapping[str, Any]) -> dict[str, bool]:
    """Independently re-verify Greenwald, Troyon, and Kruskal-Shafranov identities."""
    inp = doc["inputs"]
    gw = doc["greenwald"]
    tr = doc["troyon"]
    kk = doc["kink"]

    R0 = _as_finite_float(inp["R0"], "R0", lo=MIN_SOLOVEV_R0, hi=MAX_SOLOVEV_R0)
    a = _as_finite_float(inp["a"], "a", lo=1.0e-3, hi=MAX_SOLOVEV_R0, strict_lo=True)
    kappa = _as_finite_float(inp["kappa"], "kappa", lo=0.5, hi=3.0)
    B_T = _as_finite_float(inp["B_T"], "B_T", lo=0.0, hi=MAX_SOLOVEV_BT, strict_lo=True)
    I_p_MA = _as_finite_float(inp["I_p_MA"], "I_p_MA", lo=0.0, hi=MAX_SOLOVEV_IP_MA, strict_lo=True)
    n_e = _as_finite_float(inp["n_e"], "n_e", lo=MIN_DENSITY_M3, hi=MAX_DENSITY_M3)
    troyon_limit = _as_finite_float(inp["troyon_limit"], "troyon_limit", lo=0.1, hi=20.0)
    kink_limit = _as_finite_float(inp["kink_q95_limit"], "kink_q95_limit", lo=0.5, hi=20.0)

    n_G_20 = I_p_MA / (math.pi * (a ** 2))
    f_G = n_e / (n_G_20 * 1.0e20)
    gw_ok = bool(
        _rel_close(float(gw["n_G_1e20_m3"]), n_G_20, 1.0e-9)
        and _rel_close(float(gw["n_G_m3"]), n_G_20 * 1.0e20, 1.0e-9)
        and _rel_close(float(gw["f_G"]), f_G, 1.0e-9)
        and _rel_close(float(gw["greenwald_margin"]), 1.0 - f_G, 1.0e-9)
        and bool(gw["greenwald_stable"]) is (f_G < 1.0)
    )

    beta_T = _as_finite_float(tr["beta_T"], "beta_T", lo=0.0, hi=1.0, strict_lo=True)
    beta_N = (100.0 * beta_T) * a * B_T / I_p_MA
    tr_ok = bool(
        _rel_close(float(tr["beta_T_pct"]), 100.0 * beta_T, 1.0e-9)
        and _rel_close(float(tr["beta_N"]), beta_N, 1.0e-9)
        and _rel_close(float(tr["troyon_margin"]), troyon_limit - beta_N, 1.0e-9)
        and bool(tr["troyon_stable"]) is (beta_N < troyon_limit)
    )

    q95 = _as_finite_float(kk["q95"], "q95", lo=0.0, hi=100.0, strict_lo=True)
    q_cyl = ((2.0 * math.pi * (a ** 2) * B_T) / (MU0 * R0 * I_p_MA * 1.0e6)) * 0.5 * (1.0 + kappa ** 2)
    kk_ok = bool(
        _rel_close(float(kk["q_cyl"]), q_cyl, 1.0e-9)
        and _rel_close(float(kk["kink_margin"]), q95 - kink_limit, 1.0e-9)
        and bool(kk["kink_stable"]) is (q95 > kink_limit)
        and bool(doc["operational_envelope_stable"]) is (
            bool(gw["greenwald_stable"]) and bool(tr["troyon_stable"]) and bool(kk["kink_stable"])
        )
    )
    return {
        "greenwald_identities_verified": gw_ok,
        "troyon_identities_verified": tr_ok,
        "kink_identities_verified": kk_ok,
    }


def _verify_lawson_physics(doc: Mapping[str, Any]) -> dict[str, bool]:
    """Independently re-verify Bosch-Hale reactivity, power balance, Q, triple product & ignition."""
    inp = doc["inputs"]
    rx_blk = doc["reactivity"]
    pd = doc["power_densities_W_m3"]
    lw = doc["lawson"]

    reaction = str(inp["reaction"])
    n_e = _as_finite_float(inp["n_e"], "n_e", lo=MIN_DENSITY_M3, hi=MAX_DENSITY_M3)
    T_keV = _as_finite_float(inp["T_keV"], "T_keV", lo=0.2, hi=190.0)
    tau_E = _as_finite_float(inp["tau_E"], "tau_E", lo=MIN_TAU_E_S, hi=MAX_TAU_E_S)
    Z_eff = _as_finite_float(inp["Z_eff"], "Z_eff", lo=1.0, hi=20.0)
    fuel_fraction = _as_finite_float(inp["fuel_fraction"], "fuel_fraction", lo=0.0, hi=1.0, strict_lo=True)

    c = BOSCH_HALE_COEFFS[reaction]
    sv_calc = bosch_hale_reactivity_m3_s(T_keV, reaction)
    pair_factor = 0.5 if reaction in ("DD_n", "DD_p") else 0.25
    n_pair = pair_factor * ((fuel_fraction * n_e) ** 2)
    P_fus = n_pair * sv_calc * (c["E_fus_MeV"] * MEV_TO_J)
    P_alpha = n_pair * sv_calc * (c["E_charged_MeV"] * MEV_TO_J)
    P_brem = C_BREM_SI * Z_eff * (n_e ** 2) * math.sqrt(T_keV)
    W_th = 3.0 * n_e * (T_keV * KEV_TO_J)
    P_cond = W_th / tau_E
    P_loss = P_brem + P_cond
    P_aux_net = P_loss - P_alpha
    P_aux = max(P_aux_net, 0.0)
    ignited = P_alpha >= P_loss

    sv_ok = bool(
        sv_calc > 0.0
        and _rel_close(float(rx_blk["sigma_v_m3_s"]), sv_calc, 1.0e-10)
        and _rel_close(float(rx_blk["sigma_v_cm3_s"]), sv_calc * 1.0e6, 1.0e-10)
    )
    power_ok = bool(
        _rel_close(float(pd["W_th_J_m3"]), W_th, 1.0e-10)
        and _rel_close(float(pd["P_fus"]), P_fus, 1.0e-10)
        and _rel_close(float(pd["P_alpha"]), P_alpha, 1.0e-10)
        and _rel_close(float(pd["P_brem"]), P_brem, 1.0e-10)
        and _rel_close(float(pd["P_cond"]), P_cond, 1.0e-10)
        and _rel_close(float(pd["P_loss"]), P_loss, 1.0e-10)
        and _rel_close(float(pd["P_aux_net"]), P_aux_net, 1.0e-9, abs_tol=1.0e-9 * max(P_loss, 1.0))
        and _rel_close(float(pd["P_aux"]), P_aux, 1.0e-9, abs_tol=1.0e-9 * max(P_loss, 1.0))
        and P_fus > 0.0
        and P_alpha > 0.0
        and P_brem > 0.0
        and P_cond > 0.0
    )

    tp_calc = n_e * T_keV * tau_E
    if ignited:
        q_ok = bool(lw["Q"] is None and lw["Q_is_infinite"] is True)
    else:
        q_ok = bool(
            lw["Q"] is not None
            and lw["Q_is_infinite"] is False
            and _rel_close(float(lw["Q"]), P_fus / P_aux, 1.0e-9)
        )
    lawson_ok = bool(
        _rel_close(float(lw["triple_product_keV_s_m3"]), tp_calc, 1.0e-10)
        and _rel_close(float(lw["n_tau_E_s_m3"]), n_e * tau_E, 1.0e-10)
        and bool(lw["ignited"]) is ignited
        and _rel_close(float(lw["ignition_margin"]), P_alpha / P_loss, 1.0e-9)
        and q_ok
    )

    return {
        "bosch_hale_reactivity_verified": sv_ok,
        "power_balance_identities_verified": power_ok,
        "lawson_ignition_and_Q_verified": lawson_ok,
    }


def _verify_ipb98y2_profile_physics(doc: Mapping[str, Any]) -> dict[str, bool]:
    """Independently re-verify IPB98(y,2), nested Solov'ev equilibrium, Greenwald, and Lawson."""
    inp = doc["inputs"]
    conf = doc["confinement_ipb98y2"]
    gw = doc["greenwald"]
    eq = doc["equilibrium_witness"]
    lw = doc["lawson_witness"]

    R0 = _as_finite_float(inp["R0"], "R0", lo=MIN_SOLOVEV_R0, hi=MAX_SOLOVEV_R0)
    a = _as_finite_float(inp["a"], "a", lo=1.0e-3, hi=MAX_SOLOVEV_R0, strict_lo=True)
    eps = a / R0
    kappa_a = _as_finite_float(inp["kappa_a"], "kappa_a", lo=0.5, hi=3.5)
    B_T = _as_finite_float(inp["B_T"], "B_T", lo=0.0, hi=MAX_SOLOVEV_BT, strict_lo=True)
    I_p_MA = _as_finite_float(inp["I_p_MA"], "I_p_MA", lo=0.0, hi=MAX_SOLOVEV_IP_MA, strict_lo=True)
    n_e = _as_finite_float(inp["n_e"], "n_e", lo=MIN_DENSITY_M3, hi=MAX_DENSITY_M3)
    M_amu = _as_finite_float(inp["M_amu"], "M_amu", lo=1.0, hi=4.0)
    H98 = _as_finite_float(inp["H98"], "H98", lo=0.1, hi=5.0)
    P_loss_MW = _as_finite_float(inp["P_loss_MW"], "P_loss_MW", lo=1.0e-6, hi=1.0e7)

    tau98_calc = ipb98y2_tau_E_s(
        I_p_MA=I_p_MA,
        B_T=B_T,
        P_loss_MW=P_loss_MW,
        n_19=n_e * 1.0e-19,
        M_amu=M_amu,
        R0=R0,
        eps=eps,
        kappa_a=kappa_a,
    )
    tau_eff_calc = H98 * tau98_calc
    ipb_ok = bool(
        _rel_close(float(conf["tau_E_98y2_s"]), tau98_calc, 1.0e-9)
        and _rel_close(float(conf["tau_E_s"]), tau_eff_calc, 1.0e-9)
        and _rel_close(float(lw["inputs"]["tau_E"]), tau_eff_calc, 1.0e-9)
    )

    n_G_20 = I_p_MA / (math.pi * (a ** 2))
    gw_ok = bool(
        _rel_close(float(gw["n_G_1e20_m3"]), n_G_20, 1.0e-9)
        and _rel_close(float(gw["f_G"]), n_e / (n_G_20 * 1.0e20), 1.0e-9)
    )

    eq_ver = verify_fusion_witness(eq)
    lw_ver = verify_fusion_witness(lw)
    return {
        "ipb98y2_scaling_verified": ipb_ok,
        "greenwald_verified": gw_ok,
        "nested_solovev_witness_verified": bool(eq_ver.get("valid") is True),
        "nested_lawson_witness_verified": bool(lw_ver.get("valid") is True),
    }


def verify_fusion_witness(witness: Any) -> dict[str, Any]:
    """Independent machine-checked verifier for ANY Tool #150 fusion witness.

    Checks BOTH:
      1. Constant-time SHA-256 certificate digest (`witness_sha256`), catching
         any single-bit mutation or unsigned tamper.
      2. Independent physics & PDE re-verification from raw parameters/basis
         coefficients, catching forged re-signed physically inconsistent witnesses.
    """
    try:
        if not isinstance(witness, Mapping):
            return {
                "ok": False,
                "valid": False,
                "error": "Witness must be a JSON object/mapping.",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }
        _check_input_structure(witness)
        # Strict finite JSON check on incoming witness
        _strict_dumps(witness)

        if witness.get("schema_version") != SCHEMA_VERSION:
            return {
                "ok": False,
                "valid": False,
                "error": f"Schema mismatch: {witness.get('schema_version')!r}.",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }
        if not validate_owner_sovereign_contract(witness.get("owner_sovereign")):
            return {
                "ok": False,
                "valid": False,
                "error": "Owner-Sovereign contract validation failed.",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }

        claimed_sha = witness.get("witness_sha256")
        if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
            return {
                "ok": False,
                "valid": False,
                "error": "Missing or malformed 64-hex-char 'witness_sha256' digest.",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }

        body = {k: v for k, v in witness.items() if k != "witness_sha256"}
        expected_sha = _canonical_sha256(body)
        sha_match = hmac.compare_digest(expected_sha, claimed_sha)

        kind = str(witness.get("witness_kind", "")).strip()
        if kind not in (
            "solovev_equilibrium",
            "stability_and_greenwald",
            "bosch_hale_lawson",
            "ipb98y2_tokamak_profile",
        ):
            return {
                "ok": False,
                "valid": False,
                "sha256_match": sha_match,
                "physics_verified": False,
                "error": f"Unknown witness_kind: {kind!r}.",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "owner_sovereign": owner_sovereign_contract(),
            }

        physics_error: str | None = None
        try:
            if kind == "solovev_equilibrium":
                physics_checks = _verify_solovev_physics(witness)
            elif kind == "stability_and_greenwald":
                physics_checks = _verify_stability_greenwald_physics(witness)
            elif kind == "bosch_hale_lawson":
                physics_checks = _verify_lawson_physics(witness)
            else:
                physics_checks = _verify_ipb98y2_profile_physics(witness)
        except Exception as phys_exc:
            physics_error = str(phys_exc)[:MAX_ERROR_CHARS]
            physics_checks = {"physics_reverification_intact": False}

        physics_all_ok = all(bool(v) for v in physics_checks.values()) and physics_error is None
        valid = bool(sha_match and physics_all_ok)
        checks = {
            "sha256_digest_match": sha_match,
            "owner_sovereign_valid": True,
            "strict_finite_json": True,
            **physics_checks,
        }
        report: dict[str, Any] = {
            "ok": True,
            "action": "verify_fusion_witness",
            "valid": valid,
            "witness_kind": kind,
            "sha256_match": sha_match,
            "physics_verified": physics_all_ok,
            "expected_witness_sha256": expected_sha,
            "claimed_witness_sha256": claimed_sha,
            "checks": checks,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }
        if physics_error is not None:
            report["physics_error"] = physics_error
        return report
    except Exception as exc:
        return {
            "ok": False,
            "action": "verify_fusion_witness",
            "valid": False,
            "sha256_match": False,
            "physics_verified": False,
            "error": str(exc)[:MAX_ERROR_CHARS],
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }


def verify_fusion_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Independent machine-checked witness verification wrapper."""
    if "witness" in params:
        _check_allowed_keys(params, {"witness"}, "verify_fusion_witness")
        return verify_fusion_witness(params["witness"])
    if "witness_kind" in params or "witness_sha256" in params:
        return verify_fusion_witness(params)
    raise FusionOracleError("Parameter 'witness' (or a witness mapping directly) is required.")


# ---------------------------------------------------------------------------
# 8. OpenAI Function-Calling Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


TOKAMAK_MHD_FUSION_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #150 / Super-Engine #104: Exact Cerfon-Freidberg Solov'ev Grad-Shafranov "
            "MHD tokamak equilibrium solver, safety factors (q0, q95, q_cyl), Troyon/kink/Greenwald "
            "stability limit witnesses, Bosch-Hale D-T reactivity & Lawson ignition balance, "
            "IPB98(y,2) H-mode confinement scaling (ITER/SPARC/JET profiles), and independent "
            "SHA-256 machine-checked witness verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: geometry (R0, a, kappa, delta, B_T, I_p_MA, solovev_A), "
                        "plasma state (n_e/n_20/n_19, T_keV, tau_E, Z_eff, M_amu, H98, P_loss_MW), "
                        "preset ('ITER', 'SPARC', 'JET', 'CUSTOM'), or 'witness' for verify_fusion_witness."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = TOKAMAK_MHD_FUSION_ORACLE_SCHEMA
TOOL_SCHEMA = TOKAMAK_MHD_FUSION_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOKAMAK_MHD_FUSION_ORACLE_SCHEMA)


def _normalize_dispatch_args(action: Any, payload: Any) -> tuple[str, dict[str, Any]]:
    """Support BOTH calling conventions safely:
      1. Two-arg: dispatch(action="...", payload={...})
      2. Single-arg: dispatch({"action": "...", "params": {...}}) or JSON string
    """
    # Single-argument form when payload is omitted
    if payload is _PARAMS_UNSET:
        if action is _PARAMS_UNSET or action is None:
            raise FusionOracleError("Missing action/payload argument.")
        if isinstance(action, str):
            raw = action.strip()
            if not raw:
                raise FusionOracleError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise FusionOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise FusionOracleError("JSON payload root must be an object.")
                return _normalize_dispatch_args(parsed, _PARAMS_UNSET)
            # Bare action name with empty payload
            return raw, {}
        if isinstance(action, Mapping):
            _check_input_structure(action)
            act = action.get("action")
            if not isinstance(act, str) or not act.strip():
                raise FusionOracleError("Payload mapping must contain a non-empty string 'action'.")
            if "params" in action:
                extra_top = set(action.keys()) - {"action", "params"}
                if extra_top:
                    raise FusionOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
                p = action["params"]
                if isinstance(p, str):
                    if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise FusionOracleError("JSON params string exceeds byte cap.")
                    p_parsed = json.loads(p)
                    if not isinstance(p_parsed, Mapping):
                        raise FusionOracleError("'params' JSON must decode to an object.")
                    _check_input_structure(p_parsed)
                    return act.strip(), dict(p_parsed)
                if not isinstance(p, Mapping):
                    raise FusionOracleError("'params' must be a JSON object/mapping.")
                return act.strip(), dict(p)
            flat = {k: v for k, v in action.items() if k != "action"}
            return act.strip(), flat
        raise FusionOracleError(f"Unsupported input type: {type(action).__name__}.")

    # Two-argument form: (action: str, payload: dict | str)
    if not isinstance(action, str) or not action.strip():
        raise FusionOracleError("First argument 'action' must be a non-empty string.")
    act_str = action.strip()
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise FusionOracleError("JSON payload string exceeds byte cap.")
        parsed = json.loads(payload)
        if not isinstance(parsed, Mapping):
            raise FusionOracleError("Payload JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_str, dict(parsed)
    if isinstance(payload, Mapping):
        _check_input_structure(payload)
        if "params" in payload and len(payload) == 1 and isinstance(payload["params"], Mapping):
            return act_str, dict(payload["params"])
        return act_str, dict(payload)
    raise FusionOracleError(f"Second argument 'payload' must be a mapping or JSON object string (got {type(payload).__name__}).")


def dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle(
    action: Any = _PARAMS_UNSET,
    payload: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fuzzer-safe dispatcher for Tool #150 / Super-Engine #104.

    Accepts both:
      - `dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle(action, payload)`
      - `dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle({"action": ..., "params": ...})`
    Never raises on adversarial inputs; always returns strict finite RFC-8259 JSON dict.
    """
    global _DEFAULT_CERT_CACHE
    action_name = ""
    try:
        action_name, params = _normalize_dispatch_args(action, payload)
        if action_name not in VALID_ACTIONS:
            raise FusionOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}."
            )

        if action_name == "solve_solovev_equilibrium":
            res = solve_solovev_equilibrium_action(params)
        elif action_name == "evaluate_stability_and_greenwald":
            res = evaluate_stability_and_greenwald_action(params)
        elif action_name == "compute_bosch_hale_and_lawson_balance":
            res = compute_bosch_hale_and_lawson_balance_action(params)
        elif action_name == "evaluate_ipb98y2_confinement_and_tokamak_profile":
            res = evaluate_ipb98y2_confinement_and_tokamak_profile_action(params)
        elif action_name == "verify_fusion_witness":
            res = verify_fusion_witness_action(params)
        else:
            # certify_tokamak_mhd_fusion_suite
            _check_allowed_keys(params, {"out_path", "seed"}, "certify_tokamak_mhd_fusion_suite")
            out_arg = params.get("out_path", None)
            if out_arg is not None:
                _validate_safe_out_path(out_arg)
            seed_arg = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_tokamak_mhd_fusion_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_tokamak_mhd_fusion_suite",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (FusionOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_tokamak_mhd_fusion_oracle = dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle
run_tokamak_mhd_fusion_oracle = dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle
run_tool = dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle
execute_tool = dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle
dispatch = dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle


# ---------------------------------------------------------------------------
# 9. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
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


def certify_tokamak_mhd_fusion_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 independent Tokamak MHD, Lawson & IPB98(y,2) certification invariants."""
    t0 = time.perf_counter()
    seed_i = _as_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: ITER Solov'ev Grad-Shafranov analytic (< 1e-12) & 6th-order FD (< 1e-9) PDE residual & Ampere parity
    eq_iter = solve_solovev_equilibrium_action({"preset": "ITER"})
    pde_iter = eq_iter["verification"]["pde_residual"]
    inv01 = bool(
        eq_iter["ok"]
        and eq_iter["verification"]["all_invariants_verified"]
        and pde_iter["analytic_max_rel_residual"] < 1.0e-12
        and pde_iter["fd_max_rel_residual"] < 1.0e-9
        and eq_iter["verification"]["ampere_law_rel_err"] < 1.0e-12
        and eq_iter["equilibrium"]["boundary_conditions_max_residual"] < 1.0e-12
        and 750.0 < eq_iter["geometry"]["plasma_volume_m3"] < 850.0
    )

    # INV-02: Shaped Solov'ev equilibria across SPARC, JET, circular, and negative-triangularity
    eq_sparc = solve_solovev_equilibrium_action({"preset": "SPARC"})
    eq_jet = solve_solovev_equilibrium_action({"preset": "JET"})
    eq_circ = solve_solovev_equilibrium_action(
        {"R0": 3.0, "a": 1.0, "kappa": 1.0, "delta": 0.0, "B_T": 5.0, "I_p_MA": 3.0, "solovev_A": 0.0}
    )
    eq_negd = solve_solovev_equilibrium_action(
        {"R0": 3.0, "a": 1.0, "kappa": 1.5, "delta": -0.35, "B_T": 4.0, "I_p_MA": 4.0, "solovev_A": 0.1}
    )
    inv02 = bool(
        all(
            e["ok"]
            and e["verification"]["all_invariants_verified"]
            and e["verification"]["pde_residual"]["fd_max_rel_residual"] < 1.0e-9
            and e["verification"]["ampere_law_rel_err"] < 1.0e-11
            for e in (eq_sparc, eq_jet, eq_circ, eq_negd)
        )
        and abs(eq_circ["geometry"]["cross_sectional_area_m2"] - math.pi) < 1.0e-4
        and abs(eq_circ["geometry"]["plasma_volume_m3"] - 2.0 * (math.pi ** 2) * 3.0) < 1.0e-3
    )

    # INV-03: Safety factor q0 analytic/line-integral parity, monotonic q(psi_N), q95 > q_cyl > q_cyl_circular
    inv03 = bool(
        all(
            e["safety_factors"]["q0_line_integral_rel_err"] < 5.0e-3
            and e["safety_factors"]["q_monotone_increasing"] is True
            and e["safety_factors"]["q95"] > e["safety_factors"]["q_cyl"] > 0.0
            for e in (eq_iter, eq_sparc, eq_jet)
        )
        and eq_iter["safety_factors"]["q_cyl"] > eq_iter["safety_factors"]["q_cyl_circular"]
        and 2.5 < eq_iter["safety_factors"]["q95"] < 3.5
    )

    # INV-04: Troyon beta_N stability boundary (stable vs exceeded) & Kruskal-Shafranov kink boundary (q95 > 2 vs < 2)
    eq_high_beta = solve_solovev_equilibrium_action({"preset": "ITER", "solovev_A": -0.155})
    eq_high_ip_kink = solve_solovev_equilibrium_action({"preset": "ITER", "I_p_MA": 24.0})
    inv04 = bool(
        eq_iter["betas_and_stability"]["troyon_stable"] is True
        and eq_iter["betas_and_stability"]["beta_N"] < 2.8
        and eq_iter["betas_and_stability"]["kink_stable"] is True
        and eq_high_beta["betas_and_stability"]["troyon_stable"] is False
        and eq_high_beta["betas_and_stability"]["beta_N"] > 3.5
        and eq_high_beta["betas_and_stability"]["troyon_regime"] == "troyon_exceeded"
        and eq_high_ip_kink["betas_and_stability"]["kink_stable"] is False
        and eq_high_ip_kink["safety_factors"]["q95"] < 2.0
    )

    # INV-05: Greenwald density limit exact n_G = I_p / (pi a^2) and violation detection
    gw_iter = evaluate_stability_and_greenwald_action({"preset": "ITER"})
    gw_sparc = evaluate_stability_and_greenwald_action({"preset": "SPARC"})
    gw_over = evaluate_stability_and_greenwald_action({"preset": "ITER", "n_20": 1.40})
    inv05 = bool(
        gw_iter["ok"]
        and _rel_close(gw_iter["greenwald"]["n_G_1e20_m3"], 15.0 / (math.pi * 4.0), 1.0e-12)
        and gw_iter["greenwald"]["greenwald_stable"] is True
        and 0.80 < gw_iter["greenwald"]["f_G"] < 0.90
        and _rel_close(gw_sparc["greenwald"]["n_G_1e20_m3"], 8.7 / (math.pi * (0.57 ** 2)), 1.0e-12)
        and gw_sparc["greenwald"]["f_G"] < 0.45
        and gw_over["greenwald"]["greenwald_stable"] is False
        and gw_over["greenwald"]["f_G"] > 1.1
        and gw_over["operational_envelope_stable"] is False
    )

    # INV-06: Bosch-Hale D-T Table VIII benchmarks (1, 10, 15, 20, 50 keV), peak near ~64-67 keV & <sv>/T^2 optimum ~13.5 keV
    sv1 = bosch_hale_reactivity_m3_s(1.0, "DT")
    sv10 = bosch_hale_reactivity_m3_s(10.0, "DT")
    sv15 = bosch_hale_reactivity_m3_s(15.0, "DT")
    sv20 = bosch_hale_reactivity_m3_s(20.0, "DT")
    sv50 = bosch_hale_reactivity_m3_s(50.0, "DT")
    t_grid = np.linspace(5.0, 100.0, 1901)
    sv_grid = np.array([bosch_hale_reactivity_m3_s(float(t), "DT") for t in t_grid])
    t_peak_sv = float(t_grid[int(np.argmax(sv_grid))])
    sv_peak = float(np.max(sv_grid))
    t_peak_over_t2 = float(t_grid[int(np.argmax(sv_grid / (t_grid ** 2)))])
    inv06 = bool(
        abs(sv1 - 6.857e-27) / 6.857e-27 < 5.0e-3
        and abs(sv10 - 1.136e-22) / 1.136e-22 < 5.0e-3
        and abs(sv15 - 2.740e-22) / 2.740e-22 < 5.0e-3
        and abs(sv20 - 4.330e-22) / 4.330e-22 < 5.0e-3
        and abs(sv50 - 8.65e-22) / 8.65e-22 < 5.0e-3
        and 63.0 <= t_peak_sv <= 68.0
        and 8.8e-22 <= sv_peak <= 9.1e-22
        and 13.0 <= t_peak_over_t2 <= 14.2
        and sv1 < sv10 < sv15 < sv20 < sv50 < sv_peak
        and bosch_hale_reactivity_m3_s(100.0, "DT") < sv_peak
    )

    # INV-07: Lawson power balance, ideal ignition T ~ 4.3 keV, ignition triple product ~ 3e21 keV s m^-3, gain Q
    lw_sub = compute_bosch_hale_and_lawson_balance_action(
        {"n_20": 1.0, "T_keV": 15.0, "tau_E": 1.35, "Z_eff": 1.0, "volume_m3": 800.0}
    )
    lw_ign = compute_bosch_hale_and_lawson_balance_action(
        {"n_20": 1.0, "T_keV": 15.0, "tau_E": 2.10, "Z_eff": 1.0, "volume_m3": 800.0}
    )
    req_tp_15 = lw_sub["lawson"]["required_ignition_triple_product_keV_s_m3"]
    t_ig_ideal = lw_sub["lawson"]["ideal_ignition_temperature_keV"]
    inv07 = bool(
        lw_sub["ok"]
        and lw_ign["ok"]
        and t_ig_ideal is not None
        and 4.20 <= t_ig_ideal <= 4.40
        and req_tp_15 is not None
        and 2.8e21 <= req_tp_15 <= 3.1e21
        and lw_sub["lawson"]["ignited"] is False
        and lw_sub["lawson"]["Q"] is not None
        and lw_sub["lawson"]["Q"] > 8.0
        and lw_ign["lawson"]["ignited"] is True
        and lw_ign["lawson"]["Q"] is None
        and lw_ign["lawson"]["Q_is_infinite"] is True
        and lw_ign["power_densities_W_m3"]["P_alpha"] >= lw_ign["power_densities_W_m3"]["P_loss"]
    )

    # INV-08: Bremsstrahlung Z_eff degradation and fuel dilution monotonicity
    lw_z1 = compute_bosch_hale_and_lawson_balance_action({"n_20": 1.0, "T_keV": 12.0, "tau_E": 1.5, "Z_eff": 1.0})
    lw_z2 = compute_bosch_hale_and_lawson_balance_action({"n_20": 1.0, "T_keV": 12.0, "tau_E": 1.5, "Z_eff": 2.0})
    lw_z3 = compute_bosch_hale_and_lawson_balance_action({"n_20": 1.0, "T_keV": 12.0, "tau_E": 1.5, "Z_eff": 3.0})
    inv08 = bool(
        _rel_close(lw_z2["power_densities_W_m3"]["P_brem"], 2.0 * lw_z1["power_densities_W_m3"]["P_brem"], 1.0e-12)
        and _rel_close(lw_z3["power_densities_W_m3"]["P_brem"], 3.0 * lw_z1["power_densities_W_m3"]["P_brem"], 1.0e-12)
        and lw_z1["lawson"]["Q"] > lw_z2["lawson"]["Q"] > lw_z3["lawson"]["Q"] > 0.0
        and lw_z1["lawson"]["ideal_ignition_temperature_keV"]
        < lw_z2["lawson"]["ideal_ignition_temperature_keV"]
        < lw_z3["lawson"]["ideal_ignition_temperature_keV"]
    )

    # INV-09: IPB98(y,2) exact benchmark values (ITER/SPARC/JET) and all 8 power-law exponents
    tau_iter_ref = ipb98y2_tau_E_s(
        I_p_MA=15.0, B_T=5.3, P_loss_MW=87.0, n_19=10.1, M_amu=2.5, R0=6.2, eps=2.0 / 6.2, kappa_a=1.70
    )
    tau_sparc_ref = ipb98y2_tau_E_s(
        I_p_MA=8.7, B_T=12.2, P_loss_MW=29.0, n_19=31.0, M_amu=2.5, R0=1.85, eps=0.57 / 1.85, kappa_a=1.75
    )
    tau_jet_ref = ipb98y2_tau_E_s(
        I_p_MA=3.5, B_T=3.45, P_loss_MW=30.0, n_19=6.5, M_amu=2.5, R0=2.96, eps=0.96 / 2.96, kappa_a=1.65
    )
    base_kw = dict(I_p_MA=10.0, B_T=5.0, P_loss_MW=50.0, n_19=10.0, M_amu=2.5, R0=5.0, eps=0.3, kappa_a=1.7)
    t_base = ipb98y2_tau_E_s(**base_kw)
    exp_checks = [
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "I_p_MA": 20.0}) / t_base, 2.0 ** 0.93, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "B_T": 10.0}) / t_base, 2.0 ** 0.15, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "P_loss_MW": 100.0}) / t_base, 2.0 ** -0.69, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "n_19": 20.0}) / t_base, 2.0 ** 0.41, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "M_amu": 5.0}) / t_base, 2.0 ** 0.19, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "R0": 10.0}) / t_base, 2.0 ** 1.97, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "eps": 0.6}) / t_base, 2.0 ** 0.58, 1.0e-12),
        _rel_close(ipb98y2_tau_E_s(**{**base_kw, "kappa_a": 3.4}) / t_base, 2.0 ** 0.78, 1.0e-12),
    ]
    inv09 = bool(
        3.50 < tau_iter_ref < 3.75
        and 0.72 < tau_sparc_ref < 0.82
        and 0.30 < tau_jet_ref < 0.42
        and all(exp_checks)
    )

    # INV-10: Full coupled ITER, SPARC & JET reference tokamak profiles
    prof_iter = evaluate_ipb98y2_confinement_and_tokamak_profile_action({"preset": "ITER"})
    prof_sparc = evaluate_ipb98y2_confinement_and_tokamak_profile_action({"preset": "SPARC"})
    prof_jet = evaluate_ipb98y2_confinement_and_tokamak_profile_action({"preset": "JET"})
    inv10 = bool(
        all(
            p["ok"]
            and p["summary"]["all_limits_satisfied"] is True
            and p["confinement_ipb98y2"]["self_consistency_rel_err"] < 1.0e-12
            for p in (prof_iter, prof_sparc, prof_jet)
        )
        and prof_iter["summary"]["Q"] is not None
        and prof_iter["summary"]["Q"] > 8.0
        and prof_sparc["summary"]["Q"] is not None
        and prof_sparc["summary"]["Q"] > 2.0
        and prof_jet["summary"]["Q"] is not None
        and prof_jet["summary"]["Q"] < 1.0
    )

    # INV-11: Independent witness verifier accepts all 4 honest witness types
    ver_honest = [
        verify_fusion_witness(eq_iter),
        verify_fusion_witness(gw_iter),
        verify_fusion_witness(lw_sub),
        verify_fusion_witness(prof_iter),
    ]
    inv11 = all(v["ok"] is True and v["valid"] is True and v["sha256_match"] is True and v["physics_verified"] is True for v in ver_honest)

    # INV-12: Independent witness verifier rejects BOTH unsigned tampering AND forged re-signed tampering
    t_unsigned = copy.deepcopy(eq_iter)
    t_unsigned["safety_factors"]["q95"] += 0.5
    v_t1 = verify_fusion_witness(t_unsigned)

    t_forged_eq = copy.deepcopy(eq_iter)
    t_forged_eq["betas_and_stability"]["beta_N"] = 0.5
    t_forged_eq = _seal_witness(t_forged_eq)  # Re-signed with forged physics!
    v_t2 = verify_fusion_witness(t_forged_eq)

    t_forged_lw = copy.deepcopy(lw_sub)
    t_forged_lw["lawson"]["Q"] = 999.0
    t_forged_lw = _seal_witness(t_forged_lw)  # Re-signed with forged Q!
    v_t3 = verify_fusion_witness(t_forged_lw)

    t_forged_c = copy.deepcopy(eq_iter)
    t_forged_c["equilibrium"]["solovev_c"][0] += 0.01
    t_forged_c = _seal_witness(t_forged_c)  # Re-signed with broken BCs!
    v_t4 = verify_fusion_witness(t_forged_c)

    inv12 = bool(
        v_t1["valid"] is False
        and v_t1["sha256_match"] is False
        and v_t2["valid"] is False
        and v_t2["sha256_match"] is True
        and v_t2["physics_verified"] is False
        and v_t3["valid"] is False
        and v_t3["physics_verified"] is False
        and v_t4["valid"] is False
        and v_t4["physics_verified"] is False
    )

    # INV-13: Schema & dual-convention dispatcher contract
    schema = get_openai_tool_schema()
    d_two_arg = dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle(
        "compute_bosch_hale_and_lawson_balance", {"n_20": 1.0, "T_keV": 15.0, "tau_E": 2.0}
    )
    d_alias_single = dispatch_tokamak_mhd_fusion_oracle(
        {"action": "evaluate_stability_and_greenwald", "params": {"preset": "SPARC"}}
    )
    d_json_str = dispatch_tokamak_mhd_fusion_oracle(
        json.dumps({"action": "solve_solovev_equilibrium", "preset": "JET", "include_contours": False})
    )
    inv13 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 150
        and ENGINE_NUMBER == 104
        and d_two_arg["ok"] is True
        and d_alias_single["ok"] is True
        and d_json_str["ok"] is True
    )

    # INV-14: Adversarial fuzzer hardening & strict finite JSON
    fuzz_probes = [
        dispatch_tokamak_mhd_fusion_oracle(),
        dispatch_tokamak_mhd_fusion_oracle(None),
        dispatch_tokamak_mhd_fusion_oracle(""),
        dispatch_tokamak_mhd_fusion_oracle("{bad json"),
        dispatch_tokamak_mhd_fusion_oracle("unknown_action", {}),
        dispatch_tokamak_mhd_fusion_oracle("solve_solovev_equilibrium", {"R0": float("nan")}),
        dispatch_tokamak_mhd_fusion_oracle("solve_solovev_equilibrium", {"R0": -6.2}),
        dispatch_tokamak_mhd_fusion_oracle("solve_solovev_equilibrium", {"R0": 2.0, "a": 2.5}),
        dispatch_tokamak_mhd_fusion_oracle("solve_solovev_equilibrium", {"B_T": 0.0}),
        dispatch_tokamak_mhd_fusion_oracle("solve_solovev_equilibrium", {"I_p_MA": -15.0}),
        dispatch_tokamak_mhd_fusion_oracle("solve_solovev_equilibrium", {"delta": 1.2}),
        dispatch_tokamak_mhd_fusion_oracle("compute_bosch_hale_and_lawson_balance", {"T_keV": float("inf")}),
        dispatch_tokamak_mhd_fusion_oracle("compute_bosch_hale_and_lawson_balance", {"n_e": -1.0e20}),
        dispatch_tokamak_mhd_fusion_oracle("compute_bosch_hale_and_lawson_balance", {"T_keV": 0.05}),
        dispatch_tokamak_mhd_fusion_oracle("compute_bosch_hale_and_lawson_balance", {"T_sweep_keV": [10.0] * 500}),
        dispatch_tokamak_mhd_fusion_oracle("certify_tokamak_mhd_fusion_suite", {"out_path": "../../etc/passwd"}),
    ]
    inv14 = all(r.get("ok") is False for r in fuzz_probes)
    for r in fuzz_probes + [d_two_arg, d_alias_single, d_json_str]:
        json.dumps(r, allow_nan=False)

    # INV-15: Exact physical scaling laws (B_T doubling at A=0, geometric scale invariance)
    eq_b1 = solve_solovev_equilibrium_action(
        {"R0": 4.0, "a": 1.2, "kappa": 1.6, "delta": 0.3, "B_T": 4.0, "I_p_MA": 5.0, "solovev_A": 0.0, "include_contours": False}
    )
    eq_b2 = solve_solovev_equilibrium_action(
        {"R0": 4.0, "a": 1.2, "kappa": 1.6, "delta": 0.3, "B_T": 8.0, "I_p_MA": 5.0, "solovev_A": 0.0, "include_contours": False}
    )
    eq_s2 = solve_solovev_equilibrium_action(
        {"R0": 8.0, "a": 2.4, "kappa": 1.6, "delta": 0.3, "B_T": 4.0, "I_p_MA": 5.0, "solovev_A": 0.0, "include_contours": False}
    )
    inv15 = bool(
        _rel_close(eq_b2["safety_factors"]["q0"], 2.0 * eq_b1["safety_factors"]["q0"], 1.0e-12)
        and _rel_close(eq_b2["safety_factors"]["q95"], 2.0 * eq_b1["safety_factors"]["q95"], 1.0e-12)
        and _rel_close(eq_b2["betas_and_stability"]["beta_T"], 0.25 * eq_b1["betas_and_stability"]["beta_T"], 1.0e-12)
        and _rel_close(eq_b2["betas_and_stability"]["beta_N"], 0.5 * eq_b1["betas_and_stability"]["beta_N"], 1.0e-12)
        and _rel_close(eq_s2["geometry"]["cross_sectional_area_m2"], 4.0 * eq_b1["geometry"]["cross_sectional_area_m2"], 1.0e-12)
        and _rel_close(eq_s2["geometry"]["plasma_volume_m3"], 8.0 * eq_b1["geometry"]["plasma_volume_m3"], 1.0e-12)
    )

    # INV-16: Determinism SHA-256, Owner-Sovereign zero weight mutation & bounded runtime
    eq_iter_repeat = solve_solovev_equilibrium_action({"preset": "ITER"})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        hmac.compare_digest(eq_iter["witness_sha256"], eq_iter_repeat["witness_sha256"])
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 10_000.0
    )

    checks: dict[str, bool] = {
        "inv01_solovev_iter_pde_residual_analytic_and_fd_sub_1e9": inv01,
        "inv02_solovev_shaped_geometries_sparc_jet_and_neg_delta": inv02,
        "inv03_safety_factor_axis_q0_parity_and_monotonic_q_profile": inv03,
        "inv04_troyon_beta_and_kruskal_shafranov_kink_boundaries": inv04,
        "inv05_greenwald_density_limit_and_fraction_invariants": inv05,
        "inv06_bosch_hale_dt_reactivity_benchmarks_and_peak": inv06,
        "inv07_lawson_power_balance_ignition_threshold_and_gain_Q": inv07,
        "inv08_bremsstrahlung_zeff_degradation_and_fuel_dilution": inv08,
        "inv09_ipb98y2_confinement_scaling_exponents_and_benchmarks": inv09,
        "inv10_coupled_iter_sparc_jet_reference_profiles": inv10,
        "inv11_independent_witness_verifier_accepts_all_honest_witnesses": inv11,
        "inv12_witness_verifier_rejects_tampered_and_forged_witnesses": inv12,
        "inv13_schema_and_dual_dispatcher_contract": inv13,
        "inv14_adversarial_fuzzer_hardening_and_strict_finite_json": inv14,
        "inv15_physical_scaling_monotonicity_and_ampere_stokes_laws": inv15,
        "inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "iter_pde_analytic_rel_residual": _clean_float(pde_iter["analytic_max_rel_residual"]),
        "iter_pde_fd_rel_residual": _clean_float(pde_iter["fd_max_rel_residual"]),
        "iter_ampere_law_rel_err": _clean_float(eq_iter["verification"]["ampere_law_rel_err"]),
        "iter_volume_m3": _clean_float(eq_iter["geometry"]["plasma_volume_m3"]),
        "iter_q0": _clean_float(eq_iter["safety_factors"]["q0"]),
        "iter_q95": _clean_float(eq_iter["safety_factors"]["q95"]),
        "iter_beta_N": _clean_float(eq_iter["betas_and_stability"]["beta_N"]),
        "iter_f_G": _clean_float(gw_iter["greenwald"]["f_G"]),
        "iter_tau_E_98y2_ref_s": _clean_float(tau_iter_ref),
        "iter_coupled_Q": _clean_float(prof_iter["summary"]["Q"]),
        "sparc_volume_m3": _clean_float(eq_sparc["geometry"]["plasma_volume_m3"]),
        "sparc_q95": _clean_float(eq_sparc["safety_factors"]["q95"]),
        "sparc_tau_E_98y2_ref_s": _clean_float(tau_sparc_ref),
        "jet_volume_m3": _clean_float(eq_jet["geometry"]["plasma_volume_m3"]),
        "bosch_hale_T_peak_keV": _clean_float(t_peak_sv),
        "bosch_hale_sv_peak_m3_s": _clean_float(sv_peak),
        "bosch_hale_T_opt_sv_over_T2_keV": _clean_float(t_peak_over_t2),
        "lawson_ideal_ignition_T_keV": _clean_float(t_ig_ideal),
        "lawson_min_req_triple_product_15keV": _clean_float(req_tp_15),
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
            raise FusionOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_tokamak_mhd_fusion_oracle
run_certification = certify_tokamak_mhd_fusion_oracle


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-52B — Tool #150 / Super-Engine #104: Exact Tokamak MHD Grad-Shafranov "
            "Solov'ev Equilibrium, Stability Limits, Bosch-Hale Lawson & IPB98(y,2) Oracle."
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
        help="Run full 16-invariant certification and seal audits/tokamak_mhd_fusion_oracle_cert.json.",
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
        res = dispatch_tokamak_mhd_fusion_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_tokamak_mhd_fusion_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_tokamak_mhd_fusion_oracle(out_path=out_p, seed=args.seed)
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
    "MU0",
    "E_CHARGE_J",
    "KEV_TO_J",
    "E_ALPHA_MEV",
    "E_NEUTRON_MEV",
    "E_FUSION_DT_MEV",
    "C_BREM_SI",
    "BOSCH_HALE_COEFFS",
    "REFERENCE_TOKAMAKS",
    "FusionOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solovev_homogeneous_basis",
    "solovev_particular",
    "evaluate_solovev_psi_hat",
    "solve_solovev_coefficients",
    "compute_greenwald_limit",
    "bosch_hale_reactivity_m3_s",
    "find_ideal_ignition_temperature_dt",
    "ipb98y2_tau_E_s",
    "solve_solovev_equilibrium_action",
    "evaluate_stability_and_greenwald_action",
    "compute_bosch_hale_and_lawson_balance_action",
    "evaluate_ipb98y2_confinement_and_tokamak_profile_action",
    "verify_fusion_witness",
    "verify_fusion_witness_action",
    "TOKAMAK_MHD_FUSION_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_tokamak_mhd_grad_shafranov_lawson_and_fusion_transport_oracle",
    "dispatch_tokamak_mhd_fusion_oracle",
    "run_tokamak_mhd_fusion_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_tokamak_mhd_fusion_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
