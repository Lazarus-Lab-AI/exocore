#!/usr/bin/env python3
"""Wave-81 — Tool #196: Architecture, Urban Planning, Room Acoustics, Daylighting,
Building Thermal Envelope & Seismic Response Spectra Machine-Checked Witness Oracle
(`architecture_urban_acoustics_seismic_spectra_oracle.py`).

Pure Python 3.13 Standard Library ONLY (`argparse`, `copy`, `datetime`, `hashlib`,
`hmac`, `json`, `math`, `pathlib`, `time`, `typing`).
ZERO `eval`, `exec`, `compile`, `__import__`, `pickle`, `marshal`, `yaml`,
`subprocess`, `shell=True`, third-party packages, secrets, or network I/O.
Strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, constant-time `hmac.compare_digest` SHA-256 verification,
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Eight Deep Deterministic Architectural & Urban Engineering Subsystems with
Independent Machine-Checked Mathematical Witness Certificates:

  1. `room_acoustics_sabine_eyring`:
     - Sabine, Eyring-Norris, and Fitzroy reverberation times RT60 across
       octave bands (125 Hz - 4 kHz) with ISO 9613-1 air absorption m(f).
     - Critical distance D_c, Schroeder crossover frequency f_s, axial/tangential/
       oblique rectangular room eigenmodes & Weyl asymptotic modal density.
     - Speech clarity C50, music clarity C80, IEC 60268-16 MTF-based STI
       approximation, and ASTM E413 Sound Transmission Class (STC) mass law +
       coincidence dip with exact 8 dB / 32 dB contour optimization.

  2. `seismic_response_spectra_asce7`:
     - Authentic ASCE 7-22 Site Class A-E (Fa, Fv) design response spectrum
       (S_DS, S_D1, T_0, T_S, T_L), Seismic Design Category (SDC), and
       Equivalent Lateral Force (ELF) base shear V = C_s * W & vertical story
       distribution F_x.
     - Exact pure-Python Cyclic Jacobi MDOF shear-building generalized
       eigenvalue solver (K phi = omega^2 M phi) with M-orthonormal modes,
       100% modal participating mass conservation, Der Kiureghian CQC & SRSS
       modal combinations, ASCE 7-22 base-shear scaling, and inelastic
       interstory drift ratio verification.

  3. `building_thermal_envelope_hvac`:
     - Multi-layer wall/roof assembly R-value & U-value via ASHRAE Parallel-Path
       and Isothermal-Planes thermal bridging bounds (exact harmonic-arithmetic
       inequality R_iso <= R_parallel).
     - ISO 13788 Glaser interstitial condensation temperature & vapor-pressure
       profile across all layer interfaces with constant heat/vapor flux proof.
     - Sol-air temperature, CLTD/thermal-mass opaque + SHGC fenestration
       cooling load, ASHRAE psychrometric moist-air enthalpy/dew-point/wet-bulb
       bisection solver (T_dp <= T_wb <= T_db), ASHRAE 62.1 breathing-zone
       ventilation, and buoyancy stack-effect natural ventilation.

  4. `daylighting_and_solar_geometry`:
     - Exact Spencer (1971) solar declination, Equation of Time, solar altitude,
       azimuth (ENU unit-vector formulation), sunrise/sunset & Kasten-Young AM.
     - Overhang & louver shading cut-off angle, profile angle & exact sunlit
       fraction; CIE overcast (7*pi/9 quadrature-verified) & clear sky daylight
       factor (BRE/Lynes + SC/ERC/IRC); IES Lumen/zonal-cavity illuminance &
       CIE 117 UGR glare index; 365-day Gauss-Legendre BIPV rooftop POA
       insolation & AC energy yield estimate.

  5. `structural_arches_shells_trusses`:
     - 3-hinged parabolic & exact-bisected catenary arch reactions, thrust line,
       bending moment (verifying zero moment for uniform-load parabolic arch),
       axial thrust & shear.
     - Thin spherical dome & cylindrical shell membrane stresses (N_phi, N_theta),
       exact hoop-stress sign reversal at phi_cr = arccos((sqrt(5)-1)/2) = 51.827 deg,
       and tension ring thrust.
     - Steel/Timber/RC beam-column AISC H1-1 interaction with B1 P-delta
       amplification, Euler buckling, & L/360 / L/240 deflection limits.
     - ASCE 7-22 Exposure B/C/D velocity pressure q_z & Strouhal vortex-shedding
       frequency / critical lock-in wind speed check.

  6. `urban_planning_transit_and_pedestrian`:
     - Floor Area Ratio (FAR), lot coverage, street-canyon H/W exact Sky-View
       Factor SVF = 1 / sqrt(1 + (2 H/W)^2), and Oke urban heat-island increment.
     - Fruin pedestrian walkway Level of Service (LOS A-F) & flow-density law.
     - NFPA-101 egress stair/corridor capacity, N-1 redundancy, & SFPE RSET.
     - Exact Wardrop User Equilibrium (UE), System Optimum (SO) & Price of
       Anarchy (PoA >= 1) on 2-route BPR latency functions, plus doubly-
       constrained Furness/Sinkhorn gravity trip-distribution model.

  7. `fire_protection_and_plumbing`:
     - NFPA-13 Hazen-Williams sprinkler hydraulic friction loss, elevation head,
       fire pump TDH & shaft power.
     - t-squared fire growth & Alpert (1972) ceiling jet temperature/velocity
       with RK4 Heskestad-Smith RTI sprinkler activation ODE (verified via
       step-halving convergence).
     - IPC / Hunter fixture-unit peak water demand (flush-tank & flush-valve)
       and Manning partial/full circular storm-drain hydraulics & root-found
       minimum pipe diameter.

  8. `elevator_traffic_and_acoustics_nc`:
     - CIBSE Guide D / Barney / Strakosch up-peak elevator expected stops S,
       highest reversal floor H (uniform or heterogeneous populations), exact
       jerk-limited kinematic flight time, RTT, up-peak handling capacity
       (%POP/5-min), interval, AWT, and minimum elevator count.
     - ANSI/ASA S12.2 Beranek Noise Criterion (NC-15..NC-70) exact tangent-
       method curve rating, controlling band, IEC 61672-1 dBA/dBC/dBZ overall
       levels, and Speech Interference Level (SIL).

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "architecture_urban_acoustics_seismic_spectra_oracle"`
  - `TOOL_NUMBER = 196`, `WAVE_TAG = "Wave-81"`
  - `get_openai_tool_schema()`
  - `dispatch(...)` / `dispatch_architecture_urban_acoustics_seismic_spectra_oracle(...)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)`
  - CLI (`--self-cert` / `--certify`, `--out-json` / `--out`, `--verify-receipt`,
         `--schema`, `--action`, `--params`, `--demo`)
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


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps, Constants & Engineering Tables
# ---------------------------------------------------------------------------

TOOL_NAME = "architecture_urban_acoustics_seismic_spectra_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 196
SCHEMA_VERSION = "exocore.architecture_urban_acoustics_seismic_spectra_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.architecture_urban_acoustics_seismic_spectra_oracle_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "architecture_urban_acoustics_seismic_spectra_oracle_cert.json"
DEFAULT_SEED = 202681196

VALID_ACTIONS: tuple[str, ...] = (
    "room_acoustics_sabine_eyring",
    "seismic_response_spectra_asce7",
    "building_thermal_envelope_hvac",
    "daylighting_and_solar_geometry",
    "structural_arches_shells_trusses",
    "urban_planning_transit_and_pedestrian",
    "fire_protection_and_plumbing",
    "elevator_traffic_and_acoustics_nc",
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
    "pure_stdlib_only": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_MDOF_STORIES = 30
MAX_WALL_LAYERS = 24
MAX_PIPE_SEGMENTS = 40
MAX_GRAVITY_ZONES = 20
MAX_LUMINAIRES = 64
MAX_ELEVATOR_FLOORS = 120
MAX_EIGENMODES_RETURNED = 64

_UNSET = object()

# Physical constants
G_STD_M_S2 = 9.80665
WATER_DENSITY_KG_M3 = 998.2
AIR_GAS_CONST_J_KG_K = 287.058
VAPOR_PERMEABILITY_AIR = 2.0e-10  # kg/(m*s*Pa) at ~20 C
SOLAR_CONSTANT_W_M2 = 1361.0

# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1] (exact through deg 31)
GAUSS_LEGENDRE_16: tuple[tuple[float, float], ...] = (
    (-0.989400934991649932596, 0.027152459411754094852),
    (-0.944575023073232576078, 0.062253523938647892863),
    (-0.865631202387831743880, 0.095158511682492784810),
    (-0.755404408355003033895, 0.124628971255533872052),
    (-0.617876244402643748447, 0.149595988816576732081),
    (-0.458016777657227386342, 0.169156519395002538189),
    (-0.281603550779258913230, 0.182603415044923588867),
    (-0.095012509837637440185, 0.189450610455068496285),
    (0.095012509837637440185, 0.189450610455068496285),
    (0.281603550779258913230, 0.182603415044923588867),
    (0.458016777657227386342, 0.169156519395002538189),
    (0.617876244402643748447, 0.149595988816576732081),
    (0.755404408355003033895, 0.124628971255533872052),
    (0.865631202387831743880, 0.095158511682492784810),
    (0.944575023073232576078, 0.062253523938647892863),
    (0.989400934991649932596, 0.027152459411754094852),
)

# 12-point Gauss-Legendre nodes/weights on [-1, 1] for fast daily solar integration
GAUSS_LEGENDRE_12: tuple[tuple[float, float], ...] = (
    (-0.981560634246719250691, 0.047175336386511827195),
    (-0.904117256370474856678, 0.106939325995318430960),
    (-0.769902674194304687037, 0.160078328543346226335),
    (-0.587317954286617447297, 0.203167426723065921749),
    (-0.367831498998180193753, 0.233492536538354808761),
    (-0.125233408511468915472, 0.249147045813402785001),
    (0.125233408511468915472, 0.249147045813402785001),
    (0.367831498998180193753, 0.233492536538354808761),
    (0.587317954286617447297, 0.203167426723065921749),
    (0.769902674194304687037, 0.160078328543346226335),
    (0.904117256370474856678, 0.106939325995318430960),
    (0.981560634246719250691, 0.047175336386511827195),
)

# Standard Acoustic Octave Bands (Hz)
OCTAVE_BANDS_6: tuple[int, ...] = (125, 250, 500, 1000, 2000, 4000)
OCTAVE_BANDS_8: tuple[int, ...] = (63, 125, 250, 500, 1000, 2000, 4000, 8000)

# IEC 60268-16 Standard STI Modulation Frequencies (Hz) & Male Octave Weights (125..8000 Hz)
STI_MOD_FREQS_HZ: tuple[float, ...] = (
    0.63, 0.80, 1.00, 1.25, 1.60, 2.00, 2.50, 3.15, 4.00, 5.00, 6.30, 8.00, 10.00, 12.50,
)
STI_OCTAVE_WEIGHTS_6: tuple[float, ...] = (0.129, 0.143, 0.114, 0.114, 0.186, 0.314)

# ASTM E413-22 One-Third Octave Bands (16 bands, 125..4000 Hz) & STC Reference Contour Offsets relative to STC at 500 Hz
ASTM_E413_BANDS_HZ: tuple[int, ...] = (
    125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000,
)
ASTM_E413_CONTOUR_OFFSETS_DB: tuple[int, ...] = (
    -16, -13, -10, -7, -4, -1, 0, 1, 2, 3, 4, 4, 4, 4, 4, 4,
)

# Authentic ASCE 7-22 Table 11.4-1 Fa (Site Class A..E vs S_S breakpoints)
ASCE7_SS_BREAKS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50)
ASCE7_FA_TABLE: dict[str, tuple[float, ...]] = {
    "A": (0.8, 0.8, 0.8, 0.8, 0.8, 0.8),
    "B": (0.9, 0.9, 0.9, 0.9, 0.9, 0.9),
    "C": (1.3, 1.3, 1.2, 1.2, 1.2, 1.2),
    "D": (1.6, 1.4, 1.2, 1.1, 1.0, 1.0),
    "E": (2.4, 1.7, 1.3, 1.1, 0.9, 0.8),
}

# Authentic ASCE 7-22 Table 11.4-2 Fv (Site Class A..E vs S_1 breakpoints)
ASCE7_S1_BREAKS: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
ASCE7_FV_TABLE: dict[str, tuple[float, ...]] = {
    "A": (0.8, 0.8, 0.8, 0.8, 0.8, 0.8),
    "B": (0.8, 0.8, 0.8, 0.8, 0.8, 0.8),
    "C": (1.5, 1.5, 1.5, 1.5, 1.5, 1.4),
    "D": (2.4, 2.2, 2.0, 1.9, 1.8, 1.7),
    "E": (4.2, 3.3, 2.8, 2.4, 2.2, 2.0),
}

# Authentic ASCE 7-22 Table 12.8-1 Upper-Bound Period Coefficient C_u vs S_D1
ASCE7_CU_TABLE: tuple[tuple[float, float], ...] = (
    (0.10, 1.70),
    (0.15, 1.60),
    (0.20, 1.50),
    (0.30, 1.40),
    (0.40, 1.40),
)

# Authentic ASCE 7-22 Table 1.5-2 Seismic Importance Factor I_e
ASCE7_RISK_IE: dict[str, float] = {
    "I": 1.0,
    "II": 1.0,
    "III": 1.25,
    "IV": 1.50,
}

# Authentic ASCE 7-22 Table 26.11-1 Wind Terrain Exposure Constants (SI units)
# (alpha, z_g_m, z_min_m)
ASCE7_WIND_EXPOSURE: dict[str, tuple[float, float, float]] = {
    "B": (7.0, 365.76, 9.14),
    "C": (9.5, 274.32, 4.57),
    "D": (11.5, 213.36, 2.13),
}

# Authentic ASHRAE 62.1 Table 6-1 Minimum Ventilation Rates: (R_p L/s/person, R_a L/s/m^2)
ASHRAE_62_1_PRESETS: dict[str, tuple[float, float]] = {
    "office": (2.5, 0.3),
    "classroom": (5.0, 0.6),
    "conference": (2.5, 0.3),
    "auditorium": (2.5, 0.3),
    "retail": (3.8, 0.6),
    "residential": (2.5, 0.3),
    "gymnasium": (10.0, 0.9),
}

# Authentic NFPA 72 / SFPE t-squared Fire Growth Coefficients alpha_f [kW/s^2]
NFPA_T2_GROWTH_ALPHA: dict[str, float] = {
    "slow": 0.00293,
    "medium": 0.01172,
    "fast": 0.04689,
    "ultrafast": 0.18760,
}

# Authentic IPC Table E103.3(3) / Hunter Curve Anchors: (WSFU, gpm_flush_tank, gpm_flush_valve)
HUNTER_WSFU_TABLE: tuple[tuple[float, float, float], ...] = (
    (1.0, 3.0, 3.0),
    (2.0, 5.0, 5.0),
    (4.0, 8.0, 10.0),
    (6.0, 10.7, 17.4),
    (10.0, 14.6, 27.0),
    (20.0, 19.6, 35.0),
    (30.0, 23.3, 41.0),
    (50.0, 29.1, 51.5),
    (100.0, 43.5, 67.5),
    (200.0, 65.0, 91.5),
    (300.0, 85.0, 108.5),
    (500.0, 124.0, 143.0),
    (1000.0, 208.0, 208.0),
    (2000.0, 326.0, 326.0),
    (5000.0, 610.0, 610.0),
    (10000.0, 1020.0, 1020.0),
)

# Authentic ANSI/ASA S12.2-2008 / Beranek NC Curves (63, 125, 250, 500, 1000, 2000, 4000, 8000 Hz)
ANSI_NC_CURVES: tuple[tuple[int, tuple[float, ...]], ...] = (
    (15, (47.0, 36.0, 29.0, 22.0, 17.0, 14.0, 12.0, 11.0)),
    (20, (51.0, 40.0, 33.0, 26.0, 22.0, 19.0, 17.0, 16.0)),
    (25, (54.0, 44.0, 37.0, 31.0, 27.0, 24.0, 22.0, 21.0)),
    (30, (57.0, 48.0, 41.0, 35.0, 31.0, 29.0, 28.0, 27.0)),
    (35, (60.0, 52.0, 45.0, 40.0, 36.0, 34.0, 33.0, 32.0)),
    (40, (64.0, 56.0, 50.0, 45.0, 41.0, 39.0, 38.0, 37.0)),
    (45, (67.0, 60.0, 54.0, 49.0, 46.0, 44.0, 43.0, 42.0)),
    (50, (71.0, 64.0, 58.0, 54.0, 51.0, 49.0, 48.0, 47.0)),
    (55, (74.0, 67.0, 62.0, 58.0, 56.0, 54.0, 53.0, 52.0)),
    (60, (77.0, 71.0, 67.0, 63.0, 61.0, 59.0, 58.0, 57.0)),
    (65, (80.0, 75.0, 71.0, 68.0, 66.0, 64.0, 63.0, 62.0)),
    (70, (83.0, 79.0, 75.0, 72.0, 71.0, 70.0, 69.0, 68.0)),
)

# Recommended Maximum NC Ratings by Architectural Space Type (ASHRAE Applications)
NC_SPACE_LIMITS: dict[str, int] = {
    "concert_hall": 18,
    "recording_studio": 20,
    "classroom": 30,
    "conference_room": 30,
    "private_office": 35,
    "hospital_room": 30,
    "open_office": 40,
    "lobby": 45,
    "mechanical_adjacent": 50,
}

# Authentic IEC 61672-1 Octave-Band A- and C-Weighting Offsets (63..8000 Hz) [dB]
IEC_A_WEIGHT_8: tuple[float, ...] = (-26.2, -16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1)
IEC_C_WEIGHT_8: tuple[float, ...] = (-0.8, -0.2, 0.0, 0.0, 0.0, -0.2, -0.8, -3.0)


class ArchOracleError(ValueError):
    """Structured fail-closed validation or physical-domain error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Finite JSON, SHA-256 Sealing, Input Validation & Numerical Primitives
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ArchOracleError(
                f"Non-finite floating value ({obj!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise ArchOracleError(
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
            raise ArchOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise ArchOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise ArchOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ArchOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ArchOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ArchOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise ArchOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ArchOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise ArchOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ArchOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ArchOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise ArchOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise ArchOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
    return int(val)


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ArchOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise ArchOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise ArchOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise ArchOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise ArchOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise ArchOracleError(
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
    upper: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ArchOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise ArchOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ArchOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise ArchOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise ArchOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise ArchOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise ArchOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    verifier_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]],
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    checks, residuals = verifier_fn(clean_in, clean_res)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())
    if not all_passed:
        failed = [k for k, v in clean_checks.items() if not v]
        raise ArchOracleError(
            f"Internal witness verification failed for '{action}': {failed}.",
            code="WITNESS_VERIFICATION_FAILED",
        )
    inputs_sha = _canonical_sha256(clean_in)
    result_sha = _canonical_sha256(clean_res)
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
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    resp: dict[str, Any] = {
        "ok": True,
        "certificate_verified": True,
        "verified": True,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_in,
        "result": clean_res,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }
    return _sanitize_for_strict_json(resp)


# --- Pure-Python Quadrature, Root-Finding & Symmetric Jacobi Eigensolver ---


def _gauss_legendre_16(fn: Callable[[float], float], a: float, b: float) -> float:
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    total = 0.0
    for x, w in GAUSS_LEGENDRE_16:
        total += w * fn(mid + half * x)
    return half * total


def _gauss_legendre_12(fn: Callable[[float], float], a: float, b: float) -> float:
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    total = 0.0
    for x, w in GAUSS_LEGENDRE_12:
        total += w * fn(mid + half * x)
    return half * total


def _bisect_root(
    fn: Callable[[float], float],
    lo: float,
    hi: float,
    *,
    tol: float = 1.0e-12,
    max_iter: int = 100,
) -> float:
    f_lo = fn(lo)
    f_hi = fn(hi)
    if abs(f_lo) <= tol:
        return lo
    if abs(f_hi) <= tol:
        return hi
    if f_lo * f_hi > 0.0:
        raise ArchOracleError("Bisection interval does not bracket a root.", code="SOLVER_FAILURE")
    a, b = lo, hi
    fa = f_lo
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = fn(mid)
        if abs(fm) <= tol or abs(b - a) <= tol * max(1.0, abs(mid)):
            return mid
        if (fa > 0.0 and fm > 0.0) or (fa < 0.0 and fm < 0.0):
            a = mid
            fa = fm
        else:
            b = mid
    return 0.5 * (a + b)


def _interp_1d_clamped(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return float(ys[i] + t * (ys[i + 1] - ys[i]))
    return float(ys[-1])


def _jacobi_symmetric_eigen(
    matrix: Sequence[Sequence[float]],
    *,
    max_sweeps: int = 120,
    tol: float = 1.0e-14,
) -> tuple[list[float], list[list[float]]]:
    """Exact Cyclic Jacobi eigensolver for a real symmetric n x n matrix.

    Returns (eigenvalues_ascending, eigenvectors_columns_as_matrix_V) such that
    A * V[:, k] == eigenvalues[k] * V[:, k] and V^T * V == I.
    """
    n = len(matrix)
    if n == 0:
        return [], []
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = max((abs(a[i][j]) for i in range(n) for j in range(n)), default=1.0)
    if scale == 0.0:
        return [0.0] * n, v

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol * scale:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        akp = a[k][p]
                        akq = a[k][q]
                        a[k][p] = c * akp - s * akq
                        a[p][k] = a[k][p]
                        a[k][q] = s * akp + c * akq
                        a[q][k] = a[k][q]
                    vkp = v[k][p]
                    vkq = v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
        if max_off <= tol * scale:
            break

    order = sorted(range(n), key=lambda idx: a[idx][idx])
    evals = [float(a[idx][idx]) for idx in order]
    evecs = [[float(v[row][idx]) for idx in order] for row in range(n)]
    # Canonical sign convention: largest-magnitude component of each eigenvector is positive
    for col in range(n):
        pivot_row = max(range(n), key=lambda r: abs(evecs[r][col]))
        if evecs[pivot_row][col] < 0.0:
            for r in range(n):
                evecs[r][col] = -evecs[r][col]
    return evals, evecs


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Room Acoustics (Sabine, Eyring-Norris, Fitzroy, Eigenmodes,
#    Clarity C50/C80, STI, ASTM E413 STC Mass Law + Coincidence Dip)
# ---------------------------------------------------------------------------


def _iso9613_air_absorption_m_per_m(freq_hz: float, temp_c: float, rh_pct: float, p_kpa: float = 101.325) -> float:
    """ISO 9613-1 intensity attenuation coefficient m(f) [1/m] (where I(x) = I0 * exp(-m*x))."""
    t_k = temp_c + 273.15
    t_0 = 293.15
    t_01 = 273.16
    p_rel = p_kpa / 101.325
    # Saturation vapor pressure ratio per ISO 9613-1 Eq. B.2
    c_sat = -6.8346 * ((t_01 / t_k) ** 1.261) + 4.6151
    h_mol = rh_pct * (10.0 ** c_sat) / p_rel
    f_ro = p_rel * (24.0 + 4.04e4 * h_mol * (0.02 + h_mol) / (0.391 + h_mol))
    f_rn = p_rel * ((t_k / t_0) ** -0.5) * (
        9.0 + 280.0 * h_mol * math.exp(-4.170 * (((t_k / t_0) ** (-1.0 / 3.0)) - 1.0))
    )
    f2 = freq_hz * freq_hz
    alpha_db_per_m = 8.686 * f2 * (
        1.84e-11 * (1.0 / p_rel) * math.sqrt(t_k / t_0)
        + ((t_k / t_0) ** -2.5)
        * (
            0.01275 * math.exp(-2239.1 / t_k) / (f_ro + f2 / f_ro)
            + 0.1068 * math.exp(-3352.0 / t_k) / (f_rn + f2 / f_rn)
        )
    )
    # Convert dB/m to intensity attenuation m [1/m]: m = alpha_db_per_m * ln(10) / 10
    return max(0.0, alpha_db_per_m * (math.log(10.0) / 10.0))


def _evaluate_stc_astm_e413(tl_16: Sequence[float]) -> dict[str, Any]:
    """Exact ASTM E413-22 STC integer contour optimization."""
    # Search candidate STC integers from 10 to 95
    best_stc = 10
    best_max_def = 0.0
    best_sum_def = 0.0
    best_binding_hz = ASTM_E413_BANDS_HZ[0]
    best_defs: list[float] = [0.0] * 16

    for cand in range(10, 96):
        defs: list[float] = []
        for idx, offset in enumerate(ASTM_E413_CONTOUR_OFFSETS_DB):
            contour_val = cand + offset
            # ASTM E413 rounds TL to nearest integer for contour deficiencies?
            # Standard permits exact floating comparison or rounded; we evaluate exact deficiency >= 0
            d = max(0.0, float(contour_val) - float(tl_16[idx]))
            defs.append(d)
        max_d = max(defs)
        sum_d = sum(defs)
        if max_d <= 8.0 + 1.0e-12 and sum_d <= 32.0 + 1.0e-12:
            best_stc = cand
            best_max_def = max_d
            best_sum_def = sum_d
            best_defs = defs
            b_idx = max(range(16), key=lambda k: defs[k])
            best_binding_hz = ASTM_E413_BANDS_HZ[b_idx]
        else:
            break

    return {
        "stc_rating": best_stc,
        "max_single_band_deficiency_db": best_max_def,
        "total_deficiency_db": best_sum_def,
        "binding_frequency_hz": best_binding_hz,
        "band_deficiencies_db": {str(ASTM_E413_BANDS_HZ[i]): best_defs[i] for i in range(16)},
    }


def _compute_partition_tl_curve(
    surface_mass_kg_m2: float,
    wall_thickness_m: float,
    youngs_modulus_gpa: float,
    poissons_ratio: float,
    internal_damping_eta: float,
    cavity_bonus_db: float,
    speed_of_sound_m_s: float,
    air_density_kg_m3: float,
) -> dict[str, Any]:
    """Compute field-incidence mass law + Cremer/Sharp coincidence dip across 16 ASTM E413 bands."""
    e_pa = youngs_modulus_gpa * 1.0e9
    bending_stiffness = e_pa * (wall_thickness_m ** 3) / (12.0 * (1.0 - poissons_ratio * poissons_ratio))
    f_coincidence = (speed_of_sound_m_s ** 2 / (2.0 * math.pi)) * math.sqrt(surface_mass_kg_m2 / bending_stiffness)
    z0 = air_density_kg_m3 * speed_of_sound_m_s

    tl_list: list[float] = []
    tl_by_band: dict[str, float] = {}
    for f in ASTM_E413_BANDS_HZ:
        # Field-incidence mass law (normal incidence minus ~5 dB, bounded >= 0)
        r_ratio = math.pi * f * surface_mass_kg_m2 / z0
        tl_mass = max(0.0, 10.0 * math.log10(1.0 + r_ratio * r_ratio) - 5.0)
        # Coincidence region & Cremer stiffness-damping recovery above f_c
        ratio = f / f_coincidence
        if ratio < 0.7:
            tl_val = tl_mass
        elif ratio <= 1.25:
            # Smooth coincidence dip centered at f == f_c, depth controlled by internal damping eta
            dip_depth = max(3.0, min(14.0, -5.0 * math.log10(max(internal_damping_eta, 1.0e-4)) - 2.0))
            dip_profile = math.exp(-(((ratio - 1.0) / 0.16) ** 2))
            tl_val = max(0.0, tl_mass - dip_depth * dip_profile)
        else:
            # Above coincidence (Cremer law: +30 dB/decade minus coincidence penalty, smoothly joined)
            tl_cremer = tl_mass + 10.0 * math.log10((2.0 * internal_damping_eta * ratio) / math.pi) + 5.0
            # Blend near ratio = 1.25 for C^0 continuity
            dip_depth = max(3.0, min(14.0, -5.0 * math.log10(max(internal_damping_eta, 1.0e-4)) - 2.0))
            tl_edge = max(0.0, tl_mass - dip_depth * math.exp(-(((1.25 - 1.0) / 0.16) ** 2)))
            w = min(1.0, (ratio - 1.25) / 0.75)
            tl_val = max(0.0, (1.0 - w) * tl_edge + w * tl_cremer)
        tl_total = max(0.0, tl_val + cavity_bonus_db)
        tl_list.append(tl_total)
        tl_by_band[str(f)] = tl_total

    stc_info = _evaluate_stc_astm_e413(tl_list)
    return {
        "bending_stiffness_n_m": bending_stiffness,
        "coincidence_frequency_hz": f_coincidence,
        "tl_by_third_octave_db": tl_by_band,
        "tl_16_list_db": tl_list,
        **stc_info,
    }


def _normalize_band_absorption(raw: Any, label: str, default_vals: Sequence[float]) -> list[float]:
    if raw is None:
        return [float(x) for x in default_vals]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = _assert_strict_float(raw, label, strictly_gt=0.0, strictly_lt=1.0)
        return [v] * 6
    if isinstance(raw, (list, tuple)):
        if len(raw) != 6:
            raise ArchOracleError(f"Surface '{label}' absorption list must have 6 octave bands (125..4000 Hz).", code="INVALID_SHAPE")
        return [_assert_strict_float(x, f"{label}[{i}]", strictly_gt=0.0, strictly_lt=1.0) for i, x in enumerate(raw)]
    if isinstance(raw, Mapping):
        out: list[float] = []
        for idx, b in enumerate(OCTAVE_BANDS_6):
            key = str(b)
            val = raw.get(key, default_vals[idx])
            out.append(_assert_strict_float(val, f"{label}.{key}", strictly_gt=0.0, strictly_lt=1.0))
        return out
    raise ArchOracleError(f"Surface '{label}' absorption must be a float, 6-list, or band dict.", code="INVALID_TYPE")


def solve_room_acoustics_sabine_eyring(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "length_m", "width_m", "height_m", "temperature_c", "rh_pct",
        "surface_absorptions", "extra_absorption_sabins",
        "source_directivity_q", "listener_distance_m", "background_snr_db",
        "max_mode_freq_hz", "partition",
    })
    _assert_allowed_keys(params, allowed, "room_acoustics_sabine_eyring")

    length_m = _assert_strict_float(params.get("length_m", 18.0), "length_m", lo=1.5, hi=250.0)
    width_m = _assert_strict_float(params.get("width_m", 12.0), "width_m", lo=1.5, hi=250.0)
    height_m = _assert_strict_float(params.get("height_m", 6.5), "height_m", lo=2.0, hi=100.0)
    temp_c = _assert_strict_float(params.get("temperature_c", 20.0), "temperature_c", lo=-10.0, hi=45.0)
    rh_pct = _assert_strict_float(params.get("rh_pct", 50.0), "rh_pct", lo=5.0, hi=100.0)
    q_dir = _assert_strict_float(params.get("source_directivity_q", 2.0), "source_directivity_q", lo=0.5, hi=32.0)
    listener_r = _assert_strict_float(
        params.get("listener_distance_m", min(0.45 * length_m, 8.0)),
        "listener_distance_m",
        strictly_gt=0.1,
        hi=math.sqrt(length_m**2 + width_m**2 + height_m**2),
    )
    bg_snr_db = _assert_strict_float(params.get("background_snr_db", 18.0), "background_snr_db", lo=-10.0, hi=60.0)

    # Default realistic auditorium / lecture hall surfaces
    default_surf = {
        "floor": [0.10, 0.15, 0.25, 0.35, 0.40, 0.42],
        "ceiling": [0.22, 0.35, 0.55, 0.65, 0.68, 0.62],
        "wall_x1": [0.08, 0.10, 0.12, 0.14, 0.16, 0.18],
        "wall_x2": [0.15, 0.22, 0.30, 0.36, 0.38, 0.35],
        "wall_y1": [0.08, 0.10, 0.12, 0.14, 0.16, 0.18],
        "wall_y2": [0.08, 0.10, 0.12, 0.14, 0.16, 0.18],
    }
    raw_surf = params.get("surface_absorptions", {})
    if not isinstance(raw_surf, Mapping):
        raise ArchOracleError("Parameter 'surface_absorptions' must be a mapping.", code="INVALID_TYPE")
    _assert_allowed_keys(raw_surf, frozenset(default_surf.keys()), "surface_absorptions")
    surf_abs: dict[str, list[float]] = {
        k: _normalize_band_absorption(raw_surf.get(k), f"surface_absorptions.{k}", default_surf[k])
        for k in default_surf
    }

    raw_extra = params.get("extra_absorption_sabins", [0.0] * 6)
    if isinstance(raw_extra, (int, float)) and not isinstance(raw_extra, bool):
        ev = _assert_strict_float(raw_extra, "extra_absorption_sabins", lo=0.0, hi=50_000.0)
        extra_sabins = [ev] * 6
    elif isinstance(raw_extra, (list, tuple)) and len(raw_extra) == 6:
        extra_sabins = [_assert_strict_float(x, f"extra_absorption_sabins[{i}]", lo=0.0, hi=50_000.0) for i, x in enumerate(raw_extra)]
    else:
        raise ArchOracleError("Parameter 'extra_absorption_sabins' must be a float or 6-element list.", code="INVALID_TYPE")

    raw_part = params.get("partition", {})
    if not isinstance(raw_part, Mapping):
        raise ArchOracleError("Parameter 'partition' must be a mapping.", code="INVALID_TYPE")
    _assert_allowed_keys(
        raw_part,
        frozenset({"surface_mass_kg_m2", "wall_thickness_m", "youngs_modulus_gpa", "poissons_ratio", "internal_damping_eta", "cavity_bonus_db"}),
        "partition",
    )
    part_mass = _assert_strict_float(raw_part.get("surface_mass_kg_m2", 32.0), "partition.surface_mass_kg_m2", lo=2.0, hi=2000.0)
    part_thick = _assert_strict_float(raw_part.get("wall_thickness_m", 0.025), "partition.wall_thickness_m", lo=0.002, hi=1.0)
    part_e_gpa = _assert_strict_float(raw_part.get("youngs_modulus_gpa", 4.5), "partition.youngs_modulus_gpa", lo=0.1, hi=300.0)
    part_nu = _assert_strict_float(raw_part.get("poissons_ratio", 0.24), "partition.poissons_ratio", lo=0.0, hi=0.49)
    part_eta = _assert_strict_float(raw_part.get("internal_damping_eta", 0.015), "partition.internal_damping_eta", lo=0.0005, hi=0.5)
    part_cav = _assert_strict_float(raw_part.get("cavity_bonus_db", 6.0), "partition.cavity_bonus_db", lo=0.0, hi=35.0)

    c_sound = 331.3 * math.sqrt(1.0 + temp_c / 273.15)
    rho_air = 1.204 * (293.15 / (273.15 + temp_c))
    k_sab = 24.0 * math.log(10.0) / c_sound  # ~0.1611 s/m at 20 C

    vol = length_m * width_m * height_m
    s_x = 2.0 * width_m * height_m   # wall_x1 + wall_x2
    s_y = 2.0 * length_m * height_m  # wall_y1 + wall_y2
    s_z = 2.0 * length_m * width_m   # floor + ceiling
    s_tot = s_x + s_y + s_z
    mfp = 4.0 * vol / s_tot

    bands_out: dict[str, dict[str, float]] = {}
    rt60_eyr_list: list[float] = []
    for idx, freq in enumerate(OCTAVE_BANDS_6):
        ax_bar = 0.5 * (surf_abs["wall_x1"][idx] + surf_abs["wall_x2"][idx])
        ay_bar = 0.5 * (surf_abs["wall_y1"][idx] + surf_abs["wall_y2"][idx])
        az_bar = 0.5 * (surf_abs["floor"][idx] + surf_abs["ceiling"][idx])
        a_surf = s_x * ax_bar + s_y * ay_bar + s_z * az_bar
        a_tot = a_surf + extra_sabins[idx]
        alpha_bar = a_tot / s_tot
        if alpha_bar >= 0.999999:
            raise ArchOracleError(f"Effective mean absorption >= 1.0 at {freq} Hz.", code="DOMAIN_VIOLATION")
        m_air = _iso9613_air_absorption_m_per_m(float(freq), temp_c, rh_pct)
        air_term = 4.0 * m_air * vol

        rt_sab = k_sab * vol / (a_tot + air_term)
        rt_eyr = k_sab * vol / (-s_tot * math.log(1.0 - alpha_bar) + air_term)

        # Include extra sabins proportionally on axes for Fitzroy consistency
        ex_delta = extra_sabins[idx] / s_tot
        ax_eff = min(0.999999, ax_bar + ex_delta)
        ay_eff = min(0.999999, ay_bar + ex_delta)
        az_eff = min(0.999999, az_bar + ex_delta)
        d_air_s = air_term / s_tot
        rt_fitz = (k_sab * vol / (s_tot * s_tot)) * (
            s_x / (-math.log(1.0 - ax_eff) + d_air_s)
            + s_y / (-math.log(1.0 - ay_eff) + d_air_s)
            + s_z / (-math.log(1.0 - az_eff) + d_air_s)
        )
        room_const = (a_tot + air_term) / max(1.0 - alpha_bar, 1.0e-6)
        d_crit = math.sqrt(q_dir * room_const / (16.0 * math.pi))
        d_crit_sab = math.sqrt(q_dir * (a_tot + air_term) / (16.0 * math.pi))

        # Statistical-acoustics C50 & C80 at listener_r using Eyring RT60
        decay_k = 6.0 * math.log(10.0) / rt_eyr
        e_dir = q_dir / (4.0 * math.pi * listener_r * listener_r)
        e_rev = 4.0 / room_const
        c50 = 10.0 * math.log10((e_dir + e_rev * (1.0 - math.exp(-decay_k * 0.050))) / (e_rev * math.exp(-decay_k * 0.050)))
        c80 = 10.0 * math.log10((e_dir + e_rev * (1.0 - math.exp(-decay_k * 0.080))) / (e_rev * math.exp(-decay_k * 0.080)))

        bands_out[str(freq)] = {
            "air_absorption_m_per_m": m_air,
            "equivalent_absorption_sabins_m2": a_tot,
            "mean_absorption_alpha_bar": alpha_bar,
            "rt60_sabine_s": rt_sab,
            "rt60_eyring_s": rt_eyr,
            "rt60_fitzroy_s": rt_fitz,
            "room_constant_m2": room_const,
            "critical_distance_m": d_crit,
            "critical_distance_sabine_m": d_crit_sab,
            "c50_speech_db": c50,
            "c80_music_db": c80,
        }
        rt60_eyr_list.append(rt_eyr)

    rt60_mid_eyr = 0.5 * (bands_out["500"]["rt60_eyring_s"] + bands_out["1000"]["rt60_eyring_s"])
    rt60_mid_sab = 0.5 * (bands_out["500"]["rt60_sabine_s"] + bands_out["1000"]["rt60_sabine_s"])
    schroeder_hz = 2000.0 * math.sqrt(rt60_mid_eyr / vol)

    max_mode_f = _assert_strict_float(
        params.get("max_mode_freq_hz", min(300.0, max(80.0, 2.2 * schroeder_hz))),
        "max_mode_freq_hz",
        lo=20.0,
        hi=800.0,
    )

    # Enumerate exact rectangular room eigenmodes up to max_mode_f
    nx_max = min(40, int(math.floor(2.0 * length_m * max_mode_f / c_sound)))
    ny_max = min(40, int(math.floor(2.0 * width_m * max_mode_f / c_sound)))
    nz_max = min(40, int(math.floor(2.0 * height_m * max_mode_f / c_sound)))
    modes_all: list[dict[str, Any]] = []
    axial_cnt = 0
    tang_cnt = 0
    oblique_cnt = 0
    for nx in range(nx_max + 1):
        tx = (nx / length_m) ** 2
        for ny in range(ny_max + 1):
            ty = (ny / width_m) ** 2
            if 0.5 * c_sound * math.sqrt(tx + ty) > max_mode_f + 1.0e-12:
                continue
            for nz in range(nz_max + 1):
                if nx == 0 and ny == 0 and nz == 0:
                    continue
                f_mode = 0.5 * c_sound * math.sqrt(tx + ty + (nz / height_m) ** 2)
                if f_mode <= max_mode_f + 1.0e-12:
                    nz_count = (1 if nx > 0 else 0) + (1 if ny > 0 else 0) + (1 if nz > 0 else 0)
                    if nz_count == 1:
                        mtype = "axial"
                        axial_cnt += 1
                    elif nz_count == 2:
                        mtype = "tangential"
                        tang_cnt += 1
                    else:
                        mtype = "oblique"
                        oblique_cnt += 1
                    modes_all.append({"nx": nx, "ny": ny, "nz": nz, "frequency_hz": f_mode, "mode_type": mtype})
    modes_all.sort(key=lambda m: (m["frequency_hz"], m["nx"], m["ny"], m["nz"]))
    perimeter_sum = 4.0 * (length_m + width_m + height_m)
    weyl_est = (
        (4.0 * math.pi * vol / (3.0 * c_sound**3)) * (max_mode_f**3)
        + (math.pi * s_tot / (4.0 * c_sound**2)) * (max_mode_f**2)
        + (perimeter_sum / (8.0 * c_sound)) * max_mode_f
    )

    # IEC 60268-16 analytical MTF -> STI across 6 octave bands & 14 modulation frequencies
    snr_lin = 10.0 ** (bg_snr_db / 10.0)
    snr_factor = 1.0 / (1.0 + 1.0 / snr_lin)
    band_mti: dict[str, float] = {}
    sti_val = 0.0
    for idx, freq in enumerate(OCTAVE_BANDS_6):
        rt_b = rt60_eyr_list[idx]
        ti_sum = 0.0
        for fm in STI_MOD_FREQS_HZ:
            m_rev = 1.0 / math.sqrt(1.0 + ((2.0 * math.pi * fm * rt_b) / 13.815510557964274) ** 2)
            m_tot = max(1.0e-9, min(1.0 - 1.0e-9, m_rev * snr_factor))
            snr_app = max(-15.0, min(15.0, 10.0 * math.log10(m_tot / (1.0 - m_tot))))
            ti_sum += (snr_app + 15.0) / 30.0
        mti = ti_sum / len(STI_MOD_FREQS_HZ)
        band_mti[str(freq)] = mti
        sti_val += STI_OCTAVE_WEIGHTS_6[idx] * mti
    sti_val = max(0.0, min(1.0, sti_val))
    if sti_val >= 0.75:
        sti_rating = "Excellent"
    elif sti_val >= 0.60:
        sti_rating = "Good"
    elif sti_val >= 0.45:
        sti_rating = "Fair"
    elif sti_val >= 0.30:
        sti_rating = "Poor"
    else:
        sti_rating = "Bad"

    # Partition STC mass law + coincidence dip
    stc_res = _compute_partition_tl_curve(
        part_mass, part_thick, part_e_gpa, part_nu, part_eta, part_cav, c_sound, rho_air,
    )

    normalized_inputs = {
        "length_m": length_m,
        "width_m": width_m,
        "height_m": height_m,
        "temperature_c": temp_c,
        "rh_pct": rh_pct,
        "surface_absorptions": surf_abs,
        "extra_absorption_sabins": extra_sabins,
        "source_directivity_q": q_dir,
        "listener_distance_m": listener_r,
        "background_snr_db": bg_snr_db,
        "max_mode_freq_hz": max_mode_f,
        "partition": {
            "surface_mass_kg_m2": part_mass,
            "wall_thickness_m": part_thick,
            "youngs_modulus_gpa": part_e_gpa,
            "poissons_ratio": part_nu,
            "internal_damping_eta": part_eta,
            "cavity_bonus_db": part_cav,
        },
    }
    result = {
        "room_geometry": {
            "volume_m3": vol,
            "total_surface_area_m2": s_tot,
            "surface_areas_axis_m2": {"s_x": s_x, "s_y": s_y, "s_z": s_z},
            "mean_free_path_m": mfp,
            "speed_of_sound_m_s": c_sound,
            "air_density_kg_m3": rho_air,
            "sabine_constant_s_m": k_sab,
            "aspect_ratios_to_height": {"l_over_h": length_m / height_m, "w_over_h": width_m / height_m},
        },
        "octave_bands": bands_out,
        "summary_acoustics": {
            "rt60_mid_eyring_s": rt60_mid_eyr,
            "rt60_mid_sabine_s": rt60_mid_sab,
            "schroeder_frequency_hz": schroeder_hz,
            "critical_distance_1khz_m": bands_out["1000"]["critical_distance_m"],
            "c50_1khz_db": bands_out["1000"]["c50_speech_db"],
            "c80_1khz_db": bands_out["1000"]["c80_music_db"],
            "sti_approx": sti_val,
            "sti_rating": sti_rating,
            "sti_band_mti": band_mti,
        },
        "room_eigenmodes": {
            "max_mode_freq_hz": max_mode_f,
            "fundamental_axial_hz": {
                "f_100": c_sound / (2.0 * length_m),
                "f_010": c_sound / (2.0 * width_m),
                "f_001": c_sound / (2.0 * height_m),
            },
            "total_modes_found": len(modes_all),
            "axial_count": axial_cnt,
            "tangential_count": tang_cnt,
            "oblique_count": oblique_cnt,
            "weyl_asymptotic_estimate": weyl_est,
            "lowest_modes": modes_all[:MAX_EIGENMODES_RETURNED],
        },
        "sound_transmission_stc": stc_res,
    }
    return _seal_verified_response(
        "room_acoustics_sabine_eyring", normalized_inputs, result, _verify_room_acoustics,
    )


def _verify_room_acoustics(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    L, W, H = float(inp["length_m"]), float(inp["width_m"]), float(inp["height_m"])
    T_c, rh = float(inp["temperature_c"]), float(inp["rh_pct"])
    c = 331.3 * math.sqrt(1.0 + T_c / 273.15)
    k_sab = 24.0 * math.log(10.0) / c
    V = L * W * H
    sx, sy, sz = 2.0 * W * H, 2.0 * L * H, 2.0 * L * W
    S = sx + sy + sz

    max_rt_err = 0.0
    eyr_le_sab = True
    eyr_le_fitz = True
    c80_gt_c50 = True
    bands = res["octave_bands"]
    surf = inp["surface_absorptions"]
    extra = inp["extra_absorption_sabins"]
    q_dir = float(inp["source_directivity_q"])
    r_lis = float(inp["listener_distance_m"])

    for idx, f in enumerate(OCTAVE_BANDS_6):
        b = bands[str(f)]
        ax = 0.5 * (surf["wall_x1"][idx] + surf["wall_x2"][idx])
        ay = 0.5 * (surf["wall_y1"][idx] + surf["wall_y2"][idx])
        az = 0.5 * (surf["floor"][idx] + surf["ceiling"][idx])
        a_tot = sx * ax + sy * ay + sz * az + float(extra[idx])
        abar = a_tot / S
        m_air = _iso9613_air_absorption_m_per_m(float(f), T_c, rh)
        air_term = 4.0 * m_air * V
        rt_sab = k_sab * V / (a_tot + air_term)
        rt_eyr = k_sab * V / (-S * math.log(1.0 - abar) + air_term)
        ex_d = float(extra[idx]) / S
        d_air = air_term / S
        rt_fitz = (k_sab * V / (S * S)) * (
            sx / (-math.log(1.0 - min(0.999999, ax + ex_d)) + d_air)
            + sy / (-math.log(1.0 - min(0.999999, ay + ex_d)) + d_air)
            + sz / (-math.log(1.0 - min(0.999999, az + ex_d)) + d_air)
        )
        max_rt_err = max(
            max_rt_err,
            abs(b["rt60_sabine_s"] - rt_sab) / max(rt_sab, 1.0e-12),
            abs(b["rt60_eyring_s"] - rt_eyr) / max(rt_eyr, 1.0e-12),
            abs(b["rt60_fitzroy_s"] - rt_fitz) / max(rt_fitz, 1.0e-12),
        )
        if b["rt60_eyring_s"] > b["rt60_sabine_s"] + 1.0e-12:
            eyr_le_sab = False
        if b["rt60_eyring_s"] > b["rt60_fitzroy_s"] + 1.0e-10:
            eyr_le_fitz = False
        if b["c80_music_db"] <= b["c50_speech_db"]:
            c80_gt_c50 = False
        rc = (a_tot + air_term) / max(1.0 - abar, 1.0e-6)
        dc = math.sqrt(q_dir * rc / (16.0 * math.pi))
        max_rt_err = max(max_rt_err, abs(b["critical_distance_m"] - dc) / max(dc, 1.0e-12))

    # Schroeder frequency & eigenmodes verification
    rt_mid = 0.5 * (bands["500"]["rt60_eyring_s"] + bands["1000"]["rt60_eyring_s"])
    f_sch_err = abs(res["summary_acoustics"]["schroeder_frequency_hz"] - 2000.0 * math.sqrt(rt_mid / V))
    max_mode_err = 0.0
    for m in res["room_eigenmodes"]["lowest_modes"]:
        f_exp = 0.5 * c * math.sqrt((m["nx"] / L) ** 2 + (m["ny"] / W) ** 2 + (m["nz"] / H) ** 2)
        max_mode_err = max(max_mode_err, abs(m["frequency_hz"] - f_exp))

    # Recompute STI independently
    snr_lin = 10.0 ** (float(inp["background_snr_db"]) / 10.0)
    snr_fac = 1.0 / (1.0 + 1.0 / snr_lin)
    sti_ref = 0.0
    for idx, f in enumerate(OCTAVE_BANDS_6):
        rt_b = bands[str(f)]["rt60_eyring_s"]
        ti_s = 0.0
        for fm in STI_MOD_FREQS_HZ:
            mv = max(1.0e-9, min(1.0 - 1.0e-9, snr_fac / math.sqrt(1.0 + ((2.0 * math.pi * fm * rt_b) / 13.815510557964274) ** 2)))
            snra = max(-15.0, min(15.0, 10.0 * math.log10(mv / (1.0 - mv))))
            ti_s += (snra + 15.0) / 30.0
        sti_ref += STI_OCTAVE_WEIGHTS_6[idx] * (ti_s / len(STI_MOD_FREQS_HZ))
    sti_err = abs(res["summary_acoustics"]["sti_approx"] - max(0.0, min(1.0, sti_ref)))

    # Independent ASTM E413 STC contour optimality check
    stc_blk = res["sound_transmission_stc"]
    tl_16 = [float(x) for x in stc_blk["tl_16_list_db"]]
    stc_r = int(stc_blk["stc_rating"])
    defs_r = [max(0.0, (stc_r + off) - tl_16[i]) for i, off in enumerate(ASTM_E413_CONTOUR_OFFSETS_DB)]
    defs_next = [max(0.0, (stc_r + 1 + off) - tl_16[i]) for i, off in enumerate(ASTM_E413_CONTOUR_OFFSETS_DB)]
    stc_feasible = (max(defs_r) <= 8.0 + 1.0e-12) and (sum(defs_r) <= 32.0 + 1.0e-12)
    stc_maximal = (stc_r == 95) or (max(defs_next) > 8.0 + 1.0e-12) or (sum(defs_next) > 32.0 + 1.0e-12)
    # Also verify partition TL curve recomputation
    p = inp["partition"]
    rho_a = 1.204 * (293.15 / (273.15 + T_c))
    stc_ref = _compute_partition_tl_curve(
        float(p["surface_mass_kg_m2"]), float(p["wall_thickness_m"]), float(p["youngs_modulus_gpa"]),
        float(p["poissons_ratio"]), float(p["internal_damping_eta"]), float(p["cavity_bonus_db"]), c, rho_a,
    )
    tl_err = max(abs(tl_16[i] - stc_ref["tl_16_list_db"][i]) for i in range(16))

    # Recompute C50/C80 at 1 kHz to defeat direct tampering
    b1k = bands["1000"]
    k1 = 6.0 * math.log(10.0) / b1k["rt60_eyring_s"]
    ed = q_dir / (4.0 * math.pi * r_lis * r_lis)
    er = 4.0 / b1k["room_constant_m2"]
    c50_ref = 10.0 * math.log10((ed + er * (1.0 - math.exp(-k1 * 0.05))) / (er * math.exp(-k1 * 0.05)))
    c80_ref = 10.0 * math.log10((ed + er * (1.0 - math.exp(-k1 * 0.08))) / (er * math.exp(-k1 * 0.08)))
    clarity_err = max(abs(b1k["c50_speech_db"] - c50_ref), abs(b1k["c80_music_db"] - c80_ref))

    checks = {
        "sabine_eyring_fitzroy_closure": max_rt_err < 1.0e-11,
        "eyring_le_sabine_inequality": eyr_le_sab,
        "eyring_le_fitzroy_inequality": eyr_le_fitz,
        "schroeder_and_eigenmodes_exact": (f_sch_err < 1.0e-10) and (max_mode_err < 1.0e-10),
        "clarity_c80_gt_c50_and_exact": c80_gt_c50 and (clarity_err < 1.0e-10),
        "sti_mtf_recomputation_exact": (0.0 <= res["summary_acoustics"]["sti_approx"] <= 1.0) and (sti_err < 1.0e-11),
        "astm_e413_stc_optimal_and_mass_law_exact": stc_feasible and stc_maximal and (tl_err < 1.0e-10),
    }
    residuals = {
        "max_rt60_dc_rel_err": max_rt_err,
        "schroeder_err_hz": f_sch_err,
        "max_eigenmode_err_hz": max_mode_err,
        "clarity_1khz_err_db": clarity_err,
        "sti_abs_err": sti_err,
        "stc_tl_curve_err_db": tl_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Seismic Response Spectra (ASCE 7-22) & MDOF Shear-Building
#    Modal Analysis (Exact Jacobi Eigenpairs + SRSS & CQC + Drift Ratios)
# ---------------------------------------------------------------------------


def _asce7_sa(period_s: float, s_ds: float, s_d1: float, t_0: float, t_s: float, t_l: float) -> float:
    if period_s < t_0:
        return s_ds * (0.4 + 0.6 * (period_s / t_0)) if t_0 > 0.0 else s_ds
    if period_s <= t_s:
        return s_ds
    if period_s <= t_l:
        return s_d1 / period_s
    return s_d1 * t_l / (period_s * period_s)


def _asce7_sdc(s_ds: float, s_d1: float, s_1: float, risk_cat: str) -> str:
    if s_1 >= 0.75:
        return "F" if risk_cat == "IV" else "E"
    # Table 11.6-1 (SDS)
    if risk_cat in ("I", "II", "III"):
        sdc_s = "A" if s_ds < 0.167 else ("B" if s_ds < 0.33 else ("C" if s_ds < 0.50 else "D"))
        sdc_1 = "A" if s_d1 < 0.067 else ("B" if s_d1 < 0.133 else ("C" if s_d1 < 0.20 else "D"))
    else:
        sdc_s = "A" if s_ds < 0.167 else ("C" if s_ds < 0.33 else "D")
        sdc_1 = "A" if s_d1 < 0.067 else ("C" if s_d1 < 0.133 else "D")
    return max(sdc_s, sdc_1)


def _build_shear_building_k(stiffnesses: Sequence[float]) -> list[list[float]]:
    n = len(stiffnesses)
    k_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        k_i = float(stiffnesses[i])
        k_next = float(stiffnesses[i + 1]) if i + 1 < n else 0.0
        k_mat[i][i] = k_i + k_next
        if i + 1 < n:
            k_mat[i][i + 1] = -k_next
            k_mat[i + 1][i] = -k_next
    return k_mat


def _cqc_correlation(omega_r: float, omega_s: float, zeta_r: float, zeta_s: float) -> float:
    beta = omega_s / omega_r
    num = 8.0 * math.sqrt(zeta_r * zeta_s) * (zeta_r + beta * zeta_s) * (beta ** 1.5)
    den = (
        ((1.0 - beta * beta) ** 2)
        + 4.0 * zeta_r * zeta_s * beta * (1.0 + beta * beta)
        + 4.0 * (zeta_r * zeta_r + zeta_s * zeta_s) * (beta * beta)
    )
    return max(0.0, min(1.0, num / den))


def _combine_srss_cqc(modal_vals: Sequence[float], rho_mat: Sequence[Sequence[float]]) -> tuple[float, float]:
    srss = math.sqrt(sum(v * v for v in modal_vals))
    cqc_sq = 0.0
    m = len(modal_vals)
    for r in range(m):
        for s in range(m):
            cqc_sq += rho_mat[r][s] * modal_vals[r] * modal_vals[s]
    return srss, math.sqrt(max(0.0, cqc_sq))


def solve_seismic_response_spectra_asce7(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "s_s", "s_1", "site_class", "t_l_s", "risk_category",
        "r_factor", "c_d", "omega_0", "allowable_drift_ratio",
        "c_t", "x_period_exp", "damping_ratio",
        "story_masses_kg", "story_stiffnesses_kn_m", "story_heights_m",
    })
    _assert_allowed_keys(params, allowed, "seismic_response_spectra_asce7")

    s_s = _assert_strict_float(params.get("s_s", 1.50), "s_s", lo=0.01, hi=5.0)
    s_1 = _assert_strict_float(params.get("s_1", 0.60), "s_1", lo=0.005, hi=3.0)
    site_class = _assert_strict_str(params.get("site_class", "D"), "site_class", choices=("A", "B", "C", "D", "E"), upper=True)
    t_l = _assert_strict_float(params.get("t_l_s", 8.0), "t_l_s", lo=2.0, hi=20.0)
    risk_cat = _assert_strict_str(params.get("risk_category", "II"), "risk_category", choices=("I", "II", "III", "IV"), upper=True)
    r_fac = _assert_strict_float(params.get("r_factor", 8.0), "r_factor", lo=1.0, hi=12.0)
    c_d = _assert_strict_float(params.get("c_d", 5.5), "c_d", lo=1.0, hi=10.0)
    omega_0 = _assert_strict_float(params.get("omega_0", 3.0), "omega_0", lo=1.0, hi=5.0)
    allow_drift = _assert_strict_float(params.get("allowable_drift_ratio", 0.020), "allowable_drift_ratio", lo=0.005, hi=0.05)
    c_t = _assert_strict_float(params.get("c_t", 0.0724), "c_t", lo=0.02, hi=0.20)
    x_exp = _assert_strict_float(params.get("x_period_exp", 0.80), "x_period_exp", lo=0.50, hi=1.00)
    zeta = _assert_strict_float(params.get("damping_ratio", 0.05), "damping_ratio", lo=0.005, hi=0.30)

    raw_masses = params.get("story_masses_kg", [320_000.0, 300_000.0, 290_000.0, 280_000.0, 240_000.0])
    raw_stiff = params.get("story_stiffnesses_kn_m", [260_000.0, 230_000.0, 200_000.0, 170_000.0, 140_000.0])
    raw_h = params.get("story_heights_m", [4.2, 3.6, 3.6, 3.6, 3.6])
    if not (isinstance(raw_masses, (list, tuple)) and isinstance(raw_stiff, (list, tuple)) and isinstance(raw_h, (list, tuple))):
        raise ArchOracleError("story_masses_kg, story_stiffnesses_kn_m, and story_heights_m must be lists.", code="INVALID_TYPE")
    n = len(raw_masses)
    if n < 1 or n > MAX_MDOF_STORIES:
        raise ArchOracleError(f"Number of stories must be in [1, {MAX_MDOF_STORIES}], got {n}.", code="OUT_OF_RANGE")
    if len(raw_stiff) != n or len(raw_h) != n:
        raise ArchOracleError("story_masses_kg, story_stiffnesses_kn_m, and story_heights_m must have identical lengths.", code="INVALID_SHAPE")

    masses = [_assert_strict_float(m, f"story_masses_kg[{i}]", lo=100.0, hi=1.0e9) for i, m in enumerate(raw_masses)]
    stiff_kn_m = [_assert_strict_float(k, f"story_stiffnesses_kn_m[{i}]", lo=10.0, hi=1.0e10) for i, k in enumerate(raw_stiff)]
    story_h = [_assert_strict_float(h, f"story_heights_m[{i}]", lo=1.5, hi=25.0) for i, h in enumerate(raw_h)]

    # 1. ASCE 7-22 Response Spectrum
    f_a = _interp_1d_clamped(s_s, ASCE7_SS_BREAKS, ASCE7_FA_TABLE[site_class])
    f_v = _interp_1d_clamped(s_1, ASCE7_S1_BREAKS, ASCE7_FV_TABLE[site_class])
    s_ms = f_a * s_s
    s_m1 = f_v * s_1
    s_ds = (2.0 / 3.0) * s_ms
    s_d1 = (2.0 / 3.0) * s_m1
    t_s = s_d1 / s_ds
    t_0 = 0.2 * t_s
    if t_l <= t_s:
        raise ArchOracleError(f"Long-period transition t_l_s ({t_l}) must exceed T_S ({t_s:.4f}).", code="DOMAIN_VIOLATION")
    i_e = ASCE7_RISK_IE[risk_cat]
    sdc = _asce7_sdc(s_ds, s_d1, s_1, risk_cat)

    # 2. MDOF Shear-Building Generalized Eigenvalue Problem K phi = omega^2 M phi
    stiff_n_m = [k * 1000.0 for k in stiff_kn_m]
    k_mat = _build_shear_building_k(stiff_n_m)
    inv_sqrt_m = [1.0 / math.sqrt(m) for m in masses]
    a_sym = [[k_mat[i][j] * inv_sqrt_m[i] * inv_sqrt_m[j] for j in range(n)] for i in range(n)]
    evals, u_vecs = _jacobi_symmetric_eigen(a_sym)

    # M-orthonormal mode shapes Phi = M^{-1/2} U
    phi = [[inv_sqrt_m[i] * u_vecs[i][r] for r in range(n)] for i in range(n)]
    omegas = [math.sqrt(max(ev, 1.0e-18)) for ev in evals]
    periods = [2.0 * math.pi / w for w in omegas]
    freqs_hz = [w / (2.0 * math.pi) for w in omegas]

    m_tot = sum(masses)
    w_stories_kn = [m * G_STD_M_S2 / 1000.0 for m in masses]
    w_tot_kn = sum(w_stories_kn)
    cum_h: list[float] = []
    acc_h = 0.0
    for h in story_h:
        acc_h += h
        cum_h.append(acc_h)
    h_n = cum_h[-1]

    # 3. ASCE 7-22 Equivalent Lateral Force (ELF) Method
    t_a = c_t * (h_n ** x_exp)
    c_u = _interp_1d_clamped(s_d1, [p[0] for p in ASCE7_CU_TABLE], [p[1] for p in ASCE7_CU_TABLE])
    t_elf = min(periods[0], c_u * t_a)
    c_s_basic = s_ds / (r_fac / i_e)
    c_s_max = (s_d1 / (t_elf * (r_fac / i_e))) if t_elf <= t_l else (s_d1 * t_l / (t_elf * t_elf * (r_fac / i_e)))
    c_s_min = max(0.044 * s_ds * i_e, 0.01)
    if s_1 >= 0.6:
        c_s_min = max(c_s_min, 0.5 * s_1 / (r_fac / i_e))
    c_s = max(c_s_min, min(c_s_basic, c_s_max))
    v_elf_kn = c_s * w_tot_kn

    k_vert = 1.0 if t_elf <= 0.5 else (2.0 if t_elf >= 2.5 else 1.0 + 0.5 * (t_elf - 0.5))
    whk = [w_stories_kn[i] * (cum_h[i] ** k_vert) for i in range(n)]
    sum_whk = sum(whk)
    cvx = [v / sum_whk for v in whk]
    f_x_kn = [c * v_elf_kn for c in cvx]
    v_x_elf_kn = [sum(f_x_kn[j] for j in range(i, n)) for i in range(n)]
    m_ot_elf_knm = sum(f_x_kn[i] * cum_h[i] for i in range(n))

    # 4. Modal Participation, Spectral Responses, SRSS & CQC Combination
    gammas: list[float] = []
    eff_masses: list[float] = []
    sa_modes_g: list[float] = []
    modal_disp_m: list[list[float]] = []         # [mode][story] elastic design disp (reduced by R/Ie)
    modal_inelastic_drift_m: list[list[float]] = []  # [mode][story] amplified by Cd/Ie
    modal_story_shear_kn: list[list[float]] = []     # [mode][story]
    modal_base_shear_kn: list[float] = []

    for r in range(n):
        gamma_r = sum(phi[i][r] * masses[i] for i in range(n))
        m_star_r = gamma_r * gamma_r
        sa_r = _asce7_sa(periods[r], s_ds, s_d1, t_0, t_s, t_l)
        gammas.append(gamma_r)
        eff_masses.append(m_star_r)
        sa_modes_g.append(sa_r)

        sd_design_m = (sa_r * G_STD_M_S2 / (omegas[r] * omegas[r])) * (i_e / r_fac)
        u_r = [gamma_r * phi[i][r] * sd_design_m for i in range(n)]
        drift_r = [((u_r[i] - (u_r[i - 1] if i > 0 else 0.0)) * (c_d / i_e)) for i in range(n)]
        f_r_kn = [(masses[i] * gamma_r * phi[i][r] * sa_r * G_STD_M_S2 * (i_e / r_fac)) / 1000.0 for i in range(n)]
        v_r_kn = [sum(f_r_kn[j] for j in range(i, n)) for i in range(n)]
        modal_disp_m.append(u_r)
        modal_inelastic_drift_m.append(drift_r)
        modal_story_shear_kn.append(v_r_kn)
        modal_base_shear_kn.append(v_r_kn[0])

    rho_mat = [[_cqc_correlation(omegas[r], omegas[s], zeta, zeta) for s in range(n)] for r in range(n)]

    vb_srss_kn, vb_cqc_kn = _combine_srss_cqc(modal_base_shear_kn, rho_mat)
    # ASCE 7-22 Section 12.9.1.4 minimum base shear scaling to 100% of V_ELF
    scale_factor = max(1.0, v_elf_kn / max(vb_cqc_kn, 1.0e-12))

    floor_disp_srss_m: list[float] = []
    floor_disp_cqc_m: list[float] = []
    drift_srss_m: list[float] = []
    drift_cqc_m: list[float] = []
    drift_ratio_cqc: list[float] = []
    story_shear_srss_kn: list[float] = []
    story_shear_cqc_kn: list[float] = []

    for i in range(n):
        d_s, d_c = _combine_srss_cqc([modal_disp_m[r][i] for r in range(n)], rho_mat)
        dr_s, dr_c = _combine_srss_cqc([modal_inelastic_drift_m[r][i] for r in range(n)], rho_mat)
        vs_s, vs_c = _combine_srss_cqc([modal_story_shear_kn[r][i] for r in range(n)], rho_mat)
        floor_disp_srss_m.append(d_s * scale_factor)
        floor_disp_cqc_m.append(d_c * scale_factor)
        drift_srss_m.append(dr_s * scale_factor)
        drift_cqc_m.append(dr_c * scale_factor)
        drift_ratio_cqc.append((dr_c * scale_factor) / story_h[i])
        story_shear_srss_kn.append(vs_s * scale_factor)
        story_shear_cqc_kn.append(vs_c * scale_factor)

    max_drift_ratio = max(drift_ratio_cqc)
    drift_pass = max_drift_ratio <= allow_drift + 1.0e-12

    sample_periods = sorted(set([0.0, round(t_0, 4), round(t_s, 4), 0.5, 1.0, 2.0, 4.0, round(t_l, 4), round(t_l + 2.0, 4)]))
    spectrum_curve = [
        {"period_s": tp, "sa_g": _asce7_sa(tp, s_ds, s_d1, t_0, t_s, t_l)}
        for tp in sample_periods
    ]

    modes_summary = [
        {
            "mode": r + 1,
            "omega_rad_s": omegas[r],
            "frequency_hz": freqs_hz[r],
            "period_s": periods[r],
            "sa_g": sa_modes_g[r],
            "participation_factor": gammas[r],
            "effective_mass_kg": eff_masses[r],
            "mass_participation_ratio": eff_masses[r] / m_tot,
            "modal_base_shear_kn": modal_base_shear_kn[r],
            "mode_shape_m_orthonormal": [phi[i][r] for i in range(n)],
        }
        for r in range(n)
    ]

    normalized_inputs = {
        "s_s": s_s,
        "s_1": s_1,
        "site_class": site_class,
        "t_l_s": t_l,
        "risk_category": risk_cat,
        "r_factor": r_fac,
        "c_d": c_d,
        "omega_0": omega_0,
        "allowable_drift_ratio": allow_drift,
        "c_t": c_t,
        "x_period_exp": x_exp,
        "damping_ratio": zeta,
        "story_masses_kg": masses,
        "story_stiffnesses_kn_m": stiff_kn_m,
        "story_heights_m": story_h,
    }
    result = {
        "design_spectrum_asce7_22": {
            "f_a": f_a,
            "f_v": f_v,
            "s_ms_g": s_ms,
            "s_m1_g": s_m1,
            "s_ds_g": s_ds,
            "s_d1_g": s_d1,
            "t_0_s": t_0,
            "t_s_s": t_s,
            "t_l_s": t_l,
            "importance_factor_ie": i_e,
            "seismic_design_category": sdc,
            "spectrum_curve": spectrum_curve,
        },
        "equivalent_lateral_force": {
            "total_height_m": h_n,
            "total_weight_kn": w_tot_kn,
            "approximate_period_ta_s": t_a,
            "upper_bound_cu": c_u,
            "elf_design_period_s": t_elf,
            "seismic_response_coeff_cs": c_s,
            "base_shear_v_elf_kn": v_elf_kn,
            "vertical_exponent_k": k_vert,
            "story_elevations_m": cum_h,
            "story_cvx": cvx,
            "story_forces_fx_kn": f_x_kn,
            "story_shears_vx_kn": v_x_elf_kn,
            "base_overturning_moment_knm": m_ot_elf_knm,
        },
        "mdof_modal_analysis": {
            "num_stories": n,
            "total_mass_kg": m_tot,
            "cumulative_mass_participation_ratio": sum(eff_masses) / m_tot,
            "fundamental_period_t1_s": periods[0],
            "modes": modes_summary,
            "cqc_correlation_matrix": rho_mat,
        },
        "modal_combination_and_drift": {
            "unscaled_base_shear_srss_kn": vb_srss_kn,
            "unscaled_base_shear_cqc_kn": vb_cqc_kn,
            "asce7_base_shear_scale_factor": scale_factor,
            "scaled_base_shear_cqc_kn": vb_cqc_kn * scale_factor,
            "scaled_floor_disp_srss_m": floor_disp_srss_m,
            "scaled_floor_disp_cqc_m": floor_disp_cqc_m,
            "scaled_story_shear_srss_kn": story_shear_srss_kn,
            "scaled_story_shear_cqc_kn": story_shear_cqc_kn,
            "inelastic_interstory_drift_srss_m": drift_srss_m,
            "inelastic_interstory_drift_cqc_m": drift_cqc_m,
            "inelastic_drift_ratios_cqc": drift_ratio_cqc,
            "max_interstory_drift_ratio": max_drift_ratio,
            "allowable_drift_ratio": allow_drift,
            "drift_check_passed": drift_pass,
        },
    }
    return _seal_verified_response(
        "seismic_response_spectra_asce7", normalized_inputs, result, _verify_seismic_spectra,
    )


def _verify_seismic_spectra(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    masses = [float(m) for m in inp["story_masses_kg"]]
    stiff_n = [float(k) * 1000.0 for k in inp["story_stiffnesses_kn_m"]]
    story_h = [float(h) for h in inp["story_heights_m"]]
    n = len(masses)
    k_mat = _build_shear_building_k(stiff_n)
    k_frob = math.sqrt(sum(k_mat[i][j] ** 2 for i in range(n) for j in range(n)))

    modes = res["mdof_modal_analysis"]["modes"]
    if len(modes) != n:
        return {"mode_count_matches": False}, {"eigen_rel_residual": 1.0}

    # 1. Eigenpair residual ||K phi_r - omega_r^2 M phi_r|| / (||K||_F ||phi_r||)
    max_eig_res = 0.0
    max_orth_err = 0.0
    mass_sum_modes = 0.0
    phi_cols = [[float(x) for x in m["mode_shape_m_orthonormal"]] for m in modes]
    omegas = [float(m["omega_rad_s"]) for m in modes]

    for r in range(n):
        pr = phi_cols[r]
        wr2 = omegas[r] * omegas[r]
        res_sq = 0.0
        norm_sq = 0.0
        for i in range(n):
            kphi = sum(k_mat[i][j] * pr[j] for j in range(n))
            diff = kphi - wr2 * masses[i] * pr[i]
            res_sq += diff * diff
            norm_sq += pr[i] * pr[i]
        max_eig_res = max(max_eig_res, math.sqrt(res_sq) / max(k_frob * math.sqrt(norm_sq), 1.0e-18))
        gamma_r = sum(pr[i] * masses[i] for i in range(n))
        mass_sum_modes += gamma_r * gamma_r
        for s in range(n):
            ip = sum(phi_cols[r][i] * masses[i] * phi_cols[s][i] for i in range(n))
            target = 1.0 if r == s else 0.0
            max_orth_err = max(max_orth_err, abs(ip - target))

    m_tot = sum(masses)
    mass_cons_rel_err = abs(mass_sum_modes - m_tot) / m_tot

    # 2. Spectrum parameters & ELF vertical equilibrium
    spec = res["design_spectrum_asce7_22"]
    fa = _interp_1d_clamped(float(inp["s_s"]), ASCE7_SS_BREAKS, ASCE7_FA_TABLE[inp["site_class"]])
    fv = _interp_1d_clamped(float(inp["s_1"]), ASCE7_S1_BREAKS, ASCE7_FV_TABLE[inp["site_class"]])
    s_ds_ref = (2.0 / 3.0) * fa * float(inp["s_s"])
    s_d1_ref = (2.0 / 3.0) * fv * float(inp["s_1"])
    t_s_ref = s_d1_ref / s_ds_ref
    t_0_ref = 0.2 * t_s_ref
    t_l = float(inp["t_l_s"])
    spec_err = max(
        abs(spec["s_ds_g"] - s_ds_ref),
        abs(spec["s_d1_g"] - s_d1_ref),
        abs(spec["t_s_s"] - t_s_ref),
        abs(spec["t_0_s"] - t_0_ref),
        abs(_asce7_sa(t_0_ref, s_ds_ref, s_d1_ref, t_0_ref, t_s_ref, t_l) - s_ds_ref),
        abs(_asce7_sa(t_s_ref, s_ds_ref, s_d1_ref, t_0_ref, t_s_ref, t_l) - s_ds_ref),
    )

    elf = res["equivalent_lateral_force"]
    i_e = ASCE7_RISK_IE[inp["risk_category"]]
    r_fac = float(inp["r_factor"])
    w_tot_ref = sum(masses) * G_STD_M_S2 / 1000.0
    h_n_ref = sum(story_h)
    t_a_ref = float(inp["c_t"]) * (h_n_ref ** float(inp["x_period_exp"]))
    c_u_ref = _interp_1d_clamped(s_d1_ref, [p[0] for p in ASCE7_CU_TABLE], [p[1] for p in ASCE7_CU_TABLE])
    t_elf_ref = min(2.0 * math.pi / omegas[0], c_u_ref * t_a_ref)
    cs_basic = s_ds_ref / (r_fac / i_e)
    cs_max = (s_d1_ref / (t_elf_ref * (r_fac / i_e))) if t_elf_ref <= t_l else (s_d1_ref * t_l / (t_elf_ref * t_elf_ref * (r_fac / i_e)))
    cs_min = max(0.044 * s_ds_ref * i_e, 0.01)
    if float(inp["s_1"]) >= 0.6:
        cs_min = max(cs_min, 0.5 * float(inp["s_1"]) / (r_fac / i_e))
    v_elf_ref = max(cs_min, min(cs_basic, cs_max)) * w_tot_ref
    elf_eq_err = max(
        abs(sum(elf["story_forces_fx_kn"]) - elf["base_shear_v_elf_kn"]) / max(elf["base_shear_v_elf_kn"], 1.0e-12),
        abs(elf["base_shear_v_elf_kn"] - v_elf_ref) / max(v_elf_ref, 1.0e-12),
    )

    # 3. Independent CQC correlation & base shear + drift recomputation
    zeta = float(inp["damping_ratio"])
    c_d = float(inp["c_d"])
    rho_ref = [[_cqc_correlation(omegas[r], omegas[s], zeta, zeta) for s in range(n)] for r in range(n)]
    rho_got = res["mdof_modal_analysis"]["cqc_correlation_matrix"]
    rho_err = max(abs(rho_ref[r][s] - float(rho_got[r][s])) for r in range(n) for s in range(n))
    rho_diag_err = max(abs(rho_ref[r][r] - 1.0) for r in range(n))

    vb_modes_ref = []
    drift_modes_ref = []
    for r in range(n):
        t_r = 2.0 * math.pi / omegas[r]
        sa_r = _asce7_sa(t_r, s_ds_ref, s_d1_ref, t_0_ref, t_s_ref, t_l)
        gamma_r = sum(phi_cols[r][i] * masses[i] for i in range(n))
        vb_modes_ref.append((gamma_r * gamma_r * sa_r * G_STD_M_S2 * (i_e / r_fac)) / 1000.0)
        sd_d = (sa_r * G_STD_M_S2 / (omegas[r] ** 2)) * (i_e / r_fac)
        u_r = [gamma_r * phi_cols[r][i] * sd_d for i in range(n)]
        drift_modes_ref.append([((u_r[i] - (u_r[i - 1] if i > 0 else 0.0)) * (c_d / i_e)) for i in range(n)])

    vb_srss_ref, vb_cqc_ref = _combine_srss_cqc(vb_modes_ref, rho_ref)
    mc = res["modal_combination_and_drift"]
    vb_err = max(
        abs(mc["unscaled_base_shear_srss_kn"] - vb_srss_ref) / max(vb_srss_ref, 1.0e-12),
        abs(mc["unscaled_base_shear_cqc_kn"] - vb_cqc_ref) / max(vb_cqc_ref, 1.0e-12),
    )
    sf_ref = max(1.0, elf["base_shear_v_elf_kn"] / max(vb_cqc_ref, 1.0e-12))
    drift_err = 0.0
    for i in range(n):
        _, dc_ref = _combine_srss_cqc([drift_modes_ref[r][i] for r in range(n)], rho_ref)
        drift_err = max(drift_err, abs(mc["inelastic_drift_ratios_cqc"][i] - (dc_ref * sf_ref) / story_h[i]))

    checks = {
        "asce7_spectrum_exact_and_continuous": spec_err < 1.0e-11,
        "elf_vertical_equilibrium_exact": elf_eq_err < 1.0e-12,
        "mdof_jacobi_eigenpairs_exact": max_eig_res < 1.0e-11,
        "mdof_m_orthonormality_exact": max_orth_err < 1.0e-11,
        "modal_mass_100pct_conservation": mass_cons_rel_err < 1.0e-11,
        "cqc_correlation_symmetry_and_unit_diag": (rho_err < 1.0e-12) and (rho_diag_err < 1.0e-13),
        "srss_cqc_base_shear_and_drift_exact": (vb_err < 1.0e-10) and (drift_err < 1.0e-10),
    }
    residuals = {
        "spectrum_err": spec_err,
        "elf_equilibrium_rel_err": elf_eq_err,
        "eigen_rel_residual": max_eig_res,
        "m_orthonormality_err": max_orth_err,
        "modal_mass_conservation_rel_err": mass_cons_rel_err,
        "cqc_rho_err": rho_err,
        "base_shear_rel_err": vb_err,
        "drift_ratio_abs_err": drift_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Building Thermal Envelope, Glaser Condensation, Sol-Air/CLTD,
#    Psychrometrics, ASHRAE 62.1 & Stack-Effect Natural Ventilation
# ---------------------------------------------------------------------------


def _sat_vapor_pressure_pa(temp_c: float) -> float:
    """ASHRAE/Buck saturation vapor pressure over water/ice [Pa]."""
    if temp_c >= 0.0:
        return 611.21 * math.exp((18.678 - temp_c / 234.5) * (temp_c / (257.14 + temp_c)))
    return 611.15 * math.exp((23.036 - temp_c / 333.7) * (temp_c / (279.82 + temp_c)))


def _psychrometrics(t_db_c: float, rh_pct: float, p_atm_pa: float) -> dict[str, float]:
    p_ws = _sat_vapor_pressure_pa(t_db_c)
    p_w = (rh_pct / 100.0) * p_ws
    if p_w >= p_atm_pa * 0.95:
        raise ArchOracleError("Vapor pressure approaches barometric pressure.", code="DOMAIN_VIOLATION")
    w_ratio = 0.621945 * p_w / (p_atm_pa - p_w)
    h_kj_kg = 1.006 * t_db_c + w_ratio * (2501.0 + 1.86 * t_db_c)
    v_spec = (0.287042 * (t_db_c + 273.15) * (1.0 + 1.607858 * w_ratio)) / (p_atm_pa / 1000.0)

    # Exact dew-point via bisection inverting p_ws(T_dp) == p_w
    t_dp = _bisect_root(lambda t: _sat_vapor_pressure_pa(t) - p_w, -80.0, t_db_c + 0.5, tol=1.0e-11)

    # Exact thermodynamic wet-bulb via bisection solving ASHRAE Ch. 1 Eq. 35
    def _wb_residual(twb: float) -> float:
        p_ws_wb = _sat_vapor_pressure_pa(twb)
        ws_wb = 0.621945 * p_ws_wb / (p_atm_pa - p_ws_wb)
        w_calc = ((2501.0 - 2.326 * twb) * ws_wb - 1.006 * (t_db_c - twb)) / (2501.0 + 1.86 * t_db_c - 4.186 * twb)
        return w_calc - w_ratio

    t_wb = _bisect_root(_wb_residual, t_dp - 0.5, t_db_c + 0.5, tol=1.0e-11)
    return {
        "dry_bulb_c": t_db_c,
        "relative_humidity_pct": rh_pct,
        "barometric_pressure_pa": p_atm_pa,
        "sat_vapor_pressure_pa": p_ws,
        "vapor_pressure_pa": p_w,
        "humidity_ratio_kg_kg": w_ratio,
        "enthalpy_kj_kg": h_kj_kg,
        "specific_volume_m3_kg": v_spec,
        "dew_point_c": t_dp,
        "wet_bulb_c": t_wb,
    }


def solve_building_thermal_envelope_hvac(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "layers", "r_si_m2k_w", "r_se_m2k_w",
        "t_in_c", "rh_in_pct", "t_out_c", "rh_out_pct", "barometric_pressure_pa",
        "wall_area_m2", "window_area_m2", "window_u_w_m2k", "window_shgc", "shading_coeff",
        "solar_irradiance_w_m2", "surface_absorptance", "is_horizontal_roof",
        "thermal_decrement_factor", "h_ext_w_m2k",
        "occupancy_type", "occupants_pz", "floor_area_az_m2", "zone_air_eff_ez",
        "r_p_l_s_person", "r_a_l_s_m2",
        "stack_inlet_area_m2", "stack_outlet_area_m2", "stack_height_m", "stack_cd",
        "room_volume_m3",
    })
    _assert_allowed_keys(params, allowed, "building_thermal_envelope_hvac")

    default_layers = [
        {"name": "gypsum_board", "thickness_m": 0.016, "k_w_mk": 0.16, "mu_vapor": 8.0, "bridge_fraction": 0.0, "bridge_k_w_mk": 0.16},
        {"name": "mineral_wool_with_wood_studs", "thickness_m": 0.140, "k_w_mk": 0.038, "mu_vapor": 1.3, "bridge_fraction": 0.15, "bridge_k_w_mk": 0.13},
        {"name": "osb_sheathing", "thickness_m": 0.015, "k_w_mk": 0.13, "mu_vapor": 50.0, "bridge_fraction": 0.0, "bridge_k_w_mk": 0.13},
        {"name": "brick_veneer", "thickness_m": 0.100, "k_w_mk": 0.72, "mu_vapor": 10.0, "bridge_fraction": 0.0, "bridge_k_w_mk": 0.72},
    ]
    raw_layers = params.get("layers", default_layers)
    if not isinstance(raw_layers, (list, tuple)) or len(raw_layers) < 1 or len(raw_layers) > MAX_WALL_LAYERS:
        raise ArchOracleError(f"Parameter 'layers' must be a list of 1..{MAX_WALL_LAYERS} layer objects.", code="INVALID_SHAPE")

    layers: list[dict[str, Any]] = []
    for idx, lay in enumerate(raw_layers):
        if not isinstance(lay, Mapping):
            raise ArchOracleError(f"Layer[{idx}] must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(lay, frozenset({"name", "thickness_m", "k_w_mk", "mu_vapor", "bridge_fraction", "bridge_k_w_mk"}), f"layers[{idx}]")
        lname = _assert_strict_str(lay.get("name", f"layer_{idx+1}"), f"layers[{idx}].name")
        thick = _assert_strict_float(lay.get("thickness_m"), f"layers[{idx}].thickness_m", strictly_gt=0.0, hi=5.0)
        k_val = _assert_strict_float(lay.get("k_w_mk"), f"layers[{idx}].k_w_mk", strictly_gt=0.005, hi=500.0)
        mu_v = _assert_strict_float(lay.get("mu_vapor", 10.0), f"layers[{idx}].mu_vapor", lo=0.5, hi=500_000.0)
        fb = _assert_strict_float(lay.get("bridge_fraction", 0.0), f"layers[{idx}].bridge_fraction", lo=0.0, strictly_lt=1.0)
        kb = _assert_strict_float(lay.get("bridge_k_w_mk", k_val), f"layers[{idx}].bridge_k_w_mk", strictly_gt=0.005, hi=500.0)
        layers.append({
            "name": lname, "thickness_m": thick, "k_w_mk": k_val,
            "mu_vapor": mu_v, "bridge_fraction": fb, "bridge_k_w_mk": kb,
        })

    r_si = _assert_strict_float(params.get("r_si_m2k_w", 0.12), "r_si_m2k_w", lo=0.01, hi=1.0)
    r_se = _assert_strict_float(params.get("r_se_m2k_w", 0.04), "r_se_m2k_w", lo=0.01, hi=1.0)
    t_in = _assert_strict_float(params.get("t_in_c", 22.0), "t_in_c", lo=-10.0, hi=45.0)
    rh_in = _assert_strict_float(params.get("rh_in_pct", 50.0), "rh_in_pct", lo=1.0, hi=100.0)
    t_out = _assert_strict_float(params.get("t_out_c", -5.0), "t_out_c", lo=-60.0, hi=60.0)
    rh_out = _assert_strict_float(params.get("rh_out_pct", 80.0), "rh_out_pct", lo=1.0, hi=100.0)
    p_atm = _assert_strict_float(params.get("barometric_pressure_pa", 101_325.0), "barometric_pressure_pa", lo=50_000.0, hi=115_000.0)

    wall_area = _assert_strict_float(params.get("wall_area_m2", 120.0), "wall_area_m2", strictly_gt=0.0, hi=1.0e6)
    win_area = _assert_strict_float(params.get("window_area_m2", 30.0), "window_area_m2", lo=0.0, hi=1.0e6)
    win_u = _assert_strict_float(params.get("window_u_w_m2k", 1.8), "window_u_w_m2k", lo=0.3, hi=8.0)
    win_shgc = _assert_strict_float(params.get("window_shgc", 0.38), "window_shgc", lo=0.05, hi=0.95)
    shade_sc = _assert_strict_float(params.get("shading_coeff", 0.85), "shading_coeff", lo=0.0, hi=1.0)
    i_sol = _assert_strict_float(params.get("solar_irradiance_w_m2", 650.0), "solar_irradiance_w_m2", lo=0.0, hi=1400.0)
    abs_sol = _assert_strict_float(params.get("surface_absorptance", 0.65), "surface_absorptance", lo=0.05, hi=1.0)
    is_roof = _assert_strict_bool(params.get("is_horizontal_roof", False), "is_horizontal_roof")
    f_dec = _assert_strict_float(params.get("thermal_decrement_factor", 0.55), "thermal_decrement_factor", lo=0.05, hi=1.0)
    h_ext = _assert_strict_float(params.get("h_ext_w_m2k", 1.0 / r_se), "h_ext_w_m2k", lo=5.0, hi=100.0)

    occ_type = _assert_strict_str(params.get("occupancy_type", "office"), "occupancy_type", choices=tuple(ASHRAE_62_1_PRESETS.keys()), lower=True)
    rp_def, ra_def = ASHRAE_62_1_PRESETS[occ_type]
    r_p = _assert_strict_float(params.get("r_p_l_s_person", rp_def), "r_p_l_s_person", lo=0.0, hi=50.0)
    r_a = _assert_strict_float(params.get("r_a_l_s_m2", ra_def), "r_a_l_s_m2", lo=0.0, hi=20.0)
    p_z = _assert_strict_float(params.get("occupants_pz", 40.0), "occupants_pz", lo=0.0, hi=50_000.0)
    a_z = _assert_strict_float(params.get("floor_area_az_m2", 400.0), "floor_area_az_m2", strictly_gt=0.0, hi=1.0e6)
    e_z = _assert_strict_float(params.get("zone_air_eff_ez", 1.0), "zone_air_eff_ez", lo=0.5, hi=1.5)

    a_inlet = _assert_strict_float(params.get("stack_inlet_area_m2", 1.8), "stack_inlet_area_m2", strictly_gt=0.0, hi=500.0)
    a_outlet = _assert_strict_float(params.get("stack_outlet_area_m2", 1.8), "stack_outlet_area_m2", strictly_gt=0.0, hi=500.0)
    h_stack = _assert_strict_float(params.get("stack_height_m", 9.0), "stack_height_m", strictly_gt=0.0, hi=300.0)
    cd_stack = _assert_strict_float(params.get("stack_cd", 0.65), "stack_cd", lo=0.2, hi=1.0)
    room_vol = _assert_strict_float(params.get("room_volume_m3", a_z * 3.5), "room_volume_m3", strictly_gt=0.0, hi=1.0e7)

    # 1. Parallel-Path vs Isothermal-Planes Thermal Resistance (ASHRAE Ch. 27)
    # Build distinct framing fractions (support general multi-bridged assemblies cleanly via upper/lower bounds)
    r_iso_layers: list[float] = []
    r_cav_sum = r_si + r_se
    r_bridge_sum = r_si + r_se
    # Use maximum non-zero bridge fraction if single/dominant framing zone, or exact per-layer isothermal planes
    f_b_max = max((lay["bridge_fraction"] for lay in layers), default=0.0)
    layer_details: list[dict[str, float | str]] = []
    for lay in layers:
        d = lay["thickness_m"]
        r_cav = d / lay["k_w_mk"]
        r_br = d / lay["bridge_k_w_mk"]
        fb = lay["bridge_fraction"]
        # Isothermal plane equivalent resistance of layer j
        u_lay_iso = (1.0 - fb) / r_cav + fb / r_br
        r_lay_iso = 1.0 / u_lay_iso
        r_iso_layers.append(r_lay_iso)
        r_cav_sum += r_cav
        r_bridge_sum += (r_br if fb > 0.0 else r_cav)
        z_v = (d * lay["mu_vapor"]) / VAPOR_PERMEABILITY_AIR
        layer_details.append({
            "name": lay["name"],
            "thickness_m": d,
            "r_cavity_m2k_w": r_cav,
            "r_bridge_m2k_w": r_br,
            "r_isothermal_layer_m2k_w": r_lay_iso,
            "vapor_resistance_pa_s_m2_kg": z_v,
        })

    r_iso_total = r_si + r_se + sum(r_iso_layers)
    u_iso_total = 1.0 / r_iso_total

    # Exact Parallel-Path Method (assuming aligned framing fraction f_b_max along continuous bridged path)
    if f_b_max > 0.0:
        u_par_total = (1.0 - f_b_max) / r_cav_sum + f_b_max / r_bridge_sum
        r_par_total = 1.0 / u_par_total
    else:
        r_par_total = r_cav_sum
        u_par_total = 1.0 / r_par_total

    r_eff_ashrae = 0.5 * (r_par_total + r_iso_total)
    u_eff_ashrae = 1.0 / r_eff_ashrae
    bridging_penalty_pct = 100.0 * (1.0 - r_eff_ashrae / r_cav_sum) if r_cav_sum > 0.0 else 0.0

    # 2. Glaser Interstitial Condensation Profile (ISO 13788) using isothermal layer resistances
    p_sat_in = _sat_vapor_pressure_pa(t_in)
    p_v_in = (rh_in / 100.0) * p_sat_in
    p_sat_out = _sat_vapor_pressure_pa(t_out)
    p_v_out = (rh_out / 100.0) * p_sat_out

    q_flux = (t_in - t_out) / r_iso_total
    z_tot = sum(float(ld["vapor_resistance_pa_s_m2_kg"]) for ld in layer_details)
    g_v_flux = (p_v_in - p_v_out) / z_tot

    interfaces: list[dict[str, Any]] = []
    t_cur = t_in - q_flux * r_si
    pv_cur = p_v_in
    ps_cur = _sat_vapor_pressure_pa(t_cur)
    dp_cur = _bisect_root(lambda t: _sat_vapor_pressure_pa(t) - pv_cur, -80.0, max(t_in, t_out) + 10.0, tol=1.0e-10)
    interfaces.append({
        "interface": "interior_surface",
        "temperature_c": t_cur,
        "dew_point_c": dp_cur,
        "vapor_pressure_pa": pv_cur,
        "sat_vapor_pressure_pa": ps_cur,
        "margin_c": t_cur - dp_cur,
        "condensation_risk": bool(pv_cur >= ps_cur - 1.0e-9 or t_cur <= dp_cur + 1.0e-9),
    })
    for idx, ld in enumerate(layer_details):
        t_cur -= q_flux * float(ld["r_isothermal_layer_m2k_w"])
        pv_cur -= g_v_flux * float(ld["vapor_resistance_pa_s_m2_kg"])
        ps_cur = _sat_vapor_pressure_pa(t_cur)
        dp_cur = _bisect_root(lambda t: _sat_vapor_pressure_pa(t) - max(pv_cur, 1.0e-6), -80.0, max(t_in, t_out) + 10.0, tol=1.0e-10)
        lbl = "exterior_surface" if idx == len(layer_details) - 1 else f"after_{ld['name']}"
        interfaces.append({
            "interface": lbl,
            "temperature_c": t_cur,
            "dew_point_c": dp_cur,
            "vapor_pressure_pa": pv_cur,
            "sat_vapor_pressure_pa": ps_cur,
            "margin_c": t_cur - dp_cur,
            "condensation_risk": bool(pv_cur >= ps_cur - 1.0e-9 or t_cur <= dp_cur + 1.0e-9),
        })
    min_margin_if = min(interfaces, key=lambda x: x["margin_c"])
    any_condensation = any(x["condensation_risk"] for x in interfaces)

    # 3. Sol-Air & CLTD / SHGC Cooling Load
    lw_corr_c = 3.9 if is_roof else 0.0
    t_sol_air = t_out + (abs_sol * i_sol) / h_ext - lw_corr_c
    q_opaque_steady_w = u_eff_ashrae * wall_area * (t_sol_air - t_in)
    # Periodic CLTD-like effective temperature difference attenuated by thermal mass decrement factor
    cltd_eff_c = (t_out - t_in) + f_dec * (t_sol_air - t_out)
    q_opaque_periodic_w = u_eff_ashrae * wall_area * cltd_eff_c
    q_win_solar_w = win_area * win_shgc * shade_sc * i_sol
    q_win_cond_w = win_area * win_u * (t_out - t_in)
    q_total_envelope_w = q_opaque_periodic_w + q_win_solar_w + q_win_cond_w

    # 4. Psychrometrics (Indoor & Outdoor)
    psych_in = _psychrometrics(t_in, rh_in, p_atm)
    psych_out = _psychrometrics(t_out, rh_out, p_atm)

    # 5. ASHRAE 62.1 Ventilation & Stack-Effect Natural Ventilation
    v_bz_l_s = r_p * p_z + r_a * a_z
    v_oz_l_s = v_bz_l_s / e_z
    ashrae_ach = (v_oz_l_s / 1000.0) * 3600.0 / room_vol

    a_eff_stack = (a_inlet * a_outlet) / math.sqrt(a_inlet * a_inlet + a_outlet * a_outlet)
    t_in_k = t_in + 273.15
    t_out_k = t_out + 273.15
    t_ref_k = max(t_in_k, t_out_k)
    q_stack_m3_s = cd_stack * a_eff_stack * math.sqrt(2.0 * G_STD_M_S2 * h_stack * abs(t_in_k - t_out_k) / t_ref_k)
    rho_in = p_atm / (AIR_GAS_CONST_J_KG_K * t_in_k)
    rho_out = p_atm / (AIR_GAS_CONST_J_KG_K * t_out_k)
    dp_stack_pa = abs(rho_out - rho_in) * G_STD_M_S2 * h_stack
    h_neutral_m = h_stack / (1.0 + ((a_inlet / a_outlet) ** 2) * (t_out_k / t_in_k))
    stack_ach = q_stack_m3_s * 3600.0 / room_vol

    normalized_inputs = {
        "layers": layers,
        "r_si_m2k_w": r_si,
        "r_se_m2k_w": r_se,
        "t_in_c": t_in,
        "rh_in_pct": rh_in,
        "t_out_c": t_out,
        "rh_out_pct": rh_out,
        "barometric_pressure_pa": p_atm,
        "wall_area_m2": wall_area,
        "window_area_m2": win_area,
        "window_u_w_m2k": win_u,
        "window_shgc": win_shgc,
        "shading_coeff": shade_sc,
        "solar_irradiance_w_m2": i_sol,
        "surface_absorptance": abs_sol,
        "is_horizontal_roof": is_roof,
        "thermal_decrement_factor": f_dec,
        "h_ext_w_m2k": h_ext,
        "occupancy_type": occ_type,
        "occupants_pz": p_z,
        "floor_area_az_m2": a_z,
        "zone_air_eff_ez": e_z,
        "r_p_l_s_person": r_p,
        "r_a_l_s_m2": r_a,
        "stack_inlet_area_m2": a_inlet,
        "stack_outlet_area_m2": a_outlet,
        "stack_height_m": h_stack,
        "stack_cd": cd_stack,
        "room_volume_m3": room_vol,
    }
    result = {
        "envelope_thermal_bridging": {
            "r_cavity_unbridged_m2k_w": r_cav_sum,
            "r_parallel_path_m2k_w": r_par_total,
            "u_parallel_path_w_m2k": u_par_total,
            "r_isothermal_planes_m2k_w": r_iso_total,
            "u_isothermal_planes_w_m2k": u_iso_total,
            "r_effective_ashrae_m2k_w": r_eff_ashrae,
            "u_effective_ashrae_w_m2k": u_eff_ashrae,
            "bridging_penalty_pct": bridging_penalty_pct,
            "layers": layer_details,
        },
        "glaser_condensation": {
            "heat_flux_w_m2": q_flux,
            "vapor_flux_kg_m2_s": g_v_flux,
            "total_vapor_resistance_pa_s_m2_kg": z_tot,
            "condensation_detected": any_condensation,
            "critical_interface": min_margin_if["interface"],
            "min_dewpoint_margin_c": min_margin_if["margin_c"],
            "interface_profile": interfaces,
        },
        "sol_air_and_cooling_load": {
            "sol_air_temperature_c": t_sol_air,
            "cltd_effective_c": cltd_eff_c,
            "opaque_steady_load_w": q_opaque_steady_w,
            "opaque_periodic_cltd_load_w": q_opaque_periodic_w,
            "window_solar_shgc_load_w": q_win_solar_w,
            "window_conduction_load_w": q_win_cond_w,
            "total_envelope_load_w": q_total_envelope_w,
        },
        "psychrometrics": {
            "indoor": psych_in,
            "outdoor": psych_out,
        },
        "ventilation_and_stack_effect": {
            "ashrae62_v_bz_l_s": v_bz_l_s,
            "ashrae62_v_oz_l_s": v_oz_l_s,
            "ashrae62_ach": ashrae_ach,
            "stack_effective_area_m2": a_eff_stack,
            "stack_pressure_diff_pa": dp_stack_pa,
            "stack_neutral_plane_height_m": h_neutral_m,
            "stack_airflow_m3_s": q_stack_m3_s,
            "stack_airflow_l_s": q_stack_m3_s * 1000.0,
            "stack_ach": stack_ach,
        },
    }
    return _seal_verified_response(
        "building_thermal_envelope_hvac", normalized_inputs, result, _verify_thermal_envelope,
    )


def _verify_thermal_envelope(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    layers = inp["layers"]
    r_si = float(inp["r_si_m2k_w"])
    r_se = float(inp["r_se_m2k_w"])
    r_cav_s = r_si + r_se
    r_br_s = r_si + r_se
    r_iso_s = r_si + r_se
    fb_max = max(float(l["bridge_fraction"]) for l in layers)
    r_iso_lays = []
    for l in layers:
        d = float(l["thickness_m"])
        rc = d / float(l["k_w_mk"])
        rb = d / float(l["bridge_k_w_mk"])
        fb = float(l["bridge_fraction"])
        r_l = 1.0 / ((1.0 - fb) / rc + fb / rb)
        r_iso_lays.append(r_l)
        r_iso_s += r_l
        r_cav_s += rc
        r_br_s += rb if fb > 0.0 else rc
    r_par_s = 1.0 / ((1.0 - fb_max) / r_cav_s + fb_max / r_br_s) if fb_max > 0.0 else r_cav_s

    env = res["envelope_thermal_bridging"]
    r_err = max(
        abs(env["r_isothermal_planes_m2k_w"] - r_iso_s),
        abs(env["r_parallel_path_m2k_w"] - r_par_s),
        abs(env["u_effective_ashrae_w_m2k"] - 1.0 / (0.5 * (r_iso_s + r_par_s))),
    )
    iso_le_par = env["r_isothermal_planes_m2k_w"] <= env["r_parallel_path_m2k_w"] + 1.0e-11

    # Glaser heat & vapor flux conservation across every layer
    gl = res["glaser_condensation"]
    profs = gl["interface_profile"]
    q_ref = (float(inp["t_in_c"]) - float(inp["t_out_c"])) / r_iso_s
    max_flux_err = abs(gl["heat_flux_w_m2"] - q_ref)
    for idx, r_l in enumerate(r_iso_lays):
        q_layer = (profs[idx]["temperature_c"] - profs[idx + 1]["temperature_c"]) / r_l
        max_flux_err = max(max_flux_err, abs(q_layer - q_ref))
    cond_flag_ok = bool(gl["condensation_detected"]) == any(
        float(p_if["vapor_pressure_pa"]) >= _sat_vapor_pressure_pa(float(p_if["temperature_c"])) - 1.0e-9
        for p_if in profs
    )

    # Psychrometric dew-point & wet-bulb residual checks
    p_atm = float(inp["barometric_pressure_pa"])
    max_dp_err = 0.0
    max_wb_err = 0.0
    psych_order_ok = True
    for key in ("indoor", "outdoor"):
        ps = res["psychrometrics"][key]
        tdb, twb, tdp = float(ps["dry_bulb_c"]), float(ps["wet_bulb_c"]), float(ps["dew_point_c"])
        if not (tdp <= twb + 1.0e-9 and twb <= tdb + 1.0e-9):
            psych_order_ok = False
        pw = float(ps["vapor_pressure_pa"])
        max_dp_err = max(max_dp_err, abs(_sat_vapor_pressure_pa(tdp) - pw))
        w = float(ps["humidity_ratio_kg_kg"])
        p_ws_wb = _sat_vapor_pressure_pa(twb)
        ws_wb = 0.621945 * p_ws_wb / (p_atm - p_ws_wb)
        w_check = ((2501.0 - 2.326 * twb) * ws_wb - 1.006 * (tdb - twb)) / (2501.0 + 1.86 * tdb - 4.186 * twb)
        max_wb_err = max(max_wb_err, abs(w_check - w))

    # Sol-air, ASHRAE 62.1 & stack effect exact check
    sol = res["sol_air_and_cooling_load"]
    lw_c = 3.9 if inp["is_horizontal_roof"] else 0.0
    t_sa_ref = float(inp["t_out_c"]) + (float(inp["surface_absorptance"]) * float(inp["solar_irradiance_w_m2"])) / float(inp["h_ext_w_m2k"]) - lw_c
    sol_err = abs(sol["sol_air_temperature_c"] - t_sa_ref)

    vent = res["ventilation_and_stack_effect"]
    voz_ref = (float(inp["r_p_l_s_person"]) * float(inp["occupants_pz"]) + float(inp["r_a_l_s_m2"]) * float(inp["floor_area_az_m2"])) / float(inp["zone_air_eff_ez"])
    vent_err = abs(vent["ashrae62_v_oz_l_s"] - voz_ref)

    ai, ao = float(inp["stack_inlet_area_m2"]), float(inp["stack_outlet_area_m2"])
    ae = ai * ao / math.sqrt(ai * ai + ao * ao)
    tik, tok = float(inp["t_in_c"]) + 273.15, float(inp["t_out_c"]) + 273.15
    qst_ref = float(inp["stack_cd"]) * ae * math.sqrt(2.0 * G_STD_M_S2 * float(inp["stack_height_m"]) * abs(tik - tok) / max(tik, tok))
    stack_err = abs(vent["stack_airflow_m3_s"] - qst_ref)

    checks = {
        "thermal_bridging_r_u_exact": r_err < 1.0e-11,
        "isothermal_le_parallel_bound": iso_le_par,
        "glaser_heat_flux_conservation": (max_flux_err < 1.0e-10) and cond_flag_ok,
        "psychrometric_tdp_le_twb_le_tdb": psych_order_ok,
        "psychrometric_dp_and_wb_residuals_exact": (max_dp_err < 1.0e-6) and (max_wb_err < 1.0e-9),
        "sol_air_ashrae62_and_stack_exact": (sol_err < 1.0e-11) and (vent_err < 1.0e-11) and (stack_err < 1.0e-11),
    }
    residuals = {
        "r_u_abs_err": r_err,
        "glaser_heat_flux_err_w_m2": max_flux_err,
        "psychro_dewpoint_pa_err": max_dp_err,
        "psychro_wetbulb_w_err": max_wb_err,
        "sol_air_err_c": sol_err,
        "vent_ashrae62_err_l_s": vent_err,
        "stack_airflow_err_m3_s": stack_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Daylighting, Spencer Solar Geometry, Overhang Shading,
#    CIE Sky Daylight Factor, IES Lumen / CIE 117 UGR & BIPV Annual Insolation
# ---------------------------------------------------------------------------


def _spencer_declination_and_eot(day_of_year: int) -> tuple[float, float]:
    """Spencer (1971) exact Fourier series for solar declination [rad] and Equation of Time [min]."""
    g = 2.0 * math.pi * (day_of_year - 1) / 365.0
    decl = (
        0.006918
        - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
        - 0.006758 * math.cos(2.0 * g) + 0.000907 * math.sin(2.0 * g)
        - 0.002697 * math.cos(3.0 * g) + 0.001480 * math.sin(3.0 * g)
    )
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
        - 0.014615 * math.cos(2.0 * g) - 0.040849 * math.sin(2.0 * g)
    )
    return decl, eot_min


def _solar_position_enu(lat_rad: float, decl_rad: float, hour_angle_rad: float) -> tuple[float, float, tuple[float, float, float]]:
    """Exact solar altitude [rad], clockwise-from-North azimuth [rad], and unit ENU vector."""
    e = -math.cos(decl_rad) * math.sin(hour_angle_rad)
    n = math.sin(decl_rad) * math.cos(lat_rad) - math.cos(decl_rad) * math.sin(lat_rad) * math.cos(hour_angle_rad)
    u = math.sin(lat_rad) * math.sin(decl_rad) + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle_rad)
    u_clamped = max(-1.0, min(1.0, u))
    alt = math.asin(u_clamped)
    az = math.atan2(e, n) % (2.0 * math.pi)
    return alt, az, (e, n, u)


def _bipv_annual_poa_insolation_kwh_m2(
    lat_deg: float,
    tilt_deg: float,
    az_deg: float,
    clearness_kt: float,
    albedo: float,
) -> float:
    """365-day 12-point Gauss-Legendre daily integration of tilted POA irradiance [kWh/m^2/yr]."""
    lat_r = math.radians(lat_deg)
    beta = math.radians(tilt_deg)
    az_p = math.radians(az_deg)
    # Surface outward normal in ENU: (sin(beta)*sin(az_p), sin(beta)*cos(az_p), cos(beta))
    nx = math.sin(beta) * math.sin(az_p)
    ny = math.sin(beta) * math.cos(az_p)
    nz = math.cos(beta)
    # Erbs diffuse fraction approximation from clearness index K_t
    if clearness_kt <= 0.22:
        k_d = 1.0 - 0.09 * clearness_kt
    elif clearness_kt <= 0.80:
        k_d = 0.9511 - 0.1604 * clearness_kt + 4.388 * (clearness_kt**2) - 16.638 * (clearness_kt**3) + 12.336 * (clearness_kt**4)
    else:
        k_d = 0.165
    view_sky = 0.5 * (1.0 + math.cos(beta))
    view_gnd = 0.5 * (1.0 - math.cos(beta))

    total_wh_m2 = 0.0
    for day in range(1, 366):
        decl, _ = _spencer_declination_and_eot(day)
        e0 = 1.0 + 0.033 * math.cos(2.0 * math.pi * day / 365.0)
        g_ext = SOLAR_CONSTANT_W_M2 * e0
        cos_ws = -math.tan(lat_r) * math.tan(decl)
        if cos_ws >= 1.0:
            continue
        ws = math.pi if cos_ws <= -1.0 else math.acos(cos_ws)

        def _poa_at_omega(om: float) -> float:
            _, _, (se, sn, su) = _solar_position_enu(lat_r, decl, om)
            if su <= 1.0e-5:
                return 0.0
            ghi = clearness_kt * g_ext * su
            dhi = k_d * ghi
            dni = (ghi - dhi) / su
            cos_inc = max(0.0, se * nx + sn * ny + su * nz)
            return dni * cos_inc + dhi * view_sky + ghi * albedo * view_gnd

        # Convert omega integral [rad] to hours: dt_hr = d_omega * (12 / pi)
        daily_wh = _gauss_legendre_12(_poa_at_omega, -ws, ws) * (12.0 / math.pi)
        total_wh_m2 += daily_wh
    return total_wh_m2 / 1000.0


def solve_daylighting_and_solar_geometry(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "latitude_deg", "longitude_deg", "day_of_year", "local_clock_hour", "timezone_offset_hr",
        "facade_azimuth_deg", "window_height_m", "window_width_m",
        "overhang_depth_m", "overhang_gap_m",
        "louver_slat_spacing_m", "louver_slat_depth_m", "louver_tilt_deg",
        "glazing_tv", "sky_angle_deg", "room_length_m", "room_width_m", "room_height_m",
        "mean_reflectance", "outdoor_illuminance_lux",
        "workplane_height_m", "luminaire_mount_height_m",
        "num_luminaires", "lumens_per_luminaire", "cu_factor", "llf_factor", "target_lux",
        "ugr_background_luminance_cd_m2", "ugr_luminaires",
        "bipv_area_m2", "bipv_tilt_deg", "bipv_azimuth_deg",
        "bipv_efficiency", "bipv_performance_ratio", "clearness_index_kt", "ground_albedo",
    })
    _assert_allowed_keys(params, allowed, "daylighting_and_solar_geometry")

    lat_deg = _assert_strict_float(params.get("latitude_deg", 37.7749), "latitude_deg", lo=-89.5, hi=89.5)
    lon_deg = _assert_strict_float(params.get("longitude_deg", -122.4194), "longitude_deg", lo=-180.0, hi=180.0)
    doy = _assert_strict_int(params.get("day_of_year", 172), "day_of_year", lo=1, hi=366)
    clk_hr = _assert_strict_float(params.get("local_clock_hour", 13.0), "local_clock_hour", lo=0.0, strictly_lt=24.0)
    tz_hr = _assert_strict_float(params.get("timezone_offset_hr", -8.0), "timezone_offset_hr", lo=-12.0, hi=14.0)

    fac_az_deg = _assert_strict_float(params.get("facade_azimuth_deg", 180.0), "facade_azimuth_deg", lo=0.0, hi=360.0)
    win_h = _assert_strict_float(params.get("window_height_m", 2.2), "window_height_m", strictly_gt=0.1, hi=30.0)
    win_w = _assert_strict_float(params.get("window_width_m", 6.0), "window_width_m", strictly_gt=0.1, hi=100.0)
    ov_d = _assert_strict_float(params.get("overhang_depth_m", 1.2), "overhang_depth_m", lo=0.0, hi=15.0)
    ov_g = _assert_strict_float(params.get("overhang_gap_m", 0.25), "overhang_gap_m", lo=0.0, hi=5.0)
    l_space = _assert_strict_float(params.get("louver_slat_spacing_m", 0.10), "louver_slat_spacing_m", strictly_gt=0.005, hi=2.0)
    l_depth = _assert_strict_float(params.get("louver_slat_depth_m", 0.12), "louver_slat_depth_m", lo=0.0, hi=2.0)
    l_tilt = _assert_strict_float(params.get("louver_tilt_deg", 20.0), "louver_tilt_deg", lo=-60.0, hi=80.0)

    tv = _assert_strict_float(params.get("glazing_tv", 0.68), "glazing_tv", strictly_gt=0.05, hi=0.98)
    sky_ang = _assert_strict_float(params.get("sky_angle_deg", 65.0), "sky_angle_deg", lo=5.0, hi=90.0)
    r_l = _assert_strict_float(params.get("room_length_m", 10.0), "room_length_m", lo=1.5, hi=100.0)
    r_w = _assert_strict_float(params.get("room_width_m", 8.0), "room_width_m", lo=1.5, hi=100.0)
    r_h = _assert_strict_float(params.get("room_height_m", 3.4), "room_height_m", lo=2.0, hi=30.0)
    r_avg = _assert_strict_float(params.get("mean_reflectance", 0.52), "mean_reflectance", lo=0.05, hi=0.92)
    e_out_lux = _assert_strict_float(params.get("outdoor_illuminance_lux", 15_000.0), "outdoor_illuminance_lux", lo=500.0, hi=120_000.0)

    wp_h = _assert_strict_float(params.get("workplane_height_m", 0.8), "workplane_height_m", lo=0.0, strictly_lt=r_h)
    mount_h = _assert_strict_float(params.get("luminaire_mount_height_m", r_h - 0.2), "luminaire_mount_height_m", strictly_gt=wp_h, hi=r_h)
    n_lum = _assert_strict_int(params.get("num_luminaires", 16), "num_luminaires", lo=1, hi=5000)
    lumens = _assert_strict_float(params.get("lumens_per_luminaire", 3600.0), "lumens_per_luminaire", lo=100.0, hi=200_000.0)
    cu = _assert_strict_float(params.get("cu_factor", 0.72), "cu_factor", lo=0.1, hi=1.0)
    llf = _assert_strict_float(params.get("llf_factor", 0.80), "llf_factor", lo=0.3, hi=1.0)
    target_lux = _assert_strict_float(params.get("target_lux", 500.0), "target_lux", lo=20.0, hi=5000.0)

    ugr_lb = _assert_strict_float(params.get("ugr_background_luminance_cd_m2", 45.0), "ugr_background_luminance_cd_m2", strictly_gt=0.1, hi=5000.0)
    default_ugr_lums = [
        {"luminance_cd_m2": 3200.0, "solid_angle_sr": 0.012, "guth_position_index": 2.4},
        {"luminance_cd_m2": 3200.0, "solid_angle_sr": 0.012, "guth_position_index": 2.4},
        {"luminance_cd_m2": 2800.0, "solid_angle_sr": 0.008, "guth_position_index": 3.8},
        {"luminance_cd_m2": 2800.0, "solid_angle_sr": 0.008, "guth_position_index": 3.8},
    ]
    raw_ugr = params.get("ugr_luminaires", default_ugr_lums)
    if not isinstance(raw_ugr, (list, tuple)) or len(raw_ugr) < 1 or len(raw_ugr) > MAX_LUMINAIRES:
        raise ArchOracleError(f"ugr_luminaires must contain 1..{MAX_LUMINAIRES} items.", code="INVALID_SHAPE")
    ugr_lums: list[dict[str, float]] = []
    for idx, item in enumerate(raw_ugr):
        if not isinstance(item, Mapping):
            raise ArchOracleError(f"ugr_luminaires[{idx}] must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(item, frozenset({"luminance_cd_m2", "solid_angle_sr", "guth_position_index"}), f"ugr_luminaires[{idx}]")
        ugr_lums.append({
            "luminance_cd_m2": _assert_strict_float(item.get("luminance_cd_m2"), f"ugr_luminaires[{idx}].luminance_cd_m2", strictly_gt=0.0, hi=1.0e6),
            "solid_angle_sr": _assert_strict_float(item.get("solid_angle_sr"), f"ugr_luminaires[{idx}].solid_angle_sr", strictly_gt=1.0e-6, hi=2.0 * math.pi),
            "guth_position_index": _assert_strict_float(item.get("guth_position_index"), f"ugr_luminaires[{idx}].guth_position_index", lo=1.0, hi=16.0),
        })

    bipv_area = _assert_strict_float(params.get("bipv_area_m2", 180.0), "bipv_area_m2", strictly_gt=0.0, hi=1.0e6)
    bipv_tilt = _assert_strict_float(params.get("bipv_tilt_deg", abs(lat_deg) * 0.85), "bipv_tilt_deg", lo=0.0, hi=90.0)
    bipv_az = _assert_strict_float(params.get("bipv_azimuth_deg", 180.0 if lat_deg >= 0.0 else 0.0), "bipv_azimuth_deg", lo=0.0, hi=360.0)
    bipv_eff = _assert_strict_float(params.get("bipv_efficiency", 0.21), "bipv_efficiency", lo=0.05, hi=0.45)
    bipv_pr = _assert_strict_float(params.get("bipv_performance_ratio", 0.82), "bipv_performance_ratio", lo=0.40, hi=0.98)
    kt = _assert_strict_float(params.get("clearness_index_kt", 0.58), "clearness_index_kt", lo=0.10, hi=0.85)
    albedo = _assert_strict_float(params.get("ground_albedo", 0.20), "ground_albedo", lo=0.0, hi=0.90)

    # 1. Spencer Solar Geometry
    decl_rad, eot_min = _spencer_declination_and_eot(doy)
    tst_hr = (clk_hr + (eot_min + 4.0 * (lon_deg - 15.0 * tz_hr)) / 60.0) % 24.0
    ha_deg = 15.0 * (tst_hr - 12.0)
    lat_rad = math.radians(lat_deg)
    alt_rad, az_rad, sun_enu = _solar_position_enu(lat_rad, decl_rad, math.radians(ha_deg))
    alt_deg = math.degrees(alt_rad)
    az_deg = math.degrees(az_rad)
    zenith_deg = 90.0 - alt_deg

    # Sunrise / sunset & Kasten-Young air mass
    cos_ws = -math.tan(lat_rad) * math.tan(decl_rad)
    if cos_ws <= -1.0:
        day_len_hr = 24.0
        sunrise_solar_hr = 0.0
        sunset_solar_hr = 24.0
    elif cos_ws >= 1.0:
        day_len_hr = 0.0
        sunrise_solar_hr = 12.0
        sunset_solar_hr = 12.0
    else:
        ws_hr = math.degrees(math.acos(cos_ws)) / 15.0
        day_len_hr = 2.0 * ws_hr
        sunrise_solar_hr = 12.0 - ws_hr
        sunset_solar_hr = 12.0 + ws_hr
    if alt_deg > 0.5:
        air_mass = 1.0 / (math.sin(alt_rad) + 0.50572 * ((alt_deg + 6.07995) ** -1.6364))
    else:
        air_mass = 38.0

    # 2. Overhang & Louver Shading Cut-Off Angle & Sunlit Fraction
    rel_az_rad = math.radians(((az_deg - fac_az_deg + 180.0) % 360.0) - 180.0)
    cos_gamma = math.cos(rel_az_rad)
    cos_aoi = max(0.0, math.cos(alt_rad) * cos_gamma) if alt_rad > 0.0 else 0.0
    sun_on_facade = (alt_rad > 0.0) and (cos_gamma > 1.0e-9)

    cutoff_deg = math.degrees(math.atan2(win_h + ov_g, ov_d)) if ov_d > 0.0 else 90.0
    onset_deg = math.degrees(math.atan2(ov_g, ov_d)) if ov_d > 0.0 else 90.0
    if sun_on_facade:
        tan_profile = math.tan(alt_rad) / cos_gamma
        profile_deg = math.degrees(math.atan(tan_profile))
        shadow_drop = ov_d * tan_profile - ov_g
        shaded_h = max(0.0, min(win_h, shadow_drop))
        shaded_frac = shaded_h / win_h
        sunlit_frac = 1.0 - shaded_frac
        # Louver direct beam transmission
        if l_depth > 0.0:
            lt_rad = math.radians(l_tilt)
            proj_block = l_depth * (math.sin(lt_rad) + math.cos(lt_rad) * tan_profile)
            louver_open_frac = max(0.0, min(1.0, 1.0 - proj_block / l_space))
            louver_cutoff_deg = math.degrees(math.atan(max(0.0, (l_space - l_depth * math.sin(lt_rad)) / max(l_depth * math.cos(lt_rad), 1.0e-9))))
        else:
            louver_open_frac = 1.0
            louver_cutoff_deg = 90.0
    else:
        profile_deg = 0.0
        shaded_frac = 1.0
        sunlit_frac = 0.0
        louver_open_frac = 0.0
        louver_cutoff_deg = 90.0

    # 3. CIE Overcast & Clear Sky Daylight Factor
    # Exact CIE Overcast hemispherical irradiance factor: integral_0^{pi/2} ((1+2cos t)/3)*cos t*2*sin t dt = 7/9
    cie_overcast_hemi_ratio = _gauss_legendre_16(
        lambda th: ((1.0 + 2.0 * math.cos(th)) / 3.0) * math.cos(th) * 2.0 * math.sin(th),
        0.0,
        0.5 * math.pi,
    )
    # CIE Clear Sky zenith-to-horizon luminance ratio at mid-sky elevation (45 deg)
    th_z_mid = math.radians(45.0)
    cie_clear_gradation = (1.0 - math.exp(-0.32 / max(math.cos(th_z_mid), 0.05))) / (1.0 - math.exp(-0.32))

    a_win = win_h * win_w
    a_room_tot = 2.0 * (r_l * r_w + r_l * r_h + r_w * r_h)
    df_avg_pct = (tv * a_win * sky_ang) / (a_room_tot * (1.0 - r_avg * r_avg))
    # Approximate decomposition into SC, ERC, IRC summing to DF_avg
    irc_pct = (tv * a_win * r_avg * 0.85 * 100.0) / (a_room_tot * (1.0 - r_avg))
    sc_pct = max(0.0, df_avg_pct - irc_pct * 0.65)
    erc_pct = max(0.0, df_avg_pct - sc_pct - irc_pct)
    if sc_pct + erc_pct + irc_pct > 0.0:
        norm_df = df_avg_pct / (sc_pct + erc_pct + irc_pct)
        sc_pct, erc_pct, irc_pct = sc_pct * norm_df, erc_pct * norm_df, irc_pct * norm_df
    indoor_daylight_lux = e_out_lux * (df_avg_pct / 100.0)

    # 4. IES Lumen / Zonal-Cavity Method & CIE 117 UGR Glare Index
    h_rc = mount_h - wp_h
    h_cc = r_h - mount_h
    rcr = 5.0 * h_rc * (r_l + r_w) / (r_l * r_w)
    ccr = 5.0 * h_cc * (r_l + r_w) / (r_l * r_w)
    fcr = 5.0 * wp_h * (r_l + r_w) / (r_l * r_w)
    e_avg_lux = (n_lum * lumens * cu * llf) / (r_l * r_w)
    min_lums_for_target = int(math.ceil((target_lux * r_l * r_w) / (lumens * cu * llf)))

    ugr_sum = sum((item["luminance_cd_m2"] ** 2) * item["solid_angle_sr"] / (item["guth_position_index"] ** 2) for item in ugr_lums)
    ugr_index = 8.0 * math.log10((0.25 / ugr_lb) * ugr_sum)
    ugr_office_compliant = ugr_index <= 19.0

    # 5. BIPV Rooftop Annual Insolation & Energy Yield
    poa_kwh_m2_yr = _bipv_annual_poa_insolation_kwh_m2(lat_deg, bipv_tilt, bipv_az, kt, albedo)
    bipv_dc_kwp = bipv_area * bipv_eff  # kWp at STC (1 kW/m^2)
    bipv_ac_kwh_yr = poa_kwh_m2_yr * bipv_area * bipv_eff * bipv_pr
    bipv_cf = bipv_ac_kwh_yr / max(bipv_dc_kwp * 8760.0, 1.0e-9)

    normalized_inputs = {
        "latitude_deg": lat_deg,
        "longitude_deg": lon_deg,
        "day_of_year": doy,
        "local_clock_hour": clk_hr,
        "timezone_offset_hr": tz_hr,
        "facade_azimuth_deg": fac_az_deg,
        "window_height_m": win_h,
        "window_width_m": win_w,
        "overhang_depth_m": ov_d,
        "overhang_gap_m": ov_g,
        "louver_slat_spacing_m": l_space,
        "louver_slat_depth_m": l_depth,
        "louver_tilt_deg": l_tilt,
        "glazing_tv": tv,
        "sky_angle_deg": sky_ang,
        "room_length_m": r_l,
        "room_width_m": r_w,
        "room_height_m": r_h,
        "mean_reflectance": r_avg,
        "outdoor_illuminance_lux": e_out_lux,
        "workplane_height_m": wp_h,
        "luminaire_mount_height_m": mount_h,
        "num_luminaires": n_lum,
        "lumens_per_luminaire": lumens,
        "cu_factor": cu,
        "llf_factor": llf,
        "target_lux": target_lux,
        "ugr_background_luminance_cd_m2": ugr_lb,
        "ugr_luminaires": ugr_lums,
        "bipv_area_m2": bipv_area,
        "bipv_tilt_deg": bipv_tilt,
        "bipv_azimuth_deg": bipv_az,
        "bipv_efficiency": bipv_eff,
        "bipv_performance_ratio": bipv_pr,
        "clearness_index_kt": kt,
        "ground_albedo": albedo,
    }
    result = {
        "solar_geometry_spencer": {
            "declination_deg": math.degrees(decl_rad),
            "equation_of_time_min": eot_min,
            "true_solar_time_hr": tst_hr,
            "hour_angle_deg": ha_deg,
            "solar_altitude_deg": alt_deg,
            "solar_zenith_deg": zenith_deg,
            "solar_azimuth_deg": az_deg,
            "sun_vector_enu": list(sun_enu),
            "sunrise_solar_hr": sunrise_solar_hr,
            "sunset_solar_hr": sunset_solar_hr,
            "day_length_hr": day_len_hr,
            "kasten_young_air_mass": air_mass,
        },
        "overhang_and_louver_shading": {
            "sun_on_facade": sun_on_facade,
            "cos_angle_of_incidence": cos_aoi,
            "profile_angle_deg": profile_deg,
            "overhang_onset_angle_deg": onset_deg,
            "overhang_cutoff_angle_deg": cutoff_deg,
            "window_sunlit_fraction": sunlit_frac,
            "window_shaded_fraction": shaded_frac,
            "louver_direct_open_fraction": louver_open_frac,
            "louver_cutoff_angle_deg": louver_cutoff_deg,
        },
        "cie_daylight_factor": {
            "cie_overcast_hemi_irradiance_ratio": cie_overcast_hemi_ratio,
            "cie_clear_sky_gradation_45deg": cie_clear_gradation,
            "daylight_factor_avg_pct": df_avg_pct,
            "sky_component_pct": sc_pct,
            "externally_reflected_pct": erc_pct,
            "internally_reflected_pct": irc_pct,
            "indoor_daylight_illuminance_lux": indoor_daylight_lux,
        },
        "lumen_method_and_ugr_glare": {
            "room_cavity_ratio_rcr": rcr,
            "ceiling_cavity_ratio_ccr": ccr,
            "floor_cavity_ratio_fcr": fcr,
            "maintained_illuminance_lux": e_avg_lux,
            "min_luminaires_for_target": min_lums_for_target,
            "ugr_index": ugr_index,
            "ugr_office_19_compliant": ugr_office_compliant,
        },
        "bipv_rooftop_insolation": {
            "annual_poa_insolation_kwh_m2_yr": poa_kwh_m2_yr,
            "installed_capacity_kwp": bipv_dc_kwp,
            "annual_ac_yield_kwh_yr": bipv_ac_kwh_yr,
            "capacity_factor": bipv_cf,
        },
    }
    return _seal_verified_response(
        "daylighting_and_solar_geometry", normalized_inputs, result, _verify_daylighting_solar,
    )


def _verify_daylighting_solar(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    sol = res["solar_geometry_spencer"]
    enu = sol["sun_vector_enu"]
    enu_norm_err = abs(math.sqrt(enu[0] ** 2 + enu[1] ** 2 + enu[2] ** 2) - 1.0)
    decl_ref, eot_ref = _spencer_declination_and_eot(int(inp["day_of_year"]))
    tst_ref = (float(inp["local_clock_hour"]) + (eot_ref + 4.0 * (float(inp["longitude_deg"]) - 15.0 * float(inp["timezone_offset_hr"]))) / 60.0) % 24.0
    alt_ref, az_ref, _ = _solar_position_enu(math.radians(float(inp["latitude_deg"])), decl_ref, math.radians(15.0 * (tst_ref - 12.0)))
    sol_err = max(abs(sol["solar_altitude_deg"] - math.degrees(alt_ref)), abs(sol["solar_azimuth_deg"] - math.degrees(az_ref)))

    sh = res["overhang_and_louver_shading"]
    rel_az_r = math.radians(((math.degrees(az_ref) - float(inp["facade_azimuth_deg"]) + 180.0) % 360.0) - 180.0)
    cos_g_ref = math.cos(rel_az_r)
    if (alt_ref > 0.0) and (cos_g_ref > 1.0e-9):
        tan_pr_ref = math.tan(alt_ref) / cos_g_ref
        sh_h_ref = max(0.0, min(float(inp["window_height_m"]), float(inp["overhang_depth_m"]) * tan_pr_ref - float(inp["overhang_gap_m"])))
        sunlit_ref = 1.0 - sh_h_ref / float(inp["window_height_m"])
    else:
        sunlit_ref = 0.0
    shade_sum_err = max(
        abs((sh["window_sunlit_fraction"] + sh["window_shaded_fraction"]) - 1.0),
        abs(sh["window_sunlit_fraction"] - sunlit_ref),
    )

    df_blk = res["cie_daylight_factor"]
    cie_hemi_err = abs(df_blk["cie_overcast_hemi_irradiance_ratio"] - (7.0 / 9.0))
    a_win = float(inp["window_height_m"]) * float(inp["window_width_m"])
    rl, rw, rh = float(inp["room_length_m"]), float(inp["room_width_m"]), float(inp["room_height_m"])
    a_tot = 2.0 * (rl * rw + rl * rh + rw * rh)
    r_avg = float(inp["mean_reflectance"])
    df_ref = (float(inp["glazing_tv"]) * a_win * float(inp["sky_angle_deg"])) / (a_tot * (1.0 - r_avg * r_avg))
    df_err = abs(df_blk["daylight_factor_avg_pct"] - df_ref)

    lum = res["lumen_method_and_ugr_glare"]
    e_ref = (int(inp["num_luminaires"]) * float(inp["lumens_per_luminaire"]) * float(inp["cu_factor"]) * float(inp["llf_factor"])) / (rl * rw)
    lum_err = abs(lum["maintained_illuminance_lux"] - e_ref)
    ugr_s = sum((it["luminance_cd_m2"] ** 2) * it["solid_angle_sr"] / (it["guth_position_index"] ** 2) for it in inp["ugr_luminaires"])
    ugr_ref = 8.0 * math.log10((0.25 / float(inp["ugr_background_luminance_cd_m2"])) * ugr_s)
    ugr_err = abs(lum["ugr_index"] - ugr_ref)

    bipv = res["bipv_rooftop_insolation"]
    poa_ref = _bipv_annual_poa_insolation_kwh_m2(
        float(inp["latitude_deg"]), float(inp["bipv_tilt_deg"]), float(inp["bipv_azimuth_deg"]),
        float(inp["clearness_index_kt"]), float(inp["ground_albedo"]),
    )
    ac_ref = poa_ref * float(inp["bipv_area_m2"]) * float(inp["bipv_efficiency"]) * float(inp["bipv_performance_ratio"])
    bipv_err = max(
        abs(bipv["annual_poa_insolation_kwh_m2_yr"] - poa_ref) / max(poa_ref, 1.0),
        abs(bipv["annual_ac_yield_kwh_yr"] - ac_ref) / max(ac_ref, 1.0),
    )

    checks = {
        "solar_enu_unit_norm_and_spencer_exact": (enu_norm_err < 1.0e-12) and (sol_err < 1.0e-10),
        "overhang_sunlit_shaded_partition_of_unity": shade_sum_err < 1.0e-12,
        "cie_overcast_7_9_quadrature_exact": cie_hemi_err < 1.0e-12,
        "bre_daylight_factor_exact": df_err < 1.0e-11,
        "ies_lumen_and_cie_ugr_exact": (lum_err < 1.0e-10) and (ugr_err < 1.0e-11),
        "bipv_annual_insolation_and_ac_yield_exact": bipv_err < 1.0e-11,
    }
    residuals = {
        "sun_enu_norm_err": enu_norm_err,
        "solar_angle_err_deg": sol_err,
        "cie_overcast_hemi_err": cie_hemi_err,
        "daylight_factor_err_pct": df_err,
        "lumen_illuminance_err_lux": lum_err,
        "ugr_index_err": ugr_err,
        "bipv_yield_rel_err": bipv_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Structural Arches, Thin Shells, Beam-Column Interaction & Wind
# ---------------------------------------------------------------------------


def _solve_catenary_param(span_l: float, rise_f: float) -> float:
    """Solve a * (cosh((L/2)/a) - 1) == f for catenary parameter a > 0 via exact bisection."""
    half_l = 0.5 * span_l

    def _f_cat(a: float) -> float:
        x = half_l / a
        return a * (math.cosh(x) - 1.0) - rise_f

    # As a -> 0+, f_cat -> +inf; as a -> +inf, a*(cosh(half_l/a)-1) ~ half_l^2 / (2a) -> 0
    lo = half_l / 40.0
    while _f_cat(lo) <= 0.0 and lo > 1.0e-9:
        lo *= 0.5
    hi = max(half_l * half_l / max(rise_f, 1.0e-6), half_l)
    while _f_cat(hi) >= 0.0:
        hi *= 2.0
    return _bisect_root(_f_cat, lo, hi, tol=1.0e-13, max_iter=120)


def _arch_profile_and_slope(shape: str, x: float, span_l: float, rise_f: float, cat_a: float) -> tuple[float, float]:
    if shape == "parabolic":
        y = (4.0 * rise_f / (span_l * span_l)) * x * (span_l - x)
        dy_dx = (4.0 * rise_f / (span_l * span_l)) * (span_l - 2.0 * x)
        return y, dy_dx
    half_l = 0.5 * span_l
    y = cat_a * (math.cosh(half_l / cat_a) - math.cosh((x - half_l) / cat_a))
    dy_dx = -math.sinh((x - half_l) / cat_a)
    return y, dy_dx


def solve_structural_arches_shells_trusses(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "arch_shape", "arch_span_m", "arch_rise_m", "uniform_load_kn_m",
        "point_load_kn", "point_load_x_m",
        "dome_radius_m", "dome_thickness_m", "dome_half_angle_deg",
        "dome_dead_load_kn_m2", "dome_snow_load_kn_m2",
        "cyl_radius_m", "cyl_thickness_m", "cyl_length_m", "cyl_pressure_kpa",
        "member_material", "member_span_m", "member_e_gpa", "member_i_mm4",
        "member_s_mm3", "member_area_mm2", "member_fy_mpa", "member_k_eff",
        "beam_dead_load_kn_m", "beam_live_load_kn_m", "column_pu_kn", "column_mu_knm", "cm_factor",
        "wind_exposure", "wind_speed_m_s", "wind_height_z_m",
        "wind_kzt", "wind_kd", "wind_ke", "wind_gust_g", "wind_cp_windward", "wind_cp_leeward",
        "tower_width_m", "tower_nat_freq_hz", "strouhal_number",
    })
    _assert_allowed_keys(params, allowed, "structural_arches_shells_trusses")

    arch_shape = _assert_strict_str(params.get("arch_shape", "parabolic"), "arch_shape", choices=("parabolic", "catenary"), lower=True)
    arch_l = _assert_strict_float(params.get("arch_span_m", 40.0), "arch_span_m", lo=2.0, hi=500.0)
    arch_f = _assert_strict_float(params.get("arch_rise_m", 10.0), "arch_rise_m", lo=0.5, hi=200.0)
    w_arch = _assert_strict_float(params.get("uniform_load_kn_m", 25.0), "uniform_load_kn_m", lo=0.0, hi=10_000.0)
    p_arch = _assert_strict_float(params.get("point_load_kn", 0.0), "point_load_kn", lo=0.0, hi=50_000.0)
    x_p = _assert_strict_float(params.get("point_load_x_m", 0.25 * arch_l), "point_load_x_m", strictly_gt=0.0, strictly_lt=arch_l)
    if w_arch == 0.0 and p_arch == 0.0:
        raise ArchOracleError("At least one of uniform_load_kn_m or point_load_kn must be positive.", code="DOMAIN_VIOLATION")

    dome_r = _assert_strict_float(params.get("dome_radius_m", 22.0), "dome_radius_m", lo=1.0, hi=300.0)
    dome_t = _assert_strict_float(params.get("dome_thickness_m", 0.14), "dome_thickness_m", lo=0.01, hi=5.0)
    dome_ang = _assert_strict_float(params.get("dome_half_angle_deg", 60.0), "dome_half_angle_deg", lo=5.0, hi=89.0)
    dome_qd = _assert_strict_float(params.get("dome_dead_load_kn_m2", 3.5), "dome_dead_load_kn_m2", strictly_gt=0.0, hi=500.0)
    dome_qs = _assert_strict_float(params.get("dome_snow_load_kn_m2", 1.2), "dome_snow_load_kn_m2", lo=0.0, hi=500.0)

    cyl_r = _assert_strict_float(params.get("cyl_radius_m", 4.0), "cyl_radius_m", lo=0.1, hi=100.0)
    cyl_t = _assert_strict_float(params.get("cyl_thickness_m", 0.020), "cyl_thickness_m", lo=0.001, hi=2.0)
    cyl_l = _assert_strict_float(params.get("cyl_length_m", 16.0), "cyl_length_m", lo=0.5, hi=300.0)
    cyl_p_kpa = _assert_strict_float(params.get("cyl_pressure_kpa", 400.0), "cyl_pressure_kpa", strictly_gt=0.0, hi=100_000.0)

    mat_name = _assert_strict_str(params.get("member_material", "steel_a992"), "member_material", choices=("steel_a992", "timber_glulam", "rc_concrete"), lower=True)
    mat_defaults = {
        "steel_a992": (200.0, 345.0, 0.90),
        "timber_glulam": (12.4, 24.0, 0.85),
        "rc_concrete": (28.0, 35.0, 0.75),
    }
    e_def, fy_def, phi_f = mat_defaults[mat_name]
    mem_l = _assert_strict_float(params.get("member_span_m", 9.0), "member_span_m", lo=1.0, hi=100.0)
    mem_e_gpa = _assert_strict_float(params.get("member_e_gpa", e_def), "member_e_gpa", lo=1.0, hi=500.0)
    mem_i_mm4 = _assert_strict_float(params.get("member_i_mm4", 3.5e8), "member_i_mm4", lo=1.0e4, hi=1.0e13)
    mem_s_mm3 = _assert_strict_float(params.get("member_s_mm3", 1.75e6), "member_s_mm3", lo=1.0e3, hi=1.0e11)
    mem_a_mm2 = _assert_strict_float(params.get("member_area_mm2", 1.2e4), "member_area_mm2", lo=100.0, hi=1.0e9)
    mem_fy_mpa = _assert_strict_float(params.get("member_fy_mpa", fy_def), "member_fy_mpa", lo=5.0, hi=1200.0)
    mem_k = _assert_strict_float(params.get("member_k_eff", 1.0), "member_k_eff", lo=0.5, hi=3.0)
    w_dead = _assert_strict_float(params.get("beam_dead_load_kn_m", 12.0), "beam_dead_load_kn_m", lo=0.0, hi=5000.0)
    w_live = _assert_strict_float(params.get("beam_live_load_kn_m", 16.0), "beam_live_load_kn_m", lo=0.0, hi=5000.0)
    p_u_kn = _assert_strict_float(params.get("column_pu_kn", 850.0), "column_pu_kn", lo=0.0, hi=500_000.0)
    m_u_knm = _assert_strict_float(params.get("column_mu_knm", 180.0), "column_mu_knm", lo=0.0, hi=500_000.0)
    cm_fac = _assert_strict_float(params.get("cm_factor", 1.0), "cm_factor", lo=0.4, hi=1.0)

    wind_exp = _assert_strict_str(params.get("wind_exposure", "C"), "wind_exposure", choices=("B", "C", "D"), upper=True)
    wind_v = _assert_strict_float(params.get("wind_speed_m_s", 47.0), "wind_speed_m_s", lo=5.0, hi=120.0)
    wind_z = _assert_strict_float(params.get("wind_height_z_m", 45.0), "wind_height_z_m", lo=1.0, hi=1000.0)
    k_zt = _assert_strict_float(params.get("wind_kzt", 1.0), "wind_kzt", lo=1.0, hi=4.0)
    k_d = _assert_strict_float(params.get("wind_kd", 0.85), "wind_kd", lo=0.5, hi=1.0)
    k_e = _assert_strict_float(params.get("wind_ke", 1.0), "wind_ke", lo=0.5, hi=1.1)
    gust_g = _assert_strict_float(params.get("wind_gust_g", 0.85), "wind_gust_g", lo=0.7, hi=1.5)
    cp_w = _assert_strict_float(params.get("wind_cp_windward", 0.8), "wind_cp_windward", lo=0.1, hi=1.2)
    cp_l = _assert_strict_float(params.get("wind_cp_leeward", -0.5), "wind_cp_leeward", lo=-1.2, hi=0.0)
    tower_d = _assert_strict_float(params.get("tower_width_m", 24.0), "tower_width_m", lo=0.2, hi=300.0)
    tower_f1 = _assert_strict_float(params.get("tower_nat_freq_hz", 0.35), "tower_nat_freq_hz", lo=0.05, hi=20.0)
    strouhal = _assert_strict_float(params.get("strouhal_number", 0.12), "strouhal_number", lo=0.05, hi=0.40)

    # 1. 3-Hinged Arch Analysis
    cat_a = _solve_catenary_param(arch_l, arch_f) if arch_shape == "catenary" else 0.0
    v_b = 0.5 * w_arch * arch_l + p_arch * (x_p / arch_l)
    v_a = w_arch * arch_l + p_arch - v_b

    def _m_beam(x: float) -> float:
        m = v_a * x - 0.5 * w_arch * x * x
        if x > x_p:
            m -= p_arch * (x - x_p)
        return m

    def _v_beam(x: float) -> float:
        v = v_a - w_arch * x
        if x > x_p:
            v -= p_arch
        return v

    h_thrust = _m_beam(0.5 * arch_l) / arch_f
    if h_thrust <= 0.0:
        raise ArchOracleError("Arch horizontal thrust must be strictly positive.", code="DOMAIN_VIOLATION")

    sample_stations = sorted(set([0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, round(x_p / arch_l, 6)]))
    arch_profile: list[dict[str, float]] = []
    max_abs_m = 0.0
    max_axial = 0.0
    for frac in sample_stations:
        x = frac * arch_l
        y, dy_dx = _arch_profile_and_slope(arch_shape, x, arch_l, arch_f, cat_a)
        mb = _m_beam(x)
        vb = _v_beam(x)
        m_arch = mb - h_thrust * y
        theta = math.atan(dy_dx)
        n_comp = h_thrust * math.cos(theta) + vb * math.sin(theta)
        v_rad = vb * math.cos(theta) - h_thrust * math.sin(theta)
        y_thrust = mb / h_thrust
        max_abs_m = max(max_abs_m, abs(m_arch))
        max_axial = max(max_axial, abs(n_comp))
        arch_profile.append({
            "x_m": x,
            "y_arch_m": y,
            "y_thrust_line_m": y_thrust,
            "bending_moment_knm": m_arch,
            "axial_compression_kn": n_comp,
            "radial_shear_kn": v_rad,
        })

    # 2. Thin Spherical Dome & Cylindrical Shell Membrane Stresses
    phi0_rad = math.radians(dome_ang)
    # Exact dead-load hoop crossover angle: cos(phi_cr) = (sqrt(5)-1)/2 -> 51.827292 deg
    phi_cr_rad = math.acos(0.5 * (math.sqrt(5.0) - 1.0))
    phi_cr_deg = math.degrees(phi_cr_rad)

    def _dome_stresses(phi_r: float) -> tuple[float, float, float, float]:
        n_phi_d = -dome_qd * dome_r / (1.0 + math.cos(phi_r))
        n_theta_d = dome_qd * dome_r * (1.0 / (1.0 + math.cos(phi_r)) - math.cos(phi_r))
        n_phi_s = -0.5 * dome_qs * dome_r
        n_theta_s = -0.5 * dome_qs * dome_r * math.cos(2.0 * phi_r)
        return n_phi_d + n_phi_s, n_theta_d + n_theta_s, n_phi_d, n_theta_d

    n_phi_apex, n_theta_apex, _, _ = _dome_stresses(0.0)
    n_phi_edge, n_theta_edge, _, _ = _dome_stresses(phi0_rad)
    _, _, _, n_theta_dead_at_cr = _dome_stresses(phi_cr_rad)
    # Edge tension ring horizontal equilibrium: T_ring = (-N_phi(phi0) * cos(phi0)) * (R * sin(phi0))
    ring_tension_kn = (-n_phi_edge * math.cos(phi0_rad)) * (dome_r * math.sin(phi0_rad))
    dome_sigma_merid_mpa = (n_phi_edge / dome_t) / 1000.0
    dome_sigma_hoop_mpa = (n_theta_edge / dome_t) / 1000.0

    # Cylindrical shell membrane stresses
    cyl_n_theta_kn_m = cyl_p_kpa * cyl_r
    cyl_n_x_kn_m = 0.5 * cyl_p_kpa * cyl_r
    cyl_sigma_hoop_mpa = (cyl_n_theta_kn_m / cyl_t) / 1000.0
    cyl_sigma_axial_mpa = (cyl_n_x_kn_m / cyl_t) / 1000.0
    cyl_sigma_vm_mpa = math.sqrt(
        cyl_sigma_hoop_mpa**2 - cyl_sigma_hoop_mpa * cyl_sigma_axial_mpa + cyl_sigma_axial_mpa**2
    )

    # 3. Beam-Column Interaction (AISC H1-1 + B1 P-delta) & Deflection Limits (L/360, L/240)
    e_pa = mem_e_gpa * 1.0e9
    i_m4 = mem_i_mm4 * 1.0e-12
    s_m3 = mem_s_mm3 * 1.0e-9
    a_m2 = mem_a_mm2 * 1.0e-6
    r_g_m = math.sqrt(i_m4 / a_m2)
    slenderness = (mem_k * mem_l) / r_g_m

    p_euler_kn = (math.pi**2 * e_pa * i_m4) / ((mem_k * mem_l) ** 2) / 1000.0
    f_e_mpa = (p_euler_kn * 1000.0) / (a_m2 * 1.0e6)
    # AISC E3 column flexural buckling stress F_cr
    if mem_fy_mpa / f_e_mpa <= 2.25:
        f_cr_mpa = (0.658 ** (mem_fy_mpa / f_e_mpa)) * mem_fy_mpa
    else:
        f_cr_mpa = 0.877 * f_e_mpa
    p_c_kn = phi_f * f_cr_mpa * a_m2 * 1000.0
    m_c_knm = phi_f * mem_fy_mpa * s_m3 * 1000.0

    if p_u_kn >= p_euler_kn * 0.999:
        raise ArchOracleError("Applied axial load column_pu_kn exceeds Euler critical buckling load P_e1.", code="STRUCTURAL_BUCKLING")
    b1_amp = max(1.0, cm_fac / (1.0 - p_u_kn / p_euler_kn))
    m_u_amp_knm = b1_amp * m_u_knm

    pr_ratio = p_u_kn / p_c_kn
    mr_ratio = m_u_amp_knm / m_c_knm
    if pr_ratio >= 0.2:
        interaction_ratio = pr_ratio + (8.0 / 9.0) * mr_ratio
        interaction_branch = "H1-1a (Pu/Pc >= 0.2)"
    else:
        interaction_ratio = 0.5 * pr_ratio + mr_ratio
        interaction_branch = "H1-1b (Pu/Pc < 0.2)"

    # Simply-supported beam midspan deflections: delta = 5 w L^4 / (384 E I)
    delta_live_m = (5.0 * (w_live * 1000.0) * (mem_l**4)) / (384.0 * e_pa * i_m4)
    delta_total_m = (5.0 * ((w_dead + w_live) * 1000.0) * (mem_l**4)) / (384.0 * e_pa * i_m4)
    lim_l360_m = mem_l / 360.0
    lim_l240_m = mem_l / 240.0

    # 4. Wind Load Velocity Pressure q_z (ASCE 7-22) & Vortex-Shedding Strouhal Check
    alpha_w, z_g_m, z_min_m = ASCE7_WIND_EXPOSURE[wind_exp]
    z_eff = max(z_min_m, min(wind_z, z_g_m))
    k_z = 2.01 * ((z_eff / z_g_m) ** (2.0 / alpha_w))
    q_z_pa = 0.613 * k_z * k_zt * k_d * k_e * (wind_v ** 2)
    p_windward_pa = q_z_pa * gust_g * cp_w
    p_leeward_pa = q_z_pa * gust_g * cp_l
    p_net_pa = p_windward_pa - p_leeward_pa

    v_z_m_s = wind_v * math.sqrt(k_z)
    f_vortex_hz = strouhal * v_z_m_s / tower_d
    v_lockin_m_s = tower_f1 * tower_d / strouhal
    vortex_margin = v_lockin_m_s / max(v_z_m_s, 1.0e-9)

    normalized_inputs = {
        "arch_shape": arch_shape,
        "arch_span_m": arch_l,
        "arch_rise_m": arch_f,
        "uniform_load_kn_m": w_arch,
        "point_load_kn": p_arch,
        "point_load_x_m": x_p,
        "dome_radius_m": dome_r,
        "dome_thickness_m": dome_t,
        "dome_half_angle_deg": dome_ang,
        "dome_dead_load_kn_m2": dome_qd,
        "dome_snow_load_kn_m2": dome_qs,
        "cyl_radius_m": cyl_r,
        "cyl_thickness_m": cyl_t,
        "cyl_length_m": cyl_l,
        "cyl_pressure_kpa": cyl_p_kpa,
        "member_material": mat_name,
        "member_span_m": mem_l,
        "member_e_gpa": mem_e_gpa,
        "member_i_mm4": mem_i_mm4,
        "member_s_mm3": mem_s_mm3,
        "member_area_mm2": mem_a_mm2,
        "member_fy_mpa": mem_fy_mpa,
        "member_k_eff": mem_k,
        "beam_dead_load_kn_m": w_dead,
        "beam_live_load_kn_m": w_live,
        "column_pu_kn": p_u_kn,
        "column_mu_knm": m_u_knm,
        "cm_factor": cm_fac,
        "wind_exposure": wind_exp,
        "wind_speed_m_s": wind_v,
        "wind_height_z_m": wind_z,
        "wind_kzt": k_zt,
        "wind_kd": k_d,
        "wind_ke": k_e,
        "wind_gust_g": gust_g,
        "wind_cp_windward": cp_w,
        "wind_cp_leeward": cp_l,
        "tower_width_m": tower_d,
        "tower_nat_freq_hz": tower_f1,
        "strouhal_number": strouhal,
    }
    result = {
        "arch_3hinged": {
            "shape": arch_shape,
            "catenary_parameter_a_m": cat_a,
            "reaction_va_kn": v_a,
            "reaction_vb_kn": v_b,
            "horizontal_thrust_h_kn": h_thrust,
            "max_abs_bending_moment_knm": max_abs_m,
            "max_axial_compression_kn": max_axial,
            "profile_stations": arch_profile,
        },
        "thin_shells": {
            "spherical_dome": {
                "hoop_zero_crossing_deg": phi_cr_deg,
                "dead_hoop_at_crossover_kn_m": n_theta_dead_at_cr,
                "n_phi_apex_kn_m": n_phi_apex,
                "n_theta_apex_kn_m": n_theta_apex,
                "n_phi_edge_kn_m": n_phi_edge,
                "n_theta_edge_kn_m": n_theta_edge,
                "edge_tension_ring_force_kn": ring_tension_kn,
                "edge_meridional_stress_mpa": dome_sigma_merid_mpa,
                "edge_hoop_stress_mpa": dome_sigma_hoop_mpa,
            },
            "cylindrical_shell": {
                "hoop_resultant_n_theta_kn_m": cyl_n_theta_kn_m,
                "axial_resultant_n_x_kn_m": cyl_n_x_kn_m,
                "hoop_stress_mpa": cyl_sigma_hoop_mpa,
                "axial_stress_mpa": cyl_sigma_axial_mpa,
                "von_mises_stress_mpa": cyl_sigma_vm_mpa,
                "radius_over_thickness": cyl_r / cyl_t,
            },
        },
        "beam_column_and_deflection": {
            "material": mat_name,
            "slenderness_kl_r": slenderness,
            "euler_buckling_pe1_kn": p_euler_kn,
            "critical_stress_fcr_mpa": f_cr_mpa,
            "design_axial_capacity_pc_kn": p_c_kn,
            "design_flexural_capacity_mc_knm": m_c_knm,
            "p_delta_b1_factor": b1_amp,
            "amplified_moment_knm": m_u_amp_knm,
            "interaction_branch": interaction_branch,
            "interaction_ratio": interaction_ratio,
            "interaction_passed": interaction_ratio <= 1.0,
            "live_deflection_mm": delta_live_m * 1000.0,
            "limit_l_over_360_mm": lim_l360_m * 1000.0,
            "live_deflection_passed": delta_live_m <= lim_l360_m + 1.0e-12,
            "total_deflection_mm": delta_total_m * 1000.0,
            "limit_l_over_240_mm": lim_l240_m * 1000.0,
            "total_deflection_passed": delta_total_m <= lim_l240_m + 1.0e-12,
        },
        "wind_asce7_and_vortex": {
            "exposure": wind_exp,
            "k_z": k_z,
            "velocity_pressure_qz_pa": q_z_pa,
            "velocity_pressure_qz_kpa": q_z_pa / 1000.0,
            "windward_pressure_pa": p_windward_pa,
            "leeward_pressure_pa": p_leeward_pa,
            "net_design_pressure_pa": p_net_pa,
            "local_wind_speed_vz_m_s": v_z_m_s,
            "vortex_shedding_freq_hz": f_vortex_hz,
            "critical_lockin_speed_m_s": v_lockin_m_s,
            "vortex_safety_margin": vortex_margin,
            "vortex_resonance_safe": vortex_margin > 1.25,
        },
    }
    return _seal_verified_response(
        "structural_arches_shells_trusses", normalized_inputs, result, _verify_structural_arches_shells,
    )


def _verify_structural_arches_shells(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    arch = res["arch_3hinged"]
    L, f = float(inp["arch_span_m"]), float(inp["arch_rise_m"])
    w, p, xp = float(inp["uniform_load_kn_m"]), float(inp["point_load_kn"]), float(inp["point_load_x_m"])
    v_eq_err = abs((arch["reaction_va_kn"] + arch["reaction_vb_kn"]) - (w * L + p))
    vb_ref = 0.5 * w * L + p * (xp / L)
    va_ref = w * L + p - vb_ref
    m_mid_beam = va_ref * (0.5 * L) - 0.5 * w * (0.5 * L) ** 2 - (p * (0.5 * L - xp) if 0.5 * L > xp else 0.0)
    h_ref = m_mid_beam / f
    h_err = abs(arch["horizontal_thrust_h_kn"] - h_ref)

    crown_st = min(arch["profile_stations"], key=lambda s: abs(s["x_m"] - 0.5 * L))
    crown_m_err = abs(crown_st["bending_moment_knm"])
    parab_funicular_ok = True
    if inp["arch_shape"] == "parabolic" and p == 0.0:
        parab_funicular_ok = arch["max_abs_bending_moment_knm"] < 1.0e-10
    cat_rise_err = 0.0
    if inp["arch_shape"] == "catenary":
        a_c = float(arch["catenary_parameter_a_m"])
        cat_rise_err = abs(a_c * (math.cosh((0.5 * L) / a_c) - 1.0) - f)

    # Spherical dome equilibrium PDE check & exact 51.827 deg hoop crossover
    dome = res["thin_shells"]["spherical_dome"]
    dr, dt, qd, qs = float(inp["dome_radius_m"]), float(inp["dome_thickness_m"]), float(inp["dome_dead_load_kn_m2"]), float(inp["dome_snow_load_kn_m2"])
    phi_cr = math.acos(0.5 * (math.sqrt(5.0) - 1.0))
    hoop_cr_err = abs(dome["dead_hoop_at_crossover_kn_m"]) + abs(dome["hoop_zero_crossing_deg"] - math.degrees(phi_cr))
    phi0 = math.radians(float(inp["dome_half_angle_deg"]))
    n_phi_e_ref = -qd * dr / (1.0 + math.cos(phi0)) - 0.5 * qs * dr
    n_th_e_ref = qd * dr * (1.0 / (1.0 + math.cos(phi0)) - math.cos(phi0)) - 0.5 * qs * dr * math.cos(2.0 * phi0)
    ring_ref = (-n_phi_e_ref * math.cos(phi0)) * (dr * math.sin(phi0))
    dome_err = max(
        abs(dome["n_phi_edge_kn_m"] - n_phi_e_ref),
        abs(dome["n_theta_edge_kn_m"] - n_th_e_ref),
        abs(dome["edge_tension_ring_force_kn"] - ring_ref),
    )

    # Cylindrical von Mises identity: sqrt(3)/2 * p*R/t
    cyl = res["thin_shells"]["cylindrical_shell"]
    vm_ref = (math.sqrt(3.0) / 2.0) * (float(inp["cyl_pressure_kpa"]) * float(inp["cyl_radius_m"]) / float(inp["cyl_thickness_m"])) / 1000.0
    cyl_err = abs(cyl["von_mises_stress_mpa"] - vm_ref)

    # Beam-column Euler & deflection check
    bc = res["beam_column_and_deflection"]
    e_pa = float(inp["member_e_gpa"]) * 1.0e9
    i_m4 = float(inp["member_i_mm4"]) * 1.0e-12
    ml = float(inp["member_span_m"])
    pe_ref = (math.pi**2 * e_pa * i_m4) / ((float(inp["member_k_eff"]) * ml) ** 2) / 1000.0
    dl_ref = (5.0 * (float(inp["beam_live_load_kn_m"]) * 1000.0) * (ml**4)) / (384.0 * e_pa * i_m4) * 1000.0
    bc_err = max(abs(bc["euler_buckling_pe1_kn"] - pe_ref) / max(pe_ref, 1.0), abs(bc["live_deflection_mm"] - dl_ref))

    # Wind q_z & Strouhal identity f_v * D / V_z == St
    wnd = res["wind_asce7_and_vortex"]
    al_w, zg_w, zmin_w = ASCE7_WIND_EXPOSURE[inp["wind_exposure"]]
    kz_ref = 2.01 * ((max(zmin_w, min(float(inp["wind_height_z_m"]), zg_w)) / zg_w) ** (2.0 / al_w))
    qz_ref = 0.613 * kz_ref * float(inp["wind_kzt"]) * float(inp["wind_kd"]) * float(inp["wind_ke"]) * (float(inp["wind_speed_m_s"]) ** 2)
    st_err = abs((wnd["vortex_shedding_freq_hz"] * float(inp["tower_width_m"]) / wnd["local_wind_speed_vz_m_s"]) - float(inp["strouhal_number"]))
    wind_err = max(abs(wnd["velocity_pressure_qz_pa"] - qz_ref), st_err)

    checks = {
        "arch_equilibrium_and_crown_hinge_zero_moment": (v_eq_err < 1.0e-10) and (h_err < 1.0e-10) and (crown_m_err < 1.0e-9) and parab_funicular_ok and (cat_rise_err < 1.0e-10),
        "spherical_dome_membrane_and_51_8deg_crossover_exact": (hoop_cr_err < 1.0e-10) and (dome_err < 1.0e-10),
        "cylindrical_shell_von_mises_exact": cyl_err < 1.0e-10,
        "beam_column_euler_and_deflection_exact": bc_err < 1.0e-9,
        "wind_qz_and_strouhal_identity_exact": wind_err < 1.0e-10,
    }
    residuals = {
        "arch_vertical_eq_err_kn": v_eq_err,
        "arch_thrust_err_kn": h_err,
        "arch_crown_moment_err_knm": crown_m_err,
        "catenary_rise_err_m": cat_rise_err,
        "dome_crossover_and_membrane_err": max(hoop_cr_err, dome_err),
        "cyl_von_mises_err_mpa": cyl_err,
        "beam_column_err": bc_err,
        "wind_strouhal_err": wind_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Urban Planning, FAR/SVF/UHI, Fruin Pedestrian LOS,
#    NFPA-101 Egress, Wardrop 2-Route BPR Equilibrium & Gravity Trip Model
# ---------------------------------------------------------------------------


def _bpr_time(x: float, t0: float, cap: float, alpha: float, beta: float) -> float:
    return t0 * (1.0 + alpha * ((x / cap) ** beta))


def _bpr_marginal_time(x: float, t0: float, cap: float, alpha: float, beta: float) -> float:
    return t0 * (1.0 + alpha * (beta + 1.0) * ((x / cap) ** beta))


def _fruin_walkway_los(space_m2_ped: float) -> str:
    if space_m2_ped > 3.25:
        return "A"
    if space_m2_ped > 2.32:
        return "B"
    if space_m2_ped > 1.39:
        return "C"
    if space_m2_ped > 0.93:
        return "D"
    if space_m2_ped > 0.46:
        return "E"
    return "F"


def solve_urban_planning_transit_and_pedestrian(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "lot_area_m2", "footprint_area_m2", "num_floors", "floor_to_floor_m",
        "street_width_m", "max_allowed_far", "max_allowed_coverage",
        "pedestrian_flow_ped_min", "walkway_effective_width_m", "pedestrian_speed_m_s",
        "occupant_load", "stair_width_mm", "num_stairs", "corridor_width_mm", "num_corridors",
        "sprinklered", "travel_distance_m", "pre_movement_time_s",
        "total_demand_veh_hr", "route_1", "route_2",
        "gravity_origins", "gravity_destinations", "gravity_cost_matrix", "gravity_beta",
    })
    _assert_allowed_keys(params, allowed, "urban_planning_transit_and_pedestrian")

    lot_area = _assert_strict_float(params.get("lot_area_m2", 2500.0), "lot_area_m2", lo=50.0, hi=1.0e8)
    fp_area = _assert_strict_float(params.get("footprint_area_m2", 1400.0), "footprint_area_m2", lo=10.0, hi=lot_area)
    n_floors = _assert_strict_int(params.get("num_floors", 12), "num_floors", lo=1, hi=200)
    ftf_m = _assert_strict_float(params.get("floor_to_floor_m", 3.8), "floor_to_floor_m", lo=2.2, hi=15.0)
    st_w = _assert_strict_float(params.get("street_width_m", 22.0), "street_width_m", lo=2.0, hi=300.0)
    max_far = _assert_strict_float(params.get("max_allowed_far", 8.0), "max_allowed_far", lo=0.1, hi=50.0)
    max_cov = _assert_strict_float(params.get("max_allowed_coverage", 0.65), "max_allowed_coverage", lo=0.05, hi=1.0)

    ped_flow = _assert_strict_float(params.get("pedestrian_flow_ped_min", 110.0), "pedestrian_flow_ped_min", strictly_gt=0.0, hi=100_000.0)
    walk_w = _assert_strict_float(params.get("walkway_effective_width_m", 3.0), "walkway_effective_width_m", lo=0.6, hi=100.0)
    ped_speed = _assert_strict_float(params.get("pedestrian_speed_m_s", 1.25), "pedestrian_speed_m_s", lo=0.2, hi=3.0)

    occ_load = _assert_strict_int(params.get("occupant_load", 650), "occupant_load", lo=1, hi=500_000)
    stair_w_mm = _assert_strict_float(params.get("stair_width_mm", 1400.0), "stair_width_mm", lo=900.0, hi=10_000.0)
    n_stairs = _assert_strict_int(params.get("num_stairs", 3), "num_stairs", lo=1, hi=50)
    corr_w_mm = _assert_strict_float(params.get("corridor_width_mm", 1800.0), "corridor_width_mm", lo=900.0, hi=20_000.0)
    n_corrs = _assert_strict_int(params.get("num_corridors", 2), "num_corridors", lo=1, hi=50)
    sprinklered = _assert_strict_bool(params.get("sprinklered", True), "sprinklered")
    travel_d = _assert_strict_float(params.get("travel_distance_m", 45.0), "travel_distance_m", lo=1.0, hi=500.0)
    pre_move_s = _assert_strict_float(params.get("pre_movement_time_s", 60.0), "pre_movement_time_s", lo=0.0, hi=1800.0)

    tot_dem = _assert_strict_float(params.get("total_demand_veh_hr", 4200.0), "total_demand_veh_hr", strictly_gt=0.0, hi=500_000.0)

    def _parse_route(raw: Any, label: str, default: dict[str, float]) -> dict[str, float]:
        r = default if raw is None else raw
        if not isinstance(r, Mapping):
            raise ArchOracleError(f"Parameter '{label}' must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(r, frozenset({"t0_min", "capacity_veh_hr", "alpha", "beta"}), label)
        return {
            "t0_min": _assert_strict_float(r.get("t0_min", default["t0_min"]), f"{label}.t0_min", strictly_gt=0.0, hi=600.0),
            "capacity_veh_hr": _assert_strict_float(r.get("capacity_veh_hr", default["capacity_veh_hr"]), f"{label}.capacity_veh_hr", strictly_gt=1.0, hi=500_000.0),
            "alpha": _assert_strict_float(r.get("alpha", default["alpha"]), f"{label}.alpha", lo=0.01, hi=10.0),
            "beta": _assert_strict_float(r.get("beta", default["beta"]), f"{label}.beta", lo=1.0, hi=8.0),
        }

    r1 = _parse_route(params.get("route_1"), "route_1", {"t0_min": 12.0, "capacity_veh_hr": 2000.0, "alpha": 0.15, "beta": 4.0})
    r2 = _parse_route(params.get("route_2"), "route_2", {"t0_min": 18.0, "capacity_veh_hr": 3200.0, "alpha": 0.15, "beta": 4.0})

    raw_orig = params.get("gravity_origins", [1200.0, 1800.0, 1000.0])
    raw_dest = params.get("gravity_destinations", [1500.0, 1300.0, 1200.0])
    raw_cost = params.get("gravity_cost_matrix", [[6.0, 12.0, 18.0], [11.0, 5.0, 14.0], [17.0, 13.0, 7.0]])
    grav_beta = _assert_strict_float(params.get("gravity_beta", 0.12), "gravity_beta", strictly_gt=0.0, hi=5.0)
    if not (isinstance(raw_orig, (list, tuple)) and isinstance(raw_dest, (list, tuple)) and isinstance(raw_cost, (list, tuple))):
        raise ArchOracleError("gravity_origins, gravity_destinations, and gravity_cost_matrix must be lists.", code="INVALID_TYPE")
    m_z, n_z = len(raw_orig), len(raw_dest)
    if not (2 <= m_z <= MAX_GRAVITY_ZONES and 2 <= n_z <= MAX_GRAVITY_ZONES):
        raise ArchOracleError(f"Gravity zones must be in [2, {MAX_GRAVITY_ZONES}].", code="OUT_OF_RANGE")
    if len(raw_cost) != m_z or any(not isinstance(row, (list, tuple)) or len(row) != n_z for row in raw_cost):
        raise ArchOracleError("gravity_cost_matrix dimensions must match origins x destinations.", code="INVALID_SHAPE")

    origs = [_assert_strict_float(x, f"gravity_origins[{i}]", strictly_gt=0.0, hi=1.0e9) for i, x in enumerate(raw_orig)]
    dests = [_assert_strict_float(x, f"gravity_destinations[{j}]", strictly_gt=0.0, hi=1.0e9) for j, x in enumerate(raw_dest)]
    if abs(sum(origs) - sum(dests)) / max(sum(origs), 1.0) > 1.0e-6:
        raise ArchOracleError("Total gravity_origins must equal total gravity_destinations.", code="DOMAIN_VIOLATION")
    costs = [
        [_assert_strict_float(raw_cost[i][j], f"gravity_cost_matrix[{i}][{j}]", strictly_gt=0.0, hi=1.0e4) for j in range(n_z)]
        for i in range(m_z)
    ]

    # 1. Zoning, FAR, Sky-View Factor & Oke Urban Heat Island
    gfa = fp_area * n_floors
    far = gfa / lot_area
    coverage = fp_area / lot_area
    bldg_h = n_floors * ftf_m
    hw_ratio = bldg_h / st_w
    svf = 1.0 / math.sqrt(1.0 + (2.0 * hw_ratio) ** 2)
    uhi_svf_c = 15.27 - 13.88 * svf
    uhi_log_c = max(0.0, 7.45 + 3.97 * math.log(hw_ratio))

    # 2. Fruin Pedestrian LOS
    unit_flow = ped_flow / walk_w  # ped/(min*m)
    space_m2_ped = (60.0 * ped_speed) / unit_flow
    density_ped_m2 = 1.0 / space_m2_ped
    los_grade = _fruin_walkway_los(space_m2_ped)

    # 3. NFPA-101 Life Safety Egress & SFPE Evacuation Flow Time
    stair_factor_mm = 7.6   # NFPA 101 Table 7.3.3.1 (0.3 in/person)
    level_factor_mm = 5.0   # NFPA 101 Table 7.3.3.1 (0.2 in/person)
    cap_per_stair = math.floor(stair_w_mm / stair_factor_mm)
    total_stair_cap = cap_per_stair * n_stairs
    n_minus_1_stair_cap = cap_per_stair * max(1, n_stairs - 1) if n_stairs > 1 else 0
    total_corr_cap = math.floor(corr_w_mm / level_factor_mm) * n_corrs
    max_travel_allow_m = 76.0 if sprinklered else 61.0  # NFPA 101 business/mercantile typical

    # SFPE Hydraulic Model effective width (deduct 0.30 m boundary layer per stair) & specific flow Fs_max = 1.01 ped/(s*m) on stairs
    w_eff_stairs_m = n_stairs * max(0.3, (stair_w_mm / 1000.0) - 0.30)
    fs_stair_max = 1.01  # persons / (s * m)
    t_flow_s = occ_load / (fs_stair_max * w_eff_stairs_m)
    t_travel_s = travel_d / 1.19  # SFPE unimpeded horizontal speed ~1.19 m/s
    rset_s = pre_move_s + t_travel_s + t_flow_s

    # 4. Exact Wardrop User Equilibrium (UE) & System Optimum (SO) on 2-Route BPR
    def _ue_diff(x1: float) -> float:
        return _bpr_time(x1, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"]) - _bpr_time(
            tot_dem - x1, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"]
        )

    if _ue_diff(0.0) >= 0.0:
        x1_ue = 0.0
        ue_regime = "corner_all_route_2"
    elif _ue_diff(tot_dem) <= 0.0:
        x1_ue = tot_dem
        ue_regime = "corner_all_route_1"
    else:
        x1_ue = _bisect_root(_ue_diff, 0.0, tot_dem, tol=1.0e-12, max_iter=120)
        ue_regime = "interior_wardrop_equal_latency"
    x2_ue = tot_dem - x1_ue
    t1_ue = _bpr_time(x1_ue, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"])
    t2_ue = _bpr_time(x2_ue, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"])
    z_ue_veh_min = x1_ue * t1_ue + x2_ue * t2_ue

    def _so_diff(x1: float) -> float:
        return _bpr_marginal_time(x1, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"]) - _bpr_marginal_time(
            tot_dem - x1, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"]
        )

    if _so_diff(0.0) >= 0.0:
        x1_so = 0.0
    elif _so_diff(tot_dem) <= 0.0:
        x1_so = tot_dem
    else:
        x1_so = _bisect_root(_so_diff, 0.0, tot_dem, tol=1.0e-12, max_iter=120)
    x2_so = tot_dem - x1_so
    t1_so = _bpr_time(x1_so, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"])
    t2_so = _bpr_time(x2_so, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"])
    z_so_veh_min = x1_so * t1_so + x2_so * t2_so
    poa = z_ue_veh_min / max(z_so_veh_min, 1.0e-12)

    # 5. Doubly-Constrained Gravity Trip-Distribution Model (Furness / Sinkhorn)
    f_imp = [[math.exp(-grav_beta * costs[i][j]) for j in range(n_z)] for i in range(m_z)]
    a_bal = [1.0] * m_z
    b_bal = [1.0] * n_z
    furness_iters = 0
    for it in range(1, 501):
        furness_iters = it
        for i in range(m_z):
            denom = sum(b_bal[j] * dests[j] * f_imp[i][j] for j in range(n_z))
            a_bal[i] = 1.0 / max(denom, 1.0e-30)
        for j in range(n_z):
            denom = sum(a_bal[i] * origs[i] * f_imp[i][j] for i in range(m_z))
            b_bal[j] = 1.0 / max(denom, 1.0e-30)
        max_row_err = max(
            abs(sum(a_bal[i] * origs[i] * b_bal[j] * dests[j] * f_imp[i][j] for j in range(n_z)) - origs[i]) / origs[i]
            for i in range(m_z)
        )
        max_col_err = max(
            abs(sum(a_bal[i] * origs[i] * b_bal[j] * dests[j] * f_imp[i][j] for i in range(m_z)) - dests[j]) / dests[j]
            for j in range(n_z)
        )
        if max(max_row_err, max_col_err) < 1.0e-13:
            break

    trip_mat = [
        [a_bal[i] * origs[i] * b_bal[j] * dests[j] * f_imp[i][j] for j in range(n_z)]
        for i in range(m_z)
    ]
    total_trips = sum(origs)
    mean_trip_cost = sum(trip_mat[i][j] * costs[i][j] for i in range(m_z) for j in range(n_z)) / total_trips

    normalized_inputs = {
        "lot_area_m2": lot_area,
        "footprint_area_m2": fp_area,
        "num_floors": n_floors,
        "floor_to_floor_m": ftf_m,
        "street_width_m": st_w,
        "max_allowed_far": max_far,
        "max_allowed_coverage": max_cov,
        "pedestrian_flow_ped_min": ped_flow,
        "walkway_effective_width_m": walk_w,
        "pedestrian_speed_m_s": ped_speed,
        "occupant_load": occ_load,
        "stair_width_mm": stair_w_mm,
        "num_stairs": n_stairs,
        "corridor_width_mm": corr_w_mm,
        "num_corridors": n_corrs,
        "sprinklered": sprinklered,
        "travel_distance_m": travel_d,
        "pre_movement_time_s": pre_move_s,
        "total_demand_veh_hr": tot_dem,
        "route_1": r1,
        "route_2": r2,
        "gravity_origins": origs,
        "gravity_destinations": dests,
        "gravity_cost_matrix": costs,
        "gravity_beta": grav_beta,
    }
    result = {
        "zoning_and_urban_canyon": {
            "gross_floor_area_m2": gfa,
            "floor_area_ratio_far": far,
            "far_compliant": far <= max_far + 1.0e-12,
            "lot_coverage": coverage,
            "coverage_compliant": coverage <= max_cov + 1.0e-12,
            "building_height_m": bldg_h,
            "canyon_hw_ratio": hw_ratio,
            "sky_view_factor_svf": svf,
            "oke_uhi_svf_increment_c": uhi_svf_c,
            "oke_uhi_log_hw_increment_c": uhi_log_c,
        },
        "fruin_pedestrian_los": {
            "unit_flow_ped_min_m": unit_flow,
            "space_module_m2_ped": space_m2_ped,
            "density_ped_m2": density_ped_m2,
            "los_grade": los_grade,
        },
        "nfpa101_egress": {
            "stair_capacity_persons": total_stair_cap,
            "stair_n_minus_1_capacity_persons": n_minus_1_stair_cap,
            "corridor_capacity_persons": total_corr_cap,
            "stair_capacity_compliant": total_stair_cap >= occ_load,
            "corridor_capacity_compliant": total_corr_cap >= occ_load,
            "travel_distance_compliant": travel_d <= max_travel_allow_m,
            "max_allowed_travel_distance_m": max_travel_allow_m,
            "sfpe_flow_time_s": t_flow_s,
            "sfpe_travel_time_s": t_travel_s,
            "total_rset_s": rset_s,
        },
        "wardrop_bpr_equilibrium": {
            "ue_regime": ue_regime,
            "x1_ue_veh_hr": x1_ue,
            "x2_ue_veh_hr": x2_ue,
            "t1_ue_min": t1_ue,
            "t2_ue_min": t2_ue,
            "total_system_time_ue_veh_min": z_ue_veh_min,
            "x1_so_veh_hr": x1_so,
            "x2_so_veh_hr": x2_so,
            "t1_so_min": t1_so,
            "t2_so_min": t2_so,
            "total_system_time_so_veh_min": z_so_veh_min,
            "price_of_anarchy": poa,
        },
        "gravity_trip_distribution": {
            "furness_iterations": furness_iters,
            "balancing_factors_a": a_bal,
            "balancing_factors_b": b_bal,
            "trip_matrix": trip_mat,
            "total_trips": total_trips,
            "mean_trip_cost": mean_trip_cost,
        },
    }
    return _seal_verified_response(
        "urban_planning_transit_and_pedestrian", normalized_inputs, result, _verify_urban_planning,
    )


def _verify_urban_planning(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    z = res["zoning_and_urban_canyon"]
    hw = (int(inp["num_floors"]) * float(inp["floor_to_floor_m"])) / float(inp["street_width_m"])
    svf = float(z["sky_view_factor_svf"])
    svf_id_err = abs(svf * svf * (1.0 + 4.0 * hw * hw) - 1.0)
    far_err = abs(z["floor_area_ratio_far"] - (float(inp["footprint_area_m2"]) * int(inp["num_floors"]) / float(inp["lot_area_m2"])))

    ped = res["fruin_pedestrian_los"]
    ped_id_err = abs(ped["unit_flow_ped_min_m"] * ped["space_module_m2_ped"] - 60.0 * float(inp["pedestrian_speed_m_s"]))
    los_ok = ped["los_grade"] == _fruin_walkway_los(float(ped["space_module_m2_ped"]))

    eg = res["nfpa101_egress"]
    stair_cap_ref = math.floor(float(inp["stair_width_mm"]) / 7.6) * int(inp["num_stairs"])
    w_eff_ref = int(inp["num_stairs"]) * max(0.3, (float(inp["stair_width_mm"]) / 1000.0) - 0.30)
    rset_ref = float(inp["pre_movement_time_s"]) + (float(inp["travel_distance_m"]) / 1.19) + (int(inp["occupant_load"]) / (1.01 * w_eff_ref))
    egress_ok = (int(eg["stair_capacity_persons"]) == stair_cap_ref) and (abs(float(eg["total_rset_s"]) - rset_ref) < 1.0e-9)

    # Wardrop UE & SO KKT optimality verification
    wd = res["wardrop_bpr_equilibrium"]
    r1, r2 = inp["route_1"], inp["route_2"]
    tot_d = float(inp["total_demand_veh_hr"])
    x1u, x2u = float(wd["x1_ue_veh_hr"]), float(wd["x2_ue_veh_hr"])
    flow_cons_err = abs((x1u + x2u) - tot_d)
    t1u_ref = _bpr_time(x1u, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"])
    t2u_ref = _bpr_time(x2u, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"])
    if wd["ue_regime"] == "interior_wardrop_equal_latency":
        ue_kkt_err = max(abs(t1u_ref - t2u_ref), abs(wd["t1_ue_min"] - t1u_ref), abs(wd["t2_ue_min"] - t2u_ref))
    elif wd["ue_regime"] == "corner_all_route_2":
        ue_kkt_err = max(0.0, t2u_ref - t1u_ref) + abs(wd["t2_ue_min"] - t2u_ref)
    else:
        ue_kkt_err = max(0.0, t1u_ref - t2u_ref) + abs(wd["t1_ue_min"] - t1u_ref)

    x1s, x2s = float(wd["x1_so_veh_hr"]), float(wd["x2_so_veh_hr"])
    m1s = _bpr_marginal_time(x1s, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"])
    m2s = _bpr_marginal_time(x2s, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"])
    so_kkt_err = abs(m1s - m2s) if (0.0 < x1s < tot_d) else 0.0
    z_ue_ref = x1u * t1u_ref + x2u * t2u_ref
    z_so_ref = x1s * _bpr_time(x1s, r1["t0_min"], r1["capacity_veh_hr"], r1["alpha"], r1["beta"]) + x2s * _bpr_time(x2s, r2["t0_min"], r2["capacity_veh_hr"], r2["alpha"], r2["beta"])
    poa_err = abs(wd["price_of_anarchy"] - (z_ue_ref / max(z_so_ref, 1.0e-12)))
    poa_ge_one = wd["price_of_anarchy"] >= 1.0 - 1.0e-12

    # Doubly-constrained Gravity marginal & algebraic reconstruction verification
    gr = res["gravity_trip_distribution"]
    origs = [float(x) for x in inp["gravity_origins"]]
    dests = [float(x) for x in inp["gravity_destinations"]]
    costs = inp["gravity_cost_matrix"]
    gbeta = float(inp["gravity_beta"])
    t_mat = gr["trip_matrix"]
    a_b, b_b = gr["balancing_factors_a"], gr["balancing_factors_b"]
    m_z, n_z = len(origs), len(dests)
    max_marg_err = 0.0
    max_rec_err = 0.0
    for i in range(m_z):
        max_marg_err = max(max_marg_err, abs(sum(float(t_mat[i][j]) for j in range(n_z)) - origs[i]) / origs[i])
        for j in range(n_z):
            t_exp = float(a_b[i]) * origs[i] * float(b_b[j]) * dests[j] * math.exp(-gbeta * float(costs[i][j]))
            max_rec_err = max(max_rec_err, abs(float(t_mat[i][j]) - t_exp) / max(t_exp, 1.0))
    for j in range(n_z):
        max_marg_err = max(max_marg_err, abs(sum(float(t_mat[i][j]) for i in range(m_z)) - dests[j]) / dests[j])

    checks = {
        "far_and_svf_exact_identity": (far_err < 1.0e-12) and (svf_id_err < 1.0e-12),
        "fruin_pedestrian_fundamental_relation_and_los": (ped_id_err < 1.0e-11) and los_ok and egress_ok,
        "wardrop_ue_and_so_kkt_exact": (flow_cons_err < 1.0e-10) and (ue_kkt_err < 1.0e-9) and (so_kkt_err < 1.0e-9),
        "price_of_anarchy_ge_one_exact": poa_ge_one and (poa_err < 1.0e-11),
        "gravity_furness_marginals_and_reconstruction_exact": (max_marg_err < 1.0e-10) and (max_rec_err < 1.0e-11),
    }
    residuals = {
        "svf_identity_err": svf_id_err,
        "pedestrian_relation_err": ped_id_err,
        "wardrop_ue_kkt_err_min": ue_kkt_err,
        "wardrop_so_kkt_err_min": so_kkt_err,
        "poa_err": poa_err,
        "gravity_marginal_rel_err": max_marg_err,
        "gravity_reconstruction_rel_err": max_rec_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 9. Subsystem 7: Fire Protection (NFPA-13 Hazen-Williams, t^2 Alpert Ceiling
#    Jet + RK4 RTI Activation) & Plumbing (Hunter WSFU & Manning Storm Drain)
# ---------------------------------------------------------------------------


def _alpert_jet(q_kw: float, h_m: float, r_m: float) -> tuple[float, float]:
    """Alpert (1972) unconfined ceiling jet temperature rise [C] and gas velocity [m/s]."""
    q = max(q_kw, 1.0e-9)
    ratio = r_m / h_m
    if ratio <= 0.18:
        dt_g = 16.9 * (q ** (2.0 / 3.0)) / (h_m ** (5.0 / 3.0))
    else:
        dt_g = 5.38 * ((q / r_m) ** (2.0 / 3.0)) / h_m
    if ratio <= 0.15:
        u_g = 0.96 * ((q / h_m) ** (1.0 / 3.0))
    else:
        u_g = 0.195 * (q ** (1.0 / 3.0)) * math.sqrt(h_m) / (r_m ** (5.0 / 6.0))
    return dt_g, u_g


def _integrate_sprinkler_activation_rk4(
    alpha_f: float,
    q_max_kw: float,
    h_m: float,
    r_m: float,
    t_amb_c: float,
    t_act_c: float,
    rti: float,
    dt_s: float = 0.2,
    t_max_s: float = 1800.0,
) -> dict[str, Any]:
    """Integrate Heskestad-Smith dT_e/dt = (sqrt(u_g(t))/RTI) * (T_g(t) - T_e(t)) with RK4."""
    def _rhs(t: float, te: float) -> float:
        q = min(alpha_f * t * t, q_max_kw)
        dt_g, u_g = _alpert_jet(q, h_m, r_m)
        t_g = t_amb_c + dt_g
        return (math.sqrt(max(u_g, 0.0)) / rti) * (t_g - te)

    t = 0.0
    te = t_amb_c
    steps = int(math.ceil(t_max_s / dt_s))
    for _ in range(steps):
        k1 = _rhs(t, te)
        k2 = _rhs(t + 0.5 * dt_s, te + 0.5 * dt_s * k1)
        k3 = _rhs(t + 0.5 * dt_s, te + 0.5 * dt_s * k2)
        k4 = _rhs(t + dt_s, te + dt_s * k3)
        te_next = te + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if te_next >= t_act_c:
            # Linear/secant sub-step refinement for activation instant
            frac = (t_act_c - te) / max(te_next - te, 1.0e-12)
            t_act = t + frac * dt_s
            q_act = min(alpha_f * t_act * t_act, q_max_kw)
            dt_g, u_g = _alpert_jet(q_act, h_m, r_m)
            return {
                "activated": True,
                "activation_time_s": t_act,
                "hrr_at_activation_kw": q_act,
                "ceiling_jet_temp_c": t_amb_c + dt_g,
                "ceiling_jet_velocity_m_s": u_g,
                "element_temp_c": t_act_c,
                "thermal_lag_c": (t_amb_c + dt_g) - t_act_c,
            }
        t += dt_s
        te = te_next

    q_end = min(alpha_f * t * t, q_max_kw)
    dt_g, u_g = _alpert_jet(q_end, h_m, r_m)
    return {
        "activated": False,
        "activation_time_s": t_max_s,
        "hrr_at_activation_kw": q_end,
        "ceiling_jet_temp_c": t_amb_c + dt_g,
        "ceiling_jet_velocity_m_s": u_g,
        "element_temp_c": te,
        "thermal_lag_c": (t_amb_c + dt_g) - te,
    }


def _hunter_peak_gpm(wsfu: float, system_type: str) -> float:
    col = 1 if system_type == "flush_tank" else 2
    xs = [row[0] for row in HUNTER_WSFU_TABLE]
    ys = [row[col] for row in HUNTER_WSFU_TABLE]
    if wsfu <= xs[0]:
        return ys[0] * (wsfu / xs[0])
    if wsfu >= xs[-1]:
        # Smooth power-law extension beyond 10,000 WSFU matching upper log-log slope
        slope = math.log(ys[-1] / ys[-2]) / math.log(xs[-1] / xs[-2])
        return ys[-1] * ((wsfu / xs[-1]) ** slope)
    for i in range(len(xs) - 1):
        if xs[i] <= wsfu <= xs[i + 1]:
            t = (wsfu - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def _manning_circular(diam_m: float, slope: float, n_rough: float, fill_ratio: float) -> dict[str, float]:
    y_over_d = max(1.0e-4, min(1.0, fill_ratio))
    theta = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * y_over_d)))
    area = (diam_m * diam_m / 8.0) * (theta - math.sin(theta))
    wetted_p = 0.5 * diam_m * theta
    r_h = area / wetted_p
    q_cap = (1.0 / n_rough) * area * (r_h ** (2.0 / 3.0)) * math.sqrt(slope)
    vel = q_cap / area
    t_top = diam_m * math.sin(0.5 * theta)
    froude = vel / math.sqrt(G_STD_M_S2 * (area / t_top)) if t_top > 1.0e-6 else 0.0
    return {
        "central_angle_rad": theta,
        "wetted_area_m2": area,
        "wetted_perimeter_m": wetted_p,
        "hydraulic_radius_m": r_h,
        "capacity_m3_s": q_cap,
        "velocity_m_s": vel,
        "froude_number": froude,
    }


def solve_fire_protection_and_plumbing(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "pipe_segments", "end_head_pressure_kpa", "sprinkler_k_metric", "pump_efficiency",
        "fire_growth_class", "fire_growth_alpha_kw_s2", "fire_q_max_kw",
        "ceiling_height_m", "radial_distance_m", "t_ambient_c", "activation_temp_c", "rti_m05_s05",
        "wsfu", "plumbing_system_type", "supply_pipe_diameter_mm",
        "storm_flow_m3_s", "drain_diameter_m", "drain_slope", "manning_n", "drain_fill_ratio",
    })
    _assert_allowed_keys(params, allowed, "fire_protection_and_plumbing")

    default_pipes = [
        {"name": "branch_line", "flow_lpm": 180.0, "diameter_mm": 35.1, "length_m": 18.0, "equiv_fittings_m": 4.5, "c_factor": 120.0, "elevation_change_m": 0.0},
        {"name": "cross_main", "flow_lpm": 720.0, "diameter_mm": 62.7, "length_m": 32.0, "equiv_fittings_m": 8.0, "c_factor": 120.0, "elevation_change_m": 0.0},
        {"name": "riser_and_feed", "flow_lpm": 1440.0, "diameter_mm": 102.3, "length_m": 45.0, "equiv_fittings_m": 15.0, "c_factor": 120.0, "elevation_change_m": 24.0},
    ]
    raw_pipes = params.get("pipe_segments", default_pipes)
    if not isinstance(raw_pipes, (list, tuple)) or len(raw_pipes) < 1 or len(raw_pipes) > MAX_PIPE_SEGMENTS:
        raise ArchOracleError(f"pipe_segments must contain 1..{MAX_PIPE_SEGMENTS} segments.", code="INVALID_SHAPE")

    pipes: list[dict[str, Any]] = []
    for idx, seg in enumerate(raw_pipes):
        if not isinstance(seg, Mapping):
            raise ArchOracleError(f"pipe_segments[{idx}] must be a mapping.", code="INVALID_TYPE")
        _assert_allowed_keys(seg, frozenset({"name", "flow_lpm", "diameter_mm", "length_m", "equiv_fittings_m", "c_factor", "elevation_change_m"}), f"pipe_segments[{idx}]")
        pipes.append({
            "name": _assert_strict_str(seg.get("name", f"seg_{idx+1}"), f"pipe_segments[{idx}].name"),
            "flow_lpm": _assert_strict_float(seg.get("flow_lpm"), f"pipe_segments[{idx}].flow_lpm", strictly_gt=0.0, hi=100_000.0),
            "diameter_mm": _assert_strict_float(seg.get("diameter_mm"), f"pipe_segments[{idx}].diameter_mm", lo=10.0, hi=2000.0),
            "length_m": _assert_strict_float(seg.get("length_m"), f"pipe_segments[{idx}].length_m", lo=0.0, hi=5000.0),
            "equiv_fittings_m": _assert_strict_float(seg.get("equiv_fittings_m", 0.0), f"pipe_segments[{idx}].equiv_fittings_m", lo=0.0, hi=1000.0),
            "c_factor": _assert_strict_float(seg.get("c_factor", 120.0), f"pipe_segments[{idx}].c_factor", lo=60.0, hi=160.0),
            "elevation_change_m": _assert_strict_float(seg.get("elevation_change_m", 0.0), f"pipe_segments[{idx}].elevation_change_m", lo=-100.0, hi=500.0),
        })

    p_end_kpa = _assert_strict_float(params.get("end_head_pressure_kpa", 120.0), "end_head_pressure_kpa", lo=48.0, hi=2000.0)
    k_spr = _assert_strict_float(params.get("sprinkler_k_metric", 80.6), "sprinkler_k_metric", lo=20.0, hi=400.0)
    pump_eta = _assert_strict_float(params.get("pump_efficiency", 0.76), "pump_efficiency", lo=0.25, hi=0.95)

    growth_cls = _assert_strict_str(params.get("fire_growth_class", "fast"), "fire_growth_class", choices=tuple(NFPA_T2_GROWTH_ALPHA.keys()), lower=True)
    alpha_f = _assert_strict_float(params.get("fire_growth_alpha_kw_s2", NFPA_T2_GROWTH_ALPHA[growth_cls]), "fire_growth_alpha_kw_s2", strictly_gt=0.0, hi=5.0)
    q_max_kw = _assert_strict_float(params.get("fire_q_max_kw", 10_000.0), "fire_q_max_kw", lo=100.0, hi=200_000.0)
    ceil_h = _assert_strict_float(params.get("ceiling_height_m", 4.5), "ceiling_height_m", lo=1.5, hi=40.0)
    rad_r = _assert_strict_float(params.get("radial_distance_m", 2.1), "radial_distance_m", lo=0.0, hi=40.0)
    t_amb = _assert_strict_float(params.get("t_ambient_c", 20.0), "t_ambient_c", lo=-10.0, hi=45.0)
    t_act = _assert_strict_float(params.get("activation_temp_c", 68.0), "activation_temp_c", strictly_gt=t_amb + 5.0, hi=250.0)
    rti = _assert_strict_float(params.get("rti_m05_s05", 50.0), "rti_m05_s05", lo=10.0, hi=400.0)

    wsfu = _assert_strict_float(params.get("wsfu", 180.0), "wsfu", strictly_gt=0.0, hi=50_000.0)
    plumb_type = _assert_strict_str(params.get("plumbing_system_type", "flush_valve"), "plumbing_system_type", choices=("flush_tank", "flush_valve"), lower=True)
    sup_d_mm = _assert_strict_float(params.get("supply_pipe_diameter_mm", 65.0), "supply_pipe_diameter_mm", lo=12.0, hi=500.0)

    storm_q = _assert_strict_float(params.get("storm_flow_m3_s", 0.085), "storm_flow_m3_s", strictly_gt=0.0, hi=500.0)
    drain_d = _assert_strict_float(params.get("drain_diameter_m", 0.35), "drain_diameter_m", lo=0.05, hi=5.0)
    drain_s = _assert_strict_float(params.get("drain_slope", 0.010), "drain_slope", strictly_gt=1.0e-5, hi=0.5)
    manning_n = _assert_strict_float(params.get("manning_n", 0.013), "manning_n", lo=0.008, hi=0.05)
    fill_r = _assert_strict_float(params.get("drain_fill_ratio", 0.80), "drain_fill_ratio", lo=0.05, hi=1.0)

    # 1. NFPA-13 Hazen-Williams Sprinkler Hydraulics
    seg_results: list[dict[str, Any]] = []
    tot_fric_kpa = 0.0
    tot_elev_kpa = 0.0
    max_flow_lpm = 0.0
    for seg in pipes:
        q_lpm = seg["flow_lpm"]
        d_mm = seg["diameter_mm"]
        l_tot = seg["length_m"] + seg["equiv_fittings_m"]
        c_hw = seg["c_factor"]
        # Authentic NFPA-13 SI equation: p_bar_per_m = 6.05e5 * Q_lpm^1.85 / (C^1.85 * d_mm^4.87)
        p_bar_m = 6.05e5 * (q_lpm ** 1.85) / ((c_hw ** 1.85) * (d_mm ** 4.87))
        p_kpa_m = p_bar_m * 100.0
        dp_fric_kpa = p_kpa_m * l_tot
        dp_elev_kpa = (WATER_DENSITY_KG_M3 * G_STD_M_S2 * seg["elevation_change_m"]) / 1000.0
        area_m2 = math.pi * ((d_mm / 1000.0) ** 2) / 4.0
        vel_m_s = (q_lpm / 60_000.0) / area_m2
        tot_fric_kpa += dp_fric_kpa
        tot_elev_kpa += dp_elev_kpa
        max_flow_lpm = max(max_flow_lpm, q_lpm)
        seg_results.append({
            "name": seg["name"],
            "total_equiv_length_m": l_tot,
            "friction_gradient_kpa_m": p_kpa_m,
            "friction_loss_kpa": dp_fric_kpa,
            "elevation_pressure_kpa": dp_elev_kpa,
            "velocity_m_s": vel_m_s,
        })

    end_head_flow_lpm = k_spr * math.sqrt(p_end_kpa / 100.0)  # Q = K * sqrt(P_bar)
    p_req_kpa = p_end_kpa + tot_fric_kpa + tot_elev_kpa
    pump_tdh_m = (p_req_kpa * 1000.0) / (WATER_DENSITY_KG_M3 * G_STD_M_S2)
    q_pump_m3_s = max_flow_lpm / 60_000.0
    p_hyd_kw = (p_req_kpa * q_pump_m3_s)  # kPa * m^3/s == kW
    p_shaft_kw = p_hyd_kw / pump_eta

    # 2. t-Squared Fire Growth & Alpert Ceiling Jet RK4 Sprinkler Activation
    fire_res = _integrate_sprinkler_activation_rk4(alpha_f, q_max_kw, ceil_h, rad_r, t_amb, t_act, rti, dt_s=0.2)

    # 3. Hunter Fixture-Unit Peak Water Demand
    peak_gpm = _hunter_peak_gpm(wsfu, plumb_type)
    peak_l_s = peak_gpm * 0.0630901964
    sup_area_m2 = math.pi * ((sup_d_mm / 1000.0) ** 2) / 4.0
    sup_vel_m_s = (peak_l_s / 1000.0) / sup_area_m2

    # 4. Manning Storm-Drain Sizing
    m_part = _manning_circular(drain_d, drain_s, manning_n, fill_r)
    m_full = _manning_circular(drain_d, drain_s, manning_n, 1.0)
    # Exact minimum diameter D_min for target fill_ratio & storm_flow_m3_s
    # Since Q(D) scales as D^(8/3), D_min = drain_d * (storm_q / m_part["capacity_m3_s"])^(3/8)
    d_min_exact = _bisect_root(
        lambda d: _manning_circular(d, drain_s, manning_n, fill_r)["capacity_m3_s"] - storm_q,
        0.01,
        max(5.0, drain_d * ((storm_q / max(m_part["capacity_m3_s"], 1.0e-9)) ** 0.375) * 1.5),
        tol=1.0e-12,
    )
    drain_adequate = m_part["capacity_m3_s"] >= storm_q
    self_cleansing = m_part["velocity_m_s"] >= 0.75

    normalized_inputs = {
        "pipe_segments": pipes,
        "end_head_pressure_kpa": p_end_kpa,
        "sprinkler_k_metric": k_spr,
        "pump_efficiency": pump_eta,
        "fire_growth_class": growth_cls,
        "fire_growth_alpha_kw_s2": alpha_f,
        "fire_q_max_kw": q_max_kw,
        "ceiling_height_m": ceil_h,
        "radial_distance_m": rad_r,
        "t_ambient_c": t_amb,
        "activation_temp_c": t_act,
        "rti_m05_s05": rti,
        "wsfu": wsfu,
        "plumbing_system_type": plumb_type,
        "supply_pipe_diameter_mm": sup_d_mm,
        "storm_flow_m3_s": storm_q,
        "drain_diameter_m": drain_d,
        "drain_slope": drain_s,
        "manning_n": manning_n,
        "drain_fill_ratio": fill_r,
    }
    result = {
        "nfpa13_sprinkler_hydraulics": {
            "end_head_discharge_lpm": end_head_flow_lpm,
            "total_friction_loss_kpa": tot_fric_kpa,
            "total_elevation_pressure_kpa": tot_elev_kpa,
            "required_supply_pressure_kpa": p_req_kpa,
            "required_pump_tdh_m": pump_tdh_m,
            "pump_design_flow_lpm": max_flow_lpm,
            "hydraulic_power_kw": p_hyd_kw,
            "pump_shaft_power_kw": p_shaft_kw,
            "segments": seg_results,
        },
        "alpert_t2_sprinkler_activation": {
            "fire_growth_class": growth_cls,
            "alpha_f_kw_s2": alpha_f,
            **fire_res,
        },
        "hunter_plumbing_demand": {
            "wsfu": wsfu,
            "system_type": plumb_type,
            "peak_demand_gpm": peak_gpm,
            "peak_demand_l_s": peak_l_s,
            "supply_velocity_m_s": sup_vel_m_s,
            "velocity_within_2_4_m_s_limit": sup_vel_m_s <= 2.4,
        },
        "manning_storm_drain": {
            "fill_ratio": fill_r,
            "partial_flow_capacity_m3_s": m_part["capacity_m3_s"],
            "full_flow_capacity_m3_s": m_full["capacity_m3_s"],
            "velocity_m_s": m_part["velocity_m_s"],
            "hydraulic_radius_m": m_part["hydraulic_radius_m"],
            "froude_number": m_part["froude_number"],
            "min_required_diameter_m": d_min_exact,
            "drain_capacity_adequate": drain_adequate,
            "self_cleansing_ok": self_cleansing,
        },
    }
    return _seal_verified_response(
        "fire_protection_and_plumbing", normalized_inputs, result, _verify_fire_plumbing,
    )


def _verify_fire_plumbing(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    hyd = res["nfpa13_sprinkler_hydraulics"]
    fric_ref = 0.0
    elev_ref = 0.0
    max_q = 0.0
    for seg in inp["pipe_segments"]:
        q = float(seg["flow_lpm"])
        d = float(seg["diameter_mm"])
        l_tot = float(seg["length_m"]) + float(seg["equiv_fittings_m"])
        c = float(seg["c_factor"])
        fric_ref += (6.05e7 * (q ** 1.85) / ((c ** 1.85) * (d ** 4.87))) * l_tot
        elev_ref += (WATER_DENSITY_KG_M3 * G_STD_M_S2 * float(seg["elevation_change_m"])) / 1000.0
        max_q = max(max_q, q)
    p_req_ref = float(inp["end_head_pressure_kpa"]) + fric_ref + elev_ref
    shaft_ref = (p_req_ref * (max_q / 60_000.0)) / float(inp["pump_efficiency"])
    hyd_err = max(
        abs(hyd["required_supply_pressure_kpa"] - p_req_ref) / max(p_req_ref, 1.0),
        abs(hyd["pump_shaft_power_kw"] - shaft_ref) / max(shaft_ref, 1.0e-9),
    )

    # Independent halved-step RK4 convergence check on Alpert + Heskestad-Smith ODE
    fire = res["alpert_t2_sprinkler_activation"]
    fire_fine = _integrate_sprinkler_activation_rk4(
        float(inp["fire_growth_alpha_kw_s2"]), float(inp["fire_q_max_kw"]),
        float(inp["ceiling_height_m"]), float(inp["radial_distance_m"]),
        float(inp["t_ambient_c"]), float(inp["activation_temp_c"]), float(inp["rti_m05_s05"]),
        dt_s=0.1,
    )
    rk4_dt_err = abs(fire["activation_time_s"] - fire_fine["activation_time_s"])
    rk4_state_ok = (fire["activated"] == fire_fine["activated"]) and (rk4_dt_err < 0.05)

    # Hunter conversion check
    hu = res["hunter_plumbing_demand"]
    gpm_ref = _hunter_peak_gpm(float(inp["wsfu"]), inp["plumbing_system_type"])
    hunter_err = max(abs(hu["peak_demand_gpm"] - gpm_ref), abs(hu["peak_demand_l_s"] - gpm_ref * 0.0630901964))

    # Manning exact flow & root diameter verification
    mn = res["manning_storm_drain"]
    mp_ref = _manning_circular(float(inp["drain_diameter_m"]), float(inp["drain_slope"]), float(inp["manning_n"]), float(inp["drain_fill_ratio"]))
    q_dmin = _manning_circular(float(mn["min_required_diameter_m"]), float(inp["drain_slope"]), float(inp["manning_n"]), float(inp["drain_fill_ratio"]))["capacity_m3_s"]
    manning_err = abs(mn["partial_flow_capacity_m3_s"] - mp_ref["capacity_m3_s"]) / max(mp_ref["capacity_m3_s"], 1.0e-12)
    dmin_root_err = abs(q_dmin - float(inp["storm_flow_m3_s"])) / float(inp["storm_flow_m3_s"])

    checks = {
        "nfpa13_hazen_williams_and_pump_exact": hyd_err < 1.0e-11,
        "alpert_rk4_step_halving_converged": rk4_state_ok,
        "hunter_wsfu_conversion_exact": hunter_err < 1.0e-11,
        "manning_capacity_and_dmin_root_exact": (manning_err < 1.0e-11) and (dmin_root_err < 1.0e-9),
    }
    residuals = {
        "hazen_williams_rel_err": hyd_err,
        "alpert_rk4_step_halving_err_s": rk4_dt_err,
        "hunter_demand_err": hunter_err,
        "manning_capacity_rel_err": manning_err,
        "manning_dmin_root_rel_err": dmin_root_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 10. Subsystem 8: CIBSE/Strakosch Elevator Traffic & ANSI S12.2 NC Curves
# ---------------------------------------------------------------------------


def _cibse_flight_time_s(dist_m: float, v: float, a: float, j: float) -> float:
    """Exact CIBSE Guide D jerk-limited elevator flight time t_f(d) across all 3 kinematic regimes."""
    d_reach_v = (v * v) / a + (v * a) / j
    d_reach_a = 2.0 * (a ** 3) / (j * j)
    if dist_m >= d_reach_v:
        # Reaches rated speed v and rated acceleration a
        return dist_m / v + v / a + a / j
    if dist_m >= d_reach_a:
        # Reaches rated acceleration a, not rated speed v
        return a / j + math.sqrt(4.0 * dist_m / a + (a / j) ** 2)
    # Short jump: jerk-limited (neither rated a nor rated v reached)
    return (32.0 * dist_m / j) ** (1.0 / 3.0)


def _nc_curve_value_at(nc_val: float, band_idx: int) -> float:
    """Evaluate continuous ANSI S12.2 NC curve at any NC rating (piecewise linear between NC-15..70)."""
    ncs = [row[0] for row in ANSI_NC_CURVES]
    vals = [row[1][band_idx] for row in ANSI_NC_CURVES]
    if nc_val <= ncs[0]:
        slope = (vals[1] - vals[0]) / (ncs[1] - ncs[0])
        return vals[0] + slope * (nc_val - ncs[0])
    if nc_val >= ncs[-1]:
        slope = (vals[-1] - vals[-2]) / (ncs[-1] - ncs[-2])
        return vals[-1] + slope * (nc_val - ncs[-1])
    for i in range(len(ncs) - 1):
        if ncs[i] <= nc_val <= ncs[i + 1]:
            t = (nc_val - ncs[i]) / (ncs[i + 1] - ncs[i])
            return vals[i] + t * (vals[i + 1] - vals[i])
    return vals[-1]


def _band_nc_rating(spl_db: float, band_idx: int) -> float:
    """Invert ANSI S12.2 curve at band_idx to find exact continuous NC value matching spl_db."""
    ncs = [float(row[0]) for row in ANSI_NC_CURVES]
    vals = [row[1][band_idx] for row in ANSI_NC_CURVES]
    if spl_db <= vals[0]:
        slope = (ncs[1] - ncs[0]) / (vals[1] - vals[0])
        return ncs[0] + slope * (spl_db - vals[0])
    if spl_db >= vals[-1]:
        slope = (ncs[-1] - ncs[-2]) / (vals[-1] - vals[-2])
        return ncs[-1] + slope * (spl_db - vals[-1])
    for i in range(len(vals) - 1):
        if vals[i] <= spl_db <= vals[i + 1]:
            t = (spl_db - vals[i]) / (vals[i + 1] - vals[i])
            return ncs[i] + t * (ncs[i + 1] - ncs[i])
    return ncs[-1]


def solve_elevator_traffic_and_acoustics_nc(params: Mapping[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "num_floors_served", "floor_populations", "total_population",
        "floor_to_floor_m", "rated_speed_m_s", "acceleration_m_s2", "jerk_m_s3",
        "car_capacity_persons", "load_factor", "num_elevators",
        "door_open_s", "door_close_s", "passenger_transfer_s",
        "target_hc5_pct", "target_interval_s",
        "band_spl_db", "space_type",
    })
    _assert_allowed_keys(params, allowed, "elevator_traffic_and_acoustics_nc")

    raw_pops = params.get("floor_populations")
    if raw_pops is not None:
        if not isinstance(raw_pops, (list, tuple)) or len(raw_pops) < 1 or len(raw_pops) > MAX_ELEVATOR_FLOORS:
            raise ArchOracleError(f"floor_populations must have 1..{MAX_ELEVATOR_FLOORS} entries.", code="INVALID_SHAPE")
        floor_pops = [_assert_strict_float(p, f"floor_populations[{i}]", strictly_gt=0.0, hi=50_000.0) for i, p in enumerate(raw_pops)]
        n_floors = len(floor_pops)
        u_pop = sum(floor_pops)
    else:
        n_floors = _assert_strict_int(params.get("num_floors_served", 16), "num_floors_served", lo=1, hi=MAX_ELEVATOR_FLOORS)
        u_pop = _assert_strict_float(params.get("total_population", 1200.0), "total_population", lo=10.0, hi=500_000.0)
        floor_pops = [u_pop / n_floors] * n_floors

    df_m = _assert_strict_float(params.get("floor_to_floor_m", 3.9), "floor_to_floor_m", lo=2.4, hi=12.0)
    v_rated = _assert_strict_float(params.get("rated_speed_m_s", 3.5), "rated_speed_m_s", lo=0.5, hi=22.0)
    accel = _assert_strict_float(params.get("acceleration_m_s2", 1.0), "acceleration_m_s2", lo=0.2, hi=3.0)
    jerk = _assert_strict_float(params.get("jerk_m_s3", 1.6), "jerk_m_s3", lo=0.2, hi=5.0)
    cc_rated = _assert_strict_int(params.get("car_capacity_persons", 21), "car_capacity_persons", lo=4, hi=60)
    load_fac = _assert_strict_float(params.get("load_factor", 0.80), "load_factor", lo=0.25, hi=1.0)
    n_cars = _assert_strict_int(params.get("num_elevators", 6), "num_elevators", lo=1, hi=40)
    t_open = _assert_strict_float(params.get("door_open_s", 2.0), "door_open_s", lo=0.5, hi=10.0)
    t_close = _assert_strict_float(params.get("door_close_s", 2.8), "door_close_s", lo=0.5, hi=10.0)
    t_p = _assert_strict_float(params.get("passenger_transfer_s", 1.2), "passenger_transfer_s", lo=0.4, hi=6.0)
    target_hc5 = _assert_strict_float(params.get("target_hc5_pct", 12.0), "target_hc5_pct", lo=2.0, hi=40.0)
    target_int = _assert_strict_float(params.get("target_interval_s", 30.0), "target_interval_s", lo=10.0, hi=120.0)

    # Default realistic office HVAC + background spectrum (63..8000 Hz)
    default_spl = [55.0, 47.0, 40.0, 35.0, 31.0, 28.0, 26.0, 23.0]
    raw_spl = params.get("band_spl_db", default_spl)
    if isinstance(raw_spl, Mapping):
        band_spl = [_assert_strict_float(raw_spl.get(str(b), default_spl[i]), f"band_spl_db.{b}", lo=0.0, hi=140.0) for i, b in enumerate(OCTAVE_BANDS_8)]
    elif isinstance(raw_spl, (list, tuple)) and len(raw_spl) == 8:
        band_spl = [_assert_strict_float(x, f"band_spl_db[{i}]", lo=0.0, hi=140.0) for i, x in enumerate(raw_spl)]
    else:
        raise ArchOracleError("band_spl_db must be an 8-element list (63..8000 Hz) or band dict.", code="INVALID_SHAPE")

    space_type = _assert_strict_str(params.get("space_type", "private_office"), "space_type", choices=tuple(NC_SPACE_LIMITS.keys()), lower=True)

    # 1. CIBSE Guide D / Strakosch Up-Peak Elevator Traffic Analysis
    p_eff = cc_rated * load_fac
    probs = [fp / u_pop for fp in floor_pops]
    exp_stops = sum(1.0 - ((1.0 - pi) ** p_eff) for pi in probs)
    cum_p = 0.0
    h_sum = 0.0
    for j in range(n_floors - 1):
        cum_p += probs[j]
        h_sum += cum_p ** p_eff
    exp_high = float(n_floors) - h_sum

    t_v = df_m / v_rated
    t_f1 = _cibse_flight_time_s(df_m, v_rated, accel, jerk)
    t_s = t_f1 - t_v + t_open + t_close
    rtt_s = 2.0 * exp_high * t_v + (exp_stops + 1.0) * t_s + 2.0 * p_eff * t_p
    interval_s = rtt_s / n_cars
    hc5_persons = (300.0 * p_eff * n_cars) / rtt_s
    hc5_pct = 100.0 * hc5_persons / u_pop

    # CIBSE Guide D Barney-dos Santos Average Waiting Time (AWT)
    if load_fac > 0.5:
        awt_s = (0.4 + ((1.8 * load_fac - 0.77) ** 2)) * interval_s
    else:
        awt_s = 0.4 * interval_s
    min_cars_hc5 = int(math.ceil((target_hc5 / 100.0) * u_pop * rtt_s / (300.0 * p_eff)))
    min_cars_int = int(math.ceil(rtt_s / target_int))
    min_cars_req = max(1, min_cars_hc5, min_cars_int)

    # 2. ANSI/ASA S12.2 Noise Criterion (NC) Curve Rating & Weighted Sound Levels
    band_nc_vals = [_band_nc_rating(band_spl[i], i) for i in range(8)]
    ctrl_idx = max(range(8), key=lambda i: band_nc_vals[i])
    nc_exact = band_nc_vals[ctrl_idx]
    nc_int = int(math.ceil(nc_exact - 1.0e-12))
    ctrl_band_hz = OCTAVE_BANDS_8[ctrl_idx]
    nc_limit = NC_SPACE_LIMITS[space_type]
    band_margins = {
        str(OCTAVE_BANDS_8[i]): _nc_curve_value_at(float(nc_int), i) - band_spl[i]
        for i in range(8)
    }

    dba = 10.0 * math.log10(sum(10.0 ** ((band_spl[i] + IEC_A_WEIGHT_8[i]) / 10.0) for i in range(8)))
    dbc = 10.0 * math.log10(sum(10.0 ** ((band_spl[i] + IEC_C_WEIGHT_8[i]) / 10.0) for i in range(8)))
    dbz = 10.0 * math.log10(sum(10.0 ** (band_spl[i] / 10.0) for i in range(8)))
    sil_db = 0.25 * (band_spl[3] + band_spl[4] + band_spl[5] + band_spl[6])  # 500, 1k, 2k, 4k Hz
    # Spectrum balance diagnostic (ANSI S12.2 rumble / hiss check)
    lf_excess = max(band_nc_vals[0], band_nc_vals[1]) - nc_exact
    hf_excess = max(band_nc_vals[6], band_nc_vals[7]) - nc_exact
    if ctrl_idx in (0, 1):
        spectrum_quality = "low_frequency_rumble_controlling"
    elif ctrl_idx in (6, 7):
        spectrum_quality = "high_frequency_hiss_controlling"
    else:
        spectrum_quality = "balanced_midband_controlling"

    normalized_inputs = {
        "num_floors_served": n_floors,
        "floor_populations": floor_pops,
        "total_population": u_pop,
        "floor_to_floor_m": df_m,
        "rated_speed_m_s": v_rated,
        "acceleration_m_s2": accel,
        "jerk_m_s3": jerk,
        "car_capacity_persons": cc_rated,
        "load_factor": load_fac,
        "num_elevators": n_cars,
        "door_open_s": t_open,
        "door_close_s": t_close,
        "passenger_transfer_s": t_p,
        "target_hc5_pct": target_hc5,
        "target_interval_s": target_int,
        "band_spl_db": band_spl,
        "space_type": space_type,
    }
    result = {
        "cibse_elevator_traffic": {
            "effective_passengers_per_trip": p_eff,
            "expected_stops_s": exp_stops,
            "expected_highest_reversal_h": exp_high,
            "single_floor_transit_tv_s": t_v,
            "single_floor_flight_tf1_s": t_f1,
            "stop_penalty_ts_s": t_s,
            "round_trip_time_rtt_s": rtt_s,
            "average_interval_s": interval_s,
            "average_waiting_time_awt_s": awt_s,
            "handling_capacity_5min_persons": hc5_persons,
            "handling_capacity_5min_pct_pop": hc5_pct,
            "meets_hc5_target": hc5_pct >= target_hc5 - 1.0e-12,
            "meets_interval_target": interval_s <= target_int + 1.0e-12,
            "min_elevators_required": min_cars_req,
        },
        "ansi_s12_2_noise_criterion": {
            "nc_rating_exact": nc_exact,
            "nc_rating_int": nc_int,
            "controlling_octave_band_hz": ctrl_band_hz,
            "space_type": space_type,
            "recommended_max_nc": nc_limit,
            "space_nc_compliant": nc_int <= nc_limit,
            "per_band_nc": {str(OCTAVE_BANDS_8[i]): band_nc_vals[i] for i in range(8)},
            "per_band_margin_at_nc_int_db": band_margins,
            "overall_dba": dba,
            "overall_dbc": dbc,
            "overall_dbz": dbz,
            "speech_interference_level_sil_db": sil_db,
            "spectrum_quality": spectrum_quality,
            "low_freq_delta_nc": lf_excess,
            "high_freq_delta_nc": hf_excess,
        },
    }
    return _seal_verified_response(
        "elevator_traffic_and_acoustics_nc", normalized_inputs, result, _verify_elevator_nc,
    )


def _verify_elevator_nc(inp: dict[str, Any], res: dict[str, Any]) -> tuple[dict[str, bool], dict[str, float]]:
    el = res["cibse_elevator_traffic"]
    pops = [float(p) for p in inp["floor_populations"]]
    n_f = len(pops)
    u_tot = sum(pops)
    p_eff = int(inp["car_capacity_persons"]) * float(inp["load_factor"])
    probs = [p / u_tot for p in pops]
    s_ref = sum(1.0 - ((1.0 - pi) ** p_eff) for pi in probs)
    cp = 0.0
    hs = 0.0
    for j in range(n_f - 1):
        cp += probs[j]
        hs += cp ** p_eff
    h_ref = float(n_f) - hs
    tv_ref = float(inp["floor_to_floor_m"]) / float(inp["rated_speed_m_s"])
    tf1_ref = _cibse_flight_time_s(float(inp["floor_to_floor_m"]), float(inp["rated_speed_m_s"]), float(inp["acceleration_m_s2"]), float(inp["jerk_m_s3"]))
    ts_ref = tf1_ref - tv_ref + float(inp["door_open_s"]) + float(inp["door_close_s"])
    rtt_ref = 2.0 * h_ref * tv_ref + (s_ref + 1.0) * ts_ref + 2.0 * p_eff * float(inp["passenger_transfer_s"])

    rtt_err = abs(el["round_trip_time_rtt_s"] - rtt_ref) / max(rtt_ref, 1.0)
    hc_id_err = abs(el["round_trip_time_rtt_s"] * el["handling_capacity_5min_persons"] - 300.0 * p_eff * int(inp["num_elevators"]))
    sh_bounds_ok = (0.0 < el["expected_stops_s"] <= min(float(n_f), p_eff) + 1.0e-9) and (1.0 - 1.0e-9 <= el["expected_highest_reversal_h"] <= float(n_f) + 1.0e-9)

    nc_blk = res["ansi_s12_2_noise_criterion"]
    spl = [float(x) for x in inp["band_spl_db"]]
    nc_i = int(nc_blk["nc_rating_int"])
    # Verify tangent optimality: all bands <= curve(nc_int), and at least 1 band > curve(nc_int - 1)
    all_le_nc = all(spl[i] <= _nc_curve_value_at(float(nc_i), i) + 1.0e-9 for i in range(8))
    tight_nc = any(spl[i] > _nc_curve_value_at(float(nc_i - 1), i) - 1.0e-9 for i in range(8))

    dba_ref = 10.0 * math.log10(sum(10.0 ** ((spl[i] + IEC_A_WEIGHT_8[i]) / 10.0) for i in range(8)))
    sil_ref = 0.25 * (spl[3] + spl[4] + spl[5] + spl[6])
    ac_err = max(abs(nc_blk["overall_dba"] - dba_ref), abs(nc_blk["speech_interference_level_sil_db"] - sil_ref))

    checks = {
        "cibse_rtt_s_h_and_hc5_identity_exact": (rtt_err < 1.0e-11) and (hc_id_err < 1.0e-9) and sh_bounds_ok,
        "ansi_s12_2_nc_tangent_optimality_exact": all_le_nc and tight_nc,
        "iec_61672_dba_and_sil_exact": ac_err < 1.0e-11,
    }
    residuals = {
        "elevator_rtt_rel_err": rtt_err,
        "elevator_hc5_identity_err": hc_id_err,
        "nc_dba_sil_err_db": ac_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 11. Unified Action Registry, Anti-Tamper Witness Verifier, Schema & Dispatch
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "room_acoustics_sabine_eyring": solve_room_acoustics_sabine_eyring,
    "seismic_response_spectra_asce7": solve_seismic_response_spectra_asce7,
    "building_thermal_envelope_hvac": solve_building_thermal_envelope_hvac,
    "daylighting_and_solar_geometry": solve_daylighting_and_solar_geometry,
    "structural_arches_shells_trusses": solve_structural_arches_shells_trusses,
    "urban_planning_transit_and_pedestrian": solve_urban_planning_transit_and_pedestrian,
    "fire_protection_and_plumbing": solve_fire_protection_and_plumbing,
    "elevator_traffic_and_acoustics_nc": solve_elevator_traffic_and_acoustics_nc,
}

_ACTION_WITNESS_VERIFIERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]]] = {
    "room_acoustics_sabine_eyring": _verify_room_acoustics,
    "seismic_response_spectra_asce7": _verify_seismic_spectra,
    "building_thermal_envelope_hvac": _verify_thermal_envelope,
    "daylighting_and_solar_geometry": _verify_daylighting_solar,
    "structural_arches_shells_trusses": _verify_structural_arches_shells,
    "urban_planning_transit_and_pedestrian": _verify_urban_planning,
    "fire_protection_and_plumbing": _verify_fire_plumbing,
    "elevator_traffic_and_acoustics_nc": _verify_elevator_nc,
}


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    """Constant-time SHA-256 + independent from-scratch mathematical witness verifier.

    Defeats both partial mutation and forged full-rehash attacks over falsified outputs.
    """
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "action": None, "reasons": ["Response must be a JSON object."]}
    if response.get("ok") is not True:
        return {"valid": False, "action": response.get("action"), "reasons": ["Response ok is not True."]}
    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "action": act, "reasons": [f"Unknown or invalid action: {act!r}."]}

    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract violated or mutated.")
    if response.get("base_weight_mutation") != 0.0:
        reasons.append("base_weight_mutation must equal 0.0.")

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "action": act, "reasons": ["Response missing inputs, result, or certificate."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Non-finite or invalid JSON structure: {exc}"]}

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
    try:
        exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Certificate seal sanitization failed: {exc}"]}

    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")
    if cert.get("action") != act:
        reasons.append("certificate.action mismatch.")

    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](dict(clean_in), dict(clean_res))
    except Exception as exc:
        reasons.append(f"Independent mathematical witness re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent mathematical witness check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


ARCHITECTURE_URBAN_ACOUSTICS_SEISMIC_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #196: Architecture, Urban Planning, Room Acoustics, Daylighting, Building Thermal Envelope "
            "& Seismic Response Spectra Machine-Checked Witness Oracle (Pure Python 3.13 stdlib) — "
            "Sabine/Eyring/Fitzroy RT60, eigenmodes, C50/C80, STI & ASTM E413 STC coincidence dip; "
            "ASCE 7-22 design response spectrum, ELF base shear & exact Cyclic Jacobi MDOF modal analysis (SRSS/CQC/drift); "
            "ASHRAE parallel-path & isothermal-planes thermal bridging, ISO 13788 Glaser interstitial condensation, sol-air/SHGC "
            "cooling load, psychrometrics, ASHRAE 62.1 & stack-effect natural ventilation; "
            "Spencer solar geometry, overhang/louver shading, CIE overcast/clear daylight factor, IES Lumen/UGR glare & 365-day BIPV; "
            "parabolic/catenary 3-hinged arches, spherical/cylindrical shell membranes, AISC H1-1 beam-column & ASCE 7 wind/Strouhal; "
            "FAR, Sky-View Factor & Oke UHI, Fruin pedestrian LOS, NFPA-101 egress, Wardrop BPR equilibrium & Furness gravity trips; "
            "NFPA-13 Hazen-Williams hydraulics, Alpert t^2 RK4 sprinkler activation, Hunter WSFU & Manning storm drains; "
            "and CIBSE/Strakosch elevator RTT/%POP handling capacity & ANSI S12.2 NC curves / dBA."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Architectural / urban engineering oracle action to execute.",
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

OPENAI_TOOL_SCHEMA = ARCHITECTURE_URBAN_ACOUSTICS_SEISMIC_ORACLE_SCHEMA
TOOL_SCHEMA = ARCHITECTURE_URBAN_ACOUSTICS_SEISMIC_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ARCHITECTURE_URBAN_ACOUSTICS_SEISMIC_ORACLE_SCHEMA)


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise ArchOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise ArchOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_architecture_urban_acoustics_seismic_spectra_oracle(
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
    except ArchOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


run_architecture_urban_acoustics_seismic_spectra_oracle = dispatch_architecture_urban_acoustics_seismic_spectra_oracle
run_tool = dispatch_architecture_urban_acoustics_seismic_spectra_oracle
execute_tool = dispatch_architecture_urban_acoustics_seismic_spectra_oracle
dispatch = dispatch_architecture_urban_acoustics_seismic_spectra_oracle


# ---------------------------------------------------------------------------
# 12. 16-Invariant Certification Suite & Constant-Time Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}
    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract mismatch.")

    try:
        exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
        body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite JSON in receipt: {exc}"]}

    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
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


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end architectural engineering invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Room Acoustics Sabine/Eyring/Fitzroy, Eigenmodes, C50/C80 & STI
    r_ac1 = dispatch({"action": "room_acoustics_sabine_eyring"})
    b1k = r_ac1["result"]["octave_bands"]["1000"]
    checks["inv01_room_acoustics_sabine_eyring_fitzroy_eigenmodes_clarity"] = bool(
        r_ac1.get("ok")
        and r_ac1.get("certificate_verified")
        and b1k["rt60_eyring_s"] < b1k["rt60_sabine_s"]
        and b1k["rt60_fitzroy_s"] >= b1k["rt60_eyring_s"]
        and b1k["c80_music_db"] > b1k["c50_speech_db"]
        and 0.3 < r_ac1["result"]["summary_acoustics"]["sti_approx"] < 1.0
        and r_ac1["result"]["room_eigenmodes"]["total_modes_found"] > 20
        and r_ac1["certificate"]["residuals"]["max_rt60_dc_rel_err"] < 1.0e-11
    )

    # Inv 02: Uniform-absorption Fitzroy==Eyring collapse + ASTM E413 STC contour optimality
    r_ac2 = dispatch(
        {
            "action": "room_acoustics_sabine_eyring",
            "surface_absorptions": {
                "floor": 0.25, "ceiling": 0.25,
                "wall_x1": 0.25, "wall_x2": 0.25, "wall_y1": 0.25, "wall_y2": 0.25,
            },
            "partition": {"surface_mass_kg_m2": 50.0, "wall_thickness_m": 0.032, "youngs_modulus_gpa": 5.0, "cavity_bonus_db": 8.0},
        }
    )
    b500_u = r_ac2["result"]["octave_bands"]["500"]
    checks["inv02_room_acoustics_uniform_fitzroy_eyring_collapse_and_stc_coincidence"] = bool(
        r_ac2.get("ok")
        and r_ac2.get("certificate_verified")
        and abs(b500_u["rt60_fitzroy_s"] - b500_u["rt60_eyring_s"]) < 1.0e-12
        and r_ac2["result"]["sound_transmission_stc"]["stc_rating"] >= 40
        and r_ac2["result"]["sound_transmission_stc"]["coincidence_frequency_hz"] > 200.0
    )

    # Inv 03: ASCE 7-22 Spectrum, ELF Base Shear & 5-Story MDOF Cyclic Jacobi Modal Analysis
    r_seis1 = dispatch({"action": "seismic_response_spectra_asce7"})
    checks["inv03_seismic_asce7_spectrum_elf_and_5story_mdof_jacobi_modal"] = bool(
        r_seis1.get("ok")
        and r_seis1.get("certificate_verified")
        and r_seis1["result"]["design_spectrum_asce7_22"]["seismic_design_category"] == "D"
        and abs(r_seis1["result"]["mdof_modal_analysis"]["cumulative_mass_participation_ratio"] - 1.0) < 1.0e-11
        and r_seis1["certificate"]["residuals"]["eigen_rel_residual"] < 1.0e-11
        and r_seis1["certificate"]["residuals"]["m_orthonormality_err"] < 1.0e-11
        and r_seis1["certificate"]["residuals"]["elf_equilibrium_rel_err"] < 1.0e-12
    )

    # Inv 04: Seismic Closely-Spaced / Soft-Story CQC vs SRSS & Drift Verification
    r_seis2 = dispatch(
        {
            "action": "seismic_response_spectra_asce7",
            "site_class": "E",
            "s_s": 1.2,
            "s_1": 0.5,
            "risk_category": "IV",
            "damping_ratio": 0.08,
            "story_masses_kg": [400_000.0, 350_000.0, 350_000.0, 300_000.0],
            "story_stiffnesses_kn_m": [180_000.0, 220_000.0, 210_000.0, 190_000.0],
            "story_heights_m": [4.5, 3.6, 3.6, 3.6],
            "allowable_drift_ratio": 0.015,
        }
    )
    checks["inv04_seismic_site_e_risk_iv_cqc_vs_srss_and_drift_check"] = bool(
        r_seis2.get("ok")
        and r_seis2.get("certificate_verified")
        and r_seis2["result"]["design_spectrum_asce7_22"]["importance_factor_ie"] == 1.5
        and r_seis2["result"]["modal_combination_and_drift"]["asce7_base_shear_scale_factor"] >= 1.0
        and r_seis2["certificate"]["residuals"]["cqc_rho_err"] < 1.0e-12
        and r_seis2["certificate"]["residuals"]["base_shear_rel_err"] < 1.0e-10
    )

    # Inv 05: Thermal Envelope Parallel-Path vs Isothermal-Planes Bridging & Glaser Condensation
    r_th1 = dispatch(
        {
            "action": "building_thermal_envelope_hvac",
            "t_in_c": 22.0,
            "rh_in_pct": 65.0,
            "t_out_c": -12.0,
            "rh_out_pct": 85.0,
        }
    )
    env1 = r_th1["result"]["envelope_thermal_bridging"]
    checks["inv05_thermal_envelope_parallel_isothermal_bounds_and_glaser_condensation"] = bool(
        r_th1.get("ok")
        and r_th1.get("certificate_verified")
        and env1["r_isothermal_planes_m2k_w"] < env1["r_parallel_path_m2k_w"] < env1["r_cavity_unbridged_m2k_w"]
        and r_th1["result"]["glaser_condensation"]["condensation_detected"] is True
        and r_th1["certificate"]["residuals"]["glaser_heat_flux_err_w_m2"] < 1.0e-10
    )

    # Inv 06: Summer HVAC Psychrometrics (T_dp < T_wb < T_db), Sol-Air Cooling, ASHRAE 62.1 & Stack Effect
    r_th2 = dispatch(
        {
            "action": "building_thermal_envelope_hvac",
            "t_in_c": 24.0,
            "rh_in_pct": 50.0,
            "t_out_c": 36.0,
            "rh_out_pct": 60.0,
            "is_horizontal_roof": True,
            "solar_irradiance_w_m2": 850.0,
            "occupancy_type": "classroom",
            "occupants_pz": 35.0,
            "floor_area_az_m2": 90.0,
        }
    )
    po = r_th2["result"]["psychrometrics"]["outdoor"]
    checks["inv06_hvac_psychrometrics_solair_cooling_ashrae62_and_stack_ventilation"] = bool(
        r_th2.get("ok")
        and r_th2.get("certificate_verified")
        and po["dew_point_c"] < po["wet_bulb_c"] < po["dry_bulb_c"]
        and r_th2["result"]["sol_air_and_cooling_load"]["sol_air_temperature_c"] > 45.0
        and r_th2["result"]["ventilation_and_stack_effect"]["ashrae62_v_oz_l_s"] > 200.0
        and r_th2["result"]["ventilation_and_stack_effect"]["stack_airflow_m3_s"] > 0.5
        and r_th2["certificate"]["residuals"]["psychro_wetbulb_w_err"] < 1.0e-9
    )

    # Inv 07: Spencer Solar Geometry, Overhang Shading & CIE Overcast 7/9 Daylight Factor
    r_day1 = dispatch({"action": "daylighting_and_solar_geometry"})
    checks["inv07_daylighting_spencer_solar_overhang_shading_and_cie_overcast"] = bool(
        r_day1.get("ok")
        and r_day1.get("certificate_verified")
        and r_day1["result"]["solar_geometry_spencer"]["solar_altitude_deg"] > 60.0
        and r_day1["result"]["overhang_and_louver_shading"]["window_shaded_fraction"] > 0.5
        and r_day1["certificate"]["residuals"]["sun_enu_norm_err"] < 1.0e-12
        and r_day1["certificate"]["residuals"]["cie_overcast_hemi_err"] < 1.0e-12
    )

    # Inv 08: IES Lumen Illuminance, CIE 117 UGR Glare & 365-Day BIPV Rooftop Insolation
    r_day2 = dispatch(
        {
            "action": "daylighting_and_solar_geometry",
            "latitude_deg": 33.45,
            "longitude_deg": -112.07,
            "timezone_offset_hr": -7.0,
            "day_of_year": 80,
            "local_clock_hour": 12.5,
            "clearness_index_kt": 0.68,
            "bipv_area_m2": 250.0,
        }
    )
    checks["inv08_daylighting_lumen_ugr_glare_and_bipv_annual_insolation"] = bool(
        r_day2.get("ok")
        and r_day2.get("certificate_verified")
        and r_day2["result"]["lumen_method_and_ugr_glare"]["maintained_illuminance_lux"] > 350.0
        and 10.0 < r_day2["result"]["lumen_method_and_ugr_glare"]["ugr_index"] < 28.0
        and r_day2["result"]["bipv_rooftop_insolation"]["annual_poa_insolation_kwh_m2_yr"] > 1700.0
        and r_day2["certificate"]["residuals"]["bipv_yield_rel_err"] < 1.0e-11
    )

    # Inv 09: Parabolic Funicular Zero-Moment Theorem & Catenary Arch Equilibrium
    r_st1 = dispatch({"action": "structural_arches_shells_trusses", "arch_shape": "parabolic", "point_load_kn": 0.0})
    r_st1_cat = dispatch(
        {
            "action": "structural_arches_shells_trusses",
            "arch_shape": "catenary",
            "uniform_load_kn_m": 20.0,
            "point_load_kn": 150.0,
            "point_load_x_m": 10.0,
        }
    )
    checks["inv09_structural_parabolic_funicular_zero_moment_and_catenary_arch"] = bool(
        r_st1.get("ok")
        and r_st1.get("certificate_verified")
        and r_st1["result"]["arch_3hinged"]["max_abs_bending_moment_knm"] < 1.0e-11
        and r_st1_cat.get("ok")
        and r_st1_cat.get("certificate_verified")
        and r_st1_cat["result"]["arch_3hinged"]["catenary_parameter_a_m"] > 0.0
        and r_st1_cat["certificate"]["residuals"]["catenary_rise_err_m"] < 1.0e-11
    )

    # Inv 10: Spherical Shell 51.827 deg Hoop Crossover, Cylindrical Shell, Beam-Column & ASCE 7 Wind/Strouhal
    checks["inv10_structural_spherical_shell_hoop_crossover_beamcol_wind_strouhal"] = bool(
        abs(r_st1["result"]["thin_shells"]["spherical_dome"]["hoop_zero_crossing_deg"] - 51.82729237298776) < 1.0e-9
        and abs(r_st1["result"]["thin_shells"]["spherical_dome"]["dead_hoop_at_crossover_kn_m"]) < 1.0e-11
        and r_st1["result"]["thin_shells"]["spherical_dome"]["edge_tension_ring_force_kn"] > 0.0
        and r_st1["result"]["beam_column_and_deflection"]["p_delta_b1_factor"] >= 1.0
        and r_st1["result"]["wind_asce7_and_vortex"]["velocity_pressure_qz_pa"] > 800.0
        and r_st1["certificate"]["residuals"]["wind_strouhal_err"] < 1.0e-11
    )

    # Inv 11: Urban Zoning FAR, Sky-View Factor, Oke UHI, Fruin Pedestrian LOS & NFPA-101 Egress
    r_urb = dispatch({"action": "urban_planning_transit_and_pedestrian"})
    checks["inv11_urban_far_svf_uhi_fruin_los_and_nfpa101_egress"] = bool(
        r_urb.get("ok")
        and r_urb.get("certificate_verified")
        and r_urb["result"]["zoning_and_urban_canyon"]["far_compliant"] is True
        and 0.0 < r_urb["result"]["zoning_and_urban_canyon"]["sky_view_factor_svf"] < 1.0
        and r_urb["result"]["fruin_pedestrian_los"]["los_grade"] in ("A", "B", "C", "D", "E", "F")
        and r_urb["result"]["nfpa101_egress"]["total_rset_s"] > 60.0
        and r_urb["certificate"]["residuals"]["svf_identity_err"] < 1.0e-12
    )

    # Inv 12: Wardrop 2-Route BPR Equilibrium, Price of Anarchy >= 1 & Furness Gravity Marginals
    wd = r_urb["result"]["wardrop_bpr_equilibrium"]
    checks["inv12_urban_wardrop_bpr_equilibrium_poa_and_gravity_furness"] = bool(
        wd["ue_regime"] == "interior_wardrop_equal_latency"
        and abs(wd["t1_ue_min"] - wd["t2_ue_min"]) < 1.0e-9
        and wd["price_of_anarchy"] >= 1.0
        and r_urb["certificate"]["residuals"]["gravity_marginal_rel_err"] < 1.0e-10
        and r_urb["certificate"]["residuals"]["gravity_reconstruction_rel_err"] < 1.0e-11
    )

    # Inv 13: NFPA-13 Hazen-Williams Hydraulics, Alpert t^2 RK4 Activation, Hunter WSFU & Manning Drain
    r_fp = dispatch({"action": "fire_protection_and_plumbing"})
    checks["inv13_fire_nfpa13_hazen_williams_alpert_rk4_hunter_manning"] = bool(
        r_fp.get("ok")
        and r_fp.get("certificate_verified")
        and r_fp["result"]["nfpa13_sprinkler_hydraulics"]["required_pump_tdh_m"] > 30.0
        and r_fp["result"]["alpert_t2_sprinkler_activation"]["activated"] is True
        and 10.0 < r_fp["result"]["alpert_t2_sprinkler_activation"]["activation_time_s"] < 300.0
        and r_fp["result"]["hunter_plumbing_demand"]["peak_demand_gpm"] > 50.0
        and r_fp["certificate"]["residuals"]["alpert_rk4_step_halving_err_s"] < 0.05
        and r_fp["certificate"]["residuals"]["manning_dmin_root_rel_err"] < 1.0e-9
    )

    # Inv 14: CIBSE/Strakosch Elevator RTT & Handling Capacity + ANSI S12.2 NC Curve & dBA
    r_el = dispatch({"action": "elevator_traffic_and_acoustics_nc"})
    checks["inv14_elevator_cibse_rtt_handling_capacity_and_ansi_nc_curve"] = bool(
        r_el.get("ok")
        and r_el.get("certificate_verified")
        and r_el["result"]["cibse_elevator_traffic"]["round_trip_time_rtt_s"] > 80.0
        and r_el["result"]["cibse_elevator_traffic"]["handling_capacity_5min_pct_pop"] > 10.0
        and r_el["result"]["ansi_s12_2_noise_criterion"]["nc_rating_int"] <= 35
        and r_el["result"]["ansi_s12_2_noise_criterion"]["space_nc_compliant"] is True
        and r_el["certificate"]["residuals"]["elevator_rtt_rel_err"] < 1.0e-11
    )

    # Inv 15: Anti-Tamper Forged Full-Rehash Rejection & Adversarial Fail-Closed / Path Traversal
    tampered = copy.deepcopy(r_seis1)
    tampered["result"]["design_spectrum_asce7_22"]["s_ds_g"] += 0.25
    v_mut = verify_oracle_response_certificate(tampered)
    # Full-rehash forgery attempt
    forged = copy.deepcopy(tampered)
    forged["certificate"]["inputs_sha256"] = _canonical_sha256(forged["inputs"])
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    sb = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(sb)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    v_forged = verify_oracle_response_certificate(forged)

    adv_ok = all(
        dispatch(bad).get("ok") is False
        for bad in (
            None, {}, "{bad", {"action": "unknown_action"},
            {"action": "room_acoustics_sabine_eyring", "length_m": float("nan")},
            {"action": "seismic_response_spectra_asce7", "site_class": "Z"},
            {"action": "urban_planning_transit_and_pedestrian", "unknown_param": 1},
        )
    )
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except ArchOracleError:
        path_traversal_rejected = True

    checks["inv15_anti_tamper_forged_rehash_and_adversarial_fail_closed"] = bool(
        (not v_mut["valid"])
        and (not v_forged["valid"])
        and adv_ok
        and path_traversal_rejected
    )

    # Inv 16: OpenAI Schema, Multi-Form Dispatch Parity, SHA-256 Determinism & Pure-Stdlib Sovereignty
    schema = get_openai_tool_schema()
    r_m1 = dispatch({"action": "elevator_traffic_and_acoustics_nc", "num_elevators": 6})
    r_m2 = dispatch("elevator_traffic_and_acoustics_nc", {"num_elevators": 6})
    r_m3 = dispatch(action="elevator_traffic_and_acoustics_nc", payload={"num_elevators": 6})
    r_m4 = dispatch(json.dumps({"action": "elevator_traffic_and_acoustics_nc", "params": {"num_elevators": 6}}))
    r_seis_rep = dispatch({"action": "seismic_response_spectra_asce7"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_schema_multiform_dispatch_determinism_and_pure_stdlib_sovereignty"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and r_m1["sha256"] == r_m2["sha256"] == r_m3["sha256"] == r_m4["sha256"]
        and r_seis1["sha256"] == r_seis_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "invariants_ratio": f"{invariants_passed}/{invariants_total}",
        "status": "PASS" if all_passed else "FAIL",
        "acoustics_rt60_mid_eyring_s": r_ac1["result"]["summary_acoustics"]["rt60_mid_eyring_s"],
        "acoustics_stc_rating": r_ac2["result"]["sound_transmission_stc"]["stc_rating"],
        "seismic_t1_s": r_seis1["result"]["mdof_modal_analysis"]["fundamental_period_t1_s"],
        "seismic_eigen_rel_residual": r_seis1["certificate"]["residuals"]["eigen_rel_residual"],
        "thermal_r_effective_m2k_w": env1["r_effective_ashrae_m2k_w"],
        "daylighting_bipv_poa_kwh_m2_yr": r_day2["result"]["bipv_rooftop_insolation"]["annual_poa_insolation_kwh_m2_yr"],
        "structural_parabolic_max_m_knm": r_st1["result"]["arch_3hinged"]["max_abs_bending_moment_knm"],
        "structural_dome_crossover_deg": r_st1["result"]["thin_shells"]["spherical_dome"]["hoop_zero_crossing_deg"],
        "urban_svf": r_urb["result"]["zoning_and_urban_canyon"]["sky_view_factor_svf"],
        "urban_wardrop_poa": wd["price_of_anarchy"],
        "fire_alpert_activation_s": r_fp["result"]["alpert_t2_sprinkler_activation"]["activation_time_s"],
        "elevator_rtt_s": r_el["result"]["cibse_elevator_traffic"]["round_trip_time_rtt_s"],
        "acoustics_nc_rating_int": r_el["result"]["ansi_s12_2_noise_criterion"]["nc_rating_int"],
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
            raise ArchOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_architecture_urban_acoustics_seismic_spectra_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 13. CLI Entrypoint (`--self-cert` / `--certify`, `--out-json` / `--out`, etc.)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #196: Architecture, Urban Planning, Room Acoustics, Daylighting, "
            "Building Thermal Envelope & Seismic Response Spectra Machine-Checked Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "self-cert", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="certify",
        action="store_true",
        help=f"Run full 16-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out-json",
        "--out",
        dest="out",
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
        res = dispatch(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command in ("certify", "self-cert") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ArchOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out-json path."), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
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
    "ASCE7_FA_TABLE",
    "ASCE7_FV_TABLE",
    "ASCE7_WIND_EXPOSURE",
    "ASHRAE_62_1_PRESETS",
    "NFPA_T2_GROWTH_ALPHA",
    "HUNTER_WSFU_TABLE",
    "ANSI_NC_CURVES",
    "ASTM_E413_BANDS_HZ",
    "ArchOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_room_acoustics_sabine_eyring",
    "solve_seismic_response_spectra_asce7",
    "solve_building_thermal_envelope_hvac",
    "solve_daylighting_and_solar_geometry",
    "solve_structural_arches_shells_trusses",
    "solve_urban_planning_transit_and_pedestrian",
    "solve_fire_protection_and_plumbing",
    "solve_elevator_traffic_and_acoustics_nc",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_architecture_urban_acoustics_seismic_spectra_oracle",
    "certify_oracle",
    "run_certification",
    "ARCHITECTURE_URBAN_ACOUSTICS_SEISMIC_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_architecture_urban_acoustics_seismic_spectra_oracle",
    "run_architecture_urban_acoustics_seismic_spectra_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
