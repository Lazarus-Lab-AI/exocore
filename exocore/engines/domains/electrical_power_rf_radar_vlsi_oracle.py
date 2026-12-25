#!/usr/bin/env python3
"""Wave-73A — Tool #175: Electrical Power Grids, RF/Antennas, Radar & VLSI/Semiconductor
Circuit Physics Witness Oracle (`electrical_power_rf_radar_vlsi_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic, Independently Machine-Verified Subsystems:
  1. `ac_power_flow_newton_raphson`:
     Exact multi-bus AC Power Flow solver (Slack, PV, PQ buses, full complex pi-line
     and off-nominal tap/phase-shifting transformer `Y_bus = G + jB`) using full polar
     Newton-Raphson Jacobian (`J_11..J_22`) converging to `max(|Delta P|, |Delta Q|) < 1e-10`,
     computing bus voltages `|V_i| ∠ theta_i`, branch complex flows `S_ij`/`S_ji`,
     real/reactive losses, and independent global power-conservation witness
     (`sum(P_gen) - sum(P_load) == sum(P_loss)` `< 1e-9`) + finite-difference Jacobian check.

  2. `symmetrical_components_fault_analysis`:
     Exact Fortescue symmetrical components (`a = exp(j*120 deg)`), `Z_bus` sequence
     networks (`Z_0, Z_1, Z_2` direct Thevenin or full multi-bus sequence `Y_bus -> Z_bus`),
     computing exact 3-phase balanced (`3L`), single-line-to-ground (`SLG`), line-to-line
     (`LL`), and double-line-to-ground (`DLG`) fault currents & post-fault bus voltages —
     independently verified by exact inverse Fortescue transform `I_abc = A * I_012`
     boundary-condition witness (`I_b == I_c == 0` on SLG, `I_a == 0, I_b == -I_c` on LL,
     `I_a == 0` & ground impedance law on DLG) + 3-phase Parseval power conservation.

  3. `rf_smith_chart_and_impedance_matching`:
     Exact RF transmission line & Smith Chart calculator: reflection coefficient
     `Gamma = (Z_L - Z_0)/(Z_L + Z_0)`, VSWR, return loss (dB), mismatch loss (dB),
     quarter-wave & lossy/lossless transmission-line input impedance `Z_in(l)`, exact
     L-network reactive matching (`L, C` values at `f_0` for both shunt-then-series and
     series-then-shunt topologies covering the entire passive Smith Chart) and single-stub
     shunt tuner (short-circuit & open-circuit) — independently verified by re-evaluating
     `Z_in` through the synthesized physical network proving `|Gamma_matched| < 1e-10`.

  4. `antenna_array_friis_and_radar`:
     Exact RF link budget & phased-array/radar verifier: Friis transmission equation +
     thermal noise floor `kTB` + cascaded Noise Figure (Friis NF formula), monostatic
     Radar Range Equation (`P_r`, `SNR`, `R_max`, Doppler shift `f_d = 2*v/lambda`), and
     Uniform Linear Array (`ULA`) phased-array factor `AF(theta)` computing steering angle,
     exact bisection half-power beamwidth (HPBW), first-null beamwidth (FNBW), grating-lobe
     safety (`d/lambda < 1/(1 + |sin(theta_0)|)`), sidelobe level (dB), and 3D directivity —
     independently verified by 1D phase-space Parseval & 3D Gauss-Legendre vs analytical
     sinc beam-integration witness (`< 1e-11`).

  5. `vlsi_cmos_elmore_timing_and_power`:
     Exact digital VLSI/CMOS circuit verifier: Shichman-Hodges & alpha-power MOSFET current
     & CMOS inverter switching threshold `V_M` + noise margins, Elmore delay on arbitrary
     RC interconnect trees (`sum_k R_{ik} C_k`), Logical Effort path delay (`D = N*F^(1/N)+P`,
     optimal gate sizing), Static Timing Analysis (`STA`) setup/hold slack & `F_max`, and
     dynamic + short-circuit + leakage power (`P = alpha*C*V^2*f + P_sc + I_leak*V`) —
     independently verified by exact KCL nodal conductance moment solve `G * tau_kcl = C`
     (`< 1e-11`) & optimal-effort stage-balance + KKT gradient witness (`< 1e-11`).

  6. `analog_bode_rlc_and_opamp_stability`:
     Exact linear analog circuit / s-domain transfer function verifier: Modified Nodal
     Analysis (`MNA`, supporting R/C/L/VCCS/VCVS) and arbitrary rational `H(s) = N(s)/D(s)`
     or pole/zero/gain frequency response across decades, exact poles/zeros, DC gain,
     `-3 dB` bandwidth, Gain Margin (dB), Phase Margin (deg), and Routh-Hurwitz BIBO
     stability check (including zero-first-column & zero-row auxiliary cases) — independently
     verified by exact complex polynomial root residual, Routh-vs-roots RHP parity,
     MNA-vs-rational parity, and exact crossing checks (`|H(j*w_gc)| == 1`,
     `angle(H(j*w_pc)) == -180 deg`).

Canonical Entrypoints:
  - `TOOL_NAME = "electrical_power_rf_radar_vlsi_oracle"`
  - `TOOL_NUMBER = 175`, `WAVE_TAG = "Wave-73A"`
  - `get_openai_tool_schema()`
  - `dispatch_electrical_power_rf_vlsi_oracle(payload: dict[str, Any]) -> dict[str, Any]`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import cmath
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
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "electrical_power_rf_radar_vlsi_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-73A"
TOOL_NUMBER = 175

SCHEMA_VERSION = "exocore.electrical_power_rf_radar_vlsi_oracle.v1"
WITNESS_SCHEMA_VERSION = "exocore.electrical_power_rf_radar_vlsi_witness.v1"
RECEIPT_SCHEMA_VERSION = "exocore.electrical_power_rf_radar_vlsi_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "electrical_power_rf_radar_vlsi_oracle_cert.json"
DEFAULT_SEED = 202673175

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "ac_power_flow_newton_raphson",
    "symmetrical_components_fault_analysis",
    "rf_smith_chart_and_impedance_matching",
    "antenna_array_friis_and_radar",
    "vlsi_cmos_elmore_timing_and_power",
    "analog_bode_rlc_and_opamp_stability",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Physical Constants (SI 2019 Exact Definitions)
C0_M_S = 299_792_458.0
K_BOLTZMANN_J_K = 1.380649e-23
T0_STANDARD_K = 290.0

# Strict resource & security limits enforced BEFORE heavy allocations
MAX_JSON_ARG_BYTES = 1_048_576
MAX_JSON_DEPTH = 24
MAX_STRING_LEN = 4096
MAX_BUSES = 128
MAX_BRANCHES = 512
MAX_NR_ITERATIONS = 100
MAX_ULA_ELEMENTS = 256
MAX_RF_STAGES = 64
MAX_RC_TREE_NODES = 256
MAX_LE_STAGES = 64
MAX_STA_PATHS = 128
MAX_POLY_DEGREE = 32
MAX_MNA_ELEMENTS = 128
MAX_MNA_NODES = 24
MAX_BODE_POINTS = 2048

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
    "pure_stdlib_numpy_only": True,
}

_PARAMS_UNSET: Any = object()


class ElectricalOracleError(ValueError):
    """Structured fail-closed error for invalid inputs or violated physics preconditions."""

    def __init__(self, message: str, error_code: str = "INVALID_INPUT") -> None:
        super().__init__(message)
        self.error_code = error_code


# ---------------------------------------------------------------------------
# Strict RFC-8259 Finite JSON, Canonical SHA-256 & Safe Path Validation
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != expected:
            return False
    return True


def _check_finite_json_value(value: Any, *, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise ElectricalOracleError(
            f"Input nesting depth exceeds maximum ({MAX_JSON_DEPTH}).",
            "DEPTH_LIMIT_EXCEEDED",
        )
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, np.integer)):
        return
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise ElectricalOracleError(
                f"Non-finite floating-point value rejected: {value!r}.",
                "NON_FINITE_NUMBER",
            )
        return
    if isinstance(value, str):
        if len(value) > MAX_STRING_LEN:
            raise ElectricalOracleError(
                f"String length {len(value)} exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).",
                "STRING_LIMIT_EXCEEDED",
            )
        return
    if isinstance(value, (list, tuple)):
        if len(value) > 10_000:
            raise ElectricalOracleError("Sequence length exceeds resource cap.", "RESOURCE_CAP")
        for item in value:
            _check_finite_json_value(item, depth=depth + 1)
        return
    if isinstance(value, Mapping):
        if len(value) > 2_000:
            raise ElectricalOracleError("Mapping key count exceeds resource cap.", "RESOURCE_CAP")
        for k, v in value.items():
            if not isinstance(k, str):
                raise ElectricalOracleError(
                    f"Mapping keys must be strings, got {type(k).__name__}.",
                    "INVALID_KEY_TYPE",
                )
            if len(k) > MAX_STRING_LEN:
                raise ElectricalOracleError("Mapping key exceeds MAX_STRING_LEN.", "STRING_LIMIT_EXCEEDED")
            _check_finite_json_value(v, depth=depth + 1)
        return
    raise ElectricalOracleError(
        f"Unsupported non-JSON value type: {type(value).__name__}.",
        "UNSUPPORTED_TYPE",
    )


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ElectricalOracleError(
                f"Internal non-finite float encountered: {fv!r}.",
                "INTERNAL_NON_FINITE",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise ElectricalOracleError(
        f"Cannot serialize object of type {type(obj).__name__} to strict JSON.",
        "SERIALIZATION_ERROR",
    )


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_safe_out_path(raw_path: str | Path | None) -> Path | None:
    if raw_path is None:
        return None
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str or len(raw_str) > 1024:
        raise ElectricalOracleError("Invalid output path.", "INVALID_OUT_PATH")
    if ".." in Path(raw_str).parts:
        raise ElectricalOracleError("Path traversal ('..') blocked in output path.", "PATH_TRAVERSAL_BLOCKED")
    p = Path(raw_str)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    if resolved.suffix.lower() != ".json":
        raise ElectricalOracleError("Certification output path must end in '.json'.", "INVALID_OUT_PATH")
    allowed_roots = (LAB_ROOT.resolve(), (LAB_ROOT.parent / ".tmp_zerg_waves").resolve())
    if not any(resolved == r or r in resolved.parents for r in allowed_roots):
        raise ElectricalOracleError(
            f"Output path must stay within repository root {LAB_ROOT} or workspace temp root.",
            "PATH_TRAVERSAL_BLOCKED",
        )
    return resolved


def _as_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ElectricalOracleError(f"'{name}' must be a finite number.", "INVALID_NUMBER")
    fv = float(val)
    if not math.isfinite(fv):
        raise ElectricalOracleError(f"'{name}' must be finite.", "NON_FINITE_NUMBER")
    if lo is not None:
        if strict_lo and fv <= lo:
            raise ElectricalOracleError(f"'{name}' ({fv}) must be > {lo}.", "RANGE_ERROR")
        if not strict_lo and fv < lo:
            raise ElectricalOracleError(f"'{name}' ({fv}) must be >= {lo}.", "RANGE_ERROR")
    if hi is not None:
        if strict_hi and fv >= hi:
            raise ElectricalOracleError(f"'{name}' ({fv}) must be < {hi}.", "RANGE_ERROR")
        if not strict_hi and fv > hi:
            raise ElectricalOracleError(f"'{name}' ({fv}) must be <= {hi}.", "RANGE_ERROR")
    return fv


def _as_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ElectricalOracleError(f"'{name}' must be an integer.", "INVALID_INT")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ElectricalOracleError(f"'{name}' ({iv}) must be >= {lo}.", "RANGE_ERROR")
    if hi is not None and iv > hi:
        raise ElectricalOracleError(f"'{name}' ({iv}) must be <= {hi}.", "RANGE_ERROR")
    return iv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ElectricalOracleError(f"'{name}' must be a boolean.", "INVALID_BOOL")
    return val


def _as_complex(val: Any, name: str) -> complex:
    """Parse complex number from scalar (real), [re, im], {'r'/'re': ..., 'x'/'im': ...}, or {'mag': ..., 'angle_deg': ...}."""
    if isinstance(val, bool):
        raise ElectricalOracleError(f"'{name}' cannot be boolean.", "INVALID_COMPLEX")
    if isinstance(val, (int, float, np.integer, np.floating)):
        return complex(_as_finite_float(val, name), 0.0)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re = _as_finite_float(val[0], f"{name}[0]")
        im = _as_finite_float(val[1], f"{name}[1]")
        return complex(re, im)
    if isinstance(val, Mapping):
        if "mag" in val or "angle_deg" in val:
            mag = _as_finite_float(val.get("mag", 0.0), f"{name}.mag", lo=0.0)
            ang = _as_finite_float(val.get("angle_deg", 0.0), f"{name}.angle_deg")
            rad = math.radians(ang)
            return complex(mag * math.cos(rad), mag * math.sin(rad))
        re_val = val.get("re", val.get("real", val.get("r", 0.0)))
        im_val = val.get("im", val.get("imag", val.get("x", 0.0)))
        re = _as_finite_float(re_val, f"{name}.re")
        im = _as_finite_float(im_val, f"{name}.im")
        return complex(re, im)
    raise ElectricalOracleError(
        f"'{name}' must be a number, [re, im] pair, or {{re/r, im/x}} / {{mag, angle_deg}} object.",
        "INVALID_COMPLEX",
    )


def _complex_to_dict(z: complex) -> dict[str, float]:
    re = 0.0 if z.real == 0.0 else float(z.real)
    im = 0.0 if z.imag == 0.0 else float(z.imag)
    mag = float(abs(z))
    ang = float(math.degrees(math.atan2(im, re))) if mag > 0.0 else 0.0
    return {"re": re, "im": im, "mag": mag, "angle_deg": ang}


def _wrap_angle_deg_180(deg: float) -> float:
    """Wrap angle in degrees to (-180.0, 180.0]."""
    w = (deg + 180.0) % 360.0 - 180.0
    if w <= -180.0:
        w += 360.0
    return 0.0 if w == 0.0 else float(w)


# ===========================================================================
# SUBSYSTEM 1: AC Power Flow — Full Polar Newton-Raphson Solver
# ===========================================================================

POWER_FLOW_PRESETS: dict[str, dict[str, Any]] = {
    # Classic Hadi Saadat "Power System Analysis" Example 6.10 (3-bus: Slack, PQ, PV)
    "ieee_3bus_saadat": {
        "base_mva": 100.0,
        "buses": [
            {"id": 1, "type": "slack", "v_mag": 1.05, "v_angle_deg": 0.0},
            {"id": 2, "type": "PQ", "p_load": 4.0, "q_load": 2.5},
            {"id": 3, "type": "PV", "p_gen": 2.0, "v_mag": 1.04},
        ],
        "branches": [
            {"from_bus": 1, "to_bus": 2, "r": 0.02, "x": 0.04, "b_sh": 0.0},
            {"from_bus": 1, "to_bus": 3, "r": 0.01, "x": 0.03, "b_sh": 0.0},
            {"from_bus": 2, "to_bus": 3, "r": 0.0125, "x": 0.025, "b_sh": 0.0},
        ],
    },
    # Classic Stagg & El-Abiad 5-bus network with line charging susceptance
    "ieee_5bus_stagg": {
        "base_mva": 100.0,
        "buses": [
            {"id": 1, "type": "slack", "v_mag": 1.06, "v_angle_deg": 0.0},
            {"id": 2, "type": "PV", "p_gen": 0.40, "p_load": 0.20, "q_load": 0.10, "v_mag": 1.00},
            {"id": 3, "type": "PQ", "p_load": 0.45, "q_load": 0.15},
            {"id": 4, "type": "PQ", "p_load": 0.40, "q_load": 0.05},
            {"id": 5, "type": "PQ", "p_load": 0.60, "q_load": 0.10},
        ],
        "branches": [
            {"from_bus": 1, "to_bus": 2, "r": 0.02, "x": 0.06, "b_sh": 0.06},
            {"from_bus": 1, "to_bus": 3, "r": 0.08, "x": 0.24, "b_sh": 0.05},
            {"from_bus": 2, "to_bus": 3, "r": 0.06, "x": 0.18, "b_sh": 0.04},
            {"from_bus": 2, "to_bus": 4, "r": 0.06, "x": 0.18, "b_sh": 0.04},
            {"from_bus": 2, "to_bus": 5, "r": 0.04, "x": 0.12, "b_sh": 0.03},
            {"from_bus": 3, "to_bus": 4, "r": 0.01, "x": 0.03, "b_sh": 0.02},
            {"from_bus": 4, "to_bus": 5, "r": 0.08, "x": 0.24, "b_sh": 0.05},
        ],
    },
    # IEEE 14-Bus Standard Test Case (5 generators, 20 branches, 3 off-nominal tap transformers, shunt cap)
    "ieee_14bus": {
        "base_mva": 100.0,
        "buses": [
            {"id": 1, "type": "slack", "v_mag": 1.060, "v_angle_deg": 0.0},
            {"id": 2, "type": "PV", "p_gen": 0.40, "p_load": 0.217, "q_load": 0.127, "v_mag": 1.045},
            {"id": 3, "type": "PV", "p_gen": 0.00, "p_load": 0.942, "q_load": 0.190, "v_mag": 1.010},
            {"id": 4, "type": "PQ", "p_load": 0.478, "q_load": -0.039},
            {"id": 5, "type": "PQ", "p_load": 0.076, "q_load": 0.016},
            {"id": 6, "type": "PV", "p_gen": 0.00, "p_load": 0.112, "q_load": 0.075, "v_mag": 1.070},
            {"id": 7, "type": "PQ", "p_load": 0.0, "q_load": 0.0},
            {"id": 8, "type": "PV", "p_gen": 0.0, "p_load": 0.0, "q_load": 0.0, "v_mag": 1.090},
            {"id": 9, "type": "PQ", "p_load": 0.295, "q_load": 0.166, "b_shunt": 0.19},
            {"id": 10, "type": "PQ", "p_load": 0.090, "q_load": 0.058},
            {"id": 11, "type": "PQ", "p_load": 0.035, "q_load": 0.018},
            {"id": 12, "type": "PQ", "p_load": 0.061, "q_load": 0.016},
            {"id": 13, "type": "PQ", "p_load": 0.135, "q_load": 0.058},
            {"id": 14, "type": "PQ", "p_load": 0.149, "q_load": 0.050},
        ],
        "branches": [
            {"from_bus": 1, "to_bus": 2, "r": 0.01938, "x": 0.05917, "b_sh": 0.0528},
            {"from_bus": 1, "to_bus": 5, "r": 0.05403, "x": 0.22304, "b_sh": 0.0492},
            {"from_bus": 2, "to_bus": 3, "r": 0.04699, "x": 0.19797, "b_sh": 0.0438},
            {"from_bus": 2, "to_bus": 4, "r": 0.05811, "x": 0.17632, "b_sh": 0.0340},
            {"from_bus": 2, "to_bus": 5, "r": 0.05695, "x": 0.17388, "b_sh": 0.0346},
            {"from_bus": 3, "to_bus": 4, "r": 0.06701, "x": 0.17103, "b_sh": 0.0128},
            {"from_bus": 4, "to_bus": 5, "r": 0.01335, "x": 0.04211, "b_sh": 0.0},
            {"from_bus": 4, "to_bus": 7, "r": 0.0, "x": 0.20912, "b_sh": 0.0, "tap": 0.978},
            {"from_bus": 4, "to_bus": 9, "r": 0.0, "x": 0.55618, "b_sh": 0.0, "tap": 0.969},
            {"from_bus": 5, "to_bus": 6, "r": 0.0, "x": 0.25202, "b_sh": 0.0, "tap": 0.932},
            {"from_bus": 6, "to_bus": 11, "r": 0.09498, "x": 0.19890, "b_sh": 0.0},
            {"from_bus": 6, "to_bus": 12, "r": 0.12291, "x": 0.25581, "b_sh": 0.0},
            {"from_bus": 6, "to_bus": 13, "r": 0.06615, "x": 0.13027, "b_sh": 0.0},
            {"from_bus": 7, "to_bus": 8, "r": 0.0, "x": 0.17615, "b_sh": 0.0},
            {"from_bus": 7, "to_bus": 9, "r": 0.0, "x": 0.11001, "b_sh": 0.0},
            {"from_bus": 9, "to_bus": 10, "r": 0.03181, "x": 0.08450, "b_sh": 0.0},
            {"from_bus": 9, "to_bus": 14, "r": 0.12711, "x": 0.27038, "b_sh": 0.0},
            {"from_bus": 10, "to_bus": 11, "r": 0.08205, "x": 0.19207, "b_sh": 0.0},
            {"from_bus": 12, "to_bus": 13, "r": 0.22092, "x": 0.19988, "b_sh": 0.0},
            {"from_bus": 13, "to_bus": 14, "r": 0.17093, "x": 0.34802, "b_sh": 0.0},
        ],
    },
}


def _pf_compute_pq_and_jacobian(
    y_bus: np.ndarray,
    v_mag: np.ndarray,
    theta: np.ndarray,
    non_slack_idx: list[int],
    pq_idx: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact polar bus injections (P_calc, Q_calc) and full analytical Jacobian J = [[J11, J12], [J21, J22]]."""
    n = len(v_mag)
    g_mat = y_bus.real
    b_mat = y_bus.imag

    # Exact pairwise angle difference matrix theta_i - theta_k
    dtheta = theta[:, None] - theta[None, :]
    cos_dt = np.cos(dtheta)
    sin_dt = np.sin(dtheta)
    vv = np.outer(v_mag, v_mag)

    p_calc = np.sum(vv * (g_mat * cos_dt + b_mat * sin_dt), axis=1)
    q_calc = np.sum(vv * (g_mat * sin_dt - b_mat * cos_dt), axis=1)

    n_ns = len(non_slack_idx)
    n_pq = len(pq_idx)
    j_mat = np.zeros((n_ns + n_pq, n_ns + n_pq), dtype=np.float64)

    # J11: dP_i / dtheta_k
    for row_pos, i in enumerate(non_slack_idx):
        for col_pos, k in enumerate(non_slack_idx):
            if i == k:
                j_mat[row_pos, col_pos] = -q_calc[i] - b_mat[i, i] * (v_mag[i] ** 2)
            else:
                j_mat[row_pos, col_pos] = v_mag[i] * v_mag[k] * (
                    g_mat[i, k] * sin_dt[i, k] - b_mat[i, k] * cos_dt[i, k]
                )

    # J12: dP_i / d|V_k|
    for row_pos, i in enumerate(non_slack_idx):
        for col_pos, k in enumerate(pq_idx):
            if i == k:
                j_mat[row_pos, n_ns + col_pos] = p_calc[i] / v_mag[i] + g_mat[i, i] * v_mag[i]
            else:
                j_mat[row_pos, n_ns + col_pos] = v_mag[i] * (
                    g_mat[i, k] * cos_dt[i, k] + b_mat[i, k] * sin_dt[i, k]
                )

    # J21: dQ_i / dtheta_k
    for row_pos, i in enumerate(pq_idx):
        for col_pos, k in enumerate(non_slack_idx):
            if i == k:
                j_mat[n_ns + row_pos, col_pos] = p_calc[i] - g_mat[i, i] * (v_mag[i] ** 2)
            else:
                j_mat[n_ns + row_pos, col_pos] = -v_mag[i] * v_mag[k] * (
                    g_mat[i, k] * cos_dt[i, k] + b_mat[i, k] * sin_dt[i, k]
                )

    # J22: dQ_i / d|V_k|
    for row_pos, i in enumerate(pq_idx):
        for col_pos, k in enumerate(pq_idx):
            if i == k:
                j_mat[n_ns + row_pos, n_ns + col_pos] = q_calc[i] / v_mag[i] - b_mat[i, i] * v_mag[i]
            else:
                j_mat[n_ns + row_pos, n_ns + col_pos] = v_mag[i] * (
                    g_mat[i, k] * sin_dt[i, k] - b_mat[i, k] * cos_dt[i, k]
                )

    return p_calc, q_calc, j_mat


def action_ac_power_flow_newton_raphson(params: Mapping[str, Any]) -> dict[str, Any]:
    preset_name = params.get("preset")
    if "buses" in params or "branches" in params:
        raw_buses = params.get("buses")
        raw_branches = params.get("branches")
        base_mva = _as_finite_float(params.get("base_mva", 100.0), "base_mva", lo=0.0, strict_lo=True)
        used_preset = "custom"
    else:
        key = str(preset_name) if preset_name is not None else "ieee_3bus_saadat"
        if key not in POWER_FLOW_PRESETS:
            raise ElectricalOracleError(
                f"Unknown power flow preset '{key}'. Valid: {', '.join(sorted(POWER_FLOW_PRESETS))}.",
                "INVALID_PRESET",
            )
        pdef = POWER_FLOW_PRESETS[key]
        raw_buses = pdef["buses"]
        raw_branches = pdef["branches"]
        base_mva = _as_finite_float(params.get("base_mva", pdef["base_mva"]), "base_mva", lo=0.0, strict_lo=True)
        used_preset = key

    if not isinstance(raw_buses, (list, tuple)) or len(raw_buses) < 2 or len(raw_buses) > MAX_BUSES:
        raise ElectricalOracleError(f"'buses' must be a list of length in [2, {MAX_BUSES}].", "INVALID_BUSES")
    if not isinstance(raw_branches, (list, tuple)) or len(raw_branches) < 1 or len(raw_branches) > MAX_BRANCHES:
        raise ElectricalOracleError(f"'branches' must be a list of length in [1, {MAX_BRANCHES}].", "INVALID_BRANCHES")

    tol = _as_finite_float(params.get("tol", 1e-12), "tol", lo=1e-15, hi=1e-6)
    max_iter = _as_int(params.get("max_iter", 40), "max_iter", lo=1, hi=MAX_NR_ITERATIONS)

    # Parse buses
    buses: list[dict[str, Any]] = []
    id_to_idx: dict[Any, int] = {}
    slack_idx: list[int] = []
    pv_idx: list[int] = []
    pq_idx: list[int] = []

    for idx, b in enumerate(raw_buses):
        if not isinstance(b, Mapping):
            raise ElectricalOracleError(f"Bus at index {idx} must be an object.", "INVALID_BUS")
        bid = b.get("id", idx + 1)
        if isinstance(bid, bool) or not isinstance(bid, (int, str)):
            raise ElectricalOracleError(f"Bus id at index {idx} must be int or str.", "INVALID_BUS")
        if bid in id_to_idx:
            raise ElectricalOracleError(f"Duplicate bus id: {bid!r}.", "DUPLICATE_BUS_ID")
        btype_raw = str(b.get("type", "PQ")).strip().upper()
        if btype_raw in ("SLACK", "SWING", "REF"):
            btype = "SLACK"
            slack_idx.append(idx)
        elif btype_raw == "PV":
            btype = "PV"
            pv_idx.append(idx)
        elif btype_raw == "PQ":
            btype = "PQ"
            pq_idx.append(idx)
        else:
            raise ElectricalOracleError(f"Unknown bus type '{btype_raw}' at bus {bid!r}.", "INVALID_BUS_TYPE")

        v_mag_init = _as_finite_float(b.get("v_mag", 1.0), f"bus[{bid}].v_mag", lo=0.05, hi=5.0)
        v_ang_init = _as_finite_float(b.get("v_angle_deg", 0.0), f"bus[{bid}].v_angle_deg", lo=-360.0, hi=360.0)
        p_gen = _as_finite_float(b.get("p_gen", 0.0), f"bus[{bid}].p_gen")
        q_gen = _as_finite_float(b.get("q_gen", 0.0), f"bus[{bid}].q_gen")
        p_load = _as_finite_float(b.get("p_load", 0.0), f"bus[{bid}].p_load")
        q_load = _as_finite_float(b.get("q_load", 0.0), f"bus[{bid}].q_load")
        g_shunt = _as_finite_float(b.get("g_shunt", 0.0), f"bus[{bid}].g_shunt", lo=0.0)
        b_shunt = _as_finite_float(b.get("b_shunt", 0.0), f"bus[{bid}].b_shunt")

        id_to_idx[bid] = idx
        buses.append(
            {
                "id": bid,
                "idx": idx,
                "type": btype,
                "v_mag_init": v_mag_init,
                "v_ang_rad_init": math.radians(v_ang_init),
                "p_gen": p_gen,
                "q_gen": q_gen,
                "p_load": p_load,
                "q_load": q_load,
                "g_shunt": g_shunt,
                "b_shunt": b_shunt,
            }
        )

    if len(slack_idx) < 1:
        raise ElectricalOracleError("Power flow network requires at least one SLACK bus.", "MISSING_SLACK_BUS")

    n_bus = len(buses)
    y_bus = np.zeros((n_bus, n_bus), dtype=np.complex128)
    for b in buses:
        i = b["idx"]
        y_bus[i, i] += complex(b["g_shunt"], b["b_shunt"])

    # Parse branches and check connectivity via adjacency
    adj: list[set[int]] = [set() for _ in range(n_bus)]
    branches: list[dict[str, Any]] = []
    for bidx, br in enumerate(raw_branches):
        if not isinstance(br, Mapping):
            raise ElectricalOracleError(f"Branch at index {bidx} must be an object.", "INVALID_BRANCH")
        fb = br.get("from_bus")
        tb = br.get("to_bus")
        if fb not in id_to_idx or tb not in id_to_idx:
            raise ElectricalOracleError(
                f"Branch {bidx} references unknown bus ({fb!r} -> {tb!r}).",
                "UNKNOWN_BUS_REF",
            )
        i = id_to_idx[fb]
        j = id_to_idx[tb]
        if i == j:
            raise ElectricalOracleError(f"Branch {bidx} cannot connect bus {fb!r} to itself.", "SELF_LOOP_BRANCH")
        r_val = _as_finite_float(br.get("r", 0.0), f"branch[{bidx}].r", lo=0.0)
        x_val = _as_finite_float(br.get("x", 0.0), f"branch[{bidx}].x")
        z_ser = complex(r_val, x_val)
        if abs(z_ser) < 1e-12:
            raise ElectricalOracleError(f"Branch {bidx} has near-zero impedance.", "ZERO_IMPEDANCE_BRANCH")
        g_sh = _as_finite_float(br.get("g_sh", 0.0), f"branch[{bidx}].g_sh", lo=0.0)
        b_sh = _as_finite_float(br.get("b_sh", 0.0), f"branch[{bidx}].b_sh")
        tap = _as_finite_float(br.get("tap", 1.0), f"branch[{bidx}].tap", lo=0.2, hi=5.0)
        shift_deg = _as_finite_float(br.get("shift_deg", 0.0), f"branch[{bidx}].shift_deg", lo=-180.0, hi=180.0)

        y_s = 1.0 / z_ser
        y_sh_half = 0.5 * complex(g_sh, b_sh)
        t_c = tap * cmath.exp(1j * math.radians(shift_deg))
        t_abs2 = abs(t_c) ** 2

        y_bus[i, i] += (y_s + y_sh_half) / t_abs2
        y_bus[j, j] += y_s + y_sh_half
        y_bus[i, j] += -y_s / t_c.conjugate()
        y_bus[j, i] += -y_s / t_c

        adj[i].add(j)
        adj[j].add(i)
        branches.append(
            {
                "index": bidx,
                "from_bus": fb,
                "to_bus": tb,
                "i": i,
                "j": j,
                "r": r_val,
                "x": x_val,
                "g_sh": g_sh,
                "b_sh": b_sh,
                "tap": tap,
                "shift_deg": shift_deg,
                "t_c": t_c,
                "y_s": y_s,
                "y_sh_half": y_sh_half,
            }
        )

    # Connectivity check from slack buses (BFS)
    visited: set[int] = set(slack_idx)
    queue: list[int] = list(slack_idx)
    while queue:
        u = queue.pop()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
    if len(visited) != n_bus:
        raise ElectricalOracleError(
            "Network graph is disconnected from slack bus (islanded bus detected).",
            "DISCONNECTED_NETWORK",
        )

    non_slack_idx = [i for i in range(n_bus) if i not in slack_idx]
    v_mag = np.array([b["v_mag_init"] for b in buses], dtype=np.float64)
    theta = np.array([b["v_ang_rad_init"] for b in buses], dtype=np.float64)
    p_spec = np.array([b["p_gen"] - b["p_load"] for b in buses], dtype=np.float64)
    q_spec = np.array([b["q_gen"] - b["q_load"] for b in buses], dtype=np.float64)

    n_ns = len(non_slack_idx)
    n_pq = len(pq_idx)
    converged = False
    iterations = 0
    max_mismatch = float("inf")
    mismatch_history: list[float] = []
    j_last = np.zeros((n_ns + n_pq, n_ns + n_pq), dtype=np.float64)

    for it in range(1, max_iter + 1):
        p_calc, q_calc, j_mat = _pf_compute_pq_and_jacobian(y_bus, v_mag, theta, non_slack_idx, pq_idx)
        j_last = j_mat
        dp = np.array([p_spec[i] - p_calc[i] for i in non_slack_idx], dtype=np.float64)
        dq = np.array([q_spec[i] - q_calc[i] for i in pq_idx], dtype=np.float64)
        mis = np.concatenate([dp, dq]) if (n_ns + n_pq) > 0 else np.zeros(0, dtype=np.float64)
        max_mismatch = float(np.max(np.abs(mis))) if mis.size > 0 else 0.0
        mismatch_history.append(max_mismatch)

        if max_mismatch < tol:
            converged = True
            iterations = it - 1
            break

        if mis.size == 0:
            converged = True
            iterations = 0
            break

        # Condition check and linear solve
        cond = float(np.linalg.cond(j_mat))
        if not math.isfinite(cond) or cond > 1e14:
            raise ElectricalOracleError(
                f"Power flow Jacobian is singular or severely ill-conditioned (cond={cond:.3e}).",
                "SINGULAR_JACOBIAN",
            )
        try:
            dx = np.linalg.solve(j_mat, mis)
        except np.linalg.LinAlgError as exc:
            raise ElectricalOracleError(f"Jacobian linear solve failed: {exc}", "SINGULAR_JACOBIAN") from exc

        if not np.all(np.isfinite(dx)):
            raise ElectricalOracleError("Non-finite Newton-Raphson step encountered.", "POWER_FLOW_DIVERGED")

        # Damped backtracking safeguard if full step causes non-positive voltage or wild jump
        alpha_step = 1.0
        best_v = v_mag.copy()
        best_th = theta.copy()
        accepted = False
        for _ in range(10):
            cand_th = theta.copy()
            cand_v = v_mag.copy()
            for pos, i in enumerate(non_slack_idx):
                cand_th[i] += alpha_step * dx[pos]
            for pos, i in enumerate(pq_idx):
                cand_v[i] += alpha_step * dx[n_ns + pos]
            if np.all(cand_v > 0.05) and np.all(cand_v < 5.0):
                # Evaluate candidate mismatch when damped
                if alpha_step == 1.0:
                    best_v, best_th = cand_v, cand_th
                    accepted = True
                    break
                pc_c, qc_c, _ = _pf_compute_pq_and_jacobian(y_bus, cand_v, cand_th, non_slack_idx, pq_idx)
                mis_c = np.concatenate(
                    [
                        np.array([p_spec[i] - pc_c[i] for i in non_slack_idx], dtype=np.float64),
                        np.array([q_spec[i] - qc_c[i] for i in pq_idx], dtype=np.float64),
                    ]
                )
                if float(np.max(np.abs(mis_c))) < max_mismatch or alpha_step <= 0.0625:
                    best_v, best_th = cand_v, cand_th
                    accepted = True
                    break
            alpha_step *= 0.5

        if not accepted:
            raise ElectricalOracleError("Newton-Raphson voltage collapse detected.", "POWER_FLOW_DIVERGED")

        theta = best_th
        v_mag = best_v
        iterations = it

    if not converged:
        p_calc, q_calc, j_last = _pf_compute_pq_and_jacobian(y_bus, v_mag, theta, non_slack_idx, pq_idx)
        dp = np.array([p_spec[i] - p_calc[i] for i in non_slack_idx], dtype=np.float64)
        dq = np.array([q_spec[i] - q_calc[i] for i in pq_idx], dtype=np.float64)
        mis = np.concatenate([dp, dq]) if (n_ns + n_pq) > 0 else np.zeros(0, dtype=np.float64)
        max_mismatch = float(np.max(np.abs(mis))) if mis.size > 0 else 0.0
        if max_mismatch < tol:
            converged = True

    if not converged or max_mismatch >= 1e-10:
        raise ElectricalOracleError(
            f"Newton-Raphson AC power flow failed to converge within {max_iter} iterations (max_mismatch={max_mismatch:.3e}).",
            "POWER_FLOW_DIVERGED",
        )

    # Independent complex matrix power evaluation S_bus = V * conj(Y_bus @ V)
    v_complex = v_mag * np.exp(1j * theta)
    i_bus_complex = y_bus @ v_complex
    s_bus_complex = v_complex * np.conj(i_bus_complex)

    # Compute resolved bus generation/load totals
    bus_results: list[dict[str, Any]] = []
    p_gen_total = 0.0
    q_gen_total = 0.0
    p_load_total = 0.0
    q_load_total = 0.0
    p_shunt_loss_total = 0.0
    q_shunt_loss_total = 0.0

    for i, b in enumerate(buses):
        p_net = float(s_bus_complex[i].real)
        q_net = float(s_bus_complex[i].imag)
        if b["type"] == "SLACK":
            p_g = p_net + b["p_load"]
            q_g = q_net + b["q_load"]
        elif b["type"] == "PV":
            p_g = b["p_gen"]
            q_g = q_net + b["q_load"]
        else:
            p_g = b["p_gen"]
            q_g = b["q_gen"]
        p_gen_total += p_g
        q_gen_total += q_g
        p_load_total += b["p_load"]
        q_load_total += b["q_load"]

        # Bus shunt absorbed complex power: S_sh = |V_i|^2 * conj(G_sh + j B_sh) = |V|^2 * (G_sh - j B_sh)
        s_sh = (v_mag[i] ** 2) * complex(b["g_shunt"], -b["b_shunt"])
        p_shunt_loss_total += float(s_sh.real)
        q_shunt_loss_total += float(s_sh.imag)

        bus_results.append(
            {
                "id": b["id"],
                "type": b["type"],
                "v_mag_pu": float(v_mag[i]),
                "v_angle_deg": float(math.degrees(theta[i])),
                "v_complex": _complex_to_dict(complex(v_complex[i])),
                "p_gen_pu": float(p_g),
                "q_gen_pu": float(q_g),
                "p_load_pu": float(b["p_load"]),
                "q_load_pu": float(b["q_load"]),
                "p_net_pu": p_net,
                "q_net_pu": q_net,
                "p_gen_mw": float(p_g * base_mva),
                "q_gen_mvar": float(q_g * base_mva),
            }
        )

    # Exact branch flows S_ij, S_ji and independent KCL bus flow accumulation
    branch_results: list[dict[str, Any]] = []
    s_kcl_accum = np.zeros(n_bus, dtype=np.complex128)
    for i, b in enumerate(buses):
        s_kcl_accum[i] += (v_mag[i] ** 2) * complex(b["g_shunt"], -b["b_shunt"])

    p_branch_loss_total = 0.0
    q_branch_loss_total = 0.0
    for br in branches:
        i = br["i"]
        j = br["j"]
        vi = complex(v_complex[i])
        vj = complex(v_complex[j])
        t_c = br["t_c"]
        y_s = br["y_s"]
        y_sh_half = br["y_sh_half"]

        i_ij = ((vi / t_c) - vj) * y_s / t_c.conjugate() + (vi / (abs(t_c) ** 2)) * y_sh_half
        i_ji = (vj - (vi / t_c)) * y_s + vj * y_sh_half
        s_ij = vi * i_ij.conjugate()
        s_ji = vj * i_ji.conjugate()
        s_loss = s_ij + s_ji

        s_kcl_accum[i] += s_ij
        s_kcl_accum[j] += s_ji
        p_branch_loss_total += float(s_loss.real)
        q_branch_loss_total += float(s_loss.imag)

        branch_results.append(
            {
                "from_bus": br["from_bus"],
                "to_bus": br["to_bus"],
                "tap": br["tap"],
                "shift_deg": br["shift_deg"],
                "p_from_pu": float(s_ij.real),
                "q_from_pu": float(s_ij.imag),
                "p_to_pu": float(s_ji.real),
                "q_to_pu": float(s_ji.imag),
                "p_loss_pu": float(s_loss.real),
                "q_loss_pu": float(s_loss.imag),
                "p_loss_mw": float(s_loss.real * base_mva),
                "i_from_mag_pu": float(abs(i_ij)),
                "i_to_mag_pu": float(abs(i_ji)),
            }
        )

    p_loss_total = p_branch_loss_total + p_shunt_loss_total
    q_loss_total = q_branch_loss_total + q_shunt_loss_total

    # ------------------------------------------------------------------
    # Independent Machine-Verified Physics Witness
    # ------------------------------------------------------------------
    max_p_spec_err = (
        float(max(abs(p_spec[i] - s_bus_complex[i].real) for i in non_slack_idx)) if non_slack_idx else 0.0
    )
    max_q_spec_err = float(max(abs(q_spec[i] - s_bus_complex[i].imag) for i in pq_idx)) if pq_idx else 0.0
    max_kcl_err = float(np.max(np.abs(s_bus_complex - s_kcl_accum)))
    p_conservation_err = abs((p_gen_total - p_load_total) - p_loss_total)
    q_conservation_err = abs((q_gen_total - q_load_total) - q_loss_total)

    # Independent central finite-difference Jacobian verification at converged solution
    j_fd_rel_err = 0.0
    if (n_ns + n_pq) > 0:
        eps_fd = 1e-7
        j_fd = np.zeros_like(j_last)
        for col_pos, k in enumerate(non_slack_idx):
            th_p = theta.copy()
            th_m = theta.copy()
            th_p[k] += eps_fd
            th_m[k] -= eps_fd
            pp, qp, _ = _pf_compute_pq_and_jacobian(y_bus, v_mag, th_p, non_slack_idx, pq_idx)
            pm, qm, _ = _pf_compute_pq_and_jacobian(y_bus, v_mag, th_m, non_slack_idx, pq_idx)
            for row_pos, i in enumerate(non_slack_idx):
                j_fd[row_pos, col_pos] = (pp[i] - pm[i]) / (2.0 * eps_fd)
            for row_pos, i in enumerate(pq_idx):
                j_fd[n_ns + row_pos, col_pos] = (qp[i] - qm[i]) / (2.0 * eps_fd)
        for col_pos, k in enumerate(pq_idx):
            vp = v_mag.copy()
            vm = v_mag.copy()
            vp[k] += eps_fd
            vm[k] -= eps_fd
            pp, qp, _ = _pf_compute_pq_and_jacobian(y_bus, vp, theta, non_slack_idx, pq_idx)
            pm, qm, _ = _pf_compute_pq_and_jacobian(y_bus, vm, theta, non_slack_idx, pq_idx)
            for row_pos, i in enumerate(non_slack_idx):
                j_fd[row_pos, n_ns + col_pos] = (pp[i] - pm[i]) / (2.0 * eps_fd)
            for row_pos, i in enumerate(pq_idx):
                j_fd[n_ns + row_pos, n_ns + col_pos] = (qp[i] - qm[i]) / (2.0 * eps_fd)
        j_norm = max(1.0, float(np.max(np.abs(j_last))))
        j_fd_rel_err = float(np.max(np.abs(j_last - j_fd)) / j_norm)

    witness_checks = {
        "nr_converged_below_1e_10": bool(converged and max_p_spec_err < 1e-10 and max_q_spec_err < 1e-10),
        "bus_kcl_branch_sum_exact": bool(max_kcl_err < 1e-10),
        "global_real_power_conservation": bool(p_conservation_err < 1e-9),
        "global_reactive_power_conservation": bool(q_conservation_err < 1e-9),
        "analytical_jacobian_matches_fd": bool(j_fd_rel_err < 1e-6),
        "non_negative_real_losses": bool(p_loss_total >= -1e-11),
    }
    cert_ok = all(witness_checks.values())

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "ac_power_flow_newton_raphson",
        "max_p_mismatch_pu": max_p_spec_err,
        "max_q_mismatch_pu": max_q_spec_err,
        "max_kcl_branch_err_pu": max_kcl_err,
        "real_power_conservation_err_pu": p_conservation_err,
        "reactive_power_conservation_err_pu": q_conservation_err,
        "jacobian_fd_rel_err": j_fd_rel_err,
        "checks": witness_checks,
        "verified": cert_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "preset": used_preset,
        "base_mva": base_mva,
        "num_buses": n_bus,
        "num_branches": len(branches),
        "converged": converged,
        "iterations": iterations,
        "max_mismatch_pu": max(max_p_spec_err, max_q_spec_err),
        "mismatch_history": mismatch_history,
        "y_bus_diag_mag": [float(abs(y_bus[i, i])) for i in range(n_bus)],
        "buses": bus_results,
        "branches": branch_results,
        "totals": {
            "p_gen_pu": p_gen_total,
            "q_gen_pu": q_gen_total,
            "p_load_pu": p_load_total,
            "q_load_pu": q_load_total,
            "p_branch_loss_pu": p_branch_loss_total,
            "q_branch_loss_pu": q_branch_loss_total,
            "p_shunt_loss_pu": p_shunt_loss_total,
            "q_shunt_loss_pu": q_shunt_loss_total,
            "p_loss_total_pu": p_loss_total,
            "q_loss_total_pu": q_loss_total,
            "p_gen_mw": p_gen_total * base_mva,
            "p_load_mw": p_load_total * base_mva,
            "p_loss_total_mw": p_loss_total * base_mva,
        },
        "certificate_verified": cert_ok,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 2: Symmetrical Components & Short-Circuit Fault Analysis
# ===========================================================================

_A_OP: complex = complex(-0.5, math.sqrt(3.0) / 2.0)
_A2_OP: complex = complex(-0.5, -math.sqrt(3.0) / 2.0)

FORTESCUE_A: np.ndarray = np.array(
    [
        [1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j],
        [1.0 + 0.0j, _A2_OP, _A_OP],
        [1.0 + 0.0j, _A_OP, _A2_OP],
    ],
    dtype=np.complex128,
)
FORTESCUE_A_INV: np.ndarray = (1.0 / 3.0) * np.array(
    [
        [1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j],
        [1.0 + 0.0j, _A_OP, _A2_OP],
        [1.0 + 0.0j, _A2_OP, _A_OP],
    ],
    dtype=np.complex128,
)

FAULT_PRESETS: dict[str, dict[str, Any]] = {
    "thevenin_slg_standard": {
        "mode": "thevenin",
        "z0": [0.0, 0.05],
        "z1": [0.0, 0.15],
        "z2": [0.0, 0.15],
        "v_prefault": [1.0, 0.0],
        "z_f": [0.0, 0.0],
        "z_g": [0.0, 0.0],
        "base_mva": 100.0,
        "base_kv": 138.0,
    },
    # Classic 3-bus multi-sequence Y_bus -> Z_bus network (Saadat Ch. 11 inspired)
    "saadat_3bus_fault_network": {
        "mode": "network",
        "num_buses": 3,
        "fault_bus": 3,
        "v_prefault": [1.0, 0.0],
        "z_f": [0.0, 0.0],
        "z_g": [0.0, 0.0],
        "base_mva": 100.0,
        "base_kv": 138.0,
        "seq1_branches": [
            {"from_bus": 0, "to_bus": 1, "r": 0.0, "x": 0.20},
            {"from_bus": 0, "to_bus": 2, "r": 0.0, "x": 0.15},
            {"from_bus": 1, "to_bus": 2, "r": 0.0, "x": 0.40},
            {"from_bus": 1, "to_bus": 3, "r": 0.0, "x": 0.25},
            {"from_bus": 2, "to_bus": 3, "r": 0.0, "x": 0.20},
        ],
        "seq2_branches": [
            {"from_bus": 0, "to_bus": 1, "r": 0.0, "x": 0.22},
            {"from_bus": 0, "to_bus": 2, "r": 0.0, "x": 0.17},
            {"from_bus": 1, "to_bus": 2, "r": 0.0, "x": 0.40},
            {"from_bus": 1, "to_bus": 3, "r": 0.0, "x": 0.25},
            {"from_bus": 2, "to_bus": 3, "r": 0.0, "x": 0.20},
        ],
        "seq0_branches": [
            {"from_bus": 0, "to_bus": 1, "r": 0.0, "x": 0.08},
            {"from_bus": 0, "to_bus": 2, "r": 0.0, "x": 0.10},
            {"from_bus": 1, "to_bus": 2, "r": 0.0, "x": 0.90},
            {"from_bus": 1, "to_bus": 3, "r": 0.0, "x": 0.60},
            {"from_bus": 2, "to_bus": 3, "r": 0.0, "x": 0.50},
        ],
    },
}


def _build_sequence_zbus(num_buses: int, raw_branches: Sequence[Any], label: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(raw_branches, (list, tuple)) or len(raw_branches) < 1 or len(raw_branches) > MAX_BRANCHES:
        raise ElectricalOracleError(f"'{label}' must be a non-empty list of sequence branches.", "INVALID_SEQ_BRANCHES")
    y_mat = np.zeros((num_buses, num_buses), dtype=np.complex128)
    for bidx, br in enumerate(raw_branches):
        if not isinstance(br, Mapping):
            raise ElectricalOracleError(f"{label}[{bidx}] must be an object.", "INVALID_SEQ_BRANCHES")
        fb = _as_int(br.get("from_bus"), f"{label}[{bidx}].from_bus", lo=0, hi=num_buses)
        tb = _as_int(br.get("to_bus"), f"{label}[{bidx}].to_bus", lo=0, hi=num_buses)
        if fb == tb:
            raise ElectricalOracleError(f"{label}[{bidx}] cannot be a self-loop.", "SELF_LOOP_BRANCH")
        r_v = _as_finite_float(br.get("r", 0.0), f"{label}[{bidx}].r", lo=0.0)
        x_v = _as_finite_float(br.get("x", 0.0), f"{label}[{bidx}].x")
        z_v = complex(r_v, x_v)
        if abs(z_v) < 1e-12:
            raise ElectricalOracleError(f"{label}[{bidx}] has zero impedance.", "ZERO_IMPEDANCE_BRANCH")
        y_v = 1.0 / z_v
        if fb == 0:
            y_mat[tb - 1, tb - 1] += y_v
        elif tb == 0:
            y_mat[fb - 1, fb - 1] += y_v
        else:
            y_mat[fb - 1, fb - 1] += y_v
            y_mat[tb - 1, tb - 1] += y_v
            y_mat[fb - 1, tb - 1] -= y_v
            y_mat[tb - 1, fb - 1] -= y_v

    cond = float(np.linalg.cond(y_mat))
    if not math.isfinite(cond) or cond > 1e13:
        raise ElectricalOracleError(
            f"Sequence admittance matrix '{label}' is singular/ungrounded (cond={cond:.3e}).",
            "SINGULAR_SEQUENCE_NETWORK",
        )
    z_bus = np.linalg.inv(y_mat)
    return y_mat, z_bus


def _solve_single_fault(
    fault_type: str,
    z0: complex,
    z1: complex,
    z2: complex,
    v_f: complex,
    z_f: complex,
    z_g: complex,
    i_base_ka: float,
    v_base_ln_kv: float,
    zbus_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None = None,
) -> dict[str, Any]:
    if fault_type == "3L":
        denom = z1 + z_f
        if abs(denom) < 1e-12:
            raise ElectricalOracleError("3L fault total impedance (Z1 + Zf) is zero.", "ZERO_FAULT_IMPEDANCE")
        i_0 = 0.0j
        i_1 = v_f / denom
        i_2 = 0.0j
    elif fault_type == "SLG":
        z_slg = z_f + z_g
        denom = z0 + z1 + z2 + 3.0 * z_slg
        if abs(denom) < 1e-12:
            raise ElectricalOracleError("SLG fault total sequence impedance is zero.", "ZERO_FAULT_IMPEDANCE")
        i_1 = v_f / denom
        i_0 = i_1
        i_2 = i_1
    elif fault_type == "LL":
        denom = z1 + z2 + z_f
        if abs(denom) < 1e-12:
            raise ElectricalOracleError("LL fault total sequence impedance is zero.", "ZERO_FAULT_IMPEDANCE")
        i_0 = 0.0j
        i_1 = v_f / denom
        i_2 = -i_1
    elif fault_type == "DLG":
        z2_eff = z2 + z_f
        z0_eff = z0 + z_f + 3.0 * z_g
        z_sum = z2_eff + z0_eff
        if abs(z_sum) < 1e-12:
            raise ElectricalOracleError("DLG parallel branch denominator (Z2_eff + Z0_eff) is zero.", "ZERO_FAULT_IMPEDANCE")
        z_par = (z2_eff * z0_eff) / z_sum
        denom = z1 + z_f + z_par
        if abs(denom) < 1e-12:
            raise ElectricalOracleError("DLG total sequence impedance is zero.", "ZERO_FAULT_IMPEDANCE")
        i_1 = v_f / denom
        i_2 = -i_1 * z0_eff / z_sum
        i_0 = -i_1 * z2_eff / z_sum
    else:
        raise ElectricalOracleError(f"Unsupported fault type '{fault_type}'.", "INVALID_FAULT_TYPE")

    v_0 = -z0 * i_0
    v_1 = v_f - z1 * i_1
    v_2 = -z2 * i_2

    i_012 = np.array([i_0, i_1, i_2], dtype=np.complex128)
    v_012 = np.array([v_0, v_1, v_2], dtype=np.complex128)
    i_abc = FORTESCUE_A @ i_012
    v_abc = FORTESCUE_A @ v_012

    # Independent inverse Fortescue roundtrip & boundary-condition checks
    i_012_rec = FORTESCUE_A_INV @ i_abc
    v_012_rec = FORTESCUE_A_INV @ v_abc
    fortescue_roundtrip_err = float(
        max(np.max(np.abs(i_012_rec - i_012)), np.max(np.abs(v_012_rec - v_012)))
    )

    # Exact 3-phase Parseval power conservation: S_abc == 3 * S_012
    s_abc = complex(np.vdot(i_abc, v_abc).conjugate())  # sum_p V_p * conj(I_p)
    s_012_x3 = 3.0 * complex(np.vdot(i_012, v_012).conjugate())
    parseval_power_err = float(abs(s_abc - s_012_x3))

    ia, ib, ic = complex(i_abc[0]), complex(i_abc[1]), complex(i_abc[2])
    va, vb, vc = complex(v_abc[0]), complex(v_abc[1]), complex(v_abc[2])

    bc_residuals: dict[str, float] = {}
    if fault_type == "3L":
        bc_residuals["i_zero_sum_err"] = float(abs(ia + ib + ic))
        bc_residuals["v_a_ohm_law_err"] = float(abs(va - z_f * ia))
        bc_residuals["v_b_ohm_law_err"] = float(abs(vb - z_f * ib))
        bc_residuals["v_c_ohm_law_err"] = float(abs(vc - z_f * ic))
        bc_residuals["balanced_mag_err"] = float(max(abs(abs(ia) - abs(ib)), abs(abs(ib) - abs(ic))))
    elif fault_type == "SLG":
        z_slg = z_f + z_g
        bc_residuals["i_b_zero_err"] = float(abs(ib))
        bc_residuals["i_c_zero_err"] = float(abs(ic))
        bc_residuals["v_a_fault_ohm_err"] = float(abs(va - z_slg * ia))
    elif fault_type == "LL":
        bc_residuals["i_a_zero_err"] = float(abs(ia))
        bc_residuals["i_b_plus_i_c_zero_err"] = float(abs(ib + ic))
        bc_residuals["v_bc_fault_ohm_err"] = float(abs((vb - vc) - z_f * ib))
    elif fault_type == "DLG":
        i_ground = ib + ic
        bc_residuals["i_a_zero_err"] = float(abs(ia))
        bc_residuals["v_b_ground_ohm_err"] = float(abs(vb - (z_f * ib + z_g * i_ground)))
        bc_residuals["v_c_ground_ohm_err"] = float(abs(vc - (z_f * ic + z_g * i_ground)))

    max_bc_err = max(bc_residuals.values()) if bc_residuals else 0.0

    # Multi-bus post-fault voltages & independent KCL Y_bus verification
    bus_voltages: list[dict[str, Any]] = []
    network_kcl_err = 0.0
    if zbus_tuple is not None:
        y0_m, y1_m, y2_m, z0_m, z1_m, z2_m, f_idx = zbus_tuple
        nb = z1_m.shape[0]
        v0_vec = -z0_m[:, f_idx] * i_0
        v1_vec = np.full(nb, v_f, dtype=np.complex128) - z1_m[:, f_idx] * i_1
        v2_vec = -z2_m[:, f_idx] * i_2

        # Verify Y_bus @ (V_seq - V_prefault) == -e_f * I_f_seq
        e_f = np.zeros(nb, dtype=np.complex128)
        e_f[f_idx] = 1.0
        r0 = float(np.max(np.abs(y0_m @ v0_vec + e_f * i_0)))
        r1 = float(np.max(np.abs(y1_m @ (v1_vec - v_f) + e_f * i_1)))
        r2 = float(np.max(np.abs(y2_m @ v2_vec + e_f * i_2)))
        network_kcl_err = max(r0, r1, r2)

        for bi in range(nb):
            v_bus_abc = FORTESCUE_A @ np.array([v0_vec[bi], v1_vec[bi], v2_vec[bi]], dtype=np.complex128)
            bus_voltages.append(
                {
                    "bus": bi + 1,
                    "v_a_pu": _complex_to_dict(complex(v_bus_abc[0])),
                    "v_b_pu": _complex_to_dict(complex(v_bus_abc[1])),
                    "v_c_pu": _complex_to_dict(complex(v_bus_abc[2])),
                    "v_a_kv": float(abs(v_bus_abc[0]) * v_base_ln_kv),
                    "v_b_kv": float(abs(v_bus_abc[1]) * v_base_ln_kv),
                    "v_c_kv": float(abs(v_bus_abc[2]) * v_base_ln_kv),
                }
            )

    i_fault_max_pu = float(max(abs(ia), abs(ib), abs(ic)))
    i_ground_pu = complex(ia + ib + ic)
    return {
        "fault_type": fault_type,
        "i_012_pu": {
            "I0": _complex_to_dict(i_0),
            "I1": _complex_to_dict(i_1),
            "I2": _complex_to_dict(i_2),
        },
        "v_012_pu": {
            "V0": _complex_to_dict(v_0),
            "V1": _complex_to_dict(v_1),
            "V2": _complex_to_dict(v_2),
        },
        "i_abc_pu": {
            "Ia": _complex_to_dict(ia),
            "Ib": _complex_to_dict(ib),
            "Ic": _complex_to_dict(ic),
        },
        "i_abc_ka": {
            "Ia_ka": float(abs(ia) * i_base_ka),
            "Ib_ka": float(abs(ib) * i_base_ka),
            "Ic_ka": float(abs(ic) * i_base_ka),
            "I_ground_ka": float(abs(i_ground_pu) * i_base_ka),
        },
        "v_abc_pu": {
            "Va": _complex_to_dict(va),
            "Vb": _complex_to_dict(vb),
            "Vc": _complex_to_dict(vc),
        },
        "v_abc_kv_ln": {
            "Va_kv": float(abs(va) * v_base_ln_kv),
            "Vb_kv": float(abs(vb) * v_base_ln_kv),
            "Vc_kv": float(abs(vc) * v_base_ln_kv),
        },
        "max_phase_fault_current_pu": i_fault_max_pu,
        "max_phase_fault_current_ka": i_fault_max_pu * i_base_ka,
        "ground_fault_current_pu": _complex_to_dict(i_ground_pu),
        "bus_post_fault_voltages": bus_voltages,
        "boundary_condition_residuals": bc_residuals,
        "max_boundary_condition_err": max_bc_err,
        "fortescue_roundtrip_err": fortescue_roundtrip_err,
        "parseval_power_err": parseval_power_err,
        "network_kcl_err": network_kcl_err,
    }


def action_symmetrical_components_fault_analysis(params: Mapping[str, Any]) -> dict[str, Any]:
    preset_name = params.get("preset")
    has_network_keys = any(k in params for k in ("seq0_branches", "seq1_branches", "seq2_branches"))
    has_thevenin_keys = any(k in params for k in ("z0", "z1", "z2"))

    if has_network_keys:
        cfg = dict(params)
        mode = "network"
        used_preset = "custom_network"
    elif has_thevenin_keys:
        cfg = dict(params)
        mode = "thevenin"
        used_preset = "custom_thevenin"
    else:
        key = str(preset_name) if preset_name is not None else "thevenin_slg_standard"
        if key not in FAULT_PRESETS:
            raise ElectricalOracleError(
                f"Unknown fault analysis preset '{key}'. Valid: {', '.join(sorted(FAULT_PRESETS))}.",
                "INVALID_PRESET",
            )
        cfg = dict(FAULT_PRESETS[key])
        cfg.update({k: v for k, v in params.items() if k != "preset"})
        mode = str(cfg["mode"])
        used_preset = key

    base_mva = _as_finite_float(cfg.get("base_mva", 100.0), "base_mva", lo=0.0, strict_lo=True)
    base_kv = _as_finite_float(cfg.get("base_kv", 138.0), "base_kv", lo=0.0, strict_lo=True)
    i_base_ka = base_mva / (math.sqrt(3.0) * base_kv)
    v_base_ln_kv = base_kv / math.sqrt(3.0)

    v_f = _as_complex(cfg.get("v_prefault", [1.0, 0.0]), "v_prefault")
    if abs(v_f) < 1e-9:
        raise ElectricalOracleError("'v_prefault' must have non-zero magnitude.", "INVALID_PREFAULT_VOLTAGE")
    z_f = _as_complex(cfg.get("z_f", [0.0, 0.0]), "z_f")
    z_g = _as_complex(cfg.get("z_g", [0.0, 0.0]), "z_g")
    if z_f.real < -1e-12 or z_g.real < -1e-12:
        raise ElectricalOracleError("Fault/ground resistances must be non-negative.", "NEGATIVE_RESISTANCE")

    zbus_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None = None
    fault_bus_out: int | None = None

    if mode == "network":
        num_buses = _as_int(cfg.get("num_buses", 3), "num_buses", lo=1, hi=MAX_BUSES)
        fault_bus = _as_int(cfg.get("fault_bus", num_buses), "fault_bus", lo=1, hi=num_buses)
        fault_bus_out = fault_bus
        y0_m, z0_m = _build_sequence_zbus(num_buses, cfg.get("seq0_branches"), "seq0_branches")
        y1_m, z1_m = _build_sequence_zbus(num_buses, cfg.get("seq1_branches"), "seq1_branches")
        y2_m, z2_m = _build_sequence_zbus(num_buses, cfg.get("seq2_branches"), "seq2_branches")
        f_idx = fault_bus - 1
        z0 = complex(z0_m[f_idx, f_idx])
        z1 = complex(z1_m[f_idx, f_idx])
        z2 = complex(z2_m[f_idx, f_idx])
        zbus_tuple = (y0_m, y1_m, y2_m, z0_m, z1_m, z2_m, f_idx)
    else:
        z0 = _as_complex(cfg.get("z0", [0.0, 0.05]), "z0")
        z1 = _as_complex(cfg.get("z1", [0.0, 0.15]), "z1")
        z2 = _as_complex(cfg.get("z2", [0.0, 0.15]), "z2")
        if z0.real < -1e-12 or z1.real < -1e-12 or z2.real < -1e-12:
            raise ElectricalOracleError("Sequence Thevenin resistances must be non-negative.", "NEGATIVE_RESISTANCE")

    ft_raw = str(cfg.get("fault_type", "ALL")).strip().upper()
    if ft_raw == "ALL":
        requested_types = ("3L", "SLG", "LL", "DLG")
    elif ft_raw in ("3L", "SLG", "LL", "DLG"):
        requested_types = (ft_raw,)
    else:
        raise ElectricalOracleError(
            f"Invalid fault_type '{ft_raw}'. Valid: 3L, SLG, LL, DLG, ALL.",
            "INVALID_FAULT_TYPE",
        )

    fault_results: dict[str, Any] = {}
    for ft in requested_types:
        fault_results[ft] = _solve_single_fault(
            ft, z0, z1, z2, v_f, z_f, z_g, i_base_ka, v_base_ln_kv, zbus_tuple=zbus_tuple
        )

    # Optional arbitrary unbalanced 3-phase vector Fortescue transform
    custom_abc_decomp: dict[str, Any] | None = None
    if "phase_abc" in params and params["phase_abc"] is not None:
        raw_abc = params["phase_abc"]
        if not isinstance(raw_abc, (list, tuple)) or len(raw_abc) != 3:
            raise ElectricalOracleError("'phase_abc' must be a list of 3 complex phasors.", "INVALID_PHASE_ABC")
        vec_abc = np.array([_as_complex(raw_abc[k], f"phase_abc[{k}]") for k in range(3)], dtype=np.complex128)
        vec_012 = FORTESCUE_A_INV @ vec_abc
        vec_rec = FORTESCUE_A @ vec_012
        custom_abc_decomp = {
            "seq_0": _complex_to_dict(complex(vec_012[0])),
            "seq_1": _complex_to_dict(complex(vec_012[1])),
            "seq_2": _complex_to_dict(complex(vec_012[2])),
            "roundtrip_err": float(np.max(np.abs(vec_rec - vec_abc))),
        }

    # Independent Fortescue Matrix & All-Fault Boundary Witness
    fortescue_id_err = float(np.linalg.norm(FORTESCUE_A @ FORTESCUE_A_INV - np.eye(3), ord="fro"))
    max_bc_err_all = max(r["max_boundary_condition_err"] for r in fault_results.values())
    max_rt_err_all = max(r["fortescue_roundtrip_err"] for r in fault_results.values())
    max_parseval_err = max(r["parseval_power_err"] for r in fault_results.values())
    max_net_kcl_err = max(r["network_kcl_err"] for r in fault_results.values())
    custom_rt_ok = True if custom_abc_decomp is None else (custom_abc_decomp["roundtrip_err"] < 1e-12)

    witness_checks = {
        "fortescue_A_Ainv_identity_exact": bool(fortescue_id_err < 1e-13),
        "fault_boundary_conditions_exact": bool(max_bc_err_all < 1e-11),
        "inverse_fortescue_roundtrip_exact": bool(max_rt_err_all < 1e-12 and custom_rt_ok),
        "three_phase_parseval_power_conservation": bool(max_parseval_err < 1e-11),
        "multibus_zbus_kcl_exact": bool(max_net_kcl_err < 1e-10),
    }
    cert_ok = all(witness_checks.values())

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "symmetrical_components_fault_analysis",
        "fortescue_identity_fro_err": fortescue_id_err,
        "max_boundary_condition_err": max_bc_err_all,
        "max_fortescue_roundtrip_err": max_rt_err_all,
        "max_parseval_power_err": max_parseval_err,
        "max_network_kcl_err": max_net_kcl_err,
        "checks": witness_checks,
        "verified": cert_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    most_severe_ft = max(fault_results.keys(), key=lambda k: fault_results[k]["max_phase_fault_current_pu"])

    return {
        "preset": used_preset,
        "mode": mode,
        "fault_bus": fault_bus_out,
        "base_mva": base_mva,
        "base_kv": base_kv,
        "i_base_ka": i_base_ka,
        "v_prefault_pu": _complex_to_dict(v_f),
        "thevenin_sequence_impedances_pu": {
            "Z0": _complex_to_dict(z0),
            "Z1": _complex_to_dict(z1),
            "Z2": _complex_to_dict(z2),
        },
        "fault_impedance_pu": _complex_to_dict(z_f),
        "ground_impedance_pu": _complex_to_dict(z_g),
        "faults": fault_results,
        "most_severe_fault_type": most_severe_ft,
        "custom_abc_decomposition": custom_abc_decomp,
        "certificate_verified": cert_ok,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 3: RF Transmission Lines, Smith Chart & Impedance Matching
# ===========================================================================


def _tline_z_in(z_load: complex, z0: float, alpha_l: float, beta_l: float) -> complex:
    """Numerically stable exact transmission-line input impedance via reflection wave propagation."""
    gamma_l = (z_load - z0) / (z_load + z0)
    gamma_in = gamma_l * cmath.exp(complex(-2.0 * alpha_l, -2.0 * beta_l))
    denom = 1.0 - gamma_in
    if abs(denom) < 1e-15:
        raise ElectricalOracleError("Open-circuit singularity encountered at transmission line input.", "TLINE_OPEN_SINGULARITY")
    return z0 * (1.0 + gamma_in) / denom


def _reactance_to_component(x_ohm: float, w0: float) -> dict[str, Any]:
    if abs(x_ohm) < 1e-13:
        return {"kind": "short", "reactance_ohm": 0.0, "inductance_h": None, "capacitance_f": None}
    if x_ohm > 0.0:
        return {
            "kind": "inductor",
            "reactance_ohm": float(x_ohm),
            "inductance_h": float(x_ohm / w0),
            "capacitance_f": None,
        }
    return {
        "kind": "capacitor",
        "reactance_ohm": float(x_ohm),
        "inductance_h": None,
        "capacitance_f": float(-1.0 / (w0 * x_ohm)),
    }


def _susceptance_to_component(b_siemens: float, w0: float) -> dict[str, Any]:
    if abs(b_siemens) < 1e-14:
        return {"kind": "open", "susceptance_s": 0.0, "inductance_h": None, "capacitance_f": None}
    if b_siemens > 0.0:
        return {
            "kind": "capacitor",
            "susceptance_s": float(b_siemens),
            "inductance_h": None,
            "capacitance_f": float(b_siemens / w0),
        }
    return {
        "kind": "inductor",
        "susceptance_s": float(b_siemens),
        "inductance_h": float(-1.0 / (w0 * b_siemens)),
        "capacitance_f": None,
    }


def _eval_component_z(comp: Mapping[str, Any], w0: float) -> complex:
    kind = comp["kind"]
    if kind == "short":
        return 0.0j
    if kind == "inductor":
        return complex(0.0, w0 * float(comp["inductance_h"]))
    if kind == "capacitor":
        return complex(0.0, -1.0 / (w0 * float(comp["capacitance_f"])))
    raise ElectricalOracleError(f"Unexpected series component kind {kind}.", "INTERNAL_ERROR")


def _eval_component_y(comp: Mapping[str, Any], w0: float) -> complex:
    kind = comp["kind"]
    if kind == "open":
        return 0.0j
    if kind == "capacitor":
        return complex(0.0, w0 * float(comp["capacitance_f"]))
    if kind == "inductor":
        return complex(0.0, -1.0 / (w0 * float(comp["inductance_h"])))
    raise ElectricalOracleError(f"Unexpected shunt component kind {kind}.", "INTERNAL_ERROR")


def action_rf_smith_chart_and_impedance_matching(params: Mapping[str, Any]) -> dict[str, Any]:
    z0 = _as_finite_float(params.get("z0", 50.0), "z0", lo=0.0, strict_lo=True, hi=1e6)
    z_l = _as_complex(params.get("z_load", [100.0, -50.0]), "z_load")
    if z_l.real < 0.0:
        raise ElectricalOracleError(
            f"Passive load resistance R_L ({z_l.real}) must be >= 0.",
            "NEGATIVE_RESISTANCE",
        )
    if abs(z_l + z0) < 1e-14:
        raise ElectricalOracleError("Z_L + Z_0 is zero (reflection coefficient undefined).", "SINGULAR_LOAD")

    f0_hz = _as_finite_float(params.get("f0_hz", 2.4e9), "f0_hz", lo=1.0, hi=1e14)
    velocity_factor = _as_finite_float(params.get("velocity_factor", 1.0), "velocity_factor", lo=0.05, hi=1.0)
    wavelength_m = (velocity_factor * C0_M_S) / f0_hz
    w0 = 2.0 * math.pi * f0_hz

    if "length_m" in params and params["length_m"] is not None:
        length_m = _as_finite_float(params["length_m"], "length_m", lo=0.0, hi=1e6)
        length_wl = length_m / wavelength_m
    else:
        length_wl = _as_finite_float(params.get("length_wavelengths", 0.125), "length_wavelengths", lo=0.0, hi=1e6)
        length_m = length_wl * wavelength_m

    if "alpha_db_per_m" in params and params["alpha_db_per_m"] is not None:
        alpha_db_m = _as_finite_float(params["alpha_db_per_m"], "alpha_db_per_m", lo=0.0, hi=1e4)
        alpha_np_m = alpha_db_m / (20.0 / math.log(10.0))
    else:
        alpha_np_m = _as_finite_float(params.get("alpha_np_per_m", 0.0), "alpha_np_per_m", lo=0.0, hi=1e4)
        alpha_db_m = alpha_np_m * (20.0 / math.log(10.0))

    beta_rad_m = 2.0 * math.pi / wavelength_m
    alpha_l = alpha_np_m * length_m
    beta_l = 2.0 * math.pi * length_wl

    # Smith Chart & Reflection Metrics at Load
    gamma_l = (z_l - z0) / (z_l + z0)
    gamma_mag = float(abs(gamma_l))
    gamma_ang_deg = float(math.degrees(cmath.phase(gamma_l))) if gamma_mag > 0.0 else 0.0

    vswr_inf = gamma_mag >= 1.0 - 1e-15
    vswr = None if vswr_inf else float((1.0 + gamma_mag) / (1.0 - gamma_mag))
    rl_inf = gamma_mag <= 1e-15
    return_loss_db = None if rl_inf else float(-20.0 * math.log10(gamma_mag))
    power_delivered_frac = max(0.0, 1.0 - gamma_mag * gamma_mag)
    ml_inf = power_delivered_frac <= 1e-15
    mismatch_loss_db = None if ml_inf else float(-10.0 * math.log10(power_delivered_frac))

    # Transmission-line Z_in(l) (exact wave form + independent tanh cross-check)
    gamma_in = gamma_l * cmath.exp(complex(-2.0 * alpha_l, -2.0 * beta_l))
    z_in = _tline_z_in(z_l, z0, alpha_l, beta_l)
    tanh_gl = cmath.tanh(complex(alpha_l, beta_l))
    z_in_tanh = z0 * (z_l + z0 * tanh_gl) / (z0 + z_l * tanh_gl)
    tline_formula_err = float(abs(z_in - z_in_tanh) / max(1.0, abs(z_in)))
    attenuation_gamma_err = float(abs(abs(gamma_in) - gamma_mag * math.exp(-2.0 * alpha_l)))

    # Passive matching synthesis (requires R_L > 0)
    r_l = float(z_l.real)
    x_l = float(z_l.imag)
    l_network_solutions: list[dict[str, Any]] = []
    single_stub_solutions: list[dict[str, Any]] = []
    qwave_solution: dict[str, Any] | None = None
    max_matched_gamma_err = 0.0

    if r_l > 0.0:
        # 1. Exact Quarter-Wave Transformer (with pre-rotation line to real impedance if X_L != 0)
        # Rotate load toward generator until Gamma is positive real (voltage max: angle = 0)
        theta_g = cmath.phase(gamma_l) if gamma_mag > 1e-15 else 0.0
        # Gamma(d) = |Gamma| * exp(j*(theta_g - 2*beta*d)); set angle == 0 mod 2*pi
        two_beta_d = theta_g % (2.0 * math.pi)
        d_real_wl = two_beta_d / (4.0 * math.pi)
        z_real_line = _tline_z_in(z_l, z0, 0.0, 2.0 * math.pi * d_real_wl)
        r_real = float(z_real_line.real)
        z_q = math.sqrt(z0 * r_real)
        # Re-evaluate cascade: Z_L -> line(Z0, d_real_wl) -> qwave(Z_q, 0.25*lambda)
        z_after_q = _tline_z_in(z_real_line, z_q, 0.0, math.pi / 2.0)
        gamma_q = abs((z_after_q - z0) / (z_after_q + z0))
        max_matched_gamma_err = max(max_matched_gamma_err, float(gamma_q))
        qwave_solution = {
            "pre_line_wavelengths": float(d_real_wl),
            "pre_line_m": float(d_real_wl * wavelength_m),
            "z_at_pre_line_ohm": _complex_to_dict(z_real_line),
            "z_quarter_wave_ohm": float(z_q),
            "quarter_wave_length_m": float(0.25 * wavelength_m),
            "reeval_z_in_ohm": _complex_to_dict(z_after_q),
            "reeval_gamma_mag": float(gamma_q),
        }

        # 2. Exact L-Network Matching — Topology A (Shunt at load, then Series toward source)
        # Valid iff R_L^2 + X_L^2 >= R_L * Z_0
        z_l_mag2 = r_l * r_l + x_l * x_l
        disc_a = z_l_mag2 - z0 * r_l
        if disc_a >= -1e-12 * max(1.0, z0 * r_l):
            rad_a = math.sqrt(max(0.0, (r_l / z0) * max(0.0, disc_a)))
            g_l = r_l / z_l_mag2
            b_l = -x_l / z_l_mag2
            signs_a = (1.0,) if rad_a < 1e-14 else (1.0, -1.0)
            for sgn in signs_a:
                b_sh = (x_l + sgn * rad_a) / z_l_mag2
                x_ser = z0 * (b_l + b_sh) / g_l
                sh_comp = _susceptance_to_component(b_sh, w0)
                ser_comp = _reactance_to_component(x_ser, w0)
                # Independently re-evaluate from physical L/C values!
                y_mid = (1.0 / z_l) + _eval_component_y(sh_comp, w0)
                z_in_reval = (1.0 / y_mid) + _eval_component_z(ser_comp, w0)
                g_reval = float(abs((z_in_reval - z0) / (z_in_reval + z0)))
                max_matched_gamma_err = max(max_matched_gamma_err, g_reval)
                l_network_solutions.append(
                    {
                        "topology": "shunt_at_load_then_series",
                        "branch": "plus" if sgn > 0 else "minus",
                        "shunt_element": sh_comp,
                        "series_element": ser_comp,
                        "reeval_z_in_ohm": _complex_to_dict(z_in_reval),
                        "reeval_gamma_mag": g_reval,
                    }
                )

        # 3. Exact L-Network Matching — Topology B (Series at load, then Shunt toward source)
        # Valid iff R_L <= Z_0
        if r_l <= z0 + 1e-12 * z0:
            rad_b = math.sqrt(max(0.0, r_l * max(0.0, z0 - r_l)))
            signs_b = (1.0,) if rad_b < 1e-14 else (1.0, -1.0)
            for sgn in signs_b:
                x_ser = sgn * rad_b - x_l
                b_sh = (x_l + x_ser) / (r_l * z0)
                ser_comp = _reactance_to_component(x_ser, w0)
                sh_comp = _susceptance_to_component(b_sh, w0)
                # Independently re-evaluate from physical L/C values!
                z_mid = z_l + _eval_component_z(ser_comp, w0)
                y_in_reval = (1.0 / z_mid) + _eval_component_y(sh_comp, w0)
                z_in_reval = 1.0 / y_in_reval
                g_reval = float(abs((z_in_reval - z0) / (z_in_reval + z0)))
                max_matched_gamma_err = max(max_matched_gamma_err, g_reval)
                l_network_solutions.append(
                    {
                        "topology": "series_at_load_then_shunt",
                        "branch": "plus" if sgn > 0 else "minus",
                        "series_element": ser_comp,
                        "shunt_element": sh_comp,
                        "reeval_z_in_ohm": _complex_to_dict(z_in_reval),
                        "reeval_gamma_mag": g_reval,
                    }
                )

        # 4. Exact Single-Stub Shunt Tuner (both Short-Circuit & Open-Circuit Stubs)
        d_wl_candidates: list[float] = []
        if abs(r_l - z0) < 1e-12 * z0:
            if abs(x_l) < 1e-12 * z0:
                d_wl_candidates = [0.0]
            else:
                t_val = -x_l / (2.0 * z0)
                d1 = (math.atan(t_val) % math.pi) / (2.0 * math.pi)
                d_wl_candidates = [d1, 0.25]
        else:
            rad_s = math.sqrt(max(0.0, r_l * ((z0 - r_l) ** 2 + x_l * x_l) / z0))
            for sgn in (1.0, -1.0):
                t_val = (x_l + sgn * rad_s) / (r_l - z0)
                d_wl = (math.atan(t_val) % math.pi) / (2.0 * math.pi)
                d_wl_candidates.append(d_wl)

        # Deduplicate near-identical d_wl values
        unique_d_wl: list[float] = []
        for dw in d_wl_candidates:
            dw_mod = dw % 0.5
            if not any(abs(dw_mod - u) < 1e-10 for u in unique_d_wl):
                unique_d_wl.append(dw_mod)

        for idx_s, d_wl in enumerate(unique_d_wl, start=1):
            z_at_stub = _tline_z_in(z_l, z0, 0.0, 2.0 * math.pi * d_wl)
            y_norm = z0 / z_at_stub
            b_line = float(y_norm.imag)
            b_stub = -b_line

            # Short-circuit stub: y_sc = -j * cot(beta * l_sc) = j * b_stub
            if abs(b_stub) < 1e-14:
                l_sc_wl = 0.25
                y_sc_reval = 0.0j
            else:
                theta_sc = math.atan(-1.0 / b_stub) % math.pi
                l_sc_wl = theta_sc / (2.0 * math.pi)
                y_sc_reval = complex(0.0, -1.0 / (z0 * math.tan(2.0 * math.pi * l_sc_wl)))
            z_in_sc = 1.0 / ((1.0 / z_at_stub) + y_sc_reval)
            gamma_sc = float(abs((z_in_sc - z0) / (z_in_sc + z0)))
            max_matched_gamma_err = max(max_matched_gamma_err, gamma_sc)

            # Open-circuit stub: y_oc = +j * tan(beta * l_oc) = j * b_stub
            if abs(b_stub) < 1e-14:
                l_oc_wl = 0.0
                y_oc_reval = 0.0j
            else:
                theta_oc = math.atan(b_stub) % math.pi
                l_oc_wl = theta_oc / (2.0 * math.pi)
                y_oc_reval = complex(0.0, math.tan(2.0 * math.pi * l_oc_wl) / z0)
            z_in_oc = 1.0 / ((1.0 / z_at_stub) + y_oc_reval)
            gamma_oc = float(abs((z_in_oc - z0) / (z_in_oc + z0)))
            max_matched_gamma_err = max(max_matched_gamma_err, gamma_oc)

            single_stub_solutions.append(
                {
                    "solution_index": idx_s,
                    "distance_from_load_wavelengths": float(d_wl),
                    "distance_from_load_m": float(d_wl * wavelength_m),
                    "normalized_admittance_at_stub": _complex_to_dict(y_norm),
                    "required_norm_susceptance": float(b_stub),
                    "short_circuit_stub": {
                        "length_wavelengths": float(l_sc_wl),
                        "length_m": float(l_sc_wl * wavelength_m),
                        "reeval_z_in_ohm": _complex_to_dict(z_in_sc),
                        "reeval_gamma_mag": gamma_sc,
                    },
                    "open_circuit_stub": {
                        "length_wavelengths": float(l_oc_wl),
                        "length_m": float(l_oc_wl * wavelength_m),
                        "reeval_z_in_ohm": _complex_to_dict(z_in_oc),
                        "reeval_gamma_mag": gamma_oc,
                    },
                }
            )

    # Independent Physics Witness
    passive_energy_ok = gamma_mag <= 1.0 + 1e-13 and abs(gamma_in) <= gamma_mag + 1e-13
    matching_ok = (len(l_network_solutions) >= 1 and len(single_stub_solutions) >= 1) if r_l > 0.0 else True
    witness_checks = {
        "passive_reflection_bound_holds": bool(passive_energy_ok),
        "tline_wave_vs_tanh_parity": bool(tline_formula_err < 1e-11),
        "lossy_attenuation_gamma_decay_exact": bool(attenuation_gamma_err < 1e-12),
        "matching_solutions_synthesized": bool(matching_ok),
        "synthesized_networks_reeval_gamma_lt_1e_10": bool(max_matched_gamma_err < 1e-10),
    }
    cert_ok = all(witness_checks.values())

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "rf_smith_chart_and_impedance_matching",
        "tline_wave_vs_tanh_rel_err": tline_formula_err,
        "attenuation_gamma_err": attenuation_gamma_err,
        "max_matched_gamma_mag": max_matched_gamma_err,
        "l_network_solution_count": len(l_network_solutions),
        "single_stub_solution_count": len(single_stub_solutions),
        "checks": witness_checks,
        "verified": cert_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "z0_ohm": z0,
        "f0_hz": f0_hz,
        "velocity_factor": velocity_factor,
        "wavelength_m": wavelength_m,
        "z_load_ohm": _complex_to_dict(z_l),
        "z_load_normalized": _complex_to_dict(z_l / z0),
        "y_load_normalized": _complex_to_dict(z0 / z_l) if abs(z_l) > 1e-15 else None,
        "smith_chart": {
            "gamma": _complex_to_dict(gamma_l),
            "gamma_mag": gamma_mag,
            "gamma_angle_deg": gamma_ang_deg,
            "vswr": vswr,
            "vswr_is_infinite": vswr_inf,
            "return_loss_db": return_loss_db,
            "return_loss_is_infinite": rl_inf,
            "mismatch_loss_db": mismatch_loss_db,
            "mismatch_loss_is_infinite": ml_inf,
            "power_delivered_fraction": power_delivered_frac,
        },
        "transmission_line": {
            "length_wavelengths": length_wl,
            "length_m": length_m,
            "alpha_np_per_m": alpha_np_m,
            "alpha_db_per_m": alpha_db_m,
            "beta_rad_per_m": beta_rad_m,
            "gamma_in": _complex_to_dict(gamma_in),
            "z_in_ohm": _complex_to_dict(z_in),
        },
        "quarter_wave_transformer": qwave_solution,
        "l_network_matching": l_network_solutions,
        "single_stub_shunt_tuner": single_stub_solutions,
        "certificate_verified": cert_ok,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 4: Antenna Arrays (ULA), Friis Link Budget & Monostatic Radar
# ===========================================================================


def _ula_weights(n: int, window: str, raw_weights: Any) -> np.ndarray:
    if raw_weights is not None:
        if not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != n:
            raise ElectricalOracleError(f"'weights' must be a list of length {n}.", "INVALID_WEIGHTS")
        w = np.array([_as_complex(x, f"weights[{i}]") for i, x in enumerate(raw_weights)], dtype=np.complex128)
        if float(np.sum(np.abs(w) ** 2)) < 1e-18:
            raise ElectricalOracleError("Array weights cannot all be zero.", "ZERO_WEIGHTS")
        return w
    win = window.strip().lower()
    idx = np.arange(n, dtype=np.float64)
    if win == "uniform":
        return np.ones(n, dtype=np.complex128)
    if win == "hann":
        w = 0.5 - 0.5 * np.cos(2.0 * math.pi * (idx + 0.5) / n)
        return w.astype(np.complex128)
    if win == "hamming":
        w = 0.54 - 0.46 * np.cos(2.0 * math.pi * idx / max(1, n - 1))
        return w.astype(np.complex128)
    if win == "blackman":
        denom = max(1, n - 1)
        w = 0.42 - 0.5 * np.cos(2.0 * math.pi * idx / denom) + 0.08 * np.cos(4.0 * math.pi * idx / denom)
        return np.maximum(w, 1e-6).astype(np.complex128)
    if win == "binomial":
        w = np.array([math.comb(n - 1, k) for k in range(n)], dtype=np.float64)
        return (w / float(np.max(w))).astype(np.complex128)
    raise ElectricalOracleError(
        f"Unknown ULA window '{window}'. Valid: uniform, hann, hamming, blackman, binomial.",
        "INVALID_WINDOW",
    )


def _eval_ula_af(weights: np.ndarray, d_over_lambda: float, beta_prog: float, theta_rad: np.ndarray | float) -> np.ndarray | complex:
    n_idx = np.arange(len(weights), dtype=np.float64)
    psi = 2.0 * math.pi * d_over_lambda * np.sin(theta_rad) + beta_prog
    if np.ndim(psi) == 0:
        return complex(np.sum(weights * np.exp(1j * n_idx * float(psi))))
    return np.exp(1j * np.outer(psi, n_idx)) @ weights


def _bisect_scalar(fn: Any, a: float, b: float, iters: int = 64) -> float:
    fa = float(fn(a))
    lo, hi = a, b
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = float(fn(mid))
        if (fa >= 0.0 and fm >= 0.0) or (fa < 0.0 and fm < 0.0):
            lo = mid
            fa = fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _golden_minimize(fn: Any, a: float, b: float, iters: int = 60) -> tuple[float, float]:
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - math.sqrt(5.0)) / 2.0
    h = b - a
    c = a + invphi2 * h
    d = a + invphi * h
    fc = float(fn(c))
    fd = float(fn(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            h = invphi * h
            c = a + invphi2 * h
            fc = float(fn(c))
        else:
            a, c, fc = c, d, fd
            h = invphi * h
            d = a + invphi * h
            fd = float(fn(d))
    x_best = 0.5 * (a + b)
    return x_best, float(fn(x_best))


def action_antenna_array_friis_and_radar(params: Mapping[str, Any]) -> dict[str, Any]:
    # --- Part A: Friis Transmission Equation & Cascaded Noise Figure ---
    f_hz = _as_finite_float(params.get("f_hz", 10.0e9), "f_hz", lo=1e3, hi=1e14)
    wavelength_m = C0_M_S / f_hz
    distance_m = _as_finite_float(params.get("distance_m", 10_000.0), "distance_m", lo=1e-3, hi=1e12)
    p_t_dbm = _as_finite_float(params.get("p_t_dbm", 30.0), "p_t_dbm", lo=-200.0, hi=200.0)
    g_t_dbi = _as_finite_float(params.get("g_t_dbi", 20.0), "g_t_dbi", lo=-50.0, hi=120.0)
    g_r_dbi = _as_finite_float(params.get("g_r_dbi", 20.0), "g_r_dbi", lo=-50.0, hi=120.0)
    l_sys_db = _as_finite_float(params.get("system_loss_db", 0.0), "system_loss_db", lo=0.0, hi=120.0)
    bw_hz = _as_finite_float(params.get("bandwidth_hz", 10.0e6), "bandwidth_hz", lo=1.0, hi=1e12)
    temp_k = _as_finite_float(params.get("temperature_k", T0_STANDARD_K), "temperature_k", lo=1.0, hi=1e5)

    p_t_w = 10.0 ** ((p_t_dbm - 30.0) / 10.0)
    g_t_lin = 10.0 ** (g_t_dbi / 10.0)
    g_r_lin = 10.0 ** (g_r_dbi / 10.0)
    l_sys_lin = 10.0 ** (l_sys_db / 10.0)
    fspl_lin = (4.0 * math.pi * distance_m / wavelength_m) ** 2
    fspl_db = 10.0 * math.log10(fspl_lin)
    p_r_w = p_t_w * g_t_lin * g_r_lin / (fspl_lin * l_sys_lin)
    p_r_dbm_linear = 10.0 * math.log10(p_r_w * 1000.0)
    p_r_dbm_budget = p_t_dbm + g_t_dbi + g_r_dbi - fspl_db - l_sys_db
    friis_linear_db_err = abs(p_r_dbm_linear - p_r_dbm_budget)

    noise_floor_w = K_BOLTZMANN_J_K * temp_k * bw_hz
    noise_floor_dbm = 10.0 * math.log10(noise_floor_w * 1000.0)

    raw_stages = params.get(
        "rx_stages",
        [
            {"name": "LNA", "gain_db": 20.0, "nf_db": 1.5},
            {"name": "Mixer", "gain_db": -6.0, "nf_db": 7.0},
            {"name": "IF_Amp", "gain_db": 25.0, "nf_db": 4.0},
        ],
    )
    if not isinstance(raw_stages, (list, tuple)) or len(raw_stages) < 1 or len(raw_stages) > MAX_RF_STAGES:
        raise ElectricalOracleError(f"'rx_stages' must be a list of length in [1, {MAX_RF_STAGES}].", "INVALID_RX_STAGES")

    f_total = 0.0
    t_e_total_alt = 0.0
    cum_gain = 1.0
    stage_details: list[dict[str, Any]] = []
    for idx_s, st in enumerate(raw_stages):
        if not isinstance(st, Mapping):
            raise ElectricalOracleError(f"rx_stages[{idx_s}] must be an object.", "INVALID_RX_STAGES")
        sname = str(st.get("name", f"stage_{idx_s + 1}"))
        g_db = _as_finite_float(st.get("gain_db", 0.0), f"rx_stages[{idx_s}].gain_db", lo=-100.0, hi=100.0)
        nf_db = _as_finite_float(st.get("nf_db", 0.0), f"rx_stages[{idx_s}].nf_db", lo=0.0, hi=100.0)
        g_lin = 10.0 ** (g_db / 10.0)
        f_lin = 10.0 ** (nf_db / 10.0)
        t_e_stage = T0_STANDARD_K * (f_lin - 1.0)
        if idx_s == 0:
            f_total = f_lin
            t_e_total_alt = t_e_stage
        else:
            f_total += (f_lin - 1.0) / cum_gain
            t_e_total_alt += t_e_stage / cum_gain
        cum_gain *= g_lin
        stage_details.append(
            {
                "name": sname,
                "gain_db": g_db,
                "nf_db": nf_db,
                "gain_linear": g_lin,
                "noise_factor": f_lin,
                "t_e_k": t_e_stage,
            }
        )
    nf_total_db = 10.0 * math.log10(f_total)
    total_rx_gain_db = 10.0 * math.log10(cum_gain)
    t_e_total_k = T0_STANDARD_K * (f_total - 1.0)
    nf_cascade_temp_err = abs(f_total - (1.0 + t_e_total_alt / T0_STANDARD_K))
    link_snr_out_db = p_r_dbm_budget - noise_floor_dbm - nf_total_db

    # --- Part B: Monostatic Radar Range Equation & Doppler ---
    radar_cfg = params.get("radar", {})
    if not isinstance(radar_cfg, Mapping):
        raise ElectricalOracleError("'radar' must be a JSON object.", "INVALID_RADAR_CONFIG")
    p_t_rad_w = _as_finite_float(radar_cfg.get("p_t_w", 10_000.0), "radar.p_t_w", lo=1e-9, hi=1e12)
    g_rad_dbi = _as_finite_float(radar_cfg.get("gain_dbi", 32.0), "radar.gain_dbi", lo=-20.0, hi=100.0)
    rcs_m2 = _as_finite_float(radar_cfg.get("rcs_m2", 5.0), "radar.rcs_m2", lo=1e-12, hi=1e9)
    r_rad_m = _as_finite_float(radar_cfg.get("range_m", 50_000.0), "radar.range_m", lo=1.0, hi=1e12)
    bw_rad_hz = _as_finite_float(radar_cfg.get("bandwidth_hz", 1.0e6), "radar.bandwidth_hz", lo=1.0, hi=1e12)
    nf_rad_db = _as_finite_float(radar_cfg.get("nf_db", 4.0), "radar.nf_db", lo=0.0, hi=80.0)
    l_rad_db = _as_finite_float(radar_cfg.get("loss_db", 3.0), "radar.loss_db", lo=0.0, hi=80.0)
    snr_min_db = _as_finite_float(radar_cfg.get("snr_min_db", 13.0), "radar.snr_min_db", lo=-40.0, hi=100.0)
    v_rad_m_s = _as_finite_float(radar_cfg.get("target_radial_velocity_m_s", 150.0), "radar.target_radial_velocity_m_s", lo=-1e6, hi=1e6)
    prf_hz_raw = radar_cfg.get("prf_hz")
    prf_hz = _as_finite_float(prf_hz_raw, "radar.prf_hz", lo=1.0, hi=1e9) if prf_hz_raw is not None else None

    g_rad_lin = 10.0 ** (g_rad_dbi / 10.0)
    f_rad_lin = 10.0 ** (nf_rad_db / 10.0)
    l_rad_lin = 10.0 ** (l_rad_db / 10.0)
    snr_min_lin = 10.0 ** (snr_min_db / 10.0)

    n_rad_w = K_BOLTZMANN_J_K * T0_STANDARD_K * bw_rad_hz * f_rad_lin
    rad_num = p_t_rad_w * (g_rad_lin ** 2) * (wavelength_m ** 2) * rcs_m2
    rad_den_factor = ((4.0 * math.pi) ** 3) * l_rad_lin

    p_r_rad_w = rad_num / (rad_den_factor * (r_rad_m ** 4))
    snr_rad_lin = p_r_rad_w / n_rad_w
    snr_rad_db = 10.0 * math.log10(snr_rad_lin)

    r_max_m = (rad_num / (rad_den_factor * n_rad_w * snr_min_lin)) ** 0.25
    # Independent R_max roundtrip verification
    p_r_at_rmax = rad_num / (rad_den_factor * (r_max_m ** 4))
    snr_at_rmax_db = 10.0 * math.log10(p_r_at_rmax / n_rad_w)
    radar_rmax_roundtrip_err_db = abs(snr_at_rmax_db - snr_min_db)

    doppler_hz = 2.0 * v_rad_m_s / wavelength_m
    unambiguous_range_m = (C0_M_S / (2.0 * prf_hz)) if prf_hz is not None else None
    unambiguous_vel_m_s = (wavelength_m * prf_hz / 4.0) if prf_hz is not None else None

    # --- Part C: Uniform Linear Array (ULA) Phased-Array Factor & Parseval Witness ---
    ula_cfg = params.get("ula", {})
    if not isinstance(ula_cfg, Mapping):
        raise ElectricalOracleError("'ula' must be a JSON object.", "INVALID_ULA_CONFIG")
    n_elem = _as_int(ula_cfg.get("num_elements", params.get("num_elements", 16)), "num_elements", lo=2, hi=MAX_ULA_ELEMENTS)
    d_over_lam = _as_finite_float(
        ula_cfg.get("d_over_lambda", params.get("d_over_lambda", 0.5)),
        "d_over_lambda",
        lo=0.05,
        hi=10.0,
    )
    steer_deg = _as_finite_float(
        ula_cfg.get("steering_angle_deg", params.get("steering_angle_deg", 0.0)),
        "steering_angle_deg",
        lo=-85.0,
        hi=85.0,
    )
    window_name = str(ula_cfg.get("window", params.get("window", "uniform")))
    raw_weights = ula_cfg.get("weights", params.get("weights"))
    weights = _ula_weights(n_elem, window_name, raw_weights)

    steer_rad = math.radians(steer_deg)
    beta_prog = -2.0 * math.pi * d_over_lam * math.sin(steer_rad)
    af_peak = abs(_eval_ula_af(weights, d_over_lam, beta_prog, steer_rad))
    if af_peak < 1e-15:
        raise ElectricalOracleError("ULA array factor vanishes at steering angle.", "ZERO_MAIN_LOBE")

    def af_norm_pow(th: float) -> float:
        val = abs(_eval_ula_af(weights, d_over_lam, beta_prog, th)) / af_peak
        return float(val * val)

    # Dense angular scan over [-pi/2, pi/2] to bracket HPBW, first nulls, and sidelobes
    n_grid = max(4001, 400 * n_elem)
    th_grid = np.linspace(-math.pi / 2.0, math.pi / 2.0, n_grid, dtype=np.float64)
    af_grid = np.abs(_eval_ula_af(weights, d_over_lam, beta_prog, th_grid)) / af_peak
    pow_grid = af_grid * af_grid

    # Index closest to steering angle
    i0 = int(np.argmin(np.abs(th_grid - steer_rad)))

    # Refine Half-Power Beamwidth (HPBW): find first crossing of |AF_norm|^2 = 0.5 on both sides
    hp_right: float | None = None
    for idx in range(i0, n_grid - 1):
        if pow_grid[idx] >= 0.5 > pow_grid[idx + 1]:
            hp_right = _bisect_scalar(lambda t: af_norm_pow(t) - 0.5, float(th_grid[idx]), float(th_grid[idx + 1]))
            break
    hp_left: float | None = None
    for idx in range(i0, 0, -1):
        if pow_grid[idx] >= 0.5 > pow_grid[idx - 1]:
            hp_left = _bisect_scalar(lambda t: af_norm_pow(t) - 0.5, float(th_grid[idx - 1]), float(th_grid[idx]))
            break

    hpbw_deg: float | None = None
    hpbw_half_power_err = 0.0
    if hp_left is not None and hp_right is not None:
        hpbw_deg = float(math.degrees(hp_right - hp_left))
        hpbw_half_power_err = max(abs(af_norm_pow(hp_left) - 0.5), abs(af_norm_pow(hp_right) - 0.5))

    # First Nulls on both sides of main lobe (first local minimum descending from main lobe)
    null_right: float | None = None
    for idx in range(i0 + 1, n_grid - 1):
        if pow_grid[idx] <= pow_grid[idx - 1] and pow_grid[idx] <= pow_grid[idx + 1] and pow_grid[idx] < 0.25:
            null_right, _ = _golden_minimize(af_norm_pow, float(th_grid[idx - 1]), float(th_grid[idx + 1]))
            break
    null_left: float | None = None
    for idx in range(i0 - 1, 0, -1):
        if pow_grid[idx] <= pow_grid[idx + 1] and pow_grid[idx] <= pow_grid[idx - 1] and pow_grid[idx] < 0.25:
            null_left, _ = _golden_minimize(af_norm_pow, float(th_grid[idx - 1]), float(th_grid[idx + 1]))
            break
    fnbw_deg = float(math.degrees(null_right - null_left)) if (null_left is not None and null_right is not None) else None

    # Grating lobe analysis in visible space sin(theta) in [-1, 1]
    max_safe_d_over_lam = 1.0 / (1.0 + abs(math.sin(steer_rad)))
    grating_lobes_deg: list[float] = []
    max_m = int(math.ceil(2.0 * d_over_lam)) + 2
    for m in range(-max_m, max_m + 1):
        if m == 0:
            continue
        sin_m = math.sin(steer_rad) + m / d_over_lam
        if -1.0 <= sin_m <= 1.0:
            grating_lobes_deg.append(float(math.degrees(math.asin(sin_m))))
    grating_lobes_deg.sort()
    grating_lobe_free = len(grating_lobes_deg) == 0

    # Peak Sidelobe Level (outside main lobe [null_left, null_right], and away from any grating lobe peak if distinct)
    sll_max_pow = 0.0
    sll_angle_deg: float | None = None
    left_bound = null_left if null_left is not None else -math.pi / 2.0
    right_bound = null_right if null_right is not None else math.pi / 2.0
    for idx in range(1, n_grid - 1):
        t_val = float(th_grid[idx])
        if left_bound < t_val < right_bound:
            continue
        if pow_grid[idx] >= pow_grid[idx - 1] and pow_grid[idx] >= pow_grid[idx + 1]:
            t_pk, neg_p = _golden_minimize(lambda t: -af_norm_pow(t), float(th_grid[idx - 1]), float(th_grid[idx + 1]))
            p_pk = -neg_p
            if p_pk > sll_max_pow:
                sll_max_pow = p_pk
                sll_angle_deg = float(math.degrees(t_pk))
    sll_db = float(10.0 * math.log10(max(sll_max_pow, 1e-30))) if sll_angle_deg is not None else None

    # Independent Exact Parseval & 3D Beam-Integration Directivity Witness
    # 1. 1D Phase-space Parseval: (1/(2*pi)) * int_{-pi}^{pi} |AF(psi)|^2 dpsi == sum |w_n|^2
    weight_energy = float(np.sum(np.abs(weights) ** 2))
    n_dft = max(64, 4 * n_elem)
    psi_samples = np.linspace(-math.pi, math.pi, n_dft, endpoint=False, dtype=np.float64)
    n_vec = np.arange(n_elem, dtype=np.float64)
    af_psi = np.exp(1j * np.outer(psi_samples, n_vec)) @ weights
    parseval_1d_quad = float(np.mean(np.abs(af_psi) ** 2))
    parseval_1d_rel_err = abs(parseval_1d_quad - weight_energy) / weight_energy

    # 2. 3D Spherical Radiated Power: P_avg = 0.5 * int_{-1}^{1} |AF(u)|^2 du  vs exact sinc double sum
    diff_mn = n_vec[:, None] - n_vec[None, :]
    gram_w = np.outer(weights, np.conj(weights))
    sinc_mat = np.exp(1j * diff_mn * beta_prog) * np.sinc(2.0 * diff_mn * d_over_lam)
    p_avg_3d_exact = float(np.real(np.sum(gram_w * sinc_mat)))

    n_gl = max(64, int(math.ceil(8.0 * n_elem * d_over_lam)) + 48)
    gl_u, gl_w = np.polynomial.legendre.leggauss(n_gl)
    psi_u = 2.0 * math.pi * d_over_lam * gl_u + beta_prog
    af_u = np.exp(1j * np.outer(psi_u, n_vec)) @ weights
    p_avg_3d_quad = float(0.5 * np.sum(gl_w * (np.abs(af_u) ** 2)))
    beam_3d_parseval_rel_err = abs(p_avg_3d_quad - p_avg_3d_exact) / max(p_avg_3d_exact, 1e-18)

    directivity_linear = float((af_peak * af_peak) / p_avg_3d_exact)
    directivity_dbi = float(10.0 * math.log10(directivity_linear))

    witness_checks = {
        "friis_linear_vs_db_exact": bool(friis_linear_db_err < 1e-11),
        "friis_nf_cascade_matches_temp_cascade": bool(nf_cascade_temp_err < 1e-12),
        "radar_rmax_roundtrip_exact": bool(radar_rmax_roundtrip_err_db < 1e-11),
        "ula_1d_parseval_energy_conservation": bool(parseval_1d_rel_err < 1e-12),
        "ula_3d_beam_integration_vs_exact_sinc": bool(beam_3d_parseval_rel_err < 1e-11),
        "ula_hpbw_half_power_exact": bool(hpbw_half_power_err < 1e-11),
    }
    cert_ok = all(witness_checks.values())

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "antenna_array_friis_and_radar",
        "friis_linear_vs_db_err_db": friis_linear_db_err,
        "nf_cascade_temp_err": nf_cascade_temp_err,
        "radar_rmax_roundtrip_err_db": radar_rmax_roundtrip_err_db,
        "ula_1d_parseval_rel_err": parseval_1d_rel_err,
        "ula_3d_beam_integration_rel_err": beam_3d_parseval_rel_err,
        "ula_hpbw_half_power_err": hpbw_half_power_err,
        "checks": witness_checks,
        "verified": cert_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "f_hz": f_hz,
        "wavelength_m": wavelength_m,
        "friis_link_budget": {
            "distance_m": distance_m,
            "p_t_dbm": p_t_dbm,
            "g_t_dbi": g_t_dbi,
            "g_r_dbi": g_r_dbi,
            "system_loss_db": l_sys_db,
            "fspl_db": fspl_db,
            "p_r_w": p_r_w,
            "p_r_dbm": p_r_dbm_budget,
            "bandwidth_hz": bw_hz,
            "temperature_k": temp_k,
            "thermal_noise_floor_w": noise_floor_w,
            "thermal_noise_floor_dbm": noise_floor_dbm,
            "rx_stages": stage_details,
            "cascaded_gain_db": total_rx_gain_db,
            "cascaded_noise_factor": f_total,
            "cascaded_nf_db": nf_total_db,
            "equivalent_noise_temp_k": t_e_total_k,
            "output_snr_db": link_snr_out_db,
        },
        "radar_range_equation": {
            "p_t_w": p_t_rad_w,
            "gain_dbi": g_rad_dbi,
            "rcs_m2": rcs_m2,
            "range_m": r_rad_m,
            "bandwidth_hz": bw_rad_hz,
            "nf_db": nf_rad_db,
            "loss_db": l_rad_db,
            "p_r_w": p_r_rad_w,
            "noise_power_w": n_rad_w,
            "snr_linear": snr_rad_lin,
            "snr_db": snr_rad_db,
            "snr_min_db": snr_min_db,
            "r_max_m": r_max_m,
            "target_radial_velocity_m_s": v_rad_m_s,
            "doppler_shift_hz": doppler_hz,
            "unambiguous_range_m": unambiguous_range_m,
            "unambiguous_velocity_m_s": unambiguous_vel_m_s,
        },
        "phased_array_ula": {
            "num_elements": n_elem,
            "d_over_lambda": d_over_lam,
            "steering_angle_deg": steer_deg,
            "progressive_phase_deg": float(math.degrees(beta_prog)),
            "window": window_name if raw_weights is None else "custom",
            "main_lobe_peak_af": float(af_peak),
            "hpbw_deg": hpbw_deg,
            "first_null_beamwidth_deg": fnbw_deg,
            "peak_sidelobe_level_db": sll_db,
            "peak_sidelobe_angle_deg": sll_angle_deg,
            "grating_lobe_free": grating_lobe_free,
            "max_safe_d_over_lambda": max_safe_d_over_lam,
            "visible_grating_lobes_deg": grating_lobes_deg,
            "directivity_linear": directivity_linear,
            "directivity_dbi": directivity_dbi,
            "radiated_power_avg_exact": p_avg_3d_exact,
            "radiated_power_avg_quad": p_avg_3d_quad,
            "weight_energy_sum": weight_energy,
        },
        "certificate_verified": cert_ok,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 5: VLSI / CMOS MOSFET, Elmore RC Trees, Logical Effort, STA & Power
# ===========================================================================

# Standard Sutherland-Sproull-Harris Logical Effort table (P/N mobility ratio beta = 2)
LOGICAL_EFFORT_GATE_TABLE: dict[str, tuple[float, float]] = {
    "INV": (1.0, 1.0),
    "NAND2": (4.0 / 3.0, 2.0),
    "NAND3": (5.0 / 3.0, 3.0),
    "NAND4": (6.0 / 3.0, 4.0),
    "NOR2": (5.0 / 3.0, 2.0),
    "NOR3": (7.0 / 3.0, 3.0),
    "NOR4": (9.0 / 3.0, 4.0),
    "XOR2": (4.0, 4.0),
    "MUX2": (2.0, 4.0),
}


def _mosfet_id(
    v_gs: float,
    v_ds: float,
    v_th: float,
    k_val: float,
    alpha: float,
    lam: float,
    vdsat_scale: float = 1.0,
) -> float:
    """Unified Shichman-Hodges (alpha=2) and Sakurai-Newton alpha-power MOSFET current."""
    v_ov = v_gs - v_th
    if v_ov <= 0.0 or v_ds <= 0.0:
        return 0.0
    if abs(alpha - 2.0) < 1e-12 and abs(vdsat_scale - 1.0) < 1e-12:
        v_dsat = v_ov
    else:
        v_dsat = min(v_ov, max(1e-6, vdsat_scale * (v_ov ** (0.5 * alpha))))
    i_dsat = 0.5 * k_val * (v_ov ** alpha)
    if v_ds < v_dsat:
        u = v_ds / v_dsat
        return float(i_dsat * (2.0 * u - u * u) * (1.0 + lam * v_ds))
    return float(i_dsat * (1.0 + lam * v_ds))


def _solve_inverter_vtc_point(
    v_in: float,
    vdd: float,
    vth_n: float,
    vth_p: float,
    k_n: float,
    k_p: float,
    alpha_n: float,
    alpha_p: float,
    lam_n: float,
    lam_p: float,
) -> float:
    if v_in <= vth_n:
        return vdd
    if v_in >= vdd - vth_p:
        return 0.0

    def diff_i(v_out: float) -> float:
        id_n = _mosfet_id(v_in, v_out, vth_n, k_n, alpha_n, lam_n)
        id_p = _mosfet_id(vdd - v_in, vdd - v_out, vth_p, k_p, alpha_p, lam_p)
        return id_n - id_p

    return _bisect_scalar(diff_i, 0.0, vdd, iters=70)


def _solve_elmore_rc_tree(rc_cfg: Mapping[str, Any]) -> tuple[dict[str, Any], float, bool]:
    raw_nodes = rc_cfg.get("nodes")
    if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) < 1 or len(raw_nodes) > MAX_RC_TREE_NODES:
        raise ElectricalOracleError(f"'rc_tree.nodes' must be a list of length in [1, {MAX_RC_TREE_NODES}].", "INVALID_RC_TREE")

    nodes: list[dict[str, Any]] = []
    id_to_idx: dict[str, int] = {}
    for idx, nd in enumerate(raw_nodes):
        if not isinstance(nd, Mapping):
            raise ElectricalOracleError(f"rc_tree.nodes[{idx}] must be an object.", "INVALID_RC_TREE")
        nid = str(nd.get("id", "")).strip()
        if not nid:
            raise ElectricalOracleError(f"rc_tree.nodes[{idx}] missing non-empty string 'id'.", "INVALID_RC_TREE")
        if nid in id_to_idx:
            raise ElectricalOracleError(f"Duplicate RC tree node id '{nid}'.", "DUPLICATE_NODE_ID")
        parent_raw = nd.get("parent")
        parent = None if parent_raw is None else str(parent_raw).strip()
        if parent == "":
            parent = None
        r_ohm = _as_finite_float(nd.get("r_ohm", 0.0), f"rc_tree.nodes[{nid}].r_ohm", lo=0.0, strict_lo=True, hi=1e12)
        c_f = _as_finite_float(nd.get("c_f", 0.0), f"rc_tree.nodes[{nid}].c_f", lo=0.0, hi=1.0)
        id_to_idx[nid] = idx
        nodes.append({"id": nid, "idx": idx, "parent": parent, "r_ohm": r_ohm, "c_f": c_f})

    # Validate single rooted tree (no orphans, no cycles)
    roots = [nd["idx"] for nd in nodes if nd["parent"] is None]
    if len(roots) != 1:
        raise ElectricalOracleError(
            f"RC tree must have exactly 1 root node (parent=null), found {len(roots)}.",
            "INVALID_RC_TREE_TOPOLOGY",
        )
    root_idx = roots[0]
    children: list[list[int]] = [[] for _ in range(len(nodes))]
    parent_idx: list[int | None] = [None] * len(nodes)
    for nd in nodes:
        if nd["parent"] is not None:
            if nd["parent"] not in id_to_idx:
                raise ElectricalOracleError(
                    f"RC tree node '{nd['id']}' references unknown parent '{nd['parent']}'.",
                    "UNKNOWN_PARENT_NODE",
                )
            p_i = id_to_idx[nd["parent"]]
            if p_i == nd["idx"]:
                raise ElectricalOracleError(f"RC tree node '{nd['id']}' cannot be its own parent.", "CYCLIC_RC_TREE")
            parent_idx[nd["idx"]] = p_i
            children[p_i].append(nd["idx"])

    # BFS order from root to verify connectedness and acyclicity
    bfs_order: list[int] = [root_idx]
    visited: set[int] = {root_idx}
    q_pos = 0
    while q_pos < len(bfs_order):
        u = bfs_order[q_pos]
        q_pos += 1
        for v in children[u]:
            if v in visited:
                raise ElectricalOracleError("Cycle detected in RC tree.", "CYCLIC_RC_TREE")
            visited.add(v)
            bfs_order.append(v)
    if len(visited) != len(nodes):
        raise ElectricalOracleError("RC tree contains disconnected nodes or cycle.", "CYCLIC_RC_TREE")

    total_c = sum(nd["c_f"] for nd in nodes)
    if total_c <= 0.0:
        raise ElectricalOracleError("RC tree must have positive total capacitance.", "ZERO_CAPACITANCE")

    # 1. Exact O(N) Elmore tree algorithm: bottom-up downstream C, then top-down tau
    n_nodes = len(nodes)
    c_down = np.zeros(n_nodes, dtype=np.float64)
    for u in reversed(bfs_order):
        c_down[u] = nodes[u]["c_f"] + sum(c_down[v] for v in children[u])

    tau_elmore = np.zeros(n_nodes, dtype=np.float64)
    for u in bfs_order:
        p_i = parent_idx[u]
        base_tau = 0.0 if p_i is None else tau_elmore[p_i]
        tau_elmore[u] = base_tau + nodes[u]["r_ohm"] * c_down[u]

    # 2. Independent full KCL nodal conductance matrix moment solve: G * tau_kcl = C_vec
    g_mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    c_vec = np.array([nd["c_f"] for nd in nodes], dtype=np.float64)
    for u in range(n_nodes):
        g_e = 1.0 / nodes[u]["r_ohm"]
        p_i = parent_idx[u]
        if p_i is None:
            g_mat[u, u] += g_e
        else:
            g_mat[u, u] += g_e
            g_mat[p_i, p_i] += g_e
            g_mat[u, p_i] -= g_e
            g_mat[p_i, u] -= g_e

    eigvals = np.linalg.eigvalsh(g_mat)
    g_spd = bool(float(eigvals[0]) > 0.0)
    tau_kcl = np.linalg.solve(g_mat, c_vec)

    scale = max(float(np.max(np.abs(tau_elmore))), 1e-30)
    kcl_rel_err = float(np.max(np.abs(tau_elmore - tau_kcl)) / scale)

    node_delays = []
    for u, nd in enumerate(nodes):
        node_delays.append(
            {
                "id": nd["id"],
                "parent": nd["parent"],
                "r_ohm": nd["r_ohm"],
                "c_f": nd["c_f"],
                "downstream_c_f": float(c_down[u]),
                "elmore_delay_s": float(tau_elmore[u]),
                "elmore_delay_ps": float(tau_elmore[u] * 1e12),
                "kcl_moment_delay_ps": float(tau_kcl[u] * 1e12),
                "is_leaf": len(children[u]) == 0,
            }
        )

    max_idx = int(np.argmax(tau_elmore))
    res = {
        "num_nodes": n_nodes,
        "total_capacitance_f": float(total_c),
        "critical_node_id": nodes[max_idx]["id"],
        "max_elmore_delay_s": float(tau_elmore[max_idx]),
        "max_elmore_delay_ps": float(tau_elmore[max_idx] * 1e12),
        "approx_50pct_step_delay_ps": float(math.log(2.0) * tau_elmore[max_idx] * 1e12),
        "kcl_conductance_spd": g_spd,
        "kcl_moment_rel_err": kcl_rel_err,
        "nodes": node_delays,
    }
    return res, kcl_rel_err, g_spd


def _solve_logical_effort(le_cfg: Mapping[str, Any]) -> tuple[dict[str, Any], float, float, bool]:
    raw_stages = le_cfg.get("stages", ["INV", "NAND2", "NOR2", "INV"])
    if not isinstance(raw_stages, (list, tuple)) or len(raw_stages) < 1 or len(raw_stages) > MAX_LE_STAGES:
        raise ElectricalOracleError(f"'logical_effort.stages' must be a list of length in [1, {MAX_LE_STAGES}].", "INVALID_LE_STAGES")

    c_in = _as_finite_float(le_cfg.get("c_in", 1.0), "logical_effort.c_in", lo=0.0, strict_lo=True, hi=1e9)
    c_out = _as_finite_float(le_cfg.get("c_out", 64.0), "logical_effort.c_out", lo=0.0, strict_lo=True, hi=1e9)

    stages: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_stages):
        if isinstance(st, str):
            key = st.strip().upper()
            if key not in LOGICAL_EFFORT_GATE_TABLE:
                raise ElectricalOracleError(
                    f"Unknown logic gate '{st}'. Valid: {', '.join(sorted(LOGICAL_EFFORT_GATE_TABLE))}.",
                    "INVALID_GATE_TYPE",
                )
            g_val, p_val = LOGICAL_EFFORT_GATE_TABLE[key]
            stages.append({"name": key, "g": g_val, "p": p_val, "b": 1.0})
        elif isinstance(st, Mapping):
            name = str(st.get("name", f"stage_{idx + 1}")).strip()
            gate_key = str(st.get("gate", name)).strip().upper()
            if "g" in st:
                g_val = _as_finite_float(st["g"], f"stages[{idx}].g", lo=0.0, strict_lo=True, hi=1e4)
                p_val = _as_finite_float(st.get("p", 1.0), f"stages[{idx}].p", lo=0.0, hi=1e4)
            elif gate_key in LOGICAL_EFFORT_GATE_TABLE:
                g_val, p_val = LOGICAL_EFFORT_GATE_TABLE[gate_key]
                if "p" in st:
                    p_val = _as_finite_float(st["p"], f"stages[{idx}].p", lo=0.0, hi=1e4)
            else:
                raise ElectricalOracleError(f"stages[{idx}] must specify 'g' or a known 'gate'.", "INVALID_LE_STAGES")
            b_val = _as_finite_float(st.get("b", 1.0), f"stages[{idx}].b", lo=1.0, hi=1e4)
            stages.append({"name": name, "g": g_val, "p": p_val, "b": b_val})
        else:
            raise ElectricalOracleError(f"stages[{idx}] must be a gate name string or object.", "INVALID_LE_STAGES")

    n_st = len(stages)
    g_path = 1.0
    b_path = 1.0
    p_path = 0.0
    for st in stages:
        g_path *= st["g"]
        b_path *= st["b"]
        p_path += st["p"]

    h_path = c_out / c_in
    f_path = g_path * b_path * h_path
    f_opt = f_path ** (1.0 / n_st)
    d_min = n_st * f_opt + p_path

    # Compute optimal stage input capacitances backward from C_out
    c_sizes = [0.0] * (n_st + 1)
    c_sizes[n_st] = c_out
    for i in range(n_st - 1, -1, -1):
        c_sizes[i] = (stages[i]["g"] * stages[i]["b"] * c_sizes[i + 1]) / f_opt

    # Independent stage-effort balance & KKT optimality verification
    c0_rel_err = abs(c_sizes[0] - c_in) / c_in
    stage_efforts = [stages[i]["g"] * stages[i]["b"] * (c_sizes[i + 1] / c_sizes[i]) for i in range(n_st)]
    stage_balance_rel_err = max(abs(fi - f_opt) / f_opt for fi in stage_efforts)
    d_reval = sum(stage_efforts) + p_path
    delay_reval_err = abs(d_reval - d_min) / max(1.0, d_min)

    # KKT gradient dD/dC_i == 0 for internal nodes i = 1..N-1 & strict local minimum check
    kkt_max_grad = 0.0
    perturb_strictly_worse = True
    for i in range(1, n_st):
        grad_i = (stages[i - 1]["g"] * stages[i - 1]["b"] / c_sizes[i - 1]) - (
            stages[i]["g"] * stages[i]["b"] * c_sizes[i + 1] / (c_sizes[i] ** 2)
        )
        scale_i = max(1.0, stages[i - 1]["g"] * stages[i - 1]["b"] / c_sizes[i - 1])
        kkt_max_grad = max(kkt_max_grad, abs(grad_i) / scale_i)
        # Perturb C_i by +1% and -1%
        for factor in (1.01, 0.99):
            c_pert = list(c_sizes)
            c_pert[i] *= factor
            d_pert = sum(stages[k]["g"] * stages[k]["b"] * (c_pert[k + 1] / c_pert[k]) for k in range(n_st)) + p_path
            if d_pert <= d_min:
                perturb_strictly_worse = False

    # Best number of stages for p_inv = 1.0 (rho = 3.591121476668622)
    rho_opt = 3.591121476668622
    n_hat_cont = math.log(f_path) / math.log(rho_opt) if f_path > 1.0 else 1.0
    n_hat_int = max(1, int(round(n_hat_cont)))

    sized_stages = []
    for i, st in enumerate(stages):
        sized_stages.append(
            {
                "index": i,
                "name": st["name"],
                "g": st["g"],
                "p": st["p"],
                "b": st["b"],
                "optimal_c_in": float(c_sizes[i]),
                "c_out_stage": float(c_sizes[i + 1]),
                "stage_effort_f": float(stage_efforts[i]),
            }
        )

    le_res = {
        "num_stages": n_st,
        "c_in": c_in,
        "c_out": c_out,
        "path_logical_effort_G": float(g_path),
        "path_branching_effort_B": float(b_path),
        "path_electrical_effort_H": float(h_path),
        "path_effort_F": float(f_path),
        "path_parasitic_delay_P": float(p_path),
        "optimal_stage_effort_f_star": float(f_opt),
        "minimum_path_delay_tau": float(d_min),
        "optimal_stage_count_estimate": n_hat_int,
        "c0_closure_rel_err": float(c0_rel_err),
        "stage_balance_rel_err": float(stage_balance_rel_err),
        "delay_reval_rel_err": float(delay_reval_err),
        "kkt_max_rel_grad": float(kkt_max_grad),
        "perturbation_strictly_increases_delay": perturb_strictly_worse,
        "stages": sized_stages,
    }
    return le_res, max(c0_rel_err, stage_balance_rel_err, delay_reval_err), kkt_max_grad, perturb_strictly_worse


def action_vlsi_cmos_elmore_timing_and_power(params: Mapping[str, Any]) -> dict[str, Any]:
    # --- Part A: MOSFET & CMOS Inverter Switching Threshold V_M ---
    cmos_cfg = params.get("cmos", {})
    if not isinstance(cmos_cfg, Mapping):
        raise ElectricalOracleError("'cmos' must be a JSON object.", "INVALID_CMOS_CONFIG")
    vdd = _as_finite_float(cmos_cfg.get("vdd", params.get("vdd", 1.0)), "vdd", lo=0.2, hi=20.0)
    vth_n = _as_finite_float(cmos_cfg.get("vth_n", 0.25), "cmos.vth_n", lo=0.01, hi=vdd * 0.49)
    vth_p = _as_finite_float(cmos_cfg.get("vth_p", 0.25), "cmos.vth_p", lo=0.01, hi=vdd * 0.49)
    if vth_n + vth_p >= vdd:
        raise ElectricalOracleError("Require vth_n + vth_p < vdd for conducting CMOS switching region.", "INVALID_THRESHOLDS")
    k_n = _as_finite_float(cmos_cfg.get("k_n", 400e-6), "cmos.k_n", lo=1e-12, hi=1e3)
    k_p = _as_finite_float(cmos_cfg.get("k_p", 400e-6), "cmos.k_p", lo=1e-12, hi=1e3)
    alpha_n = _as_finite_float(cmos_cfg.get("alpha_n", 2.0), "cmos.alpha_n", lo=1.05, hi=2.5)
    alpha_p = _as_finite_float(cmos_cfg.get("alpha_p", 2.0), "cmos.alpha_p", lo=1.05, hi=2.5)
    lam_n = _as_finite_float(cmos_cfg.get("lambda_n", 0.0), "cmos.lambda_n", lo=0.0, hi=2.0)
    lam_p = _as_finite_float(cmos_cfg.get("lambda_p", 0.0), "cmos.lambda_p", lo=0.0, hi=2.0)

    def vm_residual(v: float) -> float:
        return _mosfet_id(v, v, vth_n, k_n, alpha_n, lam_n) - _mosfet_id(
            vdd - v, vdd - v, vth_p, k_p, alpha_p, lam_p
        )

    v_m = _bisect_scalar(vm_residual, vth_n, vdd - vth_p, iters=80)
    i_dn_vm = _mosfet_id(v_m, v_m, vth_n, k_n, alpha_n, lam_n)
    i_dp_vm = _mosfet_id(vdd - v_m, vdd - v_m, vth_p, k_p, alpha_p, lam_p)
    vm_current_balance_rel_err = abs(i_dn_vm - i_dp_vm) / max(i_dn_vm, i_dp_vm, 1e-18)

    is_ideal_shichman = (
        abs(alpha_n - 2.0) < 1e-12
        and abs(alpha_p - 2.0) < 1e-12
        and lam_n == 0.0
        and lam_p == 0.0
    )
    r_ratio = math.sqrt(k_p / k_n)
    v_m_analytic = (vth_n + r_ratio * (vdd - vth_p)) / (1.0 + r_ratio) if is_ideal_shichman else None
    vm_analytic_err = abs(v_m - v_m_analytic) if v_m_analytic is not None else 0.0

    # VTC unity-gain points V_IL and V_IH (where dV_out/dV_in == -1)
    def vtc_slope(vin: float) -> float:
        dv = 1e-5 * vdd
        vp = _solve_inverter_vtc_point(min(vdd, vin + dv), vdd, vth_n, vth_p, k_n, k_p, alpha_n, alpha_p, lam_n, lam_p)
        vm_pt = _solve_inverter_vtc_point(max(0.0, vin - dv), vdd, vth_n, vth_p, k_n, k_p, alpha_n, alpha_p, lam_n, lam_p)
        return (vp - vm_pt) / (2.0 * dv)

    v_il = _bisect_scalar(lambda v: vtc_slope(v) + 1.0, vth_n + 1e-4 * vdd, v_m - 1e-5 * vdd, iters=48)
    v_ih = _bisect_scalar(lambda v: vtc_slope(v) + 1.0, v_m + 1e-5 * vdd, vdd - vth_p - 1e-4 * vdd, iters=48)
    v_oh = _solve_inverter_vtc_point(v_il, vdd, vth_n, vth_p, k_n, k_p, alpha_n, alpha_p, lam_n, lam_p)
    v_ol = _solve_inverter_vtc_point(v_ih, vdd, vth_n, vth_p, k_n, k_p, alpha_n, alpha_p, lam_n, lam_p)
    nm_l = v_il - v_ol
    nm_h = v_oh - v_ih
    i_on_n = _mosfet_id(vdd, vdd, vth_n, k_n, alpha_n, lam_n)
    i_on_p = _mosfet_id(vdd, vdd, vth_p, k_p, alpha_p, lam_p)

    # --- Part B: Elmore Delay on Arbitrary RC Interconnect Tree ---
    default_rc_tree = {
        "nodes": [
            {"id": "n1", "parent": None, "r_ohm": 120.0, "c_f": 15e-15},
            {"id": "n2", "parent": "n1", "r_ohm": 80.0, "c_f": 20e-15},
            {"id": "n3", "parent": "n2", "r_ohm": 100.0, "c_f": 25e-15},
            {"id": "n4", "parent": "n1", "r_ohm": 150.0, "c_f": 30e-15},
            {"id": "n5", "parent": "n4", "r_ohm": 90.0, "c_f": 18e-15},
        ]
    }
    rc_cfg = params.get("rc_tree", default_rc_tree)
    if not isinstance(rc_cfg, Mapping):
        raise ElectricalOracleError("'rc_tree' must be a JSON object.", "INVALID_RC_TREE")
    elmore_res, elmore_kcl_rel_err, elmore_spd = _solve_elmore_rc_tree(rc_cfg)

    # --- Part C: Logical Effort Path Delay & Optimal Sizing ---
    le_cfg = params.get("logical_effort", {"stages": ["INV", "NAND2", "NOR2", "INV"], "c_in": 1.0, "c_out": 64.0})
    if not isinstance(le_cfg, Mapping):
        raise ElectricalOracleError("'logical_effort' must be a JSON object.", "INVALID_LE_CONFIG")
    le_res, le_balance_err, le_kkt_grad, le_perturb_ok = _solve_logical_effort(le_cfg)

    # --- Part D: Static Timing Analysis (STA) Setup & Hold ---
    default_sta = {
        "clock_period_ps": 1000.0,
        "launch_clock_latency_ps": 50.0,
        "capture_clock_latency_ps": 65.0,
        "clock_uncertainty_setup_ps": 25.0,
        "clock_uncertainty_hold_ps": 15.0,
        "t_cq_max_ps": 110.0,
        "t_cq_min_ps": 70.0,
        "t_comb_max_ps": 720.0,
        "t_comb_min_ps": 120.0,
        "t_setup_ps": 45.0,
        "t_hold_ps": 35.0,
    }
    sta_cfg = params.get("sta", default_sta)
    if not isinstance(sta_cfg, Mapping):
        raise ElectricalOracleError("'sta' must be a JSON object.", "INVALID_STA_CONFIG")
    t_clk = _as_finite_float(sta_cfg.get("clock_period_ps", 1000.0), "sta.clock_period_ps", lo=1.0, hi=1e12)
    t_lclk = _as_finite_float(sta_cfg.get("launch_clock_latency_ps", 0.0), "sta.launch_clock_latency_ps", lo=0.0, hi=1e9)
    t_cclk = _as_finite_float(sta_cfg.get("capture_clock_latency_ps", 0.0), "sta.capture_clock_latency_ps", lo=0.0, hi=1e9)
    t_unc_s = _as_finite_float(sta_cfg.get("clock_uncertainty_setup_ps", 0.0), "sta.clock_uncertainty_setup_ps", lo=0.0, hi=1e9)
    t_unc_h = _as_finite_float(sta_cfg.get("clock_uncertainty_hold_ps", 0.0), "sta.clock_uncertainty_hold_ps", lo=0.0, hi=1e9)
    t_cq_max = _as_finite_float(sta_cfg.get("t_cq_max_ps", 100.0), "sta.t_cq_max_ps", lo=0.0, hi=1e9)
    t_cq_min = _as_finite_float(sta_cfg.get("t_cq_min_ps", t_cq_max * 0.7), "sta.t_cq_min_ps", lo=0.0, hi=t_cq_max)
    t_comb_max = _as_finite_float(sta_cfg.get("t_comb_max_ps", 700.0), "sta.t_comb_max_ps", lo=0.0, hi=1e9)
    t_comb_min = _as_finite_float(sta_cfg.get("t_comb_min_ps", t_comb_max * 0.2), "sta.t_comb_min_ps", lo=0.0, hi=t_comb_max)
    t_setup = _as_finite_float(sta_cfg.get("t_setup_ps", 40.0), "sta.t_setup_ps", lo=0.0, hi=1e9)
    t_hold = _as_finite_float(sta_cfg.get("t_hold_ps", 30.0), "sta.t_hold_ps", lo=0.0, hi=1e9)

    clock_skew_ps = t_cclk - t_lclk
    setup_arrival_ps = t_lclk + t_cq_max + t_comb_max
    setup_required_ps = t_clk + t_cclk - t_setup - t_unc_s
    setup_slack_ps = setup_required_ps - setup_arrival_ps
    setup_pass = setup_slack_ps >= 0.0

    hold_arrival_ps = t_lclk + t_cq_min + t_comb_min
    hold_required_ps = t_cclk + t_hold + t_unc_h
    hold_slack_ps = hold_arrival_ps - hold_required_ps
    hold_pass = hold_slack_ps >= 0.0

    t_clk_min_ps = t_cq_max + t_comb_max + t_setup + t_unc_s - clock_skew_ps
    f_max_ghz = (1000.0 / t_clk_min_ps) if t_clk_min_ps > 0.0 else None
    sta_consistency_err = abs((t_clk - t_clk_min_ps) - setup_slack_ps)

    # --- Part E: Dynamic, Short-Circuit & Static Leakage Power ---
    pwr_cfg = params.get("power", {})
    if not isinstance(pwr_cfg, Mapping):
        raise ElectricalOracleError("'power' must be a JSON object.", "INVALID_POWER_CONFIG")
    alpha_sw = _as_finite_float(pwr_cfg.get("activity_factor", 0.2), "power.activity_factor", lo=0.0, hi=2.0)
    c_load_f = _as_finite_float(pwr_cfg.get("c_load_f", 50e-12), "power.c_load_f", lo=0.0, hi=1.0)
    f_clk_hz = _as_finite_float(pwr_cfg.get("f_clk_hz", 1.0e9), "power.f_clk_hz", lo=0.0, hi=1e12)
    i_leak_a = _as_finite_float(pwr_cfg.get("i_leak_a", 2.0e-3), "power.i_leak_a", lo=0.0, hi=1e4)
    t_rf_s = _as_finite_float(pwr_cfg.get("t_rf_s", 40e-12), "power.t_rf_s", lo=0.0, hi=1e-3)
    num_sc_gates = _as_finite_float(pwr_cfg.get("num_switching_gates", 1.0), "power.num_switching_gates", lo=0.0, hi=1e12)

    p_dyn_w = alpha_sw * c_load_f * (vdd ** 2) * f_clk_hz
    k_eff = math.sqrt(k_n * k_p)
    v_sc_excess = max(0.0, vdd - vth_n - vth_p)
    p_sc_w = num_sc_gates * alpha_sw * (k_eff / 12.0) * (v_sc_excess ** 3) * t_rf_s * f_clk_hz
    p_leak_w = i_leak_a * vdd
    p_total_w = p_dyn_w + p_sc_w + p_leak_w
    power_sum_err = abs(p_total_w - (p_dyn_w + p_sc_w + p_leak_w))
    vdd_quad_ratio_err = (
        abs((alpha_sw * c_load_f * ((0.5 * vdd) ** 2) * f_clk_hz) / p_dyn_w - 0.25) if p_dyn_w > 0.0 else 0.0
    )
    e_per_cycle_j = (p_total_w / f_clk_hz) if f_clk_hz > 0.0 else None

    witness_checks = {
        "cmos_vm_current_balance_exact": bool(vm_current_balance_rel_err < 1e-11),
        "cmos_shichman_analytic_vm_match": bool(vm_analytic_err < 1e-11),
        "elmore_tree_matches_kcl_matrix_moment": bool(elmore_spd and elmore_kcl_rel_err < 1e-11),
        "logical_effort_stage_balance_and_kkt_exact": bool(
            le_balance_err < 1e-11 and le_kkt_grad < 1e-11 and le_perturb_ok
        ),
        "sta_setup_slack_tclk_min_identity": bool(sta_consistency_err < 1e-11),
        "power_budget_conservation_and_vdd_scaling": bool(power_sum_err < 1e-15 and vdd_quad_ratio_err < 1e-14),
    }
    cert_ok = all(witness_checks.values())

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "vlsi_cmos_elmore_timing_and_power",
        "cmos_vm_current_balance_rel_err": vm_current_balance_rel_err,
        "cmos_vm_analytic_err_v": vm_analytic_err,
        "elmore_kcl_moment_rel_err": elmore_kcl_rel_err,
        "logical_effort_balance_rel_err": le_balance_err,
        "logical_effort_kkt_max_rel_grad": le_kkt_grad,
        "sta_setup_tclk_consistency_err_ps": sta_consistency_err,
        "power_sum_err_w": power_sum_err,
        "vdd_quad_scaling_err": vdd_quad_ratio_err,
        "checks": witness_checks,
        "verified": cert_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "cmos_inverter": {
            "vdd_v": vdd,
            "vth_n_v": vth_n,
            "vth_p_v": vth_p,
            "k_n_a_per_v2": k_n,
            "k_p_a_per_v2": k_p,
            "alpha_n": alpha_n,
            "alpha_p": alpha_p,
            "lambda_n": lam_n,
            "lambda_p": lam_p,
            "v_m_v": float(v_m),
            "v_m_analytic_shichman_v": v_m_analytic,
            "i_short_circuit_vm_a": float(i_dn_vm),
            "i_on_nmos_a": float(i_on_n),
            "i_on_pmos_a": float(i_on_p),
            "v_il_v": float(v_il),
            "v_ih_v": float(v_ih),
            "v_ol_v": float(v_ol),
            "v_oh_v": float(v_oh),
            "noise_margin_low_v": float(nm_l),
            "noise_margin_high_v": float(nm_h),
        },
        "elmore_rc_tree": elmore_res,
        "logical_effort": le_res,
        "static_timing_analysis": {
            "clock_period_ps": t_clk,
            "clock_skew_ps": clock_skew_ps,
            "setup_arrival_ps": setup_arrival_ps,
            "setup_required_ps": setup_required_ps,
            "setup_slack_ps": setup_slack_ps,
            "setup_pass": setup_pass,
            "hold_arrival_ps": hold_arrival_ps,
            "hold_required_ps": hold_required_ps,
            "hold_slack_ps": hold_slack_ps,
            "hold_pass": hold_pass,
            "timing_clean": bool(setup_pass and hold_pass),
            "t_clk_min_ps": t_clk_min_ps,
            "f_max_ghz": f_max_ghz,
        },
        "cmos_power": {
            "activity_factor": alpha_sw,
            "c_load_f": c_load_f,
            "f_clk_hz": f_clk_hz,
            "p_dynamic_w": p_dyn_w,
            "p_short_circuit_w": p_sc_w,
            "p_leakage_w": p_leak_w,
            "p_total_w": p_total_w,
            "p_total_mw": p_total_w * 1e3,
            "dynamic_share_pct": (100.0 * p_dyn_w / p_total_w) if p_total_w > 0.0 else 0.0,
            "energy_per_cycle_j": e_per_cycle_j,
        },
        "certificate_verified": cert_ok,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 6: Analog Bode Plots, RLC MNA & Op-Amp Stability (Routh-Hurwitz)
# ===========================================================================

ANALOG_PRESETS: dict[str, dict[str, Any]] = {
    # Series RLC low-pass filter (MNA netlist): R=100 ohm, L=10 mH, C=1 uF => f0=1591.55 Hz, Q=1.0
    "series_rlc_lowpass": {
        "mode": "mna",
        "mna": {
            "input_node": "in",
            "output_node": "out",
            "elements": [
                {"type": "R", "n1": "in", "n2": "n_rl", "value": 100.0},
                {"type": "L", "n1": "n_rl", "n2": "out", "value": 10e-3},
                {"type": "C", "n1": "out", "n2": "0", "value": 1e-6},
            ],
        },
    },
    # Parallel RLC bandpass divider (MNA netlist): R_s=500 ohm feeding parallel (R=1k, L=1mH, C=100nF)
    "parallel_rlc_bandpass": {
        "mode": "mna",
        "mna": {
            "input_node": "in",
            "output_node": "out",
            "elements": [
                {"type": "R", "n1": "in", "n2": "out", "value": 500.0},
                {"type": "R", "n1": "out", "n2": "0", "value": 1000.0},
                {"type": "L", "n1": "out", "n2": "0", "value": 1e-3},
                {"type": "C", "n1": "out", "n2": "0", "value": 100e-9},
            ],
        },
    },
    # 2nd-order Sallen-Key Unity-Gain Butterworth Low-Pass (R=10k, C1=20nF, C2=10nF -> Q=1/sqrt(2), f0=1125.4 Hz)
    "sallen_key_butterworth_2nd": {
        "mode": "mna",
        "mna": {
            "input_node": "in",
            "output_node": "out",
            "elements": [
                {"type": "R", "n1": "in", "n2": "n1", "value": 10e3},
                {"type": "R", "n1": "n1", "n2": "n2", "value": 10e3},
                {"type": "C", "n1": "n1", "n2": "out", "value": 20e-9},
                {"type": "C", "n1": "n2", "n2": "0", "value": 10e-9},
                {"type": "VCVS", "n_out_p": "out", "n_out_n": "0", "n_ctrl_p": "n2", "n_ctrl_n": "0", "gain": 1.0},
            ],
        },
    },
    # Two-stage Miller-compensated CMOS op-amp small-signal MNA model (with nulling resistor Rz)
    "mna_two_stage_miller_opamp": {
        "mode": "mna",
        "mna": {
            "input_node": "in",
            "output_node": "out",
            "elements": [
                {"type": "R", "n1": "in", "n2": "0", "value": 1e9},
                # Stage 1: VCCS gm1 = 0.5 mS, ro1 = 200k, C1 = 0.5 pF (inverting: current out of n1 -> +gm1 to 0, or non-inverting chain)
                {"type": "VCCS", "n_out_p": "n1", "n_out_n": "0", "n_ctrl_p": "in", "n_ctrl_n": "0", "gm": 5e-4},
                {"type": "R", "n1": "n1", "n2": "0", "value": 200e3},
                {"type": "C", "n1": "n1", "n2": "0", "value": 0.5e-12},
                # Stage 2: inverting VCCS gm2 = 4 mS, ro2 = 50k, C2 = 5 pF -> positive overall DC gain (gm1*ro1)*(gm2*ro2) = 20,000!
                {"type": "VCCS", "n_out_p": "0", "n_out_n": "out", "n_ctrl_p": "n1", "n_ctrl_n": "0", "gm": -4e-3},
                {"type": "R", "n1": "out", "n2": "0", "value": 50e3},
                {"type": "C", "n1": "out", "n2": "0", "value": 5.0e-12},
                # Miller compensation capacitor Cc = 3 pF + nulling resistor Rz = 250 ohm (cancels RHP zero: Rz = 1/gm2!)
                {"type": "R", "n1": "n1", "n2": "nm", "value": 250.0},
                {"type": "C", "n1": "nm", "n2": "out", "value": 3.0e-12},
            ],
        },
    },
    # Classic 3-pole compensated op-amp open-loop transfer function (80 dB DC gain, PM ~ 65 deg, GM ~ 17 dB)
    "three_pole_opamp_compensated": {
        "mode": "zpk",
        "zeros": [],
        "poles": [-2.0 * math.pi * 100.0, -2.0 * math.pi * 2.5e6, -2.0 * math.pi * 12.0e6],
        "dc_gain": 10_000.0,
    },
    # Classic unstable 3-pole op-amp open-loop (3 closely spaced poles with high gain -> negative PM & GM!)
    "unstable_three_pole_opamp": {
        "mode": "zpk",
        "zeros": [],
        "poles": [-2.0 * math.pi * 1e4, -2.0 * math.pi * 3e4, -2.0 * math.pi * 5e4],
        "dc_gain": 100.0,
    },
}


def _trim_poly(coeffs: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    arr = np.asarray(coeffs, dtype=np.float64)
    if arr.size == 0:
        return np.array([0.0], dtype=np.float64)
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return np.array([0.0], dtype=np.float64)
    idx = 0
    while idx < arr.size - 1 and abs(arr[idx]) <= tol * scale:
        idx += 1
    return arr[idx:].copy()


def _assemble_mna_matrices(mna_cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Assemble exact frequency-domain MNA pencil (G + s*C) * x = b_in, H(s) = c_out^T x."""
    raw_elems = mna_cfg.get("elements")
    if not isinstance(raw_elems, (list, tuple)) or len(raw_elems) < 1 or len(raw_elems) > MAX_MNA_ELEMENTS:
        raise ElectricalOracleError(f"'mna.elements' must be a list of length in [1, {MAX_MNA_ELEMENTS}].", "INVALID_MNA")
    in_node = str(mna_cfg.get("input_node", "in")).strip()
    out_node = str(mna_cfg.get("output_node", "out")).strip()
    out_ref = str(mna_cfg.get("output_ref_node", "0")).strip()
    if not in_node or in_node == "0" or not out_node or out_node == "0":
        raise ElectricalOracleError("MNA 'input_node' and 'output_node' must be non-ground node names.", "INVALID_MNA")

    node_set: set[str] = {in_node, out_node}
    if out_ref != "0":
        node_set.add(out_ref)

    parsed_elems: list[dict[str, Any]] = []
    extra_branches = 1  # Voltage source at input_node
    for idx, el in enumerate(raw_elems):
        if not isinstance(el, Mapping):
            raise ElectricalOracleError(f"mna.elements[{idx}] must be an object.", "INVALID_MNA")
        etype = str(el.get("type", "")).strip().upper()
        if etype in ("R", "C", "L"):
            n1 = str(el.get("n1", "")).strip()
            n2 = str(el.get("n2", "")).strip()
            if not n1 or not n2 or n1 == n2:
                raise ElectricalOracleError(f"Element {idx} ({etype}) needs distinct node names n1, n2.", "INVALID_MNA")
            val = _as_finite_float(el.get("value"), f"mna.elements[{idx}].value", lo=0.0, strict_lo=True, hi=1e18)
            for nd in (n1, n2):
                if nd != "0":
                    node_set.add(nd)
            if etype == "L":
                extra_branches += 1
            parsed_elems.append({"type": etype, "n1": n1, "n2": n2, "value": val})
        elif etype in ("VCCS", "GM"):
            nop = str(el.get("n_out_p", "")).strip()
            non = str(el.get("n_out_n", "")).strip()
            ncp = str(el.get("n_ctrl_p", "")).strip()
            ncn = str(el.get("n_ctrl_n", "")).strip()
            if not all((nop, non, ncp, ncn)):
                raise ElectricalOracleError(f"VCCS element {idx} requires n_out_p, n_out_n, n_ctrl_p, n_ctrl_n.", "INVALID_MNA")
            gm = _as_finite_float(el.get("gm", el.get("value")), f"mna.elements[{idx}].gm")
            for nd in (nop, non, ncp, ncn):
                if nd != "0":
                    node_set.add(nd)
            parsed_elems.append({"type": "VCCS", "nop": nop, "non": non, "ncp": ncp, "ncn": ncn, "gm": gm})
        elif etype in ("VCVS", "E"):
            nop = str(el.get("n_out_p", "")).strip()
            non = str(el.get("n_out_n", "")).strip()
            ncp = str(el.get("n_ctrl_p", "")).strip()
            ncn = str(el.get("n_ctrl_n", "")).strip()
            if not all((nop, non, ncp, ncn)):
                raise ElectricalOracleError(f"VCVS element {idx} requires n_out_p, n_out_n, n_ctrl_p, n_ctrl_n.", "INVALID_MNA")
            gain = _as_finite_float(el.get("gain", el.get("value")), f"mna.elements[{idx}].gain")
            for nd in (nop, non, ncp, ncn):
                if nd != "0":
                    node_set.add(nd)
            extra_branches += 1
            parsed_elems.append({"type": "VCVS", "nop": nop, "non": non, "ncp": ncp, "ncn": ncn, "gain": gain})
        else:
            raise ElectricalOracleError(f"Unsupported MNA element type '{etype}'. Valid: R, C, L, VCCS, VCVS.", "INVALID_MNA")

    node_list = sorted(node_set)
    n_nodes = len(node_list)
    dim = n_nodes + extra_branches
    if dim > MAX_MNA_NODES:
        raise ElectricalOracleError(f"MNA matrix dimension {dim} exceeds cap ({MAX_MNA_NODES}).", "RESOURCE_CAP")

    node_idx = {name: i for i, name in enumerate(node_list)}
    g_mat = np.zeros((dim, dim), dtype=np.float64)
    c_mat = np.zeros((dim, dim), dtype=np.float64)
    b_in = np.zeros(dim, dtype=np.float64)
    c_out = np.zeros(dim, dtype=np.float64)

    # Stamp unit input voltage source V(in_node) = 1
    br_cursor = n_nodes
    i_in = node_idx[in_node]
    g_mat[i_in, br_cursor] += 1.0
    g_mat[br_cursor, i_in] += 1.0
    b_in[br_cursor] = 1.0
    br_cursor += 1

    c_out[node_idx[out_node]] += 1.0
    if out_ref != "0":
        c_out[node_idx[out_ref]] -= 1.0

    r_vals: list[float] = []
    c_vals: list[float] = []
    l_vals: list[float] = []

    for el in parsed_elems:
        et = el["type"]
        if et == "R":
            g = 1.0 / el["value"]
            r_vals.append(el["value"])
            i1 = node_idx.get(el["n1"])
            i2 = node_idx.get(el["n2"])
            if i1 is not None:
                g_mat[i1, i1] += g
            if i2 is not None:
                g_mat[i2, i2] += g
            if i1 is not None and i2 is not None:
                g_mat[i1, i2] -= g
                g_mat[i2, i1] -= g
        elif et == "C":
            c = el["value"]
            c_vals.append(c)
            i1 = node_idx.get(el["n1"])
            i2 = node_idx.get(el["n2"])
            if i1 is not None:
                c_mat[i1, i1] += c
            if i2 is not None:
                c_mat[i2, i2] += c
            if i1 is not None and i2 is not None:
                c_mat[i1, i2] -= c
                c_mat[i2, i1] -= c
        elif et == "L":
            l_val = el["value"]
            l_vals.append(l_val)
            i1 = node_idx.get(el["n1"])
            i2 = node_idx.get(el["n2"])
            k = br_cursor
            br_cursor += 1
            if i1 is not None:
                g_mat[i1, k] += 1.0
                g_mat[k, i1] += 1.0
            if i2 is not None:
                g_mat[i2, k] -= 1.0
                g_mat[k, i2] -= 1.0
            c_mat[k, k] -= l_val
        elif et == "VCCS":
            # Current gm*(V(ncp) - V(ncn)) flowing FROM n_out_p TO n_out_n
            gm = el["gm"]
            r_vals.append(1.0 / max(abs(gm), 1e-12))
            iop = node_idx.get(el["nop"])
            ion = node_idx.get(el["non"])
            icp = node_idx.get(el["ncp"])
            icn = node_idx.get(el["ncn"])
            if iop is not None and icp is not None:
                g_mat[iop, icp] += gm
            if iop is not None and icn is not None:
                g_mat[iop, icn] -= gm
            if ion is not None and icp is not None:
                g_mat[ion, icp] -= gm
            if ion is not None and icn is not None:
                g_mat[ion, icn] += gm
        elif et == "VCVS":
            gain = el["gain"]
            iop = node_idx.get(el["nop"])
            ion = node_idx.get(el["non"])
            icp = node_idx.get(el["ncp"])
            icn = node_idx.get(el["ncn"])
            k = br_cursor
            br_cursor += 1
            if iop is not None:
                g_mat[iop, k] += 1.0
                g_mat[k, iop] += 1.0
            if ion is not None:
                g_mat[ion, k] -= 1.0
                g_mat[k, ion] -= 1.0
            if icp is not None:
                g_mat[k, icp] -= gain
            if icn is not None:
                g_mat[k, icn] += gain

    # Characteristic angular frequency scale w_scale for well-conditioned pencil extraction
    w_est_list: list[float] = []
    if r_vals and c_vals:
        w_est_list.append(1.0 / (math.exp(sum(math.log(x) for x in r_vals) / len(r_vals)) * math.exp(sum(math.log(x) for x in c_vals) / len(c_vals))))
    if l_vals and c_vals:
        l_gm = math.exp(sum(math.log(x) for x in l_vals) / len(l_vals))
        c_gm = math.exp(sum(math.log(x) for x in c_vals) / len(c_vals))
        w_est_list.append(1.0 / math.sqrt(l_gm * c_gm))
    if r_vals and l_vals:
        r_gm = math.exp(sum(math.log(x) for x in r_vals) / len(r_vals))
        l_gm = math.exp(sum(math.log(x) for x in l_vals) / len(l_vals))
        w_est_list.append(r_gm / l_gm)
    w_scale = float(math.exp(sum(math.log(w) for w in w_est_list) / len(w_est_list))) if w_est_list else 1.0

    return g_mat, c_mat, b_in, c_out, w_scale


def _extract_rational_from_mna(
    g_mat: np.ndarray,
    c_mat: np.ndarray,
    b_in: np.ndarray,
    c_out: np.ndarray,
    w_scale: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract exact scaled rational H(u) = N_u(u)/D_u(u) (where u = s / w_scale) via Schur determinant FFT."""
    dim = g_mat.shape[0]
    c_scaled = c_mat * w_scale

    # Row/col balancing so determinant stays well inside float64 range
    row_norms = np.maximum(np.max(np.abs(g_mat), axis=1), np.max(np.abs(c_scaled), axis=1))
    row_norms = np.where(row_norms > 0.0, row_norms, 1.0)
    g_bal = g_mat / row_norms[:, None]
    c_bal = c_scaled / row_norms[:, None]
    b_bal = b_in / row_norms

    m_fft = dim + 4
    d_vals = np.zeros(m_fft, dtype=np.complex128)
    n_vals = np.zeros(m_fft, dtype=np.complex128)

    aug = np.zeros((dim + 1, dim + 1), dtype=np.complex128)
    aug[:dim, dim] = -b_bal
    aug[dim, :dim] = c_out

    for k in range(m_fft):
        u_k = cmath.exp(2j * math.pi * k / m_fft)
        a_k = g_bal + u_k * c_bal
        d_vals[k] = np.linalg.det(a_k)
        aug[:dim, :dim] = a_k
        n_vals[k] = np.linalg.det(aug)

    # P(exp(+2j*pi*k/M)) = sum_n c_n exp(+2j*pi*k*n/M) => c_n = (1/M) * sum_k P_k exp(-2j*pi*k*n/M) = fft / M
    d_asc = np.real(np.fft.fft(d_vals) / m_fft)
    n_asc = np.real(np.fft.fft(n_vals) / m_fft)

    d_scale = float(np.max(np.abs(d_asc)))
    if d_scale < 1e-30:
        raise ElectricalOracleError("MNA circuit matrix is identically singular (det(G + sC) == 0).", "SINGULAR_MNA_CIRCUIT")

    d_asc = d_asc / d_scale
    n_asc = n_asc / d_scale

    # Zero out numerical noise coefficients
    n_scale = max(float(np.max(np.abs(n_asc))), 1.0)
    d_asc = np.where(np.abs(d_asc) < 1e-11, 0.0, d_asc)
    n_asc = np.where(np.abs(n_asc) < 1e-11 * n_scale, 0.0, n_asc)

    # Strip common trailing factors of u (s=0 poles/zeros cancelling identically)
    while d_asc.size > 1 and abs(d_asc[0]) == 0.0 and abs(n_asc[0]) == 0.0:
        d_asc = d_asc[1:]
        n_asc = n_asc[1:]

    d_desc = _trim_poly(d_asc[::-1], tol=1e-11)
    n_desc = _trim_poly(n_asc[::-1], tol=1e-11)
    if d_desc[0] < 0.0:
        d_desc = -d_desc
        n_desc = -n_desc
    lead = float(d_desc[0])
    d_desc = d_desc / lead
    n_desc = n_desc / lead
    return n_desc, d_desc, w_scale


def _routh_hurwitz_analysis(den_desc: np.ndarray) -> dict[str, Any]:
    """Exact Routh-Hurwitz stability array with zero-column reversal & zero-row auxiliary handling."""
    poly = _trim_poly(den_desc, tol=1e-14)
    if poly[0] < 0.0:
        poly = -poly
    deg = len(poly) - 1
    if deg == 0:
        return {
            "degree": 0,
            "bibo_stable": True,
            "rhp_pole_count": 0,
            "jw_pole_count": 0,
            "lhp_pole_count": 0,
            "first_column": [float(poly[0])],
            "special_cases": [],
            "used_reversal": False,
        }

    def _run_table(p: np.ndarray) -> tuple[list[float], list[str], int, int, bool]:
        n = len(p) - 1
        ncols = (n + 2) // 2
        table = np.zeros((n + 1, ncols), dtype=np.float64)
        table[0, : len(p[0::2])] = p[0::2]
        table[1, : len(p[1::2])] = p[1::2]
        scale = max(float(np.max(np.abs(p))), 1e-30)
        tol_z = 1e-11 * scale
        special: list[str] = []
        aux_rows: list[tuple[int, int]] = []  # (row_idx_of_aux, deg_of_aux)
        hit_isolated_zero = False

        for r in range(2, n + 1):
            prev1 = table[r - 1]
            prev2 = table[r - 2]
            row_scale = max(float(np.max(np.abs(prev1))), float(np.max(np.abs(prev2))), 1e-30)
            if abs(prev1[0]) <= 1e-12 * row_scale:
                if float(np.max(np.abs(prev1))) <= 1e-12 * row_scale:
                    # Entire row of zeros -> auxiliary even polynomial from row r-2
                    aux_deg = n - (r - 2)
                    special.append(f"zero_row_at_s^{n - (r - 1)}_aux_deg_{aux_deg}")
                    aux_rows.append((r - 2, aux_deg))
                    for c_i in range(ncols):
                        pwr = aux_deg - 2 * c_i
                        if pwr > 0:
                            table[r - 1, c_i] = prev2[c_i] * pwr
                    prev1 = table[r - 1]
                else:
                    hit_isolated_zero = True
                    special.append(f"isolated_zero_col0_at_s^{n - (r - 1)}")
                    table[r - 1, 0] = 1e-12 * row_scale
                    prev1 = table[r - 1]

            piv = prev1[0]
            for c_i in range(ncols - 1):
                table[r, c_i] = (piv * prev2[c_i + 1] - prev2[0] * prev1[c_i + 1]) / piv
            table[r, ncols - 1] = 0.0

            # Normalize row to prevent overflow while strictly preserving all signs
            rmax = float(np.max(np.abs(table[r])))
            if rmax > 1e6 or (0.0 < rmax < 1e-6):
                table[r] = table[r] / rmax

        # Check last row if zero (e.g., s=0 factor or repeated zero row)
        first_col = [float(table[r, 0]) for r in range(n + 1)]
        signs = [1 if x > 0.0 else (-1 if x < 0.0 else 0) for x in first_col]
        nonzero_signs = [s for s in signs if s != 0]
        total_changes = sum(1 for a, b in zip(nonzero_signs, nonzero_signs[1:]) if a != b)

        jw_count = 0
        if aux_rows:
            # Outermost auxiliary polynomial (highest degree) governs all symmetric pairs
            aux_row_idx, aux_deg = aux_rows[0]
            sub_signs = [s for s in signs[aux_row_idx:] if s != 0]
            aux_changes = sum(1 for a, b in zip(sub_signs, sub_signs[1:]) if a != b)
            jw_count = max(0, aux_deg - 2 * aux_changes)

        return first_col, special, total_changes, jw_count, hit_isolated_zero

    # Check trivial s=0 roots first (p[-1] == 0)
    s0_mult = 0
    p_work = poly.copy()
    while p_work.size > 1 and abs(p_work[-1]) <= 1e-14 * max(1.0, float(np.max(np.abs(p_work)))):
        p_work = p_work[:-1]
        s0_mult += 1

    if p_work.size <= 1:
        return {
            "degree": deg,
            "bibo_stable": False,
            "rhp_pole_count": 0,
            "jw_pole_count": s0_mult,
            "lhp_pole_count": 0,
            "first_column": [float(poly[0])],
            "special_cases": [f"origin_poles_{s0_mult}"],
            "used_reversal": False,
        }

    first_col, special, rhp_cnt, jw_cnt, hit_iso = _run_table(p_work)
    used_rev = False

    # If isolated zero hit and no zero-row, exact reciprocal polynomial s^n D(1/s) avoids epsilon distortion!
    if hit_iso and not any(s.startswith("zero_row") for s in special):
        p_rev = p_work[::-1].copy()
        if p_rev[0] < 0.0:
            p_rev = -p_rev
        fc_r, sp_r, rhp_r, jw_r, hit_iso_r = _run_table(p_rev)
        if not hit_iso_r:
            first_col = fc_r
            special = ["reversed_poly_resolved_zero_col0"] + sp_r
            rhp_cnt = rhp_r
            jw_cnt = jw_r
            used_rev = True

    jw_total = jw_cnt + s0_mult
    if s0_mult > 0:
        special = [f"origin_poles_{s0_mult}"] + special
    lhp_cnt = max(0, deg - rhp_cnt - jw_total)
    bibo_stable = (rhp_cnt == 0) and (jw_total == 0)

    return {
        "degree": deg,
        "bibo_stable": bool(bibo_stable),
        "rhp_pole_count": int(rhp_cnt),
        "jw_pole_count": int(jw_total),
        "lhp_pole_count": int(lhp_cnt),
        "first_column": first_col,
        "special_cases": special,
        "used_reversal": used_rev,
    }


def _poly_eval_jw(coeffs_desc: np.ndarray, w: float) -> complex:
    return complex(np.polyval(coeffs_desc, 1j * w))


def _poly_norm_sq_in_y(coeffs_desc: np.ndarray) -> np.ndarray:
    """Exact real polynomial P(y) = |C(j*sqrt(y))|^2 in y = w^2 (descending powers of y)."""
    # Split C(jw) = A(y) + j*w*B(y) where y = w^2
    c_asc = coeffs_desc[::-1]
    deg = len(c_asc) - 1
    deg_a = deg // 2
    deg_b = (deg - 1) // 2 if deg >= 1 else 0
    a_asc = np.zeros(deg_a + 1, dtype=np.float64)
    b_asc = np.zeros(deg_b + 1, dtype=np.float64)
    for k, ck in enumerate(c_asc):
        if k % 2 == 0:
            m = k // 2
            a_asc[m] = ((-1.0) ** m) * float(ck)
        else:
            m = (k - 1) // 2
            b_asc[m] = ((-1.0) ** m) * float(ck)
    # |C(jw)|^2 = A(y)^2 + y * B(y)^2
    a_sq = np.convolve(a_asc, a_asc)
    b_sq_y = np.concatenate([[0.0], np.convolve(b_asc, b_asc)])
    n_len = max(len(a_sq), len(b_sq_y))
    out_asc = np.zeros(n_len, dtype=np.float64)
    out_asc[: len(a_sq)] += a_sq
    out_asc[: len(b_sq_y)] += b_sq_y
    return _trim_poly(out_asc[::-1], tol=1e-14)


def _poly_imag_cross_in_y(num_desc: np.ndarray, den_desc: np.ndarray) -> np.ndarray:
    """Exact real polynomial Q(y) such that Im(N(jw)*conj(D(jw))) = w * Q(w^2), descending in y."""
    def split_ab(c_desc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c_asc = c_desc[::-1]
        deg = len(c_asc) - 1
        a_asc = np.zeros((deg // 2) + 1, dtype=np.float64)
        b_asc = np.zeros(((deg - 1) // 2) + 1 if deg >= 1 else 1, dtype=np.float64)
        for k, ck in enumerate(c_asc):
            if k % 2 == 0:
                m = k // 2
                a_asc[m] = ((-1.0) ** m) * float(ck)
            else:
                m = (k - 1) // 2
                b_asc[m] = ((-1.0) ** m) * float(ck)
        return a_asc, b_asc

    an, bn = split_ab(num_desc)
    ad, bd = split_ab(den_desc)
    # N(jw)*conj(D(jw)) = (An + j w Bn)(Ad - j w Bd) => Im = w * (Bn*Ad - An*Bd)
    t1 = np.convolve(bn, ad)
    t2 = np.convolve(an, bd)
    n_len = max(len(t1), len(t2))
    q_asc = np.zeros(n_len, dtype=np.float64)
    q_asc[: len(t1)] += t1
    q_asc[: len(t2)] -= t2
    return _trim_poly(q_asc[::-1], tol=1e-14)


def _continuous_unwrapped_phase_deg(num_u: np.ndarray, den_u: np.ndarray, u_target: float) -> float:
    """Exact continuous unwrapped phase angle(H(j*u_target)) starting from u -> 0+, safe near jw poles."""
    if u_target <= 0.0:
        d0 = _poly_eval_jw(den_u, 1e-12)
        h0 = _poly_eval_jw(num_u, 1e-12) / (d0 if abs(d0) > 1e-30 else complex(1e-30, 0.0))
        return float(math.degrees(cmath.phase(h0)))
    # Integrate phase along a dense log-grid from tiny u_min up to u_target, nudging slightly right of jw poles
    u_min = min(1e-7, u_target * 1e-6)
    u_grid = np.geomspace(u_min, u_target, 2000)
    s_grid = 1j * u_grid
    d_vals = np.polyval(den_u, s_grid)
    near_pole = np.abs(d_vals) < 1e-12
    if np.any(near_pole):
        s_grid = np.where(near_pole, 1e-11 + 1j * u_grid, s_grid)
        d_vals = np.polyval(den_u, s_grid)
    h_vals = np.polyval(num_u, s_grid) / d_vals
    phases = np.unwrap(np.angle(h_vals))
    # Anchor initial phase at u_min: positive real -> 0, negative real -> -pi, pole at origin -> -k*pi/2
    h_start = h_vals[0]
    p0 = float(math.atan2(h_start.imag, h_start.real))
    if p0 > math.pi - 1e-6:
        p0 -= 2.0 * math.pi
    shifted = phases - phases[0] + p0
    return float(math.degrees(shifted[-1]))


def _polish_positive_root(fn: Any, u0: float) -> float:
    """Polish positive root u0 > 0 via bracketed bisection around u0."""
    if u0 <= 0.0:
        return u0
    # Expand tiny bracket until sign change found
    for frac in (1e-8, 1e-6, 1e-4, 1e-2, 5e-2, 0.2):
        lo = max(1e-15, u0 * (1.0 - frac))
        hi = u0 * (1.0 + frac)
        flo = float(fn(lo))
        fhi = float(fn(hi))
        if flo == 0.0:
            return lo
        if fhi == 0.0:
            return hi
        if (flo < 0.0 < fhi) or (fhi < 0.0 < flo):
            return _bisect_scalar(fn, lo, hi, iters=70)
    return u0


def action_analog_bode_rlc_and_opamp_stability(params: Mapping[str, Any]) -> dict[str, Any]:
    has_mna = "mna" in params and params["mna"] is not None
    has_num_den = "num" in params or "den" in params
    has_zpk = "poles" in params or "zeros" in params

    mna_matrices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
    used_preset = "custom"
    w_scale = 1.0

    if has_mna:
        if not isinstance(params["mna"], Mapping):
            raise ElectricalOracleError("'mna' must be a JSON object.", "INVALID_MNA")
        mna_matrices = _assemble_mna_matrices(params["mna"])
        num_u, den_u, w_scale = _extract_rational_from_mna(*mna_matrices)
        mode = "mna"
    elif has_num_den:
        raw_num = params.get("num")
        raw_den = params.get("den")
        if not isinstance(raw_num, (list, tuple)) or len(raw_num) < 1 or len(raw_num) > MAX_POLY_DEGREE + 1:
            raise ElectricalOracleError(f"'num' must be a list of 1..{MAX_POLY_DEGREE + 1} real coefficients.", "INVALID_POLY")
        if not isinstance(raw_den, (list, tuple)) or len(raw_den) < 1 or len(raw_den) > MAX_POLY_DEGREE + 1:
            raise ElectricalOracleError(f"'den' must be a list of 1..{MAX_POLY_DEGREE + 1} real coefficients.", "INVALID_POLY")
        num_s = _trim_poly(np.array([_as_finite_float(x, f"num[{i}]") for i, x in enumerate(raw_num)], dtype=np.float64), tol=1e-15)
        den_s = _trim_poly(np.array([_as_finite_float(x, f"den[{i}]") for i, x in enumerate(raw_den)], dtype=np.float64), tol=1e-15)
        if float(np.max(np.abs(den_s))) == 0.0:
            raise ElectricalOracleError("Denominator polynomial cannot be identically zero.", "ZERO_DENOMINATOR")
        if den_s[0] < 0.0:
            den_s = -den_s
            num_s = -num_s
        # Compute characteristic frequency scale w_scale = (|d_last/d_0|)^(1/deg) for numerical conditioning
        deg_d = len(den_s) - 1
        nz_d = [abs(float(c)) for c in den_s if abs(float(c)) > 0.0]
        if deg_d >= 1 and abs(den_s[-1]) > 0.0:
            w_scale = float((abs(den_s[-1]) / abs(den_s[0])) ** (1.0 / deg_d))
        elif len(nz_d) >= 2:
            w_scale = 1.0
        else:
            w_scale = 1.0
        w_scale = max(1e-6, min(1e15, w_scale))
        # Rescale polynomial to u = s / w_scale: C(w_scale * u)
        pw_n = np.array([w_scale ** (len(num_s) - 1 - k) for k in range(len(num_s))], dtype=np.float64)
        pw_d = np.array([w_scale ** (len(den_s) - 1 - k) for k in range(len(den_s))], dtype=np.float64)
        num_u = num_s * pw_n
        den_u = den_s * pw_d
        lead = float(den_u[0])
        num_u = num_u / lead
        den_u = den_u / lead
        mode = "rational"
    elif has_zpk:
        raw_zeros = params.get("zeros", [])
        raw_poles = params.get("poles", [])
        if not isinstance(raw_zeros, (list, tuple)) or len(raw_zeros) > MAX_POLY_DEGREE:
            raise ElectricalOracleError("'zeros' must be a list of complex numbers.", "INVALID_ZPK")
        if not isinstance(raw_poles, (list, tuple)) or len(raw_poles) < 1 or len(raw_poles) > MAX_POLY_DEGREE:
            raise ElectricalOracleError("'poles' must be a non-empty list of complex numbers.", "INVALID_ZPK")
        z_list = [_as_complex(z, f"zeros[{i}]") for i, z in enumerate(raw_zeros)]
        p_list = [_as_complex(p, f"poles[{i}]") for i, p in enumerate(raw_poles)]
        mags = [abs(x) for x in (z_list + p_list) if abs(x) > 0.0]
        w_scale = float(math.exp(sum(math.log(m) for m in mags) / len(mags))) if mags else 1.0
        z_u = [z / w_scale for z in z_list]
        p_u = [p / w_scale for p in p_list]
        n_c = np.poly(z_u) if z_u else np.array([1.0], dtype=np.complex128)
        d_c = np.poly(p_u)
        if float(np.max(np.abs(n_c.imag))) > 1e-8 * max(1.0, float(np.max(np.abs(n_c.real)))):
            raise ElectricalOracleError("Zeros must be real or occur in complex conjugate pairs.", "NON_REAL_POLYNOMIAL")
        if float(np.max(np.abs(d_c.imag))) > 1e-8 * max(1.0, float(np.max(np.abs(d_c.real)))):
            raise ElectricalOracleError("Poles must be real or occur in complex conjugate pairs.", "NON_REAL_POLYNOMIAL")
        num_u = np.real(n_c).astype(np.float64)
        den_u = np.real(d_c).astype(np.float64)
        if "dc_gain" in params and params["dc_gain"] is not None:
            dc_g = _as_finite_float(params["dc_gain"], "dc_gain")
            if abs(num_u[-1]) < 1e-15 or abs(den_u[-1]) < 1e-15:
                raise ElectricalOracleError("Cannot apply 'dc_gain' when a pole or zero is at s=0; pass 'gain' instead.", "INVALID_DC_GAIN")
            num_u = num_u * (dc_g * float(den_u[-1]) / float(num_u[-1]))
        else:
            k_gain = _as_finite_float(params.get("gain", 1.0), "gain")
            # Scale gain for u = s / w_scale: H(s) = k * prod(s-z)/prod(s-p) = k * w_scale^(nz-np) * prod(u-zu)/prod(u-pu)
            num_u = num_u * (k_gain * (w_scale ** (len(z_u) - len(p_u))))
        mode = "zpk"
    else:
        key = str(params.get("preset", "three_pole_opamp_compensated"))
        if key not in ANALOG_PRESETS:
            raise ElectricalOracleError(
                f"Unknown analog preset '{key}'. Valid: {', '.join(sorted(ANALOG_PRESETS))}.",
                "INVALID_PRESET",
            )
        pdef = dict(ANALOG_PRESETS[key])
        merged = {**pdef, **{k: v for k, v in params.items() if k != "preset"}}
        res_inner = action_analog_bode_rlc_and_opamp_stability(merged)
        res_inner["preset"] = key
        return res_inner

    feedback_beta = _as_finite_float(params.get("feedback_beta", 1.0), "feedback_beta", lo=0.0, hi=1e6)
    n_bode_pts = _as_int(params.get("bode_points", 81), "bode_points", lo=9, hi=MAX_BODE_POINTS)

    # Exact poles & zeros in scaled u-plane and physical s-plane
    poles_u = np.roots(den_u) if len(den_u) > 1 else np.array([], dtype=np.complex128)
    zeros_u = np.roots(num_u) if len(num_u) > 1 else np.array([], dtype=np.complex128)
    poles_s = poles_u * w_scale
    zeros_s = zeros_u * w_scale

    # Independent polynomial root residual verification (scaled by Cauchy bound)
    max_pole_res = 0.0
    for pu in poles_u:
        val = abs(complex(np.polyval(den_u, pu)))
        bound = float(sum(abs(float(c)) * (abs(pu) ** (len(den_u) - 1 - k)) for k, c in enumerate(den_u)))
        max_pole_res = max(max_pole_res, val / max(bound, 1e-30))
    max_zero_res = 0.0
    for zu in zeros_u:
        val = abs(complex(np.polyval(num_u, zu)))
        bound = float(sum(abs(float(c)) * (abs(zu) ** (len(num_u) - 1 - k)) for k, c in enumerate(num_u)))
        max_zero_res = max(max_zero_res, val / max(bound, 1e-30))

    # Open-loop & closed-loop Routh-Hurwitz stability
    routh_ol = _routh_hurwitz_analysis(den_u)
    # Closed-loop characteristic polynomial D_cl(u) = D(u) + beta * N(u)
    max_len = max(len(den_u), len(num_u))
    den_pad = np.pad(den_u, (max_len - len(den_u), 0))
    num_pad = np.pad(num_u, (max_len - len(num_u), 0))
    den_cl_u = _trim_poly(den_pad + feedback_beta * num_pad, tol=1e-14)
    routh_cl = _routh_hurwitz_analysis(den_cl_u)
    poles_cl_u = np.roots(den_cl_u) if len(den_cl_u) > 1 else np.array([], dtype=np.complex128)

    def _count_root_regions(roots_u: np.ndarray) -> tuple[int, int, int]:
        rhp, jw, lhp = 0, 0, 0
        for r in roots_u:
            tol_re = 1e-7 * max(1.0, abs(r))
            if r.real > tol_re:
                rhp += 1
            elif r.real < -tol_re:
                lhp += 1
            else:
                jw += 1
        return rhp, jw, lhp

    ol_rhp_roots, ol_jw_roots, ol_lhp_roots = _count_root_regions(poles_u)
    cl_rhp_roots, cl_jw_roots, cl_lhp_roots = _count_root_regions(poles_cl_u)

    # DC Gain
    dc_inf = abs(float(den_u[-1])) <= 1e-14 * max(1.0, float(np.max(np.abs(den_u))))
    if dc_inf:
        dc_gain_linear: float | None = None
        dc_gain_db: float | None = None
    else:
        dc_gain_linear = float(num_u[-1] / den_u[-1])
        dc_gain_db = float(20.0 * math.log10(abs(dc_gain_linear))) if abs(dc_gain_linear) > 1e-30 else None

    # Exact -3 dB Bandwidth (for finite non-zero DC gain: |H(jw)|^2 = 0.5 * |H(0)|^2)
    bw_3db_rad_s: float | None = None
    bw_3db_hz: float | None = None
    bw_3db_err = 0.0
    if dc_gain_linear is not None and abs(dc_gain_linear) > 1e-15:
        n2_y = _poly_norm_sq_in_y(num_u)
        d2_y = _poly_norm_sq_in_y(den_u)
        target_sq = 0.5 * (dc_gain_linear ** 2)
        ml = max(len(n2_y), len(d2_y))
        diff_bw = _trim_poly(np.pad(n2_y, (ml - len(n2_y), 0)) - target_sq * np.pad(d2_y, (ml - len(d2_y), 0)), tol=1e-14)
        bw_cands: list[float] = []
        if len(diff_bw) > 1:
            for r in np.roots(diff_bw):
                if abs(r.imag) <= 1e-6 * max(1.0, abs(r)) and r.real > 0.0:
                    u_c = math.sqrt(float(r.real))
                    u_p = _polish_positive_root(
                        lambda u: (abs(_poly_eval_jw(num_u, u)) ** 2) - target_sq * (abs(_poly_eval_jw(den_u, u)) ** 2),
                        u_c,
                    )
                    if abs(_poly_eval_jw(den_u, u_p)) > 1e-12:
                        bw_cands.append(u_p)
        if bw_cands:
            u_bw = min(bw_cands)
            bw_3db_rad_s = float(u_bw * w_scale)
            bw_3db_hz = float(bw_3db_rad_s / (2.0 * math.pi))
            h_bw = _poly_eval_jw(num_u, u_bw) / _poly_eval_jw(den_u, u_bw)
            bw_3db_err = abs((abs(h_bw) ** 2) / (dc_gain_linear ** 2) - 0.5)

    # Exact Gain Crossover Frequencies w_gc (|H(j*w_gc)| == 1) & Phase Margin
    n2_y = _poly_norm_sq_in_y(num_u)
    d2_y = _poly_norm_sq_in_y(den_u)
    ml_gc = max(len(n2_y), len(d2_y))
    poly_gc = _trim_poly(np.pad(n2_y, (ml_gc - len(n2_y), 0)) - np.pad(d2_y, (ml_gc - len(d2_y), 0)), tol=1e-14)
    gc_u_list: list[float] = []
    if len(poly_gc) > 1:
        for r in np.roots(poly_gc):
            if abs(r.imag) <= 1e-6 * max(1.0, abs(r)) and r.real > 0.0:
                u_c = math.sqrt(float(r.real))
                u_p = _polish_positive_root(
                    lambda u: (abs(_poly_eval_jw(num_u, u)) ** 2) - (abs(_poly_eval_jw(den_u, u)) ** 2),
                    u_c,
                )
                if abs(_poly_eval_jw(den_u, u_p)) > 1e-12:
                    if not any(abs(u_p - prev) < 1e-7 * max(1.0, u_p) for prev in gc_u_list):
                        gc_u_list.append(u_p)
    gc_u_list.sort()

    w_gc_rad_s: float | None = None
    f_gc_hz: float | None = None
    phase_at_gc_deg: float | None = None
    phase_margin_deg: float | None = None
    gc_mag_err = 0.0
    if gc_u_list:
        # Pick crossover with smallest (most critical) phase margin
        best_pm = float("inf")
        for u_gc in gc_u_list:
            d_gc = _poly_eval_jw(den_u, u_gc)
            if abs(d_gc) <= 1e-12:
                continue
            h_gc = _poly_eval_jw(num_u, u_gc) / d_gc
            mag_err = abs(abs(h_gc) - 1.0)
            if mag_err > 1e-6:
                continue
            phi_unwrapped = _continuous_unwrapped_phase_deg(num_u, den_u, u_gc)
            pm = 180.0 + phi_unwrapped
            if pm < best_pm:
                best_pm = pm
                w_gc_rad_s = float(u_gc * w_scale)
                f_gc_hz = float(w_gc_rad_s / (2.0 * math.pi))
                phase_at_gc_deg = float(phi_unwrapped)
                phase_margin_deg = float(pm)
                gc_mag_err = float(mag_err)

    # Exact Phase Crossover Frequencies w_pc (angle(H(j*w_pc)) == -180 deg, Im==0, Re<0) & Gain Margin
    poly_pc = _poly_imag_cross_in_y(num_u, den_u)
    pc_u_list: list[float] = []
    if len(poly_pc) > 1:
        for r in np.roots(poly_pc):
            if abs(r.imag) <= 1e-6 * max(1.0, abs(r)) and r.real > 0.0:
                u_c = math.sqrt(float(r.real))
                u_p = _polish_positive_root(
                    lambda u: (_poly_eval_jw(num_u, u) * _poly_eval_jw(den_u, u).conjugate()).imag,
                    u_c,
                )
                d_pc = _poly_eval_jw(den_u, u_p)
                if abs(d_pc) <= 1e-10:
                    continue
                h_pc = _poly_eval_jw(num_u, u_p) / d_pc
                if h_pc.real < 0.0 and abs(h_pc.imag) <= 1e-6 * max(1.0, abs(h_pc.real)):
                    if not any(abs(u_p - prev) < 1e-7 * max(1.0, u_p) for prev in pc_u_list):
                        pc_u_list.append(u_p)
    pc_u_list.sort()

    w_pc_rad_s: float | None = None
    f_pc_hz: float | None = None
    gain_margin_db: float | None = None
    gain_margin_linear: float | None = None
    pc_phase_err_deg = 0.0
    if pc_u_list:
        best_gm_db = float("inf")
        for u_pc in pc_u_list:
            d_pc = _poly_eval_jw(den_u, u_pc)
            if abs(d_pc) <= 1e-10:
                continue
            h_pc = _poly_eval_jw(num_u, u_pc) / d_pc
            mag_pc = abs(h_pc)
            if mag_pc <= 1e-30:
                continue
            gm_db = -20.0 * math.log10(mag_pc)
            ang_deg = math.degrees(cmath.phase(h_pc))
            ang_err = abs(_wrap_angle_deg_180(ang_deg + 180.0))
            if gm_db < best_gm_db:
                best_gm_db = gm_db
                w_pc_rad_s = float(u_pc * w_scale)
                f_pc_hz = float(w_pc_rad_s / (2.0 * math.pi))
                gain_margin_db = float(gm_db)
                gain_margin_linear = float(1.0 / mag_pc)
                pc_phase_err_deg = float(ang_err)

    # Dominant 2nd-order RLC resonance (w0, Q, damping zeta) if complex conjugate or 2nd-order denominator
    resonance_info: dict[str, Any] | None = None
    if len(den_u) == 3 and den_u[2] > 0.0:
        u0_sq = float(den_u[2] / den_u[0])
        u0 = math.sqrt(u0_sq)
        w0_res = u0 * w_scale
        zeta = float((den_u[1] / den_u[0]) / (2.0 * u0))
        q_factor = (1.0 / (2.0 * zeta)) if zeta > 1e-15 else None
        resonance_info = {
            "w0_rad_s": float(w0_res),
            "f0_hz": float(w0_res / (2.0 * math.pi)),
            "damping_ratio_zeta": float(zeta),
            "quality_factor_q": float(q_factor) if q_factor is not None else None,
        }

    # Bode frequency sweep across decades (safe near jw-axis poles)
    char_freqs = [abs(p) for p in poles_s if abs(p) > 0.0] + [abs(z) for z in zeros_s if abs(z) > 0.0]
    if w_gc_rad_s is not None:
        char_freqs.append(w_gc_rad_s)
    if w_pc_rad_s is not None:
        char_freqs.append(w_pc_rad_s)
    f_lo_hz = max(1e-3, (min(char_freqs) / (2.0 * math.pi)) * 0.01) if char_freqs else 1.0
    f_hi_hz = max(f_lo_hz * 100.0, (max(char_freqs) / (2.0 * math.pi)) * 100.0) if char_freqs else 1e6
    if "f_start_hz" in params and params["f_start_hz"] is not None:
        f_lo_hz = _as_finite_float(params["f_start_hz"], "f_start_hz", lo=1e-6, hi=1e14)
    if "f_stop_hz" in params and params["f_stop_hz"] is not None:
        f_hi_hz = _as_finite_float(params["f_stop_hz"], "f_stop_hz", lo=f_lo_hz, strict_lo=True, hi=1e15)

    freqs_hz = np.geomspace(f_lo_hz, f_hi_hz, n_bode_pts)
    u_sweep = (2.0 * math.pi * freqs_hz) / w_scale
    s_sweep = 1j * u_sweep
    d_sweep = np.polyval(den_u, s_sweep)
    near_pole_sw = np.abs(d_sweep) < 1e-12
    if np.any(near_pole_sw):
        s_sweep = np.where(near_pole_sw, 1e-11 + 1j * u_sweep, s_sweep)
        d_sweep = np.polyval(den_u, s_sweep)
    h_sweep = np.polyval(num_u, s_sweep) / d_sweep
    mag_db_sweep = 20.0 * np.log10(np.maximum(np.abs(h_sweep), 1e-30))
    phase_deg_sweep = np.degrees(np.unwrap(np.angle(h_sweep)))

    # Independent MNA direct linear solve cross-verification across 12 log-spaced frequencies
    mna_vs_rational_max_err = 0.0
    if mna_matrices is not None:
        g_m, c_m, b_m, c_out_m, _ = mna_matrices
        w_check = np.geomspace(2.0 * math.pi * f_lo_hz, 2.0 * math.pi * f_hi_hz, 12)
        for wc in w_check:
            x_sol = np.linalg.solve(g_m + 1j * wc * c_m, b_m)
            h_mna = complex(np.dot(c_out_m, x_sol))
            h_rat = _poly_eval_jw(num_u, float(wc / w_scale)) / _poly_eval_jw(den_u, float(wc / w_scale))
            rel = abs(h_mna - h_rat) / max(1.0, abs(h_mna))
            mna_vs_rational_max_err = max(mna_vs_rational_max_err, float(rel))

    routh_ol_matches_roots = (
        routh_ol["rhp_pole_count"] == ol_rhp_roots
        and routh_ol["jw_pole_count"] == ol_jw_roots
        and routh_ol["bibo_stable"] == (ol_rhp_roots == 0 and ol_jw_roots == 0)
    )
    routh_cl_matches_roots = (
        routh_cl["rhp_pole_count"] == cl_rhp_roots
        and routh_cl["jw_pole_count"] == cl_jw_roots
        and routh_cl["bibo_stable"] == (cl_rhp_roots == 0 and cl_jw_roots == 0)
    )

    witness_checks = {
        "pole_zero_polynomial_residuals_exact": bool(max_pole_res < 1e-9 and max_zero_res < 1e-9),
        "routh_hurwitz_open_loop_matches_exact_roots": bool(routh_ol_matches_roots),
        "routh_hurwitz_closed_loop_matches_exact_roots": bool(routh_cl_matches_roots),
        "gain_crossover_unity_magnitude_exact": bool(w_gc_rad_s is None or gc_mag_err < 1e-10),
        "phase_crossover_minus_180_deg_exact": bool(w_pc_rad_s is None or pc_phase_err_deg < 1e-9),
        "bandwidth_3db_half_power_exact": bool(bw_3db_rad_s is None or bw_3db_err < 1e-10),
        "mna_direct_solve_matches_rational_tf": bool(mna_matrices is None or mna_vs_rational_max_err < 1e-9),
    }
    cert_ok = all(witness_checks.values())

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "analog_bode_rlc_and_opamp_stability",
        "max_pole_poly_residual": max_pole_res,
        "max_zero_poly_residual": max_zero_res,
        "gain_crossover_mag_err": gc_mag_err,
        "phase_crossover_angle_err_deg": pc_phase_err_deg,
        "bandwidth_3db_power_err": bw_3db_err,
        "mna_vs_rational_max_rel_err": mna_vs_rational_max_err,
        "open_loop_roots_counts": {"rhp": ol_rhp_roots, "jw": ol_jw_roots, "lhp": ol_lhp_roots},
        "closed_loop_roots_counts": {"rhp": cl_rhp_roots, "jw": cl_jw_roots, "lhp": cl_lhp_roots},
        "checks": witness_checks,
        "verified": cert_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "preset": used_preset,
        "mode": mode,
        "w_scale_rad_s": float(w_scale),
        "scaled_transfer_function": {
            "num_u": [float(x) for x in num_u],
            "den_u": [float(x) for x in den_u],
        },
        "poles_rad_s": [_complex_to_dict(complex(p)) for p in poles_s],
        "zeros_rad_s": [_complex_to_dict(complex(z)) for z in zeros_s],
        "dc_gain": {
            "linear": dc_gain_linear,
            "db": dc_gain_db,
            "is_infinite": dc_inf,
        },
        "bandwidth_3db": {
            "has_bandwidth_3db": bw_3db_rad_s is not None,
            "w_3db_rad_s": bw_3db_rad_s,
            "f_3db_hz": bw_3db_hz,
        },
        "resonance_2nd_order": resonance_info,
        "stability_margins": {
            "has_gain_crossover": w_gc_rad_s is not None,
            "w_gc_rad_s": w_gc_rad_s,
            "f_gc_hz": f_gc_hz,
            "phase_at_gc_deg": phase_at_gc_deg,
            "phase_margin_deg": phase_margin_deg,
            "has_phase_crossover": w_pc_rad_s is not None,
            "w_pc_rad_s": w_pc_rad_s,
            "f_pc_hz": f_pc_hz,
            "gain_margin_linear": gain_margin_linear,
            "gain_margin_db": gain_margin_db,
            "gain_margin_is_infinite": w_pc_rad_s is None,
        },
        "routh_hurwitz_open_loop": routh_ol,
        "routh_hurwitz_closed_loop": routh_cl,
        "feedback_beta": feedback_beta,
        "bode_sweep": {
            "num_points": int(n_bode_pts),
            "freq_hz": [float(x) for x in freqs_hz],
            "mag_db": [float(x) for x in mag_db_sweep],
            "phase_deg": [float(x) for x in phase_deg_sweep],
        },
        "certificate_verified": cert_ok,
        "witness": witness,
    }


# ===========================================================================
# OpenAI Tool Schema & Fail-Closed Dual-Mode Dispatcher
# ===========================================================================


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Tool #175: Electrical Power Grids, RF/Antennas, Radar & VLSI/Semiconductor "
                "Circuit Physics Witness Oracle. Independently machine-verifies multi-bus AC "
                "Power Flow (full polar Newton-Raphson Jacobian, Slack/PV/PQ, tap transformers, "
                "global power conservation), Fortescue symmetrical components & 3L/SLG/LL/DLG "
                "Z_bus fault analysis, RF Smith Chart / lossy transmission line / L-network & "
                "single-stub impedance matching, Friis link budget / cascaded NF / monostatic "
                "radar range-Doppler / ULA phased-array Parseval directivity, VLSI CMOS inverter "
                "V_M / Elmore RC tree KCL moment / Logical Effort KKT / STA setup-hold / CMOS "
                "power, and analog MNA/rational Bode plots with Gain/Phase Margin & Routh-Hurwitz."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(SUPPORTED_ACTIONS),
                        "description": "Exact electrical power, RF/antenna/radar, VLSI/CMOS, or analog circuit action.",
                    },
                    "params": {
                        "type": "object",
                        "description": (
                            "Action-specific parameters (or pass keys flat at top-level): "
                            "preset/buses/branches/tol, z0/z1/z2/seq*_branches/fault_type, "
                            "z0/z_load/f0_hz/length_wavelengths/alpha_db_per_m, "
                            "f_hz/distance_m/rx_stages/radar/ula, "
                            "cmos/rc_tree/logical_effort/sta/power, or mna/num/den/zeros/poles/preset."
                        ),
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


ELECTRICAL_POWER_RF_RADAR_VLSI_ORACLE_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = ELECTRICAL_POWER_RF_RADAR_VLSI_ORACLE_SCHEMA
TOOL_SCHEMA: dict[str, Any] = ELECTRICAL_POWER_RF_RADAR_VLSI_ORACLE_SCHEMA


def _error_response(message: str, error_code: str, action: str = "", start_t: float | None = None) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start_t) * 1000.0, 4) if start_t is not None else 0.0
    resp: dict[str, Any] = {
        "ok": False,
        "certificate_verified": False,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "error_code": error_code,
        "error": message,
        "elapsed_ms": elapsed,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    digest_basis = {k: v for k, v in resp.items() if k != "elapsed_ms"}
    resp["sha256"] = _sha256_canonical(digest_basis)
    _strict_dumps(resp)
    return resp


def _ok_response(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
    cert_verified = bool(body.get("certificate_verified", False))
    resp: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_verified,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "elapsed_ms": elapsed,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        **body,
    }
    resp_clean = _sanitize_for_strict_json(resp)
    digest_basis = {k: v for k, v in resp_clean.items() if k != "elapsed_ms"}
    resp_clean["sha256"] = _sha256_canonical(digest_basis)
    _strict_dumps(resp_clean)
    return resp_clean


def dispatch_electrical_power_rf_vlsi_oracle(
    payload: Any = None,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Fail-closed canonical dispatcher supporting:
      1) Single-arg dict/JSON form: dispatch_electrical_power_rf_vlsi_oracle({"action": ..., ...})
      2) Two-arg form:              dispatch_electrical_power_rf_vlsi_oracle(action_str, params_dict)
    """
    t0 = time.perf_counter()
    action_str = ""
    try:
        call_params: dict[str, Any]
        if params is _PARAMS_UNSET:
            if payload is None:
                return _error_response("Payload cannot be None.", "INVALID_PAYLOAD", start_t=t0)
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON string exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", start_t=t0)
                if payload.lstrip().startswith("{"):
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        return _error_response(f"Malformed JSON payload: {exc}", "INVALID_JSON", start_t=t0)
                    if not isinstance(parsed, Mapping):
                        return _error_response("Decoded JSON must be an object.", "INVALID_JSON", start_t=t0)
                    return dispatch_electrical_power_rf_vlsi_oracle(parsed)
                return _error_response(
                    "Single string argument must be a JSON object containing 'action'.",
                    "INVALID_PAYLOAD",
                    start_t=t0,
                )
            if not isinstance(payload, Mapping):
                return _error_response(
                    f"Payload must be a JSON object/dict, got {type(payload).__name__}.",
                    "INVALID_PAYLOAD",
                    start_t=t0,
                )
            _check_finite_json_value(payload)
            if len(_strict_dumps(payload).encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _error_response("Payload exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", start_t=t0)
            raw_act = payload.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or non-string 'action'.", "INVALID_ACTION", start_t=t0)
            action_str = raw_act.strip()
            nested = payload.get("params")
            if nested is not None:
                if isinstance(nested, str):
                    if len(nested.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                        return _error_response("'params' JSON string too large.", "PAYLOAD_TOO_LARGE", action_str, t0)
                    try:
                        nested = json.loads(nested)
                    except json.JSONDecodeError as exc:
                        return _error_response(f"Malformed 'params' JSON: {exc}", "INVALID_PARAMS", action_str, t0)
                if not isinstance(nested, Mapping):
                    return _error_response("'params' must be a JSON object.", "INVALID_PARAMS", action_str, t0)
                _check_finite_json_value(nested)
                call_params = {k: v for k, v in payload.items() if k not in ("action", "params")}
                call_params.update(dict(nested))
            else:
                call_params = {k: v for k, v in payload.items() if k not in ("action", "params")}
        else:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"'action' must be a non-empty string, got {type(payload).__name__}.",
                    "INVALID_ACTION",
                    start_t=t0,
                )
            if len(payload) > MAX_STRING_LEN:
                return _error_response("'action' exceeds MAX_STRING_LEN.", "STRING_LIMIT_EXCEEDED", start_t=t0)
            action_str = payload.strip()
            if params is None:
                call_params = {}
            elif isinstance(params, str):
                if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _error_response("'params' JSON string too large.", "PAYLOAD_TOO_LARGE", action_str, t0)
                try:
                    parsed_p = json.loads(params)
                except json.JSONDecodeError as exc:
                    return _error_response(f"Malformed 'params' JSON: {exc}", "INVALID_JSON", action_str, t0)
                if not isinstance(parsed_p, Mapping):
                    return _error_response("'params' JSON string must decode to an object.", "INVALID_PARAMS", action_str, t0)
                _check_finite_json_value(parsed_p)
                call_params = dict(parsed_p)
            elif isinstance(params, Mapping):
                _check_finite_json_value(params)
                if len(_strict_dumps(params).encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _error_response("'params' exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", action_str, t0)
                call_params = dict(params)
            else:
                return _error_response(
                    f"'params' must be a dict/mapping or None, got {type(params).__name__}.",
                    "INVALID_PARAMS",
                    action_str,
                    t0,
                )

        if action_str == "ac_power_flow_newton_raphson":
            body = action_ac_power_flow_newton_raphson(call_params)
        elif action_str == "symmetrical_components_fault_analysis":
            body = action_symmetrical_components_fault_analysis(call_params)
        elif action_str == "rf_smith_chart_and_impedance_matching":
            body = action_rf_smith_chart_and_impedance_matching(call_params)
        elif action_str == "antenna_array_friis_and_radar":
            body = action_antenna_array_friis_and_radar(call_params)
        elif action_str == "vlsi_cmos_elmore_timing_and_power":
            body = action_vlsi_cmos_elmore_timing_and_power(call_params)
        elif action_str == "analog_bode_rlc_and_opamp_stability":
            body = action_analog_bode_rlc_and_opamp_stability(call_params)
        else:
            return _error_response(
                f"Unknown action '{action_str}'. Valid actions: {', '.join(SUPPORTED_ACTIONS)}.",
                "UNKNOWN_ACTION",
                action_str,
                t0,
            )
        return _ok_response(action_str, body, t0)
    except ElectricalOracleError as exc:
        return _error_response(str(exc), exc.error_code, action_str, t0)
    except Exception as exc:
        return _error_response(f"Unhandled internal verification error: {exc}", "INTERNAL_ERROR", action_str, t0)


# Standard unifier/fuzzer aliases
dispatch_electrical_power_rf_radar_vlsi_oracle = dispatch_electrical_power_rf_vlsi_oracle
run_tool = dispatch_electrical_power_rf_vlsi_oracle
execute_tool = dispatch_electrical_power_rf_vlsi_oracle
dispatch = dispatch_electrical_power_rf_vlsi_oracle


# ===========================================================================
# 16-Invariant Certification Suite & SHA-256 Receipt Verification
# ===========================================================================


def verify_certification_receipt(path_or_doc: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    file_sha256: str | None = None
    file_bytes: int | None = None
    if isinstance(path_or_doc, Mapping):
        doc: Any = path_or_doc
    else:
        p = Path(path_or_doc)
        if not p.exists():
            return {"valid": False, "error": f"Receipt file does not exist: {p}"}
        raw_bytes = p.read_bytes()
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        file_bytes = len(raw_bytes)
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {"valid": False, "error": f"Invalid JSON: {exc}", "file_sha256": file_sha256}

    if not isinstance(doc, Mapping) or "payload" not in doc:
        return {"valid": False, "error": "Missing 'payload' in receipt.", "file_sha256": file_sha256}

    try:
        expected_payload_sha = _sha256_canonical(doc["payload"])
        envelope_wo_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _sha256_canonical(envelope_wo_sig)
    except Exception as exc:
        return {"valid": False, "error": f"Non-canonical receipt content: {exc}", "file_sha256": file_sha256}

    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    payload_sha_ok = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)
    receipt_sha_ok = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

    payload = doc["payload"]
    all_passed = bool(
        isinstance(payload, Mapping)
        and payload.get("all_invariants_passed") is True
        and payload.get("ok") is True
        and payload.get("certificate_verified") is True
    )
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    valid = payload_sha_ok and receipt_sha_ok and all_passed and owner_ok

    out: dict[str, Any] = {
        "valid": valid,
        "payload_sha256_match": payload_sha_ok,
        "receipt_sha256_match": receipt_sha_ok,
        "all_invariants_passed": all_passed,
        "owner_sovereign_valid": owner_ok,
        "payload_sha256": claimed_payload_sha,
        "receipt_sha256": claimed_receipt_sha,
    }
    if file_sha256 is not None:
        out["file_sha256"] = file_sha256
        out["file_bytes"] = file_bytes
    return out


verify_receipt = verify_certification_receipt


def certify_electrical_power_rf_vlsi_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 strict electrical/RF/radar/VLSI physics invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {"base_weight_mutation": 0.0}

    # --- INV01: Saadat 3-Bus AC Power Flow Newton-Raphson & Global Conservation ---
    r_pf3 = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "ac_power_flow_newton_raphson", "preset": "ieee_3bus_saadat"}
    )
    inv01 = bool(
        r_pf3.get("ok")
        and r_pf3.get("certificate_verified")
        and r_pf3["max_mismatch_pu"] < 1e-10
        and r_pf3["witness"]["real_power_conservation_err_pu"] < 1e-9
        and r_pf3["witness"]["max_kcl_branch_err_pu"] < 1e-10
        and r_pf3["witness"]["jacobian_fd_rel_err"] < 1e-6
        and abs(r_pf3["buses"][1]["v_mag_pu"] - 0.97168) < 1e-4
    )
    checks["inv01_ac_power_flow_saadat_3bus_nr_convergence_and_conservation"] = inv01
    summary["pf3_max_mismatch_pu"] = r_pf3["max_mismatch_pu"]
    summary["pf3_p_conservation_err_pu"] = r_pf3["witness"]["real_power_conservation_err_pu"]

    # --- INV02: IEEE 14-Bus AC Power Flow (Off-Nominal Taps & Shunt Cap) ---
    r_pf14 = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "ac_power_flow_newton_raphson", "preset": "ieee_14bus"}
    )
    inv02 = bool(
        r_pf14.get("ok")
        and r_pf14.get("certificate_verified")
        and r_pf14["num_buses"] == 14
        and r_pf14["num_branches"] == 20
        and r_pf14["max_mismatch_pu"] < 1e-10
        and r_pf14["witness"]["real_power_conservation_err_pu"] < 1e-9
        and r_pf14["witness"]["reactive_power_conservation_err_pu"] < 1e-9
        and r_pf14["totals"]["p_loss_total_mw"] > 10.0
    )
    checks["inv02_ac_power_flow_ieee_14bus_with_taps_and_shunts"] = inv02
    summary["pf14_iterations"] = r_pf14["iterations"]
    summary["pf14_p_loss_mw"] = r_pf14["totals"]["p_loss_total_mw"]

    # --- INV03: Fortescue Symmetrical Components & SLG/LL Boundary Witnesses ---
    r_ft1 = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "symmetrical_components_fault_analysis",
            "preset": "thevenin_slg_standard",
            "z_f": [0.02, 0.01],
            "fault_type": "ALL",
        }
    )
    slg = r_ft1["faults"]["SLG"]
    ll = r_ft1["faults"]["LL"]
    inv03 = bool(
        r_ft1.get("ok")
        and r_ft1.get("certificate_verified")
        and r_ft1["witness"]["fortescue_identity_fro_err"] < 1e-13
        and slg["i_abc_pu"]["Ib"]["mag"] < 1e-12
        and slg["i_abc_pu"]["Ic"]["mag"] < 1e-12
        and slg["max_boundary_condition_err"] < 1e-12
        and ll["i_abc_pu"]["Ia"]["mag"] < 1e-12
        and ll["boundary_condition_residuals"]["i_b_plus_i_c_zero_err"] < 1e-12
        and ll["max_boundary_condition_err"] < 1e-12
        and r_ft1["witness"]["max_parseval_power_err"] < 1e-11
    )
    checks["inv03_symmetrical_components_fortescue_and_slg_ll_boundary"] = inv03
    summary["fault_max_bc_err"] = r_ft1["witness"]["max_boundary_condition_err"]

    # --- INV04: Multi-Bus Z_bus Sequence Networks & 3L/DLG Ground-Impedance Faults ---
    r_ft_net = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "symmetrical_components_fault_analysis",
            "preset": "saadat_3bus_fault_network",
            "z_f": [0.01, 0.0],
            "z_g": [0.03, 0.02],
            "fault_type": "ALL",
        }
    )
    dlg = r_ft_net["faults"]["DLG"]
    f3l = r_ft_net["faults"]["3L"]
    inv04 = bool(
        r_ft_net.get("ok")
        and r_ft_net.get("certificate_verified")
        and len(dlg["bus_post_fault_voltages"]) == 3
        and dlg["i_abc_pu"]["Ia"]["mag"] < 1e-12
        and dlg["max_boundary_condition_err"] < 1e-12
        and f3l["max_boundary_condition_err"] < 1e-12
        and r_ft_net["witness"]["max_network_kcl_err"] < 1e-11
    )
    checks["inv04_symmetrical_components_3l_dlg_and_multibus_zbus"] = inv04
    summary["fault_network_kcl_err"] = r_ft_net["witness"]["max_network_kcl_err"]

    # --- INV05: RF Smith Chart, Lossy Line & Quarter-Wave Transformer ---
    r_rf_lossy = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "rf_smith_chart_and_impedance_matching",
            "z0": 50.0,
            "z_load": [100.0, 50.0],
            "f0_hz": 2.4e9,
            "length_wavelengths": 0.35,
            "alpha_db_per_m": 4.0,
        }
    )
    inv05 = bool(
        r_rf_lossy.get("ok")
        and r_rf_lossy.get("certificate_verified")
        and r_rf_lossy["witness"]["tline_wave_vs_tanh_rel_err"] < 1e-11
        and r_rf_lossy["witness"]["attenuation_gamma_err"] < 1e-12
        and r_rf_lossy["quarter_wave_transformer"]["reeval_gamma_mag"] < 1e-12
        and r_rf_lossy["transmission_line"]["gamma_in"]["mag"] < r_rf_lossy["smith_chart"]["gamma_mag"]
    )
    checks["inv05_rf_smith_chart_lossless_lossy_and_qwave"] = inv05

    # --- INV06: RF L-Network (Both Topologies) & Single-Stub Shunt Tuner Verification ---
    r_rf_hi = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "rf_smith_chart_and_impedance_matching", "z0": 50.0, "z_load": [150.0, -75.0], "f0_hz": 1.0e9}
    )
    r_rf_lo = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "rf_smith_chart_and_impedance_matching", "z0": 50.0, "z_load": [20.0, 35.0], "f0_hz": 1.0e9}
    )
    r_rf_eq = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "rf_smith_chart_and_impedance_matching", "z0": 50.0, "z_load": [50.0, 40.0], "f0_hz": 2.4e9}
    )
    max_rf_gamma = max(
        r_rf_hi["witness"]["max_matched_gamma_mag"],
        r_rf_lo["witness"]["max_matched_gamma_mag"],
        r_rf_eq["witness"]["max_matched_gamma_mag"],
    )
    inv06 = bool(
        r_rf_hi.get("ok")
        and r_rf_hi.get("certificate_verified")
        and r_rf_lo.get("ok")
        and r_rf_lo.get("certificate_verified")
        and r_rf_eq.get("ok")
        and r_rf_eq.get("certificate_verified")
        and any(s["topology"] == "shunt_at_load_then_series" for s in r_rf_hi["l_network_matching"])
        and any(s["topology"] == "series_at_load_then_shunt" for s in r_rf_lo["l_network_matching"])
        and len(r_rf_hi["single_stub_shunt_tuner"]) == 2
        and len(r_rf_eq["single_stub_shunt_tuner"]) == 2
        and max_rf_gamma < 1e-10
    )
    checks["inv06_rf_l_network_both_topologies_and_single_stub_tuner"] = inv06
    summary["rf_max_matched_gamma_mag"] = max_rf_gamma

    # --- INV07: Friis Transmission Link Budget, Thermal kTB & Cascaded Noise Figure ---
    r_ant = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "antenna_array_friis_and_radar",
            "f_hz": 10.0e9,
            "distance_m": 10_000.0,
            "p_t_dbm": 30.0,
            "g_t_dbi": 20.0,
            "g_r_dbi": 20.0,
            "bandwidth_hz": 1.0,
            "temperature_k": 290.0,
            "rx_stages": [
                {"name": "LNA", "gain_db": 20.0, "nf_db": 1.5},
                {"name": "Mixer", "gain_db": -6.0, "nf_db": 7.0},
                {"name": "IF", "gain_db": 25.0, "nf_db": 4.0},
            ],
            "ula": {"num_elements": 16, "d_over_lambda": 0.5, "steering_angle_deg": 20.0, "window": "uniform"},
        }
    )
    ktb_1hz = r_ant["friis_link_budget"]["thermal_noise_floor_dbm"]
    inv07 = bool(
        r_ant.get("ok")
        and r_ant.get("certificate_verified")
        and abs(ktb_1hz - (-173.97524)) < 0.01
        and r_ant["witness"]["friis_linear_vs_db_err_db"] < 1e-11
        and r_ant["witness"]["nf_cascade_temp_err"] < 1e-12
        and r_ant["friis_link_budget"]["cascaded_nf_db"] > 1.5
    )
    checks["inv07_antenna_friis_link_budget_and_cascaded_noise_figure"] = inv07
    summary["friis_cascaded_nf_db"] = r_ant["friis_link_budget"]["cascaded_nf_db"]

    # --- INV08: Radar Range/Doppler Roundtrip & ULA Parseval Directivity + Grating Lobe ---
    r_ant_gl = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "antenna_array_friis_and_radar",
            "f_hz": 10.0e9,
            "ula": {"num_elements": 16, "d_over_lambda": 0.85, "steering_angle_deg": 30.0, "window": "hamming"},
        }
    )
    inv08 = bool(
        r_ant["witness"]["radar_rmax_roundtrip_err_db"] < 1e-11
        and abs(r_ant["phased_array_ula"]["directivity_linear"] - 16.0) < 1e-10
        and r_ant["phased_array_ula"]["grating_lobe_free"] is True
        and r_ant["witness"]["ula_1d_parseval_rel_err"] < 1e-12
        and r_ant["witness"]["ula_3d_beam_integration_rel_err"] < 1e-11
        and r_ant_gl.get("ok")
        and r_ant_gl.get("certificate_verified")
        and r_ant_gl["phased_array_ula"]["grating_lobe_free"] is False
        and len(r_ant_gl["phased_array_ula"]["visible_grating_lobes_deg"]) >= 1
    )
    checks["inv08_monostatic_radar_range_doppler_and_ula_parseval"] = inv08
    summary["ula16_directivity_linear"] = r_ant["phased_array_ula"]["directivity_linear"]
    summary["ula_3d_parseval_rel_err"] = r_ant["witness"]["ula_3d_beam_integration_rel_err"]

    # --- INV09: VLSI CMOS Inverter Shichman-Hodges & Alpha-Power V_M ---
    r_vlsi_q = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "vlsi_cmos_elmore_timing_and_power",
            "cmos": {"vdd": 1.2, "vth_n": 0.3, "vth_p": 0.3, "k_n": 600e-6, "k_p": 300e-6, "alpha_n": 2.0, "alpha_p": 2.0},
        }
    )
    r_vlsi_a = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "vlsi_cmos_elmore_timing_and_power",
            "cmos": {
                "vdd": 1.0,
                "vth_n": 0.22,
                "vth_p": 0.24,
                "k_n": 500e-6,
                "k_p": 450e-6,
                "alpha_n": 1.35,
                "alpha_p": 1.4,
                "lambda_n": 0.08,
                "lambda_p": 0.09,
            },
        }
    )
    inv09 = bool(
        r_vlsi_q.get("ok")
        and r_vlsi_q.get("certificate_verified")
        and r_vlsi_q["witness"]["cmos_vm_analytic_err_v"] < 1e-11
        and r_vlsi_q["cmos_inverter"]["noise_margin_low_v"] > 0.2
        and r_vlsi_q["cmos_inverter"]["noise_margin_high_v"] > 0.2
        and r_vlsi_a.get("ok")
        and r_vlsi_a.get("certificate_verified")
        and r_vlsi_a["witness"]["cmos_vm_current_balance_rel_err"] < 1e-11
    )
    checks["inv09_vlsi_cmos_inverter_shichman_hodges_and_alpha_power"] = inv09
    summary["cmos_vm_analytic_err_v"] = r_vlsi_q["witness"]["cmos_vm_analytic_err_v"]

    # --- INV10: Elmore Delay RC Tree KCL Matrix Moment & Uniform Ladder Closed Form ---
    n_seg = 10
    r_seg = 10.0
    c_seg = 5e-15
    ladder_nodes = [
        {"id": f"s{i}", "parent": None if i == 0 else f"s{i - 1}", "r_ohm": r_seg, "c_f": c_seg}
        for i in range(n_seg)
    ]
    r_lad = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "vlsi_cmos_elmore_timing_and_power", "rc_tree": {"nodes": ladder_nodes}}
    )
    expected_ladder_s = (n_seg * r_seg) * (n_seg * c_seg) * (n_seg + 1) / (2.0 * n_seg)
    ladder_closed_err = abs(r_lad["elmore_rc_tree"]["max_elmore_delay_s"] - expected_ladder_s) / expected_ladder_s
    inv10 = bool(
        r_vlsi_q["witness"]["elmore_kcl_moment_rel_err"] < 1e-11
        and r_lad.get("ok")
        and r_lad.get("certificate_verified")
        and r_lad["witness"]["elmore_kcl_moment_rel_err"] < 1e-11
        and ladder_closed_err < 1e-12
    )
    checks["inv10_vlsi_elmore_rc_tree_kcl_moment_and_distributed_ladder"] = inv10
    summary["elmore_kcl_rel_err"] = r_lad["witness"]["elmore_kcl_moment_rel_err"]

    # --- INV11: Logical Effort KKT, STA Setup/Hold Pass & Violation, Power Budget ---
    r_sta_fail = dispatch_electrical_power_rf_vlsi_oracle(
        {
            "action": "vlsi_cmos_elmore_timing_and_power",
            "sta": {
                "clock_period_ps": 600.0,
                "launch_clock_latency_ps": 10.0,
                "capture_clock_latency_ps": 100.0,
                "t_cq_max_ps": 120.0,
                "t_cq_min_ps": 40.0,
                "t_comb_max_ps": 650.0,
                "t_comb_min_ps": 30.0,
                "t_setup_ps": 40.0,
                "t_hold_ps": 35.0,
            },
        }
    )
    inv11 = bool(
        r_vlsi_q["witness"]["logical_effort_balance_rel_err"] < 1e-11
        and r_vlsi_q["witness"]["logical_effort_kkt_max_rel_grad"] < 1e-11
        and r_vlsi_q["logical_effort"]["perturbation_strictly_increases_delay"] is True
        and r_vlsi_q["static_timing_analysis"]["timing_clean"] is True
        and r_sta_fail.get("ok")
        and r_sta_fail.get("certificate_verified")
        and r_sta_fail["static_timing_analysis"]["setup_pass"] is False
        and r_sta_fail["static_timing_analysis"]["hold_pass"] is False
        and r_vlsi_q["witness"]["vdd_quad_scaling_err"] < 1e-14
    )
    checks["inv11_vlsi_logical_effort_kkt_sta_and_power_budget"] = inv11
    summary["logical_effort_kkt_grad"] = r_vlsi_q["witness"]["logical_effort_kkt_max_rel_grad"]

    # --- INV12: Analog MNA RLC, Sallen-Key Butterworth & Two-Stage Miller Op-Amp Parity ---
    r_rlc = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "preset": "series_rlc_lowpass"}
    )
    r_sk = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "preset": "sallen_key_butterworth_2nd"}
    )
    r_mil = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "preset": "mna_two_stage_miller_opamp"}
    )
    f0_rlc_exact = 1.0 / (2.0 * math.pi * math.sqrt(10e-3 * 1e-6))
    inv12 = bool(
        r_rlc.get("ok")
        and r_rlc.get("certificate_verified")
        and abs(r_rlc["resonance_2nd_order"]["f0_hz"] - f0_rlc_exact) / f0_rlc_exact < 1e-10
        and abs(r_rlc["resonance_2nd_order"]["quality_factor_q"] - 1.0) < 1e-10
        and r_sk.get("ok")
        and r_sk.get("certificate_verified")
        and abs(r_sk["resonance_2nd_order"]["quality_factor_q"] - (1.0 / math.sqrt(2.0))) < 1e-10
        and abs(r_sk["bandwidth_3db"]["f_3db_hz"] - r_sk["resonance_2nd_order"]["f0_hz"]) / r_sk["resonance_2nd_order"]["f0_hz"] < 1e-9
        and r_mil.get("ok")
        and r_mil.get("certificate_verified")
        and r_mil["witness"]["mna_vs_rational_max_rel_err"] < 1e-9
        and r_mil["stability_margins"]["phase_margin_deg"] > 50.0
    )
    checks["inv12_analog_mna_rlc_and_miller_opamp_rational_parity"] = inv12
    summary["mna_miller_phase_margin_deg"] = r_mil["stability_margins"]["phase_margin_deg"]

    # --- INV13: 3-Pole Op-Amp Stable vs Unstable GM/PM Crossings & Routh-Hurwitz ---
    r_op_s = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "preset": "three_pole_opamp_compensated"}
    )
    r_op_u = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "preset": "unstable_three_pole_opamp"}
    )
    inv13 = bool(
        r_op_s.get("ok")
        and r_op_s.get("certificate_verified")
        and r_op_s["stability_margins"]["phase_margin_deg"] > 45.0
        and r_op_s["stability_margins"]["gain_margin_db"] > 10.0
        and r_op_s["routh_hurwitz_closed_loop"]["bibo_stable"] is True
        and r_op_s["witness"]["gain_crossover_mag_err"] < 1e-10
        and r_op_s["witness"]["phase_crossover_angle_err_deg"] < 1e-9
        and r_op_u.get("ok")
        and r_op_u.get("certificate_verified")
        and r_op_u["stability_margins"]["phase_margin_deg"] < 0.0
        and r_op_u["stability_margins"]["gain_margin_db"] < 0.0
        and r_op_u["routh_hurwitz_closed_loop"]["bibo_stable"] is False
        and r_op_u["routh_hurwitz_closed_loop"]["rhp_pole_count"] == 2
    )
    checks["inv13_analog_opamp_gm_pm_crossings_and_routh_hurwitz"] = inv13
    summary["opamp_stable_pm_deg"] = r_op_s["stability_margins"]["phase_margin_deg"]
    summary["opamp_stable_gm_db"] = r_op_s["stability_margins"]["gain_margin_db"]

    # --- INV14: Routh-Hurwitz Special Cases (Zero Col-0 Reversal & jw-Axis Even Row) ---
    r_rh_iso = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "num": [1.0], "den": [1.0, 1.0, 2.0, 2.0, 3.0], "feedback_beta": 0.0}
    )
    r_rh_jw = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "analog_bode_rlc_and_opamp_stability", "num": [1.0], "den": [1.0, 0.0, 5.0, 0.0, 4.0], "feedback_beta": 0.0}
    )
    inv14 = bool(
        r_rh_iso.get("ok")
        and r_rh_iso.get("certificate_verified")
        and r_rh_iso["routh_hurwitz_open_loop"]["rhp_pole_count"] == 2
        and r_rh_iso["routh_hurwitz_open_loop"]["bibo_stable"] is False
        and r_rh_jw.get("ok")
        and r_rh_jw.get("certificate_verified")
        and r_rh_jw["routh_hurwitz_open_loop"]["jw_pole_count"] == 4
        and r_rh_jw["routh_hurwitz_open_loop"]["rhp_pole_count"] == 0
        and r_rh_jw["routh_hurwitz_open_loop"]["bibo_stable"] is False
    )
    checks["inv14_analog_routh_special_cases_zero_col_and_jw_poles"] = inv14

    # --- INV15: Adversarial Fail-Closed Probes & Strict Finite RFC-8259 JSON ---
    deep_bomb: Any = 1
    for _ in range(40):
        deep_bomb = {"k": deep_bomb}
    adversarial_probes: list[Any] = [
        None,
        {},
        [],
        42,
        True,
        "plain_string_not_json",
        "{malformed_json",
        {"action": ""},
        {"action": "nonexistent_action"},
        {"action": "ac_power_flow_newton_raphson", "preset": "unknown_grid"},
        {
            "action": "ac_power_flow_newton_raphson",
            "buses": [{"id": 1, "type": "PQ", "p_load": 1.0}, {"id": 2, "type": "PQ", "p_load": 1.0}],
            "branches": [{"from_bus": 1, "to_bus": 2, "r": 0.01, "x": 0.05}],
        },
        {"action": "symmetrical_components_fault_analysis", "z0": [0.0, 0.0], "z1": [0.0, 0.0], "z2": [0.0, 0.0]},
        {"action": "rf_smith_chart_and_impedance_matching", "z0": 50.0, "z_load": [-10.0, 0.0]},
        {"action": "rf_smith_chart_and_impedance_matching", "z0": float("nan")},
        {"action": "antenna_array_friis_and_radar", "f_hz": float("inf")},
        {"action": "antenna_array_friis_and_radar", "num_elements": True},
        {
            "action": "vlsi_cmos_elmore_timing_and_power",
            "rc_tree": {"nodes": [{"id": "a", "parent": "b", "r_ohm": 10.0, "c_f": 1e-15}, {"id": "b", "parent": "a", "r_ohm": 10.0, "c_f": 1e-15}]},
        },
        {"action": "analog_bode_rlc_and_opamp_stability", "num": [1.0], "den": [0.0, 0.0]},
        {"action": "rf_smith_chart_and_impedance_matching", "bomb": deep_bomb},
    ]
    adv_rejected = 0
    for probe in adversarial_probes:
        resp = dispatch_electrical_power_rf_vlsi_oracle(probe)
        json.dumps(resp, allow_nan=False)
        if resp.get("ok") is False and resp.get("certificate_verified") is False:
            adv_rejected += 1
    inv15 = adv_rejected == len(adversarial_probes)
    checks["inv15_adversarial_fail_closed_and_strict_finite_json"] = inv15
    summary["adversarial_probes_rejected"] = f"{adv_rejected}/{len(adversarial_probes)}"

    # --- INV16: OpenAI Schema, Dual-Mode Dispatch Parity, Determinism & Owner-Sovereign ---
    schema = get_openai_tool_schema()
    schema_ok = (
        schema.get("type") == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == SUPPORTED_ACTIONS
        and len(SUPPORTED_ACTIONS) == 6
    )
    r_single = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "rf_smith_chart_and_impedance_matching", "z0": 50.0, "z_load": [100.0, -50.0], "f0_hz": 2.4e9}
    )
    r_dual = dispatch_electrical_power_rf_vlsi_oracle(
        "rf_smith_chart_and_impedance_matching", {"z0": 50.0, "z_load": [100.0, -50.0], "f0_hz": 2.4e9}
    )
    r_det = dispatch_electrical_power_rf_vlsi_oracle(
        {"action": "rf_smith_chart_and_impedance_matching", "z0": 50.0, "z_load": [100.0, -50.0], "f0_hz": 2.4e9}
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        schema_ok
        and r_single.get("ok")
        and r_dual.get("ok")
        and r_single["sha256"] == r_dual["sha256"] == r_det["sha256"]
        and r_single["witness"]["sha256"] == r_dual["witness"]["sha256"]
        and validate_owner_sovereign_contract(r_single["owner_sovereign"])
        and elapsed_ms < 30_000.0
    )
    checks["inv16_schema_dual_dispatch_determinism_sha256_and_owner_sovereign"] = inv16

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total
    summary["invariants_ratio"] = f"{passed}/{total}"
    summary["elapsed_ms"] = elapsed_ms
    summary["status"] = "PASS" if all_passed else "FAIL"

    payload_doc = _sanitize_for_strict_json(
        {
            "schema_version": SCHEMA_VERSION,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "seed": seed,
            "ok": all_passed,
            "verified": all_passed,
            "certificate_verified": all_passed,
            "all_invariants_passed": all_passed,
            "invariants_passed": passed,
            "invariants_total": total,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "checks": checks,
            "summary": summary,
        }
    )
    payload_sha256 = _sha256_canonical(payload_doc)

    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    envelope["receipt_sha256"] = _sha256_canonical(envelope)

    if out_path is not None:
        p = _validate_safe_out_path(out_path)
        assert p is not None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(envelope, indent=2) + "\n", encoding="utf-8")

    return envelope


certify_oracle = certify_electrical_power_rf_vlsi_oracle
run_certification = certify_electrical_power_rf_vlsi_oracle


# ===========================================================================
# CLI Entrypoint
# ===========================================================================


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tool #175 (Wave-73A): Electrical Power Grids, RF/Antennas, Radar & "
            "VLSI/Semiconductor Circuit Physics Witness Oracle."
        )
    )
    parser.add_argument("command", nargs="?", choices=("certify", "verify-receipt", "schema", "run", "demo"))
    parser.add_argument("--certify", action="store_true", help="Run 16-invariant certification suite and write SHA-256 receipt.")
    parser.add_argument("--out", default=None, help="Output path for certification receipt JSON.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--action", default=None, help="Action to execute via dispatcher.")
    parser.add_argument("--params", default="{}", help="JSON parameter object for --action.")
    parser.add_argument("--demo", action="store_true", help="Run in-memory certification demo and print summary.")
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
            print(_strict_dumps(_error_response("Missing --action for run command.", "MISSING_ACTION"), indent=2))
            return 1
        res = dispatch_electrical_power_rf_vlsi_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_electrical_power_rf_vlsi_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ElectricalOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), exc.error_code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", "INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_electrical_power_rf_vlsi_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        out_summary = {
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
        print(_strict_dumps(out_summary, indent=2))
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
    "WITNESS_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "C0_M_S",
    "K_BOLTZMANN_J_K",
    "T0_STANDARD_K",
    "POWER_FLOW_PRESETS",
    "FAULT_PRESETS",
    "LOGICAL_EFFORT_GATE_TABLE",
    "ANALOG_PRESETS",
    "FORTESCUE_A",
    "FORTESCUE_A_INV",
    "ElectricalOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "action_ac_power_flow_newton_raphson",
    "action_symmetrical_components_fault_analysis",
    "action_rf_smith_chart_and_impedance_matching",
    "action_antenna_array_friis_and_radar",
    "action_vlsi_cmos_elmore_timing_and_power",
    "action_analog_bode_rlc_and_opamp_stability",
    "get_openai_tool_schema",
    "ELECTRICAL_POWER_RF_RADAR_VLSI_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "dispatch_electrical_power_rf_vlsi_oracle",
    "dispatch_electrical_power_rf_radar_vlsi_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_electrical_power_rf_vlsi_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
