#!/usr/bin/env python3
"""Tool #22: Deterministic Circuit SPICE MNA, State-Space LQR Control & Power/Thermal Hardware Oracle.

100% deterministic, zero-fabrication Electrical Engineering, SPICE, Optimal Control,
and Power/Thermal Hardware verification engine built purely on Python stdlib + NumPy
(ZERO SciPy dependency, ZERO eval/exec/compile/__import__, strict resource/iteration caps,
guaranteed finite JSON-serializable responses without NaN/Inf).

Modes:
  1. `mna_dc_ac_spice`:
     - Pure-NumPy Modified Nodal Analysis (MNA) netlist solver supporting:
       * Resistors (`R`), Capacitors (`C`), Inductors (`L`)
       * Independent voltage (`V`) and current (`I`) sources (DC + AC phasor)
       * Voltage-controlled voltage sources (`VCVS` / `E`)
       * Voltage-controlled current sources (`VCCS` / `G`)
       * Ideal operational amplifiers (`OPAMP` / `O`) with optional finite open-loop gain
       * Shockley exponential diodes (`D`) solved via SPICE `pnjlim` damped Newton-Raphson
         with Armijo backtracking & homotopy continuation fallback
     - Exact DC operating point: node voltages, branch currents/voltages/powers,
       independently verified KCL max residual (`< 1e-10`), and exact Tellegen's theorem
       total power conservation (`sum(V_k * I_k) == 0`).
     - Exact complex AC small-signal phasor frequency sweep around the DC operating point:
       `H(jw)` magnitude (linear & dB), wrapped & unwrapped phase (deg), exact `-3 dB`
       (half-power, `-3.0103 dB`) cutoff frequencies via Brent/bisection root finding on the
       exact MNA solver, exact resonant peak `f0` via golden-section search, and exact Q-factor.

  2. `state_space_lqr_control`:
     - `lqr` / `dare` / `care`: Pure-NumPy discrete & continuous LQR optimal control solvers
       (Structure-Preserving Doubling Algorithm [SDA] for DARE; exact Bilinear Cayley-to-DARE
       SDA + Kleinman-Newton Lyapunov polish for CARE — zero SciPy!), returning optimal gain
       matrix `K`, symmetric positive-(semi)definite Riccati matrix `P`, exact Riccati residual
       (`< 1e-10`), PBH stabilizability & controllability rank, and closed-loop eigenvalues &
       stability certificate.
     - `bode_and_step` / `siso_bode`: SISO transfer-function (`num, den`) Bode & stability-margin
       analyzer with exact polynomial-root gain/phase crossover solver (`np.roots` in `u = w^2`
       + Newton polish), exact Gain Margin (dB), exact Phase Margin (deg), exact closed-loop
       pole stability certificate, and 4th-order Runge-Kutta (RK4) closed-loop unit-step response
       metrics (10-90% rise time, peak time, % overshoot, 2% settling time, steady-state error).

  3. `power_electronics_thermal`:
     - `buck_boost`: Synchronous Buck & Boost DC-DC converter sizing: exact duty cycle `D`,
       inductor ripple `dI_L`, CCM/DCM boundary inductance `L_crit`, conduction mode (`CCM`/`BCM`/`DCM`),
       output capacitor + ESR voltage ripple `dV_out`, MOSFET conduction + switching + parasitic
       losses, and efficiency `eta`.
     - `ipc2221_trace`: Exact IPC-2221A external/internal PCB trace width, ampacity,
       temperature-adjusted copper resistance, voltage drop, and trace Joule power loss.
     - `workstation_power_thermal`: Multi-GPU Workstation Power & Thermal Budgeter
       (PSU efficiency, 120V vs 240V AC line voltage, power factor, CPU/RAM/NVMe/fans/GPU power
       caps, `R_theta_JC` / `R_theta_CS` / `R_theta_SA` thermal resistance network, ambient `T_a`):
       exact wall AC power (W & VA), wall AC current (A), NEC 80% continuous 15A/20A circuit
       breaker margins, per-GPU junction/case/sink temperatures `T_j`, 120V vs 240V comparison,
       and PASS/WARN/FAIL headroom verdicts.
"""
from __future__ import annotations

import json
import math
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Strict Physical Constants (CODATA 2022) & Resource / Safety Caps
# ---------------------------------------------------------------------------
_K_BOLTZMANN = 1.380649e-23        # J/K (exact)
_Q_ELECTRON = 1.602176634e-19      # C (exact)
_DEFAULT_TEMP_K = 300.0
_DEFAULT_VT = (_K_BOLTZMANN * _DEFAULT_TEMP_K) / _Q_ELECTRON  # ~0.025851991 V

# IACS annealed copper resistivity at 20 C & temperature coefficient
_COPPER_RHO_20C = 1.7241e-8        # Ohm*m
_COPPER_ALPHA_20C = 0.00393        # 1/C
_MIL_PER_OZ_COPPER = 1.37          # IPC-2221 nominal 1 oz/ft^2 copper thickness in mils
_MM_PER_MIL = 0.0254
_M_PER_MIL = 2.54e-5

# Strict resource caps
_MAX_NODES = 256
_MAX_COMPONENTS = 1_024
_MAX_NEWTON_ITERS = 200
_MAX_AC_POINTS = 2_001
_MAX_STATE_DIM = 48
_MAX_INPUT_DIM = 24
_MAX_SDA_ITERS = 80
_MAX_KLEINMAN_ITERS = 25
_MAX_POLY_DEGREE = 32
_MAX_BODE_POINTS = 2_001
_MAX_RK4_STEPS = 50_000
_MAX_GPUS = 64


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
CIRCUIT_CONTROL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "circuit_spice_control_oracle",
        "description": (
            "100% deterministic, zero-fabrication Electrical Engineering, SPICE MNA, State-Space LQR "
            "Optimal Control & Power/Thermal Hardware Oracle (pure stdlib + NumPy, zero SciPy). Modes: "
            "`mna_dc_ac_spice` (Modified Nodal Analysis DC operating point & complex AC small-signal "
            "frequency sweep for R/C/L/V/I/VCVS/VCCS/OPAMP/Shockley-diode netlists with damped "
            "Newton-Raphson, exact KCL residual <1e-10, Tellegen power conservation, exact -3 dB "
            "cutoff frequency, resonant peak f0 & Q-factor), "
            "`state_space_lqr_control` (op: `lqr`/`dare`/`care` pure-NumPy Structure-Preserving "
            "Doubling & Cayley-to-DARE + Kleinman-Newton optimal LQR solver with exact Riccati "
            "residual <1e-10 & closed-loop stability certificate; op: `bode_and_step` SISO transfer "
            "function exact polynomial-root Gain/Phase Margin & crossover frequencies + RK4 closed-loop "
            "unit-step rise time, overshoot %, 2% settling time & steady-state error), "
            "`power_electronics_thermal` (op: `buck_boost` synchronous Buck/Boost duty cycle, dI_L, "
            "L_crit CCM/DCM check, dV_out, MOSFET conduction/switching losses & efficiency; "
            "op: `ipc2221_trace` IPC-2221 external/internal PCB trace width, ampacity & voltage drop; "
            "op: `workstation_power_thermal` multi-GPU workstation wall AC W/Amps, 120V vs 240V "
            "15A/20A NEC 80% breaker headroom, per-GPU junction temperature T_j & PASS/WARN/FAIL verdict)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "mna_dc_ac_spice",
                        "state_space_lqr_control",
                        "power_electronics_thermal",
                    ],
                    "description": "Verification engine mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "mna_dc_ac_spice -> {components, analysis ('dc'|'ac'|'dc_ac'), ac_sweep, "
                        "output_node, output_ref_node, output_diff, input_source, input_node, "
                        "probe_frequencies_hz, temp_k}; "
                        "state_space_lqr_control -> {op ('lqr'|'dare'|'care'|'bode_and_step'), "
                        "domain ('continuous'|'discrete'), A, B, Q, R, N, num, den, feedback_gain, "
                        "w_min, w_max, num_points, step_t_end, step_dt}; "
                        "power_electronics_thermal -> {op ('buck_boost'|'ipc2221_trace'|'workstation_power_thermal'), ...}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Strict Input Validation & Finite JSON Sanitization Helpers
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
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s:
            return int(s, 10)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _as_1d_float_array(raw: Any, name: str, min_len: int = 1, max_len: int = 4096) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict, bool)):
        raise ValueError(f"Parameter '{name}' must be a 1D numeric sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"Parameter '{name}' must be numeric, not boolean array")
        arr = np.asarray(raw, dtype=float)
    else:
        lst = list(raw)
        if len(lst) > max_len:
            raise ValueError(f"Parameter '{name}' length {len(lst)} exceeds cap {max_len}")
        for item in lst:
            if isinstance(item, bool) or item is None:
                raise ValueError(f"Parameter '{name}' contains non-numeric element {item!r}")
        arr = np.asarray(lst, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Parameter '{name}' must be 1D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {arr.size}")
    if arr.size > max_len:
        raise ValueError(f"Parameter '{name}' length {arr.size} exceeds cap {max_len}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Parameter '{name}' contains non-finite (NaN/Inf) values")
    return arr


def _as_2d_float_array(
    raw: Any,
    name: str,
    max_rows: int = _MAX_STATE_DIM,
    max_cols: int = _MAX_STATE_DIM,
    allow_scalar: bool = False,
    allow_1d_as_col: bool = False,
) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict, bool)):
        raise ValueError(f"Parameter '{name}' must be a numeric matrix")
    if allow_scalar and isinstance(raw, (int, float, np.integer, np.floating)):
        v = _as_finite_float(raw, name)
        return np.array([[v]], dtype=float)
    if isinstance(raw, np.ndarray) and raw.dtype == np.bool_:
        raise ValueError(f"Parameter '{name}' must be numeric, not boolean")
    arr = np.asarray(raw, dtype=float)
    if allow_1d_as_col and arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif allow_scalar and arr.ndim == 1 and arr.size == 1:
        arr = arr.reshape(1, 1)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Parameter '{name}' must be a non-empty 2D numeric matrix, got shape {arr.shape}")
    if arr.shape[0] > max_rows or arr.shape[1] > max_cols:
        raise ValueError(f"Parameter '{name}' shape {arr.shape} exceeds cap ({max_rows}, {max_cols})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Parameter '{name}' contains non-finite (NaN/Inf) values")
    return arr


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Python structures into strict finite JSON-safe objects."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (complex, np.complexfloating)):
        re = float(obj.real)
        im = float(obj.imag)
        return {
            "real": re if math.isfinite(re) else None,
            "imag": im if math.isfinite(im) else None,
        }
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    return str(obj)


def _first_present(d: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


# ===========================================================================
# MODE 1: Pure-NumPy Modified Nodal Analysis (MNA) DC & AC SPICE Solver
# ===========================================================================
_GROUND_ALIASES = frozenset({"0", "gnd", "ground", "vss_gnd"})

_COMP_TYPE_MAP: dict[str, str] = {
    "r": "R",
    "res": "R",
    "resistor": "R",
    "c": "C",
    "cap": "C",
    "capacitor": "C",
    "l": "L",
    "ind": "L",
    "inductor": "L",
    "v": "V",
    "vsrc": "V",
    "vsource": "V",
    "vdc": "V",
    "vac": "V",
    "i": "I",
    "isrc": "I",
    "isource": "I",
    "idc": "I",
    "iac": "I",
    "vcvs": "VCVS",
    "e": "VCVS",
    "vccs": "VCCS",
    "g": "VCCS",
    "opamp": "OPAMP",
    "ideal_opamp": "OPAMP",
    "o": "OPAMP",
    "d": "D",
    "diode": "D",
    "shockley_diode": "D",
}

# Shockley safe exponential clamp threshold (only active far outside physical operating points)
_DIODE_EXP_CLAMP = 80.0


def _norm_node(raw: Any, field: str) -> str:
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Node field '{field}' must be a node name or integer")
    s = str(raw).strip()
    if not s:
        raise ValueError(f"Node field '{field}' cannot be empty")
    if s.lower() in _GROUND_ALIASES:
        return "0"
    return s


def _shockley_id_gd(vd: float, i_s: float, n_ideal: float, vt: float) -> tuple[float, float, bool]:
    """Exact Shockley diode current I_d and conductance dI_d/dV_d with C^1 overflow guard."""
    nvt = n_ideal * vt
    x = vd / nvt
    if x <= _DIODE_EXP_CLAMP:
        if x < -80.0:
            ex = 0.0
        else:
            ex = math.exp(x)
        i_d = i_s * (ex - 1.0)
        g_d = (i_s / nvt) * ex
        return i_d, g_d, False
    # C^1 linear continuation beyond x > 80 so intermediate NR steps never overflow
    ex_max = math.exp(_DIODE_EXP_CLAMP)
    g_max = (i_s / nvt) * ex_max
    i_max = i_s * (ex_max - 1.0)
    i_d = i_max + g_max * (vd - _DIODE_EXP_CLAMP * nvt)
    return i_d, g_max, True


def _pnjlim(v_new: float, v_old: float, nvt: float, v_crit: float) -> float:
    """SPICE Nagel (1975) pn-junction voltage step limiter."""
    if v_new > v_crit and abs(v_new - v_old) > 2.0 * nvt:
        if v_old > 0.0:
            arg = 1.0 + (v_new - v_old) / nvt
            if arg > 0.0:
                return v_old + nvt * math.log(arg)
            return v_crit
        return nvt * math.log(max(v_new / nvt, 1.0))
    return v_new


def _parse_mna_components(raw_components: Any, default_vt: float) -> list[dict[str, Any]]:
    if not isinstance(raw_components, list) or len(raw_components) == 0:
        raise ValueError("Parameter 'components' must be a non-empty list of component dicts")
    if len(raw_components) > _MAX_COMPONENTS:
        raise ValueError(f"Component count {len(raw_components)} exceeds cap {_MAX_COMPONENTS}")

    parsed: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    auto_idx: dict[str, int] = {}

    for idx, item in enumerate(raw_components):
        if not isinstance(item, dict):
            raise ValueError(f"Component at index {idx} must be a dict")
        raw_type = str(_first_present(item, ("type", "kind", "element"), "")).strip().lower()
        if raw_type not in _COMP_TYPE_MAP:
            raise ValueError(
                f"Component #{idx} has unsupported type '{raw_type}'; "
                "supported: R, C, L, V, I, VCVS, VCCS, OPAMP, D"
            )
        ctype = _COMP_TYPE_MAP[raw_type]
        raw_name = item.get("name")
        if raw_name is None or not str(raw_name).strip():
            auto_idx[ctype] = auto_idx.get(ctype, 0) + 1
            name = f"{ctype}{auto_idx[ctype]}"
        else:
            name = str(raw_name).strip()
        if name in seen_names:
            raise ValueError(f"Duplicate component name '{name}'")
        seen_names.add(name)

        if ctype == "R":
            n1 = _norm_node(_first_present(item, ("n1", "p", "node1", "from")), f"{name}.n1")
            n2 = _norm_node(_first_present(item, ("n2", "n", "node2", "to")), f"{name}.n2")
            val = _as_positive_float(_first_present(item, ("value", "R", "r", "ohms", "resistance")), f"{name}.value")
            parsed.append({"type": "R", "name": name, "n1": n1, "n2": n2, "value": val})

        elif ctype == "C":
            n1 = _norm_node(_first_present(item, ("n1", "p", "node1", "from")), f"{name}.n1")
            n2 = _norm_node(_first_present(item, ("n2", "n", "node2", "to")), f"{name}.n2")
            val = _as_nonneg_float(_first_present(item, ("value", "C", "c", "farads", "capacitance")), f"{name}.value")
            parsed.append({"type": "C", "name": name, "n1": n1, "n2": n2, "value": val})

        elif ctype == "L":
            n1 = _norm_node(_first_present(item, ("n1", "p", "node1", "from")), f"{name}.n1")
            n2 = _norm_node(_first_present(item, ("n2", "n", "node2", "to")), f"{name}.n2")
            val = _as_nonneg_float(_first_present(item, ("value", "L", "l", "henrys", "inductance")), f"{name}.value")
            parsed.append({"type": "L", "name": name, "n1": n1, "n2": n2, "value": val})

        elif ctype in ("V", "I"):
            n1 = _norm_node(_first_present(item, ("n1", "p", "n_plus", "pos", "node1", "from")), f"{name}.n1")
            n2 = _norm_node(_first_present(item, ("n2", "n", "n_minus", "neg", "node2", "to")), f"{name}.n2")
            dc_raw = _first_present(item, ("dc", "value", "V" if ctype == "V" else "I"), 0.0)
            dc_val = _as_finite_float(dc_raw, f"{name}.dc")
            ac_explicit = any(k in item and item[k] is not None for k in ("ac_mag", "ac", "ac_phase_deg"))
            ac_mag = _as_nonneg_float(_first_present(item, ("ac_mag", "ac"), 0.0), f"{name}.ac_mag")
            ac_phase_deg = _as_finite_float(_first_present(item, ("ac_phase_deg", "phase_deg"), 0.0), f"{name}.ac_phase_deg")
            parsed.append({
                "type": ctype,
                "name": name,
                "n1": n1,
                "n2": n2,
                "dc": dc_val,
                "ac_mag": ac_mag,
                "ac_phase_deg": ac_phase_deg,
                "ac_explicit": ac_explicit,
            })

        elif ctype in ("VCVS", "VCCS"):
            n1 = _norm_node(_first_present(item, ("n1", "out_p", "p", "node1")), f"{name}.n1")
            n2 = _norm_node(_first_present(item, ("n2", "out_n", "n", "node2")), f"{name}.n2")
            nc1 = _norm_node(_first_present(item, ("nc1", "ctrl_p", "in_p", "cp")), f"{name}.nc1")
            nc2 = _norm_node(_first_present(item, ("nc2", "ctrl_n", "in_n", "cn")), f"{name}.nc2")
            gain = _as_finite_float(
                _first_present(item, ("gain", "gm", "value", "A")),
                f"{name}.gain",
            )
            parsed.append({
                "type": ctype,
                "name": name,
                "n1": n1,
                "n2": n2,
                "nc1": nc1,
                "nc2": nc2,
                "gain": gain,
            })

        elif ctype == "OPAMP":
            in_p = _norm_node(_first_present(item, ("in_p", "np", "n_plus", "vp", "nc1")), f"{name}.in_p")
            in_n = _norm_node(_first_present(item, ("in_n", "nn", "n_minus", "vn", "nc2")), f"{name}.in_n")
            out = _norm_node(_first_present(item, ("out", "n_out", "vout", "n1")), f"{name}.out")
            ref_raw = _first_present(item, ("ref", "n_ref", "n2"), "0")
            ref = _norm_node(ref_raw, f"{name}.ref")
            aol_raw = _first_present(item, ("gain_ol", "A_ol", "open_loop_gain"), None)
            aol = _as_positive_float(aol_raw, f"{name}.gain_ol") if aol_raw is not None else None
            parsed.append({
                "type": "OPAMP",
                "name": name,
                "in_p": in_p,
                "in_n": in_n,
                "out": out,
                "ref": ref,
                "gain_ol": aol,
            })

        elif ctype == "D":
            n1 = _norm_node(_first_present(item, ("n1", "anode", "p", "na", "node1")), f"{name}.n1")
            n2 = _norm_node(_first_present(item, ("n2", "cathode", "n", "nc", "node2")), f"{name}.n2")
            i_s = _as_positive_float(_first_present(item, ("Is", "is", "I_s", "saturation_current"), 1e-12), f"{name}.Is")
            n_ideal = _as_positive_float(_first_present(item, ("n", "eta", "N", "ideality"), 1.0), f"{name}.n")
            vt_raw = _first_present(item, ("Vt", "vt", "V_t", "thermal_voltage"), None)
            if vt_raw is not None:
                vt = _as_positive_float(vt_raw, f"{name}.Vt")
            elif "temp_k" in item and item["temp_k"] is not None:
                tk = _as_positive_float(item["temp_k"], f"{name}.temp_k")
                vt = (_K_BOLTZMANN * tk) / _Q_ELECTRON
            else:
                vt = default_vt
            parsed.append({
                "type": "D",
                "name": name,
                "n1": n1,
                "n2": n2,
                "Is": i_s,
                "n_ideal": n_ideal,
                "Vt": vt,
            })

    return parsed


class _MNASystem:
    """Modified Nodal Analysis topology & matrix assembler (pure NumPy)."""

    def __init__(self, components: list[dict[str, Any]]) -> None:
        self.components = components
        all_nodes: set[str] = set()
        for c in components:
            ct = c["type"]
            if ct in ("R", "C", "L", "V", "I", "D"):
                all_nodes.add(c["n1"])
                all_nodes.add(c["n2"])
            elif ct in ("VCVS", "VCCS"):
                all_nodes.update((c["n1"], c["n2"], c["nc1"], c["nc2"]))
            elif ct == "OPAMP":
                all_nodes.update((c["in_p"], c["in_n"], c["out"], c["ref"]))

        if "0" not in all_nodes:
            raise ValueError("Circuit must contain a ground reference node ('0' or 'gnd')")

        non_ground = sorted(n for n in all_nodes if n != "0")
        if len(non_ground) == 0:
            raise ValueError("Circuit must contain at least one non-ground node")
        if len(non_ground) > _MAX_NODES:
            raise ValueError(f"Node count {len(non_ground)} exceeds cap {_MAX_NODES}")

        self.nodes: list[str] = non_ground
        self.node_idx: dict[str, int] = {name: i for i, name in enumerate(non_ground)}
        self.n_nodes = len(non_ground)

        # Extra branch-current unknowns: V, L, VCVS, OPAMP
        self.branch_comps: list[dict[str, Any]] = [
            c for c in components if c["type"] in ("V", "L", "VCVS", "OPAMP")
        ]
        self.branch_idx: dict[str, int] = {
            c["name"]: self.n_nodes + k for k, c in enumerate(self.branch_comps)
        }
        self.n_branch = len(self.branch_comps)
        self.dim = self.n_nodes + self.n_branch
        self.diodes: list[dict[str, Any]] = [c for c in components if c["type"] == "D"]

    def _idx(self, node: str) -> int:
        return -1 if node == "0" else self.node_idx[node]

    def build_dc_linear(self, source_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Assemble linear MNA matrix M_lin and RHS b_lin for DC operating point."""
        M = np.zeros((self.dim, self.dim), dtype=float)
        b = np.zeros(self.dim, dtype=float)

        for c in self.components:
            ct = c["type"]
            if ct == "R":
                g = 1.0 / c["value"]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, i1] += g
                if i2 >= 0:
                    M[i2, i2] += g
                if i1 >= 0 and i2 >= 0:
                    M[i1, i2] -= g
                    M[i2, i1] -= g

            elif ct == "C":
                # Open circuit at DC
                pass

            elif ct == "L":
                # Ideal short at DC: V(n1) - V(n2) = 0, branch current i_L flows n1 -> n2
                k = self.branch_idx[c["name"]]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, k] += 1.0
                    M[k, i1] += 1.0
                if i2 >= 0:
                    M[i2, k] -= 1.0
                    M[k, i2] -= 1.0

            elif ct == "V":
                # V(n1) - V(n2) = dc, branch current i_V flows n1 -> n2 inside source
                k = self.branch_idx[c["name"]]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, k] += 1.0
                    M[k, i1] += 1.0
                if i2 >= 0:
                    M[i2, k] -= 1.0
                    M[k, i2] -= 1.0
                b[k] += source_scale * c["dc"]

            elif ct == "I":
                # SPICE convention: current I leaves n1 into source and exits into n2
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                val = source_scale * c["dc"]
                if i1 >= 0:
                    b[i1] -= val
                if i2 >= 0:
                    b[i2] += val

            elif ct == "VCVS":
                # V(n1) - V(n2) - gain * (V(nc1) - V(nc2)) = 0
                k = self.branch_idx[c["name"]]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                ic1, ic2 = self._idx(c["nc1"]), self._idx(c["nc2"])
                gain = c["gain"]
                if i1 >= 0:
                    M[i1, k] += 1.0
                    M[k, i1] += 1.0
                if i2 >= 0:
                    M[i2, k] -= 1.0
                    M[k, i2] -= 1.0
                if ic1 >= 0:
                    M[k, ic1] -= gain
                if ic2 >= 0:
                    M[k, ic2] += gain

            elif ct == "VCCS":
                # Current gm*(V(nc1) - V(nc2)) flows from n1 into element and out to n2
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                ic1, ic2 = self._idx(c["nc1"]), self._idx(c["nc2"])
                gm = c["gain"]
                if i1 >= 0 and ic1 >= 0:
                    M[i1, ic1] += gm
                if i1 >= 0 and ic2 >= 0:
                    M[i1, ic2] -= gm
                if i2 >= 0 and ic1 >= 0:
                    M[i2, ic1] -= gm
                if i2 >= 0 and ic2 >= 0:
                    M[i2, ic2] += gm

            elif ct == "OPAMP":
                # Output current i_op flows from out into op-amp (and exits at ref)
                k = self.branch_idx[c["name"]]
                io, ir = self._idx(c["out"]), self._idx(c["ref"])
                ip, in_ = self._idx(c["in_p"]), self._idx(c["in_n"])
                if io >= 0:
                    M[io, k] += 1.0
                if ir >= 0:
                    M[ir, k] -= 1.0
                aol = c["gain_ol"]
                if aol is None:
                    # Ideal nullor virtual short: V(in_p) - V(in_n) = 0
                    if ip >= 0:
                        M[k, ip] += 1.0
                    if in_ >= 0:
                        M[k, in_] -= 1.0
                else:
                    # Finite open-loop gain: (V(out) - V(ref)) - A_ol*(V(in_p) - V(in_n)) = 0
                    if io >= 0:
                        M[k, io] += 1.0
                    if ir >= 0:
                        M[k, ir] -= 1.0
                    if ip >= 0:
                        M[k, ip] -= aol
                    if in_ >= 0:
                        M[k, in_] += aol

        return M, b

    def _dc_residual_and_jacobian(
        self,
        x: np.ndarray,
        M_lin: np.ndarray,
        b_lin: np.ndarray,
        gmin: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        F = M_lin @ x - b_lin
        J = M_lin.copy()
        clamped_any = False

        for d in self.diodes:
            i1, i2 = self._idx(d["n1"]), self._idx(d["n2"])
            v1 = float(x[i1]) if i1 >= 0 else 0.0
            v2 = float(x[i2]) if i2 >= 0 else 0.0
            vd = v1 - v2
            i_d, g_d, clamped = _shockley_id_gd(vd, d["Is"], d["n_ideal"], d["Vt"])
            clamped_any = clamped_any or clamped
            if gmin > 0.0:
                i_d += gmin * vd
                g_d += gmin
            if i1 >= 0:
                F[i1] += i_d
                J[i1, i1] += g_d
            if i2 >= 0:
                F[i2] -= i_d
                J[i2, i2] += g_d
            if i1 >= 0 and i2 >= 0:
                J[i1, i2] -= g_d
                J[i2, i1] -= g_d

        if gmin > 0.0:
            for i in range(self.n_nodes):
                F[i] += gmin * x[i]
                J[i, i] += gmin

        return F, J, clamped_any

    def _newton_solve(
        self,
        M_lin: np.ndarray,
        b_lin: np.ndarray,
        x0: np.ndarray,
        gmin: float = 0.0,
        max_iters: int = _MAX_NEWTON_ITERS,
        tol: float = 1e-13,
    ) -> tuple[np.ndarray, bool, int, float]:
        x = x0.copy()
        # Precompute SPICE critical voltages per diode
        v_crits: list[float] = []
        for d in self.diodes:
            nvt = d["n_ideal"] * d["Vt"]
            v_crits.append(nvt * math.log(max(nvt / (math.sqrt(2.0) * d["Is"]), 1.0)))

        for it in range(1, max_iters + 1):
            F, J, clamped = self._dc_residual_and_jacobian(x, M_lin, b_lin, gmin=gmin)
            res_inf = float(np.max(np.abs(F)))
            if res_inf <= tol and not clamped:
                return x, True, it - 1, res_inf

            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Tiny diagonal regularization on node equations only for intermediate step
                J_reg = J.copy()
                for i in range(self.n_nodes):
                    J_reg[i, i] += 1e-12
                try:
                    dx = np.linalg.solve(J_reg, -F)
                except np.linalg.LinAlgError:
                    return x, False, it, res_inf

            if not np.all(np.isfinite(dx)):
                return x, False, it, res_inf

            # SPICE pnjlim global damping factor across all diodes
            alpha = 1.0
            for d, v_crit in zip(self.diodes, v_crits):
                i1, i2 = self._idx(d["n1"]), self._idx(d["n2"])
                v_old = (float(x[i1]) if i1 >= 0 else 0.0) - (float(x[i2]) if i2 >= 0 else 0.0)
                dv = (float(dx[i1]) if i1 >= 0 else 0.0) - (float(dx[i2]) if i2 >= 0 else 0.0)
                v_new = v_old + dv
                nvt = d["n_ideal"] * d["Vt"]
                if abs(dv) > 1e-15:
                    v_lim = _pnjlim(v_new, v_old, nvt, v_crit)
                    if v_lim != v_new:
                        ratio = (v_lim - v_old) / dv
                        if 0.0 < ratio < alpha:
                            alpha = max(ratio, 1e-4)

            # Backtracking line search to guarantee residual decrease or bounded step
            best_x = x + alpha * dx
            F_try, _, clamped_try = self._dc_residual_and_jacobian(best_x, M_lin, b_lin, gmin=gmin)
            best_res = float(np.max(np.abs(F_try)))
            if best_res > res_inf and res_inf > tol:
                step = alpha
                for _ in range(12):
                    step *= 0.5
                    cand_x = x + step * dx
                    F_c, _, clamped_c = self._dc_residual_and_jacobian(cand_x, M_lin, b_lin, gmin=gmin)
                    res_c = float(np.max(np.abs(F_c)))
                    if res_c < best_res:
                        best_res = res_c
                        best_x = cand_x
                        clamped_try = clamped_c
                    if res_c < res_inf * (1.0 - 1e-4 * step):
                        break

            step_norm = float(np.max(np.abs(best_x - x)))
            x = best_x
            if best_res <= tol and not clamped_try:
                return x, True, it, best_res
            if step_norm <= 1e-14 and best_res <= 1e-11 and not clamped_try:
                return x, True, it, best_res

        F_end, _, clamped_end = self._dc_residual_and_jacobian(x, M_lin, b_lin, gmin=gmin)
        res_end = float(np.max(np.abs(F_end)))
        return x, (res_end <= 1e-10 and not clamped_end), max_iters, res_end

    def solve_dc(self) -> dict[str, Any]:
        M_lin, b_lin = self.build_dc_linear(source_scale=1.0)
        newton_iters = 0
        used_homotopy = False

        if not self.diodes:
            try:
                x = np.linalg.solve(M_lin, b_lin)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Singular MNA matrix at DC (check for voltage-source/inductor loops or floating nodes)"
                ) from exc
            if not np.all(np.isfinite(x)):
                raise ValueError("DC MNA solve produced non-finite values")
            residual_inf = float(np.max(np.abs(M_lin @ x - b_lin)))
            converged = residual_inf < 1e-10
        else:
            x0 = np.zeros(self.dim, dtype=float)
            x, converged, newton_iters, residual_inf = self._newton_solve(M_lin, b_lin, x0, gmin=0.0)
            if not converged:
                # Fallback 1: gmin homotopy down to gmin = 0
                used_homotopy = True
                x_h = np.zeros(self.dim, dtype=float)
                total_iters = newton_iters
                for g_step in (1e-6, 1e-9, 1e-12, 0.0):
                    x_h, ok_h, it_h, res_h = self._newton_solve(M_lin, b_lin, x_h, gmin=g_step)
                    total_iters += it_h
                    if not ok_h and g_step == 0.0:
                        break
                if ok_h:
                    x, converged, newton_iters, residual_inf = x_h, True, total_iters, res_h
                else:
                    # Fallback 2: source-stepping continuation
                    x_s = np.zeros(self.dim, dtype=float)
                    for scale in (0.05, 0.15, 0.35, 0.65, 0.85, 1.0):
                        M_s, b_s = self.build_dc_linear(source_scale=scale)
                        x_s, ok_s, it_s, res_s = self._newton_solve(M_s, b_s, x_s, gmin=1e-12 if scale < 1.0 else 0.0)
                        total_iters += it_s
                    if ok_s:
                        x, converged, newton_iters, residual_inf = x_s, True, total_iters, res_s

            if not converged:
                raise ValueError(
                    f"Nonlinear Shockley diode DC operating point failed to converge "
                    f"(max residual {residual_inf:.3e} after {newton_iters} iterations)"
                )

        # Extract node voltages
        node_voltages: dict[str, float] = {"0": 0.0}
        for name, i in self.node_idx.items():
            node_voltages[name] = float(x[i])

        # Compute exact branch voltages, branch currents (passive sign convention: n1 -> n2), and powers
        branch_voltages: dict[str, float] = {}
        branch_currents: dict[str, float] = {}
        branch_powers_w: dict[str, float] = {}
        diode_operating_points: dict[str, dict[str, float]] = {}

        # Independently accumulate KCL at every non-ground node
        kcl_sum: dict[str, float] = {n: 0.0 for n in self.nodes}

        for c in self.components:
            ct = c["type"]
            name = c["name"]
            if ct == "OPAMP":
                n_out, n_ref = c["out"], c["ref"]
                v_branch = node_voltages[n_out] - node_voltages[n_ref]
                i_branch = float(x[self.branch_idx[name]])
                p_branch = v_branch * i_branch
                branch_voltages[name] = v_branch
                branch_currents[name] = i_branch
                branch_powers_w[name] = p_branch
                if n_out != "0":
                    kcl_sum[n_out] += i_branch
                if n_ref != "0":
                    kcl_sum[n_ref] -= i_branch
                continue

            n1, n2 = c["n1"], c["n2"]
            v_branch = node_voltages[n1] - node_voltages[n2]
            if ct == "R":
                i_branch = v_branch / c["value"]
            elif ct == "C":
                i_branch = 0.0
            elif ct in ("L", "V", "VCVS"):
                i_branch = float(x[self.branch_idx[name]])
            elif ct == "I":
                i_branch = float(c["dc"])
            elif ct == "VCCS":
                v_ctrl = node_voltages[c["nc1"]] - node_voltages[c["nc2"]]
                i_branch = float(c["gain"]) * v_ctrl
            elif ct == "D":
                i_branch, g_d, _ = _shockley_id_gd(v_branch, c["Is"], c["n_ideal"], c["Vt"])
                diode_operating_points[name] = {
                    "vd_v": v_branch,
                    "id_a": i_branch,
                    "gd_s": g_d,
                    "rd_ohm": (1.0 / g_d) if g_d > 1e-30 else None,
                }
            else:
                raise ValueError(f"Unexpected component type {ct}")

            p_branch = v_branch * i_branch
            branch_voltages[name] = v_branch
            branch_currents[name] = i_branch
            branch_powers_w[name] = p_branch
            if n1 != "0":
                kcl_sum[n1] += i_branch
            if n2 != "0":
                kcl_sum[n2] -= i_branch

        kcl_max_residual = max((abs(v) for v in kcl_sum.values()), default=0.0)
        total_absorbed_w = sum(p for p in branch_powers_w.values() if p > 0.0)
        total_supplied_w = sum(-p for p in branch_powers_w.values() if p < 0.0)
        tellegen_sum_w = sum(branch_powers_w.values())
        tellegen_residual_w = abs(tellegen_sum_w)
        power_scale = max(1.0, total_absorbed_w, total_supplied_w)

        return {
            "converged": True,
            "nonlinear": len(self.diodes) > 0,
            "newton_iterations": newton_iters,
            "used_homotopy": used_homotopy,
            "mna_residual_max": residual_inf,
            "node_voltages": node_voltages,
            "branch_voltages": branch_voltages,
            "branch_currents": branch_currents,
            "branch_powers_w": branch_powers_w,
            "diode_operating_points": diode_operating_points,
            "kcl_residuals": kcl_sum,
            "kcl_max_residual": kcl_max_residual,
            "kcl_verified": kcl_max_residual < 1e-10,
            "total_power_absorbed_w": total_absorbed_w,
            "total_power_supplied_w": total_supplied_w,
            "tellegen_power_sum_w": tellegen_sum_w,
            "tellegen_residual_w": tellegen_residual_w,
            "tellegen_verified": tellegen_residual_w < 1e-10 * power_scale,
        }

    def solve_ac_at_frequency(
        self,
        freq_hz: float,
        diode_gd: dict[str, float],
        ac_phasors: dict[str, complex],
    ) -> np.ndarray:
        """Assemble and solve exact complex small-signal MNA at frequency f (Hz)."""
        omega = 2.0 * math.pi * freq_hz
        M = np.zeros((self.dim, self.dim), dtype=np.complex128)
        b = np.zeros(self.dim, dtype=np.complex128)

        for c in self.components:
            ct = c["type"]
            name = c["name"]
            if ct == "R":
                g = 1.0 / c["value"]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, i1] += g
                if i2 >= 0:
                    M[i2, i2] += g
                if i1 >= 0 and i2 >= 0:
                    M[i1, i2] -= g
                    M[i2, i1] -= g

            elif ct == "C":
                y_c = 1j * omega * c["value"]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, i1] += y_c
                if i2 >= 0:
                    M[i2, i2] += y_c
                if i1 >= 0 and i2 >= 0:
                    M[i1, i2] -= y_c
                    M[i2, i1] -= y_c

            elif ct == "L":
                # V(n1) - V(n2) - j*w*L * i_L = 0
                k = self.branch_idx[name]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, k] += 1.0
                    M[k, i1] += 1.0
                if i2 >= 0:
                    M[i2, k] -= 1.0
                    M[k, i2] -= 1.0
                M[k, k] -= 1j * omega * c["value"]

            elif ct == "V":
                k = self.branch_idx[name]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, k] += 1.0
                    M[k, i1] += 1.0
                if i2 >= 0:
                    M[i2, k] -= 1.0
                    M[k, i2] -= 1.0
                b[k] += ac_phasors.get(name, 0.0j)

            elif ct == "I":
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                val = ac_phasors.get(name, 0.0j)
                if i1 >= 0:
                    b[i1] -= val
                if i2 >= 0:
                    b[i2] += val

            elif ct == "VCVS":
                k = self.branch_idx[name]
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                ic1, ic2 = self._idx(c["nc1"]), self._idx(c["nc2"])
                gain = c["gain"]
                if i1 >= 0:
                    M[i1, k] += 1.0
                    M[k, i1] += 1.0
                if i2 >= 0:
                    M[i2, k] -= 1.0
                    M[k, i2] -= 1.0
                if ic1 >= 0:
                    M[k, ic1] -= gain
                if ic2 >= 0:
                    M[k, ic2] += gain

            elif ct == "VCCS":
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                ic1, ic2 = self._idx(c["nc1"]), self._idx(c["nc2"])
                gm = c["gain"]
                if i1 >= 0 and ic1 >= 0:
                    M[i1, ic1] += gm
                if i1 >= 0 and ic2 >= 0:
                    M[i1, ic2] -= gm
                if i2 >= 0 and ic1 >= 0:
                    M[i2, ic1] -= gm
                if i2 >= 0 and ic2 >= 0:
                    M[i2, ic2] += gm

            elif ct == "OPAMP":
                k = self.branch_idx[name]
                io, ir = self._idx(c["out"]), self._idx(c["ref"])
                ip, in_ = self._idx(c["in_p"]), self._idx(c["in_n"])
                if io >= 0:
                    M[io, k] += 1.0
                if ir >= 0:
                    M[ir, k] -= 1.0
                aol = c["gain_ol"]
                if aol is None:
                    if ip >= 0:
                        M[k, ip] += 1.0
                    if in_ >= 0:
                        M[k, in_] -= 1.0
                else:
                    if io >= 0:
                        M[k, io] += 1.0
                    if ir >= 0:
                        M[k, ir] -= 1.0
                    if ip >= 0:
                        M[k, ip] -= aol
                    if in_ >= 0:
                        M[k, in_] += aol

            elif ct == "D":
                # Small-signal incremental conductance g_d at DC operating point
                g_d = diode_gd.get(name, 0.0)
                i1, i2 = self._idx(c["n1"]), self._idx(c["n2"])
                if i1 >= 0:
                    M[i1, i1] += g_d
                if i2 >= 0:
                    M[i2, i2] += g_d
                if i1 >= 0 and i2 >= 0:
                    M[i1, i2] -= g_d
                    M[i2, i1] -= g_d

        try:
            x = np.linalg.solve(M, b)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular complex MNA matrix at f={freq_hz:g} Hz") from exc
        return x


def _bisect_log_freq(
    fn: Callable[[float], float],
    f_lo: float,
    f_hi: float,
    tol_rel: float = 1e-12,
    max_iters: int = 100,
) -> float:
    """High-precision bisection in log-frequency space for exact cutoff root."""
    a = math.log(f_lo)
    b = math.log(f_hi)
    fa = fn(f_lo)
    fb = fn(f_hi)
    if fa == 0.0:
        return f_lo
    if fb == 0.0:
        return f_hi
    for _ in range(max_iters):
        mid = 0.5 * (a + b)
        f_mid = math.exp(mid)
        fm = fn(f_mid)
        if abs(b - a) <= tol_rel or fm == 0.0:
            return f_mid
        if (fa > 0.0 and fm > 0.0) or (fa < 0.0 and fm < 0.0):
            a, fa = mid, fm
        else:
            b, fb = mid, fm
    return math.exp(0.5 * (a + b))


def _golden_section_max_log_freq(
    fn: Callable[[float], float],
    f_lo: float,
    f_hi: float,
    tol_rel: float = 1e-12,
    max_iters: int = 120,
) -> tuple[float, float]:
    """Golden-section maximization in log-frequency space for exact resonant peak f0."""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
    a = math.log(f_lo)
    b = math.log(f_hi)
    h = b - a
    c = a + inv_phi2 * h
    d = a + inv_phi * h
    fc = fn(math.exp(c))
    fd = fn(math.exp(d))
    for _ in range(max_iters):
        if abs(b - a) <= tol_rel:
            break
        if fc > fd:
            b = d
            d = c
            fd = fc
            h = inv_phi * h
            c = a + inv_phi2 * h
            fc = fn(math.exp(c))
        else:
            a = c
            c = d
            fc = fd
            h = inv_phi * h
            d = a + inv_phi * h
            fd = fn(math.exp(d))
    best_log = 0.5 * (a + b)
    best_f = math.exp(best_log)
    return best_f, fn(best_f)


def _mag_to_db(mag: float) -> float:
    return 20.0 * math.log10(max(mag, 1e-300))


def _run_ac_analysis(
    mna: _MNASystem,
    params: dict[str, Any],
    dc_result: dict[str, Any] | None,
) -> dict[str, Any]:
    ac_cfg = params.get("ac_sweep") if isinstance(params.get("ac_sweep"), dict) else {}
    diode_gd: dict[str, float] = {}
    if dc_result is not None:
        for d_name, dop in dc_result.get("diode_operating_points", {}).items():
            diode_gd[d_name] = float(dop["gd_s"])

    # Determine AC excitations
    indep_sources = [c for c in mna.components if c["type"] in ("V", "I")]
    if not indep_sources:
        raise ValueError("AC sweep requires at least one independent V or I source")

    ac_phasors: dict[str, complex] = {}
    any_nonzero = False
    for s in indep_sources:
        mag = float(s["ac_mag"])
        if mag > 0.0:
            any_nonzero = True
        phase_rad = math.radians(float(s["ac_phase_deg"]))
        ac_phasors[s["name"]] = mag * complex(math.cos(phase_rad), math.sin(phase_rad))

    input_source = _first_present(ac_cfg, ("input_source",), params.get("input_source"))
    if not any_nonzero:
        if input_source is not None:
            if input_source not in ac_phasors:
                raise ValueError(f"Unknown input_source '{input_source}'")
            ac_phasors[input_source] = 1.0 + 0.0j
        elif len(indep_sources) == 1:
            input_source = indep_sources[0]["name"]
            ac_phasors[input_source] = 1.0 + 0.0j
        else:
            raise ValueError(
                "AC analysis has multiple sources with ac_mag=0; set 'ac_mag' on at least one source "
                "or specify 'input_source'"
            )
    elif input_source is None:
        active = [name for name, ph in ac_phasors.items() if abs(ph) > 0.0]
        if len(active) == 1:
            input_source = active[0]

    # Output specification: output_diff=[n+, n-], output_node (+ optional output_ref_node), or output_branch
    output_diff = _first_present(ac_cfg, ("output_diff", "output_nodes"), _first_present(params, ("output_diff", "output_nodes")))
    output_branch = _first_present(ac_cfg, ("output_branch",), params.get("output_branch"))
    output_node = _first_present(ac_cfg, ("output_node",), params.get("output_node"))
    output_ref = _first_present(ac_cfg, ("output_ref_node",), params.get("output_ref_node", "0"))
    input_node = _first_present(ac_cfg, ("input_node",), params.get("input_node"))

    if output_diff is not None:
        if not isinstance(output_diff, (list, tuple)) or len(output_diff) != 2:
            raise ValueError("'output_diff' must be a 2-element list [n_pos, n_neg]")
        out_p = _norm_node(output_diff[0], "output_diff[0]")
        out_n = _norm_node(output_diff[1], "output_diff[1]")
        for nd in (out_p, out_n):
            if nd != "0" and nd not in mna.node_idx:
                raise ValueError(f"Unknown output node '{nd}'")
        out_spec = ("diff", out_p, out_n)
    elif output_branch is not None:
        bname = str(output_branch).strip()
        comp_by_name = {c["name"]: c for c in mna.components}
        if bname not in comp_by_name:
            raise ValueError(f"Unknown output_branch '{bname}'")
        out_spec = ("branch", bname, comp_by_name[bname])
    elif output_node is not None:
        out_p = _norm_node(output_node, "output_node")
        out_n = _norm_node(output_ref, "output_ref_node")
        for nd in (out_p, out_n):
            if nd != "0" and nd not in mna.node_idx:
                raise ValueError(f"Unknown output node '{nd}'")
        out_spec = ("diff", out_p, out_n)
    else:
        # Default to last non-ground node
        out_spec = ("diff", mna.nodes[-1], "0")

    in_node_norm: str | None = None
    if input_node is not None:
        in_node_norm = _norm_node(input_node, "input_node")
        if in_node_norm != "0" and in_node_norm not in mna.node_idx:
            raise ValueError(f"Unknown input_node '{in_node_norm}'")

    def _extract_H(freq_hz: float) -> complex:
        x = mna.solve_ac_at_frequency(freq_hz, diode_gd, ac_phasors)
        omega = 2.0 * math.pi * freq_hz

        def _v(nd: str) -> complex:
            return 0.0j if nd == "0" else complex(x[mna.node_idx[nd]])

        if out_spec[0] == "diff":
            y_val = _v(out_spec[1]) - _v(out_spec[2])
        else:
            bname, comp = out_spec[1], out_spec[2]
            ct = comp["type"]
            if ct in ("V", "L", "VCVS", "OPAMP"):
                y_val = complex(x[mna.branch_idx[bname]])
            elif ct == "R":
                y_val = (_v(comp["n1"]) - _v(comp["n2"])) / comp["value"]
            elif ct == "C":
                y_val = 1j * omega * comp["value"] * (_v(comp["n1"]) - _v(comp["n2"]))
            elif ct == "I":
                y_val = ac_phasors.get(bname, 0.0j)
            elif ct == "VCCS":
                y_val = comp["gain"] * (_v(comp["nc1"]) - _v(comp["nc2"]))
            elif ct == "D":
                y_val = diode_gd.get(bname, 0.0) * (_v(comp["n1"]) - _v(comp["n2"]))
            else:
                y_val = 0.0j

        if in_node_norm is not None:
            u_val = _v(in_node_norm)
        elif input_source is not None:
            u_val = ac_phasors[input_source]
        else:
            u_val = 1.0 + 0.0j

        if abs(u_val) < 1e-30:
            return 0.0j
        return y_val / u_val

    # Build frequency grid
    raw_freqs = _first_present(ac_cfg, ("frequencies_hz",), params.get("frequencies_hz"))
    if raw_freqs is not None:
        freqs = _as_1d_float_array(raw_freqs, "frequencies_hz", min_len=1, max_len=_MAX_AC_POINTS)
        if np.any(freqs <= 0.0):
            raise ValueError("All AC sweep frequencies must be > 0 Hz")
        freqs = np.sort(freqs)
    else:
        f_start = _as_positive_float(_first_present(ac_cfg, ("f_start_hz", "f_start"), params.get("f_start_hz", 1.0)), "f_start_hz")
        f_stop = _as_positive_float(_first_present(ac_cfg, ("f_stop_hz", "f_stop"), params.get("f_stop_hz", 1e6)), "f_stop_hz")
        if f_stop <= f_start:
            raise ValueError(f"f_stop_hz ({f_stop}) must be > f_start_hz ({f_start})")
        num_pts = _as_strict_int(_first_present(ac_cfg, ("num_points", "n_points"), params.get("num_points", 201)), "num_points")
        if num_pts < 2 or num_pts > _MAX_AC_POINTS:
            raise ValueError(f"num_points must be in [2, {_MAX_AC_POINTS}], got {num_pts}")
        freqs = np.geomspace(f_start, f_stop, num_pts)

    H_vals = np.array([_extract_H(float(f)) for f in freqs], dtype=np.complex128)
    mags = np.abs(H_vals)
    mags_db = np.array([_mag_to_db(float(m)) for m in mags], dtype=float)
    phases_rad = np.angle(H_vals)
    phases_deg = np.degrees(phases_rad)
    phases_unwrapped_deg = np.degrees(np.unwrap(phases_rad))

    # Optional probe frequencies
    raw_probes = _first_present(ac_cfg, ("probe_frequencies_hz",), params.get("probe_frequencies_hz"))
    probe_results: list[dict[str, float]] = []
    if raw_probes is not None:
        p_freqs = _as_1d_float_array(raw_probes, "probe_frequencies_hz", min_len=1, max_len=256)
        if np.any(p_freqs <= 0.0):
            raise ValueError("probe_frequencies_hz must be > 0 Hz")
        for pf in p_freqs:
            hp = _extract_H(float(pf))
            mp = abs(hp)
            probe_results.append({
                "frequency_hz": float(pf),
                "H_real": float(hp.real),
                "H_imag": float(hp.imag),
                "magnitude": float(mp),
                "magnitude_db": _mag_to_db(mp),
                "phase_deg": float(math.degrees(math.atan2(hp.imag, hp.real))),
            })

    # Exact resonant peak f0, exact -3 dB (1/sqrt(2)) cutoffs, and exact Q-factor
    peak_idx = int(np.argmax(mags))
    f_peak_hz: float | None = None
    peak_mag = float(mags[peak_idx])
    peak_phase_deg: float | None = None
    is_interior_peak = (len(freqs) >= 3) and (0 < peak_idx < len(freqs) - 1) and (
        mags[peak_idx] > mags[0] * (1.0 + 1e-9) and mags[peak_idx] > mags[-1] * (1.0 + 1e-9)
    )

    if is_interior_peak:
        f_peak_hz, peak_mag = _golden_section_max_log_freq(
            lambda f: abs(_extract_H(f)),
            float(freqs[peak_idx - 1]),
            float(freqs[peak_idx + 1]),
        )
        hp0 = _extract_H(f_peak_hz)
        peak_phase_deg = float(math.degrees(math.atan2(hp0.imag, hp0.real)))
        ref_mag = peak_mag
        ref_type = "resonant_peak"
    elif len(freqs) >= 2 and peak_idx == 0:
        # Low-pass or DC-dominant: attempt exact omega=0 small-signal reference gain
        ref_mag = peak_mag
        ref_type = "low_frequency_passband"
        try:
            h_dc = _extract_H(0.0)
            if abs(h_dc) >= peak_mag * (1.0 - 1e-12):
                ref_mag = float(abs(h_dc))
                ref_type = "dc_passband"
        except ValueError:
            pass
    elif len(freqs) >= 2 and peak_idx == len(freqs) - 1:
        # High-pass: check if asymptotic flat passband exists
        ref_mag = peak_mag
        ref_type = "high_frequency_passband"
        try:
            f_hi_check = float(freqs[-1]) * 1e4
            h_hi = _extract_H(f_hi_check)
            h_hi2 = _extract_H(f_hi_check * 10.0)
            if abs(h_hi) > 0.0 and abs(abs(h_hi2) - abs(h_hi)) / abs(h_hi) < 1e-4:
                ref_mag = float(abs(h_hi2))
                ref_type = "asymptotic_high_passband"
        except ValueError:
            pass
    else:
        ref_mag = peak_mag
        ref_type = "max_in_sweep"

    # Find ALL exact half-power (-3.0103 dB) crossings: |H(f)| == ref_mag / sqrt(2)
    # If an interior peak was refined, include f_peak_hz in the search grid so high-Q peaks
    # narrower than the coarse sweep step still bracket both -3 dB crossings cleanly.
    target_mag = ref_mag / math.sqrt(2.0)
    cutoffs: list[dict[str, float]] = []
    if ref_mag > 1e-30 and len(freqs) >= 2:
        if f_peak_hz is not None:
            ins_idx = int(np.searchsorted(freqs, f_peak_hz))
            if ins_idx < len(freqs) and abs(float(freqs[ins_idx]) - f_peak_hz) <= 1e-12 * f_peak_hz:
                s_freqs = freqs
                s_mags = mags
            else:
                s_freqs = np.insert(freqs, ins_idx, f_peak_hz)
                s_mags = np.insert(mags, ins_idx, peak_mag)
        else:
            s_freqs = freqs
            s_mags = mags

        diff = s_mags - target_mag
        for i in range(len(s_freqs) - 1):
            d0, d1 = float(diff[i]), float(diff[i + 1])
            if d0 == 0.0:
                fc = float(s_freqs[i])
            elif (d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0):
                fc = _bisect_log_freq(
                    lambda f: abs(_extract_H(f)) - target_mag,
                    float(s_freqs[i]),
                    float(s_freqs[i + 1]),
                )
            else:
                continue
            hc = _extract_H(fc)
            mc = abs(hc)
            cutoffs.append({
                "frequency_hz": float(fc),
                "magnitude": float(mc),
                "magnitude_db": _mag_to_db(mc),
                "relative_db": _mag_to_db(mc / ref_mag),
                "phase_deg": float(math.degrees(math.atan2(hc.imag, hc.real))),
            })

    f_cutoff_3db_hz: float | None = None
    f_low_3db_hz: float | None = None
    f_high_3db_hz: float | None = None
    bandwidth_3db_hz: float | None = None
    q_factor: float | None = None

    if len(cutoffs) == 1:
        f_cutoff_3db_hz = cutoffs[0]["frequency_hz"]
    elif len(cutoffs) >= 2 and f_peak_hz is not None:
        lowers = [c["frequency_hz"] for c in cutoffs if c["frequency_hz"] < f_peak_hz]
        uppers = [c["frequency_hz"] for c in cutoffs if c["frequency_hz"] > f_peak_hz]
        if lowers and uppers:
            f_low_3db_hz = max(lowers)
            f_high_3db_hz = min(uppers)
            bandwidth_3db_hz = f_high_3db_hz - f_low_3db_hz
            if bandwidth_3db_hz > 0.0:
                q_factor = f_peak_hz / bandwidth_3db_hz
        f_cutoff_3db_hz = f_high_3db_hz if f_high_3db_hz is not None else cutoffs[0]["frequency_hz"]
    elif len(cutoffs) >= 2:
        f_low_3db_hz = cutoffs[0]["frequency_hz"]
        f_high_3db_hz = cutoffs[-1]["frequency_hz"]
        bandwidth_3db_hz = f_high_3db_hz - f_low_3db_hz
        f_cutoff_3db_hz = f_low_3db_hz

    return_points = bool(_first_present(ac_cfg, ("return_sweep_points",), params.get("return_sweep_points", True)))
    sweep_points: list[dict[str, float]] = []
    if return_points:
        for i in range(len(freqs)):
            sweep_points.append({
                "frequency_hz": float(freqs[i]),
                "H_real": float(H_vals[i].real),
                "H_imag": float(H_vals[i].imag),
                "magnitude": float(mags[i]),
                "magnitude_db": float(mags_db[i]),
                "phase_deg": float(phases_deg[i]),
                "phase_unwrapped_deg": float(phases_unwrapped_deg[i]),
            })

    return {
        "input_source": input_source,
        "input_node": in_node_norm,
        "output_spec": (
            f"V({out_spec[1]}) - V({out_spec[2]})"
            if out_spec[0] == "diff"
            else f"I({out_spec[1]})"
        ),
        "num_points": int(len(freqs)),
        "f_start_hz": float(freqs[0]),
        "f_stop_hz": float(freqs[-1]),
        "reference_gain_type": ref_type,
        "reference_magnitude": float(ref_mag),
        "reference_magnitude_db": _mag_to_db(ref_mag),
        "resonant_peak_hz": f_peak_hz,
        "peak_magnitude": float(peak_mag),
        "peak_magnitude_db": _mag_to_db(peak_mag),
        "peak_phase_deg": peak_phase_deg,
        "f_cutoff_3db_hz": f_cutoff_3db_hz,
        "f_low_3db_hz": f_low_3db_hz,
        "f_high_3db_hz": f_high_3db_hz,
        "bandwidth_3db_hz": bandwidth_3db_hz,
        "q_factor": q_factor,
        "cutoffs_3db": cutoffs,
        "probe_results": probe_results,
        "sweep": sweep_points,
    }


def solve_mna_dc_ac_spice(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1: Pure-NumPy Modified Nodal Analysis DC & AC SPICE Solver."""
    temp_k = _as_positive_float(params.get("temp_k", _DEFAULT_TEMP_K), "temp_k")
    default_vt = (_K_BOLTZMANN * temp_k) / _Q_ELECTRON
    components = _parse_mna_components(params.get("components"), default_vt)
    mna = _MNASystem(components)

    has_ac_cfg = any(
        k in params and params[k] is not None
        for k in ("ac_sweep", "f_start_hz", "f_stop_hz", "frequencies_hz", "probe_frequencies_hz")
    )
    analysis = str(params.get("analysis", "dc_ac" if has_ac_cfg else "dc")).lower().strip()
    if analysis not in ("dc", "ac", "dc_ac"):
        raise ValueError(f"Unsupported analysis '{analysis}'; expected 'dc', 'ac', or 'dc_ac'")

    dc_result: dict[str, Any] | None = None
    if analysis in ("dc", "dc_ac") or len(mna.diodes) > 0:
        dc_result = mna.solve_dc()

    ac_result: dict[str, Any] | None = None
    if analysis in ("ac", "dc_ac"):
        ac_result = _run_ac_analysis(mna, params, dc_result)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "mna_dc_ac_spice",
        "analysis": analysis,
        "num_nodes": mna.n_nodes,
        "num_components": len(components),
        "num_branch_unknowns": mna.n_branch,
        "mna_dimension": mna.dim,
    }
    if dc_result is not None:
        out["dc"] = dc_result
        # Top-level convenience mirrors for direct inspection
        out["node_voltages"] = dc_result["node_voltages"]
        out["branch_currents"] = dc_result["branch_currents"]
        out["branch_powers_w"] = dc_result["branch_powers_w"]
        out["kcl_max_residual"] = dc_result["kcl_max_residual"]
        out["kcl_verified"] = dc_result["kcl_verified"]
        out["tellegen_residual_w"] = dc_result["tellegen_residual_w"]
        out["tellegen_verified"] = dc_result["tellegen_verified"]
    if ac_result is not None:
        out["ac"] = ac_result
    return out


# ===========================================================================
# MODE 2: Pure-NumPy State-Space LQR (DARE/CARE) & SISO Bode/Step Analyzer
# ===========================================================================
def _check_stabilizable(A: np.ndarray, B: np.ndarray, domain: str) -> tuple[bool, int]:
    """PBH stabilizability test & controllability matrix rank."""
    n = A.shape[0]
    m = B.shape[1]
    # Controllability matrix [B, AB, ..., A^(n-1)B] (normalized for numerical rank)
    scale = max(float(np.linalg.norm(A, ord=2)), 1.0)
    A_n = A / scale
    B_n = B / max(float(np.linalg.norm(B, ord=2)), 1.0)
    blocks = [B_n]
    cur = B_n
    for _ in range(1, n):
        cur = A_n @ cur
        blocks.append(cur)
    ctrl_mat = np.hstack(blocks)
    ctrl_rank = int(np.linalg.matrix_rank(ctrl_mat, tol=1e-10))

    eigvals = np.linalg.eigvals(A)
    stabilizable = True
    for lam in eigvals:
        unstable = (lam.real >= -1e-9) if domain == "continuous" else (abs(lam) >= 1.0 - 1e-9)
        if unstable:
            pbh = np.hstack([A.astype(np.complex128) - lam * np.eye(n, dtype=np.complex128), B.astype(np.complex128)])
            sv = np.linalg.svd(pbh, compute_uv=False)
            tol_sv = max(n, n + m) * max(float(sv[0]), 1.0) * 1e-10
            rank_pbh = int(np.sum(sv > tol_sv))
            if rank_pbh < n:
                stabilizable = False
                break
    return stabilizable, ctrl_rank


def _solve_lyapunov_continuous_pure(F: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Solve continuous Lyapunov equation F^T X + X F = -W (F Hurwitz, W symmetric) in pure NumPy."""
    n = F.shape[0]
    W_sym = 0.5 * (W + W.T)
    if n <= 24:
        I_n = np.eye(n, dtype=float)
        M = np.kron(I_n, F.T) + np.kron(F.T, I_n)
        x_vec = np.linalg.solve(M, -W_sym.reshape(-1, order="F"))
        X = x_vec.reshape((n, n), order="F")
        return 0.5 * (X + X.T)

    # Smith doubling via Cayley transform for larger n
    alpha = max(1.0, float(np.linalg.norm(F, ord="fro")) / math.sqrt(n))
    I_n = np.eye(n, dtype=float)
    F_minus_inv = np.linalg.inv(F - alpha * I_n)
    A_d = (F + alpha * I_n) @ F_minus_inv
    # Check: F^T X + X F = -W  <=>  A_d^T X A_d - X = -2*alpha * (F - alpha*I)^(-T) W (F - alpha*I)^(-1)
    Q_d = 2.0 * alpha * (F_minus_inv.T @ W_sym @ F_minus_inv)
    Q_d = 0.5 * (Q_d + Q_d.T)
    return _solve_lyapunov_discrete_pure(A_d, Q_d)


def _solve_lyapunov_discrete_pure(F: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Solve discrete Lyapunov equation F^T X F - X = -W (F Schur stable, W symmetric) in pure NumPy."""
    n = F.shape[0]
    W_sym = 0.5 * (W + W.T)
    if n <= 24:
        I_n2 = np.eye(n * n, dtype=float)
        M = I_n2 - np.kron(F.T, F.T)
        x_vec = np.linalg.solve(M, W_sym.reshape(-1, order="F"))
        X = x_vec.reshape((n, n), order="F")
        return 0.5 * (X + X.T)

    # Squared Smith doubling: X_{k+1} = X_k + A_k^T X_k A_k, A_{k+1} = A_k^2
    X = W_sym.copy()
    A_k = F.copy()
    for _ in range(_MAX_SDA_ITERS):
        dX = A_k.T @ X @ A_k
        X_next = 0.5 * ((X + dX) + (X + dX).T)
        A_next = A_k @ A_k
        if float(np.max(np.abs(dX))) <= 1e-15 * max(1.0, float(np.max(np.abs(X_next)))):
            return X_next
        X = X_next
        A_k = A_next
    return 0.5 * (X + X.T)


def _sda_core(
    A0: np.ndarray,
    G0: np.ndarray,
    H0: np.ndarray,
    max_iters: int = _MAX_SDA_ITERS,
    tol: float = 1e-14,
) -> tuple[np.ndarray, int]:
    """Structure-Preserving Doubling Algorithm (Chu-Fan-Lin-Wang) for DARE/Cayley-CARE."""
    n = A0.shape[0]
    I_n = np.eye(n, dtype=float)
    A_k = A0.copy()
    G_k = 0.5 * (G0 + G0.T)
    H_k = 0.5 * (H0 + H0.T)

    for it in range(1, max_iters + 1):
        W_k = I_n + G_k @ H_k
        try:
            X_A = np.linalg.solve(W_k, A_k)
            X_G = np.linalg.solve(W_k, G_k)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"SDA encountered singular matrix at iteration {it}") from exc

        A_next = A_k @ X_A
        G_next = G_k + A_k @ X_G @ A_k.T
        H_next = H_k + A_k.T @ H_k @ X_A
        G_next = 0.5 * (G_next + G_next.T)
        H_next = 0.5 * (H_next + H_next.T)

        diff = float(np.max(np.abs(H_next - H_k)))
        scale = max(1.0, float(np.max(np.abs(H_next))))
        a_norm = float(np.max(np.abs(A_next)))
        A_k, G_k, H_k = A_next, G_next, H_next
        if diff <= tol * scale and a_norm <= 1e-12:
            return H_k, it

    return H_k, max_iters


def _solve_dare_pure(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve DARE: A^T P A - P - A^T P B (R + B^T P B)^(-1) B^T P A + Q = 0."""
    G0 = B @ np.linalg.solve(R, B.T)
    G0 = 0.5 * (G0 + G0.T)
    P, sda_iters = _sda_core(A, G0, Q)

    # Discrete Kleinman-Newton polish for machine-precision Riccati residual
    polish_iters = 0
    for _ in range(5):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        res = A.T @ P @ A - P - A.T @ P @ B @ K + Q
        if float(np.max(np.abs(res))) <= 1e-14 * max(1.0, float(np.max(np.abs(P)))):
            break
        F_cl = A - B @ K
        if float(np.max(np.abs(np.linalg.eigvals(F_cl)))) >= 1.0 - 1e-12:
            break
        W = Q + K.T @ R @ K
        P_new = _solve_lyapunov_discrete_pure(F_cl, W)
        polish_iters += 1
        if np.all(np.isfinite(P_new)):
            res_new = A.T @ P_new @ A - P_new - A.T @ P_new @ B @ np.linalg.solve(R + B.T @ P_new @ B, B.T @ P_new @ A) + Q
            if float(np.max(np.abs(res_new))) <= float(np.max(np.abs(res))):
                P = P_new
            else:
                break

    P = 0.5 * (P + P.T)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return P, K, {"algorithm": "sda_plus_discrete_kleinman_polish", "sda_iterations": sda_iters, "polish_iterations": polish_iters}


def _solve_care_pure(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve CARE: A^T P + P A - P B R^(-1) B^T P + Q = 0 via exact Cayley-to-DARE SDA + Kleinman-Newton."""
    n = A.shape[0]
    I_n = np.eye(n, dtype=float)
    G = B @ np.linalg.solve(R, B.T)
    G = 0.5 * (G + G.T)

    # Choose well-conditioned Cayley shift gamma > 0
    a_scale = float(np.linalg.norm(A, ord="fro")) / math.sqrt(n)
    base_gamma = max(1.0, a_scale)
    gamma_candidates = [
        base_gamma,
        base_gamma * 1.37,
        base_gamma * 0.5,
        base_gamma * 2.5,
        1.0,
        0.25,
        4.0,
    ]

    best_P: np.ndarray | None = None
    best_res = float("inf")
    best_meta: dict[str, Any] = {}

    for gamma in gamma_candidates:
        # K_gamma = [[A - gamma*I, -G], [Q, A^T - gamma*I]]
        A_g = A - gamma * I_n
        K_mat = np.block([
            [A_g, -G],
            [Q, A_g.T],
        ])
        cond_k = float(np.linalg.cond(K_mat))
        if not math.isfinite(cond_k) or cond_k > 1e13:
            continue
        try:
            T = np.linalg.inv(K_mat)
        except np.linalg.LinAlgError:
            continue
        T11 = T[:n, :n]
        T12 = T[:n, n:]
        T21 = T[n:, :n]
        A0 = I_n + 2.0 * gamma * T11
        G0 = 2.0 * gamma * T12
        H0 = -2.0 * gamma * T21
        G0 = 0.5 * (G0 + G0.T)
        H0 = 0.5 * (H0 + H0.T)

        try:
            P_cand, sda_iters = _sda_core(A0, G0, H0)
        except ValueError:
            continue

        P_cand = 0.5 * (P_cand + P_cand.T)
        # Kleinman-Newton Lyapunov polish
        polish_iters = 0
        for _ in range(6):
            K_cand = np.linalg.solve(R, B.T @ P_cand)
            F_cl = A - B @ K_cand
            res_mat = A.T @ P_cand + P_cand @ A - P_cand @ G @ P_cand + Q
            cur_res = float(np.max(np.abs(res_mat)))
            if cur_res <= 1e-14 * max(1.0, float(np.max(np.abs(P_cand)))):
                break
            eigs_cl = np.linalg.eigvals(F_cl)
            if float(np.max(eigs_cl.real)) >= -1e-12:
                break
            W = Q + K_cand.T @ R @ K_cand
            try:
                P_new = _solve_lyapunov_continuous_pure(F_cl, W)
            except np.linalg.LinAlgError:
                break
            polish_iters += 1
            if np.all(np.isfinite(P_new)):
                res_new = float(np.max(np.abs(A.T @ P_new + P_new @ A - P_new @ G @ P_new + Q)))
                if res_new <= cur_res:
                    P_cand = 0.5 * (P_new + P_new.T)
                else:
                    break

        res_final = float(np.max(np.abs(A.T @ P_cand + P_cand @ A - P_cand @ G @ P_cand + Q)))
        K_check = np.linalg.solve(R, B.T @ P_cand)
        cl_stable = float(np.max(np.linalg.eigvals(A - B @ K_check).real)) < 0.0
        if cl_stable and res_final < best_res:
            best_res = res_final
            best_P = P_cand
            best_meta = {
                "algorithm": "cayley_bilinear_sda_plus_kleinman_newton",
                "cayley_gamma": gamma,
                "sda_iterations": sda_iters,
                "kleinman_polish_iterations": polish_iters,
            }
            if best_res <= 1e-12:
                break

    if best_P is None:
        raise ValueError("CARE solver could not find a stabilizing solution (check stabilizability/detectability)")

    K = np.linalg.solve(R, B.T @ best_P)
    return best_P, K, best_meta


def _solve_lqr_subop(params: dict[str, Any], forced_domain: str | None = None) -> dict[str, Any]:
    domain = forced_domain or str(params.get("domain", "continuous")).lower().strip()
    if domain in ("ct", "cont", "continuous", "care"):
        domain = "continuous"
    elif domain in ("dt", "disc", "discrete", "dare"):
        domain = "discrete"
    else:
        raise ValueError(f"Unknown LQR domain '{domain}'; expected 'continuous' or 'discrete'")

    A = _as_2d_float_array(params.get("A"), "A", max_rows=_MAX_STATE_DIM, max_cols=_MAX_STATE_DIM, allow_scalar=True)
    n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError(f"Matrix A must be square, got shape {A.shape}")

    B = _as_2d_float_array(
        params.get("B"), "B", max_rows=_MAX_STATE_DIM, max_cols=_MAX_INPUT_DIM,
        allow_scalar=(n == 1), allow_1d_as_col=True,
    )
    if B.shape[0] != n:
        raise ValueError(f"Matrix B row count {B.shape[0]} must match A dimension {n}")
    m = B.shape[1]

    Q = _as_2d_float_array(params.get("Q"), "Q", max_rows=_MAX_STATE_DIM, max_cols=_MAX_STATE_DIM, allow_scalar=(n == 1))
    if Q.shape != (n, n):
        raise ValueError(f"Matrix Q must have shape ({n}, {n}), got {Q.shape}")
    if float(np.max(np.abs(Q - Q.T))) > 1e-8 * max(1.0, float(np.max(np.abs(Q)))):
        raise ValueError("Matrix Q must be symmetric")
    Q = 0.5 * (Q + Q.T)

    R = _as_2d_float_array(params.get("R"), "R", max_rows=_MAX_INPUT_DIM, max_cols=_MAX_INPUT_DIM, allow_scalar=(m == 1))
    if R.shape != (m, m):
        raise ValueError(f"Matrix R must have shape ({m}, {m}), got {R.shape}")
    if float(np.max(np.abs(R - R.T))) > 1e-8 * max(1.0, float(np.max(np.abs(R)))):
        raise ValueError("Matrix R must be symmetric")
    R = 0.5 * (R + R.T)

    q_eigs = np.linalg.eigvalsh(Q)
    r_eigs = np.linalg.eigvalsh(R)
    if float(r_eigs[0]) <= 0.0:
        raise ValueError(f"Matrix R must be strictly positive definite (min eigenvalue {float(r_eigs[0]):.3e})")
    if float(q_eigs[0]) < -1e-10 * max(1.0, float(np.max(np.abs(q_eigs)))):
        raise ValueError(f"Matrix Q must be positive semidefinite (min eigenvalue {float(q_eigs[0]):.3e})")

    # Optional cross-weighting matrix N (n x m)
    N_raw = params.get("N")
    if N_raw is not None:
        N = _as_2d_float_array(N_raw, "N", max_rows=_MAX_STATE_DIM, max_cols=_MAX_INPUT_DIM, allow_scalar=(n == 1 and m == 1), allow_1d_as_col=(m == 1))
        if N.shape != (n, m):
            raise ValueError(f"Cross-term N must have shape ({n}, {m}), got {N.shape}")
        R_inv_NT = np.linalg.solve(R, N.T)
        A_eff = A - B @ R_inv_NT
        Q_eff = Q - N @ R_inv_NT
        Q_eff = 0.5 * (Q_eff + Q_eff.T)
        q_eff_eigs = np.linalg.eigvalsh(Q_eff)
        if float(q_eff_eigs[0]) < -1e-9 * max(1.0, float(np.max(np.abs(q_eff_eigs)))):
            raise ValueError("Effective cost matrix Q - N R^(-1) N^T must be positive semidefinite")
    else:
        N = np.zeros((n, m), dtype=float)
        A_eff = A
        Q_eff = Q

    stabilizable, ctrl_rank = _check_stabilizable(A_eff, B, domain)
    if not stabilizable:
        raise ValueError(f"System (A, B) is not stabilizable in {domain}-time (controllability rank {ctrl_rank}/{n})")

    if domain == "continuous":
        P, K_eff, meta = _solve_care_pure(A_eff, B, Q_eff, R)
        K = K_eff + np.linalg.solve(R, N.T)
        riccati_res = A.T @ P + P @ A - (P @ B + N) @ np.linalg.solve(R, (B.T @ P + N.T)) + Q
    else:
        P, K_eff, meta = _solve_dare_pure(A_eff, B, Q_eff, R)
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A + N.T)
        riccati_res = A.T @ P @ A - P - (A.T @ P @ B + N) @ K + Q

    A_cl = A - B @ K
    ol_eigs = np.linalg.eigvals(A)
    cl_eigs = np.linalg.eigvals(A_cl)
    p_eigs = np.linalg.eigvalsh(P)

    res_fro = float(np.linalg.norm(riccati_res, ord="fro"))
    res_max = float(np.max(np.abs(riccati_res)))
    p_sym_err = float(np.max(np.abs(P - P.T)))

    if domain == "continuous":
        cl_stable = bool(np.all(cl_eigs.real < 0.0))
        stability_margin = float(-np.max(cl_eigs.real))
    else:
        cl_stable = bool(np.all(np.abs(cl_eigs) < 1.0))
        stability_margin = float(1.0 - np.max(np.abs(cl_eigs)))

    def _fmt_eigs(vals: np.ndarray) -> list[dict[str, float]]:
        ordered = sorted(vals.tolist(), key=lambda z: (z.real, abs(z.imag)))
        return [
            {
                "real": float(z.real),
                "imag": float(z.imag),
                "magnitude": float(abs(z)),
            }
            for z in ordered
        ]

    return {
        "ok": True,
        "mode": "state_space_lqr_control",
        "op": "care" if domain == "continuous" else "dare",
        "domain": domain,
        "state_dim": n,
        "input_dim": m,
        "solver": meta,
        "K": K.tolist(),
        "P": P.tolist(),
        "A_cl": A_cl.tolist(),
        "controllability_rank": ctrl_rank,
        "fully_controllable": ctrl_rank == n,
        "stabilizable": stabilizable,
        "P_symmetric_error": p_sym_err,
        "P_min_eigenvalue": float(p_eigs[0]),
        "P_is_positive_definite": bool(p_eigs[0] > 0.0),
        "P_is_positive_semidefinite": bool(p_eigs[0] >= -1e-10),
        "riccati_residual_fro": res_fro,
        "riccati_residual_max": res_max,
        "riccati_verified": bool(res_max < 1e-10 and res_fro < 1e-10),
        "open_loop_eigenvalues": _fmt_eigs(ol_eigs),
        "closed_loop_eigenvalues": _fmt_eigs(cl_eigs),
        "closed_loop_stable": cl_stable,
        "stability_margin": stability_margin,
        "stability_certificate": {
            "domain": domain,
            "criterion": "Re(lambda(A-BK)) < 0" if domain == "continuous" else "|lambda(A-BK)| < 1",
            "verified": bool(cl_stable and res_max < 1e-10 and p_eigs[0] >= -1e-10),
            "stability_margin": stability_margin,
        },
    }


# ---------------------------------------------------------------------------
# Mode 2b: SISO Transfer Function Bode, Exact Margins & RK4 Step Response
# ---------------------------------------------------------------------------
def _strip_leading_zeros(poly: np.ndarray) -> np.ndarray:
    idx = 0
    while idx < len(poly) - 1 and abs(poly[idx]) == 0.0:
        idx += 1
    return poly[idx:]


def _poly_even_odd_u(coeffs_desc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose A(jw) = A_even(u) + j*w*A_odd(u) with u = w^2; return descending polys in u."""
    # Reverse to ascending powers a_0 + a_1*s + ... + a_d*s^d
    asc = coeffs_desc[::-1]
    even_asc = []
    odd_asc = []
    for k, ak in enumerate(asc):
        if k % 2 == 0:
            sign = -1.0 if ((k // 2) % 2 == 1) else 1.0
            even_asc.append(sign * float(ak))
        else:
            sign = -1.0 if (((k - 1) // 2) % 2 == 1) else 1.0
            odd_asc.append(sign * float(ak))
    even_desc = np.array(even_asc[::-1], dtype=float) if even_asc else np.array([0.0], dtype=float)
    odd_desc = np.array(odd_asc[::-1], dtype=float) if odd_asc else np.array([0.0], dtype=float)
    return _strip_leading_zeros(even_desc), _strip_leading_zeros(odd_desc)


def _poly_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=float)
    out[n - len(a):] += a
    out[n - len(b):] += b
    return _strip_leading_zeros(out)


def _poly_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _poly_add(a, -b)


def _poly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _strip_leading_zeros(np.convolve(a, b))


def _eval_tf_jw(num: np.ndarray, den: np.ndarray, w: float) -> complex:
    s = 1j * w
    return complex(np.polyval(num, s) / np.polyval(den, s))


def _real_positive_roots_u(poly_u: np.ndarray) -> list[float]:
    p = _strip_leading_zeros(poly_u)
    if len(p) <= 1:
        return []
    roots = np.roots(p)
    pos_w: list[float] = []
    for r in roots:
        if r.real > 1e-18 and abs(r.imag) <= 1e-7 * max(1.0, abs(r.real)):
            pos_w.append(math.sqrt(float(r.real)))
    pos_w.sort()
    # Deduplicate near-identical roots
    dedup: list[float] = []
    for w in pos_w:
        if not dedup or abs(w - dedup[-1]) > 1e-7 * max(1.0, w):
            dedup.append(w)
    return dedup


def _exact_unwrapped_phase_deg(num: np.ndarray, den: np.ndarray, w_target: float) -> float:
    """Exact unwrapped phase of G(jw) at w_target anchored analytically at w -> 0+."""
    # Factor out trailing zeros (s^p at origin)
    asc_n = num[::-1]
    asc_d = den[::-1]
    z0 = 0
    while z0 < len(asc_n) - 1 and abs(asc_n[z0]) == 0.0:
        z0 += 1
    p0 = 0
    while p0 < len(asc_d) - 1 and abs(asc_d[p0]) == 0.0:
        p0 += 1
    low_ratio = float(asc_n[z0]) / float(asc_d[p0])
    # Exact analytical phase as w -> 0+
    base_phase_deg = (z0 - p0) * 90.0 + (0.0 if low_ratio >= 0.0 else -180.0)

    # Pick a sufficiently small starting frequency below all finite nonzero poles/zeros
    nz_roots: list[float] = []
    for poly in (num, den):
        if len(poly) > 1:
            for r in np.roots(poly):
                if abs(r) > 1e-15:
                    nz_roots.append(abs(r))
    w_min_feat = min(nz_roots) if nz_roots else w_target
    w_low = min(w_target * 1e-3, w_min_feat * 1e-4)
    w_low = max(w_low, 1e-12)

    if w_target <= w_low:
        return base_phase_deg

    grid = np.geomspace(w_low, w_target, 512)
    vals = np.array([_eval_tf_jw(num, den, float(w)) for w in grid], dtype=np.complex128)
    raw_rad = np.angle(vals)
    unwrapped_deg = np.degrees(np.unwrap(raw_rad))
    # Align starting point to exact analytical low-frequency branch (nearest multiple of 360)
    k_shift = round((base_phase_deg - float(unwrapped_deg[0])) / 360.0)
    return float(unwrapped_deg[-1] + 360.0 * k_shift)


def _rk4_closed_loop_step(
    num_cl: np.ndarray,
    den_cl: np.ndarray,
    cl_poles: np.ndarray,
    cl_stable: bool,
    step_t_end: float | None,
    step_dt: float | None,
) -> dict[str, Any]:
    """Integrate closed-loop unit step response via 4th-order Runge-Kutta (RK4)."""
    # Normalize leading denominator coefficient to 1
    lead = float(den_cl[0])
    den_n = den_cl / lead
    num_n = num_cl / lead
    n = len(den_n) - 1

    # Pure static gain (order 0)
    if n == 0:
        dc_gain = float(num_n[0])
        t_end = step_t_end if step_t_end is not None else 1.0
        return {
            "order": 0,
            "rk4_steps": 1,
            "t_end_s": float(t_end),
            "dt_s": float(t_end),
            "steady_state_value": dc_gain,
            "final_simulated_value": dc_gain,
            "steady_state_error": 1.0 - dc_gain,
            "peak_value": dc_gain,
            "peak_time_s": 0.0,
            "overshoot_pct": 0.0,
            "rise_time_10_90_s": 0.0,
            "settling_time_2pct_s": 0.0,
            "t_samples_s": [0.0, float(t_end)],
            "y_samples": [dc_gain, dc_gain],
        }

    # Controllable canonical form: den = s^n + a_{n-1}s^{n-1} + ... + a_0
    a_asc = den_n[1:][::-1]  # [a_0, a_1, ..., a_{n-1}]
    num_pad = np.zeros(n + 1, dtype=float)
    num_pad[(n + 1) - len(num_n):] = num_n
    d_feed = float(num_pad[0])
    b_asc = num_pad[1:][::-1] - d_feed * a_asc  # [b_0 - d*a_0, ...]

    A_ss = np.zeros((n, n), dtype=float)
    for i in range(n - 1):
        A_ss[i, i + 1] = 1.0
    A_ss[n - 1, :] = -a_asc
    B_ss = np.zeros(n, dtype=float)
    B_ss[n - 1] = 1.0
    C_ss = b_asc

    pole_mags = [float(abs(p)) for p in cl_poles if abs(p) > 1e-12]
    w_max = max(pole_mags) if pole_mags else 1.0

    if step_t_end is not None:
        t_end = step_t_end
    elif cl_stable:
        sigma_min = min(abs(float(p.real)) for p in cl_poles)
        t_end = min(max(12.0 / max(sigma_min, 1e-4), 5.0 / max(w_max, 1e-4)), 5000.0)
    else:
        t_end = min(max(5.0 / max(w_max, 0.5), 2.0), 20.0)

    if step_dt is not None:
        dt = step_dt
        n_steps = max(1, int(math.ceil(t_end / dt)))
        if n_steps > _MAX_RK4_STEPS:
            raise ValueError(f"Requested RK4 steps ({n_steps}) exceeds cap {_MAX_RK4_STEPS}")
        dt = t_end / n_steps
    else:
        dt_target = min(t_end / 1200.0, 0.04 / max(w_max, 1e-6))
        n_steps = int(math.ceil(t_end / max(dt_target, 1e-12)))
        n_steps = max(400, min(n_steps, _MAX_RK4_STEPS))
        dt = t_end / n_steps

    # RK4 integration of x' = A_ss @ x + B_ss (unit step u = 1)
    t_arr = np.linspace(0.0, t_end, n_steps + 1)
    y_arr = np.empty(n_steps + 1, dtype=float)
    x = np.zeros(n, dtype=float)
    y_arr[0] = float(C_ss @ x + d_feed)

    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    diverged = False
    valid_len = n_steps + 1

    for k in range(n_steps):
        k1 = A_ss @ x + B_ss
        k2 = A_ss @ (x + half_dt * k1) + B_ss
        k3 = A_ss @ (x + half_dt * k2) + B_ss
        k4 = A_ss @ (x + dt * k3) + B_ss
        x = x + sixth_dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        yk = float(C_ss @ x + d_feed)
        if not math.isfinite(yk) or abs(yk) > 1e12:
            diverged = True
            valid_len = k + 1
            break
        y_arr[k + 1] = yk

    t_arr = t_arr[:valid_len]
    y_arr = y_arr[:valid_len]

    # Exact steady-state value from Final Value Theorem (if closed-loop stable)
    y_ss: float | None = None
    e_ss: float | None = None
    if cl_stable and abs(float(den_cl[-1])) > 1e-18:
        y_ss = float(num_cl[-1] / den_cl[-1])
        e_ss = 1.0 - y_ss

    rise_time_s: float | None = None
    overshoot_pct: float | None = None
    settling_time_2pct_s: float | None = None
    peak_val: float | None = None
    peak_time_s: float | None = None

    if cl_stable and not diverged and y_ss is not None and abs(y_ss) > 1e-12:
        sign_y = 1.0 if y_ss > 0.0 else -1.0
        y_signed = sign_y * y_arr
        y_ss_abs = abs(y_ss)

        idx_peak = int(np.argmax(y_signed))
        peak_val = float(y_arr[idx_peak])
        peak_time_s = float(t_arr[idx_peak])
        overshoot_pct = max(0.0, 100.0 * (float(y_signed[idx_peak]) - y_ss_abs) / y_ss_abs)

        # 10% - 90% rise time with linear interpolation
        def _first_cross(level: float) -> float | None:
            for j in range(len(y_signed) - 1):
                if y_signed[j] <= level <= y_signed[j + 1]:
                    dy = y_signed[j + 1] - y_signed[j]
                    frac = 0.0 if abs(dy) < 1e-18 else (level - y_signed[j]) / dy
                    return float(t_arr[j] + frac * (t_arr[j + 1] - t_arr[j]))
            return None

        t10 = _first_cross(0.1 * y_ss_abs)
        t90 = _first_cross(0.9 * y_ss_abs)
        if t10 is not None and t90 is not None and t90 >= t10:
            rise_time_s = t90 - t10

        # 2% settling time: last time |y(t) - y_ss| > 0.02 * |y_ss|
        band = 0.02 * y_ss_abs
        outside = np.where(np.abs(y_arr - y_ss) > band)[0]
        if len(outside) == 0:
            settling_time_2pct_s = 0.0
        else:
            last_out = int(outside[-1])
            if last_out >= len(t_arr) - 1:
                settling_time_2pct_s = None  # did not settle within t_end
            else:
                e0 = abs(float(y_arr[last_out] - y_ss))
                e1 = abs(float(y_arr[last_out + 1] - y_ss))
                de = e0 - e1
                frac = 0.0 if abs(de) < 1e-18 else (e0 - band) / de
                frac = max(0.0, min(1.0, frac))
                settling_time_2pct_s = float(t_arr[last_out] + frac * (t_arr[last_out + 1] - t_arr[last_out]))
    elif len(y_arr) > 0:
        idx_max = int(np.argmax(np.abs(y_arr)))
        peak_val = float(y_arr[idx_max])
        peak_time_s = float(t_arr[idx_max])

    # Downsample trajectory to <= 201 points for compact JSON output
    stride = max(1, (len(t_arr) - 1) // 200)
    idx_sub = list(range(0, len(t_arr), stride))
    if idx_sub[-1] != len(t_arr) - 1:
        idx_sub.append(len(t_arr) - 1)

    return {
        "order": n,
        "rk4_steps": int(n_steps),
        "t_end_s": float(t_end),
        "dt_s": float(dt),
        "diverged": diverged,
        "steady_state_value": y_ss,
        "final_simulated_value": float(y_arr[-1]) if len(y_arr) > 0 else None,
        "steady_state_error": e_ss,
        "peak_value": peak_val,
        "peak_time_s": peak_time_s,
        "overshoot_pct": overshoot_pct,
        "rise_time_10_90_s": rise_time_s,
        "rise_time_s": rise_time_s,
        "settling_time_2pct_s": settling_time_2pct_s,
        "t_samples_s": [float(t_arr[i]) for i in idx_sub],
        "y_samples": [float(y_arr[i]) for i in idx_sub],
    }


def _solve_siso_bode_and_step(params: dict[str, Any]) -> dict[str, Any]:
    num = _strip_leading_zeros(_as_1d_float_array(params.get("num"), "num", min_len=1, max_len=_MAX_POLY_DEGREE + 1))
    den = _strip_leading_zeros(_as_1d_float_array(params.get("den"), "den", min_len=1, max_len=_MAX_POLY_DEGREE + 1))
    if abs(float(den[0])) == 0.0:
        raise ValueError("Denominator polynomial 'den' cannot be identically zero")
    if len(num) > len(den):
        raise ValueError(f"Transfer function must be proper (deg(num)={len(num)-1} > deg(den)={len(den)-1})")

    k_fb = _as_finite_float(params.get("feedback_gain", 1.0), "feedback_gain")

    # Open-loop loop transfer function L(s) = k_fb * num(s) / den(s)
    num_loop = num * k_fb

    # Exact Gain Crossover frequencies: |L(jw)|^2 = 1  <=>  |N_L(jw)|^2 - |D(jw)|^2 = 0 (poly in u = w^2)
    ne, no = _poly_even_odd_u(num_loop)
    de, do = _poly_even_odd_u(den)
    u_poly = np.array([1.0, 0.0], dtype=float)
    n_sq = _poly_add(_poly_mul(ne, ne), _poly_mul(u_poly, _poly_mul(no, no)))
    d_sq = _poly_add(_poly_mul(de, de), _poly_mul(u_poly, _poly_mul(do, do)))
    gc_poly_u = _poly_sub(n_sq, d_sq)
    gc_freqs_raw = _real_positive_roots_u(gc_poly_u)

    gain_crossovers: list[dict[str, float]] = []
    for w0 in gc_freqs_raw:
        # 5-step damped Newton polish directly on f(w) = |L(jw)|^2 - 1
        w = w0
        for _ in range(8):
            val = abs(_eval_tf_jw(num_loop, den, w)) ** 2 - 1.0
            if abs(val) < 1e-14:
                break
            dw = max(w * 1e-7, 1e-12)
            dv = (abs(_eval_tf_jw(num_loop, den, w + dw)) ** 2 - abs(_eval_tf_jw(num_loop, den, max(w - dw, 1e-15))) ** 2) / (2.0 * dw)
            if abs(dv) < 1e-30:
                break
            w_next = w - val / dv
            if w_next > 0.0:
                w = w_next
        g_val = _eval_tf_jw(num_loop, den, w)
        if abs(abs(g_val) - 1.0) < 1e-5:
            phi_unwrapped = _exact_unwrapped_phase_deg(num_loop, den, w)
            pm_deg = 180.0 + phi_unwrapped
            # Wrap into (-180, 180] if multiple 360 wraps occurred? Wait: preserve exact distance to -180:
            # For standard feedback loops where phase crosses near -180: 180 + phi_unwrapped is exact.
            gain_crossovers.append({
                "w_gc_rad_s": float(w),
                "f_gc_hz": float(w / (2.0 * math.pi)),
                "magnitude": float(abs(g_val)),
                "phase_deg": float(math.degrees(math.atan2(g_val.imag, g_val.real))),
                "phase_unwrapped_deg": float(phi_unwrapped),
                "phase_margin_deg": float(pm_deg),
            })

    # Exact Phase Crossover frequencies: Im(N_L(jw) D(-jw)) = 0 & Re(L(jw)) < 0
    # Im part is w * (N_o(u) D_e(u) - N_e(u) D_o(u))
    pc_poly_u = _poly_sub(_poly_mul(no, de), _poly_mul(ne, do))
    pc_freqs_raw = _real_positive_roots_u(pc_poly_u)

    phase_crossovers: list[dict[str, float]] = []
    for w0 in pc_freqs_raw:
        w = w0
        # Newton polish on Im(L(jw)) = 0
        for _ in range(8):
            im_v = _eval_tf_jw(num_loop, den, w).imag
            if abs(im_v) < 1e-14:
                break
            dw = max(w * 1e-7, 1e-12)
            dim = (_eval_tf_jw(num_loop, den, w + dw).imag - _eval_tf_jw(num_loop, den, max(w - dw, 1e-15)).imag) / (2.0 * dw)
            if abs(dim) < 1e-30:
                break
            w_next = w - im_v / dim
            if w_next > 0.0:
                w = w_next
        g_val = _eval_tf_jw(num_loop, den, w)
        if g_val.real < 0.0 and abs(g_val.imag) <= 1e-5 * max(1.0, abs(g_val.real)):
            mag = abs(g_val)
            gm_lin = 1.0 / mag
            gm_db = 20.0 * math.log10(gm_lin)
            phase_crossovers.append({
                "w_pc_rad_s": float(w),
                "f_pc_hz": float(w / (2.0 * math.pi)),
                "magnitude": float(mag),
                "gain_margin_linear": float(gm_lin),
                "gain_margin_db": float(gm_db),
            })

    # Select primary (most critical) GM & PM
    if phase_crossovers:
        crit_pc = min(phase_crossovers, key=lambda c: abs(c["gain_margin_db"]))
        gm_linear: float | None = crit_pc["gain_margin_linear"]
        gm_db: float | None = crit_pc["gain_margin_db"]
        w_pc: float | None = crit_pc["w_pc_rad_s"]
        gm_infinite = False
    else:
        gm_linear = None
        gm_db = None
        w_pc = None
        gm_infinite = True

    if gain_crossovers:
        crit_gc = min(gain_crossovers, key=lambda c: c["phase_margin_deg"])
        pm_deg_out: float | None = crit_gc["phase_margin_deg"]
        w_gc: float | None = crit_gc["w_gc_rad_s"]
        pm_infinite = False
    else:
        pm_deg_out = None
        w_gc = None
        pm_infinite = True

    # Closed-loop transfer function T(s) = num(s) / (den(s) + k_fb * num(s))
    den_cl = _poly_add(den, num_loop)
    num_cl = num.copy()
    cl_poles = np.roots(den_cl) if len(den_cl) > 1 else np.array([], dtype=np.complex128)
    ol_poles = np.roots(den) if len(den) > 1 else np.array([], dtype=np.complex128)
    ol_zeros = np.roots(num) if len(num) > 1 else np.array([], dtype=np.complex128)
    cl_stable = bool(len(cl_poles) == 0 or np.all(cl_poles.real < 0.0))

    # Bode frequency grid
    feat_freqs: list[float] = []
    for arr in (ol_poles, ol_zeros, cl_poles):
        for r in arr:
            if abs(r) > 1e-12:
                feat_freqs.append(float(abs(r)))
    if w_gc is not None:
        feat_freqs.append(w_gc)
    if w_pc is not None:
        feat_freqs.append(w_pc)

    default_w_min = (min(feat_freqs) / 50.0) if feat_freqs else 0.01
    default_w_max = (max(feat_freqs) * 50.0) if feat_freqs else 100.0
    w_min = _as_positive_float(params.get("w_min", max(default_w_min, 1e-6)), "w_min")
    w_max = _as_positive_float(params.get("w_max", max(default_w_max, w_min * 100.0)), "w_max")
    if w_max <= w_min:
        raise ValueError(f"w_max ({w_max}) must be > w_min ({w_min})")
    num_pts = _as_strict_int(params.get("num_points", 121), "num_points")
    if num_pts < 2 or num_pts > _MAX_BODE_POINTS:
        raise ValueError(f"num_points must be in [2, {_MAX_BODE_POINTS}], got {num_pts}")

    w_grid = np.geomspace(w_min, w_max, num_pts)
    g_vals = np.array([_eval_tf_jw(num_loop, den, float(w)) for w in w_grid], dtype=np.complex128)
    bode_mags = np.abs(g_vals)
    bode_db = np.array([_mag_to_db(float(m)) for m in bode_mags], dtype=float)
    bode_phase_deg = np.degrees(np.unwrap(np.angle(g_vals)))

    # RK4 closed-loop unit-step response
    step_t_end = _as_positive_float(params["step_t_end"], "step_t_end") if params.get("step_t_end") is not None else None
    step_dt = _as_positive_float(params["step_dt"], "step_dt") if params.get("step_dt") is not None else None
    step_res = _rk4_closed_loop_step(num_cl, den_cl, cl_poles, cl_stable, step_t_end, step_dt)

    def _fmt_roots(vals: np.ndarray) -> list[dict[str, float]]:
        return [{"real": float(z.real), "imag": float(z.imag), "magnitude": float(abs(z))} for z in vals]

    return {
        "ok": True,
        "mode": "state_space_lqr_control",
        "op": "bode_and_step",
        "num": num.tolist(),
        "den": den.tolist(),
        "feedback_gain": k_fb,
        "closed_loop_num": num_cl.tolist(),
        "closed_loop_den": den_cl.tolist(),
        "open_loop_poles": _fmt_roots(ol_poles),
        "open_loop_zeros": _fmt_roots(ol_zeros),
        "closed_loop_poles": _fmt_roots(cl_poles),
        "closed_loop_stable": cl_stable,
        "gain_margin_linear": gm_linear,
        "gain_margin_db": gm_db,
        "gain_margin_infinite": gm_infinite,
        "w_pc_rad_s": w_pc,
        "phase_margin_deg": pm_deg_out,
        "phase_margin_infinite": pm_infinite,
        "w_gc_rad_s": w_gc,
        "gain_crossovers": gain_crossovers,
        "phase_crossovers": phase_crossovers,
        "bode": {
            "w_rad_s": w_grid.tolist(),
            "magnitude": bode_mags.tolist(),
            "magnitude_db": bode_db.tolist(),
            "phase_deg": bode_phase_deg.tolist(),
        },
        "step_response": step_res,
    }


def solve_state_space_lqr_control(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: LQR (CARE/DARE) & SISO Bode/Margins/Step."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if "num" in params and "den" in params:
            op = "bode_and_step"
        elif "A" in params and "B" in params:
            op = "lqr"

    if op in ("lqr", "riccati", "state_space_lqr"):
        return _solve_lqr_subop(params, forced_domain=None)
    if op in ("care", "continuous_lqr", "ct_lqr"):
        return _solve_lqr_subop(params, forced_domain="continuous")
    if op in ("dare", "discrete_lqr", "dt_lqr"):
        return _solve_lqr_subop(params, forced_domain="discrete")
    if op in ("bode_and_step", "siso_bode", "bode", "transfer_function", "margins_and_step", "step"):
        return _solve_siso_bode_and_step(params)
    return {
        "ok": False,
        "error": (
            f"Unknown state_space_lqr_control op '{op}'; expected one of: "
            "lqr, care, dare, bode_and_step"
        ),
    }


# ===========================================================================
# MODE 3: Power Electronics, IPC-2221 PCB Trace & Multi-GPU Workstation Thermal
# ===========================================================================
def _exact_buck_ripple_v(dI_L: float, f_sw: float, D: float, C: float, esr: float) -> float:
    """Exact peak-to-peak output voltage ripple for CCM Buck with capacitor C and ESR."""
    if esr <= 0.0:
        return dI_L / (8.0 * f_sw * C)
    T = 1.0 / f_sw
    t_on = D * T
    t_off = (1.0 - D) * T
    # During t_on (0 <= t <= t_on): i_C(t) = -dI/2 + (dI/t_on)*t
    # v_C(t) = (1/C) * (-dI/2 * t + (dI/(2*t_on)) * t^2)  [v_C(0) = v_C(t_on) = 0]
    # v_tot(t) = v_C(t) + esr * i_C(t)
    # Extremum of v_tot on [0, t_on]: dv/dt = i_C(t)/C + esr*(dI/t_on) = 0
    #   => t_min = t_on * (0.5 - esr*C / t_on), clamped to [0, t_on]
    def _v_on(t: float) -> float:
        ic = -0.5 * dI_L + (dI_L / t_on) * t
        vc = (-0.5 * dI_L * t + 0.5 * (dI_L / t_on) * t * t) / C
        return vc + esr * ic

    # During t_off (0 <= u <= t_off): i_C(u) = +dI/2 - (dI/t_off)*u
    # v_C(u) = (1/C) * (+dI/2 * u - (dI/(2*t_off)) * u^2)  [v_C(0) = v_C(t_off) = 0]
    def _v_off(u: float) -> float:
        ic = 0.5 * dI_L - (dI_L / t_off) * u
        vc = (0.5 * dI_L * u - 0.5 * (dI_L / t_off) * u * u) / C
        return vc + esr * ic

    t_star = max(0.0, min(t_on, t_on * (0.5 - (esr * C) / t_on)))
    u_star = max(0.0, min(t_off, t_off * (0.5 - (esr * C) / t_off)))
    samples = [_v_on(0.0), _v_on(t_star), _v_on(t_on), _v_off(0.0), _v_off(u_star), _v_off(t_off)]
    return float(max(samples) - min(samples))


def _solve_buck_boost(params: dict[str, Any]) -> dict[str, Any]:
    topology = str(_first_present(params, ("topology", "converter_type"), "buck")).lower().strip()
    if topology not in ("buck", "boost", "synchronous_buck", "synchronous_boost"):
        raise ValueError(f"Unsupported converter topology '{topology}'; expected 'buck' or 'boost'")
    is_buck = topology in ("buck", "synchronous_buck")
    topo_canon = "buck" if is_buck else "boost"

    v_in = _as_positive_float(_first_present(params, ("v_in_v", "Vin", "vin", "v_in")), "v_in_v")
    v_out = _as_positive_float(_first_present(params, ("v_out_v", "Vout", "vout", "v_out")), "v_out_v")

    if is_buck and v_out >= v_in:
        raise ValueError(f"Buck converter requires v_out_v ({v_out}) < v_in_v ({v_in})")
    if not is_buck and v_out <= v_in:
        raise ValueError(f"Boost converter requires v_out_v ({v_out}) > v_in_v ({v_in})")

    # Load current from i_out_a, p_out_w, or r_load_ohm
    i_out_raw = _first_present(params, ("i_out_a", "Iout", "iout", "i_out"))
    p_out_raw = _first_present(params, ("p_out_w", "Pout", "pout"))
    r_load_raw = _first_present(params, ("r_load_ohm", "Rload", "r_load"))
    if i_out_raw is not None:
        i_out = _as_positive_float(i_out_raw, "i_out_a")
    elif p_out_raw is not None:
        i_out = _as_positive_float(p_out_raw, "p_out_w") / v_out
    elif r_load_raw is not None:
        i_out = v_out / _as_positive_float(r_load_raw, "r_load_ohm")
    else:
        raise ValueError("Provide one of 'i_out_a', 'p_out_w', or 'r_load_ohm'")

    # Switching frequency
    if _first_present(params, ("f_sw_hz", "fsw_hz", "f_sw")) is not None:
        f_sw = _as_positive_float(_first_present(params, ("f_sw_hz", "fsw_hz", "f_sw")), "f_sw_hz")
    elif _first_present(params, ("f_sw_khz", "fsw_khz")) is not None:
        f_sw = _as_positive_float(_first_present(params, ("f_sw_khz", "fsw_khz")), "f_sw_khz") * 1e3
    else:
        raise ValueError("Provide 'f_sw_hz' (or 'f_sw_khz')")

    # Inductance
    if _first_present(params, ("inductance_h", "L_h", "L")) is not None:
        L = _as_positive_float(_first_present(params, ("inductance_h", "L_h", "L")), "inductance_h")
    elif _first_present(params, ("inductance_uh", "L_uh")) is not None:
        L = _as_positive_float(_first_present(params, ("inductance_uh", "L_uh")), "inductance_uh") * 1e-6
    else:
        raise ValueError("Provide 'inductance_h' (or 'inductance_uh')")

    # Capacitance (optional, default 47 uF if omitted? Better: explicit if given, else compute exact None)
    if _first_present(params, ("capacitance_f", "C_f", "C")) is not None:
        C: float | None = _as_positive_float(_first_present(params, ("capacitance_f", "C_f", "C")), "capacitance_f")
    elif _first_present(params, ("capacitance_uf", "C_uf")) is not None:
        C = _as_positive_float(_first_present(params, ("capacitance_uf", "C_uf")), "capacitance_uf") * 1e-6
    else:
        C = None

    # MOSFET & passive loss parameters
    r_dson_hs = _as_nonneg_float(_first_present(params, ("r_dson_hs_ohm", "rds_on_hs", "r_dson_ohm"), 0.010), "r_dson_hs_ohm")
    r_dson_ls = _as_nonneg_float(_first_present(params, ("r_dson_ls_ohm", "rds_on_ls", "r_dson_ohm"), 0.010), "r_dson_ls_ohm")
    t_rise = _as_nonneg_float(_first_present(params, ("t_rise_s", "tr_s"), 10e-9), "t_rise_s")
    t_fall = _as_nonneg_float(_first_present(params, ("t_fall_s", "tf_s"), 10e-9), "t_fall_s")
    r_dcr = _as_nonneg_float(_first_present(params, ("r_dcr_ohm", "r_l_ohm"), 0.0), "r_dcr_ohm")
    esr = _as_nonneg_float(_first_present(params, ("esr_ohm", "r_esr_ohm"), 0.0), "esr_ohm")
    q_g_hs = _as_nonneg_float(_first_present(params, ("q_g_hs_c",), 0.0), "q_g_hs_c")
    q_g_ls = _as_nonneg_float(_first_present(params, ("q_g_ls_c",), 0.0), "q_g_ls_c")
    v_gate = _as_nonneg_float(_first_present(params, ("v_gate_v",), 5.0), "v_gate_v")
    t_dead = _as_nonneg_float(_first_present(params, ("t_dead_s",), 0.0), "t_dead_s")
    v_f_body = _as_nonneg_float(_first_present(params, ("v_f_body_v",), 0.7), "v_f_body_v")
    p_ctrl = _as_nonneg_float(_first_present(params, ("p_ctrl_w",), 0.0), "p_ctrl_w")

    r_load = v_out / i_out
    p_out = v_out * i_out

    if is_buck:
        D = v_out / v_in
        dI_L = ((v_in - v_out) * D) / (L * f_sw)
        i_L_avg = i_out
        L_crit = ((1.0 - D) * v_out) / (2.0 * f_sw * i_out)
        i_L_peak = i_L_avg + 0.5 * dI_L
        i_L_min = i_L_avg - 0.5 * dI_L
        i_L_rms = math.sqrt(i_L_avg * i_L_avg + (dI_L * dI_L) / 12.0)

        if abs(L - L_crit) <= 1e-12 * max(L, L_crit):
            cond_mode = "BCM"
        elif L > L_crit:
            cond_mode = "CCM"
        else:
            cond_mode = "DCM"

        # DCM diode-emulated duty cycle (informative when L < L_crit)
        d_dcm: float | None = None
        if cond_mode == "DCM":
            d_dcm = math.sqrt((2.0 * L * f_sw * i_out * v_out) / (v_in * (v_in - v_out)))

        # Capacitor ripple
        if C is not None:
            v_rip_cap: float | None = dI_L / (8.0 * f_sw * C)
            v_rip_esr: float | None = dI_L * esr
            v_rip_exact: float | None = _exact_buck_ripple_v(dI_L, f_sw, D, C, esr)
            v_rip_sum: float | None = v_rip_cap + v_rip_esr
        else:
            v_rip_cap = None
            v_rip_esr = dI_L * esr if esr > 0.0 else None
            v_rip_exact = None
            v_rip_sum = None

        # Synchronous Buck MOSFET & passive losses
        i_hs_rms = math.sqrt(D * (i_L_rms ** 2))
        i_ls_rms = math.sqrt((1.0 - D) * (i_L_rms ** 2))
        p_cond_hs = (i_hs_rms ** 2) * r_dson_hs
        p_cond_ls = (i_ls_rms ** 2) * r_dson_ls
        p_sw_hs = 0.5 * v_in * (max(0.0, i_L_min) * t_rise + i_L_peak * t_fall) * f_sw
        p_sw_ls = 0.0  # ZVS soft-switched sync rectifier
        i_cap_rms = dI_L / math.sqrt(12.0)
        p_dcr = (i_L_rms ** 2) * r_dcr
        p_esr = (i_cap_rms ** 2) * esr
        p_gate = (q_g_hs + q_g_ls) * v_gate * f_sw
        p_dead = 2.0 * v_f_body * i_out * t_dead * f_sw
    else:
        D = 1.0 - (v_in / v_out)
        i_L_avg = i_out / (1.0 - D)
        dI_L = (v_in * D) / (L * f_sw)
        L_crit = (v_in * D * (1.0 - D)) / (2.0 * f_sw * i_out)
        i_L_peak = i_L_avg + 0.5 * dI_L
        i_L_min = i_L_avg - 0.5 * dI_L
        i_L_rms = math.sqrt(i_L_avg * i_L_avg + (dI_L * dI_L) / 12.0)

        if abs(L - L_crit) <= 1e-12 * max(L, L_crit):
            cond_mode = "BCM"
        elif L > L_crit:
            cond_mode = "CCM"
        else:
            cond_mode = "DCM"

        d_dcm = None
        if cond_mode == "DCM":
            # M = Vout/Vin = 0.5*(1 + sqrt(1 + 2*D^2*R_load/(L*f_sw))) => D = sqrt(2*L*f_sw*M*(M-1)/R_load)
            M_ratio = v_out / v_in
            d_dcm = math.sqrt((2.0 * L * f_sw * M_ratio * (M_ratio - 1.0)) / r_load)

        if C is not None:
            v_rip_cap = (i_out * D) / (f_sw * C)
            v_rip_esr = i_L_peak * esr
            v_rip_sum = v_rip_cap + v_rip_esr
            v_rip_exact = v_rip_sum
        else:
            v_rip_cap = None
            v_rip_esr = i_L_peak * esr if esr > 0.0 else None
            v_rip_sum = None
            v_rip_exact = None

        # Synchronous Boost: low-side main switch ON during D, high-side sync switch ON during (1-D)
        i_ls_rms = math.sqrt(D * (i_L_rms ** 2))
        i_hs_rms = math.sqrt((1.0 - D) * (i_L_rms ** 2))
        p_cond_ls = (i_ls_rms ** 2) * r_dson_ls
        p_cond_hs = (i_hs_rms ** 2) * r_dson_hs
        p_sw_ls = 0.5 * v_out * (max(0.0, i_L_min) * t_rise + i_L_peak * t_fall) * f_sw
        p_sw_hs = 0.0
        i_cap_rms = math.sqrt((i_out ** 2) * (D / (1.0 - D)) + (1.0 - D) * (dI_L ** 2) / 12.0)
        p_dcr = (i_L_rms ** 2) * r_dcr
        p_esr = (i_cap_rms ** 2) * esr
        p_gate = (q_g_hs + q_g_ls) * v_gate * f_sw
        p_dead = 2.0 * v_f_body * i_L_avg * t_dead * f_sw

    p_cond_total = p_cond_hs + p_cond_ls
    p_sw_total = p_sw_hs + p_sw_ls
    p_loss_total = p_cond_total + p_sw_total + p_dcr + p_esr + p_gate + p_dead + p_ctrl
    p_in = p_out + p_loss_total
    eta = p_out / p_in if p_in > 0.0 else 0.0

    return {
        "ok": True,
        "mode": "power_electronics_thermal",
        "op": "buck_boost",
        "topology": topo_canon,
        "v_in_v": v_in,
        "v_out_v": v_out,
        "i_out_a": i_out,
        "r_load_ohm": r_load,
        "f_sw_hz": f_sw,
        "inductance_h": L,
        "capacitance_f": C,
        "duty_cycle": D,
        "duty_cycle_dcm": d_dcm,
        "i_l_avg_a": i_L_avg,
        "delta_i_l_a": dI_L,
        "ripple_ratio_pct": (100.0 * dI_L / i_L_avg) if i_L_avg > 0.0 else None,
        "i_l_peak_a": i_L_peak,
        "i_l_min_a": i_L_min,
        "i_l_rms_a": i_L_rms,
        "l_crit_h": L_crit,
        "l_crit_uh": L_crit * 1e6,
        "conduction_mode": cond_mode,
        "in_ccm": cond_mode in ("CCM", "BCM"),
        "delta_v_out_v": v_rip_exact,
        "delta_v_cap_v": v_rip_cap,
        "delta_v_esr_v": v_rip_esr,
        "delta_v_sum_v": v_rip_sum,
        "delta_v_out_pct": (100.0 * v_rip_exact / v_out) if v_rip_exact is not None else None,
        "losses_w": {
            "mosfet_conduction_hs_w": p_cond_hs,
            "mosfet_conduction_ls_w": p_cond_ls,
            "mosfet_conduction_total_w": p_cond_total,
            "mosfet_switching_hs_w": p_sw_hs,
            "mosfet_switching_ls_w": p_sw_ls,
            "mosfet_switching_total_w": p_sw_total,
            "inductor_dcr_w": p_dcr,
            "capacitor_esr_w": p_esr,
            "gate_drive_w": p_gate,
            "dead_time_w": p_dead,
            "controller_w": p_ctrl,
            "total_loss_w": p_loss_total,
        },
        "p_out_w": p_out,
        "p_in_w": p_in,
        "efficiency": eta,
        "efficiency_pct": 100.0 * eta,
    }


def _solve_ipc2221_trace(params: dict[str, Any]) -> dict[str, Any]:
    layer = str(_first_present(params, ("layer", "layer_type"), "external")).lower().strip()
    if layer in ("external", "outer", "surface", "top", "bottom"):
        layer = "external"
        k_ipc = 0.048
    elif layer in ("internal", "inner"):
        layer = "internal"
        k_ipc = 0.024
    else:
        raise ValueError(f"Unsupported PCB layer '{layer}'; expected 'external' or 'internal'")

    b_ipc = 0.44
    c_ipc = 0.725

    t_ambient = _as_finite_float(_first_present(params, ("t_ambient_c", "ambient_c"), 25.0), "t_ambient_c")
    temp_rise = _as_positive_float(_first_present(params, ("temp_rise_c", "delta_t_c"), 10.0), "temp_rise_c")

    # Copper thickness
    if _first_present(params, ("thickness_mil",)) is not None:
        t_mil = _as_positive_float(params["thickness_mil"], "thickness_mil")
        copper_oz = t_mil / _MIL_PER_OZ_COPPER
    elif _first_present(params, ("thickness_mm",)) is not None:
        t_mm = _as_positive_float(params["thickness_mm"], "thickness_mm")
        t_mil = t_mm / _MM_PER_MIL
        copper_oz = t_mil / _MIL_PER_OZ_COPPER
    else:
        copper_oz = _as_positive_float(_first_present(params, ("copper_oz", "oz"), 1.0), "copper_oz")
        t_mil = copper_oz * _MIL_PER_OZ_COPPER

    # Trace length (default 100 mm if omitted, or exact user value)
    if _first_present(params, ("trace_length_mm", "length_mm")) is not None:
        length_mm = _as_positive_float(_first_present(params, ("trace_length_mm", "length_mm")), "trace_length_mm")
    elif _first_present(params, ("trace_length_in", "length_in")) is not None:
        length_mm = _as_positive_float(_first_present(params, ("trace_length_in", "length_in")), "trace_length_in") * 25.4
    elif _first_present(params, ("trace_length_m", "length_m")) is not None:
        length_mm = _as_positive_float(_first_present(params, ("trace_length_m", "length_m")), "trace_length_m") * 1000.0
    else:
        length_mm = 100.0
    length_m = length_mm * 1e-3

    # Optional explicit width (for analyzing an existing trace)
    explicit_w_mil: float | None = None
    if _first_present(params, ("trace_width_mil", "width_mil")) is not None:
        explicit_w_mil = _as_positive_float(_first_present(params, ("trace_width_mil", "width_mil")), "trace_width_mil")
    elif _first_present(params, ("trace_width_mm", "width_mm")) is not None:
        explicit_w_mil = _as_positive_float(_first_present(params, ("trace_width_mm", "width_mm")), "trace_width_mm") / _MM_PER_MIL

    current_raw = _first_present(params, ("current_a", "I_a", "current"))
    if current_raw is None and explicit_w_mil is None:
        raise ValueError("Provide 'current_a' (and/or 'trace_width_mm' / 'trace_width_mil')")

    if current_raw is not None:
        current_a = _as_positive_float(current_raw, "current_a")
        req_area_mil2 = (current_a / (k_ipc * (temp_rise ** b_ipc))) ** (1.0 / c_ipc)
        req_width_mil = req_area_mil2 / t_mil
        req_width_mm = req_width_mil * _MM_PER_MIL
    else:
        assert explicit_w_mil is not None
        req_area_mil2 = explicit_w_mil * t_mil
        req_width_mil = explicit_w_mil
        req_width_mm = explicit_w_mil * _MM_PER_MIL
        current_a = k_ipc * (temp_rise ** b_ipc) * (req_area_mil2 ** c_ipc)

    # Actual trace geometry used for resistance / voltage drop
    actual_width_mil = explicit_w_mil if explicit_w_mil is not None else req_width_mil
    actual_width_mm = actual_width_mil * _MM_PER_MIL
    actual_area_mil2 = actual_width_mil * t_mil
    actual_area_m2 = actual_area_mil2 * (_M_PER_MIL ** 2)

    max_ampacity_a = k_ipc * (temp_rise ** b_ipc) * (actual_area_mil2 ** c_ipc)
    actual_temp_rise_c = (current_a / (k_ipc * (actual_area_mil2 ** c_ipc))) ** (1.0 / b_ipc)
    t_op_c = t_ambient + actual_temp_rise_c
    rho_op = _COPPER_RHO_20C * (1.0 + _COPPER_ALPHA_20C * (t_op_c - 20.0))
    r_trace_ohm = rho_op * length_m / actual_area_m2
    v_drop_v = current_a * r_trace_ohm
    p_loss_w = (current_a ** 2) * r_trace_ohm

    return {
        "ok": True,
        "mode": "power_electronics_thermal",
        "op": "ipc2221_trace",
        "layer": layer,
        "ipc2221_constants": {"k": k_ipc, "b": b_ipc, "c": c_ipc},
        "current_a": current_a,
        "t_ambient_c": t_ambient,
        "allowable_temp_rise_c": temp_rise,
        "actual_temp_rise_c": actual_temp_rise_c,
        "operating_temp_c": t_op_c,
        "copper_oz": copper_oz,
        "copper_thickness_mil": t_mil,
        "copper_thickness_mm": t_mil * _MM_PER_MIL,
        "required_area_mil2": req_area_mil2,
        "required_width_mil": req_width_mil,
        "required_width_mm": req_width_mm,
        "evaluated_width_mil": actual_width_mil,
        "evaluated_width_mm": actual_width_mm,
        "evaluated_area_mil2": actual_area_mil2,
        "max_ampacity_at_temp_rise_a": max_ampacity_a,
        "trace_length_mm": length_mm,
        "copper_resistivity_ohm_m": rho_op,
        "resistance_ohm": r_trace_ohm,
        "voltage_drop_v": v_drop_v,
        "power_loss_w": p_loss_w,
        "ampacity_pass": current_a <= max_ampacity_a * (1.0 + 1e-12),
    }


def _breaker_analysis(
    i_wall_a: float,
    line_v: float,
    pf: float,
    breaker_a: float,
    cont_factor: float = 0.80,
) -> dict[str, Any]:
    cont_limit_a = breaker_a * cont_factor
    cont_limit_w = cont_limit_a * line_v * pf
    rated_limit_w = breaker_a * line_v * pf
    headroom_rated_a = breaker_a - i_wall_a
    headroom_cont_a = cont_limit_a - i_wall_a
    if i_wall_a > breaker_a:
        status = "FAIL"
    elif i_wall_a > cont_limit_a:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "breaker_rated_a": breaker_a,
        "continuous_limit_factor": cont_factor,
        "continuous_limit_a": cont_limit_a,
        "continuous_limit_w": cont_limit_w,
        "rated_limit_w": rated_limit_w,
        "wall_current_a": i_wall_a,
        "headroom_rated_a": headroom_rated_a,
        "headroom_continuous_80pct_a": headroom_cont_a,
        "utilization_rated_pct": 100.0 * i_wall_a / breaker_a,
        "utilization_continuous_pct": 100.0 * i_wall_a / cont_limit_a,
        "status": status,
    }


def _solve_workstation_power_thermal(params: dict[str, Any]) -> dict[str, Any]:
    # GPU power caps (supports uniform gpu_count + gpu_power_cap_w OR heterogeneous list gpu_power_caps_w)
    if params.get("gpu_power_caps_w") is not None:
        gpu_caps_arr = _as_1d_float_array(params["gpu_power_caps_w"], "gpu_power_caps_w", min_len=0, max_len=_MAX_GPUS)
        if np.any(gpu_caps_arr < 0.0):
            raise ValueError("All GPU power caps must be >= 0 W")
        gpu_caps = [float(x) for x in gpu_caps_arr]
    else:
        gpu_count = _as_strict_int(params.get("gpu_count", 1), "gpu_count")
        if gpu_count < 0 or gpu_count > _MAX_GPUS:
            raise ValueError(f"gpu_count must be in [0, {_MAX_GPUS}], got {gpu_count}")
        gpu_cap = _as_nonneg_float(_first_present(params, ("gpu_power_cap_w", "gpu_tdp_w"), 0.0), "gpu_power_cap_w")
        gpu_caps = [gpu_cap] * gpu_count

    # Host subsystem DC powers
    if params.get("cpu_power_w") is not None:
        cpu_power_w = _as_nonneg_float(params["cpu_power_w"], "cpu_power_w")
    elif params.get("cpu_count") is not None and params.get("cpu_power_each_w") is not None:
        cpu_count = _as_strict_int(params["cpu_count"], "cpu_count")
        if cpu_count < 0 or cpu_count > 16:
            raise ValueError(f"cpu_count out of range [0, 16]: {cpu_count}")
        cpu_power_w = cpu_count * _as_nonneg_float(params["cpu_power_each_w"], "cpu_power_each_w")
    else:
        cpu_power_w = 0.0

    ram_power_w = _as_nonneg_float(_first_present(params, ("ram_power_w", "memory_power_w"), 0.0), "ram_power_w")
    nvme_power_w = _as_nonneg_float(_first_present(params, ("nvme_power_w", "storage_power_w"), 0.0), "nvme_power_w")
    fans_power_w = _as_nonneg_float(_first_present(params, ("fans_power_w", "cooling_power_w"), 0.0), "fans_power_w")
    misc_power_w = _as_nonneg_float(_first_present(params, ("motherboard_misc_power_w", "misc_power_w", "other_power_w"), 0.0), "misc_power_w")

    gpu_total_w = sum(gpu_caps)
    host_total_w = cpu_power_w + ram_power_w + nvme_power_w + fans_power_w + misc_power_w
    total_dc_w = gpu_total_w + host_total_w

    # PSU & AC line parameters
    psu_eff = _as_positive_float(_first_present(params, ("psu_efficiency", "eta_psu"), 0.90), "psu_efficiency")
    if psu_eff > 1.0:
        raise ValueError(f"psu_efficiency must be in (0, 1.0], got {psu_eff}")
    line_v = _as_positive_float(_first_present(params, ("line_voltage_v", "ac_voltage_v", "v_line_v"), 120.0), "line_voltage_v")
    pf = _as_positive_float(_first_present(params, ("power_factor", "pf"), 1.0), "power_factor")
    if pf > 1.0:
        raise ValueError(f"power_factor must be in (0, 1.0], got {pf}")
    cont_factor = _as_positive_float(params.get("continuous_limit_factor", 0.80), "continuous_limit_factor")
    if cont_factor > 1.0:
        raise ValueError(f"continuous_limit_factor must be in (0, 1.0], got {cont_factor}")

    psu_rated_raw = _first_present(params, ("psu_rated_w", "psu_capacity_w"), None)
    psu_rated_w = _as_positive_float(psu_rated_raw, "psu_rated_w") if psu_rated_raw is not None else None
    psu_warn_pct = _as_positive_float(params.get("psu_warn_utilization_pct", 85.0), "psu_warn_utilization_pct")

    wall_ac_w = total_dc_w / psu_eff
    psu_loss_w = wall_ac_w - total_dc_w
    wall_apparent_va = wall_ac_w / pf
    wall_current_a = wall_apparent_va / line_v

    # PSU headroom evaluation
    psu_eval: dict[str, Any] = {
        "psu_efficiency": psu_eff,
        "psu_rated_dc_w": psu_rated_w,
        "dc_load_w": total_dc_w,
        "psu_heat_loss_w": psu_loss_w,
        "psu_headroom_dc_w": (psu_rated_w - total_dc_w) if psu_rated_w is not None else None,
        "psu_utilization_pct": (100.0 * total_dc_w / psu_rated_w) if psu_rated_w is not None else None,
        "status": "PASS",
    }
    if psu_rated_w is not None:
        util = 100.0 * total_dc_w / psu_rated_w
        if total_dc_w > psu_rated_w:
            psu_eval["status"] = "FAIL"
        elif util > psu_warn_pct:
            psu_eval["status"] = "WARN"
        else:
            psu_eval["status"] = "PASS"

    # Circuit breaker checks: always compute 15A and 20A (plus custom breaker_amps if specified)
    breaker_15a = _breaker_analysis(wall_current_a, line_v, pf, 15.0, cont_factor)
    breaker_20a = _breaker_analysis(wall_current_a, line_v, pf, 20.0, cont_factor)
    primary_breaker_a = _as_positive_float(params.get("breaker_amps", 15.0), "breaker_amps")
    primary_breaker = _breaker_analysis(wall_current_a, line_v, pf, primary_breaker_a, cont_factor)

    # Built-in 120V vs 240V AC comparison
    i_120v = wall_apparent_va / 120.0
    i_240v = wall_apparent_va / 240.0
    voltage_comparison = {
        "120V": {
            "line_voltage_v": 120.0,
            "wall_current_a": i_120v,
            "breaker_15a": _breaker_analysis(i_120v, 120.0, pf, 15.0, cont_factor),
            "breaker_20a": _breaker_analysis(i_120v, 120.0, pf, 20.0, cont_factor),
        },
        "240V": {
            "line_voltage_v": 240.0,
            "wall_current_a": i_240v,
            "breaker_15a": _breaker_analysis(i_240v, 240.0, pf, 15.0, cont_factor),
            "breaker_20a": _breaker_analysis(i_240v, 240.0, pf, 20.0, cont_factor),
        },
    }

    # Thermal resistance network per GPU: T_j = T_intake + P_gpu * (R_jc + R_cs + R_sa)
    t_ambient = _as_finite_float(_first_present(params, ("t_ambient_c", "T_a", "ambient_c"), 25.0), "t_ambient_c")
    r_jc = _as_nonneg_float(_first_present(params, ("r_theta_jc_c_per_w", "R_theta_JC", "r_jc"), 0.05), "r_theta_jc_c_per_w")
    r_cs = _as_nonneg_float(_first_present(params, ("r_theta_cs_c_per_w", "R_theta_CS", "r_cs"), 0.05), "r_theta_cs_c_per_w")
    r_sa = _as_nonneg_float(_first_present(params, ("r_theta_sa_c_per_w", "R_theta_SA", "r_sa"), 0.20), "r_theta_sa_c_per_w")
    r_ja = r_jc + r_cs + r_sa

    delta_t_chassis = _as_nonneg_float(params.get("delta_t_chassis_c", 0.0), "delta_t_chassis_c")
    airflow_cfm_raw = params.get("airflow_cfm")
    chassis_bulk_air_rise_c: float | None = None
    if airflow_cfm_raw is not None:
        cfm = _as_positive_float(airflow_cfm_raw, "airflow_cfm")
        # Standard sea-level dry air (25 C): rho*cp = 1.184 kg/m^3 * 1005 J/(kg*K) = 1190 J/(m^3*K)
        # 1 CFM = 4.7194745e-4 m^3/s  =>  rho*cp*CFM = 0.5616 W/K  =>  dT_K = P_W / (0.5616 * CFM) = 1.7806 * P_W / CFM
        chassis_bulk_air_rise_c = (total_dc_w / (0.5616 * cfm))

    t_intake = t_ambient + delta_t_chassis
    t_j_max = _as_finite_float(_first_present(params, ("t_j_max_c", "tj_max_c"), 83.0), "t_j_max_c")
    t_j_warn_margin = _as_nonneg_float(params.get("t_j_warn_margin_c", 10.0), "t_j_warn_margin_c")

    per_gpu_thermal: list[dict[str, Any]] = []
    worst_tj: float | None = None
    worst_thermal_status = "PASS"
    rank_map = {"PASS": 0, "WARN": 1, "FAIL": 2}

    for idx, p_gpu in enumerate(gpu_caps):
        t_sink = t_intake + p_gpu * r_sa
        t_case = t_sink + p_gpu * r_cs
        t_j = t_case + p_gpu * r_jc
        margin_c = t_j_max - t_j
        if t_j > t_j_max:
            g_status = "FAIL"
        elif margin_c < t_j_warn_margin:
            g_status = "WARN"
        else:
            g_status = "PASS"
        if rank_map[g_status] > rank_map[worst_thermal_status]:
            worst_thermal_status = g_status
        if worst_tj is None or t_j > worst_tj:
            worst_tj = t_j
        per_gpu_thermal.append({
            "gpu_index": idx,
            "power_cap_w": p_gpu,
            "t_intake_c": t_intake,
            "t_sink_c": t_sink,
            "t_case_c": t_case,
            "t_j_c": t_j,
            "delta_t_ja_c": p_gpu * r_ja,
            "t_j_max_c": t_j_max,
            "thermal_headroom_c": margin_c,
            "status": g_status,
        })

    # Overall verdict: worst across PSU, primary breaker, and GPU thermal
    statuses = [psu_eval["status"], primary_breaker["status"], worst_thermal_status]
    overall_status = max(statuses, key=lambda s: rank_map[s])

    return {
        "ok": True,
        "mode": "power_electronics_thermal",
        "op": "workstation_power_thermal",
        "dc_power_breakdown_w": {
            "gpu_count": len(gpu_caps),
            "gpu_power_caps_w": gpu_caps,
            "gpu_total_w": gpu_total_w,
            "cpu_power_w": cpu_power_w,
            "ram_power_w": ram_power_w,
            "nvme_power_w": nvme_power_w,
            "fans_power_w": fans_power_w,
            "misc_power_w": misc_power_w,
            "host_total_w": host_total_w,
            "total_dc_w": total_dc_w,
        },
        "ac_wall_power": {
            "line_voltage_v": line_v,
            "power_factor": pf,
            "psu_efficiency": psu_eff,
            "wall_ac_power_w": wall_ac_w,
            "wall_apparent_power_va": wall_apparent_va,
            "wall_ac_current_a": wall_current_a,
            "psu_heat_loss_w": psu_loss_w,
        },
        "psu_budget": psu_eval,
        "breaker_primary": primary_breaker,
        "breaker_15a": breaker_15a,
        "breaker_20a": breaker_20a,
        "line_voltage_comparison": voltage_comparison,
        "thermal": {
            "t_ambient_c": t_ambient,
            "delta_t_chassis_c": delta_t_chassis,
            "t_intake_c": t_intake,
            "chassis_bulk_air_rise_c": chassis_bulk_air_rise_c,
            "r_theta_jc_c_per_w": r_jc,
            "r_theta_cs_c_per_w": r_cs,
            "r_theta_sa_c_per_w": r_sa,
            "r_theta_ja_c_per_w": r_ja,
            "t_j_max_c": t_j_max,
            "t_j_warn_margin_c": t_j_warn_margin,
            "max_gpu_t_j_c": worst_tj,
            "min_thermal_headroom_c": (t_j_max - worst_tj) if worst_tj is not None else None,
            "thermal_status": worst_thermal_status,
            "per_gpu": per_gpu_thermal,
        },
        "overall_status": overall_status,
    }


def solve_power_electronics_thermal(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3 dispatcher: Buck/Boost Converter, IPC-2221 Trace, Workstation Power/Thermal."""
    op = str(params.get("op", "")).lower().strip()
    if op in ("buck_boost", "buck", "boost", "synchronous_buck", "synchronous_boost", "dcdc"):
        if op in ("buck", "boost", "synchronous_buck", "synchronous_boost") and "topology" not in params:
            params = {**params, "topology": op}
        return _solve_buck_boost(params)
    if op in ("ipc2221_trace", "ipc2221", "pcb_trace", "trace_width"):
        return _solve_ipc2221_trace(params)
    if op in ("workstation_power_thermal", "workstation", "gpu_power_thermal", "psu_thermal"):
        return _solve_workstation_power_thermal(params)
    return {
        "ok": False,
        "error": (
            f"Unknown power_electronics_thermal op '{op}'; expected one of: "
            "buck_boost, ipc2221_trace, workstation_power_thermal"
        ),
    }


# ===========================================================================
# Unified Dispatchers (matching Tools #15-#20 contracts)
# ===========================================================================
def tool_circuit_spice_control_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "mna_dc_ac_spice":
            return _to_json_safe(solve_mna_dc_ac_spice(params))
        if m == "state_space_lqr_control":
            return _to_json_safe(solve_state_space_lqr_control(params))
        if m == "power_electronics_thermal":
            return _to_json_safe(solve_power_electronics_thermal(params))
        return {
            "ok": False,
            "error": (
                f"Unknown circuit_spice_control_oracle mode '{mode}'; expected one of: "
                "mna_dc_ac_spice, state_space_lqr_control, power_electronics_thermal"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_circuit_spice_control_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_circuit_spice_control_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
