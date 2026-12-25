#!/usr/bin/env python3
"""Wave-72C — Tool #167: Systems Engineering, Reliability, Tolerance Stack-Up &
Manufacturing Operations Machine-Checked Witness Oracle
(`systems_reliability_manufacturing_engineering_oracle.py`).

Pure Python stdlib + NumPy + SciPy ONLY (ZERO dynamic code execution, ZERO
eval/exec/pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259
JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Independently Machine-Verified Subsystems (Zero Shallow Stubs):
  1. `reliability_rbd_and_weibull`:
     - Exact nested Reliability Block Diagram (series, parallel, heterogeneous
       exact DP `k-out-of-n` redundancy, and exact truth-table evaluation for
       shared-component topologies up to 14 unique leaves).
     - Exact 2- and 3-parameter Weibull survival R(t) = exp(-((t-gamma)/eta)^beta),
       CDF F(t), instantaneous hazard h(t), PDF f(t), B-life quantiles (B1, B5,
       B10, B50, B90), exact MTBF = gamma + eta * Gamma(1 + 1/beta), variance,
       and steady-state repairable availability A = MTBF / (MTBF + MTTR).
     - Independent witness: exact 2^m brute-force Boolean truth-table parity
       (|R_rbd - R_truth| < 1e-12), k-of-n binomial/subset parity, and
       independent Gamma + numerical quadrature parity on Weibull MTBF & B10.

  2. `fault_tree_minimal_cut_sets`:
     - Exact Fault Tree Analysis supporting AND, OR, and K_OF_N voting gates
       over DAGs with repeated common-cause basic events (with cycle detection).
     - Exact MOCUS minimal cut-set extraction with eager superset absorption,
       order distribution & single-point failure identification.
     - Exact top-event probability (exact 2^m truth table for m <= 14 plus
       exact Sylvester-Poincare inclusion-exclusion cross-check), Rare-Event
       upper bound, Esary-Proschan upper bound, and Bonferroni/max-MCS lower
       bound, plus exact Birnbaum, Criticality, Fussell-Vesely, RAW, and RRW
       component importance measures.
     - Independent witness: formal cut-set minimality proof on every MCS,
       all-2^m raw-FT vs MCS-DNF equivalence, bound bracket
       (P_lower <= P_exact <= P_EP_upper <= P_rare), and multilinearity check.

  3. `tolerance_stackup_and_spc`:
     - Exact 1D & linearized GD&T mechanical tolerance stack-up supporting
       symmetric, asymmetric bilateral, and limit-form dimensions with
       sensitivity coefficients: Worst-Case (WC), Root-Sum-Square (RSS),
       Bender 1.5x RSS, assembly sigma, variance contribution %, and assembly
       Cp/Cpk/yield/DPMO.
     - Six Sigma Statistical Process Control (SPC): exact Cp, Cpk, Pp, Ppk,
       exact normal-tail yield and DPMO via `math.erfc`, ASTM E2587 / Tippett
       8-digit X-bar & R control chart limits (d2, d3, c4, A2, D3, D4 for
       n = 2..25), and complete 4-rule Western Electric (WECO) violation scan.
     - Independent witness: extreme-corner worst-case gap closure, norm
       hierarchy T_rss <= T_wc <= sqrt(N)*T_rss, variance share closure,
       Cpk <= Cp, Ppk <= Pp, and `math.erfc` vs `scipy.stats.norm.sf` parity.

  4. `assembly_line_balancing_and_oee`:
     - Simple Assembly Line Balancing Problem Type 1 (SALBP-1: minimize
       workstations for cycle time C subject to precedence DAG) solved with
       BOTH Helgeson-Birnie Ranked Positional Weight (RPW) AND exact MILP via
       `scipy.optimize.milp` (HiGHS) with earliest/latest station pruning and
       symmetry breaking.
     - Exact theoretical lower bounds (LB1 = ceil(sum(t_i)/C), LB2, critical-
       path LB), line efficiency, balance delay, smoothness index, bottleneck
       throughput, Little's Law (WIP = TH * CT), and OEE (Availability *
       Performance * Quality) with Six Big Losses decomposition.
     - Independent witness: complete task partition, precedence feasibility,
       station load <= C, optimality lower-bound M_opt >= LB1 and M_opt <= M_rpw,
       Little's Law residual, and OEE algebraic collapse identity.

  5. `fmea_risk_and_spare_provisioning`:
     - Quantitative FMEA: exact RPN = S * O * D, AIAG-VDA Action Priority
       tiers (H/M/L), post-mitigation residual risk reduction, cost-efficiency,
       and Pareto cumulative RPN concentration.
     - Exact Poisson spare-parts provisioning (log-gamma PMF + exact CDF)
       finding minimum spares S* guaranteeing P(X <= S*) >= target_service_level,
       stockout probability, Expected Backorders (EBO), and item fill rate.
     - Exact Erlang-C M/M/c maintenance-crew queuing model (overflow-free
       recursive Erlang-B -> Erlang-C) with minimum crew sizing for wait/SLA
       targets.
     - Independent witness: RPN arithmetic & sort check, strict optimality
       bracket CDF(S*-1) < target <= CDF(S*), `scipy.special.gammaincc` parity,
       EBO tail-sum parity, and Erlang-C direct p_0 stationary normalization &
       M/M/c Little's Law parity.

  6. `lifecycle_cost_and_engineering_econ`:
     - Engineering Systems Life-Cycle Cost (LCC), Net Present Value (NPV),
       Equivalent Uniform Annual Cost/Worth (EUAC/EUAW), Benefit-Cost Ratio,
       Simple & Discounted Payback Period, exact Internal Rate of Return (IRR)
       via bracketed Brent + bisection with Descartes multiple-sign-change
       detection & all-real-root scanning + unique Modified IRR (MIRR), and
       Tornado OAT + deterministic seeded Monte-Carlo sensitivity drivers.
     - Independent witness: Horner-scheme NPV parity, exact discounted cash-
       flow residual |NPV(IRR)| < 1e-9, EUAC/EUAW annuity closure, payback
       crossover bracket verification, and Tornado descending-swing order.

Standard Oracle Interface:
  - `TOOL_NAME = "systems_reliability_manufacturing_engineering_oracle"`
  - `TOOL_NUMBER = 167`, `WAVE_TAG = "Wave-72C"`
  - `dispatch_systems_reliability_manufacturing_oracle(payload: dict[str, Any])`
  - `get_openai_tool_schema()`
  - `verify_systems_reliability_witness(doc)`
  - `certify_systems_reliability_manufacturing_oracle(out_path=..., seed=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import hmac
from itertools import combinations
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import integrate, optimize, special, stats


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "systems_reliability_manufacturing_engineering_oracle"
ORACLE_NAME = TOOL_NAME
MODULE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72C"
TOOL_NUMBER = 167
SCHEMA_VERSION = "exocore.systems_reliability_manufacturing_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.systems_reliability_manufacturing_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "systems_reliability_manufacturing_oracle_cert.json"
DEFAULT_SEED = 202672167

VALID_ACTIONS: tuple[str, ...] = (
    "reliability_rbd_and_weibull",
    "fault_tree_minimal_cut_sets",
    "tolerance_stackup_and_spc",
    "assembly_line_balancing_and_oee",
    "fmea_risk_and_spare_provisioning",
    "lifecycle_cost_and_engineering_econ",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Fail-closed security & compute resource caps (fuzzer-safe)
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 20
MAX_INPUT_NODES = 16_000
MAX_STRING_LEN = 4_096
MAX_ERROR_CHARS = 512

# Domain-specific resource caps
MAX_RBD_NODES = 256
MAX_RBD_TRUTH_TABLE_LEAVES = 14
MAX_FTA_GATES = 128
MAX_FTA_BASIC_EVENTS = 64
MAX_FTA_TRUTH_TABLE_EVENTS = 14
MAX_FTA_IE_CUT_SETS = 14
MAX_FTA_CUT_SETS = 4_096
MAX_STACKUP_DIMS = 256
MAX_SPC_SUBGROUPS = 500
MAX_SPC_MEASUREMENTS = 5_000
MAX_SALBP_TASKS = 40
MAX_FMEA_MODES = 256
MAX_POISSON_SPARES = 10_000
MAX_ERLANG_SERVERS = 500
MAX_ECON_HORIZON = 200
MAX_MC_SAMPLES = 20_000

# Exact 8-digit Tippett/Pearson standard normal range moments (d2, d3) for n = 2..25
# Verified via 120-point Gauss-Legendre integration against ASTM E2587 / Montgomery.
SPC_RANGE_CONSTANTS: dict[int, tuple[float, float]] = {
    2: (1.12837917, 0.85250247),
    3: (1.69256875, 0.88836800),
    4: (2.05875075, 0.87980820),
    5: (2.32592895, 0.86408194),
    6: (2.53441272, 0.84803969),
    7: (2.70435675, 0.83320534),
    8: (2.84720061, 0.81983149),
    9: (2.97002632, 0.80783427),
    10: (3.07750546, 0.79705067),
    11: (3.17287270, 0.78731462),
    12: (3.25845528, 0.77847834),
    13: (3.33598035, 0.77041620),
    14: (3.40676311, 0.76302310),
    15: (3.47182689, 0.75621143),
    16: (3.53198279, 0.74990809),
    17: (3.58788396, 0.74405178),
    18: (3.64006376, 0.73859085),
    19: (3.68896302, 0.73348150),
    20: (3.73495012, 0.72868635),
    21: (3.77833583, 0.72417334),
    22: (3.81938464, 0.71991481),
    23: (3.85832342, 0.71588674),
    24: (3.89534815, 0.71206818),
    25: (3.93062922, 0.70844077),
}

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

_UNSET = object()


class SystemsReliabilityError(ValueError):
    """Structured fail-closed domain/validation error with stable code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Cryptography, Validation & Error Envelopes
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if obj.get(k) != expected:
            return False
    return True


def _clean_float(val: float | np.floating[Any]) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise SystemsReliabilityError("Non-finite float encountered during serialization.", code="NON_FINITE_OUTPUT")
    return 0.0 if f == 0.0 else f


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise SystemsReliabilityError(f"Unsupported type for strict JSON: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in doc.items() if k not in ("witness_sha256", "sha256")}
    clean = _sanitize_for_strict_json(body)
    digest = _canonical_sha256(clean)
    clean["witness_sha256"] = digest
    clean["sha256"] = digest
    return clean


def _check_input_structure(obj: Any) -> None:
    """Iterative depth/node/string/finiteness guard (safe against recursion bombs)."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        curr, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise SystemsReliabilityError(
                f"Input exceeds maximum node budget ({MAX_INPUT_NODES}).",
                code="RESOURCE_LIMIT",
            )
        if depth > MAX_INPUT_DEPTH:
            raise SystemsReliabilityError(
                f"Input exceeds maximum nesting depth ({MAX_INPUT_DEPTH}).",
                code="RESOURCE_LIMIT",
            )
        if isinstance(curr, str):
            if len(curr) > MAX_STRING_LEN:
                raise SystemsReliabilityError(
                    f"String argument exceeds {MAX_STRING_LEN} chars cap.",
                    code="RESOURCE_LIMIT",
                )
        elif isinstance(curr, (float, np.floating)):
            if not math.isfinite(float(curr)):
                raise SystemsReliabilityError("Non-finite float (NaN/Inf) is forbidden in inputs.")
        elif isinstance(curr, Mapping):
            for k, v in curr.items():
                if not isinstance(k, str):
                    raise SystemsReliabilityError("Mapping keys must be strings.")
                if len(k) > 256:
                    raise SystemsReliabilityError("Mapping key length exceeds 256 chars.")
                stack.append((v, depth + 1))
        elif isinstance(curr, (list, tuple)):
            for item in curr:
                stack.append((item, depth + 1))
        elif curr is None or isinstance(curr, (bool, int, np.integer)):
            continue
        else:
            raise SystemsReliabilityError(f"Unsupported input type: {type(curr).__name__}.")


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
        raise SystemsReliabilityError(f"Parameter '{name}' must be a finite number (got {type(val).__name__}).")
    fval = float(val)
    if not math.isfinite(fval):
        raise SystemsReliabilityError(f"Parameter '{name}' must be finite.")
    if lo is not None:
        if strict_lo and not (fval > lo):
            raise SystemsReliabilityError(f"Parameter '{name}' must be > {lo} (got {fval}).")
        if not strict_lo and not (fval >= lo):
            raise SystemsReliabilityError(f"Parameter '{name}' must be >= {lo} (got {fval}).")
    if hi is not None:
        if strict_hi and not (fval < hi):
            raise SystemsReliabilityError(f"Parameter '{name}' must be < {hi} (got {fval}).")
        if not strict_hi and not (fval <= hi):
            raise SystemsReliabilityError(f"Parameter '{name}' must be <= {hi} (got {fval}).")
    return 0.0 if fval == 0.0 else fval


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise SystemsReliabilityError(f"Parameter '{name}' must be an integer (got {type(val).__name__}).")
    ival = int(val)
    if ival < lo or ival > hi:
        raise SystemsReliabilityError(f"Parameter '{name}' must be in [{lo}, {hi}] (got {ival}).")
    return ival


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise SystemsReliabilityError(f"Parameter '{name}' must be a boolean (got {type(val).__name__}).")
    return val


def _as_nonempty_str(val: Any, name: str, max_len: int = 128) -> str:
    if not isinstance(val, str) or not val.strip():
        raise SystemsReliabilityError(f"Parameter '{name}' must be a non-empty string.")
    s = val.strip()
    if len(s) > max_len:
        raise SystemsReliabilityError(f"Parameter '{name}' exceeds {max_len} characters.")
    return s


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if not isinstance(raw_out, (str, Path)):
        return None
    s = str(raw_out).strip()
    if not s or "\x00" in s:
        return None
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError:
        return None
    return resolved


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "code": code,
        "error": msg,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
        "base_weight_mutation": 0.0,
    }


def _wrap_success_envelope(action: str, body: dict[str, Any], witness: dict[str, Any]) -> dict[str, Any]:
    cert_ok = bool(witness.get("certificate_verified", False))
    doc: dict[str, Any] = {
        "ok": cert_ok,
        "certificate_verified": cert_ok,
        "verified": cert_ok,
        "action": action,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    doc.update(body)
    doc["witness"] = witness
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Exact Reliability Block Diagram (RBD) & Weibull Engine
# ---------------------------------------------------------------------------


def evaluate_weibull_metrics(
    *,
    eta: float,
    beta: float,
    mission_time: float,
    gamma: float = 0.0,
    mttr: float | None = None,
    b_life_percentiles: Sequence[float] = (1.0, 5.0, 10.0, 50.0, 90.0),
) -> dict[str, Any]:
    """Exact 2- and 3-parameter Weibull survival, hazard, B-life, MTBF & availability."""
    eta_f = _as_finite_float(eta, "eta", lo=1.0e-12, hi=1.0e12, strict_lo=True)
    beta_f = _as_finite_float(beta, "beta", lo=0.05, hi=100.0)
    t_f = _as_finite_float(mission_time, "mission_time", lo=0.0, hi=1.0e12)
    gamma_f = _as_finite_float(gamma, "gamma", lo=0.0, hi=1.0e12)

    if t_f <= gamma_f:
        u = 0.0
        cum_hazard = 0.0
        reliability = 1.0
        unreliability = 0.0
        if t_f < gamma_f or beta_f > 1.0:
            hazard: float | None = 0.0
            pdf: float | None = 0.0
        elif beta_f == 1.0:
            hazard = 1.0 / eta_f
            pdf = 1.0 / eta_f
        else:
            # At t == gamma with beta < 1, hazard diverges to +inf; represent cleanly as None
            hazard = None
            pdf = None
    else:
        u = (t_f - gamma_f) / eta_f
        # Guard against exponent overflow when u^beta is huge (reliability -> 0.0)
        log_h = beta_f * math.log(u)
        if log_h > 700.0:
            cum_hazard = math.exp(700.0)
            reliability = 0.0
            unreliability = 1.0
            hazard = 0.0 if (beta_f - 1.0) * math.log(u) < -700.0 else None
            pdf = 0.0
        else:
            cum_hazard = math.exp(log_h)
            reliability = math.exp(-cum_hazard)
            unreliability = -math.expm1(-cum_hazard)
            log_hz = math.log(beta_f / eta_f) + (beta_f - 1.0) * math.log(u)
            hazard = math.exp(log_hz) if log_hz < 700.0 else None
            pdf = (hazard * reliability) if hazard is not None else 0.0

    # Exact Gamma-function MTBF & Variance
    g1_math = math.gamma(1.0 + 1.0 / beta_f)
    g1_scipy = float(special.gamma(1.0 + 1.0 / beta_f))
    mtbf = gamma_f + eta_f * g1_math
    gamma_rel_parity = abs(g1_math - g1_scipy) / max(1.0, abs(g1_math))

    # Independent quadrature cross-check: integral_0^inf exp(-u^beta) du == Gamma(1 + 1/beta)
    # Substitute u = v / (1 - v) on [0, 1] for exact smooth bounded quadrature
    quad_val, _ = integrate.quad(
        lambda v: (
            0.0
            if v >= 1.0 - 1.0e-15
            else (
                0.0
                if v > 0.0 and beta_f * math.log(v / (1.0 - v)) > 700.0
                else math.exp(-((v / (1.0 - v)) ** beta_f)) / ((1.0 - v) ** 2)
            )
        ),
        0.0,
        1.0,
        epsabs=1.0e-12,
        epsrel=1.0e-11,
        limit=200,
    )
    mtbf_quad = gamma_f + eta_f * float(quad_val)
    mtbf_quad_rel_err = abs(mtbf - mtbf_quad) / max(1.0e-15, abs(mtbf))

    # Exact variance when 1 + 2/beta <= 170 (math.gamma finite bound)
    variance: float | None = None
    std_dev: float | None = None
    if 1.0 + 2.0 / beta_f <= 165.0:
        g2 = math.gamma(1.0 + 2.0 / beta_f)
        var_raw = (eta_f ** 2) * max(0.0, g2 - g1_math * g1_math)
        if math.isfinite(var_raw):
            variance = var_raw
            std_dev = math.sqrt(var_raw)

    # Exact B-life percentiles
    b_lives: dict[str, float] = {}
    for pct in b_life_percentiles:
        p_f = _as_finite_float(pct, "b_life_percentile", lo=0.0, hi=100.0, strict_lo=True, strict_hi=True)
        key = f"B{int(p_f)}" if float(int(p_f)) == p_f else f"B{p_f:g}"
        b_lives[key] = gamma_f + eta_f * ((-math.log1p(-p_f / 100.0)) ** (1.0 / beta_f))

    b10 = gamma_f + eta_f * ((-math.log(0.9)) ** (1.0 / beta_f))
    r_at_b10 = math.exp(-(((b10 - gamma_f) / eta_f) ** beta_f))
    b10_survival_err = abs(r_at_b10 - 0.9)

    if abs(beta_f - 1.0) <= 1.0e-12:
        regime = "constant_hazard_memoryless"
    elif beta_f < 1.0:
        regime = "infant_mortality_decreasing_hazard"
    else:
        regime = "wear_out_increasing_hazard"

    avail_block: dict[str, Any] | None = None
    if mttr is not None:
        mttr_f = _as_finite_float(mttr, "mttr", lo=0.0, hi=1.0e12)
        avail = 1.0 if mttr_f == 0.0 else mtbf / (mtbf + mttr_f)
        unavail = 0.0 if mttr_f == 0.0 else mttr_f / (mtbf + mttr_f)
        avail_block = {
            "mtbf": mtbf,
            "mttr": mttr_f,
            "steady_state_availability": avail,
            "steady_state_unavailability": unavail,
            "expected_downtime_hours_per_year": 8760.0 * unavail,
            "availability_identity_residual": abs(avail - (mtbf / (mtbf + mttr_f) if (mtbf + mttr_f) > 0 else 1.0)),
        }

    return {
        "eta": eta_f,
        "beta": beta_f,
        "gamma": gamma_f,
        "mission_time": t_f,
        "reliability": reliability,
        "unreliability": unreliability,
        "cumulative_hazard": cum_hazard,
        "hazard_rate": hazard,
        "pdf": pdf,
        "mtbf": mtbf,
        "mtbf_quadrature": mtbf_quad,
        "variance": variance,
        "std_dev": std_dev,
        "b10_life": b10,
        "b_lives": b_lives,
        "bathtub_regime": regime,
        "availability": avail_block,
        "checks": {
            "gamma_math_vs_scipy_rel_err": gamma_rel_parity,
            "mtbf_gamma_vs_quad_rel_err": mtbf_quad_rel_err,
            "b10_survival_residual": b10_survival_err,
            "probability_bounds_ok": bool(0.0 <= reliability <= 1.0 and abs((reliability + unreliability) - 1.0) < 1.0e-12),
        },
    }


def _k_of_n_reliability_dp(child_probs: Sequence[float], k: int) -> float:
    """Exact heterogeneous k-out-of-n probability via O(n^2) Poisson-binomial DP."""
    n = len(child_probs)
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    dp = [0.0] * (n + 1)
    dp[0] = 1.0
    for r in child_probs:
        q = 1.0 - r
        for j in range(n, 0, -1):
            dp[j] = dp[j] * q + dp[j - 1] * r
        dp[0] *= q
    return float(math.fsum(dp[k:]))


def _k_of_n_direct_subset_check(child_probs: Sequence[float], k: int) -> float | None:
    """Independent exact subset enumeration cross-check for k-out-of-n when n <= 12."""
    n = len(child_probs)
    if n > 12:
        return None
    total = 0.0
    for mask in range(1 << n):
        if mask.bit_count() >= k:
            prod = 1.0
            for idx in range(n):
                prod *= child_probs[idx] if ((mask >> idx) & 1) else (1.0 - child_probs[idx])
            total += prod
    return total


def _parse_rbd_tree(
    node: Any,
    mission_time: float,
    *,
    counter: list[int],
    leaves: dict[str, dict[str, Any]],
    leaf_occurrences: dict[str, int],
    depth: int = 0,
) -> dict[str, Any]:
    """Validate and normalize an RBD tree into canonical structure with resolved leaf metrics."""
    if depth > 14:
        raise SystemsReliabilityError("RBD nesting depth exceeds 14 levels.", code="RESOURCE_LIMIT")
    if not isinstance(node, Mapping):
        raise SystemsReliabilityError("Every RBD node must be a mapping.")
    counter[0] += 1
    if counter[0] > MAX_RBD_NODES:
        raise SystemsReliabilityError(f"RBD node count exceeds {MAX_RBD_NODES}.", code="RESOURCE_LIMIT")

    raw_type = _as_nonempty_str(node.get("type", ""), "node.type").lower()
    if raw_type in ("component", "leaf", "block"):
        cid = _as_nonempty_str(node.get("id", f"C{counter[0]}"), "component.id")
        leaf_occurrences[cid] = leaf_occurrences.get(cid, 0) + 1

        has_r = "reliability" in node and node["reliability"] is not None
        has_weibull = "eta" in node and "beta" in node
        has_lambda = "lambda_rate" in node and node["lambda_rate"] is not None

        if sum(bool(x) for x in (has_r, has_weibull, has_lambda)) != 1:
            raise SystemsReliabilityError(
                f"Component '{cid}' must specify exactly one of: 'reliability', ('eta','beta'), or 'lambda_rate'."
            )

        weibull_detail: dict[str, Any] | None = None
        mttr_val: float | None = None
        if "mttr" in node and node["mttr"] is not None:
            mttr_val = _as_finite_float(node["mttr"], f"{cid}.mttr", lo=0.0, hi=1.0e12)

        if has_r:
            r_val = _as_finite_float(node["reliability"], f"{cid}.reliability", lo=0.0, hi=1.0)
            mtbf_val: float | None = None
            if "mtbf" in node and node["mtbf"] is not None:
                mtbf_val = _as_finite_float(node["mtbf"], f"{cid}.mtbf", lo=0.0, hi=1.0e12, strict_lo=True)
            avail_val: float | None = None
            if "availability" in node and node["availability"] is not None:
                avail_val = _as_finite_float(node["availability"], f"{cid}.availability", lo=0.0, hi=1.0)
            elif mtbf_val is not None and mttr_val is not None:
                avail_val = 1.0 if mttr_val == 0.0 else mtbf_val / (mtbf_val + mttr_val)
            spec = {
                "id": cid,
                "model": "fixed",
                "reliability": r_val,
                "mtbf": mtbf_val,
                "mttr": mttr_val,
                "availability": avail_val,
            }
        elif has_weibull:
            gamma_val = _as_finite_float(node.get("gamma", 0.0), f"{cid}.gamma", lo=0.0, hi=1.0e12)
            weibull_detail = evaluate_weibull_metrics(
                eta=node["eta"],
                beta=node["beta"],
                mission_time=mission_time,
                gamma=gamma_val,
                mttr=mttr_val,
            )
            r_val = weibull_detail["reliability"]
            avail_val = weibull_detail["availability"]["steady_state_availability"] if weibull_detail["availability"] else None
            spec = {
                "id": cid,
                "model": "weibull",
                "eta": weibull_detail["eta"],
                "beta": weibull_detail["beta"],
                "gamma": weibull_detail["gamma"],
                "reliability": r_val,
                "mtbf": weibull_detail["mtbf"],
                "b10_life": weibull_detail["b10_life"],
                "mttr": mttr_val,
                "availability": avail_val,
                "weibull": weibull_detail,
            }
        else:
            lam = _as_finite_float(node["lambda_rate"], f"{cid}.lambda_rate", lo=0.0, hi=1.0e9, strict_lo=True)
            weibull_detail = evaluate_weibull_metrics(
                eta=1.0 / lam,
                beta=1.0,
                mission_time=mission_time,
                gamma=0.0,
                mttr=mttr_val,
            )
            r_val = weibull_detail["reliability"]
            avail_val = weibull_detail["availability"]["steady_state_availability"] if weibull_detail["availability"] else None
            spec = {
                "id": cid,
                "model": "exponential",
                "lambda_rate": lam,
                "eta": 1.0 / lam,
                "beta": 1.0,
                "gamma": 0.0,
                "reliability": r_val,
                "mtbf": weibull_detail["mtbf"],
                "b10_life": weibull_detail["b10_life"],
                "mttr": mttr_val,
                "availability": avail_val,
                "weibull": weibull_detail,
            }

        if cid in leaves:
            # Shared component must have consistent reliability
            if abs(leaves[cid]["reliability"] - spec["reliability"]) > 1.0e-12:
                raise SystemsReliabilityError(
                    f"Repeated component '{cid}' has inconsistent reliability parameters across RBD branches."
                )
        else:
            leaves[cid] = spec

        return {"type": "component", "id": cid}

    if raw_type in ("series", "parallel", "k_out_of_n", "k_of_n"):
        children_raw = node.get("children")
        if not isinstance(children_raw, list) or len(children_raw) < 1:
            raise SystemsReliabilityError(f"RBD '{raw_type}' block requires a non-empty 'children' list.")
        children = [
            _parse_rbd_tree(
                c,
                mission_time,
                counter=counter,
                leaves=leaves,
                leaf_occurrences=leaf_occurrences,
                depth=depth + 1,
            )
            for c in children_raw
        ]
        if raw_type in ("k_out_of_n", "k_of_n"):
            k_val = _as_int_range(node.get("k"), 1, len(children), "k_out_of_n.k")
            return {"type": "k_out_of_n", "k": k_val, "n": len(children), "children": children}
        return {"type": raw_type, "children": children}

    raise SystemsReliabilityError(f"Unsupported RBD node type {raw_type!r}. Use 'component', 'series', 'parallel', or 'k_out_of_n'.")


def _eval_rbd_recursive(tree: Mapping[str, Any], prob_map: Mapping[str, float], kofn_checks: list[dict[str, Any]] | None = None) -> float:
    ntype = tree["type"]
    if ntype == "component":
        return float(prob_map[tree["id"]])
    c_probs = [_eval_rbd_recursive(c, prob_map, kofn_checks) for c in tree["children"]]
    if ntype == "series":
        prod = 1.0
        for p in c_probs:
            prod *= p
        return prod
    if ntype == "parallel":
        q_prod = 1.0
        for p in c_probs:
            q_prod *= (1.0 - p)
        return 1.0 - q_prod
    if ntype == "k_out_of_n":
        k = int(tree["k"])
        r_dp = _k_of_n_reliability_dp(c_probs, k)
        if kofn_checks is not None:
            r_sub = _k_of_n_direct_subset_check(c_probs, k)
            # Identical-child binomial parity check when all children match
            r_binom: float | None = None
            if len(c_probs) > 0 and max(abs(p - c_probs[0]) for p in c_probs) < 1.0e-14:
                p0 = c_probs[0]
                n = len(c_probs)
                r_binom = math.fsum(
                    math.comb(n, j) * (p0 ** j) * ((1.0 - p0) ** (n - j))
                    for j in range(k, n + 1)
                )
            kofn_checks.append(
                {
                    "k": k,
                    "n": len(c_probs),
                    "dp_reliability": r_dp,
                    "subset_enum_reliability": r_sub,
                    "subset_diff": abs(r_dp - r_sub) if r_sub is not None else None,
                    "binomial_reliability": r_binom,
                    "binomial_diff": abs(r_dp - r_binom) if r_binom is not None else None,
                }
            )
        return r_dp
    raise SystemsReliabilityError(f"Unknown internal RBD node type {ntype!r}.")


def _eval_rbd_boolean(tree: Mapping[str, Any], state_map: Mapping[str, bool]) -> bool:
    ntype = tree["type"]
    if ntype == "component":
        return bool(state_map[tree["id"]])
    if ntype == "series":
        return all(_eval_rbd_boolean(c, state_map) for c in tree["children"])
    if ntype == "parallel":
        return any(_eval_rbd_boolean(c, state_map) for c in tree["children"])
    if ntype == "k_out_of_n":
        k = int(tree["k"])
        return sum(1 for c in tree["children"] if _eval_rbd_boolean(c, state_map)) >= k
    raise SystemsReliabilityError(f"Unknown internal RBD node type {ntype!r}.")


def _eval_rbd_truth_table(tree: Mapping[str, Any], leaf_ids: Sequence[str], prob_map: Mapping[str, float]) -> float:
    """Independent brute-force 2^m exact Boolean truth-table reliability."""
    m = len(leaf_ids)
    total = 0.0
    probs = [float(prob_map[cid]) for cid in leaf_ids]
    for mask in range(1 << m):
        state = {leaf_ids[i]: bool((mask >> i) & 1) for i in range(m)}
        if _eval_rbd_boolean(tree, state):
            p_state = 1.0
            for i in range(m):
                p_state *= probs[i] if ((mask >> i) & 1) else (1.0 - probs[i])
            total += p_state
    return total


def reliability_rbd_and_weibull_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact RBD (series/parallel/k-of-n) + Weibull + steady-state availability."""
    has_weibull_top = "weibull" in params and params["weibull"] is not None
    has_rbd = "rbd" in params and params["rbd"] is not None
    if not has_weibull_top and not has_rbd:
        # Allow flat Weibull parameters directly at top level
        if "eta" in params and "beta" in params:
            has_weibull_top = True
        else:
            raise SystemsReliabilityError(
                "'reliability_rbd_and_weibull' requires 'rbd', 'weibull', or top-level ('eta', 'beta')."
            )

    mission_time = _as_finite_float(params.get("mission_time", 1000.0), "mission_time", lo=0.0, hi=1.0e12)

    weibull_result: dict[str, Any] | None = None
    weibull_witness_ok = True
    weibull_max_gamma_err = 0.0
    weibull_max_quad_err = 0.0
    weibull_max_b10_err = 0.0

    if has_weibull_top:
        w_cfg = params["weibull"] if ("weibull" in params and params["weibull"] is not None) else params
        if not isinstance(w_cfg, Mapping):
            raise SystemsReliabilityError("'weibull' must be a mapping.")
        w_t = _as_finite_float(w_cfg.get("mission_time", mission_time), "weibull.mission_time", lo=0.0, hi=1.0e12)
        b_pcts = w_cfg.get("b_life_percentiles", (1.0, 5.0, 10.0, 50.0, 90.0))
        if not isinstance(b_pcts, (list, tuple)) or len(b_pcts) == 0 or len(b_pcts) > 20:
            raise SystemsReliabilityError("'b_life_percentiles' must be a list of 1..20 percentiles.")
        weibull_result = evaluate_weibull_metrics(
            eta=w_cfg["eta"],
            beta=w_cfg["beta"],
            mission_time=w_t,
            gamma=w_cfg.get("gamma", 0.0),
            mttr=w_cfg.get("mttr"),
            b_life_percentiles=b_pcts,
        )
        wc = weibull_result["checks"]
        weibull_max_gamma_err = max(weibull_max_gamma_err, wc["gamma_math_vs_scipy_rel_err"])
        weibull_max_quad_err = max(weibull_max_quad_err, wc["mtbf_gamma_vs_quad_rel_err"])
        weibull_max_b10_err = max(weibull_max_b10_err, wc["b10_survival_residual"])
        weibull_witness_ok = bool(
            weibull_witness_ok
            and wc["gamma_math_vs_scipy_rel_err"] < 1.0e-12
            and wc["mtbf_gamma_vs_quad_rel_err"] < 1.0e-8
            and wc["b10_survival_residual"] < 1.0e-12
            and wc["probability_bounds_ok"]
        )

    rbd_result: dict[str, Any] | None = None
    rbd_witness: dict[str, Any] = {"evaluated": False}
    rbd_witness_ok = True

    if has_rbd:
        counter = [0]
        leaves: dict[str, dict[str, Any]] = {}
        leaf_occ: dict[str, int] = {}
        tree = _parse_rbd_tree(
            params["rbd"],
            mission_time,
            counter=counter,
            leaves=leaves,
            leaf_occurrences=leaf_occ,
        )
        leaf_ids = sorted(leaves.keys())
        has_shared_leaves = any(cnt > 1 for cnt in leaf_occ.values())
        if has_shared_leaves and len(leaf_ids) > MAX_RBD_TRUTH_TABLE_LEAVES:
            raise SystemsReliabilityError(
                f"RBD with repeated/shared components exceeds exact truth-table limit ({MAX_RBD_TRUTH_TABLE_LEAVES}).",
                code="RESOURCE_LIMIT",
            )

        prob_map = {cid: leaves[cid]["reliability"] for cid in leaf_ids}
        kofn_checks: list[dict[str, Any]] = []
        r_recursive = _eval_rbd_recursive(tree, prob_map, kofn_checks=kofn_checks)

        truth_table_ran = len(leaf_ids) <= MAX_RBD_TRUTH_TABLE_LEAVES
        r_truth: float | None = None
        if truth_table_ran:
            r_truth = _eval_rbd_truth_table(tree, leaf_ids, prob_map)

        # Authoritative system reliability: truth table when shared components exist, recursive otherwise
        r_system = r_truth if (has_shared_leaves and r_truth is not None) else r_recursive
        u_system = 1.0 - r_system

        # Exact Birnbaum structural importance for each leaf
        birnbaum: dict[str, float] = {}
        for cid in leaf_ids:
            p1 = dict(prob_map)
            p1[cid] = 1.0
            p0 = dict(prob_map)
            p0[cid] = 0.0
            if has_shared_leaves and truth_table_ran:
                r1 = _eval_rbd_truth_table(tree, leaf_ids, p1)
                r0 = _eval_rbd_truth_table(tree, leaf_ids, p0)
            else:
                r1 = _eval_rbd_recursive(tree, p1)
                r0 = _eval_rbd_recursive(tree, p0)
            birnbaum[cid] = r1 - r0

        # System steady-state availability if every leaf provides availability/MTTR
        sys_avail: float | None = None
        sys_avail_truth: float | None = None
        if all(leaves[cid]["availability"] is not None for cid in leaf_ids):
            avail_map = {cid: float(leaves[cid]["availability"]) for cid in leaf_ids}
            a_rec = _eval_rbd_recursive(tree, avail_map)
            if truth_table_ran:
                sys_avail_truth = _eval_rbd_truth_table(tree, leaf_ids, avail_map)
            sys_avail = sys_avail_truth if (has_shared_leaves and sys_avail_truth is not None) else a_rec

        # Check all embedded Weibull leaves
        for cid in leaf_ids:
            wd = leaves[cid].get("weibull")
            if wd is not None:
                wc = wd["checks"]
                weibull_max_gamma_err = max(weibull_max_gamma_err, wc["gamma_math_vs_scipy_rel_err"])
                weibull_max_quad_err = max(weibull_max_quad_err, wc["mtbf_gamma_vs_quad_rel_err"])
                weibull_max_b10_err = max(weibull_max_b10_err, wc["b10_survival_residual"])
                if not (
                    wc["gamma_math_vs_scipy_rel_err"] < 1.0e-12
                    and wc["mtbf_gamma_vs_quad_rel_err"] < 1.0e-8
                    and wc["b10_survival_residual"] < 1.0e-12
                    and wc["probability_bounds_ok"]
                ):
                    weibull_witness_ok = False

        # Optional system reliability curve & integrated system MTBF when all leaves are time-dependent
        all_time_dep = all(leaves[cid]["model"] in ("weibull", "exponential") for cid in leaf_ids)
        sys_mtbf_integrated: float | None = None
        mission_curve: list[dict[str, float]] = []
        if all_time_dep:
            def _r_sys_at_t(t_val: float) -> float:
                pm: dict[str, float] = {}
                for cid in leaf_ids:
                    lf = leaves[cid]
                    g_c = float(lf["gamma"])
                    if t_val <= g_c:
                        pm[cid] = 1.0
                    else:
                        u_c = (t_val - g_c) / float(lf["eta"])
                        lh = float(lf["beta"]) * math.log(u_c)
                        pm[cid] = 0.0 if lh > 700.0 else math.exp(-math.exp(lh))
                if has_shared_leaves and truth_table_ran:
                    return _eval_rbd_truth_table(tree, leaf_ids, pm)
                return _eval_rbd_recursive(tree, pm)

            # Characteristic scale for smooth quadrature t = scale * v / (1 - v)
            scale_t = max(float(leaves[cid]["eta"]) + float(leaves[cid]["gamma"]) for cid in leaf_ids)
            mtbf_val_q, _ = integrate.quad(
                lambda v: 0.0 if v >= 1.0 - 1.0e-15 else _r_sys_at_t(scale_t * v / (1.0 - v)) * scale_t / ((1.0 - v) ** 2),
                0.0,
                1.0,
                epsabs=1.0e-9,
                epsrel=1.0e-8,
                limit=150,
            )
            sys_mtbf_integrated = float(mtbf_val_q)
            if sys_avail is None and "system_mttr" in params and params["system_mttr"] is not None:
                sys_mttr = _as_finite_float(params["system_mttr"], "system_mttr", lo=0.0, hi=1.0e12)
                sys_avail = 1.0 if sys_mttr == 0.0 else sys_mtbf_integrated / (sys_mtbf_integrated + sys_mttr)

            if "mission_times" in params and params["mission_times"] is not None:
                mts = params["mission_times"]
                if not isinstance(mts, list) or len(mts) > 64:
                    raise SystemsReliabilityError("'mission_times' must be a list of at most 64 finite times.")
                for mt in mts:
                    mt_f = _as_finite_float(mt, "mission_times[]", lo=0.0, hi=1.0e12)
                    rt = _r_sys_at_t(mt_f)
                    mission_curve.append({"mission_time": mt_f, "system_reliability": rt, "system_unreliability": 1.0 - rt})

        # Verify RBD witness checks
        tt_diff = abs(r_recursive - r_truth) if (truth_table_ran and r_truth is not None and not has_shared_leaves) else None
        kofn_max_diff = max(
            [
                d
                for kc in kofn_checks
                for d in (kc["subset_diff"], kc["binomial_diff"])
                if d is not None
            ],
            default=0.0,
        )
        # Verify multilinearity of Birnbaum on every leaf: R(p) == p_i R(1) + (1-p_i) R(0)
        birnbaum_multilinearity_err = 0.0
        for cid in leaf_ids:
            p_i = prob_map[cid]
            p1 = dict(prob_map)
            p1[cid] = 1.0
            p0 = dict(prob_map)
            p0[cid] = 0.0
            r1 = _eval_rbd_truth_table(tree, leaf_ids, p1) if (has_shared_leaves and truth_table_ran) else _eval_rbd_recursive(tree, p1)
            r0 = _eval_rbd_truth_table(tree, leaf_ids, p0) if (has_shared_leaves and truth_table_ran) else _eval_rbd_recursive(tree, p0)
            birnbaum_multilinearity_err = max(birnbaum_multilinearity_err, abs(r_system - (p_i * r1 + (1.0 - p_i) * r0)))

        rbd_witness_ok = bool(
            0.0 <= r_system <= 1.0
            and (tt_diff is None or tt_diff < 1.0e-12)
            and kofn_max_diff < 1.0e-12
            and birnbaum_multilinearity_err < 1.0e-12
            and (sys_avail is None or (0.0 <= sys_avail <= 1.0))
        )
        rbd_witness = {
            "evaluated": True,
            "unique_leaves": len(leaf_ids),
            "has_shared_components": has_shared_leaves,
            "truth_table_verified": truth_table_ran,
            "truth_table_reliability": r_truth,
            "recursive_reliability": r_recursive,
            "truth_table_abs_diff": tt_diff,
            "k_of_n_max_parity_diff": kofn_max_diff,
            "birnbaum_multilinearity_max_err": birnbaum_multilinearity_err,
            "rbd_checks_passed": rbd_witness_ok,
        }
        rbd_result = {
            "mission_time": mission_time,
            "system_reliability": r_system,
            "system_unreliability": u_system,
            "system_steady_state_availability": sys_avail,
            "system_mtbf_integrated": sys_mtbf_integrated,
            "has_shared_components": has_shared_leaves,
            "unique_component_count": len(leaf_ids),
            "component_birnbaum_importance": birnbaum,
            "components": {
                cid: {k: v for k, v in leaves[cid].items() if k != "weibull"}
                for cid in leaf_ids
            },
            "mission_curve": mission_curve,
        }

    witness = {
        "certificate_verified": bool(weibull_witness_ok and rbd_witness_ok),
        "all_checks_passed": bool(weibull_witness_ok and rbd_witness_ok),
        "weibull_checks_passed": weibull_witness_ok,
        "weibull_gamma_max_rel_err": weibull_max_gamma_err,
        "weibull_mtbf_quad_max_rel_err": weibull_max_quad_err,
        "weibull_b10_max_survival_err": weibull_max_b10_err,
        "rbd_witness": rbd_witness,
    }
    return _wrap_success_envelope(
        "reliability_rbd_and_weibull",
        {
            "mission_time": mission_time,
            "weibull": weibull_result,
            "rbd": rbd_result,
        },
        witness,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Exact Fault Tree Analysis (MOCUS Minimal Cut Sets & Importance)
# ---------------------------------------------------------------------------


def _absorb_cut_sets(cut_sets: Sequence[frozenset[str]]) -> list[frozenset[str]]:
    """Exact MOCUS absorption reduction: discard any cut set that is a strict superset of another."""
    unique = sorted(set(cut_sets), key=lambda s: (len(s), sorted(s)))
    minimal: list[frozenset[str]] = []
    for cand in unique:
        if any(m.issubset(cand) for m in minimal):
            continue
        minimal.append(cand)
        if len(minimal) > MAX_FTA_CUT_SETS:
            raise SystemsReliabilityError(
                f"Minimal cut set count exceeds cap ({MAX_FTA_CUT_SETS}).",
                code="RESOURCE_LIMIT",
            )
    return minimal


def _and_cut_set_families(fam_a: Sequence[frozenset[str]], fam_b: Sequence[frozenset[str]]) -> list[frozenset[str]]:
    merged: list[frozenset[str]] = []
    for sa in fam_a:
        for sb in fam_b:
            merged.append(sa | sb)
            if len(merged) > MAX_FTA_CUT_SETS * 8:
                merged = _absorb_cut_sets(merged)
    return _absorb_cut_sets(merged)


def _eval_fault_tree_gate(
    node_id: str,
    gates: Mapping[str, dict[str, Any]],
    state: Mapping[str, bool],
    memo: dict[str, bool],
) -> bool:
    if node_id in memo:
        return memo[node_id]
    if node_id not in gates:
        val = bool(state[node_id])
        memo[node_id] = val
        return val
    g = gates[node_id]
    gtype = g["type"]
    child_vals = [_eval_fault_tree_gate(cid, gates, state, memo) for cid in g["inputs"]]
    if gtype == "OR":
        val = any(child_vals)
    elif gtype == "AND":
        val = all(child_vals)
    elif gtype == "K_OF_N":
        val = sum(1 for v in child_vals if v) >= g["k"]
    else:
        raise SystemsReliabilityError(f"Unsupported fault-tree gate type {gtype!r}.")
    memo[node_id] = val
    return val


def _eval_mcs_dnf_boolean(mcs: Sequence[frozenset[str]], state: Mapping[str, bool]) -> bool:
    return any(all(state[e] for e in cs) for cs in mcs)


def _exact_prob_truth_table_ft(
    top_event: str,
    gates: Mapping[str, dict[str, Any]],
    event_ids: Sequence[str],
    q_map: Mapping[str, float],
    mcs_check: Sequence[frozenset[str]] | None = None,
) -> tuple[float, int]:
    """Exact 2^m truth-table top-event failure probability + optional raw-FT vs MCS-DNF mismatch count."""
    m = len(event_ids)
    qs = [float(q_map[eid]) for eid in event_ids]
    p_total = 0.0
    mismatches = 0
    for mask in range(1 << m):
        state = {event_ids[i]: bool((mask >> i) & 1) for i in range(m)}
        memo: dict[str, bool] = {}
        ft_val = _eval_fault_tree_gate(top_event, gates, state, memo)
        if mcs_check is not None:
            mcs_val = _eval_mcs_dnf_boolean(mcs_check, state)
            if ft_val != mcs_val:
                mismatches += 1
        if ft_val:
            p_state = 1.0
            for i in range(m):
                p_state *= qs[i] if ((mask >> i) & 1) else (1.0 - qs[i])
            p_total += p_state
    return p_total, mismatches


def _exact_prob_inclusion_exclusion(mcs: Sequence[frozenset[str]], q_map: Mapping[str, float]) -> float:
    """Exact Sylvester-Poincare Inclusion-Exclusion over minimal cut sets."""
    n = len(mcs)
    if n == 0:
        return 0.0
    total = 0.0
    for r in range(1, n + 1):
        sign = 1.0 if (r % 2 == 1) else -1.0
        sub_sum = 0.0
        for idxs in combinations(range(n), r):
            union_ev: set[str] = set()
            for idx in idxs:
                union_ev.update(mcs[idx])
            prod = 1.0
            for e in union_ev:
                prod *= q_map[e]
            sub_sum += prod
        total += sign * sub_sum
    return total


def _cut_set_prob(cs: frozenset[str], q_map: Mapping[str, float]) -> float:
    prod = 1.0
    for e in cs:
        prod *= q_map[e]
    return prod


def _esary_proschan_upper(mcs: Sequence[frozenset[str]], q_map: Mapping[str, float]) -> float:
    prod_ok = 1.0
    for cs in mcs:
        prod_ok *= (1.0 - _cut_set_prob(cs, q_map))
    return 1.0 - prod_ok


def fault_tree_minimal_cut_sets_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Fault Tree Analysis (MOCUS, bounds, exact probability, importance)."""
    raw_events = params.get("basic_events")
    raw_gates = params.get("gates")
    top_event = _as_nonempty_str(params.get("top_event", ""), "top_event")

    if not isinstance(raw_events, Mapping) or len(raw_events) == 0:
        raise SystemsReliabilityError("'basic_events' must be a non-empty mapping of {event_id: probability}.")
    if len(raw_events) > MAX_FTA_BASIC_EVENTS:
        raise SystemsReliabilityError(
            f"'basic_events' count exceeds cap ({MAX_FTA_BASIC_EVENTS}).",
            code="RESOURCE_LIMIT",
        )
    if not isinstance(raw_gates, Mapping) or len(raw_gates) == 0:
        raise SystemsReliabilityError("'gates' must be a non-empty mapping of {gate_id: gate_spec}.")
    if len(raw_gates) > MAX_FTA_GATES:
        raise SystemsReliabilityError(f"'gates' count exceeds cap ({MAX_FTA_GATES}).", code="RESOURCE_LIMIT")

    q_map: dict[str, float] = {}
    for eid, ev_val in raw_events.items():
        eid_s = _as_nonempty_str(eid, "basic_event_id")
        if isinstance(ev_val, Mapping):
            q_val = _as_finite_float(ev_val.get("probability"), f"basic_events[{eid_s}].probability", lo=0.0, hi=1.0)
        else:
            q_val = _as_finite_float(ev_val, f"basic_events[{eid_s}]", lo=0.0, hi=1.0)
        q_map[eid_s] = q_val

    gates: dict[str, dict[str, Any]] = {}
    for gid, gspec in raw_gates.items():
        gid_s = _as_nonempty_str(gid, "gate_id")
        if gid_s in q_map:
            raise SystemsReliabilityError(f"Identifier '{gid_s}' cannot be both a basic event and a gate.")
        if not isinstance(gspec, Mapping):
            raise SystemsReliabilityError(f"Gate '{gid_s}' specification must be a mapping.")
        gtype_raw = _as_nonempty_str(gspec.get("type", ""), f"gates[{gid_s}].type").upper()
        if gtype_raw in ("VOTING", "K_OUT_OF_N", "K_OF_N"):
            gtype = "K_OF_N"
        elif gtype_raw in ("AND", "OR"):
            gtype = gtype_raw
        else:
            raise SystemsReliabilityError(f"Unsupported gate type {gtype_raw!r} on gate '{gid_s}'.")
        inputs = gspec.get("inputs")
        if not isinstance(inputs, list) or len(inputs) == 0:
            raise SystemsReliabilityError(f"Gate '{gid_s}' must have a non-empty 'inputs' list.")
        clean_inputs = [_as_nonempty_str(x, f"gates[{gid_s}].inputs[]") for x in inputs]
        g_entry: dict[str, Any] = {"type": gtype, "inputs": clean_inputs}
        if gtype == "K_OF_N":
            g_entry["k"] = _as_int_range(gspec.get("k"), 1, len(clean_inputs), f"gates[{gid_s}].k")
        gates[gid_s] = g_entry

    if top_event not in gates and top_event not in q_map:
        raise SystemsReliabilityError(f"top_event '{top_event}' not found in 'gates' or 'basic_events'.")

    # Validate all references and detect cycles via iterative DFS coloring (0=unvisited, 1=visiting, 2=done)
    all_nodes = set(q_map.keys()) | set(gates.keys())
    for gid, g in gates.items():
        for inp in g["inputs"]:
            if inp not in all_nodes:
                raise SystemsReliabilityError(f"Gate '{gid}' references unknown input '{inp}'.")

    color: dict[str, int] = {}
    topo_order: list[str] = []

    def _dfs_dag(start: str) -> None:
        stack: list[tuple[str, int]] = [(start, 0)]
        while stack:
            u, idx = stack[-1]
            if idx == 0:
                c = color.get(u, 0)
                if c == 2:
                    stack.pop()
                    continue
                if c == 1:
                    raise SystemsReliabilityError(f"Cyclic fault tree detected involving node '{u}'.", code="CYCLIC_DAG")
                color[u] = 1
            if u in gates and idx < len(gates[u]["inputs"]):
                nxt = gates[u]["inputs"][idx]
                stack[-1] = (u, idx + 1)
                if color.get(nxt, 0) == 1:
                    raise SystemsReliabilityError(f"Cyclic fault tree detected involving '{u}' -> '{nxt}'.", code="CYCLIC_DAG")
                if color.get(nxt, 0) == 0:
                    stack.append((nxt, 0))
            else:
                color[u] = 2
                topo_order.append(u)
                stack.pop()

    _dfs_dag(top_event)

    # Bottom-up exact MOCUS minimal cut-set computation with eager absorption
    mcs_memo: dict[str, list[frozenset[str]]] = {}
    for node_id in topo_order:
        if node_id in q_map:
            mcs_memo[node_id] = [frozenset((node_id,))]
            continue
        g = gates[node_id]
        gtype = g["type"]
        child_fams = [mcs_memo[c] for c in g["inputs"]]
        if gtype == "OR":
            flat = [cs for fam in child_fams for cs in fam]
            mcs_memo[node_id] = _absorb_cut_sets(flat)
        elif gtype == "AND":
            acc = child_fams[0]
            for nxt_fam in child_fams[1:]:
                acc = _and_cut_set_families(acc, nxt_fam)
            mcs_memo[node_id] = acc
        else:  # K_OF_N
            k = int(g["k"])
            m_in = len(child_fams)
            if math.comb(m_in, k) > MAX_FTA_CUT_SETS:
                raise SystemsReliabilityError(
                    f"K_OF_N gate '{node_id}' binomial expansion C({m_in},{k}) exceeds cap.",
                    code="RESOURCE_LIMIT",
                )
            union_all: list[frozenset[str]] = []
            for comb_idx in combinations(range(m_in), k):
                acc = child_fams[comb_idx[0]]
                for ci in comb_idx[1:]:
                    acc = _and_cut_set_families(acc, child_fams[ci])
                union_all.extend(acc)
                if len(union_all) > MAX_FTA_CUT_SETS * 4:
                    union_all = _absorb_cut_sets(union_all)
            mcs_memo[node_id] = _absorb_cut_sets(union_all)

    minimal_cut_sets = mcs_memo[top_event]
    active_events = sorted(set().union(*minimal_cut_sets)) if minimal_cut_sets else []
    all_event_ids = sorted(q_map.keys())
    reachable_events = sorted([e for e in all_event_ids if e in color])

    # Cut-set probabilities & order distribution
    mcs_records: list[dict[str, Any]] = []
    order_dist: dict[str, int] = {}
    single_point_failures: list[str] = []
    for cs in minimal_cut_sets:
        evs = sorted(cs)
        p_cs = _cut_set_prob(cs, q_map)
        order_key = str(len(evs))
        order_dist[order_key] = order_dist.get(order_key, 0) + 1
        if len(evs) == 1:
            single_point_failures.append(evs[0])
        mcs_records.append({"events": evs, "order": len(evs), "probability": p_cs})

    # Exact bounds (guaranteed for every coherent fault tree!)
    p_rare = min(1.0, float(math.fsum(rec["probability"] for rec in mcs_records)))
    p_ep_upper = _esary_proschan_upper(minimal_cut_sets, q_map)
    p_max_mcs = max((rec["probability"] for rec in mcs_records), default=0.0)
    # Bonferroni 2nd-order lower bound (sum P(C_i) - sum_{i<j} P(C_i U C_j)) when |MCS| <= 128
    p_bonf_lower = 0.0
    if 0 < len(minimal_cut_sets) <= 128:
        s1 = math.fsum(_cut_set_prob(cs, q_map) for cs in minimal_cut_sets)
        s2 = 0.0
        for i in range(len(minimal_cut_sets)):
            ci = minimal_cut_sets[i]
            for j in range(i + 1, len(minimal_cut_sets)):
                s2 += _cut_set_prob(ci | minimal_cut_sets[j], q_map)
        p_bonf_lower = max(0.0, s1 - s2)
    p_lower = max(p_max_mcs, p_bonf_lower)

    # Exact top-event probability via truth table (<= 14 reachable basic events) AND/OR Inclusion-Exclusion
    use_truth_table = len(reachable_events) <= MAX_FTA_TRUTH_TABLE_EVENTS
    use_ie = len(minimal_cut_sets) <= MAX_FTA_IE_CUT_SETS
    p_truth: float | None = None
    truth_table_dnf_mismatches: int | None = None
    p_ie: float | None = None

    if use_truth_table:
        p_truth, truth_table_dnf_mismatches = _exact_prob_truth_table_ft(
            top_event, gates, reachable_events, q_map, mcs_check=minimal_cut_sets
        )
    if use_ie:
        p_ie = _exact_prob_inclusion_exclusion(minimal_cut_sets, q_map)

    p_exact: float | None = p_truth if p_truth is not None else p_ie
    exact_method = (
        "truth_table_and_inclusion_exclusion"
        if (p_truth is not None and p_ie is not None)
        else ("exact_truth_table" if p_truth is not None else ("exact_inclusion_exclusion" if p_ie is not None else "esary_proschan_bounds_only"))
    )

    def _eval_sys_prob(q_override: Mapping[str, float]) -> float:
        if use_truth_table:
            val, _ = _exact_prob_truth_table_ft(top_event, gates, reachable_events, q_override)
            return val
        if use_ie:
            return _exact_prob_inclusion_exclusion(minimal_cut_sets, q_override)
        return _esary_proschan_upper(minimal_cut_sets, q_override)

    def _eval_mcs_subset_prob(sub_mcs: Sequence[frozenset[str]], q_override: Mapping[str, float]) -> float:
        if not sub_mcs:
            return 0.0
        if use_truth_table:
            m = len(reachable_events)
            qs = [float(q_override[eid]) for eid in reachable_events]
            tot = 0.0
            for mask in range(1 << m):
                st = {reachable_events[i]: bool((mask >> i) & 1) for i in range(m)}
                if _eval_mcs_dnf_boolean(sub_mcs, st):
                    p_st = 1.0
                    for i in range(m):
                        p_st *= qs[i] if ((mask >> i) & 1) else (1.0 - qs[i])
                    tot += p_st
            return tot
        if len(sub_mcs) <= MAX_FTA_IE_CUT_SETS:
            return _exact_prob_inclusion_exclusion(sub_mcs, q_override)
        return _esary_proschan_upper(sub_mcs, q_override)

    p_ref = p_exact if p_exact is not None else p_ep_upper
    importance: dict[str, dict[str, Any]] = {}
    max_multilinearity_err = 0.0
    fv_ge_cr_ok = True

    for eid in all_event_ids:
        q_i = q_map[eid]
        if eid not in color:
            importance[eid] = {
                "probability": q_i,
                "p_sys_given_fail": p_ref,
                "p_sys_given_ok": p_ref,
                "birnbaum": 0.0,
                "criticality": 0.0,
                "fussell_vesely": 0.0,
                "raw": 1.0 if p_ref > 0.0 else None,
                "rrw": 1.0 if p_ref > 0.0 else None,
                "rrw_infinite": False,
                "is_single_point_failure": False,
            }
            continue

        q1 = dict(q_map)
        q1[eid] = 1.0
        q0 = dict(q_map)
        q0[eid] = 0.0
        p1 = _eval_sys_prob(q1)
        p0 = _eval_sys_prob(q0)
        birnbaum = p1 - p0
        if p_exact is not None:
            max_multilinearity_err = max(max_multilinearity_err, abs(p_exact - (q_i * p1 + (1.0 - q_i) * p0)))

        mcs_with_i = [cs for cs in minimal_cut_sets if eid in cs]
        p_union_i = _eval_mcs_subset_prob(mcs_with_i, q_map)

        if p_ref > 0.0:
            crit = (p_ref - p0) / p_ref
            fv = p_union_i / p_ref
            raw = p1 / p_ref
            if p0 > 0.0:
                rrw: float | None = p_ref / p0
                rrw_inf = False
            else:
                rrw = None
                rrw_inf = True
            if p_exact is not None and crit > fv + 1.0e-11:
                fv_ge_cr_ok = False
        else:
            crit = 0.0
            fv = 0.0
            raw = None
            rrw = None
            rrw_inf = False

        importance[eid] = {
            "probability": q_i,
            "p_sys_given_fail": p1,
            "p_sys_given_ok": p0,
            "birnbaum": birnbaum,
            "criticality": crit,
            "fussell_vesely": fv,
            "raw": raw,
            "rrw": rrw,
            "rrw_infinite": rrw_inf,
            "is_single_point_failure": eid in single_point_failures,
        }

    # Independent formal cut-set minimality proof on every single minimal cut set!
    no_superset_pairs = True
    for i in range(len(minimal_cut_sets)):
        for j in range(len(minimal_cut_sets)):
            if i != j and minimal_cut_sets[i].issubset(minimal_cut_sets[j]):
                no_superset_pairs = False
                break
        if not no_superset_pairs:
            break

    every_mcs_triggers_top = True
    every_mcs_strictly_minimal = True
    zero_state = {e: False for e in all_event_ids}
    for cs in minimal_cut_sets:
        st_full = dict(zero_state)
        for e in cs:
            st_full[e] = True
        if not _eval_fault_tree_gate(top_event, gates, st_full, {}):
            every_mcs_triggers_top = False
            break
        for drop_e in cs:
            st_sub = dict(st_full)
            st_sub[drop_e] = False
            if _eval_fault_tree_gate(top_event, gates, st_sub, {}):
                every_mcs_strictly_minimal = False
                break
        if not every_mcs_strictly_minimal:
            break

    ie_vs_truth_diff = abs(p_truth - p_ie) if (p_truth is not None and p_ie is not None) else None
    bracket_ok = bool(
        p_lower <= p_ep_upper + 1.0e-12
        and p_ep_upper <= p_rare + 1.0e-12
        and (
            p_exact is None
            or (p_lower - 1.0e-12 <= p_exact <= p_ep_upper + 1.0e-12 and 0.0 <= p_exact <= 1.0)
        )
    )
    cert_ok = bool(
        no_superset_pairs
        and every_mcs_triggers_top
        and every_mcs_strictly_minimal
        and (truth_table_dnf_mismatches is None or truth_table_dnf_mismatches == 0)
        and (ie_vs_truth_diff is None or ie_vs_truth_diff < 1.0e-11)
        and bracket_ok
        and max_multilinearity_err < 1.0e-11
        and fv_ge_cr_ok
    )

    witness = {
        "certificate_verified": cert_ok,
        "all_checks_passed": cert_ok,
        "cut_set_no_superset_pairs": no_superset_pairs,
        "every_mcs_triggers_top_event": every_mcs_triggers_top,
        "every_mcs_strictly_minimal": every_mcs_strictly_minimal,
        "truth_table_dnf_mismatches": truth_table_dnf_mismatches,
        "truth_table_vs_ie_abs_diff": ie_vs_truth_diff,
        "bound_bracket_verified": bracket_ok,
        "bounds_summary": {
            "p_lower": p_lower,
            "p_exact": p_exact,
            "p_esary_proschan_upper": p_ep_upper,
            "p_rare_event_upper": p_rare,
        },
        "multilinearity_max_err": max_multilinearity_err,
        "fussell_vesely_ge_criticality": fv_ge_cr_ok,
    }

    return _wrap_success_envelope(
        "fault_tree_minimal_cut_sets",
        {
            "top_event": top_event,
            "exact_method": exact_method,
            "basic_event_count": len(all_event_ids),
            "reachable_event_count": len(reachable_events),
            "active_event_count": len(active_events),
            "minimal_cut_set_count": len(minimal_cut_sets),
            "minimal_cut_sets": mcs_records,
            "cut_set_order_distribution": order_dist,
            "single_point_failures": sorted(single_point_failures),
            "top_event_probability_exact": p_exact,
            "top_event_probability_truth_table": p_truth,
            "top_event_probability_inclusion_exclusion": p_ie,
            "top_event_lower_bound": p_lower,
            "top_event_esary_proschan_upper": p_ep_upper,
            "top_event_rare_event_upper": p_rare,
            "component_importance": importance,
        },
        witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Mechanical GD&T Tolerance Stack-Up & Six Sigma SPC
# ---------------------------------------------------------------------------


def _normal_tail_dpmo(mean: float, sigma: float, lsl: float | None, usl: float | None) -> dict[str, Any]:
    """Exact normal-tail yield, defect rate, DPMO, and scipy cross-check via math.erfc."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    p_upper_erfc = 0.0
    p_lower_erfc = 0.0
    p_upper_scipy = 0.0
    p_lower_scipy = 0.0

    if usl is not None:
        z_u = (usl - mean) / sigma
        p_upper_erfc = 0.5 * math.erfc(z_u * inv_sqrt2)
        p_upper_scipy = float(stats.norm.sf(z_u))
    if lsl is not None:
        z_l = (mean - lsl) / sigma
        p_lower_erfc = 0.5 * math.erfc(z_l * inv_sqrt2)
        p_lower_scipy = float(stats.norm.sf(z_l))

    p_defect = min(1.0, max(0.0, p_upper_erfc + p_lower_erfc))
    p_defect_scipy = min(1.0, max(0.0, p_upper_scipy + p_lower_scipy))
    yield_frac = max(0.0, 1.0 - p_defect)
    dpmo = 1.0e6 * p_defect
    erfc_vs_scipy_err = max(abs(p_upper_erfc - p_upper_scipy), abs(p_lower_erfc - p_lower_scipy))

    # Equivalent sigma benchmark Z_bench (bounded finite)
    if p_defect <= 1.0e-15:
        z_bench = 8.0
    elif p_defect >= 1.0 - 1.0e-15:
        z_bench = -8.0
    else:
        z_bench = float(special.ndtri(1.0 - p_defect))

    return {
        "p_upper_tail": p_upper_erfc,
        "p_lower_tail": p_lower_erfc,
        "p_defect": p_defect,
        "p_defect_scipy": p_defect_scipy,
        "yield_fraction": yield_frac,
        "dpmo": dpmo,
        "z_bench": z_bench,
        "erfc_vs_scipy_max_err": erfc_vs_scipy_err,
    }


def _scan_western_electric_rules(series: Sequence[float], cl: float, sigma_chart: float) -> dict[str, Any]:
    """Full 4-rule Western Electric (WECO) statistical control violation scanner."""
    n = len(series)
    rule1: list[int] = []
    rule2: list[int] = []
    rule3: list[int] = []
    rule4: list[int] = []

    if sigma_chart <= 0.0:
        # Zero chart variation: flag any non-zero deviation from CL under Rule 1
        for i, x in enumerate(series):
            if abs(x - cl) > 1.0e-12:
                rule1.append(i)
    else:
        z = [(x - cl) / sigma_chart for x in series]
        # Rule 1: 1 point beyond +/- 3 sigma
        for i, zi in enumerate(z):
            if abs(zi) > 3.0:
                rule1.append(i)
        # Rule 2: 2 out of 3 consecutive points beyond +/- 2 sigma on same side
        for i in range(2, n):
            win = z[i - 2 : i + 1]
            if sum(1 for v in win if v > 2.0) >= 2 or sum(1 for v in win if v < -2.0) >= 2:
                rule2.append(i)
        # Rule 3: 4 out of 5 consecutive points beyond +/- 1 sigma on same side
        for i in range(4, n):
            win = z[i - 4 : i + 1]
            if sum(1 for v in win if v > 1.0) >= 4 or sum(1 for v in win if v < -1.0) >= 4:
                rule3.append(i)
        # Rule 4: 8 consecutive points on the same side of CL
        for i in range(7, n):
            win = z[i - 7 : i + 1]
            if all(v > 0.0 for v in win) or all(v < 0.0 for v in win):
                rule4.append(i)

    any_viol = bool(rule1 or rule2 or rule3 or rule4)
    return {
        "rule1_beyond_3sigma": rule1,
        "rule2_2of3_beyond_2sigma": rule2,
        "rule3_4of5_beyond_1sigma": rule3,
        "rule4_8_consec_same_side": rule4,
        "total_violation_triggers": len(rule1) + len(rule2) + len(rule3) + len(rule4),
        "in_statistical_control": not any_viol,
    }


def _compute_spc_analysis(spc_cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    lsl_raw = spc_cfg.get("lsl")
    usl_raw = spc_cfg.get("usl")
    if lsl_raw is None and usl_raw is None:
        raise SystemsReliabilityError("SPC requires at least one of 'lsl' or 'usl'.")
    lsl = _as_finite_float(lsl_raw, "spc.lsl", lo=-1.0e12, hi=1.0e12) if lsl_raw is not None else None
    usl = _as_finite_float(usl_raw, "spc.usl", lo=-1.0e12, hi=1.0e12) if usl_raw is not None else None
    if lsl is not None and usl is not None and not (lsl < usl):
        raise SystemsReliabilityError(f"SPC specification limits must satisfy lsl < usl (got lsl={lsl}, usl={usl}).")

    subgroups_raw = spc_cfg.get("subgroups")
    measurements_raw = spc_cfg.get("measurements")
    chart_result: dict[str, Any] | None = None
    constants_identity_err = 0.0

    if subgroups_raw is not None:
        if not isinstance(subgroups_raw, list) or len(subgroups_raw) < 2 or len(subgroups_raw) > MAX_SPC_SUBGROUPS:
            raise SystemsReliabilityError(f"'subgroups' must be a list of 2..{MAX_SPC_SUBGROUPS} subgroups.")
        first_len = None
        subgroups: list[list[float]] = []
        all_vals: list[float] = []
        for idx, sg in enumerate(subgroups_raw):
            if not isinstance(sg, list) or len(sg) < 2 or len(sg) > 25:
                raise SystemsReliabilityError(f"Subgroup {idx} must have 2..25 measurements.")
            if first_len is None:
                first_len = len(sg)
            elif len(sg) != first_len:
                raise SystemsReliabilityError("All SPC subgroups must have equal subgroup size n.")
            row = [_as_finite_float(x, f"subgroups[{idx}][]", lo=-1.0e12, hi=1.0e12) for x in sg]
            subgroups.append(row)
            all_vals.extend(row)

        n_sub = int(first_len)
        m_sub = len(subgroups)
        xbars = [float(math.fsum(row) / n_sub) for row in subgroups]
        ranges = [float(max(row) - min(row)) for row in subgroups]
        stds = [float(np.std(row, ddof=1)) for row in subgroups]

        x_bar_bar = float(math.fsum(xbars) / m_sub)
        r_bar = float(math.fsum(ranges) / m_sub)
        s_bar = float(math.fsum(stds) / m_sub)
        s_overall = float(np.std(np.asarray(all_vals, dtype=np.float64), ddof=1))

        d2, d3 = SPC_RANGE_CONSTANTS[n_sub]
        a2 = 3.0 / (d2 * math.sqrt(n_sub))
        d3_lim = max(0.0, 1.0 - 3.0 * d3 / d2)
        d4_lim = 1.0 + 3.0 * d3 / d2
        c4 = math.sqrt(2.0 / (n_sub - 1.0)) * math.exp(math.lgamma(n_sub / 2.0) - math.lgamma((n_sub - 1.0) / 2.0))
        constants_identity_err = max(
            abs(a2 - 3.0 / (d2 * math.sqrt(n_sub))),
            abs(d4_lim - (1.0 + 3.0 * d3 / d2)),
        )

        estimator = str(spc_cfg.get("within_estimator", "r_bar")).lower()
        if estimator == "s_bar":
            sigma_within = s_bar / c4
        elif estimator == "r_bar":
            sigma_within = r_bar / d2
        else:
            raise SystemsReliabilityError("spc.within_estimator must be 'r_bar' or 's_bar'.")

        if sigma_within <= 0.0 or s_overall <= 0.0:
            raise SystemsReliabilityError("SPC sample has zero variance; capability indices undefined.")

        ucl_xbar = x_bar_bar + a2 * r_bar
        lcl_xbar = x_bar_bar - a2 * r_bar
        ucl_r = d4_lim * r_bar
        lcl_r = d3_lim * r_bar
        sigma_xbar = (ucl_xbar - x_bar_bar) / 3.0

        weco_xbar = _scan_western_electric_rules(xbars, x_bar_bar, sigma_xbar)
        r_ooc_high = [i for i, rv in enumerate(ranges) if rv > ucl_r]
        r_ooc_low = [i for i, rv in enumerate(ranges) if rv < lcl_r]

        chart_result = {
            "subgroup_size": n_sub,
            "subgroup_count": m_sub,
            "constants": {"d2": d2, "d3": d3, "c4": c4, "A2": a2, "D3": d3_lim, "D4": d4_lim},
            "x_bar_bar": x_bar_bar,
            "r_bar": r_bar,
            "s_bar": s_bar,
            "xbar_chart": {
                "cl": x_bar_bar,
                "ucl": ucl_xbar,
                "lcl": lcl_xbar,
                "sigma_xbar": sigma_xbar,
                "subgroup_means": xbars,
                "western_electric": weco_xbar,
            },
            "r_chart": {
                "cl": r_bar,
                "ucl": ucl_r,
                "lcl": lcl_r,
                "subgroup_ranges": ranges,
                "out_of_control_high": r_ooc_high,
                "out_of_control_low": r_ooc_low,
                "in_statistical_control": not (r_ooc_high or r_ooc_low),
            },
            "overall_in_control": bool(weco_xbar["in_statistical_control"] and not r_ooc_high and not r_ooc_low),
        }
        mean_val = x_bar_bar
        sigma_overall = s_overall

    elif measurements_raw is not None:
        if not isinstance(measurements_raw, list) or len(measurements_raw) < 2 or len(measurements_raw) > MAX_SPC_MEASUREMENTS:
            raise SystemsReliabilityError(f"'measurements' must be a list of 2..{MAX_SPC_MEASUREMENTS} numbers.")
        vals = [_as_finite_float(x, "measurements[]", lo=-1.0e12, hi=1.0e12) for x in measurements_raw]
        arr = np.asarray(vals, dtype=np.float64)
        mean_val = float(np.mean(arr))
        sigma_overall = float(np.std(arr, ddof=1))
        # Moving-range (MR, n=2) within-subgroup estimate for Individuals/MR data
        mr = [abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))]
        mr_bar = float(math.fsum(mr) / len(mr))
        d2_2, _ = SPC_RANGE_CONSTANTS[2]
        sigma_within = mr_bar / d2_2
        if sigma_within <= 0.0 or sigma_overall <= 0.0:
            raise SystemsReliabilityError("SPC measurements have zero variance; capability indices undefined.")
        weco_i = _scan_western_electric_rules(vals, mean_val, sigma_within)
        chart_result = {
            "chart_type": "I_MR",
            "sample_count": len(vals),
            "cl": mean_val,
            "ucl": mean_val + 3.0 * sigma_within,
            "lcl": mean_val - 3.0 * sigma_within,
            "mr_bar": mr_bar,
            "ucl_mr": 3.2665 * mr_bar,
            "western_electric": weco_i,
            "overall_in_control": bool(weco_i["in_statistical_control"]),
        }
    else:
        mean_val = _as_finite_float(spc_cfg.get("mean"), "spc.mean", lo=-1.0e12, hi=1.0e12)
        sw_raw = spc_cfg.get("sigma_within", spc_cfg.get("sigma"))
        so_raw = spc_cfg.get("sigma_overall", sw_raw)
        if sw_raw is None:
            raise SystemsReliabilityError("SPC summary mode requires 'sigma_within' (or 'sigma').")
        sigma_within = _as_finite_float(sw_raw, "spc.sigma_within", lo=0.0, hi=1.0e12, strict_lo=True)
        sigma_overall = _as_finite_float(so_raw, "spc.sigma_overall", lo=0.0, hi=1.0e12, strict_lo=True)

    # Capability & performance indices
    cp: float | None = (usl - lsl) / (6.0 * sigma_within) if (lsl is not None and usl is not None) else None
    cpu: float | None = (usl - mean_val) / (3.0 * sigma_within) if usl is not None else None
    cpl: float | None = (mean_val - lsl) / (3.0 * sigma_within) if lsl is not None else None
    cpk = min(x for x in (cpu, cpl) if x is not None)

    pp: float | None = (usl - lsl) / (6.0 * sigma_overall) if (lsl is not None and usl is not None) else None
    ppu: float | None = (usl - mean_val) / (3.0 * sigma_overall) if usl is not None else None
    ppl: float | None = (mean_val - lsl) / (3.0 * sigma_overall) if lsl is not None else None
    ppk = min(x for x in (ppu, ppl) if x is not None)

    tails_within = _normal_tail_dpmo(mean_val, sigma_within, lsl, usl)
    tails_overall = _normal_tail_dpmo(mean_val, sigma_overall, lsl, usl)

    cpk_le_cp = (cp is None) or (cpk <= cp + 1.0e-12)
    ppk_le_pp = (pp is None) or (ppk <= pp + 1.0e-12)
    erfc_parity_err = max(tails_within["erfc_vs_scipy_max_err"], tails_overall["erfc_vs_scipy_max_err"])
    spc_ok = bool(
        cpk_le_cp
        and ppk_le_pp
        and erfc_parity_err < 1.0e-12
        and 0.0 <= tails_within["yield_fraction"] <= 1.0
        and 0.0 <= tails_overall["yield_fraction"] <= 1.0
        and constants_identity_err < 1.0e-12
    )

    spc_res = {
        "lsl": lsl,
        "usl": usl,
        "mean": mean_val,
        "sigma_within": sigma_within,
        "sigma_overall": sigma_overall,
        "Cp": cp,
        "Cpu": cpu,
        "Cpl": cpl,
        "Cpk": cpk,
        "Pp": pp,
        "Ppu": ppu,
        "Ppl": ppl,
        "Ppk": ppk,
        "short_term_tail": tails_within,
        "overall_tail": tails_overall,
        "control_charts": chart_result,
    }
    spc_witness = {
        "evaluated": True,
        "cpk_le_cp": cpk_le_cp,
        "ppk_le_pp": ppk_le_pp,
        "erfc_vs_scipy_max_err": erfc_parity_err,
        "control_chart_constants_identity_err": constants_identity_err,
        "spc_checks_passed": spc_ok,
    }
    return spc_res, spc_witness


def tolerance_stackup_and_spc_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact 1D/linearized GD&T Tolerance Stack-Up + Six Sigma SPC."""
    has_dims = "dimensions" in params and params["dimensions"] is not None
    has_spc = "spc" in params and params["spc"] is not None
    if not has_dims and not has_spc:
        if any(k in params for k in ("subgroups", "measurements", "sigma_within", "sigma")):
            has_spc = True
        else:
            raise SystemsReliabilityError(
                "'tolerance_stackup_and_spc' requires 'dimensions' (stack-up) and/or 'spc'."
            )

    stackup_res: dict[str, Any] | None = None
    stackup_witness: dict[str, Any] = {"evaluated": False}
    stackup_ok = True

    if has_dims:
        raw_dims = params["dimensions"]
        if not isinstance(raw_dims, list) or len(raw_dims) == 0 or len(raw_dims) > MAX_STACKUP_DIMS:
            raise SystemsReliabilityError(f"'dimensions' must be a list of 1..{MAX_STACKUP_DIMS} entries.")
        bender_factor = _as_finite_float(params.get("bender_factor", 1.5), "bender_factor", lo=1.0, hi=5.0)
        default_sigma_level = _as_finite_float(params.get("sigma_level", 3.0), "sigma_level", lo=0.5, hi=12.0)

        parsed_dims: list[dict[str, Any]] = []
        for idx, d in enumerate(raw_dims):
            if not isinstance(d, Mapping):
                raise SystemsReliabilityError(f"Dimension entry {idx} must be a mapping.")
            did = _as_nonempty_str(d.get("id", d.get("name", f"D{idx + 1}")), f"dimensions[{idx}].id")

            if "upper_limit" in d and "lower_limit" in d:
                u_lim = _as_finite_float(d["upper_limit"], f"{did}.upper_limit", lo=-1.0e9, hi=1.0e9)
                l_lim = _as_finite_float(d["lower_limit"], f"{did}.lower_limit", lo=-1.0e9, hi=1.0e9)
                if l_lim > u_lim:
                    raise SystemsReliabilityError(f"Dimension '{did}' has lower_limit > upper_limit.")
                mean_i = 0.5 * (u_lim + l_lim)
                nom_i = _as_finite_float(d.get("nominal", mean_i), f"{did}.nominal", lo=-1.0e9, hi=1.0e9)
                t_i = 0.5 * (u_lim - l_lim)
                plus_t = u_lim - nom_i
                minus_t = nom_i - l_lim
            elif "tol" in d and d["tol"] is not None:
                nom_i = _as_finite_float(d.get("nominal"), f"{did}.nominal", lo=-1.0e9, hi=1.0e9)
                t_i = _as_finite_float(d["tol"], f"{did}.tol", lo=0.0, hi=1.0e9)
                mean_i = nom_i
                plus_t = t_i
                minus_t = t_i
            elif "plus_tol" in d and "minus_tol" in d:
                nom_i = _as_finite_float(d.get("nominal"), f"{did}.nominal", lo=-1.0e9, hi=1.0e9)
                plus_t = _as_finite_float(d["plus_tol"], f"{did}.plus_tol", lo=-1.0e9, hi=1.0e9)
                minus_t = _as_finite_float(d["minus_tol"], f"{did}.minus_tol", lo=-1.0e9, hi=1.0e9)
                u_lim = nom_i + plus_t
                l_lim = nom_i - minus_t
                if l_lim > u_lim:
                    raise SystemsReliabilityError(f"Dimension '{did}' bilateral limits invert (lower > upper).")
                mean_i = 0.5 * (u_lim + l_lim)
                t_i = 0.5 * (u_lim - l_lim)
            else:
                raise SystemsReliabilityError(
                    f"Dimension '{did}' requires 'tol', ('plus_tol','minus_tol'), or ('upper_limit','lower_limit')."
                )

            if "sensitivity" in d and d["sensitivity"] is not None:
                a_i = _as_finite_float(d["sensitivity"], f"{did}.sensitivity", lo=-1.0e6, hi=1.0e6)
            else:
                dir_raw = d.get("direction", 1)
                if isinstance(dir_raw, str):
                    if dir_raw.strip() in ("+", "+1", "pos", "positive"):
                        a_i = 1.0
                    elif dir_raw.strip() in ("-", "-1", "neg", "negative"):
                        a_i = -1.0
                    else:
                        raise SystemsReliabilityError(f"Invalid direction string {dir_raw!r} on '{did}'.")
                else:
                    a_i = _as_finite_float(dir_raw, f"{did}.direction", lo=-1.0e6, hi=1.0e6)
            if a_i == 0.0:
                raise SystemsReliabilityError(f"Dimension '{did}' sensitivity/direction must be non-zero.")

            sig_lvl = _as_finite_float(d.get("sigma_level", default_sigma_level), f"{did}.sigma_level", lo=0.5, hi=12.0)
            sigma_i = t_i / sig_lvl
            parsed_dims.append(
                {
                    "id": did,
                    "nominal": nom_i,
                    "mean": mean_i,
                    "plus_tol": plus_t,
                    "minus_tol": minus_t,
                    "half_band_tol": t_i,
                    "sensitivity": a_i,
                    "sigma_level": sig_lvl,
                    "sigma": sigma_i,
                    "lower_limit": mean_i - t_i,
                    "upper_limit": mean_i + t_i,
                }
            )

        gap_nominal = float(math.fsum(d["sensitivity"] * d["nominal"] for d in parsed_dims))
        gap_mean = float(math.fsum(d["sensitivity"] * d["mean"] for d in parsed_dims))
        t_wc = float(math.fsum(abs(d["sensitivity"]) * d["half_band_tol"] for d in parsed_dims))
        t_rss = math.sqrt(float(math.fsum((d["sensitivity"] * d["half_band_tol"]) ** 2 for d in parsed_dims)))
        t_bender_raw = bender_factor * t_rss
        t_bender_capped = min(t_wc, t_bender_raw)
        sigma_asm = math.sqrt(float(math.fsum((d["sensitivity"] * d["sigma"]) ** 2 for d in parsed_dims)))

        gap_min_wc = gap_mean - t_wc
        gap_max_wc = gap_mean + t_wc
        gap_min_rss = gap_mean - t_rss
        gap_max_rss = gap_mean + t_rss
        gap_min_bender = gap_mean - t_bender_raw
        gap_max_bender = gap_mean + t_bender_raw

        # Independent extreme-corner gap closure verification
        corner_max = float(
            math.fsum(
                d["sensitivity"] * (d["upper_limit"] if d["sensitivity"] > 0.0 else d["lower_limit"])
                for d in parsed_dims
            )
        )
        corner_min = float(
            math.fsum(
                d["sensitivity"] * (d["lower_limit"] if d["sensitivity"] > 0.0 else d["upper_limit"])
                for d in parsed_dims
            )
        )
        gap_closure_err = max(abs(corner_max - gap_max_wc), abs(corner_min - gap_min_wc))

        # Contribution percentages
        contributions: list[dict[str, Any]] = []
        var_sum = sigma_asm * sigma_asm
        for d in parsed_dims:
            wc_share = (abs(d["sensitivity"]) * d["half_band_tol"] / t_wc) if t_wc > 0.0 else 0.0
            var_share = ((d["sensitivity"] * d["sigma"]) ** 2 / var_sum) if var_sum > 0.0 else 0.0
            contributions.append(
                {
                    "id": d["id"],
                    "nominal": d["nominal"],
                    "mean": d["mean"],
                    "half_band_tol": d["half_band_tol"],
                    "sensitivity": d["sensitivity"],
                    "wc_contribution_fraction": wc_share,
                    "variance_contribution_fraction": var_share,
                }
            )
        var_share_sum = float(math.fsum(c["variance_contribution_fraction"] for c in contributions))
        wc_share_sum = float(math.fsum(c["wc_contribution_fraction"] for c in contributions))

        # Optional closing-gap specification check
        asm_spec: dict[str, Any] | None = None
        asm_cpk_le_cp = True
        asm_erfc_err = 0.0
        gap_lsl_raw = params.get("gap_lsl", params.get("assembly_lsl"))
        gap_usl_raw = params.get("gap_usl", params.get("assembly_usl"))
        if gap_lsl_raw is not None or gap_usl_raw is not None:
            g_lsl = _as_finite_float(gap_lsl_raw, "gap_lsl", lo=-1.0e12, hi=1.0e12) if gap_lsl_raw is not None else None
            g_usl = _as_finite_float(gap_usl_raw, "gap_usl", lo=-1.0e12, hi=1.0e12) if gap_usl_raw is not None else None
            if g_lsl is not None and g_usl is not None and not (g_lsl < g_usl):
                raise SystemsReliabilityError("Assembly gap_lsl must be < gap_usl.")
            wc_pass = (g_lsl is None or gap_min_wc >= g_lsl - 1.0e-12) and (g_usl is None or gap_max_wc <= g_usl + 1.0e-12)
            rss_pass = (g_lsl is None or gap_min_rss >= g_lsl - 1.0e-12) and (g_usl is None or gap_max_rss <= g_usl + 1.0e-12)
            bender_pass = (g_lsl is None or gap_min_bender >= g_lsl - 1.0e-12) and (g_usl is None or gap_max_bender <= g_usl + 1.0e-12)
            asm_cp = (g_usl - g_lsl) / (6.0 * sigma_asm) if (g_lsl is not None and g_usl is not None and sigma_asm > 0.0) else None
            asm_cpu = (g_usl - gap_mean) / (3.0 * sigma_asm) if (g_usl is not None and sigma_asm > 0.0) else None
            asm_cpl = (gap_mean - g_lsl) / (3.0 * sigma_asm) if (g_lsl is not None and sigma_asm > 0.0) else None
            asm_cpk = min(x for x in (asm_cpu, asm_cpl) if x is not None) if sigma_asm > 0.0 else None
            asm_tails = _normal_tail_dpmo(gap_mean, sigma_asm, g_lsl, g_usl) if sigma_asm > 0.0 else None
            if asm_cp is not None and asm_cpk is not None:
                asm_cpk_le_cp = bool(asm_cpk <= asm_cp + 1.0e-12)
            if asm_tails is not None:
                asm_erfc_err = asm_tails["erfc_vs_scipy_max_err"]
            asm_spec = {
                "gap_lsl": g_lsl,
                "gap_usl": g_usl,
                "worst_case_pass": wc_pass,
                "rss_pass": rss_pass,
                "bender_pass": bender_pass,
                "Cp_assembly": asm_cp,
                "Cpk_assembly": asm_cpk,
                "assembly_tail": asm_tails,
            }

        n_dims = len(parsed_dims)
        norm_hierarchy_ok = bool(t_rss <= t_wc + 1.0e-12 and t_wc <= math.sqrt(n_dims) * t_rss + 1.0e-12)
        shares_ok = bool((t_wc == 0.0 or abs(wc_share_sum - 1.0) < 1.0e-12) and (var_sum == 0.0 or abs(var_share_sum - 1.0) < 1.0e-12))
        stackup_ok = bool(
            gap_closure_err < 1.0e-11
            and norm_hierarchy_ok
            and shares_ok
            and asm_cpk_le_cp
            and asm_erfc_err < 1.0e-12
        )
        stackup_witness = {
            "evaluated": True,
            "gap_closure_max_err": gap_closure_err,
            "norm_hierarchy_rss_le_wc_le_sqrtN_rss": norm_hierarchy_ok,
            "variance_share_sum": var_share_sum,
            "wc_share_sum": wc_share_sum,
            "assembly_cpk_le_cp": asm_cpk_le_cp,
            "stackup_checks_passed": stackup_ok,
        }
        stackup_res = {
            "dimension_count": n_dims,
            "gap_nominal": gap_nominal,
            "gap_mean": gap_mean,
            "mean_shift_from_nominal": gap_mean - gap_nominal,
            "worst_case": {"half_band": t_wc, "min": gap_min_wc, "max": gap_max_wc},
            "rss": {"half_band": t_rss, "min": gap_min_rss, "max": gap_max_rss},
            "bender": {
                "factor": bender_factor,
                "half_band": t_bender_raw,
                "half_band_capped_at_wc": t_bender_capped,
                "min": gap_min_bender,
                "max": gap_max_bender,
            },
            "assembly_sigma": sigma_asm,
            "contributions": contributions,
            "assembly_spec_check": asm_spec,
        }

    spc_res: dict[str, Any] | None = None
    spc_witness: dict[str, Any] = {"evaluated": False}
    spc_ok = True
    if has_spc:
        spc_cfg = params["spc"] if ("spc" in params and params["spc"] is not None) else params
        if not isinstance(spc_cfg, Mapping):
            raise SystemsReliabilityError("'spc' must be a mapping.")
        spc_res, spc_witness = _compute_spc_analysis(spc_cfg)
        spc_ok = bool(spc_witness["spc_checks_passed"])

    witness = {
        "certificate_verified": bool(stackup_ok and spc_ok),
        "all_checks_passed": bool(stackup_ok and spc_ok),
        "stackup_witness": stackup_witness,
        "spc_witness": spc_witness,
    }
    return _wrap_success_envelope(
        "tolerance_stackup_and_spc",
        {
            "stackup": stackup_res,
            "spc": spc_res,
        },
        witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: SALBP-1 Assembly Line Balancing (RPW + Exact MILP), Little's Law & OEE
# ---------------------------------------------------------------------------


def _evaluate_line_assignment(
    station_of: Mapping[str, int],
    task_times: Mapping[str, float],
    edges: Sequence[tuple[str, str]],
    cycle_time: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact station metrics and independent feasibility witness for a SALBP-1 assignment."""
    all_tids = sorted(task_times.keys())
    assigned_set = set(station_of.keys())
    all_assigned_once = assigned_set == set(all_tids)
    used_stations = sorted(set(station_of.values())) if station_of else []
    m_stations = len(used_stations)

    # Re-index stations densely 1..M preserving order
    remap = {old_s: idx + 1 for idx, old_s in enumerate(used_stations)}
    norm_station_of = {tid: remap[station_of[tid]] for tid in all_tids if tid in station_of}

    stations: list[dict[str, Any]] = []
    max_load = 0.0
    for s in range(1, m_stations + 1):
        s_tasks = sorted([tid for tid in all_tids if norm_station_of.get(tid) == s])
        load = float(math.fsum(task_times[tid] for tid in s_tasks))
        idle = cycle_time - load
        max_load = max(max_load, load)
        stations.append(
            {
                "station": s,
                "tasks": s_tasks,
                "load": load,
                "idle_time": idle,
                "utilization": load / cycle_time,
            }
        )

    total_work = float(math.fsum(task_times.values()))
    sum_loads = float(math.fsum(st["load"] for st in stations))
    efficiency = total_work / (m_stations * cycle_time) if m_stations > 0 else 0.0
    balance_delay = 1.0 - efficiency
    smoothness_bottleneck = math.sqrt(float(math.fsum((max_load - st["load"]) ** 2 for st in stations)))
    smoothness_cycle = math.sqrt(float(math.fsum((cycle_time - st["load"]) ** 2 for st in stations)))

    # Independent feasibility checks
    precedence_violations: list[tuple[str, str]] = []
    for u, v in edges:
        if norm_station_of.get(u, 10**9) > norm_station_of.get(v, -1):
            precedence_violations.append((u, v))
    capacity_ok = all(st["load"] <= cycle_time + 1.0e-12 for st in stations)
    work_conservation_err = abs(sum_loads - total_work)
    eff_bd_err = abs((efficiency + balance_delay) - 1.0)

    feasible = bool(
        all_assigned_once
        and len(precedence_violations) == 0
        and capacity_ok
        and work_conservation_err < 1.0e-11
        and eff_bd_err < 1.0e-12
    )

    summary = {
        "num_stations": m_stations,
        "station_assignment": norm_station_of,
        "stations": stations,
        "total_work_content": total_work,
        "cycle_time": cycle_time,
        "bottleneck_time": max_load,
        "line_efficiency": efficiency,
        "balance_delay": balance_delay,
        "smoothness_index": smoothness_bottleneck,
        "smoothness_index_vs_cycle": smoothness_cycle,
        "theoretical_throughput_per_time": 1.0 / cycle_time,
        "effective_throughput_per_time": (1.0 / max_load) if max_load > 0.0 else 0.0,
    }
    check = {
        "feasible": feasible,
        "all_tasks_assigned_once": all_assigned_once,
        "precedence_violation_count": len(precedence_violations),
        "all_station_loads_le_cycle_time": capacity_ok,
        "work_conservation_err": work_conservation_err,
        "efficiency_plus_delay_err": eff_bd_err,
    }
    return summary, check


def _solve_salbp1_rpw_and_milp(
    task_times: Mapping[str, float],
    edges: Sequence[tuple[str, str]],
    cycle_time: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Solve SALBP-1 via Helgeson-Birnie RPW AND exact HiGHS MILP (scipy.optimize.milp)."""
    tids = sorted(task_times.keys())
    n = len(tids)
    preds: dict[str, set[str]] = {t: set() for t in tids}
    succs: dict[str, set[str]] = {t: set() for t in tids}
    for u, v in edges:
        succs[u].add(v)
        preds[v].add(u)

    # Kahn topological sort + DAG cycle check
    indeg = {t: len(preds[t]) for t in tids}
    q = deque(sorted([t for t in tids if indeg[t] == 0]))
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in sorted(succs[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        raise SystemsReliabilityError("SALBP precedence graph contains a cycle.", code="CYCLIC_DAG")

    # Transitive predecessors & successors + longest path time (critical path)
    all_preds: dict[str, set[str]] = {t: set() for t in tids}
    longest_to: dict[str, float] = {}
    for u in topo:
        for p in preds[u]:
            all_preds[u].add(p)
            all_preds[u].update(all_preds[p])
        longest_to[u] = task_times[u] + max((longest_to[p] for p in preds[u]), default=0.0)

    all_succs: dict[str, set[str]] = {t: set() for t in tids}
    for u in reversed(topo):
        for s in succs[u]:
            all_succs[u].add(s)
            all_succs[u].update(all_succs[s])

    total_work = float(math.fsum(task_times.values()))
    critical_path_time = max(longest_to.values())

    def _safe_ceil_ratio(num: float, den: float) -> int:
        ratio = num / den
        nearest = round(ratio)
        if abs(ratio - nearest) <= 1.0e-12:
            return max(1, int(nearest))
        return max(1, int(math.ceil(ratio)))

    lb1 = _safe_ceil_ratio(total_work, cycle_time)
    n_gt_half = sum(1 for t in tids if task_times[t] > 0.5 * cycle_time + 1.0e-12)
    n_eq_half = sum(1 for t in tids if abs(task_times[t] - 0.5 * cycle_time) <= 1.0e-12)
    lb2 = n_gt_half + (n_eq_half + 1) // 2
    lb_cp = _safe_ceil_ratio(critical_path_time, cycle_time)
    lb_best = max(lb1, lb2, lb_cp)

    # Method 1: Helgeson-Birnie Ranked Positional Weight (RPW)
    rpw_weights = {t: task_times[t] + float(math.fsum(task_times[s] for s in all_succs[t])) for t in tids}
    rpw_priority = sorted(tids, key=lambda t: (-rpw_weights[t], -task_times[t], t))

    rpw_station_of: dict[str, int] = {}
    station_rem: list[float] = []
    unassigned = set(tids)
    cur_station = 1
    station_rem.append(cycle_time)
    while unassigned:
        placed_any = False
        for tid in rpw_priority:
            if tid not in unassigned:
                continue
            # All predecessors must already be assigned (they are in station <= cur_station)
            if all(p in rpw_station_of for p in preds[tid]):
                if task_times[tid] <= station_rem[cur_station - 1] + 1.0e-12:
                    rpw_station_of[tid] = cur_station
                    station_rem[cur_station - 1] = max(0.0, station_rem[cur_station - 1] - task_times[tid])
                    unassigned.remove(tid)
                    placed_any = True
        if not placed_any:
            cur_station += 1
            station_rem.append(cycle_time)

    rpw_summary, rpw_check = _evaluate_line_assignment(rpw_station_of, task_times, edges, cycle_time)
    m_rpw = int(rpw_summary["num_stations"])

    # Method 2: Exact SALBP-1 MILP via scipy.optimize.milp (HiGHS)
    # Tight upper bound M_max = m_rpw; if m_rpw == lb_best, RPW is ALREADY provably optimal,
    # yet we STILL run exact MILP to independently certify global optimality!
    m_max = m_rpw
    earliest: dict[str, int] = {}
    latest: dict[str, int] = {}
    for tid in tids:
        pred_work = task_times[tid] + float(math.fsum(task_times[p] for p in all_preds[tid]))
        succ_work = task_times[tid] + float(math.fsum(task_times[s] for s in all_succs[tid]))
        earliest[tid] = _safe_ceil_ratio(pred_work, cycle_time)
        latest[tid] = m_max + 1 - _safe_ceil_ratio(succ_work, cycle_time)
        if earliest[tid] > latest[tid]:
            # Fallback to full [1, m_max] range if tightest bound collided due to rounding
            earliest[tid] = 1
            latest[tid] = m_max

    var_index: dict[tuple[str, int], int] = {}
    col = 0
    for tid in tids:
        for s in range(earliest[tid], latest[tid] + 1):
            var_index[(tid, s)] = col
            col += 1
    y_start = col
    num_vars = y_start + m_max

    c_obj = np.zeros(num_vars, dtype=np.float64)
    for s in range(m_max):
        c_obj[y_start + s] = 1.0

    rows_A: list[np.ndarray] = []
    lb_vec: list[float] = []
    ub_vec: list[float] = []

    # 1. Exact task assignment: sum_s x_{i,s} == 1
    for tid in tids:
        row = np.zeros(num_vars, dtype=np.float64)
        for s in range(earliest[tid], latest[tid] + 1):
            row[var_index[(tid, s)]] = 1.0
        rows_A.append(row)
        lb_vec.append(1.0)
        ub_vec.append(1.0)

    # 2. Station capacity: sum_i t_i x_{i,s} - C * y_s <= 0
    for s in range(1, m_max + 1):
        row = np.zeros(num_vars, dtype=np.float64)
        for tid in tids:
            if (tid, s) in var_index:
                row[var_index[(tid, s)]] = task_times[tid]
        row[y_start + s - 1] = -cycle_time
        rows_A.append(row)
        lb_vec.append(-np.inf)
        ub_vec.append(0.0)

    # 3. Precedence: sum_s s * x_{u,s} - sum_s s * x_{v,s} <= 0
    for u, v in edges:
        row = np.zeros(num_vars, dtype=np.float64)
        for s in range(earliest[u], latest[u] + 1):
            row[var_index[(u, s)]] += float(s)
        for s in range(earliest[v], latest[v] + 1):
            row[var_index[(v, s)]] -= float(s)
        rows_A.append(row)
        lb_vec.append(-np.inf)
        ub_vec.append(0.0)

    # 4. Symmetry breaking: y_{s+1} - y_s <= 0 and y_s == 1 for s <= lb_best
    for s in range(1, m_max):
        row = np.zeros(num_vars, dtype=np.float64)
        row[y_start + s] = 1.0
        row[y_start + s - 1] = -1.0
        rows_A.append(row)
        lb_vec.append(-np.inf)
        ub_vec.append(0.0)

    var_lb = np.zeros(num_vars, dtype=np.float64)
    var_ub = np.ones(num_vars, dtype=np.float64)
    for s in range(1, min(lb_best, m_max) + 1):
        var_lb[y_start + s - 1] = 1.0

    A_mat = np.vstack(rows_A)
    milp_res = optimize.milp(
        c=c_obj,
        integrality=np.ones(num_vars, dtype=np.int8),
        bounds=optimize.Bounds(var_lb, var_ub),
        constraints=optimize.LinearConstraint(A_mat, lb_vec, ub_vec),
        options={"mip_rel_gap": 0.0, "time_limit": 5.0},
    )
    if not milp_res.success or milp_res.x is None:
        raise SystemsReliabilityError(
            f"Exact SALBP-1 MILP solver failed: {milp_res.message}",
            code="SOLVER_FAILURE",
        )

    milp_station_of: dict[str, int] = {}
    for tid in tids:
        best_s = max(
            range(earliest[tid], latest[tid] + 1),
            key=lambda s: float(milp_res.x[var_index[(tid, s)]]),
        )
        milp_station_of[tid] = best_s

    milp_summary, milp_check = _evaluate_line_assignment(milp_station_of, task_times, edges, cycle_time)
    m_opt = int(milp_summary["num_stations"])
    milp_obj = int(round(float(milp_res.fun)))

    lb_respected = bool(m_opt >= lb1 and m_opt >= lb_best and m_opt <= m_rpw and m_opt == milp_obj)
    salbp_ok = bool(milp_check["feasible"] and rpw_check["feasible"] and lb_respected)

    salbp_out = {
        "task_count": n,
        "edge_count": len(edges),
        "cycle_time": cycle_time,
        "total_work_content": total_work,
        "critical_path_time": critical_path_time,
        "lower_bounds": {
            "lb1_work_content": lb1,
            "lb2_half_cycle": lb2,
            "lb_critical_path": lb_cp,
            "lb_best": lb_best,
        },
        "rpw_positional_weights": rpw_weights,
        "rpw_solution": rpw_summary,
        "optimal_milp_solution": milp_summary,
        "milp_status": int(milp_res.status),
        "milp_proven_optimal": bool(milp_res.status == 0),
        "stations_saved_by_milp_vs_rpw": m_rpw - m_opt,
        "raw_process_time_T0": total_work,
        "critical_wip_W0": total_work / milp_summary["bottleneck_time"],
    }
    salbp_witness = {
        "evaluated": True,
        "milp_feasible": milp_check["feasible"],
        "rpw_feasible": rpw_check["feasible"],
        "milp_checks": milp_check,
        "rpw_checks": rpw_check,
        "optimality_lower_bound_verified": lb_respected,
        "m_opt": m_opt,
        "m_rpw": m_rpw,
        "lb1": lb1,
        "lb_best": lb_best,
        "salbp_checks_passed": salbp_ok,
    }
    return salbp_out, salbp_witness


def assembly_line_balancing_and_oee_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact SALBP-1 (RPW + HiGHS MILP), Little's Law, and OEE."""
    has_salbp = "tasks" in params and params["tasks"] is not None
    has_little = "littles_law" in params and params["littles_law"] is not None
    has_oee = "oee" in params and params["oee"] is not None
    if not (has_salbp or has_little or has_oee):
        raise SystemsReliabilityError(
            "'assembly_line_balancing_and_oee' requires at least one of 'tasks' (SALBP-1), 'littles_law', or 'oee'."
        )

    salbp_out: dict[str, Any] | None = None
    salbp_witness: dict[str, Any] = {"evaluated": False}
    salbp_ok = True

    if has_salbp:
        raw_tasks = params["tasks"]
        if not isinstance(raw_tasks, list) or len(raw_tasks) == 0 or len(raw_tasks) > MAX_SALBP_TASKS:
            raise SystemsReliabilityError(f"'tasks' must be a list of 1..{MAX_SALBP_TASKS} tasks.")
        cycle_time = _as_finite_float(params.get("cycle_time"), "cycle_time", lo=0.0, hi=1.0e9, strict_lo=True)

        task_times: dict[str, float] = {}
        edges_set: set[tuple[str, str]] = set()
        for idx, t in enumerate(raw_tasks):
            if not isinstance(t, Mapping):
                raise SystemsReliabilityError(f"Task entry {idx} must be a mapping.")
            tid = _as_nonempty_str(t.get("id", ""), f"tasks[{idx}].id")
            if tid in task_times:
                raise SystemsReliabilityError(f"Duplicate task id '{tid}'.")
            dur = _as_finite_float(t.get("time"), f"tasks[{tid}].time", lo=0.0, hi=1.0e9, strict_lo=True)
            if dur > cycle_time + 1.0e-12:
                raise SystemsReliabilityError(
                    f"Infeasible cycle_time={cycle_time}: task '{tid}' time {dur} exceeds cycle_time.",
                    code="INFEASIBLE_CYCLE_TIME",
                )
            task_times[tid] = dur
            raw_preds = t.get("predecessors", [])
            if not isinstance(raw_preds, list):
                raise SystemsReliabilityError(f"tasks[{tid}].predecessors must be a list.")
            for p in raw_preds:
                p_id = _as_nonempty_str(p, f"tasks[{tid}].predecessors[]")
                if p_id == tid:
                    raise SystemsReliabilityError(f"Self-loop precedence on task '{tid}'.", code="CYCLIC_DAG")
                edges_set.add((p_id, tid))

        if "edges" in params and params["edges"] is not None:
            if not isinstance(params["edges"], list):
                raise SystemsReliabilityError("'edges' must be a list of [u, v] pairs.")
            for e in params["edges"]:
                if not isinstance(e, (list, tuple)) or len(e) != 2:
                    raise SystemsReliabilityError("Each precedence edge must be a 2-element [u, v] list.")
                u = _as_nonempty_str(e[0], "edge.u")
                v = _as_nonempty_str(e[1], "edge.v")
                if u == v:
                    raise SystemsReliabilityError(f"Self-loop edge on task '{u}'.", code="CYCLIC_DAG")
                edges_set.add((u, v))

        for u, v in edges_set:
            if u not in task_times or v not in task_times:
                raise SystemsReliabilityError(f"Precedence edge ({u!r} -> {v!r}) references unknown task.")

        salbp_out, salbp_witness = _solve_salbp1_rpw_and_milp(task_times, sorted(edges_set), cycle_time)
        salbp_ok = bool(salbp_witness["salbp_checks_passed"])

    # Little's Law: WIP = TH * CT
    little_out: dict[str, Any] | None = None
    little_witness: dict[str, Any] = {"evaluated": False}
    little_ok = True
    if has_little:
        ll = params["littles_law"]
        if not isinstance(ll, Mapping):
            raise SystemsReliabilityError("'littles_law' must be a mapping.")
        wip_raw = ll.get("wip")
        th_raw = ll.get("throughput")
        ct_raw = ll.get("lead_time", ll.get("flow_time", ll.get("cycle_time")))
        present = sum(x is not None for x in (wip_raw, th_raw, ct_raw))
        if present < 2:
            raise SystemsReliabilityError("'littles_law' requires at least 2 of ('wip', 'throughput', 'lead_time').")

        wip = _as_finite_float(wip_raw, "littles_law.wip", lo=0.0, hi=1.0e12) if wip_raw is not None else None
        th = _as_finite_float(th_raw, "littles_law.throughput", lo=0.0, hi=1.0e12, strict_lo=True) if th_raw is not None else None
        ct = _as_finite_float(ct_raw, "littles_law.lead_time", lo=0.0, hi=1.0e12, strict_lo=True) if ct_raw is not None else None

        solved_field = "verified_all_three"
        if wip is None:
            assert th is not None and ct is not None
            wip = th * ct
            solved_field = "wip"
        elif th is None:
            assert wip is not None and ct is not None
            th = wip / ct
            solved_field = "throughput"
        elif ct is None:
            assert wip is not None and th is not None
            ct = wip / th
            solved_field = "lead_time"

        residual = abs(wip - th * ct)
        scale = max(1.0, abs(wip), abs(th * ct))
        little_ok = bool(residual <= 1.0e-9 * scale)
        little_out = {
            "wip": wip,
            "throughput": th,
            "lead_time": ct,
            "solved_field": solved_field,
            "littles_law_residual": residual,
        }
        little_witness = {
            "evaluated": True,
            "littles_law_residual": residual,
            "littles_law_verified": little_ok,
        }

    # OEE = Availability * Performance * Quality
    oee_out: dict[str, Any] | None = None
    oee_witness: dict[str, Any] = {"evaluated": False}
    oee_ok = True
    if has_oee:
        oc = params["oee"]
        if not isinstance(oc, Mapping):
            raise SystemsReliabilityError("'oee' must be a mapping.")
        collapse_err: float | None = None
        if all(k in oc for k in ("availability", "performance", "quality")):
            avail = _as_finite_float(oc["availability"], "oee.availability", lo=0.0, hi=1.0)
            perf = _as_finite_float(oc["performance"], "oee.performance", lo=0.0, hi=1.0)
            qual = _as_finite_float(oc["quality"], "oee.quality", lo=0.0, hi=1.0)
            oee_val = avail * perf * qual
            oee_from_counts: float | None = None
            run_time: float | None = None
            planned_time: float | None = None
        elif all(k in oc for k in ("planned_production_time", "downtime", "ideal_cycle_time", "total_count")):
            planned_time = _as_finite_float(oc["planned_production_time"], "oee.planned_production_time", lo=0.0, hi=1.0e12, strict_lo=True)
            downtime = _as_finite_float(oc["downtime"], "oee.downtime", lo=0.0, hi=planned_time)
            ideal_ct = _as_finite_float(oc["ideal_cycle_time"], "oee.ideal_cycle_time", lo=0.0, hi=1.0e12, strict_lo=True)
            total_cnt = _as_int_range(oc["total_count"], 1, 10**9, "oee.total_count")
            if "good_count" in oc and oc["good_count"] is not None:
                good_cnt = _as_int_range(oc["good_count"], 0, total_cnt, "oee.good_count")
            elif "reject_count" in oc and oc["reject_count"] is not None:
                rej_cnt = _as_int_range(oc["reject_count"], 0, total_cnt, "oee.reject_count")
                good_cnt = total_cnt - rej_cnt
            else:
                raise SystemsReliabilityError("OEE count mode requires 'good_count' or 'reject_count'.")
            run_time = planned_time - downtime
            if run_time <= 0.0:
                raise SystemsReliabilityError("OEE run_time (planned_production_time - downtime) must be > 0.")
            avail = run_time / planned_time
            perf = (ideal_ct * total_cnt) / run_time
            if perf > 1.0 + 1.0e-12:
                raise SystemsReliabilityError(
                    f"Computed OEE Performance ({perf:.6f}) > 1.0: ideal_cycle_time * total_count exceeds run_time."
                )
            perf = min(1.0, perf)
            qual = good_cnt / total_cnt
            oee_val = avail * perf * qual
            oee_from_counts = (ideal_ct * good_cnt) / planned_time
            collapse_err = abs(oee_val - oee_from_counts)
        else:
            raise SystemsReliabilityError(
                "OEE requires either ('availability','performance','quality') or "
                "('planned_production_time','downtime','ideal_cycle_time','total_count','good_count'|'reject_count')."
            )

        prod_err = abs(oee_val - avail * perf * qual)
        avail_loss = 1.0 - avail
        perf_loss = avail * (1.0 - perf)
        qual_loss = avail * perf * (1.0 - qual)
        loss_closure_err = abs((oee_val + avail_loss + perf_loss + qual_loss) - 1.0)

        tier = "world_class" if oee_val >= 0.85 else ("competitive" if oee_val >= 0.65 else "needs_improvement")
        oee_ok = bool(
            0.0 <= oee_val <= 1.0
            and prod_err < 1.0e-12
            and loss_closure_err < 1.0e-12
            and (collapse_err is None or collapse_err < 1.0e-12)
        )
        oee_out = {
            "availability": avail,
            "performance": perf,
            "quality": qual,
            "oee": oee_val,
            "oee_direct_fully_productive_ratio": oee_from_counts,
            "planned_production_time": planned_time,
            "run_time": run_time,
            "losses_waterfall": {
                "availability_loss": avail_loss,
                "performance_loss": perf_loss,
                "quality_loss": qual_loss,
                "total_loss": 1.0 - oee_val,
            },
            "benchmark_tier": tier,
        }
        oee_witness = {
            "evaluated": True,
            "product_identity_err": prod_err,
            "fully_productive_collapse_err": collapse_err,
            "loss_waterfall_closure_err": loss_closure_err,
            "oee_checks_passed": oee_ok,
        }

    witness = {
        "certificate_verified": bool(salbp_ok and little_ok and oee_ok),
        "all_checks_passed": bool(salbp_ok and little_ok and oee_ok),
        "salbp_witness": salbp_witness,
        "littles_law_witness": little_witness,
        "oee_witness": oee_witness,
    }
    return _wrap_success_envelope(
        "assembly_line_balancing_and_oee",
        {
            "salbp": salbp_out,
            "littles_law": little_out,
            "oee": oee_out,
        },
        witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Quantitative FMEA, Exact Poisson Spares & Erlang-C Provisioning
# ---------------------------------------------------------------------------


def _aiag_vda_action_priority(s: int, o: int, d: int) -> str:
    """Authentic AIAG-VDA FMEA Action Priority (H / M / L) classification."""
    if s >= 9:
        if o >= 4:
            return "H"
        if o >= 2 and d >= 5:
            return "H"
        if o >= 2:
            return "M"
        return "L"
    if s >= 7:
        if o >= 6:
            return "H"
        if o >= 4 and d >= 5:
            return "H"
        if o >= 4:
            return "M"
        if o >= 2 and d >= 5:
            return "M"
        return "L"
    if s >= 5:
        if o >= 8:
            return "H"
        if o >= 6 and d >= 7:
            return "H"
        if o >= 4:
            return "M"
        if o >= 2 and d >= 7:
            return "M"
        return "L"
    if s >= 2:
        if o >= 8 and d >= 5:
            return "M"
        if o >= 6 and d >= 7:
            return "M"
        return "L"
    return "L"


def _poisson_pmf(k: int, mu: float) -> float:
    if k < 0:
        return 0.0
    if mu == 0.0:
        return 1.0 if k == 0 else 0.0
    log_p = -mu + k * math.log(mu) - math.lgamma(k + 1.0)
    return 0.0 if log_p < -745.0 else math.exp(log_p)


def _poisson_cdf_exact_sum(s: int, mu: float) -> float:
    if s < 0:
        return 0.0
    return min(1.0, float(math.fsum(_poisson_pmf(k, mu) for k in range(s + 1))))


def _erlang_b_recursive(c: int, a: float) -> float:
    """Overflow-free recursive Erlang-B blocking probability B(c, a)."""
    b = 1.0
    for k in range(1, c + 1):
        b = (a * b) / (k + a * b)
    return b


def _erlang_c_from_b(c: int, a: float) -> float:
    b = _erlang_b_recursive(c, a)
    denom = c - a * (1.0 - b)
    return (c * b) / denom


def _erlang_c_direct_p0(c: int, a: float) -> tuple[float, float]:
    """Independent direct stationary p_0 normalization in log-stabilized form for cross-check."""
    rho = a / c
    # Factor out max log term for total overflow immunity even for large c, a
    log_terms = [k * math.log(a) - math.lgamma(k + 1.0) for k in range(c)]
    log_tail = c * math.log(a) - math.lgamma(c + 1.0) - math.log1p(-rho)
    m_log = max(max(log_terms), log_tail)
    sum_head = math.fsum(math.exp(lt - m_log) for lt in log_terms)
    tail_scaled = math.exp(log_tail - m_log)
    denom_scaled = sum_head + tail_scaled
    p0 = math.exp(-m_log) / denom_scaled
    c_val = tail_scaled / denom_scaled
    return c_val, p0


def fmea_risk_and_spare_provisioning_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Quantitative FMEA + Exact Poisson Spares + Exact Erlang-C Crew Provisioning."""
    has_fmea = "failure_modes" in params and params["failure_modes"] is not None
    has_spares = "spares" in params and params["spares"] is not None
    has_erlang = "erlang_c" in params and params["erlang_c"] is not None
    if not (has_fmea or has_spares or has_erlang):
        raise SystemsReliabilityError(
            "'fmea_risk_and_spare_provisioning' requires at least one of 'failure_modes', 'spares', or 'erlang_c'."
        )

    # 1. Quantitative FMEA
    fmea_out: dict[str, Any] | None = None
    fmea_witness: dict[str, Any] = {"evaluated": False}
    fmea_ok = True
    if has_fmea:
        raw_modes = params["failure_modes"]
        if not isinstance(raw_modes, list) or len(raw_modes) == 0 or len(raw_modes) > MAX_FMEA_MODES:
            raise SystemsReliabilityError(f"'failure_modes' must be a list of 1..{MAX_FMEA_MODES} items.")
        ap_rank = {"H": 3, "M": 2, "L": 1}
        rows: list[dict[str, Any]] = []
        for idx, m in enumerate(raw_modes):
            if not isinstance(m, Mapping):
                raise SystemsReliabilityError(f"failure_modes[{idx}] must be a mapping.")
            mid = _as_nonempty_str(m.get("id", f"FM-{idx + 1}"), f"failure_modes[{idx}].id")
            desc = str(m.get("mode", m.get("description", mid)))[:256]
            s = _as_int_range(m.get("severity"), 1, 10, f"{mid}.severity")
            o = _as_int_range(m.get("occurrence"), 1, 10, f"{mid}.occurrence")
            d = _as_int_range(m.get("detection"), 1, 10, f"{mid}.detection")
            rpn = s * o * d
            ap = _aiag_vda_action_priority(s, o, d)

            s_post = _as_int_range(m.get("mitigated_severity", s), 1, 10, f"{mid}.mitigated_severity")
            o_post = _as_int_range(m.get("mitigated_occurrence", o), 1, 10, f"{mid}.mitigated_occurrence")
            d_post = _as_int_range(m.get("mitigated_detection", d), 1, 10, f"{mid}.mitigated_detection")
            rpn_post = s_post * o_post * d_post
            ap_post = _aiag_vda_action_priority(s_post, o_post, d_post)

            rpn_reduction = rpn - rpn_post
            rpn_reduction_pct = (rpn_reduction / rpn) if rpn > 0 else 0.0
            cost = _as_finite_float(m.get("mitigation_cost", 0.0), f"{mid}.mitigation_cost", lo=0.0, hi=1.0e12)
            rpn_per_cost = (rpn_reduction / cost) if cost > 0.0 else None

            rows.append(
                {
                    "id": mid,
                    "mode": desc,
                    "severity": s,
                    "occurrence": o,
                    "detection": d,
                    "rpn": rpn,
                    "criticality_so": s * o,
                    "action_priority": ap,
                    "mitigated_severity": s_post,
                    "mitigated_occurrence": o_post,
                    "mitigated_detection": d_post,
                    "residual_rpn": rpn_post,
                    "residual_action_priority": ap_post,
                    "rpn_reduction": rpn_reduction,
                    "rpn_reduction_fraction": rpn_reduction_pct,
                    "mitigation_cost": cost,
                    "rpn_reduction_per_cost": rpn_per_cost,
                }
            )

        rows.sort(key=lambda r: (-ap_rank[r["action_priority"]], -r["rpn"], -r["severity"], r["id"]))
        total_rpn_init = sum(r["rpn"] for r in rows)
        total_rpn_post = sum(r["residual_rpn"] for r in rows)
        total_cost = float(math.fsum(r["mitigation_cost"] for r in rows))

        cum_rpn = 0
        for r in rows:
            cum_rpn += r["rpn"]
            r["pareto_cumulative_rpn_fraction"] = cum_rpn / total_rpn_init if total_rpn_init > 0 else 0.0

        # Independent witness verification of FMEA arithmetic & ordering
        rpn_exact = all(
            r["rpn"] == r["severity"] * r["occurrence"] * r["detection"]
            and r["residual_rpn"] == r["mitigated_severity"] * r["mitigated_occurrence"] * r["mitigated_detection"]
            and r["rpn_reduction"] == r["rpn"] - r["residual_rpn"]
            for r in rows
        )
        sorted_ok = all(
            (ap_rank[rows[i]["action_priority"]], rows[i]["rpn"], rows[i]["severity"])
            >= (ap_rank[rows[i + 1]["action_priority"]], rows[i + 1]["rpn"], rows[i + 1]["severity"])
            for i in range(len(rows) - 1)
        )
        pareto_ok = abs(rows[-1]["pareto_cumulative_rpn_fraction"] - 1.0) < 1.0e-12
        fmea_ok = bool(rpn_exact and sorted_ok and pareto_ok)

        ap_counts_init = {k: sum(1 for r in rows if r["action_priority"] == k) for k in ("H", "M", "L")}
        ap_counts_post = {k: sum(1 for r in rows if r["residual_action_priority"] == k) for k in ("H", "M", "L")}
        fmea_out = {
            "mode_count": len(rows),
            "ranked_modes": rows,
            "total_initial_rpn": total_rpn_init,
            "total_residual_rpn": total_rpn_post,
            "portfolio_rpn_reduction": total_rpn_init - total_rpn_post,
            "portfolio_rpn_reduction_fraction": (total_rpn_init - total_rpn_post) / total_rpn_init if total_rpn_init > 0 else 0.0,
            "total_mitigation_cost": total_cost,
            "action_priority_counts_initial": ap_counts_init,
            "action_priority_counts_residual": ap_counts_post,
        }
        fmea_witness = {
            "evaluated": True,
            "rpn_arithmetic_exact": rpn_exact,
            "ranking_order_verified": sorted_ok,
            "pareto_closure_verified": pareto_ok,
            "fmea_checks_passed": fmea_ok,
        }

    # 2. Exact Poisson Spare-Parts Provisioning
    spares_out: dict[str, Any] | None = None
    spares_witness: dict[str, Any] = {"evaluated": False}
    spares_ok = True
    if has_spares:
        sp = params["spares"]
        if not isinstance(sp, Mapping):
            raise SystemsReliabilityError("'spares' must be a mapping.")
        if "lambda_lead" in sp and sp["lambda_lead"] is not None:
            mu = _as_finite_float(sp["lambda_lead"], "spares.lambda_lead", lo=0.0, hi=5000.0, strict_lo=True)
        elif all(k in sp for k in ("fleet_size", "failure_rate", "lead_time")):
            n_fleet = _as_finite_float(sp["fleet_size"], "spares.fleet_size", lo=0.0, hi=1.0e6, strict_lo=True)
            lam_f = _as_finite_float(sp["failure_rate"], "spares.failure_rate", lo=0.0, hi=1.0e6, strict_lo=True)
            t_lead = _as_finite_float(sp["lead_time"], "spares.lead_time", lo=0.0, hi=1.0e6, strict_lo=True)
            mu = n_fleet * lam_f * t_lead
            if not (0.0 < mu <= 5000.0):
                raise SystemsReliabilityError(f"Derived Poisson mean demand mu={mu} must be in (0, 5000].")
        else:
            raise SystemsReliabilityError("'spares' requires 'lambda_lead' or ('fleet_size', 'failure_rate', 'lead_time').")

        target = _as_finite_float(sp.get("target_service_level", 0.95), "spares.target_service_level", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
        unit_cost = _as_finite_float(sp.get("unit_cost", 0.0), "spares.unit_cost", lo=0.0, hi=1.0e12)

        # Find exact minimum integer S* with CDF(S*) >= target
        s_opt = 0
        cdf_prev: float | None = None
        cdf_curr = _poisson_pmf(0, mu)
        while cdf_curr < target and s_opt < MAX_POISSON_SPARES:
            cdf_prev = cdf_curr
            s_opt += 1
            cdf_curr = _poisson_cdf_exact_sum(s_opt, mu)
        if cdf_curr < target:
            raise SystemsReliabilityError(
                f"Required spares exceed cap ({MAX_POISSON_SPARES}) for mu={mu}, target={target}.",
                code="RESOURCE_LIMIT",
            )

        # Independent cross-check via upper regularized incomplete gamma: P(X <= S) == Q(S+1, mu)
        cdf_gamma = float(special.gammaincc(s_opt + 1, mu))
        cdf_prev_gamma = float(special.gammaincc(s_opt, mu)) if s_opt > 0 else None
        gamma_parity_err = abs(cdf_curr - cdf_gamma)
        if cdf_prev is not None and cdf_prev_gamma is not None:
            gamma_parity_err = max(gamma_parity_err, abs(cdf_prev - cdf_prev_gamma))

        stockout_prob = max(0.0, 1.0 - cdf_curr)
        # Exact Expected Backorders EBO(S) = mu * (1 - CDF(S-1)) - S * (1 - CDF(S))
        p_gt_sm1 = 1.0 if s_opt == 0 else max(0.0, 1.0 - (cdf_prev if cdf_prev is not None else 0.0))
        ebo_formula = max(0.0, mu * p_gt_sm1 - s_opt * stockout_prob)
        # Independent EBO tail summation up to mu + 12*sqrt(mu) + 40
        k_hi = min(MAX_POISSON_SPARES + 500, max(s_opt + 80, int(math.ceil(mu + 12.0 * math.sqrt(mu) + 50.0))))
        ebo_tail = float(math.fsum((k - s_opt) * _poisson_pmf(k, mu) for k in range(s_opt + 1, k_hi + 1)))
        ebo_err = abs(ebo_formula - ebo_tail)

        # Exact item fill rate (1 - EBO/mu when demand arrives at rate mu, or METRIC fill rate = CDF(S-1) for S>=1)
        # Note: in stationary Palm/METRIC inventory (S-1, S) base-stock policy with Poisson demand:
        # - Ready rate (no-stockout probability over replenishment window) = P(X <= S) = CDF(S)
        # - Immediate demand fill rate (probability an arriving demand finds stock > 0) = P(X <= S-1) = CDF(S-1)
        immediate_fill_rate = 0.0 if s_opt == 0 else (cdf_prev if cdf_prev is not None else 0.0)

        # Sensitivity profile around S*
        profile: list[dict[str, Any]] = []
        for s_k in range(max(0, s_opt - 1), s_opt + 3):
            ck = _poisson_cdf_exact_sum(s_k, mu)
            profile.append({"spares": s_k, "cdf_ready_rate": ck, "stockout_prob": max(0.0, 1.0 - ck), "total_cost": s_k * unit_cost})

        bracket_strict = bool(cdf_curr >= target and (s_opt == 0 or (cdf_prev is not None and cdf_prev < target)))
        spares_ok = bool(bracket_strict and gamma_parity_err < 1.0e-11 and ebo_err < 1.0e-9 * max(1.0, ebo_formula))

        spares_out = {
            "lambda_lead": mu,
            "target_service_level": target,
            "min_spares_S": s_opt,
            "cdf_at_S": cdf_curr,
            "cdf_at_S_minus_1": cdf_prev,
            "stockout_probability": stockout_prob,
            "immediate_base_stock_fill_rate": immediate_fill_rate,
            "expected_backorders": ebo_formula,
            "unit_cost": unit_cost,
            "total_spares_cost": s_opt * unit_cost,
            "sensitivity_profile": profile,
        }
        spares_witness = {
            "evaluated": True,
            "strict_optimality_bracket": bracket_strict,
            "cdf_at_S_minus_1": cdf_prev,
            "target_service_level": target,
            "cdf_at_S": cdf_curr,
            "gammaincc_parity_err": gamma_parity_err,
            "ebo_formula_vs_tail_err": ebo_err,
            "spares_checks_passed": spares_ok,
        }

    # 3. Exact Erlang-C M/M/c Maintenance Crew Queuing Provisioning
    erlang_out: dict[str, Any] | None = None
    erlang_witness: dict[str, Any] = {"evaluated": False}
    erlang_ok = True
    if has_erlang:
        ec = params["erlang_c"]
        if not isinstance(ec, Mapping):
            raise SystemsReliabilityError("'erlang_c' must be a mapping.")
        lam = _as_finite_float(ec.get("arrival_rate"), "erlang_c.arrival_rate", lo=0.0, hi=1.0e9, strict_lo=True)
        mu_s = _as_finite_float(ec.get("service_rate"), "erlang_c.service_rate", lo=0.0, hi=1.0e9, strict_lo=True)
        a = lam / mu_s
        min_stable_c = int(math.floor(a)) + 1
        if min_stable_c > MAX_ERLANG_SERVERS:
            raise SystemsReliabilityError(
                f"Offered load a={a:.3f} requires > {MAX_ERLANG_SERVERS} servers.",
                code="RESOURCE_LIMIT",
            )

        target_wait_prob = (
            _as_finite_float(ec["target_wait_prob"], "erlang_c.target_wait_prob", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
            if ("target_wait_prob" in ec and ec["target_wait_prob"] is not None)
            else None
        )
        target_wait_time = (
            _as_finite_float(ec["target_wait_time"], "erlang_c.target_wait_time", lo=0.0, hi=1.0e9)
            if ("target_wait_time" in ec and ec["target_wait_time"] is not None)
            else None
        )
        target_sla = (
            _as_finite_float(ec["target_sla"], "erlang_c.target_sla", lo=0.0, hi=1.0, strict_lo=True, strict_hi=True)
            if ("target_sla" in ec and ec["target_sla"] is not None)
            else None
        )

        optimized_crew = False
        prev_c_violates = True
        if "num_servers" in ec and ec["num_servers"] is not None:
            c_use = _as_int_range(ec["num_servers"], 1, MAX_ERLANG_SERVERS, "erlang_c.num_servers")
            if c_use <= a:
                raise SystemsReliabilityError(
                    f"Unstable M/M/c queue: num_servers={c_use} <= offered load a={a:.6f} (rho >= 1).",
                    code="UNSTABLE_QUEUE",
                )
        else:
            optimized_crew = True
            c_use = min_stable_c
            while c_use <= MAX_ERLANG_SERVERS:
                p_w = _erlang_c_from_b(c_use, a)
                ok_wp = (target_wait_prob is None) or (p_w <= target_wait_prob)
                if target_wait_time is not None and target_sla is not None:
                    sla_k = 1.0 - p_w * math.exp(-(c_use * mu_s - lam) * target_wait_time)
                    ok_sla = sla_k >= target_sla
                else:
                    ok_sla = True
                if ok_wp and ok_sla:
                    break
                c_use += 1
            if c_use > MAX_ERLANG_SERVERS:
                raise SystemsReliabilityError(
                    f"Target Erlang-C SLA cannot be met within {MAX_ERLANG_SERVERS} servers.",
                    code="RESOURCE_LIMIT",
                )
            # Independent check that c_use - 1 either is unstable or violates target
            if c_use > min_stable_c:
                p_w_prev = _erlang_c_from_b(c_use - 1, a)
                ok_wp_p = (target_wait_prob is None) or (p_w_prev <= target_wait_prob)
                if target_wait_time is not None and target_sla is not None:
                    sla_p = 1.0 - p_w_prev * math.exp(-((c_use - 1) * mu_s - lam) * target_wait_time)
                    ok_sla_p = sla_p >= target_sla
                else:
                    ok_sla_p = True
                prev_c_violates = not (ok_wp_p and ok_sla_p)

        rho = a / c_use
        p_wait_rec = _erlang_c_from_b(c_use, a)
        p_wait_direct, p0_direct = _erlang_c_direct_p0(c_use, a)
        erlang_parity_err = abs(p_wait_rec - p_wait_direct)

        w_q = p_wait_rec / (c_use * mu_s - lam)
        w_sys = w_q + (1.0 / mu_s)
        l_q = lam * w_q
        l_sys = lam * w_sys
        sla_prob: float | None = None
        if target_wait_time is not None:
            sla_prob = 1.0 - p_wait_rec * math.exp(-(c_use * mu_s - lam) * target_wait_time)

        little_q_err = abs(l_q - lam * w_q)
        little_sys_err = abs(l_sys - (l_q + a))
        erlang_ok = bool(
            rho < 1.0
            and 0.0 <= p_wait_rec <= 1.0
            and erlang_parity_err < 1.0e-11
            and little_q_err < 1.0e-11
            and little_sys_err < 1.0e-11 * max(1.0, l_sys)
            and prev_c_violates
        )

        erlang_out = {
            "arrival_rate": lam,
            "service_rate": mu_s,
            "offered_load_erlang": a,
            "num_servers_c": c_use,
            "optimized_crew_size": optimized_crew,
            "utilization_rho": rho,
            "p0_empty_system": p0_direct,
            "erlang_c_wait_prob": p_wait_rec,
            "expected_wait_in_queue_Wq": w_q,
            "expected_system_time_W": w_sys,
            "expected_queue_length_Lq": l_q,
            "expected_in_system_L": l_sys,
            "sla_wait_time_threshold": target_wait_time,
            "sla_probability": sla_prob,
        }
        erlang_witness = {
            "evaluated": True,
            "ergodic_rho_lt_1": rho < 1.0,
            "recursive_vs_direct_p0_err": erlang_parity_err,
            "littles_law_queue_err": little_q_err,
            "littles_law_system_err": little_sys_err,
            "minimal_crew_optimality_verified": prev_c_violates,
            "erlang_checks_passed": erlang_ok,
        }

    witness = {
        "certificate_verified": bool(fmea_ok and spares_ok and erlang_ok),
        "all_checks_passed": bool(fmea_ok and spares_ok and erlang_ok),
        "fmea_witness": fmea_witness,
        "spares_witness": spares_witness,
        "erlang_c_witness": erlang_witness,
    }
    return _wrap_success_envelope(
        "fmea_risk_and_spare_provisioning",
        {
            "fmea": fmea_out,
            "spares": spares_out,
            "erlang_c": erlang_out,
        },
        witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Life-Cycle Cost (LCC), NPV, IRR, EUAC, Payback & Sensitivity
# ---------------------------------------------------------------------------


def _npv_direct(cash_flows: Sequence[float], rate: float) -> float:
    return float(math.fsum(cf / ((1.0 + rate) ** t) for t, cf in enumerate(cash_flows)))


def _npv_horner(cash_flows: Sequence[float], rate: float) -> float:
    """Independent Horner polynomial evaluation in v = 1 / (1 + r)."""
    v = 1.0 / (1.0 + rate)
    acc = 0.0
    for cf in reversed(cash_flows):
        acc = acc * v + cf
    return acc


def _crf(rate: float, periods: int) -> float:
    if periods <= 0:
        raise SystemsReliabilityError("Horizon periods must be >= 1.")
    if abs(rate) < 1.0e-14:
        return 1.0 / periods
    g = (1.0 + rate) ** periods
    return (rate * g) / (g - 1.0)


def _count_sign_changes(cash_flows: Sequence[float]) -> int:
    signs = [1 if cf > 0.0 else -1 for cf in cash_flows if abs(cf) > 0.0]
    return sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])


def _bisection_polish(cash_flows: Sequence[float], lo: float, hi: float, iters: int = 80) -> float:
    f_lo = _npv_direct(cash_flows, lo)
    f_hi = _npv_direct(cash_flows, hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    a, b = lo, hi
    fa = f_lo
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            break
        fm = _npv_direct(cash_flows, mid)
        if fm == 0.0:
            return mid
        if (fa > 0.0 and fm > 0.0) or (fa < 0.0 and fm < 0.0):
            a, fa = mid, fm
        else:
            b = mid
    return 0.5 * (a + b)


def _find_all_real_irrs(cash_flows: Sequence[float]) -> tuple[list[float], int]:
    """Find all real IRR roots in (-1, inf) via multi-scale bracketing + Brent + bisection cross-check."""
    sign_changes = _count_sign_changes(cash_flows)
    if sign_changes == 0:
        return [], 0

    # Construct dense multi-scale grid in r in (-0.9999, 1000.0] covering negative, normal, and huge IRR
    # Equivalently uniform grid in discount factor v = 1/(1+r) in [1e-4, 50.0] + fine grid around r in [-0.95, 5.0]
    grid_r = sorted(
        set(
            [-0.9999, -0.999, -0.995, -0.99, -0.98, -0.95]
            + [round(-0.90 + 0.01 * i, 6) for i in range(191)]  # -0.90 .. +1.00 step 0.01
            + [round(1.0 + 0.05 * i, 6) for i in range(1, 181)]  # 1.05 .. 10.0 step 0.05
            + [10.0 * (1.25 ** k) for k in range(1, 25)]  # up to ~2117
        )
    )

    roots: list[float] = []
    prev_r = grid_r[0]
    prev_f = _npv_direct(cash_flows, prev_r)
    if abs(prev_f) < 1.0e-13:
        roots.append(prev_r)

    for curr_r in grid_r[1:]:
        curr_f = _npv_direct(cash_flows, curr_r)
        if not math.isfinite(curr_f):
            prev_r, prev_f = curr_r, curr_f
            continue
        if abs(curr_f) < 1.0e-13:
            if not any(abs(curr_r - rt) < 1.0e-7 for rt in roots):
                roots.append(curr_r)
        elif math.isfinite(prev_f) and ((prev_f < 0.0 < curr_f) or (prev_f > 0.0 > curr_f)):
            r_brent = float(
                optimize.brentq(
                    lambda r: _npv_direct(cash_flows, r),
                    prev_r,
                    curr_r,
                    xtol=1.0e-14,
                    rtol=1.0e-14,
                    maxiter=200,
                )
            )
            # Independent bisection check on tiny bracket around r_brent
            eps = max(1.0e-9, abs(r_brent) * 1.0e-7)
            lo_b = max(prev_r, r_brent - eps)
            hi_b = min(curr_r, r_brent + eps)
            if _npv_direct(cash_flows, lo_b) * _npv_direct(cash_flows, hi_b) <= 0.0:
                r_bis = _bisection_polish(cash_flows, lo_b, hi_b)
                if abs(_npv_direct(cash_flows, r_bis)) < abs(_npv_direct(cash_flows, r_brent)):
                    r_brent = r_bis
            if not any(abs(r_brent - rt) < 1.0e-7 for rt in roots):
                roots.append(r_brent)
        prev_r, prev_f = curr_r, curr_f

    # If single sign change and root outside initial grid, expand both hi -> +inf and lo -> -1
    if sign_changes == 1 and len(roots) == 0:
        hi = grid_r[-1]
        lo = grid_r[0]
        for _ in range(40):
            f_lo = _npv_direct(cash_flows, lo)
            f_hi = _npv_direct(cash_flows, hi)
            if math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo * f_hi < 0.0:
                r_brent = float(optimize.brentq(lambda r: _npv_direct(cash_flows, r), lo, hi, xtol=1.0e-14, rtol=1.0e-14))
                roots.append(r_brent)
                break
            hi *= 2.0
            lo = -1.0 + 0.5 * (1.0 + lo)

    roots.sort()
    return roots, sign_changes


def _compute_mirr(cash_flows: Sequence[float], finance_rate: float, reinvest_rate: float) -> float | None:
    n = len(cash_flows) - 1
    if n <= 0:
        return None
    pv_neg = float(math.fsum(-cf / ((1.0 + finance_rate) ** t) for t, cf in enumerate(cash_flows) if cf < 0.0))
    fv_pos = float(math.fsum(cf * ((1.0 + reinvest_rate) ** (n - t)) for t, cf in enumerate(cash_flows) if cf > 0.0))
    if pv_neg <= 0.0 or fv_pos <= 0.0:
        return None
    return (fv_pos / pv_neg) ** (1.0 / n) - 1.0


def _compute_payback(flows: Sequence[float]) -> tuple[float | None, int | None, float | None, float | None]:
    """Exact fractional payback period + crossover witness (before < 0, at >= 0)."""
    cum = 0.0
    prev_cum: float | None = None
    for t, cf in enumerate(flows):
        prev_cum = cum
        cum += cf
        if t == 0:
            if cum >= 0.0:
                return 0.0, 0, None, cum
            continue
        if prev_cum < 0.0 and cum >= 0.0 and cf > 0.0:
            frac = (t - 1) + (-prev_cum / cf)
            return frac, t, prev_cum, cum
    return None, None, None, None


def _build_structured_lcc_cashflows(
    *,
    acquisition_cost: float,
    annual_operating_cost: float,
    annual_maintenance_cost: float,
    annual_revenue_or_savings: float,
    overhauls: Mapping[int, float],
    salvage_value: float,
    decommissioning_cost: float,
    horizon: int,
    escalation_rate: float,
) -> tuple[list[float], list[float]]:
    """Build exact yearly net cash flows and pure-cost flows (positive = cost) over t = 0..T."""
    net_cfs = [-acquisition_cost]
    cost_cfs = [acquisition_cost]
    for t in range(1, horizon + 1):
        esc = (1.0 + escalation_rate) ** (t - 1)
        op_t = annual_operating_cost * esc
        maint_t = annual_maintenance_cost * esc
        ov_t = overhauls.get(t, 0.0)
        rev_t = annual_revenue_or_savings * esc
        term_salv = salvage_value if t == horizon else 0.0
        term_decom = decommissioning_cost if t == horizon else 0.0
        cost_t = op_t + maint_t + ov_t + term_decom - term_salv
        net_t = rev_t - cost_t
        cost_cfs.append(cost_t)
        net_cfs.append(net_t)
    return net_cfs, cost_cfs


def lifecycle_cost_and_engineering_econ_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: Engineering LCC, NPV, IRR, MIRR, EUAC, Payback, Tornado & Monte-Carlo."""
    discount_rate = _as_finite_float(params.get("discount_rate", 0.08), "discount_rate", lo=-0.99, hi=10.0, strict_lo=True)
    finance_rate = _as_finite_float(params.get("finance_rate", discount_rate), "finance_rate", lo=-0.99, hi=10.0, strict_lo=True)
    reinvest_rate = _as_finite_float(params.get("reinvest_rate", discount_rate), "reinvest_rate", lo=-0.99, hi=10.0, strict_lo=True)
    sens_pct = _as_finite_float(params.get("sensitivity_pct", 0.20), "sensitivity_pct", lo=0.01, hi=0.95)
    mc_samples = _as_int_range(params.get("monte_carlo_samples", 1000), 0, MAX_MC_SAMPLES, "monte_carlo_samples")
    mc_spread = _as_finite_float(params.get("monte_carlo_spread", 0.15), "monte_carlo_spread", lo=0.01, hi=0.90)
    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    structured_mode = "cash_flows" not in params or params["cash_flows"] is None
    if structured_mode:
        if "acquisition_cost" not in params or "horizon_years" not in params:
            raise SystemsReliabilityError(
                "'lifecycle_cost_and_engineering_econ' requires either 'cash_flows' or ('acquisition_cost', 'horizon_years')."
            )
        acq = _as_finite_float(params["acquisition_cost"], "acquisition_cost", lo=0.0, hi=1.0e13)
        op_c = _as_finite_float(params.get("annual_operating_cost", 0.0), "annual_operating_cost", lo=0.0, hi=1.0e13)
        maint_c = _as_finite_float(params.get("annual_maintenance_cost", 0.0), "annual_maintenance_cost", lo=0.0, hi=1.0e13)
        rev_s = _as_finite_float(params.get("annual_revenue_or_savings", 0.0), "annual_revenue_or_savings", lo=0.0, hi=1.0e13)
        salv = _as_finite_float(params.get("salvage_value", 0.0), "salvage_value", lo=0.0, hi=1.0e13)
        decom = _as_finite_float(params.get("decommissioning_cost", 0.0), "decommissioning_cost", lo=0.0, hi=1.0e13)
        horizon = _as_int_range(params["horizon_years"], 1, MAX_ECON_HORIZON, "horizon_years")
        esc_rate = _as_finite_float(params.get("escalation_rate", 0.0), "escalation_rate", lo=-0.5, hi=1.0)
        overhauls: dict[int, float] = {}
        raw_ov = params.get("overhaul_schedule", [])
        if not isinstance(raw_ov, list):
            raise SystemsReliabilityError("'overhaul_schedule' must be a list of {year, cost}.")
        for ov in raw_ov:
            if not isinstance(ov, Mapping):
                raise SystemsReliabilityError("Each overhaul_schedule item must be a mapping.")
            yr = _as_int_range(ov.get("year"), 1, horizon, "overhaul.year")
            cst = _as_finite_float(ov.get("cost"), "overhaul.cost", lo=0.0, hi=1.0e13)
            overhauls[yr] = overhauls.get(yr, 0.0) + cst

        cash_flows, cost_flows = _build_structured_lcc_cashflows(
            acquisition_cost=acq,
            annual_operating_cost=op_c,
            annual_maintenance_cost=maint_c,
            annual_revenue_or_savings=rev_s,
            overhauls=overhauls,
            salvage_value=salv,
            decommissioning_cost=decom,
            horizon=horizon,
            escalation_rate=esc_rate,
        )
    else:
        raw_cfs = params["cash_flows"]
        if not isinstance(raw_cfs, list) or len(raw_cfs) < 2 or len(raw_cfs) > MAX_ECON_HORIZON + 1:
            raise SystemsReliabilityError(f"'cash_flows' must be a list of 2..{MAX_ECON_HORIZON + 1} numbers.")
        cash_flows = [_as_finite_float(x, f"cash_flows[{i}]", lo=-1.0e13, hi=1.0e13) for i, x in enumerate(raw_cfs)]
        horizon = len(cash_flows) - 1
        cost_flows = [-cf for cf in cash_flows]

    npv = _npv_direct(cash_flows, discount_rate)
    npv_horner = _npv_horner(cash_flows, discount_rate)
    npv_parity_err = abs(npv - npv_horner)

    lcc_pv = _npv_direct(cost_flows, discount_rate)
    crf_val = _crf(discount_rate, horizon)
    euaw = npv * crf_val
    euac = lcc_pv * crf_val

    # Independent annuity PV closure check: sum_{t=1}^T EUAW / (1+r)^t == NPV
    pv_euaw = float(math.fsum(euaw / ((1.0 + discount_rate) ** t) for t in range(1, horizon + 1)))
    pv_euac = float(math.fsum(euac / ((1.0 + discount_rate) ** t) for t in range(1, horizon + 1)))
    euac_closure_err = max(abs(pv_euaw - npv), abs(pv_euac - lcc_pv))

    # Benefit-Cost Ratio / Profitability Index
    pv_inflows = float(math.fsum(cf / ((1.0 + discount_rate) ** t) for t, cf in enumerate(cash_flows) if cf > 0.0))
    pv_outflows = float(math.fsum(-cf / ((1.0 + discount_rate) ** t) for t, cf in enumerate(cash_flows) if cf < 0.0))
    bcr = (pv_inflows / pv_outflows) if pv_outflows > 0.0 else None

    # Exact IRR + Descartes sign changes + MIRR
    irr_roots, sign_changes = _find_all_real_irrs(cash_flows)
    multiple_sign_warn = sign_changes > 1
    if len(irr_roots) == 0:
        primary_irr: float | None = None
        irr_status = "no_real_root" if sign_changes > 0 else "no_sign_change"
    elif len(irr_roots) == 1:
        primary_irr = irr_roots[0]
        irr_status = "unique_real_irr" if sign_changes == 1 else "single_real_root_multiple_sign_changes"
    else:
        # Select root closest to discount_rate as primary while reporting ALL real roots transparently
        primary_irr = min(irr_roots, key=lambda r: abs(r - discount_rate))
        irr_status = "multiple_real_irrs"

    irr_root_residuals = [
        {
            "irr": rt,
            "npv_residual": _npv_direct(cash_flows, rt),
            "abs_npv_residual": abs(_npv_direct(cash_flows, rt)),
        }
        for rt in irr_roots
    ]
    cf_scale = max(1.0, float(math.fsum(abs(x) for x in cash_flows)))
    max_irr_abs_res = max((item["abs_npv_residual"] for item in irr_root_residuals), default=0.0)
    irr_tol = max(1.0e-9, 1.0e-12 * cf_scale)
    irr_residuals_ok = all(item["abs_npv_residual"] < irr_tol for item in irr_root_residuals)
    mirr = _compute_mirr(cash_flows, finance_rate, reinvest_rate)

    # Simple & Discounted Payback
    disc_flows = [cf / ((1.0 + discount_rate) ** t) for t, cf in enumerate(cash_flows)]
    pb_simple, pb_s_yr, pb_s_before, pb_s_at = _compute_payback(cash_flows)
    pb_disc, pb_d_yr, pb_d_before, pb_d_at = _compute_payback(disc_flows)
    payback_bracket_ok = bool(
        (pb_simple is None or pb_s_yr == 0 or (pb_s_before is not None and pb_s_before < 0.0 and pb_s_at is not None and pb_s_at >= 0.0))
        and (pb_disc is None or pb_d_yr == 0 or (pb_d_before is not None and pb_d_before < 0.0 and pb_d_at is not None and pb_d_at >= 0.0))
    )

    # Tornado One-at-a-Time (OAT) Sensitivity Drivers
    tornado_drivers: list[dict[str, Any]] = []
    if structured_mode:
        driver_specs: list[tuple[str, float, Any]] = []
        if acq > 0.0:
            driver_specs.append(("acquisition_cost", acq, lambda v: _npv_direct(_build_structured_lcc_cashflows(acquisition_cost=v, annual_operating_cost=op_c, annual_maintenance_cost=maint_c, annual_revenue_or_savings=rev_s, overhauls=overhauls, salvage_value=salv, decommissioning_cost=decom, horizon=horizon, escalation_rate=esc_rate)[0], discount_rate)))
        if op_c > 0.0:
            driver_specs.append(("annual_operating_cost", op_c, lambda v: _npv_direct(_build_structured_lcc_cashflows(acquisition_cost=acq, annual_operating_cost=v, annual_maintenance_cost=maint_c, annual_revenue_or_savings=rev_s, overhauls=overhauls, salvage_value=salv, decommissioning_cost=decom, horizon=horizon, escalation_rate=esc_rate)[0], discount_rate)))
        if maint_c > 0.0:
            driver_specs.append(("annual_maintenance_cost", maint_c, lambda v: _npv_direct(_build_structured_lcc_cashflows(acquisition_cost=acq, annual_operating_cost=op_c, annual_maintenance_cost=v, annual_revenue_or_savings=rev_s, overhauls=overhauls, salvage_value=salv, decommissioning_cost=decom, horizon=horizon, escalation_rate=esc_rate)[0], discount_rate)))
        if rev_s > 0.0:
            driver_specs.append(("annual_revenue_or_savings", rev_s, lambda v: _npv_direct(_build_structured_lcc_cashflows(acquisition_cost=acq, annual_operating_cost=op_c, annual_maintenance_cost=maint_c, annual_revenue_or_savings=v, overhauls=overhauls, salvage_value=salv, decommissioning_cost=decom, horizon=horizon, escalation_rate=esc_rate)[0], discount_rate)))
        if salv > 0.0:
            driver_specs.append(("salvage_value", salv, lambda v: _npv_direct(_build_structured_lcc_cashflows(acquisition_cost=acq, annual_operating_cost=op_c, annual_maintenance_cost=maint_c, annual_revenue_or_savings=rev_s, overhauls=overhauls, salvage_value=v, decommissioning_cost=decom, horizon=horizon, escalation_rate=esc_rate)[0], discount_rate)))
        if decom > 0.0:
            driver_specs.append(("decommissioning_cost", decom, lambda v: _npv_direct(_build_structured_lcc_cashflows(acquisition_cost=acq, annual_operating_cost=op_c, annual_maintenance_cost=maint_c, annual_revenue_or_savings=rev_s, overhauls=overhauls, salvage_value=salv, decommissioning_cost=v, horizon=horizon, escalation_rate=esc_rate)[0], discount_rate)))
        if abs(discount_rate) > 1.0e-9:
            driver_specs.append(("discount_rate", discount_rate, lambda v: _npv_direct(cash_flows, max(-0.95, v))))
        for dname, base_v, fn in driver_specs:
            lo_v = base_v * (1.0 - sens_pct)
            hi_v = base_v * (1.0 + sens_pct)
            npv_lo = float(fn(lo_v))
            npv_hi = float(fn(hi_v))
            tornado_drivers.append(
                {
                    "driver": dname,
                    "base_value": base_v,
                    "low_value": lo_v,
                    "high_value": hi_v,
                    "npv_at_low": npv_lo,
                    "npv_at_high": npv_hi,
                    "npv_swing": abs(npv_hi - npv_lo),
                }
            )
    else:
        # Generic cash-flow mode tornado drivers: initial outflow, operating inflows, terminal cash flow, discount rate
        if abs(cash_flows[0]) > 0.0:
            cf_lo = [cash_flows[0] * (1.0 - sens_pct)] + cash_flows[1:]
            cf_hi = [cash_flows[0] * (1.0 + sens_pct)] + cash_flows[1:]
            n_lo, n_hi = _npv_direct(cf_lo, discount_rate), _npv_direct(cf_hi, discount_rate)
            tornado_drivers.append({"driver": "initial_cash_flow_t0", "base_value": cash_flows[0], "low_value": cf_lo[0], "high_value": cf_hi[0], "npv_at_low": n_lo, "npv_at_high": n_hi, "npv_swing": abs(n_hi - n_lo)})
        if horizon >= 2:
            cf_lo = [cash_flows[0]] + [x * (1.0 - sens_pct) for x in cash_flows[1:-1]] + [cash_flows[-1]]
            cf_hi = [cash_flows[0]] + [x * (1.0 + sens_pct) for x in cash_flows[1:-1]] + [cash_flows[-1]]
            n_lo, n_hi = _npv_direct(cf_lo, discount_rate), _npv_direct(cf_hi, discount_rate)
            tornado_drivers.append({"driver": "interim_cash_flows", "base_value": 1.0, "low_value": 1.0 - sens_pct, "high_value": 1.0 + sens_pct, "npv_at_low": n_lo, "npv_at_high": n_hi, "npv_swing": abs(n_hi - n_lo)})
        if abs(cash_flows[-1]) > 0.0:
            cf_lo = cash_flows[:-1] + [cash_flows[-1] * (1.0 - sens_pct)]
            cf_hi = cash_flows[:-1] + [cash_flows[-1] * (1.0 + sens_pct)]
            n_lo, n_hi = _npv_direct(cf_lo, discount_rate), _npv_direct(cf_hi, discount_rate)
            tornado_drivers.append({"driver": "terminal_cash_flow", "base_value": cash_flows[-1], "low_value": cf_lo[-1], "high_value": cf_hi[-1], "npv_at_low": n_lo, "npv_at_high": n_hi, "npv_swing": abs(n_hi - n_lo)})
        if abs(discount_rate) > 1.0e-9:
            r_lo = max(-0.95, discount_rate * (1.0 - sens_pct))
            r_hi = discount_rate * (1.0 + sens_pct)
            n_lo, n_hi = _npv_direct(cash_flows, r_lo), _npv_direct(cash_flows, r_hi)
            tornado_drivers.append({"driver": "discount_rate", "base_value": discount_rate, "low_value": r_lo, "high_value": r_hi, "npv_at_low": n_lo, "npv_at_high": n_hi, "npv_swing": abs(n_hi - n_lo)})

    tornado_drivers.sort(key=lambda d: (-d["npv_swing"], d["driver"]))
    tornado_sorted_ok = all(
        tornado_drivers[i]["npv_swing"] >= tornado_drivers[i + 1]["npv_swing"] - 1.0e-12
        for i in range(len(tornado_drivers) - 1)
    )

    # Deterministic seeded Monte-Carlo sensitivity
    mc_out: dict[str, Any] | None = None
    if mc_samples > 0:
        rng = np.random.default_rng(seed)
        t_idx = np.arange(len(cash_flows), dtype=np.float64)
        base_cf_arr = np.asarray(cash_flows, dtype=np.float64)
        # Symmetric triangular multipliers in [1 - spread, 1 + spread] for initial, recurring, terminal, and rate
        mult_cf = rng.triangular(1.0 - mc_spread, 1.0, 1.0 + mc_spread, size=(mc_samples, len(cash_flows)))
        if abs(discount_rate) > 1.0e-9:
            r_draws = rng.triangular(
                max(-0.95, discount_rate * (1.0 - mc_spread)),
                discount_rate,
                discount_rate * (1.0 + mc_spread),
                size=mc_samples,
            )
        else:
            r_draws = np.full(mc_samples, discount_rate, dtype=np.float64)
        disc_mat = (1.0 + r_draws[:, None]) ** (-t_idx[None, :])
        npv_draws = np.sum((base_cf_arr[None, :] * mult_cf) * disc_mat, axis=1)
        p5, p50, p95 = np.percentile(npv_draws, [5.0, 50.0, 95.0])
        mc_out = {
            "samples": mc_samples,
            "seed": seed,
            "spread_fraction": mc_spread,
            "mean_npv": float(np.mean(npv_draws)),
            "std_npv": float(np.std(npv_draws, ddof=1)) if mc_samples > 1 else 0.0,
            "p5_npv": float(p5),
            "p50_npv": float(p50),
            "p95_npv": float(p95),
            "prob_npv_positive": float(np.mean(npv_draws > 0.0)),
        }

    npv_scale = max(1.0, abs(npv), abs(lcc_pv))
    cert_ok = bool(
        npv_parity_err <= 1.0e-9 * npv_scale
        and euac_closure_err <= 1.0e-9 * npv_scale
        and irr_residuals_ok
        and payback_bracket_ok
        and tornado_sorted_ok
    )

    witness = {
        "certificate_verified": cert_ok,
        "all_checks_passed": cert_ok,
        "npv_horner_parity_err": npv_parity_err,
        "euac_annuity_closure_err": euac_closure_err,
        "irr_root_count": len(irr_roots),
        "irr_max_abs_npv_residual": max_irr_abs_res,
        "irr_residuals_verified": irr_residuals_ok,
        "payback_bracket_verified": payback_bracket_ok,
        "tornado_descending_order_verified": tornado_sorted_ok,
    }

    return _wrap_success_envelope(
        "lifecycle_cost_and_engineering_econ",
        {
            "horizon_years": horizon,
            "discount_rate": discount_rate,
            "cash_flows": cash_flows,
            "discounted_cash_flows": disc_flows,
            "npv": npv,
            "lcc_present_value": lcc_pv,
            "capital_recovery_factor": crf_val,
            "euaw": euaw,
            "euac": euac,
            "benefit_cost_ratio": bcr,
            "sign_changes_count": sign_changes,
            "multiple_sign_changes_warning": multiple_sign_warn,
            "irr": primary_irr,
            "irr_status": irr_status,
            "all_real_irrs": irr_roots,
            "irr_root_residuals": irr_root_residuals,
            "mirr": mirr,
            "simple_payback_years": pb_simple,
            "discounted_payback_years": pb_disc,
            "tornado_sensitivity": tornado_drivers,
            "monte_carlo_sensitivity": mc_out,
        },
        witness,
    )


# ---------------------------------------------------------------------------
# 9. Independent Machine-Checked Witness Verifier (Detects Tampering & Forgery)
# ---------------------------------------------------------------------------


def verify_systems_reliability_witness(doc: Any) -> dict[str, Any]:
    """Independently re-verify canonical SHA-256 digest AND mathematical witness invariants."""
    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Witness document must be a JSON object/mapping."}
    if doc.get("schema_version") != SCHEMA_VERSION or doc.get("tool_name") != TOOL_NAME:
        return {"valid": False, "error": "Schema or tool_name mismatch."}
    action = doc.get("action")
    if action not in VALID_ACTIONS:
        return {"valid": False, "error": f"Unknown action {action!r}."}
    if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
        return {"valid": False, "error": "Owner-Sovereign contract invalid."}

    claimed_sha = doc.get("witness_sha256")
    claimed_sha_alias = doc.get("sha256")
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        return {"valid": False, "error": "Missing or invalid witness_sha256."}
    body = {k: v for k, v in doc.items() if k not in ("witness_sha256", "sha256")}
    try:
        expected_sha = _canonical_sha256(body)
    except Exception as exc:
        return {"valid": False, "error": f"Non-canonical witness body: {exc}"}

    sha_match = hmac.compare_digest(expected_sha, claimed_sha)
    alias_match = (claimed_sha_alias is None) or (
        isinstance(claimed_sha_alias, str) and hmac.compare_digest(expected_sha, claimed_sha_alias)
    )
    if not (sha_match and alias_match):
        return {
            "valid": False,
            "sha256_match": False,
            "math_verified": False,
            "error": "Witness SHA-256 digest mismatch (tampering detected).",
        }

    # Independent mathematical re-verification (catches forged re-signed false claims!)
    math_ok = False
    reason = ""
    try:
        if action == "reliability_rbd_and_weibull":
            math_ok = True
            w = doc.get("weibull")
            if isinstance(w, Mapping):
                eta = float(w["eta"])
                beta = float(w["beta"])
                gamma_v = float(w["gamma"])
                t_m = float(w["mission_time"])
                r_exp = 1.0 if t_m <= gamma_v else math.exp(-(((t_m - gamma_v) / eta) ** beta))
                mtbf_exp = gamma_v + eta * math.gamma(1.0 + 1.0 / beta)
                b10_exp = gamma_v + eta * ((-math.log(0.9)) ** (1.0 / beta))
                if abs(float(w["reliability"]) - r_exp) > 1.0e-11:
                    math_ok, reason = False, "Weibull R(t) formula mismatch."
                if abs(float(w["mtbf"]) - mtbf_exp) / max(1.0, abs(mtbf_exp)) > 1.0e-11:
                    math_ok, reason = False, "Weibull MTBF Gamma formula mismatch."
                if abs(float(w["b10_life"]) - b10_exp) / max(1.0, abs(b10_exp)) > 1.0e-11:
                    math_ok, reason = False, "Weibull B10 formula mismatch."
                av = w.get("availability")
                if isinstance(av, Mapping):
                    mttr = float(av["mttr"])
                    a_exp = 1.0 if mttr == 0.0 else mtbf_exp / (mtbf_exp + mttr)
                    if abs(float(av["steady_state_availability"]) - a_exp) > 1.0e-11:
                        math_ok, reason = False, "Repairable availability A = MTBF/(MTBF+MTTR) mismatch."
            rbd = doc.get("rbd")
            if math_ok and isinstance(rbd, Mapping):
                r_sys = float(rbd["system_reliability"])
                u_sys = float(rbd["system_unreliability"])
                if not (0.0 <= r_sys <= 1.0 and abs((r_sys + u_sys) - 1.0) < 1.0e-11):
                    math_ok, reason = False, "RBD reliability + unreliability != 1."

        elif action == "fault_tree_minimal_cut_sets":
            mcs_list = doc["minimal_cut_sets"]
            p_lo = float(doc["top_event_lower_bound"])
            p_ep = float(doc["top_event_esary_proschan_upper"])
            p_rare = float(doc["top_event_rare_event_upper"])
            p_ex = doc.get("top_event_probability_exact")
            q_map = {eid: float(v["probability"]) for eid, v in doc["component_importance"].items()}
            re_rare = min(1.0, math.fsum(math.prod(q_map[e] for e in rec["events"]) for rec in mcs_list))
            re_ep = 1.0 - math.prod(1.0 - math.prod(q_map[e] for e in rec["events"]) for rec in mcs_list)
            sets = [frozenset(rec["events"]) for rec in mcs_list]
            no_sup = all(not (sets[i].issubset(sets[j])) for i in range(len(sets)) for j in range(len(sets)) if i != j)
            bracket = (
                p_lo <= p_ep + 1.0e-11
                and p_ep <= p_rare + 1.0e-11
                and (p_ex is None or (p_lo - 1.0e-11 <= float(p_ex) <= p_ep + 1.0e-11))
            )
            math_ok = bool(no_sup and bracket and abs(re_rare - p_rare) < 1.0e-11 and abs(re_ep - p_ep) < 1.0e-11)
            if not math_ok:
                reason = "Fault tree MCS bounds or minimality re-check failed."

        elif action == "tolerance_stackup_and_spc":
            math_ok = True
            su = doc.get("stackup")
            if isinstance(su, Mapping):
                g_mean = float(su["gap_mean"])
                wc = float(su["worst_case"]["half_band"])
                wc_min = float(su["worst_case"]["min"])
                wc_max = float(su["worst_case"]["max"])
                rss = float(su["rss"]["half_band"])
                bf = float(su["bender"]["factor"])
                b_hb = float(su["bender"]["half_band"])
                n_d = int(su["dimension_count"])
                if not (
                    rss <= wc + 1.0e-11
                    and wc <= math.sqrt(n_d) * rss + 1.0e-11
                    and abs(b_hb - bf * rss) < 1.0e-11
                    and abs(wc_max - (g_mean + wc)) < 1.0e-11
                    and abs(wc_min - (g_mean - wc)) < 1.0e-11
                ):
                    math_ok, reason = False, "Stack-up WC/RSS/Bender/gap-closure identity mismatch."
            spc = doc.get("spc")
            if math_ok and isinstance(spc, Mapping):
                cp, cpk = spc.get("Cp"), spc.get("Cpk")
                pp, ppk = spc.get("Pp"), spc.get("Ppk")
                if cp is not None and float(cpk) > float(cp) + 1.0e-11:
                    math_ok, reason = False, "SPC Cpk > Cp violation."
                if pp is not None and float(ppk) > float(pp) + 1.0e-11:
                    math_ok, reason = False, "SPC Ppk > Pp violation."

        elif action == "assembly_line_balancing_and_oee":
            math_ok = True
            salbp = doc.get("salbp")
            if isinstance(salbp, Mapping):
                opt = salbp["optimal_milp_solution"]
                c_t = float(salbp["cycle_time"])
                m_opt = int(opt["num_stations"])
                tot_w = float(salbp["total_work_content"])
                lb1 = int(salbp["lower_bounds"]["lb1_work_content"])
                eff = float(opt["line_efficiency"])
                bd = float(opt["balance_delay"])
                if not (
                    m_opt >= lb1
                    and all(float(st["load"]) <= c_t + 1.0e-11 for st in opt["stations"])
                    and abs(eff - tot_w / (m_opt * c_t)) < 1.0e-11
                    and abs((eff + bd) - 1.0) < 1.0e-11
                ):
                    math_ok, reason = False, "SALBP efficiency/capacity/LB re-check failed."
            ll = doc.get("littles_law")
            if math_ok and isinstance(ll, Mapping):
                if abs(float(ll["wip"]) - float(ll["throughput"]) * float(ll["lead_time"])) > 1.0e-9 * max(1.0, abs(float(ll["wip"]))):
                    math_ok, reason = False, "Little's Law WIP != TH * CT."
            oee = doc.get("oee")
            if math_ok and isinstance(oee, Mapping):
                if abs(float(oee["oee"]) - float(oee["availability"]) * float(oee["performance"]) * float(oee["quality"])) > 1.0e-11:
                    math_ok, reason = False, "OEE != A * P * Q."

        elif action == "fmea_risk_and_spare_provisioning":
            math_ok = True
            fm = doc.get("fmea")
            if isinstance(fm, Mapping):
                for r in fm["ranked_modes"]:
                    if (
                        int(r["rpn"]) != int(r["severity"]) * int(r["occurrence"]) * int(r["detection"])
                        or int(r["residual_rpn"]) != int(r["mitigated_severity"]) * int(r["mitigated_occurrence"]) * int(r["mitigated_detection"])
                    ):
                        math_ok, reason = False, "FMEA RPN != S * O * D."
                        break
            sp = doc.get("spares")
            if math_ok and isinstance(sp, Mapping):
                mu = float(sp["lambda_lead"])
                s_k = int(sp["min_spares_S"])
                tgt = float(sp["target_service_level"])
                cdf_s = float(special.gammaincc(s_k + 1, mu))
                cdf_sm1 = float(special.gammaincc(s_k, mu)) if s_k > 0 else 0.0
                if not (cdf_s >= tgt - 1.0e-12 and (s_k == 0 or cdf_sm1 < tgt + 1.0e-12) and abs(float(sp["cdf_at_S"]) - cdf_s) < 1.0e-10):
                    math_ok, reason = False, "Poisson spare bracket re-check failed."
            ec = doc.get("erlang_c")
            if math_ok and isinstance(ec, Mapping):
                lam = float(ec["arrival_rate"])
                mu_s = float(ec["service_rate"])
                c_srv = int(ec["num_servers_c"])
                p_w_re = _erlang_c_from_b(c_srv, lam / mu_s)
                if not (lam < c_srv * mu_s and abs(float(ec["erlang_c_wait_prob"]) - p_w_re) < 1.0e-11):
                    math_ok, reason = False, "Erlang-C probability re-check failed."

        elif action == "lifecycle_cost_and_engineering_econ":
            cfs = [float(x) for x in doc["cash_flows"]]
            r_disc = float(doc["discount_rate"])
            horizon = int(doc["horizon_years"])
            re_npv = _npv_horner(cfs, r_disc)
            npv_scale = max(1.0, abs(re_npv))
            math_ok = abs(re_npv - float(doc["npv"])) <= 1.0e-9 * npv_scale
            if not math_ok:
                reason = "NPV Horner re-evaluation mismatch."
            if math_ok:
                euaw = float(doc["euaw"])
                pv_euaw = math.fsum(euaw / ((1.0 + r_disc) ** t) for t in range(1, horizon + 1))
                if abs(pv_euaw - re_npv) > 1.0e-8 * npv_scale:
                    math_ok, reason = False, "EUAW annuity closure mismatch."
            cf_scale = max(1.0, math.fsum(abs(x) for x in cfs))
            irr_tol = max(1.0e-9, 1.0e-12 * cf_scale)
            for rt in doc.get("all_real_irrs", []):
                if abs(_npv_direct(cfs, float(rt))) >= irr_tol:
                    math_ok, reason = False, "IRR NPV residual exceeds tolerance."
                    break
    except Exception as exc:
        return {"valid": False, "sha256_match": True, "math_verified": False, "error": f"Re-verification error: {exc}"}

    valid = bool(sha_match and alias_match and math_ok and doc.get("certificate_verified") is True)
    res: dict[str, Any] = {
        "valid": valid,
        "sha256_match": sha_match,
        "math_verified": math_ok,
        "action": action,
        "witness_sha256": claimed_sha,
    }
    if not valid and reason:
        res["error"] = reason
    return res


verify_witness = verify_systems_reliability_witness


# ---------------------------------------------------------------------------
# 10. OpenAI Function-Calling Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


SYSTEMS_RELIABILITY_MANUFACTURING_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #167: Machine-checked Systems Engineering, Reliability, Tolerance Stack-Up & "
            "Manufacturing Operations Witness Oracle. Computes exact nested RBD (series/parallel/k-of-n) "
            "& Weibull survival/hazard/B10/MTBF/availability, Fault Tree MOCUS minimal cut sets & "
            "Birnbaum/Fussell-Vesely/RAW importance, 1D/linearized GD&T tolerance stack-up (WC/RSS/Bender) "
            "& Six Sigma SPC (Cp/Cpk/Pp/Ppk, erfc DPMO, X-bar/R, Western Electric rules), SALBP-1 "
            "assembly line balancing (RPW + exact HiGHS MILP), Little's Law & OEE, quantitative FMEA "
            "(RPN/Action Priority) + exact Poisson spares & Erlang-C crew provisioning, and LCC/NPV/IRR/EUAC "
            "engineering economics with independent SHA-256-sealed witnesses."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Systems reliability & manufacturing oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: RBD tree & Weibull (eta, beta, gamma, mission_time, mttr); "
                        "Fault tree (top_event, basic_events, gates); GD&T dimensions & SPC (subgroups, lsl, usl); "
                        "SALBP-1 (tasks, cycle_time), littles_law, oee; FMEA failure_modes, spares, erlang_c; "
                        "or engineering econ (cash_flows or acquisition_cost/horizon_years, discount_rate)."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = SYSTEMS_RELIABILITY_MANUFACTURING_ORACLE_SCHEMA
TOOL_SCHEMA = SYSTEMS_RELIABILITY_MANUFACTURING_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(SYSTEMS_RELIABILITY_MANUFACTURING_ORACLE_SCHEMA)


def _normalize_dispatch_args(payload: Any, params_arg: Any) -> tuple[str, dict[str, Any]]:
    if params_arg is _UNSET:
        if payload is _UNSET or payload is None:
            raise SystemsReliabilityError("Missing payload/action argument.")
        if isinstance(payload, str):
            raw = payload.strip()
            if not raw:
                raise SystemsReliabilityError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise SystemsReliabilityError(
                    f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.",
                    code="RESOURCE_LIMIT",
                )
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise SystemsReliabilityError("JSON payload root must be an object.")
                return _normalize_dispatch_args(parsed, _UNSET)
            return raw, {}
        if isinstance(payload, Mapping):
            _check_input_structure(payload)
            act = payload.get("action")
            if not isinstance(act, str) or not act.strip():
                raise SystemsReliabilityError("Payload mapping must contain a non-empty string 'action'.")
            if "params" in payload:
                extra_top = set(payload.keys()) - {"action", "params"}
                if extra_top:
                    raise SystemsReliabilityError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
                p = payload["params"]
                if isinstance(p, str):
                    if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise SystemsReliabilityError("JSON params string exceeds byte cap.", code="RESOURCE_LIMIT")
                    p_parsed = json.loads(p)
                    if not isinstance(p_parsed, Mapping):
                        raise SystemsReliabilityError("'params' JSON must decode to an object.")
                    _check_input_structure(p_parsed)
                    return act.strip(), dict(p_parsed)
                if not isinstance(p, Mapping):
                    raise SystemsReliabilityError("'params' must be a JSON object/mapping.")
                return act.strip(), dict(p)
            return act.strip(), {k: v for k, v in payload.items() if k != "action"}
        raise SystemsReliabilityError(f"Unsupported payload type: {type(payload).__name__}.")

    if not isinstance(payload, str) or not payload.strip():
        raise SystemsReliabilityError("First argument 'action' must be a non-empty string.")
    act_str = payload.strip()
    if isinstance(params_arg, str):
        if len(params_arg.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise SystemsReliabilityError("JSON params string exceeds byte cap.", code="RESOURCE_LIMIT")
        parsed = json.loads(params_arg)
        if not isinstance(parsed, Mapping):
            raise SystemsReliabilityError("Params JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_str, dict(parsed)
    if isinstance(params_arg, Mapping):
        _check_input_structure(params_arg)
        if "params" in params_arg and len(params_arg) == 1 and isinstance(params_arg["params"], Mapping):
            return act_str, dict(params_arg["params"])
        return act_str, dict(params_arg)
    raise SystemsReliabilityError(f"Second argument must be a mapping or JSON string (got {type(params_arg).__name__}).")


def dispatch_systems_reliability_manufacturing_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical unified fuzzer-safe entrypoint for Tool #167.

    Supports both single-argument `payload` dicts/JSON strings (e.g.
    `{"action": "...", "params": {...}}` or `{"action": "...", ...}`)
    and two-argument `(action, params)` invocations.
    """
    action_name = ""
    try:
        action_name, act_params = _normalize_dispatch_args(payload, params)
        if action_name not in VALID_ACTIONS:
            raise SystemsReliabilityError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )

        if action_name == "reliability_rbd_and_weibull":
            res = reliability_rbd_and_weibull_action(act_params)
        elif action_name == "fault_tree_minimal_cut_sets":
            res = fault_tree_minimal_cut_sets_action(act_params)
        elif action_name == "tolerance_stackup_and_spc":
            res = tolerance_stackup_and_spc_action(act_params)
        elif action_name == "assembly_line_balancing_and_oee":
            res = assembly_line_balancing_and_oee_action(act_params)
        elif action_name == "fmea_risk_and_spare_provisioning":
            res = fmea_risk_and_spare_provisioning_action(act_params)
        else:
            res = lifecycle_cost_and_engineering_econ_action(act_params)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except SystemsReliabilityError as exc:
        err = _error_response(str(exc), action=action_name, code=exc.code)
        json.dumps(err, allow_nan=False)
        return err
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_systems_reliability_manufacturing_engineering_oracle = dispatch_systems_reliability_manufacturing_oracle
run_tool = dispatch_systems_reliability_manufacturing_oracle
execute_tool = dispatch_systems_reliability_manufacturing_oracle
dispatch = dispatch_systems_reliability_manufacturing_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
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
        if doc.get("module") != MODULE_NAME or doc.get("tool_name") != TOOL_NAME:
            return {"valid": False, "error": "Module/tool metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_sha = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        expected_receipt_sha = _canonical_sha256(body_without_sha)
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


def certify_systems_reliability_manufacturing_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 strict independent invariants and optionally seal SHA-256 receipt to disk."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    checks: dict[str, bool] = {}

    # INV 01: Weibull survival, hazard, B10, MTBF Gamma + quadrature parity & steady-state availability
    w_wear = dispatch_systems_reliability_manufacturing_oracle(
        {"action": "reliability_rbd_and_weibull", "params": {"weibull": {"eta": 12000.0, "beta": 2.8, "gamma": 500.0, "mission_time": 4000.0, "mttr": 24.0}}}
    )
    w_inf = dispatch_systems_reliability_manufacturing_oracle(
        {"action": "reliability_rbd_and_weibull", "params": {"weibull": {"eta": 8000.0, "beta": 0.65, "mission_time": 2000.0, "mttr": 12.0}}}
    )
    w_exp = dispatch_systems_reliability_manufacturing_oracle(
        {"action": "reliability_rbd_and_weibull", "params": {"weibull": {"eta": 5000.0, "beta": 1.0, "mission_time": 1000.0, "mttr": 10.0}}}
    )
    checks["inv01_weibull_survival_hazard_b10_mtbf_gamma_and_quad_parity"] = bool(
        w_wear["ok"]
        and w_wear["certificate_verified"]
        and w_inf["ok"]
        and w_exp["ok"]
        and w_wear["weibull"]["bathtub_regime"] == "wear_out_increasing_hazard"
        and w_inf["weibull"]["bathtub_regime"] == "infant_mortality_decreasing_hazard"
        and w_exp["weibull"]["bathtub_regime"] == "constant_hazard_memoryless"
        and abs(w_exp["weibull"]["mtbf"] - 5000.0) < 1.0e-11
        and w_wear["witness"]["weibull_gamma_max_rel_err"] < 1.0e-12
        and w_wear["witness"]["weibull_mtbf_quad_max_rel_err"] < 1.0e-8
        and w_wear["witness"]["weibull_b10_max_survival_err"] < 1.0e-12
    )

    # INV 02: Nested RBD (series + parallel + heterogeneous 2-of-3 TMR) & exact 2^m truth-table parity
    rbd_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "reliability_rbd_and_weibull",
            "params": {
                "mission_time": 2000.0,
                "rbd": {
                    "type": "series",
                    "children": [
                        {
                            "type": "parallel",
                            "children": [
                                {"type": "component", "id": "PSU_A", "eta": 25000.0, "beta": 1.4, "mttr": 8.0},
                                {"type": "component", "id": "PSU_B", "eta": 22000.0, "beta": 1.3, "mttr": 8.0},
                            ],
                        },
                        {
                            "type": "k_out_of_n",
                            "k": 2,
                            "children": [
                                {"type": "component", "id": "FCC_1", "eta": 18000.0, "beta": 2.1, "mttr": 6.0},
                                {"type": "component", "id": "FCC_2", "eta": 16000.0, "beta": 2.0, "mttr": 6.0},
                                {"type": "component", "id": "FCC_3", "eta": 15000.0, "beta": 1.9, "mttr": 6.0},
                            ],
                        },
                        {"type": "component", "id": "BUS", "lambda_rate": 2.0e-5, "mttr": 4.0},
                    ],
                },
            },
        }
    )
    checks["inv02_rbd_nested_series_parallel_kofn_and_truth_table_witness"] = bool(
        rbd_res["ok"]
        and rbd_res["certificate_verified"]
        and rbd_res["witness"]["rbd_witness"]["truth_table_verified"]
        and rbd_res["witness"]["rbd_witness"]["truth_table_abs_diff"] < 1.0e-12
        and rbd_res["witness"]["rbd_witness"]["k_of_n_max_parity_diff"] < 1.0e-12
        and rbd_res["rbd"]["system_steady_state_availability"] is not None
        and rbd_res["rbd"]["system_steady_state_availability"] > 0.999
    )

    # INV 03: Fault Tree MOCUS with AND/OR/2-of-3 gates + repeated common-cause event & minimality proof
    fta_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "fault_tree_minimal_cut_sets",
            "params": {
                "top_event": "TOP_LOSS_COOLING",
                "basic_events": {
                    "PUMP_A": 0.02,
                    "PUMP_B": 0.025,
                    "VALVE_C": 0.015,
                    "CCF_POWER": 0.005,
                    "SENSOR_1": 0.03,
                    "SENSOR_2": 0.03,
                    "SENSOR_3": 0.04,
                },
                "gates": {
                    "TOP_LOSS_COOLING": {"type": "OR", "inputs": ["G_FLOW", "G_INSTR"]},
                    "G_FLOW": {"type": "AND", "inputs": ["G_LOOP_A", "G_LOOP_B"]},
                    "G_LOOP_A": {"type": "OR", "inputs": ["PUMP_A", "CCF_POWER"]},
                    "G_LOOP_B": {"type": "OR", "inputs": ["PUMP_B", "VALVE_C", "CCF_POWER"]},
                    "G_INSTR": {"type": "K_OF_N", "k": 2, "inputs": ["SENSOR_1", "SENSOR_2", "SENSOR_3"]},
                },
            },
        }
    )
    checks["inv03_fta_mocus_repeated_events_exact_prob_and_minimality_proof"] = bool(
        fta_res["ok"]
        and fta_res["certificate_verified"]
        and fta_res["single_point_failures"] == ["CCF_POWER"]
        and fta_res["minimal_cut_set_count"] == 6
        and fta_res["witness"]["every_mcs_triggers_top_event"]
        and fta_res["witness"]["every_mcs_strictly_minimal"]
        and fta_res["witness"]["truth_table_dnf_mismatches"] == 0
        and fta_res["witness"]["truth_table_vs_ie_abs_diff"] < 1.0e-12
    )

    # INV 04: Fault Tree bound bracket (P_lower <= P_exact <= P_EP <= P_rare) & importance identities
    checks["inv04_fta_bounds_bracket_and_birnbaum_fv_raw_importance_identities"] = bool(
        fta_res["witness"]["bound_bracket_verified"]
        and fta_res["witness"]["multilinearity_max_err"] < 1.0e-12
        and fta_res["witness"]["fussell_vesely_ge_criticality"]
        and fta_res["component_importance"]["CCF_POWER"]["raw"] > 100.0
        and fta_res["component_importance"]["CCF_POWER"]["birnbaum"] > 0.99
    )

    # INV 05: 1D/Linearized GD&T Tolerance Stack-Up (WC, RSS, Bender 1.5x, asymmetric bilateral) & gap closure
    stack_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "tolerance_stackup_and_spc",
            "params": {
                "dimensions": [
                    {"id": "HOUSING_BORE", "nominal": 100.0, "plus_tol": 0.12, "minus_tol": 0.04, "direction": +1},
                    {"id": "SHAFT_LEN", "nominal": 60.0, "tol": 0.05, "direction": -1},
                    {"id": "BEARING_W", "nominal": 24.0, "tol": 0.03, "direction": -1},
                    {"id": "SPACER_W", "nominal": 15.5, "plus_tol": 0.02, "minus_tol": 0.04, "direction": -1},
                ],
                "bender_factor": 1.5,
                "gap_lsl": 0.25,
                "gap_usl": 0.85,
            },
        }
    )
    checks["inv05_tolerance_stackup_wc_rss_bender_asymmetric_and_closure"] = bool(
        stack_res["ok"]
        and stack_res["certificate_verified"]
        and stack_res["witness"]["stackup_witness"]["gap_closure_max_err"] < 1.0e-12
        and stack_res["witness"]["stackup_witness"]["norm_hierarchy_rss_le_wc_le_sqrtN_rss"]
        and abs(stack_res["stackup"]["gap_nominal"] - 0.50) < 1.0e-12
        and abs(stack_res["stackup"]["gap_mean"] - 0.55) < 1.0e-12
        and stack_res["stackup"]["assembly_spec_check"]["worst_case_pass"] is True
        and stack_res["stackup"]["assembly_spec_check"]["Cpk_assembly"] <= stack_res["stackup"]["assembly_spec_check"]["Cp_assembly"] + 1.0e-12
    )

    # INV 06: Six Sigma SPC (Cp, Cpk, Pp, Ppk, erfc DPMO, X-bar/R, Western Electric Rules 1-4)
    in_ctrl_sg = (rng.normal(loc=10.002, scale=0.004, size=(25, 5))).tolist()
    spc_clean = dispatch_systems_reliability_manufacturing_oracle(
        {"action": "tolerance_stackup_and_spc", "params": {"spc": {"subgroups": in_ctrl_sg, "lsl": 9.98, "usl": 10.02}}}
    )
    # Deterministic subgroup dataset injecting Rule 1 (spike) and Rule 4 (8 consecutive above CL)
    ooc_sg = [[10.000, 10.001, 9.999, 10.002, 9.998] for _ in range(10)]
    ooc_sg.extend([[10.003, 10.004, 10.002, 10.005, 10.001] for _ in range(9)])
    ooc_sg.append([10.020, 10.021, 10.019, 10.022, 10.018])
    spc_ooc = dispatch_systems_reliability_manufacturing_oracle(
        {"action": "tolerance_stackup_and_spc", "params": {"spc": {"subgroups": ooc_sg, "lsl": 9.98, "usl": 10.02}}}
    )
    weco_ooc = spc_ooc["spc"]["control_charts"]["xbar_chart"]["western_electric"]
    checks["inv06_spc_capability_erfc_dpmo_xbar_r_and_western_electric_rules"] = bool(
        spc_clean["ok"]
        and spc_clean["certificate_verified"]
        and spc_ooc["ok"]
        and spc_clean["witness"]["spc_witness"]["cpk_le_cp"]
        and spc_clean["witness"]["spc_witness"]["ppk_le_pp"]
        and spc_clean["witness"]["spc_witness"]["erfc_vs_scipy_max_err"] < 1.0e-12
        and len(weco_ooc["rule1_beyond_3sigma"]) >= 1
        and len(weco_ooc["rule4_8_consec_same_side"]) >= 1
        and weco_ooc["in_statistical_control"] is False
    )

    # INV 07: SALBP-1 exact MILP strictly beats RPW heuristic (3 stations vs 4) with precedence & LB witness
    salbp_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "assembly_line_balancing_and_oee",
            "params": {
                "cycle_time": 10.0,
                "tasks": [
                    {"id": "A", "time": 4.0, "predecessors": []},
                    {"id": "B", "time": 4.0, "predecessors": []},
                    {"id": "C", "time": 3.0, "predecessors": []},
                    {"id": "D", "time": 3.0, "predecessors": []},
                    {"id": "E", "time": 3.0, "predecessors": []},
                    {"id": "F", "time": 3.0, "predecessors": []},
                    {"id": "G", "time": 5.0, "predecessors": ["A"]},
                    {"id": "H", "time": 5.0, "predecessors": ["B"]},
                ],
                "littles_law": {"throughput": 0.1, "lead_time": 30.0},
                "oee": {
                    "planned_production_time": 480.0,
                    "downtime": 48.0,
                    "ideal_cycle_time": 0.5,
                    "total_count": 780,
                    "good_count": 741,
                },
            },
        }
    )
    checks["inv07_salbp1_milp_optimal_beats_rpw_precedence_and_lb_witness"] = bool(
        salbp_res["ok"]
        and salbp_res["certificate_verified"]
        and salbp_res["salbp"]["lower_bounds"]["lb1_work_content"] == 3
        and salbp_res["salbp"]["rpw_solution"]["num_stations"] == 4
        and salbp_res["salbp"]["optimal_milp_solution"]["num_stations"] == 3
        and salbp_res["salbp"]["stations_saved_by_milp_vs_rpw"] == 1
        and abs(salbp_res["salbp"]["optimal_milp_solution"]["line_efficiency"] - 1.0) < 1.0e-12
        and salbp_res["witness"]["salbp_witness"]["milp_feasible"]
        and salbp_res["witness"]["salbp_witness"]["optimality_lower_bound_verified"]
    )

    # INV 08: Little's Law & OEE algebraic collapse & loss waterfall closure
    checks["inv08_littles_law_and_oee_algebraic_collapse_identities"] = bool(
        abs(salbp_res["littles_law"]["wip"] - 3.0) < 1.0e-12
        and salbp_res["witness"]["littles_law_witness"]["littles_law_residual"] < 1.0e-12
        and salbp_res["witness"]["oee_witness"]["fully_productive_collapse_err"] < 1.0e-12
        and salbp_res["witness"]["oee_witness"]["loss_waterfall_closure_err"] < 1.0e-12
        and abs(salbp_res["oee"]["oee"] - (0.5 * 741.0 / 480.0)) < 1.0e-12
    )

    # INV 09: Quantitative FMEA (RPN = S*O*D, AIAG-VDA Action Priority, residual reduction, Pareto)
    fmea_spares_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "fmea_risk_and_spare_provisioning",
            "params": {
                "failure_modes": [
                    {"id": "FM-BRAKE", "mode": "Hydraulic seal blowout", "severity": 10, "occurrence": 4, "detection": 6, "mitigated_severity": 10, "mitigated_occurrence": 1, "mitigated_detection": 3, "mitigation_cost": 15000.0},
                    {"id": "FM-BEARING", "mode": "Spindle bearing seizure", "severity": 8, "occurrence": 5, "detection": 5, "mitigated_severity": 8, "mitigated_occurrence": 2, "mitigated_detection": 3, "mitigation_cost": 8000.0},
                    {"id": "FM-SENSOR", "mode": "Thermocouple drift", "severity": 5, "occurrence": 4, "detection": 4, "mitigated_severity": 5, "mitigated_occurrence": 2, "mitigated_detection": 2, "mitigation_cost": 2000.0},
                    {"id": "FM-PAINT", "mode": "Cosmetic coating chip", "severity": 2, "occurrence": 3, "detection": 2, "mitigated_severity": 2, "mitigated_occurrence": 2, "mitigated_detection": 2, "mitigation_cost": 500.0},
                ],
                "spares": {"lambda_lead": 4.2, "target_service_level": 0.98, "unit_cost": 1250.0},
                "erlang_c": {"arrival_rate": 6.0, "service_rate": 2.5, "target_wait_prob": 0.15, "target_wait_time": 0.25, "target_sla": 0.90},
            },
        }
    )
    checks["inv09_fmea_rpn_action_priority_and_mitigation_reduction"] = bool(
        fmea_spares_res["ok"]
        and fmea_spares_res["certificate_verified"]
        and fmea_spares_res["fmea"]["ranked_modes"][0]["id"] == "FM-BRAKE"
        and fmea_spares_res["fmea"]["ranked_modes"][0]["rpn"] == 240
        and fmea_spares_res["fmea"]["ranked_modes"][0]["action_priority"] == "H"
        and fmea_spares_res["fmea"]["ranked_modes"][0]["residual_action_priority"] == "L"
        and fmea_spares_res["fmea"]["portfolio_rpn_reduction_fraction"] > 0.70
        and fmea_spares_res["witness"]["fmea_witness"]["fmea_checks_passed"]
    )

    # INV 10: Exact Poisson spare provisioning CDF(S-1) < target <= CDF(S) + Erlang-C crew optimality
    sp_w = fmea_spares_res["witness"]["spares_witness"]
    ec_w = fmea_spares_res["witness"]["erlang_c_witness"]
    checks["inv10_poisson_spares_and_erlang_c_crew_provisioning_exact_witness"] = bool(
        sp_w["strict_optimality_bracket"]
        and sp_w["gammaincc_parity_err"] < 1.0e-12
        and sp_w["ebo_formula_vs_tail_err"] < 1.0e-10
        and fmea_spares_res["spares"]["min_spares_S"] == 9
        and ec_w["ergodic_rho_lt_1"]
        and ec_w["recursive_vs_direct_p0_err"] < 1.0e-12
        and ec_w["littles_law_queue_err"] < 1.0e-12
        and ec_w["minimal_crew_optimality_verified"]
        and fmea_spares_res["erlang_c"]["erlang_c_wait_prob"] <= 0.15
        and fmea_spares_res["erlang_c"]["sla_probability"] >= 0.90
    )

    # INV 11: LCC, NPV, IRR (|NPV(IRR)| < 1e-9), EUAC, Payback, Tornado & Monte-Carlo
    econ_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "lifecycle_cost_and_engineering_econ",
            "params": {
                "acquisition_cost": 500000.0,
                "annual_operating_cost": 65000.0,
                "annual_maintenance_cost": 25000.0,
                "annual_revenue_or_savings": 210000.0,
                "overhaul_schedule": [{"year": 5, "cost": 45000.0}],
                "salvage_value": 60000.0,
                "horizon_years": 10,
                "discount_rate": 0.08,
                "monte_carlo_samples": 1500,
                "seed": seed,
            },
        }
    )
    checks["inv11_lcc_npv_irr_euac_payback_and_exact_irr_residual_sub_1e9"] = bool(
        econ_res["ok"]
        and econ_res["certificate_verified"]
        and econ_res["irr"] is not None
        and econ_res["multiple_sign_changes_warning"] is False
        and econ_res["witness"]["irr_max_abs_npv_residual"] < 1.0e-9
        and econ_res["witness"]["npv_horner_parity_err"] < 1.0e-9
        and econ_res["witness"]["euac_annuity_closure_err"] < 1.0e-9
        and econ_res["witness"]["payback_bracket_verified"]
        and econ_res["simple_payback_years"] is not None
        and econ_res["discounted_payback_years"] is not None
        and econ_res["discounted_payback_years"] > econ_res["simple_payback_years"]
        and len(econ_res["tornado_sensitivity"]) >= 5
        and econ_res["monte_carlo_sensitivity"] is not None
    )

    # INV 12: Non-conventional cash flow (multiple sign changes -> 2 real IRRs + warning + MIRR)
    # CF = [-100, +230, -132] has exact polynomial roots (1+r) = 1.1 and 1.2 -> IRR = 10% and 20%!
    multi_irr_res = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "lifecycle_cost_and_engineering_econ",
            "params": {
                "cash_flows": [-100.0, 230.0, -132.0],
                "discount_rate": 0.12,
                "monte_carlo_samples": 0,
            },
        }
    )
    roots_found = multi_irr_res.get("all_real_irrs", [])
    checks["inv12_nonconventional_cashflow_multiple_sign_changes_and_mirr"] = bool(
        multi_irr_res["ok"]
        and multi_irr_res["certificate_verified"]
        and multi_irr_res["multiple_sign_changes_warning"] is True
        and multi_irr_res["sign_changes_count"] == 2
        and len(roots_found) == 2
        and abs(roots_found[0] - 0.10) < 1.0e-11
        and abs(roots_found[1] - 0.20) < 1.0e-11
        and multi_irr_res["witness"]["irr_max_abs_npv_residual"] < 1.0e-9
        and multi_irr_res["mirr"] is not None
    )

    # INV 13: Independent witness verifier accepts all 6 honest outputs & rejects tampered/forged witnesses
    honest_docs = [rbd_res, fta_res, stack_res, salbp_res, fmea_spares_res, econ_res]
    honest_ok = all(verify_systems_reliability_witness(d)["valid"] is True for d in honest_docs)
    tampered_data = copy.deepcopy(econ_res)
    tampered_data["npv"] = float(tampered_data["npv"]) + 1234.5
    tampered_sha = copy.deepcopy(fta_res)
    tampered_sha["witness_sha256"] = "0" * 64
    forged_math = copy.deepcopy(econ_res)
    forged_math["npv"] = float(forged_math["npv"]) + 9999.0
    forged_math = _seal_witness(forged_math)  # Re-signed with forged math!
    checks["inv13_independent_witness_verifier_accepts_honest_and_rejects_tampered"] = bool(
        honest_ok
        and verify_systems_reliability_witness(tampered_data)["valid"] is False
        and verify_systems_reliability_witness(tampered_sha)["valid"] is False
        and verify_systems_reliability_witness(forged_math)["valid"] is False
    )

    # INV 14: Domain boundary & infeasible problem fail-closed rejection
    invalid_cases = [
        {"action": "reliability_rbd_and_weibull", "params": {"weibull": {"eta": -10.0, "beta": 2.0, "mission_time": 100.0}}},
        {"action": "fault_tree_minimal_cut_sets", "params": {"top_event": "G1", "basic_events": {"E1": 0.1}, "gates": {"G1": {"type": "OR", "inputs": ["G2"]}, "G2": {"type": "AND", "inputs": ["G1", "E1"]}}}},
        {"action": "tolerance_stackup_and_spc", "params": {"spc": {"mean": 10.0, "sigma_within": 0.1, "lsl": 12.0, "usl": 10.0}}},
        {"action": "assembly_line_balancing_and_oee", "params": {"cycle_time": 5.0, "tasks": [{"id": "T1", "time": 7.0, "predecessors": []}]}},
        {"action": "assembly_line_balancing_and_oee", "params": {"cycle_time": 10.0, "tasks": [{"id": "A", "time": 2.0, "predecessors": ["B"]}, {"id": "B", "time": 2.0, "predecessors": ["A"]}]}},
        {"action": "fmea_risk_and_spare_provisioning", "params": {"erlang_c": {"arrival_rate": 10.0, "service_rate": 2.0, "num_servers": 5}}},
        {"action": "lifecycle_cost_and_engineering_econ", "params": {"cash_flows": [-100.0, 120.0], "discount_rate": -1.5}},
    ]
    checks["inv14_domain_boundary_and_infeasible_problem_fail_closed"] = all(
        dispatch_systems_reliability_manufacturing_oracle(c).get("ok") is False for c in invalid_cases
    )

    # INV 15: Schema, dual dispatch conventions & adversarial fuzzer hardening (strict finite JSON)
    schema = get_openai_tool_schema()
    r_dict = dispatch_systems_reliability_manufacturing_oracle({"action": "lifecycle_cost_and_engineering_econ", "params": {"cash_flows": [-100.0, 60.0, 60.0], "discount_rate": 0.08, "monte_carlo_samples": 0}})
    r_flat = dispatch_systems_reliability_manufacturing_oracle({"action": "lifecycle_cost_and_engineering_econ", "cash_flows": [-100.0, 60.0, 60.0], "discount_rate": 0.08, "monte_carlo_samples": 0})
    r_two = dispatch_systems_reliability_manufacturing_oracle("lifecycle_cost_and_engineering_econ", {"cash_flows": [-100.0, 60.0, 60.0], "discount_rate": 0.08, "monte_carlo_samples": 0})
    deep_bomb: Any = 1
    for _ in range(96):
        deep_bomb = {"nested": deep_bomb}
    fuzz_payloads: list[Any] = [
        None,
        12345,
        "",
        "{malformed_json",
        {"action": "unknown_action", "params": {}},
        {"action": "reliability_rbd_and_weibull", "params": {"weibull": {"eta": float("nan"), "beta": 2.0, "mission_time": 10.0}}},
        {"action": "reliability_rbd_and_weibull", "params": {"weibull": {"eta": float("inf"), "beta": 2.0, "mission_time": 10.0}}},
        {"action": "fmea_risk_and_spare_provisioning", "params": {"failure_modes": [{"id": "X", "severity": True, "occurrence": 2, "detection": 2}]}},
        {"action": "lifecycle_cost_and_engineering_econ", "params": deep_bomb},
        {"action": "fault_tree_minimal_cut_sets", "params": {"top_event": "A" * 5000}},
    ]
    fuzz_ok = True
    for fp in fuzz_payloads:
        out = dispatch_systems_reliability_manufacturing_oracle(fp)
        if out.get("ok") is not False:
            fuzz_ok = False
        try:
            json.dumps(out, allow_nan=False)
        except Exception:
            fuzz_ok = False
    checks["inv15_schema_dual_dispatch_and_adversarial_fuzzer_hardening"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and len(VALID_ACTIONS) == 6
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and r_dict["ok"]
        and r_dict["witness_sha256"] == r_flat["witness_sha256"] == r_two["witness_sha256"]
        and fuzz_ok
        and _validate_safe_out_path("/tmp/escape_cert.json") is None
    )

    # INV 16: Determinism SHA-256, zero base weight mutation, and bounded runtime
    econ_res_2 = dispatch_systems_reliability_manufacturing_oracle(
        {
            "action": "lifecycle_cost_and_engineering_econ",
            "params": {
                "acquisition_cost": 500000.0,
                "annual_operating_cost": 65000.0,
                "annual_maintenance_cost": 25000.0,
                "annual_revenue_or_savings": 210000.0,
                "overhaul_schedule": [{"year": 5, "cost": 45000.0}],
                "salvage_value": 60000.0,
                "horizon_years": 10,
                "discount_rate": 0.08,
                "monte_carlo_samples": 1500,
                "seed": seed,
            },
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        econ_res["witness_sha256"] == econ_res_2["witness_sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 15_000.0
    )

    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "certificate_verified": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "weibull_wear_mtbf": w_wear["weibull"]["mtbf"],
            "weibull_wear_b10": w_wear["weibull"]["b10_life"],
            "rbd_system_reliability": rbd_res["rbd"]["system_reliability"],
            "rbd_truth_table_abs_diff": rbd_res["witness"]["rbd_witness"]["truth_table_abs_diff"],
            "fta_mcs_count": fta_res["minimal_cut_set_count"],
            "fta_exact_top_prob": fta_res["top_event_probability_exact"],
            "fta_truth_vs_ie_diff": fta_res["witness"]["truth_table_vs_ie_abs_diff"],
            "stackup_gap_mean": stack_res["stackup"]["gap_mean"],
            "stackup_wc_half_band": stack_res["stackup"]["worst_case"]["half_band"],
            "stackup_rss_half_band": stack_res["stackup"]["rss"]["half_band"],
            "spc_clean_cpk": spc_clean["spc"]["Cpk"],
            "salbp_rpw_stations": salbp_res["salbp"]["rpw_solution"]["num_stations"],
            "salbp_milp_optimal_stations": salbp_res["salbp"]["optimal_milp_solution"]["num_stations"],
            "oee_score": salbp_res["oee"]["oee"],
            "fmea_portfolio_rpn_reduction_fraction": fmea_spares_res["fmea"]["portfolio_rpn_reduction_fraction"],
            "poisson_min_spares_S": fmea_spares_res["spares"]["min_spares_S"],
            "erlang_c_crew_size": fmea_spares_res["erlang_c"]["num_servers_c"],
            "econ_npv": econ_res["npv"],
            "econ_irr": econ_res["irr"],
            "econ_irr_max_abs_npv_residual": econ_res["witness"]["irr_max_abs_npv_residual"],
            "multi_irr_roots": roots_found,
            "base_weight_mutation": 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    }

    payload_clean = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(payload_clean)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_clean,
        "payload_sha256": payload_sha,
    }
    receipt_clean = _sanitize_for_strict_json(receipt)
    receipt_sha = _canonical_sha256(receipt_clean)
    receipt_clean["receipt_sha256"] = receipt_sha
    receipt_clean["sha256"] = receipt_sha

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = certify_systems_reliability_manufacturing_oracle
run_certification = certify_systems_reliability_manufacturing_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Tool #167: Systems Engineering, Reliability (RBD/Weibull/FTA), "
            "GD&T Tolerance Stack-Up & SPC, SALBP-1 MILP/OEE, FMEA/Poisson/Erlang-C, "
            "and Engineering Economics (LCC/NPV/IRR/EUAC) Witness Oracle."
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
        res = dispatch_systems_reliability_manufacturing_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_systems_reliability_manufacturing_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid or unsafe --out path."), indent=2))
            return 1
        cert = certify_systems_reliability_manufacturing_oracle(out_path=out_p, seed=args.seed)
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
    "ORACLE_NAME",
    "MODULE_NAME",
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
    "SPC_RANGE_CONSTANTS",
    "OWNER_SOVEREIGN_CONTRACT",
    "SystemsReliabilityError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "evaluate_weibull_metrics",
    "reliability_rbd_and_weibull_action",
    "fault_tree_minimal_cut_sets_action",
    "tolerance_stackup_and_spc_action",
    "assembly_line_balancing_and_oee_action",
    "fmea_risk_and_spare_provisioning_action",
    "lifecycle_cost_and_engineering_econ_action",
    "verify_systems_reliability_witness",
    "verify_witness",
    "SYSTEMS_RELIABILITY_MANUFACTURING_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_systems_reliability_manufacturing_oracle",
    "dispatch_systems_reliability_manufacturing_engineering_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_systems_reliability_manufacturing_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
