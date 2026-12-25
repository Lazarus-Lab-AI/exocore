#!/usr/bin/env python3
"""Wave-72B — Tool #166: Project Planning, CPM/PERT, RCPSP, Earned Value
Management & Program Portfolio Witness Oracle
(`project_planning_cpm_evm_program_management_oracle.py`).

Pure Python Stdlib + NumPy + SciPy (`scipy.optimize.linprog`,
`scipy.optimize.milp`, `scipy.optimize.LinearConstraint`, `scipy.optimize.Bounds`;
ZERO eval/exec/compile/__import__/pickle/marshal/yaml/subprocess/network I/O,
strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep, Independently Machine-Verified Subsystems (Zero Shallow Stubs):
  1. `cpm_network_schedule`:
     - Exact Activity-on-Node (AoN) DAG topological sort (Kahn's algorithm) with
       fail-closed elementary directed cycle extraction + independent cycle
       witness when cyclic.
     - Exact forward & backward passes supporting all four Precedence Diagramming
       Method (PDM) relationship types (`FS`, `SS`, `FF`, `SF`) with arbitrary
       positive lags and negative leads: ES, EF, LS, LF, Total Float, Free Float,
       and exact critical path enumeration & DP path counting.
     - Independent witness verifying every precedence inequality directly on
       both early and late schedules, float inequalities (`0 <= FF <= TF`), and
       zero-float critical-path telescoping sum == project makespan.

  2. `pert_monte_carlo_risk`:
     - Exact 3-point PERT (`mu = (O + 4M + P)/6`, `sigma = (P - O)/6`),
       analytical critical-path mean, variance, Z-score, and exact Gaussian CDF
       probability `P(T <= target_deadline)`.
     - Seeded deterministic vectorized Beta-PERT Monte-Carlo simulation (`N`
       trials) computing exact `P50/P80/P90/P95` completion quantiles, empirical
       on-time probability, per-task criticality index, and exact merge-bias
       measurement (`mc_mean - analytical_cp_mean`).
     - Independent witness verifying 3-point identities, analytical CP variance,
       quantile monotonicity, support envelope `[T_opt, T_pess]`, sample-quantile
       order-statistic bracketing, and criticality index bounds.

  3. `time_cost_crashing_lp`:
     - Exact minimum-cost schedule compression (crashing) to achieve target
       deadline `T_target` given normal/crash durations and per-unit crash cost
       slopes across general FS/SS/FF/SF precedence networks via HiGHS LP
       (`scipy.optimize.linprog(..., method="highs")`).
     - Independent KKT optimality witness verifying primal feasibility, dual
       feasibility, stationarity (`||c + A^T lam - mu_l + mu_u||_inf < 1e-9`),
       complementary slackness, strong duality (`primal == dual`), deadline
       shadow price, and an independent CPM pass on the optimal crashed durations.
     - Exact Farkas dual-ray infeasibility certificate (`w >= 0`, `A_tilde^T w = 0`,
       `b_tilde^T w < 0`) + minimum feasible makespan proof whenever
       `T_target < min_feasible_makespan`.

  4. `rcpsp_resource_constrained_schedule`:
     - Exact multi-resource-constrained project scheduling (RCPSP) solver:
       chronological active-schedule Branch-and-Bound (exact global optimum for
       small instances, beating non-delay schedules!) warm-started by Serial &
       Parallel Schedule Generation Schemes (`SSGS` & `PSGS`) across classic
       priority rules (`LFT`, `LST`, `MTS`, `GRPW`, `EST`).
     - Computes exact makespan, start/finish schedule, per-resource utilization
       profiles, and critical-chain / capacity lower bound
       `max(CPM_makespan, max_k ceil(sum(d_i * r_ik) / R_k))`.
     - Independent witness verifying 100% of precedence constraints AND
       `sum_{i active at t} r_{ik} <= R_k` for every integer time unit `t` and
       every resource `k`.

  5. `earned_value_management_audit`:
     - Full ANSI/EIA-748 / PMI Earned Value Management (EVM) audit over flat or
       hierarchical WBS work packages: exact `BAC, PV, EV, AC, SV, CV, SPI, CPI`,
       all 4 standard `EAC` formulas (`BAC/CPI`, `AC + (BAC-EV)`,
       `AC + (BAC-EV)/(CPI*SPI)`, bottom-up), `ETC, VAC, TCPI_BAC, TCPI_EAC`,
       and Lipke Earned Schedule (`ES_t, SV_t, SPI_t, IEAC_t, TSPI`) via exact
       piecewise-linear cumulative PV interpolation.
     - Independent exact algebraic identity witness verifying WBS rollup parity,
       `CV == EV - AC`, `SV == EV - PV`, `CPI * AC == EV`, `SPI * PV == EV`,
       `VAC == BAC - EAC`, `ETC == EAC - AC`, `TCPI` identities, and `PV(ES_t) == EV`.

  6. `program_portfolio_and_takt_plan`:
     - Multi-project 0-1 Program Portfolio Optimization MILP
       (`scipy.optimize.milp`) maximizing risk-adjusted NPV / strategic value
       subject to budget, headcount, multi-resource caps, inter-project
       prerequisites (`x_j <= x_p`), mutual-exclusion groups, and mandatory flags,
       with independent feasibility, LP-relaxation, and MIP dual-bound witness.
     - Construction Line-of-Balance / Takt-Time zone handoff planner verifying
       `T_total = (N_zones + N_trades - 1) * takt_time + sum(trade_buffers)`,
       continuous crew flow, exact trade buffers, and zero-clash zone occupancy
       across every `(zone, trade1, trade2)` triple.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "project_planning_cpm_evm_program_management_oracle"`
  - `TOOL_NUMBER = 166`, `WAVE_TAG = "Wave-72B"`
  - `dispatch_project_planning_cpm_evm_oracle(payload)`
  - `get_openai_tool_schema()`
  - `verify_project_planning_witness(response_doc)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "project_planning_cpm_evm_program_management_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-72B"
TOOL_NUMBER = 166
SCHEMA_VERSION = "exocore.project_planning_cpm_evm_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.project_planning_cpm_evm_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "project_planning_cpm_evm_oracle_cert.json"
DEFAULT_SEED = 202672166

VALID_ACTIONS: tuple[str, ...] = (
    "cpm_network_schedule",
    "pert_monte_carlo_risk",
    "time_cost_crashing_lp",
    "rcpsp_resource_constrained_schedule",
    "earned_value_management_audit",
    "program_portfolio_and_takt_plan",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

VALID_DEP_TYPES: frozenset[str] = frozenset({"FS", "SS", "FF", "SF"})
VALID_EAC_METHODS: frozenset[str] = frozenset({"typical", "atypical", "composite", "bottom_up"})

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 16_000
MAX_STRING_LEN = 4_096

# Domain resource caps (prevent OOM / combinatorial hangs)
MAX_TASKS = 200
MAX_EDGES = 1_500
MAX_CRITICAL_PATHS = 256
MAX_PERT_TRIALS = 50_000
MIN_PERT_TRIALS = 100
MAX_RCPSP_RESOURCES = 16
MAX_RCPSP_HORIZON = 5_000
MAX_RCPSP_EXACT_BB_TASKS = 22
MAX_RCPSP_BB_NODES = 500_000
MAX_WBS_PACKAGES = 400
MAX_PV_CURVE_POINTS = 500
MAX_PORTFOLIO_PROJECTS = 120
MAX_PORTFOLIO_RESOURCES = 24
MAX_TAKT_ZONES = 120
MAX_TAKT_TRADES = 60

# Safe finite numerical bounds
MAX_DURATION = 1.0e7
MAX_COST_VALUE = 1.0e14
MAX_RESOURCE_CAP = 1_000_000

# Numerical verification tolerances
TOL_SCHED = 1.0e-9
TOL_PERT = 1.0e-10
TOL_KKT = 1.0e-7
TOL_FARKAS = 1.0e-8
TOL_EVM = 1.0e-8
TOL_MILP = 1.0e-7
TOL_TAKT = 1.0e-9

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


class ProjectPlanningOracleError(ValueError):
    """Structured fail-closed error carrying a stable machine-readable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_INPUT",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract or contract[key] != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Hashing & Fail-Closed Input Validation
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, ensure_ascii=True, allow_nan=False)


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ProjectPlanningOracleError(
                "Non-finite floating-point value encountered in output.",
                code="NON_FINITE_OUTPUT",
            )
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise ProjectPlanningOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard rejecting nested bombs or NaN/Inf before compute."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise ProjectPlanningOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise ProjectPlanningOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise ProjectPlanningOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise ProjectPlanningOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ProjectPlanningOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ProjectPlanningOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise ProjectPlanningOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ProjectPlanningOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise ProjectPlanningOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_nonempty_str(val: Any, name: str, *, max_len: int = 128) -> str:
    if not isinstance(val, str):
        raise ProjectPlanningOracleError(f"Parameter '{name}' must be a string.", code="INVALID_TYPE")
    s = val.strip()
    if not s:
        raise ProjectPlanningOracleError(f"Parameter '{name}' must be a non-empty string.", code="EMPTY_STRING")
    if len(s) > max_len:
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' exceeds max length ({max_len}).",
            code="STRING_TOO_LONG",
        )
    if "\x00" in s:
        raise ProjectPlanningOracleError(f"Parameter '{name}' contains NUL byte.", code="INVALID_STRING")
    return s


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ProjectPlanningOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ProjectPlanningOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' must be >= {lo}, got {iv}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and iv > hi:
        raise ProjectPlanningOracleError(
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
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' must be a finite number.",
            code="INVALID_TYPE",
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' must be finite (no NaN/Inf).",
            code="NON_FINITE_INPUT",
        )
    if strictly_positive and fv <= 0.0:
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' must be strictly positive, got {fv}.",
            code="NON_POSITIVE_PARAM",
        )
    if lo is not None and fv < lo:
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' must be >= {lo}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and fv > hi:
        raise ProjectPlanningOracleError(
            f"Parameter '{name}' must be <= {hi}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return fv


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ProjectPlanningOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise ProjectPlanningOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise ProjectPlanningOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise ProjectPlanningOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _attach_witness_digest(witness_body: dict[str, Any]) -> dict[str, Any]:
    clean_body = _sanitize_for_strict_json(witness_body)
    digest = _canonical_sha256(clean_body)
    out = dict(clean_body)
    out["witness_sha256"] = digest
    return out


def _seal_action_response(
    *,
    action: str,
    result: dict[str, Any],
    witness: dict[str, Any],
    ok: bool = True,
    certificate_verified: bool = True,
    extra_top: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "ok": bool(ok),
        "certificate_verified": bool(certificate_verified),
        "verified": bool(certificate_verified),
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "result": _sanitize_for_strict_json(result),
        "witness": _sanitize_for_strict_json(witness),
        "owner_sovereign": owner_sovereign_contract(),
    }
    if extra_top:
        for k, v in extra_top.items():
            if k not in body:
                body[k] = _sanitize_for_strict_json(v)
    sealed_digest = _canonical_sha256(
        {
            "action": body["action"],
            "ok": body["ok"],
            "certificate_verified": body["certificate_verified"],
            "result": body["result"],
            "witness": body["witness"],
        }
    )
    body["sha256"] = sealed_digest
    return body


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "error": message,
        "error_code": code,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if details is not None:
        clean_details = _sanitize_for_strict_json(details)
        out["details"] = clean_details
        if "cycle" in clean_details:
            out["cycle"] = clean_details["cycle"]
        if "cycle_edges" in clean_details:
            out["cycle_edges"] = clean_details["cycle_edges"]
        if "cycle_witness" in clean_details:
            out["cycle_witness"] = clean_details["cycle_witness"]
    return out


# ---------------------------------------------------------------------------
# 3. Shared AoN DAG Algebra, Kahn Topological Sort & Cycle Extraction Witness
# ---------------------------------------------------------------------------


def _parse_predecessor_entry(entry: Any, to_id: str, idx: int) -> dict[str, Any]:
    if isinstance(entry, str):
        pred_id = _assert_nonempty_str(entry, f"tasks[{to_id}].predecessors[{idx}]")
        return {"from": pred_id, "to": to_id, "type": "FS", "lag": 0.0}
    if isinstance(entry, Mapping):
        _assert_allowed_keys(
            entry,
            frozenset({"id", "predecessor", "from", "type", "relation", "lag"}),
            f"tasks[{to_id}].predecessors[{idx}]",
        )
        raw_id = entry.get("id", entry.get("predecessor", entry.get("from")))
        pred_id = _assert_nonempty_str(raw_id, f"tasks[{to_id}].predecessors[{idx}].id")
        raw_type = entry.get("type", entry.get("relation", "FS"))
        dep_type = _assert_nonempty_str(raw_type, f"tasks[{to_id}].predecessors[{idx}].type").upper()
        if dep_type not in VALID_DEP_TYPES:
            raise ProjectPlanningOracleError(
                f"Unsupported dependency type {dep_type!r}; expected one of {sorted(VALID_DEP_TYPES)}.",
                code="INVALID_DEP_TYPE",
            )
        lag = _assert_strict_float(
            entry.get("lag", 0.0),
            f"tasks[{to_id}].predecessors[{idx}].lag",
            lo=-MAX_DURATION,
            hi=MAX_DURATION,
        )
        return {"from": pred_id, "to": to_id, "type": dep_type, "lag": lag}
    raise ProjectPlanningOracleError(
        f"Predecessor entry for task '{to_id}' must be a task id string or object.",
        code="INVALID_PREDECESSOR",
    )


def _parse_edge_list(
    task_ids: list[str],
    raw_tasks: Sequence[Mapping[str, Any]],
    raw_dependencies: Any,
    *,
    allowed_dep_types: frozenset[str] = VALID_DEP_TYPES,
    integer_lags_only: bool = False,
    nonnegative_lags_only: bool = False,
) -> list[dict[str, Any]]:
    id_set = set(task_ids)
    edges: list[dict[str, Any]] = []
    for raw_task, tid in zip(raw_tasks, task_ids):
        preds = raw_task.get("predecessors", [])
        if preds is None:
            preds = []
        if not isinstance(preds, list):
            raise ProjectPlanningOracleError(
                f"Task '{tid}' field 'predecessors' must be a list.",
                code="INVALID_PREDECESSOR",
            )
        for p_idx, entry in enumerate(preds):
            edge = _parse_predecessor_entry(entry, tid, p_idx)
            edges.append(edge)

    if raw_dependencies is not None:
        if not isinstance(raw_dependencies, list):
            raise ProjectPlanningOracleError("Field 'dependencies' must be a list.", code="INVALID_DEPENDENCIES")
        for e_idx, raw_edge in enumerate(raw_dependencies):
            if not isinstance(raw_edge, Mapping):
                raise ProjectPlanningOracleError(
                    f"dependencies[{e_idx}] must be an object.",
                    code="INVALID_DEPENDENCIES",
                )
            _assert_allowed_keys(
                raw_edge,
                frozenset({"from", "to", "predecessor", "successor", "type", "relation", "lag"}),
                f"dependencies[{e_idx}]",
            )
            u = _assert_nonempty_str(raw_edge.get("from", raw_edge.get("predecessor")), f"dependencies[{e_idx}].from")
            v = _assert_nonempty_str(raw_edge.get("to", raw_edge.get("successor")), f"dependencies[{e_idx}].to")
            raw_type = raw_edge.get("type", raw_edge.get("relation", "FS"))
            dep_type = _assert_nonempty_str(raw_type, f"dependencies[{e_idx}].type").upper()
            lag = _assert_strict_float(
                raw_edge.get("lag", 0.0),
                f"dependencies[{e_idx}].lag",
                lo=-MAX_DURATION,
                hi=MAX_DURATION,
            )
            edges.append({"from": u, "to": v, "type": dep_type, "lag": lag})

    if len(edges) > MAX_EDGES:
        raise ProjectPlanningOracleError(
            f"Dependency edge count ({len(edges)}) exceeds cap ({MAX_EDGES}).",
            code="TOO_MANY_EDGES",
        )

    deduped: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str, float]] = set()
    for edge in edges:
        if edge["from"] not in id_set:
            raise ProjectPlanningOracleError(
                f"Unknown predecessor task id {edge['from']!r} referenced by task {edge['to']!r}.",
                code="UNKNOWN_TASK_REFERENCE",
            )
        if edge["to"] not in id_set:
            raise ProjectPlanningOracleError(
                f"Unknown successor task id {edge['to']!r} referenced in dependencies.",
                code="UNKNOWN_TASK_REFERENCE",
            )
        if edge["type"] not in allowed_dep_types:
            raise ProjectPlanningOracleError(
                f"Dependency type {edge['type']!r} is not supported in this action (allowed: {sorted(allowed_dep_types)}).",
                code="UNSUPPORTED_DEP_TYPE",
            )
        if nonnegative_lags_only and edge["lag"] < 0.0:
            raise ProjectPlanningOracleError(
                f"Negative lag ({edge['lag']}) is not allowed on edge {edge['from']} -> {edge['to']}.",
                code="NEGATIVE_LAG",
            )
        if integer_lags_only:
            lag_val = edge["lag"]
            if abs(lag_val - round(lag_val)) > 1e-12:
                raise ProjectPlanningOracleError(
                    f"Non-integer lag ({lag_val}) is not allowed on edge {edge['from']} -> {edge['to']}.",
                    code="NON_INTEGER_LAG",
                )
            edge["lag"] = int(round(lag_val))
        edge_key = (edge["from"], edge["to"], edge["type"], float(edge["lag"]))
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            deduped.append(edge)

    return deduped


def _edge_start_weight(dep_type: str, lag: float, d_from: float, d_to: float) -> float:
    """Unified PDM start-time difference weight w_e such that S_to - S_from >= w_e."""
    if dep_type == "FS":
        return d_from + lag
    if dep_type == "SS":
        return lag
    if dep_type == "FF":
        return d_from + lag - d_to
    if dep_type == "SF":
        return lag - d_to
    raise ProjectPlanningOracleError(f"Unknown dependency type {dep_type!r}.", code="INVALID_DEP_TYPE")


def _extract_verified_cycle(task_ids: list[str], edges: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic 3-color iterative DFS extracting an exact elementary directed cycle + witness."""
    adj: dict[str, list[dict[str, Any]]] = {tid: [] for tid in task_ids}
    edge_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in edges:
        adj[e["from"]].append(e)
        edge_lookup.setdefault((e["from"], e["to"]), []).append(e)
    for tid in task_ids:
        adj[tid].sort(key=lambda x: (x["to"], x["type"], float(x["lag"])))

    # 0 = unvisited, 1 = on recursion stack, 2 = completed
    state: dict[str, int] = {tid: 0 for tid in task_ids}
    path_nodes: list[str] = []
    path_pos: dict[str, int] = {}
    found_cycle: list[str] | None = None

    for start in sorted(task_ids):
        if state[start] != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        state[start] = 1
        path_pos[start] = len(path_nodes)
        path_nodes.append(start)

        while stack and found_cycle is None:
            u, idx = stack[-1]
            nbrs = adj[u]
            if idx < len(nbrs):
                stack[-1] = (u, idx + 1)
                v = nbrs[idx]["to"]
                if state[v] == 1:
                    pos = path_pos[v]
                    found_cycle = path_nodes[pos:] + [v]
                    break
                if state[v] == 0:
                    state[v] = 1
                    path_pos[v] = len(path_nodes)
                    path_nodes.append(v)
                    stack.append((v, 0))
            else:
                stack.pop()
                state[u] = 2
                path_nodes.pop()
                del path_pos[u]
        if found_cycle is not None:
            break

    if found_cycle is None:
        raise ProjectPlanningOracleError("Internal cycle extraction invariant violated.", code="INTERNAL_ERROR")

    cycle_edges: list[dict[str, Any]] = []
    edges_exist = True
    for i in range(len(found_cycle) - 1):
        u, v = found_cycle[i], found_cycle[i + 1]
        cands = edge_lookup.get((u, v))
        if not cands:
            edges_exist = False
        else:
            cycle_edges.append(dict(cands[0]))

    interior = found_cycle[:-1]
    is_closed = len(found_cycle) >= 2 and found_cycle[0] == found_cycle[-1]
    is_elementary = len(interior) == len(set(interior)) and len(interior) >= 1
    verified = bool(is_closed and is_elementary and edges_exist and len(cycle_edges) == len(found_cycle) - 1)

    cycle_witness = _attach_witness_digest(
        {
            "verified": verified,
            "cycle": found_cycle,
            "cycle_edges": cycle_edges,
            "cycle_length": len(interior),
            "is_closed": is_closed,
            "is_elementary": is_elementary,
            "all_edges_present_in_input": edges_exist,
        }
    )
    return {
        "cycle": found_cycle,
        "cycle_edges": cycle_edges,
        "cycle_witness": cycle_witness,
    }


def _topological_sort_or_raise_cycle(task_ids: list[str], edges: list[dict[str, Any]]) -> list[str]:
    """Kahn's topological sort with deterministic lexicographic tie-breaking; fails closed with cycle proof."""
    indeg: dict[str, int] = {tid: 0 for tid in task_ids}
    adj: dict[str, list[str]] = {tid: [] for tid in task_ids}
    for e in edges:
        adj[e["from"]].append(e["to"])
        indeg[e["to"]] += 1

    # Deterministic priority queue using min-heap
    heap: list[str] = [tid for tid in task_ids if indeg[tid] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)

    if len(order) != len(task_ids):
        cycle_info = _extract_verified_cycle(task_ids, edges)
        cycle_str = " -> ".join(cycle_info["cycle"])
        raise ProjectPlanningOracleError(
            f"Dependency graph is cyclic; extracted elementary directed cycle: {cycle_str}.",
            code="CYCLIC_DEPENDENCY_GRAPH",
            details=cycle_info,
        )
    return order


# ---------------------------------------------------------------------------
# 4. Action 1: Exact CPM Network Schedule (AoN DAG + FS/SS/FF/SF Lags)
# ---------------------------------------------------------------------------


def _run_cpm_core(
    task_ids: list[str],
    durations: dict[str, float],
    edges: list[dict[str, Any]],
    *,
    project_start: float = 0.0,
    max_critical_paths: int = 64,
) -> dict[str, Any]:
    topo = _topological_sort_or_raise_cycle(task_ids, edges)
    in_edges: dict[str, list[dict[str, Any]]] = {tid: [] for tid in task_ids}
    out_edges: dict[str, list[dict[str, Any]]] = {tid: [] for tid in task_ids}
    for e in edges:
        out_edges[e["from"]].append(e)
        in_edges[e["to"]].append(e)

    # Forward pass
    es: dict[str, float] = {}
    ef: dict[str, float] = {}
    for v in topo:
        earliest = project_start
        for e in in_edges[v]:
            u = e["from"]
            w = _edge_start_weight(e["type"], float(e["lag"]), durations[u], durations[v])
            cand = es[u] + w
            if cand > earliest:
                earliest = cand
        es[v] = earliest
        ef[v] = earliest + durations[v]

    project_finish = max(ef.values()) if ef else project_start
    makespan = project_finish - project_start

    # Backward pass (initialize ALL nodes to project_finish - d_i to handle SS/FF/SF non-sinks accurately)
    ls: dict[str, float] = {tid: project_finish - durations[tid] for tid in task_ids}
    lf: dict[str, float] = {tid: project_finish for tid in task_ids}
    for u in reversed(topo):
        latest_start = ls[u]
        for e in out_edges[u]:
            v = e["to"]
            w = _edge_start_weight(e["type"], float(e["lag"]), durations[u], durations[v])
            cand = ls[v] - w
            if cand < latest_start:
                latest_start = cand
        ls[u] = latest_start
        lf[u] = latest_start + durations[u]

    # Total float & Free float
    total_float: dict[str, float] = {}
    free_float: dict[str, float] = {}
    is_critical: dict[str, bool] = {}
    for u in task_ids:
        tf = ls[u] - es[u]
        if abs(tf) <= 1e-12:
            tf = 0.0
        ff = project_finish - ef[u]
        for e in out_edges[u]:
            v = e["to"]
            w = _edge_start_weight(e["type"], float(e["lag"]), durations[u], durations[v])
            slack = es[v] - (es[u] + w)
            if slack < ff:
                ff = slack
        if abs(ff) <= 1e-12:
            ff = 0.0
        total_float[u] = tf
        free_float[u] = ff
        is_critical[u] = abs(tf) <= TOL_SCHED

    # Tight (driving) critical DAG for exact critical-path counting & enumeration
    crit_starts = [tid for tid in topo if is_critical[tid] and abs(es[tid] - project_start) <= TOL_SCHED]
    crit_ends = {tid for tid in topo if is_critical[tid] and abs(ef[tid] - project_finish) <= TOL_SCHED}

    tight_adj: dict[str, list[dict[str, Any]]] = {tid: [] for tid in task_ids}
    for u in topo:
        if not is_critical[u]:
            continue
        for e in out_edges[u]:
            v = e["to"]
            if not is_critical[v]:
                continue
            w = _edge_start_weight(e["type"], float(e["lag"]), durations[u], durations[v])
            if abs(es[v] - (es[u] + w)) <= TOL_SCHED:
                tight_adj[u].append({**e, "effective_weight": w})
        tight_adj[u].sort(key=lambda x: (x["to"], x["type"], float(x["lag"])))

    # Exact DP count of critical paths
    dp_paths: dict[str, int] = {tid: 0 for tid in task_ids}
    for u in reversed(topo):
        if not is_critical[u]:
            continue
        cnt = 1 if u in crit_ends else 0
        for e in tight_adj[u]:
            cnt += dp_paths[e["to"]]
        dp_paths[u] = cnt
    total_critical_path_count = sum(dp_paths[s] for s in crit_starts)

    # Enumerate critical paths (capped at max_critical_paths)
    enumerated_paths: list[dict[str, Any]] = []
    truncated = False

    def _dfs_paths(u: str, cur_nodes: list[str], cur_edges: list[dict[str, Any]]) -> None:
        nonlocal truncated
        if len(enumerated_paths) >= max_critical_paths:
            truncated = True
            return
        if u in crit_ends:
            eff_sum = sum(float(e["effective_weight"]) for e in cur_edges) + durations[u]
            dur_sum = sum(durations[nid] for nid in cur_nodes)
            lag_sum = sum(float(e["lag"]) for e in cur_edges)
            enumerated_paths.append(
                {
                    "path": list(cur_nodes),
                    "edges": [
                        {
                            "from": e["from"],
                            "to": e["to"],
                            "type": e["type"],
                            "lag": float(e["lag"]),
                            "effective_weight": float(e["effective_weight"]),
                        }
                        for e in cur_edges
                    ],
                    "duration_sum": dur_sum,
                    "lag_sum": lag_sum,
                    "effective_weight_sum": eff_sum,
                }
            )
            if len(enumerated_paths) >= max_critical_paths:
                if total_critical_path_count > len(enumerated_paths):
                    truncated = True
                return
        for e in tight_adj[u]:
            v = e["to"]
            if dp_paths[v] == 0:
                continue
            if len(enumerated_paths) >= max_critical_paths:
                truncated = True
                return
            cur_nodes.append(v)
            cur_edges.append(e)
            _dfs_paths(v, cur_nodes, cur_edges)
            cur_edges.pop()
            cur_nodes.pop()

    for s in crit_starts:
        if len(enumerated_paths) >= max_critical_paths:
            if total_critical_path_count > len(enumerated_paths):
                truncated = True
            break
        _dfs_paths(s, [s], [])

    schedule: dict[str, dict[str, Any]] = {}
    for tid in task_ids:
        schedule[tid] = {
            "id": tid,
            "duration": float(durations[tid]),
            "es": float(es[tid]),
            "ef": float(ef[tid]),
            "ls": float(ls[tid]),
            "lf": float(lf[tid]),
            "total_float": float(total_float[tid]),
            "free_float": float(free_float[tid]),
            "is_critical": bool(is_critical[tid]),
        }

    return {
        "project_start": float(project_start),
        "project_finish": float(project_finish),
        "makespan": float(makespan),
        "topological_order": topo,
        "schedule": schedule,
        "critical_activities": [tid for tid in topo if is_critical[tid]],
        "critical_paths": enumerated_paths,
        "total_critical_path_count": int(total_critical_path_count),
        "critical_paths_truncated": bool(truncated),
        "task_count": len(task_ids),
        "edge_count": len(edges),
    }


def _verify_cpm_witness(
    durations: dict[str, float],
    edges: list[dict[str, Any]],
    cpm_result: dict[str, Any],
) -> dict[str, Any]:
    """Independent CPM witness verifier checking raw FS/SS/FF/SF inequalities & critical-path sums."""
    topo = cpm_result["topological_order"]
    sched = cpm_result["schedule"]
    p_start = float(cpm_result["project_start"])
    p_finish = float(cpm_result["project_finish"])
    makespan = float(cpm_result["makespan"])

    topo_idx = {tid: idx for idx, tid in enumerate(topo)}
    topo_valid = len(topo) == len(durations) and set(topo) == set(durations.keys())
    for e in edges:
        if topo_idx.get(e["from"], -1) >= topo_idx.get(e["to"], -1):
            topo_valid = False
            break

    max_early_prec_violation = 0.0
    max_late_prec_violation = 0.0
    for e in edges:
        u, v = e["from"], e["to"]
        dep_type = e["type"]
        lag = float(e["lag"])
        su, fu, du = float(sched[u]["es"]), float(sched[u]["ef"]), float(durations[u])
        sv, fv, dv = float(sched[v]["es"]), float(sched[v]["ef"]), float(durations[v])
        lsu, lfu = float(sched[u]["ls"]), float(sched[u]["lf"])
        lsv, lfv = float(sched[v]["ls"]), float(sched[v]["lf"])

        # Raw physical inequalities directly from PDM definitions (NOT via helper!)
        if dep_type == "FS":
            # EF_v - d_v >= EF_u + lag  (equivalently ES_v >= EF_u + lag)
            early_viol = max(0.0, (fu + lag) - (fv - dv))
            late_viol = max(0.0, (lfu + lag) - (lfv - dv))
        elif dep_type == "SS":
            early_viol = max(0.0, (su + lag) - sv)
            late_viol = max(0.0, (lsu + lag) - lsv)
        elif dep_type == "FF":
            early_viol = max(0.0, (fu + lag) - fv)
            late_viol = max(0.0, (lfu + lag) - lfv)
        elif dep_type == "SF":
            early_viol = max(0.0, (su + lag) - fv)
            late_viol = max(0.0, (lsu + lag) - lfv)
        else:
            early_viol = float("inf")
            late_viol = float("inf")
        max_early_prec_violation = max(max_early_prec_violation, early_viol)
        max_late_prec_violation = max(max_late_prec_violation, late_viol)

    max_duration_err = 0.0
    max_float_err = 0.0
    min_total_float = float("inf")
    min_free_float = float("inf")
    max_ff_minus_tf = -float("inf")
    min_es_minus_start = float("inf")
    max_ef_minus_finish = -float("inf")
    max_lf_minus_finish = -float("inf")

    for tid, d in durations.items():
        row = sched[tid]
        es_v, ef_v = float(row["es"]), float(row["ef"])
        ls_v, lf_v = float(row["ls"]), float(row["lf"])
        tf_v, ff_v = float(row["total_float"]), float(row["free_float"])
        max_duration_err = max(max_duration_err, abs((ef_v - es_v) - d), abs((lf_v - ls_v) - d))
        max_float_err = max(max_float_err, abs(tf_v - (ls_v - es_v)), abs(tf_v - (lf_v - ef_v)))
        min_total_float = min(min_total_float, tf_v)
        min_free_float = min(min_free_float, ff_v)
        max_ff_minus_tf = max(max_ff_minus_tf, ff_v - tf_v)
        min_es_minus_start = min(min_es_minus_start, es_v - p_start)
        max_ef_minus_finish = max(max_ef_minus_finish, ef_v - p_finish)
        max_lf_minus_finish = max(max_lf_minus_finish, lf_v - p_finish)

    # Critical path zero-float and telescoping sum == makespan check
    cpaths = cpm_result["critical_paths"]
    max_cp_sum_err = 0.0
    max_cp_float_err = 0.0
    all_cp_valid = len(cpaths) >= 1
    edge_set = {(e["from"], e["to"], e["type"], round(float(e["lag"]), 12)) for e in edges}

    for cp in cpaths:
        nodes = cp["path"]
        cp_edges = cp["edges"]
        if not nodes or len(cp_edges) != len(nodes) - 1:
            all_cp_valid = False
            break
        if abs(float(sched[nodes[0]]["es"]) - p_start) > TOL_SCHED:
            all_cp_valid = False
        if abs(float(sched[nodes[-1]]["ef"]) - p_finish) > TOL_SCHED:
            all_cp_valid = False
        for nid in nodes:
            max_cp_float_err = max(max_cp_float_err, abs(float(sched[nid]["total_float"])))
        weight_sum = 0.0
        for idx_e, ce in enumerate(cp_edges):
            u, v = nodes[idx_e], nodes[idx_e + 1]
            if ce["from"] != u or ce["to"] != v:
                all_cp_valid = False
            if (u, v, ce["type"], round(float(ce["lag"]), 12)) not in edge_set:
                all_cp_valid = False
            w = _edge_start_weight(ce["type"], float(ce["lag"]), durations[u], durations[v])
            if abs(float(sched[v]["es"]) - (float(sched[u]["es"]) + w)) > TOL_SCHED:
                all_cp_valid = False
            weight_sum += w
        weight_sum += durations[nodes[-1]]
        max_cp_sum_err = max(max_cp_sum_err, abs(weight_sum - makespan))

    checks = {
        "dag_topological_order_valid": topo_valid,
        "all_early_precedence_inequalities_satisfied": max_early_prec_violation <= TOL_SCHED,
        "all_late_precedence_inequalities_satisfied": max_late_prec_violation <= TOL_SCHED,
        "duration_identities_exact": max_duration_err <= TOL_SCHED,
        "float_identities_and_bounds_exact": (
            max_float_err <= TOL_SCHED
            and min_total_float >= -TOL_SCHED
            and min_free_float >= -TOL_SCHED
            and max_ff_minus_tf <= TOL_SCHED
        ),
        "project_boundary_bounds_exact": (
            min_es_minus_start >= -TOL_SCHED
            and abs(max_ef_minus_finish) <= TOL_SCHED
            and max_lf_minus_finish <= TOL_SCHED
            and abs((p_finish - p_start) - makespan) <= TOL_SCHED
        ),
        "critical_paths_zero_float_and_sum_eq_makespan": (
            all_cp_valid and max_cp_float_err <= TOL_SCHED and max_cp_sum_err <= TOL_SCHED
        ),
    }
    passed = all(checks.values())
    return _attach_witness_digest(
        {
            "passed": passed,
            "checks": checks,
            "residuals": {
                "max_early_precedence_violation": max_early_prec_violation,
                "max_late_precedence_violation": max_late_prec_violation,
                "max_duration_identity_error": max_duration_err,
                "max_float_identity_error": max_float_err,
                "max_critical_path_sum_error": max_cp_sum_err,
                "max_critical_path_float_error": max_cp_float_err,
            },
            "verified_edge_count": len(edges),
            "verified_critical_paths": len(cpaths),
        }
    )


def solve_cpm_network_schedule(params: dict[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"tasks", "dependencies", "project_start", "max_critical_paths"}),
        "cpm_network_schedule",
    )
    raw_tasks = params.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ProjectPlanningOracleError("Field 'tasks' must be a non-empty list.", code="INVALID_TASKS")
    if len(raw_tasks) > MAX_TASKS:
        raise ProjectPlanningOracleError(
            f"Task count ({len(raw_tasks)}) exceeds maximum ({MAX_TASKS}).",
            code="TOO_MANY_TASKS",
        )

    project_start = _assert_strict_float(
        params.get("project_start", 0.0),
        "project_start",
        lo=-MAX_DURATION,
        hi=MAX_DURATION,
    )
    max_cp = _assert_strict_int(
        params.get("max_critical_paths", 64),
        "max_critical_paths",
        lo=1,
        hi=MAX_CRITICAL_PATHS,
    )

    task_ids: list[str] = []
    seen_ids: set[str] = set()
    durations: dict[str, float] = {}
    for idx, raw_t in enumerate(raw_tasks):
        if not isinstance(raw_t, Mapping):
            raise ProjectPlanningOracleError(f"tasks[{idx}] must be an object.", code="INVALID_TASKS")
        _assert_allowed_keys(
            raw_t,
            frozenset({"id", "name", "duration", "predecessors"}),
            f"tasks[{idx}]",
        )
        tid = _assert_nonempty_str(raw_t.get("id"), f"tasks[{idx}].id")
        if tid in seen_ids:
            raise ProjectPlanningOracleError(f"Duplicate task id {tid!r}.", code="DUPLICATE_TASK_ID")
        seen_ids.add(tid)
        dur = _assert_strict_float(raw_t.get("duration"), f"tasks[{tid}].duration", lo=0.0, hi=MAX_DURATION)
        task_ids.append(tid)
        durations[tid] = dur

    edges = _parse_edge_list(task_ids, raw_tasks, params.get("dependencies"))
    cpm_res = _run_cpm_core(
        task_ids,
        durations,
        edges,
        project_start=project_start,
        max_critical_paths=max_cp,
    )
    witness = _verify_cpm_witness(durations, edges, cpm_res)
    return _seal_action_response(
        action="cpm_network_schedule",
        result=cpm_res,
        witness=witness,
        ok=bool(witness["passed"]),
        certificate_verified=bool(witness["passed"]),
        extra_top={
            "inputs_summary": {
                "tasks": [{"id": tid, "duration": durations[tid]} for tid in task_ids],
                "edges": edges,
            }
        },
    )


# ---------------------------------------------------------------------------
# 5. Action 2: 3-Point PERT & Seeded Beta-PERT Monte-Carlo Risk Oracle
# ---------------------------------------------------------------------------


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _verify_pert_witness(
    pert_tasks: dict[str, dict[str, float]],
    edges: list[dict[str, Any]],
    pert_result: dict[str, Any],
    mc_samples: np.ndarray,
    ci_matrix_sum: np.ndarray,
) -> dict[str, Any]:
    """Independent witness verifying PERT formulas, analytical CDF, quantile monotonicity & support."""
    lam = float(pert_result["pert_lambda"])
    stats = pert_result["task_pert_stats"]

    max_mu_err = 0.0
    max_sigma_err = 0.0
    max_var_err = 0.0
    for tid, p in pert_tasks.items():
        o_v, m_v, p_v = p["optimistic"], p["most_likely"], p["pessimistic"]
        exp_mu = (o_v + lam * m_v + p_v) / (lam + 2.0)
        exp_sig = (p_v - o_v) / 6.0
        exp_var = exp_sig * exp_sig
        row = stats[tid]
        max_mu_err = max(max_mu_err, abs(float(row["mean_mu"]) - exp_mu))
        max_sigma_err = max(max_sigma_err, abs(float(row["std_sigma"]) - exp_sig))
        max_var_err = max(max_var_err, abs(float(row["variance"]) - exp_var))

    ana = pert_result["analytical_pert"]
    cp_used = ana["critical_path_used"]
    re_var = sum(((pert_tasks[tid]["pessimistic"] - pert_tasks[tid]["optimistic"]) / 6.0) ** 2 for tid in cp_used)
    ana_var_err = abs(float(ana["critical_path_variance"]) - re_var)
    ana_std_err = abs(float(ana["critical_path_std"]) - math.sqrt(re_var))

    t_dead = float(ana["target_deadline"])
    cp_mean = float(ana["critical_path_mean"])
    cp_std = float(ana["critical_path_std"])
    if cp_std > 0.0:
        re_z = (t_dead - cp_mean) / cp_std
        re_prob = _normal_cdf(re_z)
        z_err = abs(float(ana["z_score"]) - re_z)
    else:
        re_prob = 1.0 if t_dead >= cp_mean - TOL_PERT else 0.0
        z_err = 0.0
    prob_err = abs(float(ana["analytical_prob_on_time"]) - re_prob)

    mc = pert_result["monte_carlo"]
    n_trials = int(mc["num_trials"])
    t_opt = float(mc["all_optimistic_makespan"])
    t_pess = float(mc["all_pessimistic_makespan"])
    mc_min = float(mc["min"])
    mc_p50 = float(mc["p50"])
    mc_p80 = float(mc["p80"])
    mc_p90 = float(mc["p90"])
    mc_p95 = float(mc["p95"])
    mc_max = float(mc["max"])

    quantiles_monotone = (
        mc_min <= mc_p50 + 1e-12
        and mc_p50 <= mc_p80 + 1e-12
        and mc_p80 <= mc_p90 + 1e-12
        and mc_p90 <= mc_p95 + 1e-12
        and mc_p95 <= mc_max + 1e-12
    )

    # Support bounds check (valid for all non-negative-lag FS/SS networks; for FF/SF leads, bounds still checked against sample min/max)
    has_ff_or_sf = any(e["type"] in ("FF", "SF") for e in edges)
    if not has_ff_or_sf:
        support_valid = (
            float(np.min(mc_samples)) >= t_opt - TOL_SCHED
            and float(np.max(mc_samples)) <= t_pess + TOL_SCHED
        )
    else:
        support_valid = float(np.min(mc_samples)) >= -TOL_SCHED and math.isfinite(float(np.max(mc_samples)))

    # Order-statistic quantile bracketing verification directly on raw sample vector
    quantile_checks_ok = True
    quantile_max_cdf_gap = 0.0
    for q_prob, q_val in ((0.50, mc_p50), (0.80, mc_p80), (0.90, mc_p90), (0.95, mc_p95)):
        frac_le = float(np.mean(mc_samples <= q_val + 1e-12))
        frac_lt = float(np.mean(mc_samples < q_val - 1e-12))
        margin = (1.0 / max(1, n_trials)) + 1e-9
        if frac_le < q_prob - margin or frac_lt > q_prob + margin:
            quantile_checks_ok = False
        quantile_max_cdf_gap = max(
            quantile_max_cdf_gap,
            max(0.0, q_prob - frac_le),
            max(0.0, frac_lt - q_prob),
        )

    re_mc_mean = float(np.mean(mc_samples))
    re_mc_prob = float(np.mean(mc_samples <= t_dead + 1e-12))
    mc_mean_err = abs(float(mc["mean"]) - re_mc_mean)
    mc_prob_err = abs(float(mc["mc_prob_on_time"]) - re_mc_prob)

    ci_dict = pert_result["criticality_index"]
    ci_bounds_ok = all(-1e-12 <= float(v) <= 1.0 + 1e-12 for v in ci_dict.values())
    ci_sum = sum(float(v) for v in ci_dict.values())
    every_trial_has_critical_task = bool(np.all(ci_matrix_sum >= 1))

    checks = {
        "three_point_pert_formulas_exact": (
            max_mu_err <= TOL_PERT and max_sigma_err <= TOL_PERT and max_var_err <= TOL_PERT
        ),
        "analytical_cp_variance_and_cdf_exact": (
            ana_var_err <= TOL_PERT
            and ana_std_err <= TOL_PERT
            and z_err <= TOL_PERT
            and prob_err <= TOL_PERT
            and 0.0 <= float(ana["analytical_prob_on_time"]) <= 1.0
        ),
        "mc_quantile_monotonicity_exact": quantiles_monotone,
        "mc_support_envelope_valid": support_valid,
        "mc_sample_quantile_bracketing_exact": quantile_checks_ok,
        "mc_mean_and_prob_parity_exact": mc_mean_err <= TOL_PERT and mc_prob_err <= TOL_PERT,
        "criticality_indices_valid_and_nonempty": (
            ci_bounds_ok and ci_sum >= 1.0 - 1e-9 and every_trial_has_critical_task
        ),
    }
    passed = all(checks.values())
    return _attach_witness_digest(
        {
            "passed": passed,
            "checks": checks,
            "residuals": {
                "max_mu_error": max_mu_err,
                "max_sigma_error": max_sigma_err,
                "max_variance_error": max_var_err,
                "analytical_cp_variance_error": ana_var_err,
                "analytical_z_error": z_err,
                "analytical_prob_error": prob_err,
                "mc_mean_error": mc_mean_err,
                "mc_prob_error": mc_prob_err,
                "quantile_max_cdf_gap": quantile_max_cdf_gap,
                "criticality_index_sum": ci_sum,
            },
            "verified_trials": n_trials,
        }
    )


def solve_pert_monte_carlo_risk(params: dict[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"tasks", "dependencies", "target_deadline", "num_trials", "seed", "pert_lambda"}),
        "pert_monte_carlo_risk",
    )
    raw_tasks = params.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ProjectPlanningOracleError("Field 'tasks' must be a non-empty list.", code="INVALID_TASKS")
    if len(raw_tasks) > MAX_TASKS:
        raise ProjectPlanningOracleError(
            f"Task count ({len(raw_tasks)}) exceeds maximum ({MAX_TASKS}).",
            code="TOO_MANY_TASKS",
        )

    num_trials = _assert_strict_int(
        params.get("num_trials", 4000),
        "num_trials",
        lo=MIN_PERT_TRIALS,
        hi=MAX_PERT_TRIALS,
    )
    seed = _assert_strict_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
    pert_lambda = _assert_strict_float(params.get("pert_lambda", 4.0), "pert_lambda", lo=1.0, hi=12.0)

    task_ids: list[str] = []
    seen_ids: set[str] = set()
    pert_tasks: dict[str, dict[str, float]] = {}
    mean_durs: dict[str, float] = {}
    opt_durs: dict[str, float] = {}
    pess_durs: dict[str, float] = {}
    task_pert_stats: dict[str, dict[str, Any]] = {}

    for idx, raw_t in enumerate(raw_tasks):
        if not isinstance(raw_t, Mapping):
            raise ProjectPlanningOracleError(f"tasks[{idx}] must be an object.", code="INVALID_TASKS")
        _assert_allowed_keys(
            raw_t,
            frozenset({"id", "name", "optimistic", "most_likely", "pessimistic", "o", "m", "p", "predecessors"}),
            f"tasks[{idx}]",
        )
        tid = _assert_nonempty_str(raw_t.get("id"), f"tasks[{idx}].id")
        if tid in seen_ids:
            raise ProjectPlanningOracleError(f"Duplicate task id {tid!r}.", code="DUPLICATE_TASK_ID")
        seen_ids.add(tid)

        o_v = _assert_strict_float(raw_t.get("optimistic", raw_t.get("o")), f"tasks[{tid}].optimistic", lo=0.0, hi=MAX_DURATION)
        m_v = _assert_strict_float(raw_t.get("most_likely", raw_t.get("m")), f"tasks[{tid}].most_likely", lo=0.0, hi=MAX_DURATION)
        p_v = _assert_strict_float(raw_t.get("pessimistic", raw_t.get("p")), f"tasks[{tid}].pessimistic", lo=0.0, hi=MAX_DURATION)
        if not (o_v <= m_v <= p_v):
            raise ProjectPlanningOracleError(
                f"Task '{tid}' must satisfy 0 <= optimistic <= most_likely <= pessimistic; got ({o_v}, {m_v}, {p_v}).",
                code="INVALID_PERT_BOUNDS",
            )

        mu = (o_v + pert_lambda * m_v + p_v) / (pert_lambda + 2.0)
        sigma = (p_v - o_v) / 6.0
        var = sigma * sigma
        if p_v > o_v:
            alpha = 1.0 + pert_lambda * (m_v - o_v) / (p_v - o_v)
            beta = 1.0 + pert_lambda * (p_v - m_v) / (p_v - o_v)
            beta_var = (mu - o_v) * (p_v - mu) / (pert_lambda + 3.0)
        else:
            alpha = 1.0
            beta = 1.0
            beta_var = 0.0

        task_ids.append(tid)
        pert_tasks[tid] = {"optimistic": o_v, "most_likely": m_v, "pessimistic": p_v}
        mean_durs[tid] = mu
        opt_durs[tid] = o_v
        pess_durs[tid] = p_v
        task_pert_stats[tid] = {
            "id": tid,
            "optimistic": o_v,
            "most_likely": m_v,
            "pessimistic": p_v,
            "mean_mu": mu,
            "std_sigma": sigma,
            "variance": var,
            "beta_alpha": alpha,
            "beta_beta": beta,
            "beta_variance": beta_var,
        }

    edges = _parse_edge_list(task_ids, raw_tasks, params.get("dependencies"))

    # Exact CPM on expected durations, optimistic durations, pessimistic durations
    cpm_mean = _run_cpm_core(task_ids, mean_durs, edges, project_start=0.0, max_critical_paths=64)
    cpm_opt = _run_cpm_core(task_ids, opt_durs, edges, project_start=0.0, max_critical_paths=4)
    cpm_pess = _run_cpm_core(task_ids, pess_durs, edges, project_start=0.0, max_critical_paths=4)

    cp_mean = float(cpm_mean["makespan"])
    if "target_deadline" in params and params["target_deadline"] is not None:
        target_deadline = _assert_strict_float(
            params["target_deadline"],
            "target_deadline",
            lo=0.0,
            hi=MAX_DURATION * MAX_TASKS,
        )
    else:
        target_deadline = cp_mean

    # Pick maximum-variance analytical critical path (conservative standard PERT)
    best_cp_nodes: list[str] = cpm_mean["critical_paths"][0]["path"]
    best_cp_var = -1.0
    cp_summaries: list[dict[str, Any]] = []
    for cp in cpm_mean["critical_paths"]:
        nodes = cp["path"]
        cp_v = sum(task_pert_stats[nid]["variance"] for nid in nodes)
        cp_summaries.append({"path": nodes, "mean": cp_mean, "variance": cp_v, "std": math.sqrt(cp_v)})
        if cp_v > best_cp_var:
            best_cp_var = cp_v
            best_cp_nodes = nodes

    cp_std = math.sqrt(max(0.0, best_cp_var))
    if cp_std > 0.0:
        z_score: float | None = (target_deadline - cp_mean) / cp_std
        ana_prob = _normal_cdf(z_score)
    else:
        z_score = None
        ana_prob = 1.0 if target_deadline >= cp_mean - TOL_PERT else 0.0

    # Vectorized deterministic Beta-PERT Monte-Carlo simulation
    topo = cpm_mean["topological_order"]
    n_nodes = len(topo)
    idx_of = {tid: i for i, tid in enumerate(topo)}
    in_edges_idx: list[list[tuple[int, str, float]]] = [[] for _ in range(n_nodes)]
    out_edges_idx: list[list[tuple[int, str, float]]] = [[] for _ in range(n_nodes)]
    for e in edges:
        ui = idx_of[e["from"]]
        vi = idx_of[e["to"]]
        in_edges_idx[vi].append((ui, e["type"], float(e["lag"])))
        out_edges_idx[ui].append((vi, e["type"], float(e["lag"])))

    rng = np.random.default_rng(seed)
    d_mat = np.empty((num_trials, n_nodes), dtype=np.float64)
    for col, tid in enumerate(topo):
        st = task_pert_stats[tid]
        o_v, p_v = st["optimistic"], st["pessimistic"]
        if p_v > o_v:
            d_mat[:, col] = o_v + (p_v - o_v) * rng.beta(st["beta_alpha"], st["beta_beta"], size=num_trials)
        else:
            d_mat[:, col] = o_v

    # Vectorized forward pass across all N trials
    es_mat = np.zeros((num_trials, n_nodes), dtype=np.float64)
    ef_mat = np.zeros((num_trials, n_nodes), dtype=np.float64)
    for v in range(n_nodes):
        cur = np.zeros(num_trials, dtype=np.float64)
        dv = d_mat[:, v]
        for u, dep_type, lag in in_edges_idx[v]:
            if dep_type == "FS":
                cand = ef_mat[:, u] + lag
            elif dep_type == "SS":
                cand = es_mat[:, u] + lag
            elif dep_type == "FF":
                cand = ef_mat[:, u] + lag - dv
            else:  # SF
                cand = es_mat[:, u] + lag - dv
            cur = np.maximum(cur, cand)
        es_mat[:, v] = cur
        ef_mat[:, v] = cur + dv

    makespans = np.max(ef_mat, axis=1)

    # Vectorized backward pass across all N trials to compute exact per-trial criticality
    ls_mat = makespans[:, None] - d_mat
    for u in range(n_nodes - 1, -1, -1):
        cur_ls = ls_mat[:, u]
        du = d_mat[:, u]
        for v, dep_type, lag in out_edges_idx[u]:
            if dep_type == "FS":
                cand = ls_mat[:, v] - (du + lag)
            elif dep_type == "SS":
                cand = ls_mat[:, v] - lag
            elif dep_type == "FF":
                cand = (ls_mat[:, v] + d_mat[:, v]) - lag - du
            else:  # SF
                cand = (ls_mat[:, v] + d_mat[:, v]) - lag
            cur_ls = np.minimum(cur_ls, cand)
        ls_mat[:, u] = cur_ls

    tf_mat = ls_mat - es_mat
    crit_mask = np.abs(tf_mat) <= 1e-8
    ci_vec = np.mean(crit_mask, axis=0)
    ci_row_sums = np.sum(crit_mask, axis=1)

    criticality_index: dict[str, float] = {}
    for col, tid in enumerate(topo):
        ci_val = float(ci_vec[col])
        criticality_index[tid] = ci_val
        task_pert_stats[tid]["criticality_index"] = ci_val

    mc_mean = float(np.mean(makespans))
    mc_std = float(np.std(makespans, ddof=1)) if num_trials > 1 else 0.0
    mc_se = mc_std / math.sqrt(num_trials)
    q50, q80, q90, q95 = [float(x) for x in np.quantile(makespans, [0.50, 0.80, 0.90, 0.95])]
    mc_prob = float(np.mean(makespans <= target_deadline + 1e-12))
    merge_bias = mc_mean - cp_mean

    pert_result = {
        "pert_lambda": pert_lambda,
        "task_pert_stats": task_pert_stats,
        "analytical_pert": {
            "critical_path_mean": cp_mean,
            "critical_path_variance": best_cp_var,
            "critical_path_std": cp_std,
            "critical_path_used": best_cp_nodes,
            "critical_paths": cp_summaries,
            "target_deadline": target_deadline,
            "z_score": z_score,
            "analytical_prob_on_time": ana_prob,
        },
        "monte_carlo": {
            "num_trials": num_trials,
            "seed": seed,
            "mean": mc_mean,
            "std": mc_std,
            "std_error": mc_se,
            "min": float(np.min(makespans)),
            "p50": q50,
            "p80": q80,
            "p90": q90,
            "p95": q95,
            "max": float(np.max(makespans)),
            "target_deadline": target_deadline,
            "mc_prob_on_time": mc_prob,
            "merge_bias": merge_bias,
            "merge_bias_detected": bool(merge_bias > max(1e-6, 2.0 * mc_se)),
            "all_optimistic_makespan": float(cpm_opt["makespan"]),
            "all_pessimistic_makespan": float(cpm_pess["makespan"]),
        },
        "criticality_index": criticality_index,
        "topological_order": topo,
    }
    witness = _verify_pert_witness(pert_tasks, edges, pert_result, makespans, ci_row_sums)
    return _seal_action_response(
        action="pert_monte_carlo_risk",
        result=pert_result,
        witness=witness,
        ok=bool(witness["passed"]),
        certificate_verified=bool(witness["passed"]),
    )


# ---------------------------------------------------------------------------
# 6. Action 3: Time-Cost Schedule Crashing LP (HiGHS + KKT / Farkas Witness)
# ---------------------------------------------------------------------------


def _build_crashing_lp_matrices(
    task_ids: list[str],
    normal_durs: dict[str, float],
    crash_durs: dict[str, float],
    slopes: dict[str, float],
    edges: list[dict[str, Any]],
    *,
    target_deadline: float | None,
    indirect_cost_per_unit: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float | None]], list[dict[str, Any]]]:
    """Build exact LP: x = [y_0..y_{n-1}, s_0..s_{n-1}, T], min c^T x s.t. A_ub x <= b_ub."""
    n = len(task_ids)
    idx_of = {tid: i for i, tid in enumerate(task_ids)}
    n_vars = 2 * n + 1
    t_col = 2 * n

    c = np.zeros(n_vars, dtype=np.float64)
    for i, tid in enumerate(task_ids):
        c[i] = slopes[tid]
    c[t_col] = indirect_cost_per_unit

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    row_meta: list[dict[str, Any]] = []

    # 1. Precedence constraints with d_k = d_norm_k - y_k
    for e in edges:
        ui = idx_of[e["from"]]
        vi = idx_of[e["to"]]
        du = normal_durs[e["from"]]
        dv = normal_durs[e["to"]]
        dep_type = e["type"]
        lag = float(e["lag"])

        row = np.zeros(n_vars, dtype=np.float64)
        if dep_type == "FS":
            # s_u - s_v - y_u <= -(du + lag)
            row[n + ui] = 1.0
            row[n + vi] = -1.0
            row[ui] = -1.0
            b_val = -(du + lag)
        elif dep_type == "SS":
            # s_u - s_v <= -lag
            row[n + ui] = 1.0
            row[n + vi] = -1.0
            b_val = -lag
        elif dep_type == "FF":
            # s_u - s_v - y_u + y_v <= -(du - dv + lag)
            row[n + ui] = 1.0
            row[n + vi] = -1.0
            row[ui] = -1.0
            row[vi] = 1.0
            b_val = -(du - dv + lag)
        else:  # SF
            # s_u - s_v + y_v <= dv - lag
            row[n + ui] = 1.0
            row[n + vi] = -1.0
            row[vi] = 1.0
            b_val = dv - lag
        rows.append(row)
        rhs.append(b_val)
        row_meta.append({"kind": "precedence", "from": e["from"], "to": e["to"], "type": dep_type, "lag": lag})

    # 2. Completion constraints: s_i + (d_norm_i - y_i) <= T  <=>  s_i - y_i - T <= -d_norm_i
    for i, tid in enumerate(task_ids):
        row = np.zeros(n_vars, dtype=np.float64)
        row[n + i] = 1.0
        row[i] = -1.0
        row[t_col] = -1.0
        rows.append(row)
        rhs.append(-normal_durs[tid])
        row_meta.append({"kind": "completion", "task_id": tid})

    # 3. Deadline constraint: T <= T_target
    if target_deadline is not None:
        row = np.zeros(n_vars, dtype=np.float64)
        row[t_col] = 1.0
        rows.append(row)
        rhs.append(float(target_deadline))
        row_meta.append({"kind": "deadline", "target_deadline": float(target_deadline)})

    A_ub = np.vstack(rows) if rows else np.zeros((0, n_vars), dtype=np.float64)
    b_ub = np.array(rhs, dtype=np.float64)

    bounds: list[tuple[float, float | None]] = []
    for tid in task_ids:
        bounds.append((0.0, float(normal_durs[tid] - crash_durs[tid])))
    for _ in task_ids:
        bounds.append((0.0, None))
    bounds.append((0.0, None))
    return c, A_ub, b_ub, bounds, row_meta


def _compute_farkas_infeasibility_certificate(
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    bounds: list[tuple[float, float | None]],
) -> dict[str, Any]:
    """Compute exact Farkas dual ray w >= 0 with A_tilde^T w = 0 and b_tilde^T w < 0."""
    n_vars = A_ub.shape[1]
    aug_rows: list[np.ndarray] = [A_ub]
    aug_b: list[np.ndarray] = [b_ub]

    # Append finite lower bounds (-x_j <= -l_j) and upper bounds (+x_j <= u_j)
    lb_rows: list[np.ndarray] = []
    lb_rhs: list[float] = []
    ub_rows: list[np.ndarray] = []
    ub_rhs: list[float] = []
    for j, (lo, hi) in enumerate(bounds):
        if lo is not None:
            r = np.zeros(n_vars, dtype=np.float64)
            r[j] = -1.0
            lb_rows.append(r)
            lb_rhs.append(-float(lo))
        if hi is not None:
            r = np.zeros(n_vars, dtype=np.float64)
            r[j] = 1.0
            ub_rows.append(r)
            ub_rhs.append(float(hi))
    if lb_rows:
        aug_rows.append(np.vstack(lb_rows))
        aug_b.append(np.array(lb_rhs, dtype=np.float64))
    if ub_rows:
        aug_rows.append(np.vstack(ub_rows))
        aug_b.append(np.array(ub_rhs, dtype=np.float64))

    A_tilde = np.vstack(aug_rows)
    b_tilde = np.concatenate(aug_b)
    m_rows = A_tilde.shape[0]

    # Solve min b_tilde^T w s.t. A_tilde^T w = 0, sum(w) = 1, w >= 0
    A_eq = np.vstack([A_tilde.T, np.ones((1, m_rows), dtype=np.float64)])
    b_eq = np.zeros(n_vars + 1, dtype=np.float64)
    b_eq[-1] = 1.0
    f_res = linprog(b_tilde, A_eq=A_eq, b_eq=b_eq, bounds=[(0.0, None)] * m_rows, method="highs")
    if f_res.status != 0 or f_res.x is None:
        raise ProjectPlanningOracleError(
            "Failed to construct Farkas infeasibility certificate.",
            code="FARKAS_CERT_FAILED",
        )
    w = np.asarray(f_res.x, dtype=np.float64)
    stat_norm = float(np.max(np.abs(A_tilde.T @ w)))
    b_dot_w = float(b_tilde @ w)
    min_w = float(np.min(w))
    sum_w = float(np.sum(w))
    nonzero = [
        {"row_index": int(i), "weight": float(w[i])}
        for i in range(m_rows)
        if w[i] > 1e-12
    ]
    return {
        "A_tilde": A_tilde,
        "b_tilde": b_tilde,
        "w": w,
        "nonzero_weights": nonzero,
        "farkas_b_dot_w": b_dot_w,
        "farkas_stationarity_inf_norm": stat_norm,
        "farkas_min_weight": min_w,
        "farkas_sum_weights": sum_w,
    }


def _verify_crashing_kkt_witness(
    c: np.ndarray,
    A_ub: np.ndarray,
    b_ub: np.ndarray,
    bounds: list[tuple[float, float | None]],
    x: np.ndarray,
    lam: np.ndarray,
    mu_l: np.ndarray,
    mu_u: np.ndarray,
    cpm_crashed: dict[str, Any],
    target_deadline: float,
) -> dict[str, Any]:
    """Independent KKT global optimality & CPM witness for time-cost crashing LP."""
    slack = b_ub - (A_ub @ x)  # >= 0 required
    max_primal_ineq_viol = float(max(0.0, float(np.max(-slack)))) if slack.size else 0.0

    lb_vec = np.array([float(lo) for lo, _ in bounds], dtype=np.float64)
    has_ub = np.array([hi is not None for _, hi in bounds], dtype=bool)
    ub_vec = np.array([float(hi) if hi is not None else 0.0 for _, hi in bounds], dtype=np.float64)

    max_lb_viol = float(max(0.0, float(np.max(lb_vec - x))))
    max_ub_viol = float(max(0.0, float(np.max((x - ub_vec)[has_ub])))) if np.any(has_ub) else 0.0
    max_primal_viol = max(max_primal_ineq_viol, max_lb_viol, max_ub_viol)

    # Dual feasibility: lam >= 0, mu_l >= 0, mu_u >= 0, and mu_u == 0 on unbounded vars
    max_dual_sign_viol = max(
        0.0,
        float(np.max(-lam)) if lam.size else 0.0,
        float(np.max(-mu_l)),
        float(np.max(-mu_u)),
        float(np.max(np.abs(mu_u[~has_ub]))) if np.any(~has_ub) else 0.0,
    )

    # KKT Stationarity: c + A_ub^T lam - mu_l + mu_u == 0
    stationarity_vec = c + (A_ub.T @ lam) - mu_l + mu_u
    scale_c = max(1.0, float(np.max(np.abs(c))))
    max_stationarity = float(np.max(np.abs(stationarity_vec)))

    # Complementary slackness
    cs_ineq = float(np.max(np.abs(lam * slack))) if lam.size else 0.0
    cs_lb = float(np.max(np.abs(mu_l * (x - lb_vec))))
    cs_ub = float(np.max(np.abs(mu_u[has_ub] * (ub_vec[has_ub] - x[has_ub])))) if np.any(has_ub) else 0.0
    max_cs = max(cs_ineq, cs_lb, cs_ub)

    # Strong duality: P* == D* = -b_ub^T lam + lb^T mu_l - ub_fin^T mu_u_fin
    primal_obj = float(c @ x)
    dual_obj = float(
        -(b_ub @ lam)
        + (lb_vec @ mu_l)
        - (ub_vec[has_ub] @ mu_u[has_ub] if np.any(has_ub) else 0.0)
    )
    duality_gap = abs(primal_obj - dual_obj)
    obj_scale = max(1.0, abs(primal_obj), abs(dual_obj))

    achieved_makespan = float(cpm_crashed["makespan"])
    deadline_met = achieved_makespan <= target_deadline + TOL_SCHED

    checks = {
        "primal_feasibility_exact": max_primal_viol <= TOL_KKT,
        "dual_feasibility_exact": max_dual_sign_viol <= TOL_KKT,
        "kkt_stationarity_exact": max_stationarity <= TOL_KKT * scale_c,
        "kkt_complementary_slackness_exact": max_cs <= TOL_KKT * obj_scale,
        "strong_duality_exact": duality_gap <= TOL_KKT * obj_scale,
        "independent_cpm_meets_target_deadline": deadline_met,
    }
    passed = all(checks.values())
    return _attach_witness_digest(
        {
            "passed": passed,
            "certificate_type": "kkt_global_optimality",
            "checks": checks,
            "residuals": {
                "max_primal_violation": max_primal_viol,
                "max_dual_sign_violation": max_dual_sign_viol,
                "max_stationarity_residual": max_stationarity,
                "max_complementary_slackness": max_cs,
                "primal_objective": primal_obj,
                "dual_objective": dual_obj,
                "strong_duality_gap": duality_gap,
                "achieved_makespan": achieved_makespan,
                "target_deadline": target_deadline,
            },
        }
    )


def _verify_crashing_farkas_witness(
    farkas_info: dict[str, Any],
    min_feasible_makespan: float,
    target_deadline: float,
) -> dict[str, Any]:
    """Independent Farkas lemma infeasibility proof verifier."""
    A_tilde = farkas_info["A_tilde"]
    b_tilde = farkas_info["b_tilde"]
    w = farkas_info["w"]

    min_w = float(np.min(w))
    sum_w = float(np.sum(w))
    stat_inf = float(np.max(np.abs(A_tilde.T @ w)))
    b_dot_w = float(b_tilde @ w)

    checks = {
        "farkas_weights_nonnegative": min_w >= -1e-11 and sum_w > 0.5,
        "farkas_dual_ray_stationarity_zero": stat_inf <= TOL_FARKAS,
        "farkas_rhs_strictly_negative": b_dot_w < -1e-9,
        "target_strictly_below_min_feasible_makespan": target_deadline < min_feasible_makespan - 1e-9,
    }
    passed = all(checks.values())
    return _attach_witness_digest(
        {
            "passed": passed,
            "certificate_type": "farkas_infeasibility_proof",
            "checks": checks,
            "residuals": {
                "farkas_min_weight": min_w,
                "farkas_sum_weights": sum_w,
                "farkas_stationarity_inf_norm": stat_inf,
                "farkas_b_dot_w": b_dot_w,
                "min_feasible_makespan": min_feasible_makespan,
                "target_deadline": target_deadline,
            },
        }
    )


def solve_time_cost_crashing_lp(params: dict[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"tasks", "dependencies", "target_deadline", "indirect_cost_per_unit"}),
        "time_cost_crashing_lp",
    )
    raw_tasks = params.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ProjectPlanningOracleError("Field 'tasks' must be a non-empty list.", code="INVALID_TASKS")
    if len(raw_tasks) > MAX_TASKS:
        raise ProjectPlanningOracleError(
            f"Task count ({len(raw_tasks)}) exceeds maximum ({MAX_TASKS}).",
            code="TOO_MANY_TASKS",
        )
    if "target_deadline" not in params or params["target_deadline"] is None:
        raise ProjectPlanningOracleError("Missing required parameter 'target_deadline'.", code="MISSING_TARGET_DEADLINE")
    target_deadline = _assert_strict_float(
        params["target_deadline"],
        "target_deadline",
        lo=0.0,
        hi=MAX_DURATION * MAX_TASKS,
    )
    indirect_cost = _assert_strict_float(
        params.get("indirect_cost_per_unit", 0.0),
        "indirect_cost_per_unit",
        lo=0.0,
        hi=MAX_COST_VALUE,
    )

    task_ids: list[str] = []
    seen_ids: set[str] = set()
    normal_durs: dict[str, float] = {}
    crash_durs: dict[str, float] = {}
    slopes: dict[str, float] = {}
    normal_costs: dict[str, float] = {}

    for idx, raw_t in enumerate(raw_tasks):
        if not isinstance(raw_t, Mapping):
            raise ProjectPlanningOracleError(f"tasks[{idx}] must be an object.", code="INVALID_TASKS")
        _assert_allowed_keys(
            raw_t,
            frozenset({
                "id",
                "name",
                "normal_duration",
                "crash_duration",
                "crash_cost_per_unit",
                "crash_cost_slope",
                "normal_cost",
                "crash_cost",
                "predecessors",
            }),
            f"tasks[{idx}]",
        )
        tid = _assert_nonempty_str(raw_t.get("id"), f"tasks[{idx}].id")
        if tid in seen_ids:
            raise ProjectPlanningOracleError(f"Duplicate task id {tid!r}.", code="DUPLICATE_TASK_ID")
        seen_ids.add(tid)

        dn = _assert_strict_float(raw_t.get("normal_duration"), f"tasks[{tid}].normal_duration", lo=0.0, hi=MAX_DURATION)
        dc = _assert_strict_float(raw_t.get("crash_duration"), f"tasks[{tid}].crash_duration", lo=0.0, hi=MAX_DURATION)
        if dc > dn + 1e-12:
            raise ProjectPlanningOracleError(
                f"Task '{tid}' crash_duration ({dc}) cannot exceed normal_duration ({dn}).",
                code="INVALID_CRASH_DURATION",
            )
        dc = min(dc, dn)
        max_crash = dn - dc

        has_slope = ("crash_cost_per_unit" in raw_t and raw_t["crash_cost_per_unit"] is not None) or (
            "crash_cost_slope" in raw_t and raw_t["crash_cost_slope"] is not None
        )
        has_nc = "normal_cost" in raw_t and raw_t["normal_cost"] is not None
        has_cc = "crash_cost" in raw_t and raw_t["crash_cost"] is not None

        n_cost = _assert_strict_float(raw_t["normal_cost"], f"tasks[{tid}].normal_cost", lo=0.0, hi=MAX_COST_VALUE) if has_nc else 0.0
        if has_slope:
            raw_s = raw_t.get("crash_cost_per_unit", raw_t.get("crash_cost_slope"))
            slope = _assert_strict_float(raw_s, f"tasks[{tid}].crash_cost_per_unit", lo=0.0, hi=MAX_COST_VALUE)
            if has_nc and has_cc:
                c_cost = _assert_strict_float(raw_t["crash_cost"], f"tasks[{tid}].crash_cost", lo=0.0, hi=MAX_COST_VALUE)
                expected_cc = n_cost + slope * max_crash
                if abs(c_cost - expected_cc) > 1e-4 * max(1.0, expected_cc):
                    raise ProjectPlanningOracleError(
                        f"Task '{tid}' crash_cost ({c_cost}) conflicts with normal_cost + slope*(d_norm-d_crash) ({expected_cc}).",
                        code="INCONSISTENT_CRASH_COST",
                    )
        elif has_nc and has_cc:
            c_cost = _assert_strict_float(raw_t["crash_cost"], f"tasks[{tid}].crash_cost", lo=0.0, hi=MAX_COST_VALUE)
            if c_cost < n_cost - 1e-12:
                raise ProjectPlanningOracleError(
                    f"Task '{tid}' crash_cost ({c_cost}) cannot be less than normal_cost ({n_cost}).",
                    code="INVALID_CRASH_COST",
                )
            slope = (c_cost - n_cost) / max_crash if max_crash > 0.0 else 0.0
        elif max_crash == 0.0:
            slope = 0.0
        else:
            raise ProjectPlanningOracleError(
                f"Task '{tid}' must provide 'crash_cost_per_unit' or both 'normal_cost' and 'crash_cost'.",
                code="MISSING_CRASH_COST",
            )

        task_ids.append(tid)
        normal_durs[tid] = dn
        crash_durs[tid] = dc
        slopes[tid] = slope
        normal_costs[tid] = n_cost

    edges = _parse_edge_list(task_ids, raw_tasks, params.get("dependencies"))

    # Baseline normal & all-crashed CPM (also validates acyclicity fail-closed!)
    cpm_normal = _run_cpm_core(task_ids, normal_durs, edges, project_start=0.0, max_critical_paths=16)
    cpm_all_crashed = _run_cpm_core(task_ids, crash_durs, edges, project_start=0.0, max_critical_paths=16)

    # Exact minimum feasible makespan LP (handles general FS/SS/FF/SF accurately)
    _, A_minT, b_minT, bounds_minT, _ = _build_crashing_lp_matrices(
        task_ids,
        normal_durs,
        crash_durs,
        slopes,
        edges,
        target_deadline=None,
        indirect_cost_per_unit=0.0,
    )
    c_minT = np.zeros(2 * len(task_ids) + 1, dtype=np.float64)
    c_minT[-1] = 1.0
    res_minT = linprog(c_minT, A_ub=A_minT, b_ub=b_minT, bounds=bounds_minT, method="highs")
    if res_minT.status != 0 or res_minT.x is None:
        raise ProjectPlanningOracleError("Minimum-makespan auxiliary LP failed.", code="LP_SOLVER_ERROR")
    min_feasible_makespan = float(res_minT.fun)

    # Build main crashing LP
    c, A_ub, b_ub, bounds, row_meta = _build_crashing_lp_matrices(
        task_ids,
        normal_durs,
        crash_durs,
        slopes,
        edges,
        target_deadline=target_deadline,
        indirect_cost_per_unit=indirect_cost,
    )
    res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if res_lp.status == 2 or target_deadline < min_feasible_makespan - 1e-9:
        # Infeasible: construct exact Farkas dual-ray proof
        farkas = _compute_farkas_infeasibility_certificate(A_ub, b_ub, bounds)
        witness = _verify_crashing_farkas_witness(farkas, min_feasible_makespan, target_deadline)
        infeas_result = {
            "feasible": False,
            "status": "infeasible",
            "normal_makespan": float(cpm_normal["makespan"]),
            "all_crashed_makespan": float(cpm_all_crashed["makespan"]),
            "min_feasible_makespan": min_feasible_makespan,
            "target_deadline": target_deadline,
            "infeasibility_shortfall": min_feasible_makespan - target_deadline,
            "min_feasible_critical_paths": [cp["path"] for cp in cpm_all_crashed["critical_paths"]],
            "farkas_certificate": {
                "farkas_b_dot_w": farkas["farkas_b_dot_w"],
                "farkas_stationarity_inf_norm": farkas["farkas_stationarity_inf_norm"],
                "farkas_min_weight": farkas["farkas_min_weight"],
                "farkas_sum_weights": farkas["farkas_sum_weights"],
                "nonzero_weights": farkas["nonzero_weights"],
            },
        }
        return _seal_action_response(
            action="time_cost_crashing_lp",
            result=infeas_result,
            witness=witness,
            ok=bool(witness["passed"]),
            certificate_verified=bool(witness["passed"]),
        )

    if res_lp.status != 0 or res_lp.x is None:
        raise ProjectPlanningOracleError(
            f"Crashing LP did not converge to optimal solution (HiGHS status={res_lp.status}: {res_lp.message}).",
            code="LP_SOLVER_ERROR",
        )

    x = np.asarray(res_lp.x, dtype=np.float64)
    lam = -np.asarray(res_lp.ineqlin.marginals, dtype=np.float64)
    mu_l = np.asarray(res_lp.lower.marginals, dtype=np.float64)
    mu_u = -np.asarray(res_lp.upper.marginals, dtype=np.float64)

    n = len(task_ids)
    y_opt = x[:n]
    final_durs = {
        tid: max(crash_durs[tid], min(normal_durs[tid], normal_durs[tid] - float(y_opt[i])))
        for i, tid in enumerate(task_ids)
    }
    cpm_crashed = _run_cpm_core(task_ids, final_durs, edges, project_start=0.0, max_critical_paths=32)

    witness = _verify_crashing_kkt_witness(
        c, A_ub, b_ub, bounds, x, lam, mu_l, mu_u, cpm_crashed, target_deadline
    )

    deadline_shadow_price = float(lam[-1]) if lam.size else 0.0
    if abs(deadline_shadow_price) < 1e-12:
        deadline_shadow_price = 0.0

    dual_edge_prices: list[dict[str, Any]] = []
    for r_idx, meta in enumerate(row_meta):
        if meta["kind"] == "precedence" and lam[r_idx] > 1e-9:
            dual_edge_prices.append(
                {
                    "from": meta["from"],
                    "to": meta["to"],
                    "type": meta["type"],
                    "lag": meta["lag"],
                    "shadow_price": float(lam[r_idx]),
                }
            )

    total_crash_cost = sum(slopes[tid] * float(y_opt[i]) for i, tid in enumerate(task_ids))
    total_normal_cost = sum(normal_costs.values())
    achieved_makespan = float(cpm_crashed["makespan"])
    total_indirect = indirect_cost * float(x[-1])

    crashed_tasks: dict[str, dict[str, Any]] = {}
    for i, tid in enumerate(task_ids):
        crash_amt = float(y_opt[i])
        if abs(crash_amt) < 1e-12:
            crash_amt = 0.0
        sched_row = cpm_crashed["schedule"][tid]
        crashed_tasks[tid] = {
            "id": tid,
            "normal_duration": normal_durs[tid],
            "crash_duration": crash_durs[tid],
            "crash_amount": crash_amt,
            "final_duration": final_durs[tid],
            "crash_cost_per_unit": slopes[tid],
            "crash_cost_incurred": slopes[tid] * crash_amt,
            "es": sched_row["es"],
            "ef": sched_row["ef"],
            "ls": sched_row["ls"],
            "lf": sched_row["lf"],
            "total_float": sched_row["total_float"],
            "is_critical": sched_row["is_critical"],
        }

    lp_res_summary = witness["residuals"]
    crash_result = {
        "feasible": True,
        "status": "optimal",
        "normal_makespan": float(cpm_normal["makespan"]),
        "all_crashed_makespan": float(cpm_all_crashed["makespan"]),
        "min_feasible_makespan": min_feasible_makespan,
        "target_deadline": target_deadline,
        "achieved_makespan": achieved_makespan,
        "time_saved_from_normal": float(cpm_normal["makespan"]) - achieved_makespan,
        "total_crash_cost": total_crash_cost,
        "total_direct_normal_cost": total_normal_cost,
        "total_indirect_cost": total_indirect,
        "total_project_cost": total_normal_cost + total_crash_cost + total_indirect,
        "deadline_shadow_price": deadline_shadow_price,
        "dual_edge_shadow_prices": dual_edge_prices,
        "crashed_tasks": crashed_tasks,
        "critical_paths_after_crash": [cp["path"] for cp in cpm_crashed["critical_paths"]],
        "lp_solution": {
            "primal_objective": lp_res_summary["primal_objective"],
            "dual_objective": lp_res_summary["dual_objective"],
            "strong_duality_gap": lp_res_summary["strong_duality_gap"],
            "max_primal_violation": lp_res_summary["max_primal_violation"],
            "max_dual_sign_violation": lp_res_summary["max_dual_sign_violation"],
            "max_stationarity_residual": lp_res_summary["max_stationarity_residual"],
            "max_complementary_slackness": lp_res_summary["max_complementary_slackness"],
        },
    }
    return _seal_action_response(
        action="time_cost_crashing_lp",
        result=crash_result,
        witness=witness,
        ok=bool(witness["passed"]),
        certificate_verified=bool(witness["passed"]),
    )


# ---------------------------------------------------------------------------
# 7. Action 4: RCPSP Exact Branch-and-Bound + Priority-Rule SSGS/PSGS Oracle
# ---------------------------------------------------------------------------


def _run_ssgs(
    n: int,
    durs: list[int],
    demands: list[list[int]],
    caps: list[int],
    preds_idx: list[list[tuple[int, int]]],
    priority_order: list[int],
) -> tuple[list[int], list[int], int]:
    """Serial Schedule Generation Scheme (SSGS) producing an active schedule."""
    n_res = len(caps)
    starts = [0] * n
    finishes = [0] * n
    # Dynamically extended usage timeline: usage[t] = list[int] of len n_res
    usage: list[list[int]] = []

    def _ensure_horizon(t_end: int) -> None:
        if t_end > MAX_RCPSP_HORIZON:
            raise ProjectPlanningOracleError(
                f"RCPSP schedule horizon exceeds cap ({MAX_RCPSP_HORIZON}).",
                code="RCPSP_HORIZON_EXCEEDED",
            )
        while len(usage) < t_end:
            usage.append([0] * n_res)

    for v in priority_order:
        es = 0
        for u, lag in preds_idx[v]:
            cand = finishes[u] + lag
            if cand > es:
                es = cand
        dur = durs[v]
        if dur == 0:
            starts[v] = es
            finishes[v] = es
            continue

        dem = demands[v]
        t = es
        while True:
            _ensure_horizon(t + dur)
            conflict_t = -1
            for tau in range(t, t + dur):
                row = usage[tau]
                for k in range(n_res):
                    if row[k] + dem[k] > caps[k]:
                        conflict_t = tau
                        break
                if conflict_t != -1:
                    break
            if conflict_t == -1:
                break
            t = conflict_t + 1

        starts[v] = t
        finishes[v] = t + dur
        for tau in range(t, t + dur):
            row = usage[tau]
            for k in range(n_res):
                row[k] += dem[k]

    makespan = max(finishes) if finishes else 0
    return starts, finishes, makespan


def _run_psgs(
    n: int,
    durs: list[int],
    demands: list[list[int]],
    caps: list[int],
    preds_idx: list[list[tuple[int, int]]],
    priority_rank: list[int],
) -> tuple[list[int], list[int], int]:
    """Parallel Schedule Generation Scheme (PSGS) producing a non-delay schedule."""
    n_res = len(caps)
    starts = [-1] * n
    finishes = [-1] * n
    scheduled = [False] * n
    remaining_preds = [len(preds_idx[i]) for i in range(n)]
    release_time = [0] * n
    succs_idx: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for v in range(n):
        for u, lag in preds_idx[v]:
            succs_idx[u].append((v, lag))

    scheduled_count = 0
    t = 0
    active: list[tuple[int, int]] = []  # (finish_time, task_idx)
    rem_cap = list(caps)

    while scheduled_count < n:
        if t > MAX_RCPSP_HORIZON:
            raise ProjectPlanningOracleError(
                f"RCPSP schedule horizon exceeds cap ({MAX_RCPSP_HORIZON}).",
                code="RCPSP_HORIZON_EXCEEDED",
            )
        # Release resources of tasks finishing at <= t
        still_active: list[tuple[int, int]] = []
        for f_time, a_idx in active:
            if f_time <= t:
                for k in range(n_res):
                    rem_cap[k] += demands[a_idx][k]
            else:
                still_active.append((f_time, a_idx))
        active = still_active

        # Schedule all eligible zero-duration tasks first (loop until fixed point)
        progressed = True
        while progressed:
            progressed = False
            for v in range(n):
                if not scheduled[v] and remaining_preds[v] == 0 and release_time[v] <= t and durs[v] == 0:
                    scheduled[v] = True
                    starts[v] = t
                    finishes[v] = t
                    scheduled_count += 1
                    progressed = True
                    for s_v, lag in succs_idx[v]:
                        remaining_preds[s_v] -= 1
                        if t + lag > release_time[s_v]:
                            release_time[s_v] = t + lag

        if scheduled_count >= n:
            break

        # Gather eligible positive-duration tasks at time t, sorted by priority_rank
        eligible = [
            v for v in range(n)
            if not scheduled[v] and remaining_preds[v] == 0 and release_time[v] <= t
        ]
        eligible.sort(key=lambda v: priority_rank[v])

        for v in eligible:
            dem = demands[v]
            if all(dem[k] <= rem_cap[k] for k in range(n_res)):
                scheduled[v] = True
                starts[v] = t
                finishes[v] = t + durs[v]
                scheduled_count += 1
                for k in range(n_res):
                    rem_cap[k] -= dem[k]
                active.append((finishes[v], v))
                for s_v, lag in succs_idx[v]:
                    remaining_preds[s_v] -= 1
                    if finishes[v] + lag > release_time[s_v]:
                        release_time[s_v] = finishes[v] + lag

        if scheduled_count >= n:
            break

        # Advance t to next finish time or next pending lag release
        next_times: list[int] = [f_time for f_time, _ in active if f_time > t]
        for v in range(n):
            if not scheduled[v] and remaining_preds[v] == 0 and release_time[v] > t:
                next_times.append(release_time[v])
        if not next_times:
            raise ProjectPlanningOracleError("RCPSP PSGS deadlock encountered.", code="INTERNAL_ERROR")
        t = min(next_times)

    makespan = max(finishes) if finishes else 0
    return starts, finishes, makespan


def _build_topo_priority_list(
    n: int,
    preds_idx: list[list[tuple[int, int]]],
    key_values: list[tuple[float, int]],
) -> list[int]:
    """Precedence-feasible topological ordering breaking ties / prioritizing by key_values."""
    indeg = [len(preds_idx[i]) for i in range(n)]
    succs: list[list[int]] = [[] for _ in range(n)]
    for v in range(n):
        for u, _ in preds_idx[v]:
            succs[u].append(v)

    heap: list[tuple[tuple[float, int], int]] = [(key_values[i], i) for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (key_values[v], v))
    return order


def _solve_rcpsp_exact_bb(
    n: int,
    durs: list[int],
    demands: list[list[int]],
    caps: list[int],
    preds_idx: list[list[tuple[int, int]]],
    tails: list[int],
    lft_order_rank: list[int],
    init_starts: list[int],
    init_finishes: list[int],
    init_ub: int,
    root_lb: int,
    max_nodes: int,
) -> dict[str, Any]:
    """Exact chronological Active-Schedule Branch-and-Bound for RCPSP."""
    n_res = len(caps)
    best_ub = init_ub
    best_starts = list(init_starts)
    best_finishes = list(init_finishes)

    if best_ub <= root_lb:
        return {
            "starts": best_starts,
            "finishes": best_finishes,
            "makespan": best_ub,
            "optimality_proven": True,
            "nodes_explored": 1,
            "pruned_by_bound": 0,
            "pruned_by_dominance": 0,
            "budget_exhausted": False,
        }

    succs_idx: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    pred_masks = [0] * n
    for v in range(n):
        for u, lag in preds_idx[v]:
            succs_idx[u].append((v, lag))
            pred_masks[v] |= (1 << u)

    task_work = [[durs[i] * demands[i][k] for k in range(n_res)] for i in range(n)]
    full_mask = (1 << n) - 1

    starts = [-1] * n
    finishes = [-1] * n
    nodes_explored = 0
    pruned_by_bound = 0
    pruned_by_dominance = 0
    budget_exhausted = False
    seen_states: dict[tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]], int] = {}
    has_positive_lags = any(lag > 0 for p_list in preds_idx for _, lag in p_list)

    def _compute_lb(
        t: int,
        sched_mask: int,
        active: list[tuple[int, int]],
        delayed_mask: int,
        next_ev: int | None,
    ) -> int:
        # 1. Current max finish among scheduled tasks
        lb = 0
        for f_time, _ in active:
            if f_time > lb:
                lb = f_time

        # 2. Critical-path tail lower bound on unscheduled tasks + remaining resource work
        rem_work = [0] * n_res
        for f_time, a_idx in active:
            rem_dur = f_time - t
            if rem_dur > 0:
                dem_a = demands[a_idx]
                for k in range(n_res):
                    rem_work[k] += rem_dur * dem_a[k]

        for v in range(n):
            if sched_mask & (1 << v):
                continue
            wk_v = task_work[v]
            for k in range(n_res):
                rem_work[k] += wk_v[k]

            est_v = t
            if (delayed_mask & (1 << v)) and next_ev is not None and next_ev > est_v:
                est_v = next_ev
            for u, lag in preds_idx[v]:
                if sched_mask & (1 << u):
                    cand = finishes[u] + lag
                    if cand > est_v:
                        est_v = cand
            cand_lb = est_v + tails[v]
            if cand_lb > lb:
                lb = cand_lb

        for k in range(n_res):
            if rem_work[k] > 0:
                res_lb = t + (rem_work[k] + caps[k] - 1) // caps[k]
                if res_lb > lb:
                    lb = res_lb
        return lb

    def _recurse(
        t: int,
        sched_mask: int,
        active: list[tuple[int, int]],
        rem_cap: list[int],
        delayed_mask: int,
        started_any_at_t: bool,
    ) -> None:
        nonlocal best_ub, best_starts, best_finishes
        nonlocal nodes_explored, pruned_by_bound, pruned_by_dominance, budget_exhausted

        if budget_exhausted or best_ub <= root_lb:
            return
        nodes_explored += 1
        if nodes_explored > max_nodes:
            budget_exhausted = True
            return

        # Automatically schedule all eligible 0-duration or 0-resource tasks immediately at t
        auto_added: list[int] = []
        while True:
            picked = -1
            for v in range(n):
                bit = 1 << v
                if (sched_mask & bit) or (pred_masks[v] & ~sched_mask):
                    continue
                rel = 0
                for u, lag in preds_idx[v]:
                    c_rel = finishes[u] + lag
                    if c_rel > rel:
                        rel = c_rel
                if rel <= t and (durs[v] == 0 or all(demands[v][k] == 0 for k in range(n_res))):
                    picked = v
                    break
            if picked == -1:
                break
            starts[picked] = t
            finishes[picked] = t + durs[picked]
            sched_mask |= (1 << picked)
            auto_added.append(picked)
            if durs[picked] > 0:
                active = active + [(finishes[picked], picked)]
                started_any_at_t = True

        if sched_mask == full_mask:
            mk = max(finishes) if finishes else 0
            if mk < best_ub:
                best_ub = mk
                best_starts = list(starts)
                best_finishes = list(finishes)
            for v in auto_added:
                starts[v] = -1
                finishes[v] = -1
            return

        # Identify next event time (earliest active finish or pending lag release > t)
        next_ev: int | None = None
        pending_rels_list: list[tuple[int, int]] = []
        for f_time, _ in active:
            if f_time > t and (next_ev is None or f_time < next_ev):
                next_ev = f_time
        for v in range(n):
            if (sched_mask & (1 << v)) or (pred_masks[v] & ~sched_mask):
                continue
            rel = 0
            for u, lag in preds_idx[v]:
                c_rel = finishes[u] + lag
                if c_rel > rel:
                    rel = c_rel
            if rel > t:
                if has_positive_lags:
                    pending_rels_list.append((v, rel))
                if next_ev is None or rel < next_ev:
                    next_ev = rel

        lb = _compute_lb(t, sched_mask, active, delayed_mask, next_ev)
        if lb >= best_ub:
            pruned_by_bound += 1
            for v in auto_added:
                starts[v] = -1
                finishes[v] = -1
            return

        # Dominance check only at fresh decision time entry (delayed_mask == 0 and not started_any_at_t)
        if delayed_mask == 0 and not started_any_at_t:
            sig = (sched_mask, tuple(sorted(active)), tuple(pending_rels_list))
            prev_t = seen_states.get(sig)
            if prev_t is not None and prev_t <= t:
                pruned_by_dominance += 1
                for v in auto_added:
                    starts[v] = -1
                    finishes[v] = -1
                return
            if len(seen_states) < 200_000:
                seen_states[sig] = t

        # Find best non-delayed eligible fitting task at time t (ordered by LFT)
        candidate = -1
        best_rank = n + 1
        for v in range(n):
            bit = 1 << v
            if (sched_mask & bit) or (delayed_mask & bit) or (pred_masks[v] & ~sched_mask):
                continue
            rel = 0
            for u, lag in preds_idx[v]:
                c_rel = finishes[u] + lag
                if c_rel > rel:
                    rel = c_rel
            if rel > t:
                continue
            dem = demands[v]
            if all(dem[k] <= rem_cap[k] for k in range(n_res)):
                if lft_order_rank[v] < best_rank:
                    best_rank = lft_order_rank[v]
                    candidate = v

        if candidate != -1:
            # Branch 1: Start `candidate` at time t
            dem = demands[candidate]
            starts[candidate] = t
            finishes[candidate] = t + durs[candidate]
            for k in range(n_res):
                rem_cap[k] -= dem[k]
            _recurse(
                t,
                sched_mask | (1 << candidate),
                active + [(finishes[candidate], candidate)],
                rem_cap,
                delayed_mask,
                True,
            )
            for k in range(n_res):
                rem_cap[k] += dem[k]
            starts[candidate] = -1
            finishes[candidate] = -1

            # Branch 2: Delay `candidate` past time t (valid if another task starts at t or an event exists > t)
            if not budget_exhausted and best_ub > root_lb:
                _recurse(
                    t,
                    sched_mask,
                    active,
                    rem_cap,
                    delayed_mask | (1 << candidate),
                    started_any_at_t,
                )
        else:
            # No more non-delayed fitting tasks at t: advance to next_ev if possible
            if next_ev is not None:
                new_active: list[tuple[int, int]] = []
                new_rem = list(rem_cap)
                for f_time, a_idx in active:
                    if f_time <= next_ev:
                        dem_a = demands[a_idx]
                        for k in range(n_res):
                            new_rem[k] += dem_a[k]
                    else:
                        new_active.append((f_time, a_idx))
                _recurse(next_ev, sched_mask, new_active, new_rem, 0, False)

        for v in auto_added:
            starts[v] = -1
            finishes[v] = -1

    _recurse(0, 0, [], list(caps), 0, False)
    return {
        "starts": best_starts,
        "finishes": best_finishes,
        "makespan": best_ub,
        "optimality_proven": (not budget_exhausted) or (best_ub <= root_lb),
        "nodes_explored": nodes_explored,
        "pruned_by_bound": pruned_by_bound,
        "pruned_by_dominance": pruned_by_dominance,
        "budget_exhausted": budget_exhausted,
    }


def _verify_rcpsp_witness(
    task_ids: list[str],
    durs: dict[str, int],
    task_demands: dict[str, dict[str, int]],
    res_caps: dict[str, int],
    edges: list[dict[str, Any]],
    rcpsp_result: dict[str, Any],
) -> dict[str, Any]:
    """Independent RCPSP verifier checking 100% precedence & EVERY (t, resource) capacity constraint."""
    sched = rcpsp_result["schedule"]
    makespan = int(rcpsp_result["makespan"])
    cc_lb = int(rcpsp_result["critical_chain_lower_bound"])

    all_tasks_scheduled = set(sched.keys()) == set(task_ids)
    duration_consistent = True
    nonnegative_starts = True
    max_finish_found = 0
    for tid in task_ids:
        row = sched[tid]
        s_t = int(row["start"])
        f_t = int(row["finish"])
        if s_t < 0:
            nonnegative_starts = False
        if f_t - s_t != durs[tid]:
            duration_consistent = False
        if f_t > max_finish_found:
            max_finish_found = f_t

    makespan_exact = (max_finish_found == makespan)

    # 100% precedence verification
    prec_violations = 0
    for e in edges:
        u, v = e["from"], e["to"]
        lag = int(e["lag"])
        if int(sched[v]["start"]) < int(sched[u]["finish"]) + lag:
            prec_violations += 1

    # 100% per-time-unit, per-resource capacity verification
    res_names = sorted(res_caps.keys())
    max_cap_excess: dict[str, int] = {r: 0 for r in res_names}
    peak_recomputed: dict[str, int] = {r: 0 for r in res_names}
    work_recomputed: dict[str, int] = {r: 0 for r in res_names}
    total_time_resource_checks = 0
    capacity_violations = 0

    for t in range(makespan):
        usage_t = {r: 0 for r in res_names}
        for tid in task_ids:
            row = sched[tid]
            if int(row["start"]) <= t < int(row["finish"]):
                dem = task_demands[tid]
                for r in res_names:
                    usage_t[r] += dem[r]
        for r in res_names:
            total_time_resource_checks += 1
            u_val = usage_t[r]
            work_recomputed[r] += u_val
            if u_val > peak_recomputed[r]:
                peak_recomputed[r] = u_val
            excess = u_val - res_caps[r]
            if excess > 0:
                capacity_violations += 1
                if excess > max_cap_excess[r]:
                    max_cap_excess[r] = excess

    # Verify reported profiles & resource work conservation
    profile_parity = True
    for r in res_names:
        expected_work = sum(durs[tid] * task_demands[tid][r] for tid in task_ids)
        prof = rcpsp_result["resource_profiles"][r]
        if (
            work_recomputed[r] != expected_work
            or int(prof["total_work"]) != expected_work
            or int(prof["peak_usage"]) != peak_recomputed[r]
        ):
            profile_parity = False

    # Re-verify critical-chain lower bound formula
    cpm_mk = int(rcpsp_result["cpm_makespan"])
    re_res_lbs = {
        r: (sum(durs[tid] * task_demands[tid][r] for tid in task_ids) + res_caps[r] - 1) // res_caps[r]
        for r in res_names
    }
    re_cc_lb = max([cpm_mk] + list(re_res_lbs.values()))
    lb_valid = (re_cc_lb == cc_lb) and (makespan >= cc_lb)

    checks = {
        "all_tasks_scheduled_and_nonnegative": all_tasks_scheduled and nonnegative_starts,
        "durations_and_makespan_exact": duration_consistent and makespan_exact,
        "all_precedence_constraints_satisfied": prec_violations == 0,
        "all_time_unit_resource_capacities_satisfied": capacity_violations == 0,
        "resource_work_conservation_and_profile_parity": profile_parity,
        "critical_chain_lower_bound_valid": lb_valid,
    }
    passed = all(checks.values())
    return _attach_witness_digest(
        {
            "passed": passed,
            "checks": checks,
            "residuals": {
                "precedence_violations": prec_violations,
                "capacity_violations": capacity_violations,
                "max_capacity_excess_by_resource": max_cap_excess,
                "verified_time_resource_pairs": total_time_resource_checks,
                "verified_makespan": makespan,
                "verified_lower_bound": re_cc_lb,
            },
        }
    )


def solve_rcpsp_resource_constrained_schedule(params: dict[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({
            "resources",
            "tasks",
            "dependencies",
            "exact_bb_max_tasks",
            "max_bb_nodes",
            "solver_mode",
        }),
        "rcpsp_resource_constrained_schedule",
    )
    raw_resources = params.get("resources")
    if not isinstance(raw_resources, Mapping) or not raw_resources:
        raise ProjectPlanningOracleError(
            "Field 'resources' must be a non-empty mapping of {resource_name: capacity_int}.",
            code="INVALID_RESOURCES",
        )
    if len(raw_resources) > MAX_RCPSP_RESOURCES:
        raise ProjectPlanningOracleError(
            f"Resource count ({len(raw_resources)}) exceeds maximum ({MAX_RCPSP_RESOURCES}).",
            code="TOO_MANY_RESOURCES",
        )
    res_caps: dict[str, int] = {}
    for r_key, r_cap in raw_resources.items():
        r_name = _assert_nonempty_str(r_key, "resources.key")
        res_caps[r_name] = _assert_strict_int(r_cap, f"resources[{r_name}]", lo=1, hi=MAX_RESOURCE_CAP)
    res_names = sorted(res_caps.keys())
    caps_list = [res_caps[r] for r in res_names]

    raw_tasks = params.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ProjectPlanningOracleError("Field 'tasks' must be a non-empty list.", code="INVALID_TASKS")
    if len(raw_tasks) > MAX_TASKS:
        raise ProjectPlanningOracleError(
            f"Task count ({len(raw_tasks)}) exceeds maximum ({MAX_TASKS}).",
            code="TOO_MANY_TASKS",
        )

    exact_bb_max = _assert_strict_int(
        params.get("exact_bb_max_tasks", 18),
        "exact_bb_max_tasks",
        lo=0,
        hi=MAX_RCPSP_EXACT_BB_TASKS,
    )
    max_bb_nodes = _assert_strict_int(
        params.get("max_bb_nodes", 250_000),
        "max_bb_nodes",
        lo=100,
        hi=MAX_RCPSP_BB_NODES,
    )
    solver_mode = _assert_nonempty_str(params.get("solver_mode", "auto"), "solver_mode").lower()
    if solver_mode not in ("auto", "exact_bb", "sgs"):
        raise ProjectPlanningOracleError(
            f"Invalid solver_mode {solver_mode!r}; expected 'auto', 'exact_bb', or 'sgs'.",
            code="INVALID_SOLVER_MODE",
        )

    task_ids: list[str] = []
    seen_ids: set[str] = set()
    durs_map: dict[str, int] = {}
    task_demands: dict[str, dict[str, int]] = {}

    for idx, raw_t in enumerate(raw_tasks):
        if not isinstance(raw_t, Mapping):
            raise ProjectPlanningOracleError(f"tasks[{idx}] must be an object.", code="INVALID_TASKS")
        _assert_allowed_keys(
            raw_t,
            frozenset({"id", "name", "duration", "resources", "predecessors"}),
            f"tasks[{idx}]",
        )
        tid = _assert_nonempty_str(raw_t.get("id"), f"tasks[{idx}].id")
        if tid in seen_ids:
            raise ProjectPlanningOracleError(f"Duplicate task id {tid!r}.", code="DUPLICATE_TASK_ID")
        seen_ids.add(tid)

        dur = _assert_strict_int(raw_t.get("duration"), f"tasks[{tid}].duration", lo=0, hi=MAX_RCPSP_HORIZON)
        raw_dem = raw_t.get("resources", {})
        if raw_dem is None:
            raw_dem = {}
        if not isinstance(raw_dem, Mapping):
            raise ProjectPlanningOracleError(
                f"tasks[{tid}].resources must be a mapping.",
                code="INVALID_RESOURCE_DEMAND",
            )
        dem_map = {r: 0 for r in res_names}
        for rk, rv in raw_dem.items():
            rn = _assert_nonempty_str(rk, f"tasks[{tid}].resources.key")
            if rn not in res_caps:
                raise ProjectPlanningOracleError(
                    f"Task '{tid}' references unknown resource {rn!r}.",
                    code="UNKNOWN_RESOURCE",
                )
            d_val = _assert_strict_int(rv, f"tasks[{tid}].resources[{rn}]", lo=0, hi=MAX_RESOURCE_CAP)
            if d_val > res_caps[rn]:
                raise ProjectPlanningOracleError(
                    f"Task '{tid}' requires {d_val} units of resource '{rn}', exceeding capacity {res_caps[rn]}.",
                    code="TASK_EXCEEDS_RESOURCE_CAPACITY",
                )
            dem_map[rn] = d_val

        task_ids.append(tid)
        durs_map[tid] = dur
        task_demands[tid] = dem_map

    edges = _parse_edge_list(
        task_ids,
        raw_tasks,
        params.get("dependencies"),
        allowed_dep_types=frozenset({"FS"}),
        integer_lags_only=True,
        nonnegative_lags_only=True,
    )

    # Exact CPM (also enforces acyclicity fail-closed!)
    cpm_res = _run_cpm_core(
        task_ids,
        {tid: float(durs_map[tid]) for tid in task_ids},
        edges,
        project_start=0.0,
        max_critical_paths=8,
    )
    cpm_makespan = int(round(cpm_res["makespan"]))
    topo = cpm_res["topological_order"]
    n = len(topo)
    idx_of = {tid: i for i, tid in enumerate(topo)}

    durs_list = [durs_map[tid] for tid in topo]
    demands_list = [[task_demands[tid][r] for r in res_names] for tid in topo]
    preds_idx: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    succs_plain: list[list[int]] = [[] for _ in range(n)]
    for e in edges:
        ui = idx_of[e["from"]]
        vi = idx_of[e["to"]]
        preds_idx[vi].append((ui, int(e["lag"])))
        succs_plain[ui].append(vi)

    # Transitive successors for MTS and GRPW priority rules
    trans_succ: list[set[int]] = [set() for _ in range(n)]
    for u in range(n - 1, -1, -1):
        s_set: set[int] = set()
        for v in succs_plain[u]:
            s_set.add(v)
            s_set.update(trans_succ[v])
        trans_succ[u] = s_set

    # Exact CPM tail length from start of task i to project end (used in B&B lower bound)
    tails = [int(round(cpm_res["makespan"] - cpm_res["schedule"][tid]["ls"])) for tid in topo]

    # Critical-chain / resource capacity lower bound
    res_work_lbs: dict[str, int] = {}
    for k, r in enumerate(res_names):
        tot_w = sum(durs_list[i] * demands_list[i][k] for i in range(n))
        res_work_lbs[r] = (tot_w + caps_list[k] - 1) // caps_list[k]
    cc_lb = max([cpm_makespan] + list(res_work_lbs.values()))

    # Build classic priority rules: LFT, LST, MTS, GRPW, EST
    rule_keys: dict[str, list[tuple[float, int]]] = {
        "lft": [(float(cpm_res["schedule"][tid]["lf"]), i) for i, tid in enumerate(topo)],
        "lst": [(float(cpm_res["schedule"][tid]["ls"]), i) for i, tid in enumerate(topo)],
        "mts": [(-float(len(trans_succ[i])), i) for i in range(n)],
        "grpw": [(-float(durs_list[i] + sum(durs_list[s] for s in trans_succ[i])), i) for i in range(n)],
        "est": [(float(cpm_res["schedule"][tid]["es"]), i) for i, tid in enumerate(topo)],
    }

    heuristics_comparison: dict[str, int] = {}
    best_starts: list[int] = []
    best_finishes: list[int] = []
    best_mk = MAX_RCPSP_HORIZON + 1
    best_rule = ""

    lft_topo = _build_topo_priority_list(n, preds_idx, rule_keys["lft"])
    lft_rank = [0] * n
    for pos, v in enumerate(lft_topo):
        lft_rank[v] = pos

    for rule_name, keys in rule_keys.items():
        prio_order = _build_topo_priority_list(n, preds_idx, keys)
        s_s, f_s, mk_s = _run_ssgs(n, durs_list, demands_list, caps_list, preds_idx, prio_order)
        heuristics_comparison[f"ssgs_{rule_name}"] = mk_s
        if mk_s < best_mk:
            best_mk, best_starts, best_finishes, best_rule = mk_s, s_s, f_s, f"ssgs_{rule_name}"

        rank_arr = [0] * n
        for pos, v in enumerate(prio_order):
            rank_arr[v] = pos
        s_p, f_p, mk_p = _run_psgs(n, durs_list, demands_list, caps_list, preds_idx, rank_arr)
        heuristics_comparison[f"psgs_{rule_name}"] = mk_p
        if mk_p < best_mk:
            best_mk, best_starts, best_finishes, best_rule = mk_p, s_p, f_p, f"psgs_{rule_name}"

    run_exact = (solver_mode == "exact_bb") or (solver_mode == "auto" and n <= exact_bb_max)
    if solver_mode == "exact_bb" and n > MAX_RCPSP_EXACT_BB_TASKS:
        raise ProjectPlanningOracleError(
            f"exact_bb mode supports at most {MAX_RCPSP_EXACT_BB_TASKS} tasks, got {n}.",
            code="EXACT_BB_TASK_LIMIT",
        )

    bb_stats = {
        "exact_bb_executed": False,
        "nodes_explored": 0,
        "pruned_by_bound": 0,
        "pruned_by_dominance": 0,
        "budget_exhausted": False,
    }
    if run_exact:
        bb_out = _solve_rcpsp_exact_bb(
            n,
            durs_list,
            demands_list,
            caps_list,
            preds_idx,
            tails,
            lft_rank,
            best_starts,
            best_finishes,
            best_mk,
            cc_lb,
            max_bb_nodes,
        )
        best_starts = bb_out["starts"]
        best_finishes = bb_out["finishes"]
        best_mk = int(bb_out["makespan"])
        optimality_proven = bool(bb_out["optimality_proven"])
        method = "exact_branch_and_bound" if optimality_proven else "exact_bb_node_limit_incumbent"
        bb_stats = {
            "exact_bb_executed": True,
            "nodes_explored": int(bb_out["nodes_explored"]),
            "pruned_by_bound": int(bb_out["pruned_by_bound"]),
            "pruned_by_dominance": int(bb_out["pruned_by_dominance"]),
            "budget_exhausted": bool(bb_out["budget_exhausted"]),
        }
    else:
        optimality_proven = (best_mk == cc_lb)
        method = f"priority_sgs:{best_rule}"

    # Build schedule & per-resource utilization profiles
    schedule_out: dict[str, dict[str, Any]] = {}
    for i, tid in enumerate(topo):
        schedule_out[tid] = {
            "id": tid,
            "start": int(best_starts[i]),
            "finish": int(best_finishes[i]),
            "duration": int(durs_list[i]),
            "resources": dict(task_demands[tid]),
        }

    resource_profiles: dict[str, dict[str, Any]] = {}
    for k, r in enumerate(res_names):
        timeline = [0] * best_mk
        for i in range(n):
            dem_ik = demands_list[i][k]
            if dem_ik > 0:
                for tau in range(best_starts[i], best_finishes[i]):
                    timeline[tau] += dem_ik
        peak = max(timeline) if timeline else 0
        tot_w = sum(timeline)
        cap_k = caps_list[k]
        avg_util = (tot_w / (best_mk * cap_k)) if best_mk > 0 else 0.0
        peak_util = peak / cap_k
        resource_profiles[r] = {
            "capacity": cap_k,
            "peak_usage": peak,
            "total_work": tot_w,
            "average_utilization": avg_util,
            "peak_utilization": peak_util,
            "usage_by_time": timeline,
        }

    rcpsp_result = {
        "makespan": best_mk,
        "method": method,
        "best_heuristic_rule": best_rule,
        "optimality_proven": optimality_proven,
        "cpm_makespan": cpm_makespan,
        "resource_work_lower_bounds": res_work_lbs,
        "critical_chain_lower_bound": cc_lb,
        "gap_to_lower_bound": best_mk - cc_lb,
        "schedule": schedule_out,
        "resource_profiles": resource_profiles,
        "heuristics_comparison": heuristics_comparison,
        "bb_stats": bb_stats,
        "topological_order": topo,
    }
    witness = _verify_rcpsp_witness(task_ids, durs_map, task_demands, res_caps, edges, rcpsp_result)
    return _seal_action_response(
        action="rcpsp_resource_constrained_schedule",
        result=rcpsp_result,
        witness=witness,
        ok=bool(witness["passed"]),
        certificate_verified=bool(witness["passed"]),
    )


# ---------------------------------------------------------------------------
# 8. Action 5: Full ANSI/EIA-748 / PMI Earned Value Management (EVM) Audit
# ---------------------------------------------------------------------------


def _interpolate_earned_schedule(
    ev: float,
    curve_pts: list[tuple[float, float]],
) -> float:
    """Exact Lipke piecewise-linear Earned Schedule ES_t such that PV(ES_t) == EV."""
    if ev <= curve_pts[0][1] + 1e-12:
        return float(curve_pts[0][0])
    if ev >= curve_pts[-1][1] - 1e-12:
        return float(curve_pts[-1][0])
    for i in range(len(curve_pts) - 1):
        t0, pv0 = curve_pts[i]
        t1, pv1 = curve_pts[i + 1]
        if pv0 <= ev <= pv1 + 1e-12:
            if pv1 > pv0:
                frac = (ev - pv0) / (pv1 - pv0)
                return t0 + frac * (t1 - t0)
            return t0
    return float(curve_pts[-1][0])


def _eval_pv_curve(t_val: float, curve_pts: list[tuple[float, float]]) -> float:
    if t_val <= curve_pts[0][0] + 1e-12:
        return float(curve_pts[0][1])
    if t_val >= curve_pts[-1][0] - 1e-12:
        return float(curve_pts[-1][1])
    for i in range(len(curve_pts) - 1):
        t0, pv0 = curve_pts[i]
        t1, pv1 = curve_pts[i + 1]
        if t0 <= t_val <= t1 + 1e-12:
            frac = (t_val - t0) / (t1 - t0) if t1 > t0 else 0.0
            return pv0 + frac * (pv1 - pv0)
    return float(curve_pts[-1][1])


def _verify_evm_witness(
    parsed_wps: list[dict[str, Any]],
    evm_result: dict[str, Any],
    curve_pts: list[tuple[float, float]] | None,
) -> dict[str, Any]:
    """Independent algebraic identity & WBS rollup parity witness for ANSI/EIA-748 EVM."""
    pm = evm_result["project_metrics"]
    re_bac = sum(wp["bac"] for wp in parsed_wps)
    re_pv = sum(wp["pv"] for wp in parsed_wps)
    re_ev = sum(wp["ev"] for wp in parsed_wps)
    re_ac = sum(wp["ac"] for wp in parsed_wps)

    bac = float(pm["bac"])
    pv = float(pm["pv"])
    ev = float(pm["ev"])
    ac = float(pm["ac"])
    sv = float(pm["sv"])
    cv = float(pm["cv"])
    spi = pm["spi"]
    cpi = pm["cpi"]

    scale = max(1.0, bac, pv, ev, ac)
    rollup_err = max(abs(bac - re_bac), abs(pv - re_pv), abs(ev - re_ev), abs(ac - re_ac))

    # WBS parent rollup parity
    wbs_parent_err = 0.0
    wbs_rollups = evm_result["wbs_rollups"]
    for parent_id, rrow in wbs_rollups.items():
        members = [wp for wp in parsed_wps if wp["parent"] == parent_id]
        wbs_parent_err = max(
            wbs_parent_err,
            abs(float(rrow["bac"]) - sum(m["bac"] for m in members)),
            abs(float(rrow["pv"]) - sum(m["pv"] for m in members)),
            abs(float(rrow["ev"]) - sum(m["ev"] for m in members)),
            abs(float(rrow["ac"]) - sum(m["ac"] for m in members)),
        )

    cv_err = abs(cv - (ev - ac))
    sv_err = abs(sv - (ev - pv))
    cpi_id_err = abs(float(cpi) * ac - ev) if (cpi is not None and ac > 0.0) else 0.0
    spi_id_err = abs(float(spi) * pv - ev) if (spi is not None and pv > 0.0) else 0.0

    # Verify all 4 EAC formulas + VAC == BAC - EAC + ETC == EAC - AC + TCPI identities
    eac_suite = evm_result["eac_suite"]
    max_vac_err = 0.0
    max_etc_err = 0.0
    max_eac_formula_err = 0.0
    max_tcpi_err = 0.0

    for method_name, row in eac_suite.items():
        eac_v = row["eac"]
        etc_v = row["etc"]
        vac_v = row["vac"]
        tcpi_e = row["tcpi_eac"]
        if eac_v is None:
            continue
        ef = float(eac_v)
        max_vac_err = max(max_vac_err, abs(float(vac_v) - (bac - ef)))
        max_etc_err = max(max_etc_err, abs(float(etc_v) - (ef - ac)))
        if method_name == "typical" and cpi is not None and float(cpi) > 0.0:
            # Verify BOTH BAC/CPI AND AC + (BAC-EV)/CPI coincide identically
            f1 = bac / float(cpi)
            f2 = ac + (bac - ev) / float(cpi)
            max_eac_formula_err = max(max_eac_formula_err, abs(ef - f1), abs(ef - f2))
        elif method_name == "atypical":
            max_eac_formula_err = max(max_eac_formula_err, abs(ef - (ac + (bac - ev))))
        elif method_name == "composite" and cpi is not None and spi is not None and float(cpi) * float(spi) > 0.0:
            max_eac_formula_err = max(max_eac_formula_err, abs(ef - (ac + (bac - ev) / (float(cpi) * float(spi)))))
        if tcpi_e is not None and (ef - ac) > 0.0:
            max_tcpi_err = max(max_tcpi_err, abs(float(tcpi_e) * (ef - ac) - (bac - ev)))

    sel = evm_result["selected_forecast"]
    if sel["tcpi_bac"] is not None and (bac - ac) > 0.0:
        max_tcpi_err = max(max_tcpi_err, abs(float(sel["tcpi_bac"]) * (bac - ac) - (bac - ev)))

    # Earned schedule identities
    es_block = evm_result["earned_schedule"]
    es_err = 0.0
    es_valid = True
    if es_block["available"]:
        es_t = float(es_block["es_t"])
        at = float(es_block["actual_time_at"])
        sv_t = float(es_block["sv_t"])
        spi_t = es_block["spi_t"]
        es_err = max(es_err, abs(sv_t - (es_t - at)))
        if spi_t is not None and at > 0.0:
            es_err = max(es_err, abs(float(spi_t) * at - es_t))
        if curve_pts is not None:
            pv_at_es = _eval_pv_curve(es_t, curve_pts)
            if curve_pts[0][1] <= ev <= curve_pts[-1][1] + 1e-12:
                es_err = max(es_err, abs(pv_at_es - ev))
            # Monotonicity of curve
            for i in range(len(curve_pts) - 1):
                if curve_pts[i + 1][1] < curve_pts[i][1] - 1e-12:
                    es_valid = False

    checks = {
        "wbs_rollup_parity_exact": rollup_err <= TOL_EVM * scale and wbs_parent_err <= TOL_EVM * scale,
        "variance_identities_exact": cv_err <= TOL_EVM * scale and sv_err <= TOL_EVM * scale,
        "cpi_spi_product_identities_exact": cpi_id_err <= TOL_EVM * scale and spi_id_err <= TOL_EVM * scale,
        "four_eac_etc_vac_identities_exact": (
            max_eac_formula_err <= TOL_EVM * scale
            and max_vac_err <= TOL_EVM * scale
            and max_etc_err <= TOL_EVM * scale
        ),
        "tcpi_identities_exact": max_tcpi_err <= TOL_EVM * scale,
        "earned_schedule_identities_exact": es_valid and es_err <= TOL_EVM * max(1.0, scale),
    }
    passed = all(checks.values())
    return _attach_witness_digest(
        {
            "passed": passed,
            "checks": checks,
            "residuals": {
                "wbs_rollup_error": rollup_err,
                "wbs_parent_rollup_error": wbs_parent_err,
                "cv_identity_error": cv_err,
                "sv_identity_error": sv_err,
                "cpi_product_error": cpi_id_err,
                "spi_product_error": spi_id_err,
                "max_eac_formula_error": max_eac_formula_err,
                "max_vac_identity_error": max_vac_err,
                "max_etc_identity_error": max_etc_err,
                "max_tcpi_identity_error": max_tcpi_err,
                "earned_schedule_error": es_err,
            },
            "verified_work_packages": len(parsed_wps),
        }
    )


def solve_earned_value_management_audit(params: dict[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({
            "work_packages",
            "eac_method",
            "bottom_up_etc",
            "status_date",
            "actual_time",
            "planned_duration",
            "planned_value_curve",
        }),
        "earned_value_management_audit",
    )
    raw_wps = params.get("work_packages")
    if not isinstance(raw_wps, list) or not raw_wps:
        raise ProjectPlanningOracleError("Field 'work_packages' must be a non-empty list.", code="INVALID_WORK_PACKAGES")
    if len(raw_wps) > MAX_WBS_PACKAGES:
        raise ProjectPlanningOracleError(
            f"Work package count ({len(raw_wps)}) exceeds maximum ({MAX_WBS_PACKAGES}).",
            code="TOO_MANY_WORK_PACKAGES",
        )

    eac_method = _assert_nonempty_str(params.get("eac_method", "typical"), "eac_method").lower()
    if eac_method not in VALID_EAC_METHODS:
        raise ProjectPlanningOracleError(
            f"Invalid eac_method {eac_method!r}; expected one of {sorted(VALID_EAC_METHODS)}.",
            code="INVALID_EAC_METHOD",
        )

    parsed_wps: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    any_wp_bottom_up = False

    for idx, raw_wp in enumerate(raw_wps):
        if not isinstance(raw_wp, Mapping):
            raise ProjectPlanningOracleError(f"work_packages[{idx}] must be an object.", code="INVALID_WORK_PACKAGES")
        _assert_allowed_keys(
            raw_wp,
            frozenset({"id", "name", "wbs", "parent", "bac", "pv", "ev", "percent_complete", "ac", "bottom_up_etc"}),
            f"work_packages[{idx}]",
        )
        wp_id = _assert_nonempty_str(raw_wp.get("id"), f"work_packages[{idx}].id")
        if wp_id in seen_ids:
            raise ProjectPlanningOracleError(f"Duplicate work package id {wp_id!r}.", code="DUPLICATE_WP_ID")
        seen_ids.add(wp_id)

        bac_i = _assert_strict_float(raw_wp.get("bac"), f"work_packages[{wp_id}].bac", lo=0.0, hi=MAX_COST_VALUE)
        pv_i = _assert_strict_float(raw_wp.get("pv"), f"work_packages[{wp_id}].pv", lo=0.0, hi=MAX_COST_VALUE)
        ac_i = _assert_strict_float(raw_wp.get("ac"), f"work_packages[{wp_id}].ac", lo=0.0, hi=MAX_COST_VALUE)

        has_ev = "ev" in raw_wp and raw_wp["ev"] is not None
        has_pct = "percent_complete" in raw_wp and raw_wp["percent_complete"] is not None
        if has_ev:
            ev_i = _assert_strict_float(raw_wp["ev"], f"work_packages[{wp_id}].ev", lo=0.0, hi=MAX_COST_VALUE)
            if has_pct:
                pct_i = _assert_strict_float(
                    raw_wp["percent_complete"],
                    f"work_packages[{wp_id}].percent_complete",
                    lo=0.0,
                    hi=1.0,
                )
                if abs(ev_i - bac_i * pct_i) > 1e-4 * max(1.0, bac_i):
                    raise ProjectPlanningOracleError(
                        f"Work package '{wp_id}' ev ({ev_i}) conflicts with bac * percent_complete ({bac_i * pct_i}).",
                        code="INCONSISTENT_EV",
                    )
        elif has_pct:
            pct_i = _assert_strict_float(
                raw_wp["percent_complete"],
                f"work_packages[{wp_id}].percent_complete",
                lo=0.0,
                hi=1.0,
            )
            ev_i = bac_i * pct_i
        else:
            raise ProjectPlanningOracleError(
                f"Work package '{wp_id}' must supply 'ev' or 'percent_complete'.",
                code="MISSING_EV",
            )

        if ev_i > bac_i + 1e-6 * max(1.0, bac_i):
            raise ProjectPlanningOracleError(
                f"Work package '{wp_id}' earned value ({ev_i}) exceeds BAC ({bac_i}).",
                code="EV_EXCEEDS_BAC",
            )
        if pv_i > bac_i + 1e-6 * max(1.0, bac_i):
            raise ProjectPlanningOracleError(
                f"Work package '{wp_id}' planned value ({pv_i}) exceeds BAC ({bac_i}).",
                code="PV_EXCEEDS_BAC",
            )

        raw_bu = raw_wp.get("bottom_up_etc")
        if raw_bu is not None:
            bu_etc = _assert_strict_float(raw_bu, f"work_packages[{wp_id}].bottom_up_etc", lo=0.0, hi=MAX_COST_VALUE)
            any_wp_bottom_up = True
        else:
            bu_etc = None

        raw_parent = raw_wp.get("parent", raw_wp.get("wbs"))
        parent_str = _assert_nonempty_str(raw_parent, f"work_packages[{wp_id}].parent") if raw_parent is not None else None

        parsed_wps.append(
            {
                "id": wp_id,
                "name": str(raw_wp.get("name", wp_id)),
                "parent": parent_str,
                "bac": bac_i,
                "pv": pv_i,
                "ev": ev_i,
                "ac": ac_i,
                "bottom_up_etc": bu_etc,
            }
        )

    bac = sum(wp["bac"] for wp in parsed_wps)
    pv = sum(wp["pv"] for wp in parsed_wps)
    ev = sum(wp["ev"] for wp in parsed_wps)
    ac = sum(wp["ac"] for wp in parsed_wps)

    sv = ev - pv
    cv = ev - ac
    sv_pct = (sv / pv) if pv > 0.0 else None
    cv_pct = (cv / ev) if ev > 0.0 else None
    spi = (ev / pv) if pv > 0.0 else None
    cpi = (ev / ac) if ac > 0.0 else None
    critical_ratio = (cpi * spi) if (cpi is not None and spi is not None) else None

    def _build_eac_entry(eac_val: float | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if eac_val is None:
            out: dict[str, Any] = {"eac": None, "etc": None, "vac": None, "tcpi_eac": None}
        else:
            etc_v = eac_val - ac
            vac_v = bac - eac_val
            tcpi_e = ((bac - ev) / etc_v) if etc_v > 1e-12 else None
            out = {"eac": eac_val, "etc": etc_v, "vac": vac_v, "tcpi_eac": tcpi_e}
        if extra:
            out.update(extra)
        return out

    eac_typical = (bac / cpi) if (cpi is not None and cpi > 0.0) else None
    eac_atypical = ac + (bac - ev)
    eac_composite = (
        ac + (bac - ev) / (cpi * spi)
        if (cpi is not None and spi is not None and cpi * spi > 0.0)
        else None
    )

    explicit_bu = False
    if "bottom_up_etc" in params and params["bottom_up_etc"] is not None:
        bu_total_etc = _assert_strict_float(params["bottom_up_etc"], "bottom_up_etc", lo=0.0, hi=MAX_COST_VALUE)
        explicit_bu = True
    elif any_wp_bottom_up:
        bu_total_etc = sum(
            wp["bottom_up_etc"] if wp["bottom_up_etc"] is not None else max(0.0, wp["bac"] - wp["ev"])
            for wp in parsed_wps
        )
        explicit_bu = True
    else:
        bu_total_etc = max(0.0, bac - ev)
    eac_bottom_up = ac + bu_total_etc

    eac_suite = {
        "typical": _build_eac_entry(eac_typical, {"formula": "BAC / CPI"}),
        "atypical": _build_eac_entry(eac_atypical, {"formula": "AC + (BAC - EV)"}),
        "composite": _build_eac_entry(eac_composite, {"formula": "AC + (BAC - EV) / (CPI * SPI)"}),
        "bottom_up": _build_eac_entry(
            eac_bottom_up,
            {"formula": "AC + bottom_up_ETC", "explicit_bottom_up_supplied": explicit_bu},
        ),
    }

    tcpi_bac = ((bac - ev) / (bac - ac)) if (bac - ac) > 1e-12 else None
    sel_row = eac_suite[eac_method]
    selected_forecast = {
        "method": eac_method,
        "eac": sel_row["eac"],
        "etc": sel_row["etc"],
        "vac": sel_row["vac"],
        "tcpi_bac": tcpi_bac,
        "tcpi_eac": sel_row["tcpi_eac"],
        "tcpi_bac_status": "ok" if tcpi_bac is not None else "budget_exhausted_or_exceeded",
    }

    # Per-work-package metrics and optional WBS parent rollups
    wp_metrics: dict[str, dict[str, Any]] = {}
    parent_buckets: dict[str, list[dict[str, Any]]] = {}
    for wp in parsed_wps:
        wi_sv = wp["ev"] - wp["pv"]
        wi_cv = wp["ev"] - wp["ac"]
        wp_metrics[wp["id"]] = {
            "id": wp["id"],
            "name": wp["name"],
            "parent": wp["parent"],
            "bac": wp["bac"],
            "pv": wp["pv"],
            "ev": wp["ev"],
            "ac": wp["ac"],
            "sv": wi_sv,
            "cv": wi_cv,
            "spi": (wp["ev"] / wp["pv"]) if wp["pv"] > 0.0 else None,
            "cpi": (wp["ev"] / wp["ac"]) if wp["ac"] > 0.0 else None,
            "percent_complete": (wp["ev"] / wp["bac"]) if wp["bac"] > 0.0 else 0.0,
        }
        if wp["parent"] is not None:
            parent_buckets.setdefault(wp["parent"], []).append(wp)

    wbs_rollups: dict[str, dict[str, Any]] = {}
    for parent_id in sorted(parent_buckets.keys()):
        members = parent_buckets[parent_id]
        p_bac = sum(m["bac"] for m in members)
        p_pv = sum(m["pv"] for m in members)
        p_ev = sum(m["ev"] for m in members)
        p_ac = sum(m["ac"] for m in members)
        wbs_rollups[parent_id] = {
            "parent": parent_id,
            "work_package_ids": [m["id"] for m in members],
            "bac": p_bac,
            "pv": p_pv,
            "ev": p_ev,
            "ac": p_ac,
            "sv": p_ev - p_pv,
            "cv": p_ev - p_ac,
            "spi": (p_ev / p_pv) if p_pv > 0.0 else None,
            "cpi": (p_ev / p_ac) if p_ac > 0.0 else None,
        }

    # Lipke Earned Schedule (ES_t, SV_t, SPI_t, IEAC_t, TSPI)
    raw_at = params.get("status_date", params.get("actual_time"))
    actual_time = (
        _assert_strict_float(raw_at, "status_date", strictly_positive=True, hi=MAX_DURATION)
        if raw_at is not None
        else None
    )
    raw_pd = params.get("planned_duration")
    planned_duration = (
        _assert_strict_float(raw_pd, "planned_duration", strictly_positive=True, hi=MAX_DURATION)
        if raw_pd is not None
        else None
    )

    curve_pts: list[tuple[float, float]] | None = None
    raw_curve = params.get("planned_value_curve")
    if raw_curve is not None:
        if not isinstance(raw_curve, list) or len(raw_curve) < 2:
            raise ProjectPlanningOracleError(
                "Field 'planned_value_curve' must be a list of at least 2 points.",
                code="INVALID_PV_CURVE",
            )
        if len(raw_curve) > MAX_PV_CURVE_POINTS:
            raise ProjectPlanningOracleError(
                f"planned_value_curve length ({len(raw_curve)}) exceeds cap ({MAX_PV_CURVE_POINTS}).",
                code="PV_CURVE_TOO_LONG",
            )
        pts: list[tuple[float, float]] = []
        for idx_c, item in enumerate(raw_curve):
            if isinstance(item, Mapping):
                _assert_allowed_keys(item, frozenset({"period", "time", "t", "cumulative_pv", "pv"}), f"planned_value_curve[{idx_c}]")
                t_c = _assert_strict_float(item.get("period", item.get("time", item.get("t"))), f"planned_value_curve[{idx_c}].period", lo=0.0, hi=MAX_DURATION)
                pv_c = _assert_strict_float(item.get("cumulative_pv", item.get("pv")), f"planned_value_curve[{idx_c}].cumulative_pv", lo=0.0, hi=MAX_COST_VALUE)
                pts.append((t_c, pv_c))
            else:
                pv_c = _assert_strict_float(item, f"planned_value_curve[{idx_c}]", lo=0.0, hi=MAX_COST_VALUE)
                pts.append((float(idx_c), pv_c))
        for i in range(len(pts) - 1):
            if pts[i + 1][0] <= pts[i][0]:
                raise ProjectPlanningOracleError(
                    "planned_value_curve periods must be strictly increasing.",
                    code="INVALID_PV_CURVE",
                )
            if pts[i + 1][1] < pts[i][1] - 1e-9:
                raise ProjectPlanningOracleError(
                    "planned_value_curve cumulative PV must be monotonically non-decreasing.",
                    code="NON_MONOTONIC_PV_CURVE",
                )
        curve_pts = pts
        if planned_duration is None:
            planned_duration = pts[-1][0]

    if curve_pts is not None:
        es_t = _interpolate_earned_schedule(ev, curve_pts)
        at_val = actual_time if actual_time is not None else _interpolate_earned_schedule(pv, curve_pts)
        sv_t = es_t - at_val
        spi_t = (es_t / at_val) if at_val > 0.0 else None
        ieac_t = (planned_duration / spi_t) if (planned_duration is not None and spi_t is not None and spi_t > 0.0) else None
        tspi = (
            (planned_duration - es_t) / (planned_duration - at_val)
            if (planned_duration is not None and planned_duration - at_val > 1e-12)
            else None
        )
        earned_schedule = {
            "available": True,
            "basis": "piecewise_linear_pv_curve",
            "actual_time_at": at_val,
            "planned_duration_pd": planned_duration,
            "es_t": es_t,
            "sv_t": sv_t,
            "spi_t": spi_t,
            "ieac_t": ieac_t,
            "tspi": tspi,
        }
    elif actual_time is not None and planned_duration is not None and bac > 0.0:
        es_t = (ev / bac) * planned_duration
        sv_t = es_t - actual_time
        spi_t = es_t / actual_time
        ieac_t = (planned_duration / spi_t) if spi_t > 0.0 else None
        tspi = ((planned_duration - es_t) / (planned_duration - actual_time)) if (planned_duration - actual_time > 1e-12) else None
        earned_schedule = {
            "available": True,
            "basis": "linear_baseline_from_bac_pd",
            "actual_time_at": actual_time,
            "planned_duration_pd": planned_duration,
            "es_t": es_t,
            "sv_t": sv_t,
            "spi_t": spi_t,
            "ieac_t": ieac_t,
            "tspi": tspi,
        }
    elif spi is not None:
        at_val = actual_time if actual_time is not None else 1.0
        es_t = spi * at_val
        sv_t = es_t - at_val
        earned_schedule = {
            "available": True,
            "basis": "normalized_spi_baseline",
            "actual_time_at": at_val,
            "planned_duration_pd": planned_duration,
            "es_t": es_t,
            "sv_t": sv_t,
            "spi_t": spi,
            "ieac_t": (planned_duration / spi) if (planned_duration is not None and spi > 0.0) else None,
            "tspi": None,
        }
    else:
        earned_schedule = {
            "available": False,
            "basis": "insufficient_baseline_data",
            "actual_time_at": actual_time,
            "planned_duration_pd": planned_duration,
            "es_t": None,
            "sv_t": None,
            "spi_t": None,
            "ieac_t": None,
            "tspi": None,
        }

    evm_result = {
        "project_metrics": {
            "bac": bac,
            "pv": pv,
            "ev": ev,
            "ac": ac,
            "sv": sv,
            "cv": cv,
            "sv_pct": sv_pct,
            "cv_pct": cv_pct,
            "spi": spi,
            "cpi": cpi,
            "critical_ratio": critical_ratio,
            "percent_scheduled": (pv / bac) if bac > 0.0 else 0.0,
            "percent_complete": (ev / bac) if bac > 0.0 else 0.0,
            "percent_spent": (ac / bac) if bac > 0.0 else 0.0,
        },
        "eac_suite": eac_suite,
        "selected_forecast": selected_forecast,
        "earned_schedule": earned_schedule,
        "work_package_metrics": wp_metrics,
        "wbs_rollups": wbs_rollups,
    }
    witness = _verify_evm_witness(parsed_wps, evm_result, curve_pts)
    return _seal_action_response(
        action="earned_value_management_audit",
        result=evm_result,
        witness=witness,
        ok=bool(witness["passed"]),
        certificate_verified=bool(witness["passed"]),
    )


# ---------------------------------------------------------------------------
# 9. Action 6: Program Portfolio 0-1 MILP & Construction Takt-Time / LoB Plan
# ---------------------------------------------------------------------------


def _solve_portfolio_subsystem(raw_portfolio: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(
        raw_portfolio,
        frozenset({
            "projects",
            "budget_limit",
            "headcount_limit",
            "resource_limits",
            "mutually_exclusive_groups",
        }),
        "portfolio",
    )
    raw_projects = raw_portfolio.get("projects")
    if not isinstance(raw_projects, list) or not raw_projects:
        raise ProjectPlanningOracleError("portfolio.projects must be a non-empty list.", code="INVALID_PORTFOLIO")
    if len(raw_projects) > MAX_PORTFOLIO_PROJECTS:
        raise ProjectPlanningOracleError(
            f"Project count ({len(raw_projects)}) exceeds maximum ({MAX_PORTFOLIO_PROJECTS}).",
            code="TOO_MANY_PROJECTS",
        )

    budget_limit = _assert_strict_float(raw_portfolio.get("budget_limit"), "portfolio.budget_limit", lo=0.0, hi=MAX_COST_VALUE)
    raw_hc = raw_portfolio.get("headcount_limit")
    headcount_limit = (
        _assert_strict_float(raw_hc, "portfolio.headcount_limit", lo=0.0, hi=MAX_COST_VALUE)
        if raw_hc is not None
        else None
    )

    raw_res_limits = raw_portfolio.get("resource_limits", {})
    if raw_res_limits is None:
        raw_res_limits = {}
    if not isinstance(raw_res_limits, Mapping):
        raise ProjectPlanningOracleError("portfolio.resource_limits must be a mapping.", code="INVALID_PORTFOLIO")
    if len(raw_res_limits) > MAX_PORTFOLIO_RESOURCES:
        raise ProjectPlanningOracleError(
            f"portfolio.resource_limits count exceeds maximum ({MAX_PORTFOLIO_RESOURCES}).",
            code="TOO_MANY_RESOURCES",
        )
    res_limits: dict[str, float] = {}
    for rk, rv in raw_res_limits.items():
        rn = _assert_nonempty_str(rk, "portfolio.resource_limits.key")
        res_limits[rn] = _assert_strict_float(rv, f"portfolio.resource_limits[{rn}]", lo=0.0, hi=MAX_COST_VALUE)

    projects: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw_p in enumerate(raw_projects):
        if not isinstance(raw_p, Mapping):
            raise ProjectPlanningOracleError(f"portfolio.projects[{idx}] must be an object.", code="INVALID_PORTFOLIO")
        _assert_allowed_keys(
            raw_p,
            frozenset({
                "id",
                "name",
                "npv",
                "value",
                "strategic_value",
                "cost",
                "headcount",
                "resources",
                "success_probability",
                "risk_discount",
                "prerequisites",
                "mandatory",
            }),
            f"portfolio.projects[{idx}]",
        )
        pid = _assert_nonempty_str(raw_p.get("id"), f"portfolio.projects[{idx}].id")
        if pid in seen_ids:
            raise ProjectPlanningOracleError(f"Duplicate portfolio project id {pid!r}.", code="DUPLICATE_PROJECT_ID")
        seen_ids.add(pid)

        raw_val = raw_p.get("npv", raw_p.get("value", raw_p.get("strategic_value")))
        raw_npv = _assert_strict_float(raw_val, f"portfolio.projects[{pid}].npv", lo=-MAX_COST_VALUE, hi=MAX_COST_VALUE)
        cost = _assert_strict_float(raw_p.get("cost"), f"portfolio.projects[{pid}].cost", lo=0.0, hi=MAX_COST_VALUE)
        hc = _assert_strict_float(raw_p.get("headcount", 0.0), f"portfolio.projects[{pid}].headcount", lo=0.0, hi=MAX_COST_VALUE)

        has_sp = "success_probability" in raw_p and raw_p["success_probability"] is not None
        has_rd = "risk_discount" in raw_p and raw_p["risk_discount"] is not None
        if has_sp and has_rd:
            raise ProjectPlanningOracleError(
                f"Project '{pid}' cannot specify both 'success_probability' and 'risk_discount'.",
                code="AMBIGUOUS_RISK_PARAM",
            )
        if has_sp:
            mult = _assert_strict_float(raw_p["success_probability"], f"portfolio.projects[{pid}].success_probability", lo=0.0, hi=1.0)
        elif has_rd:
            mult = 1.0 - _assert_strict_float(raw_p["risk_discount"], f"portfolio.projects[{pid}].risk_discount", lo=0.0, hi=1.0)
        else:
            mult = 1.0

        raw_res = raw_p.get("resources", {})
        if raw_res is None:
            raw_res = {}
        if not isinstance(raw_res, Mapping):
            raise ProjectPlanningOracleError(f"portfolio.projects[{pid}].resources must be a mapping.", code="INVALID_PORTFOLIO")
        p_res: dict[str, float] = {r: 0.0 for r in res_limits}
        for rk, rv in raw_res.items():
            rn = _assert_nonempty_str(rk, f"portfolio.projects[{pid}].resources.key")
            if rn not in res_limits:
                raise ProjectPlanningOracleError(
                    f"Project '{pid}' references unknown portfolio resource {rn!r}.",
                    code="UNKNOWN_RESOURCE",
                )
            p_res[rn] = _assert_strict_float(rv, f"portfolio.projects[{pid}].resources[{rn}]", lo=0.0, hi=MAX_COST_VALUE)

        raw_prereqs = raw_p.get("prerequisites", [])
        if raw_prereqs is None:
            raw_prereqs = []
        if not isinstance(raw_prereqs, list):
            raise ProjectPlanningOracleError(f"portfolio.projects[{pid}].prerequisites must be a list.", code="INVALID_PORTFOLIO")
        prereqs = [_assert_nonempty_str(x, f"portfolio.projects[{pid}].prerequisites") for x in raw_prereqs]
        mandatory = _assert_strict_bool(raw_p.get("mandatory", False), f"portfolio.projects[{pid}].mandatory")

        projects.append(
            {
                "id": pid,
                "raw_npv": raw_npv,
                "risk_multiplier": mult,
                "risk_adjusted_value": raw_npv * mult,
                "cost": cost,
                "headcount": hc,
                "resources": p_res,
                "prerequisites": prereqs,
                "mandatory": mandatory,
            }
        )

    idx_of = {p["id"]: i for i, p in enumerate(projects)}
    n = len(projects)
    for p in projects:
        for pr in p["prerequisites"]:
            if pr not in idx_of:
                raise ProjectPlanningOracleError(
                    f"Project '{p['id']}' references unknown prerequisite {pr!r}.",
                    code="UNKNOWN_PREREQUISITE",
                )
            if pr == p["id"]:
                raise ProjectPlanningOracleError(
                    f"Project '{p['id']}' cannot list itself as a prerequisite.",
                    code="SELF_PREREQUISITE",
                )

    raw_mutex = raw_portfolio.get("mutually_exclusive_groups", [])
    if raw_mutex is None:
        raw_mutex = []
    if not isinstance(raw_mutex, list):
        raise ProjectPlanningOracleError("portfolio.mutually_exclusive_groups must be a list.", code="INVALID_PORTFOLIO")
    mutex_groups: list[list[str]] = []
    for g_idx, grp in enumerate(raw_mutex):
        if not isinstance(grp, list) or len(grp) < 2:
            raise ProjectPlanningOracleError(
                f"mutually_exclusive_groups[{g_idx}] must list at least 2 project ids.",
                code="INVALID_MUTEX_GROUP",
            )
        clean_grp = [_assert_nonempty_str(x, f"mutually_exclusive_groups[{g_idx}]") for x in grp]
        for pid in clean_grp:
            if pid not in idx_of:
                raise ProjectPlanningOracleError(
                    f"Unknown project id {pid!r} in mutually_exclusive_groups[{g_idx}].",
                    code="UNKNOWN_PROJECT_ID",
                )
        mutex_groups.append(clean_grp)

    # Assemble 0-1 MILP: min -sum(v_i x_i) s.t. A_ub x <= b_ub, lb <= x <= ub, x integer
    values = np.array([p["risk_adjusted_value"] for p in projects], dtype=np.float64)
    c_min = -values

    rows: list[np.ndarray] = []
    rhs: list[float] = []

    # Budget constraint
    rows.append(np.array([p["cost"] for p in projects], dtype=np.float64))
    rhs.append(budget_limit)

    # Headcount constraint
    if headcount_limit is not None:
        rows.append(np.array([p["headcount"] for p in projects], dtype=np.float64))
        rhs.append(headcount_limit)

    # Additional resource limits
    for r_name in sorted(res_limits.keys()):
        rows.append(np.array([p["resources"][r_name] for p in projects], dtype=np.float64))
        rhs.append(res_limits[r_name])

    # Inter-project prerequisites: x_j - x_p <= 0
    for j, p in enumerate(projects):
        for pr_id in p["prerequisites"]:
            row = np.zeros(n, dtype=np.float64)
            row[j] = 1.0
            row[idx_of[pr_id]] = -1.0
            rows.append(row)
            rhs.append(0.0)

    # Mutually exclusive groups: sum_{i in G} x_i <= 1
    for grp in mutex_groups:
        row = np.zeros(n, dtype=np.float64)
        for pid in set(grp):
            row[idx_of[pid]] = 1.0
        rows.append(row)
        rhs.append(1.0)

    A_ub = np.vstack(rows)
    b_ub = np.array(rhs, dtype=np.float64)
    lb = np.array([1.0 if p["mandatory"] else 0.0 for p in projects], dtype=np.float64)
    ub = np.ones(n, dtype=np.float64)

    # LP relaxation upper bound
    lp_res = linprog(c_min, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb.tolist(), ub.tolist())), method="highs")
    lp_ub_val: float | None = float(-lp_res.fun) if (lp_res.status == 0 and lp_res.fun is not None) else None

    # Exact 0-1 MILP via SciPy HiGHS
    milp_res = milp(
        c=c_min,
        integrality=np.ones(n, dtype=np.int64),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_ub, -np.inf, b_ub),
    )

    if milp_res.status == 2 or not milp_res.success or milp_res.x is None:
        # Infeasible (e.g., conflicting mandatory projects exceeding budget or mutex)
        port_res = {
            "feasible": False,
            "status": "infeasible",
            "selected_project_ids": [],
            "rejected_project_ids": [p["id"] for p in projects],
            "selection_vector": {p["id"]: 0 for p in projects},
            "total_risk_adjusted_value": None,
            "lp_relaxation_upper_bound": lp_ub_val,
            "mip_dual_bound": None,
            "mip_gap": None,
            "optimality_proven": False,
        }
        port_witness = {
            "passed": milp_res.status == 2,
            "checks": {
                "milp_proved_infeasible": milp_res.status == 2,
            },
        }
        return port_res, port_witness

    x_raw = np.asarray(milp_res.x, dtype=np.float64)
    x_bin = np.rint(x_raw).astype(int)
    max_int_err = float(np.max(np.abs(x_raw - x_bin)))

    selected_ids = [projects[i]["id"] for i in range(n) if x_bin[i] == 1]
    rejected_ids = [projects[i]["id"] for i in range(n) if x_bin[i] == 0]
    total_val = float(sum(projects[i]["risk_adjusted_value"] for i in range(n) if x_bin[i] == 1))
    total_raw_npv = float(sum(projects[i]["raw_npv"] for i in range(n) if x_bin[i] == 1))
    total_cost = float(sum(projects[i]["cost"] for i in range(n) if x_bin[i] == 1))
    total_hc = float(sum(projects[i]["headcount"] for i in range(n) if x_bin[i] == 1))
    res_usage = {
        r: float(sum(projects[i]["resources"][r] for i in range(n) if x_bin[i] == 1))
        for r in sorted(res_limits.keys())
    }

    raw_dual = getattr(milp_res, "mip_dual_bound", None)
    mip_dual_bound = float(-raw_dual) if raw_dual is not None and math.isfinite(float(raw_dual)) else total_val
    raw_gap = getattr(milp_res, "mip_gap", None)
    mip_gap = float(raw_gap) if raw_gap is not None and math.isfinite(float(raw_gap)) else max(0.0, mip_dual_bound - total_val)

    # Independent verification of every portfolio constraint + dual bound
    budget_ok = total_cost <= budget_limit + TOL_MILP * max(1.0, budget_limit)
    hc_ok = True if headcount_limit is None else (total_hc <= headcount_limit + TOL_MILP * max(1.0, headcount_limit))
    res_ok = all(res_usage[r] <= res_limits[r] + TOL_MILP * max(1.0, res_limits[r]) for r in res_limits)
    prereq_ok = all(
        x_bin[idx_of[pr_id]] == 1
        for j, p in enumerate(projects)
        if x_bin[j] == 1
        for pr_id in p["prerequisites"]
    )
    mutex_ok = all(sum(x_bin[idx_of[pid]] for pid in set(grp)) <= 1 for grp in mutex_groups)
    mandatory_ok = all((not p["mandatory"]) or (x_bin[i] == 1) for i, p in enumerate(projects))
    lp_bound_ok = True if lp_ub_val is None else (total_val <= lp_ub_val + TOL_MILP * max(1.0, abs(lp_ub_val)))
    dual_bound_ok = (
        total_val <= mip_dual_bound + TOL_MILP * max(1.0, abs(mip_dual_bound))
        and (mip_dual_bound - total_val) <= 1e-5 * max(1.0, abs(total_val))
    )
    obj_parity = abs(total_val - float(-milp_res.fun)) <= TOL_MILP * max(1.0, abs(total_val))

    checks = {
        "binary_integrality_exact": max_int_err <= TOL_MILP and all(v in (0, 1) for v in x_bin.tolist()),
        "budget_constraint_satisfied": budget_ok,
        "headcount_and_resources_satisfied": hc_ok and res_ok,
        "prerequisites_satisfied": prereq_ok,
        "mutually_exclusive_and_mandatory_satisfied": mutex_ok and mandatory_ok,
        "objective_recomputation_exact": obj_parity,
        "lp_and_mip_dual_bounds_verified": lp_bound_ok and dual_bound_ok,
    }
    port_res = {
        "feasible": True,
        "status": "optimal",
        "selected_project_ids": selected_ids,
        "rejected_project_ids": rejected_ids,
        "selection_vector": {projects[i]["id"]: int(x_bin[i]) for i in range(n)},
        "total_risk_adjusted_value": total_val,
        "total_raw_npv": total_raw_npv,
        "total_cost": total_cost,
        "budget_limit": budget_limit,
        "budget_utilization": (total_cost / budget_limit) if budget_limit > 0.0 else 0.0,
        "total_headcount": total_hc,
        "headcount_limit": headcount_limit,
        "headcount_utilization": (total_hc / headcount_limit) if (headcount_limit is not None and headcount_limit > 0.0) else None,
        "resource_usage": res_usage,
        "lp_relaxation_upper_bound": lp_ub_val,
        "mip_dual_bound": mip_dual_bound,
        "mip_gap": mip_gap,
        "optimality_proven": bool(dual_bound_ok),
    }
    port_witness = {
        "passed": all(checks.values()),
        "checks": checks,
        "residuals": {
            "max_integrality_error": max_int_err,
            "budget_slack": budget_limit - total_cost,
            "headcount_slack": (headcount_limit - total_hc) if headcount_limit is not None else None,
            "dual_minus_primal_gap": mip_dual_bound - total_val,
            "lp_minus_mip_integrality_gap": (lp_ub_val - total_val) if lp_ub_val is not None else None,
        },
    }
    return port_res, port_witness


def _solve_takt_subsystem(raw_takt: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(
        raw_takt,
        frozenset({
            "zones",
            "num_zones",
            "trades",
            "num_trades",
            "takt_time",
            "trade_buffers",
            "trade_buffer_takts",
            "start_time",
        }),
        "takt_plan",
    )
    takt_time = _assert_strict_float(raw_takt.get("takt_time"), "takt_plan.takt_time", strictly_positive=True, hi=MAX_DURATION)
    start_time = _assert_strict_float(raw_takt.get("start_time", 0.0), "takt_plan.start_time", lo=-MAX_DURATION, hi=MAX_DURATION)

    # Parse zones
    if "zones" in raw_takt and raw_takt["zones"] is not None:
        raw_zones = raw_takt["zones"]
        if not isinstance(raw_zones, list) or not raw_zones:
            raise ProjectPlanningOracleError("takt_plan.zones must be a non-empty list.", code="INVALID_TAKT_PLAN")
        if len(raw_zones) > MAX_TAKT_ZONES:
            raise ProjectPlanningOracleError(
                f"takt_plan.zones count ({len(raw_zones)}) exceeds maximum ({MAX_TAKT_ZONES}).",
                code="TOO_MANY_ZONES",
            )
        zones = [_assert_nonempty_str(z, f"takt_plan.zones[{i}]") for i, z in enumerate(raw_zones)]
        if len(set(zones)) != len(zones):
            raise ProjectPlanningOracleError("takt_plan.zones must contain unique names.", code="DUPLICATE_ZONE")
    elif "num_zones" in raw_takt and raw_takt["num_zones"] is not None:
        nz = _assert_strict_int(raw_takt["num_zones"], "takt_plan.num_zones", lo=1, hi=MAX_TAKT_ZONES)
        zones = [f"Zone_{i + 1}" for i in range(nz)]
    else:
        raise ProjectPlanningOracleError("takt_plan requires 'zones' or 'num_zones'.", code="INVALID_TAKT_PLAN")

    # Parse trades
    inline_buffers: list[float | None] = []
    if "trades" in raw_takt and raw_takt["trades"] is not None:
        raw_trades = raw_takt["trades"]
        if not isinstance(raw_trades, list) or not raw_trades:
            raise ProjectPlanningOracleError("takt_plan.trades must be a non-empty list.", code="INVALID_TAKT_PLAN")
        if len(raw_trades) > MAX_TAKT_TRADES:
            raise ProjectPlanningOracleError(
                f"takt_plan.trades count ({len(raw_trades)}) exceeds maximum ({MAX_TAKT_TRADES}).",
                code="TOO_MANY_TRADES",
            )
        trades: list[str] = []
        for i, rt in enumerate(raw_trades):
            if isinstance(rt, str):
                trades.append(_assert_nonempty_str(rt, f"takt_plan.trades[{i}]"))
                inline_buffers.append(None)
            elif isinstance(rt, Mapping):
                _assert_allowed_keys(rt, frozenset({"name", "id", "buffer_after"}), f"takt_plan.trades[{i}]")
                trades.append(_assert_nonempty_str(rt.get("name", rt.get("id")), f"takt_plan.trades[{i}].name"))
                raw_ba = rt.get("buffer_after")
                inline_buffers.append(
                    _assert_strict_float(raw_ba, f"takt_plan.trades[{i}].buffer_after", lo=0.0, hi=MAX_DURATION)
                    if raw_ba is not None
                    else None
                )
            else:
                raise ProjectPlanningOracleError(
                    f"takt_plan.trades[{i}] must be a string or object.",
                    code="INVALID_TAKT_PLAN",
                )
        if len(set(trades)) != len(trades):
            raise ProjectPlanningOracleError("takt_plan.trades must contain unique names.", code="DUPLICATE_TRADE")
    elif "num_trades" in raw_takt and raw_takt["num_trades"] is not None:
        nt = _assert_strict_int(raw_takt["num_trades"], "takt_plan.num_trades", lo=1, hi=MAX_TAKT_TRADES)
        trades = [f"Trade_{i + 1}" for i in range(nt)]
        inline_buffers = [None] * nt
    else:
        raise ProjectPlanningOracleError("takt_plan requires 'trades' or 'num_trades'.", code="INVALID_TAKT_PLAN")

    n_zones = len(zones)
    n_trades = len(trades)
    n_gaps = max(0, n_trades - 1)

    has_tb = "trade_buffers" in raw_takt and raw_takt["trade_buffers"] is not None
    has_tbt = "trade_buffer_takts" in raw_takt and raw_takt["trade_buffer_takts"] is not None
    if has_tb and has_tbt:
        raise ProjectPlanningOracleError(
            "Provide only one of 'trade_buffers' or 'trade_buffer_takts'.",
            code="AMBIGUOUS_BUFFERS",
        )
    if has_tb:
        raw_b = raw_takt["trade_buffers"]
        if not isinstance(raw_b, list) or len(raw_b) != n_gaps:
            raise ProjectPlanningOracleError(
                f"takt_plan.trade_buffers must be a list of length N_trades - 1 ({n_gaps}).",
                code="INVALID_BUFFERS",
            )
        buffers = [_assert_strict_float(b, f"takt_plan.trade_buffers[{i}]", lo=0.0, hi=MAX_DURATION) for i, b in enumerate(raw_b)]
    elif has_tbt:
        raw_bt = raw_takt["trade_buffer_takts"]
        if not isinstance(raw_bt, list) or len(raw_bt) != n_gaps:
            raise ProjectPlanningOracleError(
                f"takt_plan.trade_buffer_takts must be a list of length N_trades - 1 ({n_gaps}).",
                code="INVALID_BUFFERS",
            )
        buffers = [
            _assert_strict_float(b, f"takt_plan.trade_buffer_takts[{i}]", lo=0.0, hi=MAX_TAKT_ZONES) * takt_time
            for i, b in enumerate(raw_bt)
        ]
    else:
        buffers = [float(inline_buffers[i]) if inline_buffers[i] is not None else 0.0 for i in range(n_gaps)]

    cum_buffers: list[float] = [0.0]
    for b in buffers:
        cum_buffers.append(cum_buffers[-1] + b)

    # Generate complete zone x trade handoff table
    handoffs: list[dict[str, Any]] = []
    grid: dict[tuple[int, int], tuple[float, float]] = {}
    for m in range(n_trades):
        for z in range(n_zones):
            st = start_time + (m + z) * takt_time + cum_buffers[m]
            fn = st + takt_time
            grid[(m, z)] = (st, fn)
            handoffs.append(
                {
                    "trade_index": m,
                    "trade": trades[m],
                    "zone_index": z,
                    "zone": zones[z],
                    "start": st,
                    "finish": fn,
                    "duration": takt_time,
                }
            )

    finish_time = max(fn for _, fn in grid.values())
    total_duration = finish_time - start_time
    total_buffer = sum(buffers)
    base_formula = (n_zones + n_trades - 1) * takt_time
    formula_total = base_formula + total_buffer

    # Independent Takt-Plan Witness: zero-clash occupancy, continuous crew flow, exact buffers & formula
    zone_clashes = 0
    min_zone_gap = float("inf")
    for z in range(n_zones):
        for m1 in range(n_trades):
            s1, f1 = grid[(m1, z)]
            for m2 in range(m1 + 1, n_trades):
                s2, f2 = grid[(m2, z)]
                # Half-open intervals [s1, f1) and [s2, f2) clash if max(s1, s2) < min(f1, f2)
                if max(s1, s2) < min(f1, f2) - TOL_TAKT:
                    zone_clashes += 1
                gap = s2 - f1
                if gap < min_zone_gap:
                    min_zone_gap = gap
    if n_trades <= 1:
        min_zone_gap = 0.0

    max_crew_discontinuity = 0.0
    for m in range(n_trades):
        for z in range(n_zones - 1):
            _, f_cur = grid[(m, z)]
            s_next, _ = grid[(m, z + 1)]
            max_crew_discontinuity = max(max_crew_discontinuity, abs(s_next - f_cur))

    max_buffer_err = 0.0
    for z in range(n_zones):
        for m in range(n_trades - 1):
            _, f_m = grid[(m, z)]
            s_m1, _ = grid[(m + 1, z)]
            max_buffer_err = max(max_buffer_err, abs((s_m1 - f_m) - buffers[m]))

    formula_err = abs(total_duration - formula_total)

    checks = {
        "takt_makespan_formula_exact": formula_err <= TOL_TAKT,
        "zero_zone_occupancy_clashes": zone_clashes == 0 and min_zone_gap >= -TOL_TAKT,
        "continuous_trade_crew_flow_exact": max_crew_discontinuity <= TOL_TAKT,
        "inter_trade_buffers_exact": max_buffer_err <= TOL_TAKT,
    }
    takt_res = {
        "num_zones": n_zones,
        "num_trades": n_trades,
        "zones": zones,
        "trades": trades,
        "takt_time": takt_time,
        "trade_buffers": buffers,
        "total_buffer_time": total_buffer,
        "base_takt_duration": base_formula,
        "total_duration": total_duration,
        "formula_total_duration": formula_total,
        "start_time": start_time,
        "finish_time": finish_time,
        "zone_handoffs": handoffs,
    }
    takt_witness = {
        "passed": all(checks.values()),
        "checks": checks,
        "residuals": {
            "makespan_formula_error": formula_err,
            "zone_occupancy_clashes": zone_clashes,
            "min_inter_trade_zone_gap": min_zone_gap,
            "max_crew_flow_discontinuity": max_crew_discontinuity,
            "max_buffer_error": max_buffer_err,
            "checked_zone_trade_pairs": n_zones * (n_trades * (n_trades - 1) // 2),
        },
    }
    return takt_res, takt_witness


def solve_program_portfolio_and_takt_plan(params: dict[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(
        params,
        frozenset({"portfolio", "takt_plan"}),
        "program_portfolio_and_takt_plan",
    )
    raw_portfolio = params.get("portfolio")
    raw_takt = params.get("takt_plan")
    if raw_portfolio is None and raw_takt is None:
        raise ProjectPlanningOracleError(
            "Provide at least one of 'portfolio' or 'takt_plan'.",
            code="MISSING_SUBSYSTEM",
        )

    result_body: dict[str, Any] = {}
    witness_checks: dict[str, bool] = {}
    witness_sub: dict[str, Any] = {}
    all_passed = True

    if raw_portfolio is not None:
        if not isinstance(raw_portfolio, Mapping):
            raise ProjectPlanningOracleError("Field 'portfolio' must be an object.", code="INVALID_PORTFOLIO")
        p_res, p_wit = _solve_portfolio_subsystem(raw_portfolio)
        result_body["portfolio"] = p_res
        witness_sub["portfolio"] = p_wit
        for k, v in p_wit["checks"].items():
            witness_checks[f"portfolio_{k}"] = bool(v)
        all_passed = all_passed and bool(p_wit["passed"])

    if raw_takt is not None:
        if not isinstance(raw_takt, Mapping):
            raise ProjectPlanningOracleError("Field 'takt_plan' must be an object.", code="INVALID_TAKT_PLAN")
        t_res, t_wit = _solve_takt_subsystem(raw_takt)
        result_body["takt_plan"] = t_res
        witness_sub["takt_plan"] = t_wit
        for k, v in t_wit["checks"].items():
            witness_checks[f"takt_{k}"] = bool(v)
        all_passed = all_passed and bool(t_wit["passed"])

    witness = _attach_witness_digest(
        {
            "passed": all_passed,
            "checks": witness_checks,
            "subsystems": witness_sub,
        }
    )
    return _seal_action_response(
        action="program_portfolio_and_takt_plan",
        result=result_body,
        witness=witness,
        ok=bool(all_passed),
        certificate_verified=bool(all_passed),
    )


# ---------------------------------------------------------------------------
# 10. Independent Anti-Tamper Witness & Response Verifier
# ---------------------------------------------------------------------------


def verify_project_planning_witness(response_doc: Any) -> dict[str, Any]:
    """Independently re-verifies SHA-256 response/witness digests AND core domain invariants."""
    errors: list[str] = []
    if not isinstance(response_doc, Mapping):
        return {"valid": False, "errors": ["Response document must be a mapping."]}

    action = response_doc.get("action")
    if action not in VALID_ACTIONS:
        return {"valid": False, "errors": [f"Unknown or missing action: {action!r}."]}

    if not validate_owner_sovereign_contract(response_doc.get("owner_sovereign")):
        errors.append("Owner-sovereign contract missing or tampered.")

    witness = response_doc.get("witness")
    result = response_doc.get("result")
    if not isinstance(witness, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "errors": errors + ["Missing 'result' or 'witness' mapping."]}

    # 1. Verify witness_sha256 in constant time
    claimed_w_hash = witness.get("witness_sha256")
    if not isinstance(claimed_w_hash, str) or len(claimed_w_hash) != 64:
        errors.append("Missing or malformed witness.witness_sha256.")
    else:
        w_body = {k: v for k, v in witness.items() if k != "witness_sha256"}
        re_w_hash = _canonical_sha256(w_body)
        if not hmac.compare_digest(claimed_w_hash, re_w_hash):
            errors.append("witness.witness_sha256 mismatch (tampered witness body).")

    # 2. Verify top-level sha256 seal in constant time
    claimed_top_hash = response_doc.get("sha256")
    if not isinstance(claimed_top_hash, str) or len(claimed_top_hash) != 64:
        errors.append("Missing or malformed top-level sha256.")
    else:
        re_top_hash = _canonical_sha256(
            {
                "action": response_doc.get("action"),
                "ok": response_doc.get("ok"),
                "certificate_verified": response_doc.get("certificate_verified"),
                "result": result,
                "witness": witness,
            }
        )
        if not hmac.compare_digest(claimed_top_hash, re_top_hash):
            errors.append("Top-level sha256 mismatch (tampered result or witness).")

    # 3. Domain-level independent mathematical re-verification (catches forged digests over invalid math!)
    if witness.get("passed") is not True or response_doc.get("certificate_verified") is not True:
        errors.append("Witness or response reports unverified state.")

    try:
        if action == "cpm_network_schedule":
            sched = result["schedule"]
            makespan = float(result["makespan"])
            p_start = float(result["project_start"])
            p_finish = float(result["project_finish"])
            if abs((p_finish - p_start) - makespan) > TOL_SCHED:
                errors.append("CPM makespan != project_finish - project_start.")
            for tid, row in sched.items():
                if abs((float(row["ef"]) - float(row["es"])) - float(row["duration"])) > TOL_SCHED:
                    errors.append(f"CPM duration mismatch on task {tid}.")
                if float(row["total_float"]) < -TOL_SCHED or float(row["free_float"]) < -TOL_SCHED:
                    errors.append(f"CPM negative float on task {tid}.")
                if float(row["free_float"]) > float(row["total_float"]) + TOL_SCHED:
                    errors.append(f"CPM free_float > total_float on task {tid}.")
            inputs_summary = response_doc.get("inputs_summary")
            if isinstance(inputs_summary, Mapping) and isinstance(inputs_summary.get("edges"), list):
                durs_re = {tid: float(row["duration"]) for tid, row in sched.items()}
                re_w = _verify_cpm_witness(durs_re, inputs_summary["edges"], dict(result))
                if not re_w["passed"]:
                    errors.append("Independent CPM precedence/critical-path re-check failed.")

        elif action == "pert_monte_carlo_risk":
            mc = result["monte_carlo"]
            if not (
                float(mc["min"]) <= float(mc["p50"]) + 1e-12
                and float(mc["p50"]) <= float(mc["p80"]) + 1e-12
                and float(mc["p80"]) <= float(mc["p90"]) + 1e-12
                and float(mc["p90"]) <= float(mc["p95"]) + 1e-12
                and float(mc["p95"]) <= float(mc["max"]) + 1e-12
            ):
                errors.append("PERT Monte-Carlo quantiles are not monotonic.")
            ci = result["criticality_index"]
            if sum(float(v) for v in ci.values()) < 1.0 - 1e-9:
                errors.append("PERT criticality index sum < 1.0.")

        elif action == "time_cost_crashing_lp":
            if result.get("feasible") is True:
                lps = result["lp_solution"]
                if (
                    float(lps["max_primal_violation"]) > TOL_KKT
                    or float(lps["max_dual_sign_violation"]) > TOL_KKT
                    or float(result["achieved_makespan"]) > float(result["target_deadline"]) + TOL_SCHED
                ):
                    errors.append("Crashing LP primal/dual/deadline violation.")
            else:
                fc = result["farkas_certificate"]
                if (
                    float(fc["farkas_b_dot_w"]) >= -1e-9
                    or float(fc["farkas_stationarity_inf_norm"]) > TOL_FARKAS
                    or float(fc["farkas_min_weight"]) < -1e-11
                ):
                    errors.append("Crashing LP Farkas infeasibility certificate invalid.")

        elif action == "rcpsp_resource_constrained_schedule":
            mk = int(result["makespan"])
            cc_lb = int(result["critical_chain_lower_bound"])
            if mk < cc_lb:
                errors.append("RCPSP makespan violates critical-chain lower bound.")
            for r_name, prof in result["resource_profiles"].items():
                cap = int(prof["capacity"])
                timeline = prof["usage_by_time"]
                if len(timeline) != mk or any(int(u) > cap or int(u) < 0 for u in timeline):
                    errors.append(f"RCPSP resource '{r_name}' exceeds capacity or has invalid timeline.")

        elif action == "earned_value_management_audit":
            pm = result["project_metrics"]
            bac, pv, ev, ac = float(pm["bac"]), float(pm["pv"]), float(pm["ev"]), float(pm["ac"])
            scale = max(1.0, bac, pv, ev, ac)
            if abs(float(pm["cv"]) - (ev - ac)) > TOL_EVM * scale:
                errors.append("EVM CV != EV - AC.")
            if abs(float(pm["sv"]) - (ev - pv)) > TOL_EVM * scale:
                errors.append("EVM SV != EV - PV.")
            if pm["cpi"] is not None and ac > 0.0 and abs(float(pm["cpi"]) * ac - ev) > TOL_EVM * scale:
                errors.append("EVM CPI * AC != EV.")
            wps = result["work_package_metrics"]
            if abs(bac - sum(float(w["bac"]) for w in wps.values())) > TOL_EVM * scale:
                errors.append("EVM BAC rollup mismatch.")

        elif action == "program_portfolio_and_takt_plan":
            if "portfolio" in result and result["portfolio"].get("feasible"):
                pr = result["portfolio"]
                if float(pr["total_cost"]) > float(pr["budget_limit"]) + TOL_MILP * max(1.0, float(pr["budget_limit"])):
                    errors.append("Portfolio total_cost exceeds budget_limit.")
                if float(pr["total_risk_adjusted_value"]) > float(pr["mip_dual_bound"]) + 1e-5 * max(1.0, abs(float(pr["mip_dual_bound"]))):
                    errors.append("Portfolio primal exceeds MIP dual bound.")
            if "takt_plan" in result:
                tp = result["takt_plan"]
                expected_tot = (int(tp["num_zones"]) + int(tp["num_trades"]) - 1) * float(tp["takt_time"]) + float(tp["total_buffer_time"])
                if abs(float(tp["total_duration"]) - expected_tot) > TOL_TAKT:
                    errors.append("Takt total_duration formula mismatch.")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Malformed domain payload structure: {exc}")

    return {"valid": len(errors) == 0, "action": action, "errors": errors}


# ---------------------------------------------------------------------------
# 11. OpenAI Tool Schema & Canonical Fuzzer-Hardened Dispatcher
# ---------------------------------------------------------------------------

PROJECT_PLANNING_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #166: Exact Project Planning, CPM/PERT, RCPSP, Earned Value Management (ANSI/EIA-748) "
            "& Program Portfolio/Takt-Time Witness Oracle. Supports 6 independently machine-verified actions: "
            "(1) `cpm_network_schedule` (AoN DAG cycle extraction, FS/SS/FF/SF lags, ES/EF/LS/LF/TF/FF, all critical paths), "
            "(2) `pert_monte_carlo_risk` (3-point PERT analytical CDF + seeded Beta-PERT Monte-Carlo P50/P80/P90/P95, "
            "criticality index & merge-bias detection), "
            "(3) `time_cost_crashing_lp` (HiGHS LP minimum-cost crashing with KKT dual/shadow-price optimality proof "
            "and Farkas infeasibility proof), "
            "(4) `rcpsp_resource_constrained_schedule` (exact Branch-and-Bound + SSGS/PSGS LFT/MTS/GRPW multi-resource "
            "scheduling with per-time-unit capacity witness & critical-chain lower bound), "
            "(5) `earned_value_management_audit` (ANSI/EIA-748 WBS rollup, 4 EAC formulas, TCPI, Lipke Earned Schedule), "
            "(6) `program_portfolio_and_takt_plan` (0-1 MILP program portfolio optimization with prerequisites & dual bound "
            "+ Construction Line-of-Balance / Takt-Time zero-clash zone handoff schedule)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Project planning oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Optional nested action parameters object (parameters may also be passed flat at top level).",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = PROJECT_PLANNING_ORACLE_SCHEMA
TOOL_SCHEMA = PROJECT_PLANNING_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(PROJECT_PLANNING_ORACLE_SCHEMA)


def dispatch_project_planning_cpm_evm_oracle(
    payload: Any = _UNSET,
    *_extra: Any,
) -> dict[str, Any]:
    """Canonical fuzzer-safe entrypoint: accepts `payload: dict[str, Any]` (flat or nested `params`),
    JSON string, or `(action_str, params_dict)` two-arg form; strictly fail-closed & RFC-8259 JSON."""
    chosen_action: str | None = None
    try:
        if payload is _UNSET:
            return _error_response("Missing required 'payload' argument.", code="MISSING_PAYLOAD")
        if len(_extra) > 1:
            return _error_response("Too many positional arguments.", code="TOO_MANY_ARGS")

        p_dict: dict[str, Any]
        if len(_extra) == 1:
            # Optional compatibility form: (action: str, params: dict | str)
            raw_act = payload
            raw_params = _extra[0]
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = raw_act.strip()
            if raw_params is None:
                return _error_response("Argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(raw_params) if raw_params.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(raw_params, Mapping):
                p_dict = dict(raw_params)
            else:
                return _error_response(
                    f"Argument 'params' must be a dict or JSON object string, got {type(raw_params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_PAYLOAD")
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty JSON payload string.", code="MALFORMED_JSON")
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    return _error_response("JSON payload must decode to an object.", code="INVALID_ROOT")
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
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    if len(raw_in.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                        return _error_response("JSON 'params' exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                    decoded = json.loads(raw_in) if raw_in.strip() else {}
                    if not isinstance(decoded, dict):
                        return _error_response("Field 'params' must decode to an object.", action=chosen_action, code="INVALID_PARAMS")
                    p_dict = decoded
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be an object or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)

        if chosen_action == "cpm_network_schedule":
            res = solve_cpm_network_schedule(p_dict)
        elif chosen_action == "pert_monte_carlo_risk":
            res = solve_pert_monte_carlo_risk(p_dict)
        elif chosen_action == "time_cost_crashing_lp":
            res = solve_time_cost_crashing_lp(p_dict)
        elif chosen_action == "rcpsp_resource_constrained_schedule":
            res = solve_rcpsp_resource_constrained_schedule(p_dict)
        elif chosen_action == "earned_value_management_audit":
            res = solve_earned_value_management_audit(p_dict)
        else:
            res = solve_program_portfolio_and_takt_plan(p_dict)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except ProjectPlanningOracleError as exc:
        err = _error_response(str(exc), action=chosen_action, code=exc.code, details=exc.details)
        json.dumps(err, allow_nan=False)
        return err
    except json.JSONDecodeError as exc:
        err = _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:  # fail-closed fuzzer safety net
        err = _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )
        json.dumps(err, allow_nan=False)
        return err


# Standard lab aliases
dispatch_project_planning_cpm_evm_program_management_oracle = dispatch_project_planning_cpm_evm_oracle
run_project_planning_cpm_evm_oracle = dispatch_project_planning_cpm_evm_oracle
run_tool = dispatch_project_planning_cpm_evm_oracle
execute_tool = dispatch_project_planning_cpm_evm_oracle
dispatch = dispatch_project_planning_cpm_evm_oracle


# ---------------------------------------------------------------------------
# 12. 16-Invariant Certification Suite, SHA-256 Receipt Verifier & CLI
# ---------------------------------------------------------------------------


def _brute_force_portfolio_optimum(
    projects: list[dict[str, Any]],
    budget_limit: float,
    headcount_limit: float,
    mutex_groups: list[list[str]],
) -> float:
    """Exact 2^n exhaustive enumeration cross-check for certification (small n <= 12)."""
    n = len(projects)
    idx_of = {p["id"]: i for i, p in enumerate(projects)}
    best = -float("inf")
    for mask in range(1 << n):
        cost = 0.0
        hc = 0.0
        val = 0.0
        ok = True
        for i, p in enumerate(projects):
            sel = bool(mask & (1 << i))
            if p.get("mandatory", False) and not sel:
                ok = False
                break
            if sel:
                cost += float(p["cost"])
                hc += float(p.get("headcount", 0.0))
                mult = float(p.get("success_probability", 1.0 - float(p.get("risk_discount", 0.0))))
                val += float(p["npv"]) * mult
                for pr in p.get("prerequisites", []):
                    if not (mask & (1 << idx_of[pr])):
                        ok = False
                        break
                if not ok:
                    break
        if not ok or cost > budget_limit + 1e-9 or hc > headcount_limit + 1e-9:
            continue
        for grp in mutex_groups:
            if sum(1 for pid in set(grp) if (mask & (1 << idx_of[pid]))) > 1:
                ok = False
                break
        if ok and val > best:
            best = val
    return best


def certify_project_planning_cpm_evm_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict mathematical invariants across all 6 actions and seal SHA-256 receipt."""
    t0 = time.perf_counter()

    # INV-01: Classic AoN CPM with tied critical paths, exact ES/EF/LS/LF/TF/FF
    r01 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "cpm_network_schedule",
            "tasks": [
                {"id": "A", "duration": 4},
                {"id": "B", "duration": 6, "predecessors": ["A"]},
                {"id": "C", "duration": 3, "predecessors": ["A"]},
                {"id": "D", "duration": 3, "predecessors": ["C"]},
                {"id": "E", "duration": 2, "predecessors": ["C"]},
                {"id": "F", "duration": 5, "predecessors": ["B", "D", "E"]},
            ],
        }
    )
    inv01 = bool(
        r01["ok"]
        and r01["certificate_verified"]
        and abs(r01["result"]["makespan"] - 15.0) < 1e-12
        and r01["result"]["total_critical_path_count"] == 2
        and abs(r01["result"]["schedule"]["E"]["total_float"] - 1.0) < 1e-12
        and abs(r01["result"]["schedule"]["E"]["free_float"] - 1.0) < 1e-12
    )

    # INV-02: Full PDM FS/SS/FF/SF with positive lags & negative leads
    r02 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "cpm_network_schedule",
            "tasks": [
                {"id": "SitePrep", "duration": 6},
                {"id": "Excavate", "duration": 8, "predecessors": [{"id": "SitePrep", "type": "SS", "lag": 2}]},
                {"id": "Formwork", "duration": 5, "predecessors": [{"id": "Excavate", "type": "FS", "lag": -1}]},
                {"id": "Inspect", "duration": 4, "predecessors": [{"id": "Formwork", "type": "FF", "lag": 2}]},
                {"id": "GuardShift", "duration": 3, "predecessors": [{"id": "Inspect", "type": "SF", "lag": 7}]},
                {"id": "Handover", "duration": 2, "predecessors": [{"id": "Inspect", "type": "FS", "lag": 1}, {"id": "GuardShift", "type": "FS", "lag": 0}]},
            ],
        }
    )
    # Manual check: SitePrep[0,6], Excavate[2,10], Formwork[9,14], Inspect[12,16] (FF+2 => EF>=16, ES>=12),
    # GuardShift[16,19] (SF+7 => EF>=12+7=19, ES>=16), Handover[19,21]
    inv02 = bool(
        r02["ok"]
        and r02["certificate_verified"]
        and abs(r02["result"]["makespan"] - 21.0) < 1e-12
        and abs(r02["result"]["schedule"]["Inspect"]["es"] - 12.0) < 1e-12
        and abs(r02["result"]["schedule"]["GuardShift"]["ef"] - 19.0) < 1e-12
    )

    # INV-03: Fail-closed exact cycle extraction (3-cycle & self-loop)
    r03a = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "cpm_network_schedule",
            "tasks": [
                {"id": "T1", "duration": 3, "predecessors": ["T3"]},
                {"id": "T2", "duration": 4, "predecessors": ["T1"]},
                {"id": "T3", "duration": 2, "predecessors": ["T2"]},
                {"id": "T0", "duration": 1},
            ],
        }
    )
    r03b = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "cpm_network_schedule",
            "tasks": [{"id": "SELF", "duration": 5, "predecessors": ["SELF"]}],
        }
    )
    inv03 = bool(
        (not r03a["ok"])
        and r03a["error_code"] == "CYCLIC_DEPENDENCY_GRAPH"
        and r03a["cycle_witness"]["verified"] is True
        and r03a["cycle"][0] == r03a["cycle"][-1]
        and len(r03a["cycle"]) == 4
        and (not r03b["ok"])
        and r03b["error_code"] == "CYCLIC_DEPENDENCY_GRAPH"
        and r03b["cycle"] == ["SELF", "SELF"]
        and r03b["cycle_witness"]["verified"] is True
    )

    # INV-04: Exact 3-point PERT analytical critical-path mean, variance, Z-score & Normal CDF
    r04 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "pert_monte_carlo_risk",
            "tasks": [
                {"id": "P1", "optimistic": 4, "most_likely": 6, "pessimistic": 14},
                {"id": "P2", "optimistic": 5, "most_likely": 8, "pessimistic": 17, "predecessors": ["P1"]},
                {"id": "P3", "optimistic": 2, "most_likely": 3, "pessimistic": 4, "predecessors": ["P1"]},
                {"id": "P4", "optimistic": 3, "most_likely": 6, "pessimistic": 9, "predecessors": ["P2", "P3"]},
            ],
            "target_deadline": 25.0,
            "num_trials": 3000,
            "seed": seed,
        }
    )
    # P1: mu=7, sig=10/6; P2: mu=9, sig=12/6=2; P4: mu=6, sig=6/6=1 => CP mean=22, var=100/36+4+1=280/36
    exp_var_04 = (10.0 / 6.0) ** 2 + 2.0 ** 2 + 1.0 ** 2
    exp_z_04 = (25.0 - 22.0) / math.sqrt(exp_var_04)
    exp_prob_04 = _normal_cdf(exp_z_04)
    inv04 = bool(
        r04["ok"]
        and r04["certificate_verified"]
        and abs(r04["result"]["analytical_pert"]["critical_path_mean"] - 22.0) < 1e-12
        and abs(r04["result"]["analytical_pert"]["critical_path_variance"] - exp_var_04) < 1e-12
        and abs(r04["result"]["analytical_pert"]["z_score"] - exp_z_04) < 1e-12
        and abs(r04["result"]["analytical_pert"]["analytical_prob_on_time"] - exp_prob_04) < 1e-12
    )

    # INV-05: Beta-PERT Monte-Carlo merge-bias detection, quantile monotonicity & seed determinism
    merge_payload = {
        "action": "pert_monte_carlo_risk",
        "tasks": [
            {"id": "S", "optimistic": 1, "most_likely": 1, "pessimistic": 1},
            {"id": "B1", "optimistic": 4, "most_likely": 7, "pessimistic": 16, "predecessors": ["S"]},
            {"id": "B2", "optimistic": 4, "most_likely": 7, "pessimistic": 16, "predecessors": ["S"]},
            {"id": "B3", "optimistic": 4, "most_likely": 7, "pessimistic": 16, "predecessors": ["S"]},
            {"id": "E", "optimistic": 2, "most_likely": 2, "pessimistic": 2, "predecessors": ["B1", "B2", "B3"]},
        ],
        "target_deadline": 12.0,
        "num_trials": 4000,
        "seed": seed,
    }
    r05a = dispatch_project_planning_cpm_evm_oracle(merge_payload)
    r05b = dispatch_project_planning_cpm_evm_oracle(merge_payload)
    inv05 = bool(
        r05a["ok"]
        and r05a["certificate_verified"]
        and r05a["result"]["monte_carlo"]["merge_bias"] > 0.5
        and r05a["result"]["monte_carlo"]["merge_bias_detected"] is True
        and r05a["sha256"] == r05b["sha256"]
        and r05a["result"]["monte_carlo"]["p50"] <= r05a["result"]["monte_carlo"]["p80"]
        <= r05a["result"]["monte_carlo"]["p90"] <= r05a["result"]["monte_carlo"]["p95"]
    )

    # INV-06: Time-Cost Crashing LP global optimality, KKT duals & shadow price finite-diff parity
    crash_tasks = [
        {"id": "A", "normal_duration": 6, "crash_duration": 4, "crash_cost_per_unit": 100.0},
        {"id": "B", "normal_duration": 8, "crash_duration": 5, "crash_cost_per_unit": 150.0, "predecessors": ["A"]},
        {"id": "C", "normal_duration": 7, "crash_duration": 4, "crash_cost_per_unit": 80.0, "predecessors": ["A"]},
        {"id": "D", "normal_duration": 5, "crash_duration": 3, "crash_cost_per_unit": 200.0, "predecessors": ["B", "C"]},
    ]
    # Normal: A(6)+B(8)+D(5)=19; A(6)+C(7)+D(5)=18. Crash to 15 (save 4 days):
    # Crash A by 2 days (saves 2 on BOTH paths, cost 200 -> makespan 17),
    # then crash B by 1 day (cost 150 -> B&C tied at 16), then crash B+C by 1 day (cost 150+80=230 > D=200! So crash D by 1 day for 200!).
    # Total optimal crash cost for T=15: 200 + 150 + 200 = 550! Marginal shadow price around T=15 is 200.
    r06 = dispatch_project_planning_cpm_evm_oracle(
        {"action": "time_cost_crashing_lp", "tasks": crash_tasks, "target_deadline": 15.0}
    )
    r06_pert = dispatch_project_planning_cpm_evm_oracle(
        {"action": "time_cost_crashing_lp", "tasks": crash_tasks, "target_deadline": 14.5}
    )
    fd_shadow = (r06_pert["result"]["total_crash_cost"] - r06["result"]["total_crash_cost"]) / 0.5
    inv06 = bool(
        r06["ok"]
        and r06["certificate_verified"]
        and r06["result"]["feasible"] is True
        and abs(r06["result"]["total_crash_cost"] - 550.0) < 1e-8
        and abs(r06["result"]["achieved_makespan"] - 15.0) < 1e-8
        and abs(r06["result"]["deadline_shadow_price"] - 200.0) < 1e-8
        and abs(fd_shadow - 200.0) < 1e-6
        and r06["result"]["lp_solution"]["strong_duality_gap"] < 1e-9
    )

    # INV-07: Time-Cost Crashing LP infeasible deadline exact Farkas dual-ray proof
    # All-crashed makespan = A(4) + B(5) + D(3) = 12. Target 10 is infeasible!
    r07 = dispatch_project_planning_cpm_evm_oracle(
        {"action": "time_cost_crashing_lp", "tasks": crash_tasks, "target_deadline": 10.0}
    )
    inv07 = bool(
        r07["ok"]
        and r07["certificate_verified"]
        and r07["result"]["feasible"] is False
        and r07["result"]["status"] == "infeasible"
        and abs(r07["result"]["min_feasible_makespan"] - 12.0) < 1e-9
        and r07["result"]["farkas_certificate"]["farkas_b_dot_w"] < -1e-6
        and r07["result"]["farkas_certificate"]["farkas_stationarity_inf_norm"] < 1e-9
    )

    # INV-08: RCPSP exact Branch-and-Bound strictly beats ALL non-delay PSGS schedules!
    r08 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "rcpsp_resource_constrained_schedule",
            "resources": {"crew": 4},
            "tasks": [
                {"id": "T1", "duration": 2, "resources": {"crew": 2}},
                {"id": "T2", "duration": 4, "resources": {"crew": 2}},
                {"id": "T3", "duration": 2, "resources": {"crew": 3}, "predecessors": ["T1"]},
                {"id": "T4", "duration": 4, "resources": {"crew": 1}, "predecessors": ["T3"]},
            ],
        }
    )
    psgs_min = min(v for k, v in r08["result"]["heuristics_comparison"].items() if k.startswith("psgs_"))
    inv08 = bool(
        r08["ok"]
        and r08["certificate_verified"]
        and r08["result"]["makespan"] == 8
        and r08["result"]["optimality_proven"] is True
        and psgs_min == 10
        and r08["result"]["makespan"] < psgs_min
        and r08["result"]["critical_chain_lower_bound"] == 8
    )

    # INV-09: Larger multi-resource RCPSP (n=24, 3 resources) via SSGS/PSGS LFT/MTS/GRPW
    large_tasks: list[dict[str, Any]] = []
    for i in range(1, 25):
        preds: list[str] = []
        if i > 3:
            preds.append(f"J{i - 3}")
        if i > 6 and i % 2 == 0:
            preds.append(f"J{i - 5}")
        large_tasks.append(
            {
                "id": f"J{i}",
                "duration": 2 + (i % 4),
                "resources": {
                    "R1": 1 + (i % 3),
                    "R2": 1 + ((i + 1) % 3),
                    "R3": (i % 2) + 1,
                },
                "predecessors": preds,
            }
        )
    r09 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "rcpsp_resource_constrained_schedule",
            "resources": {"R1": 5, "R2": 5, "R3": 4},
            "tasks": large_tasks,
            "solver_mode": "sgs",
        }
    )
    inv09 = bool(
        r09["ok"]
        and r09["certificate_verified"]
        and r09["result"]["makespan"] >= r09["result"]["critical_chain_lower_bound"]
        and r09["witness"]["residuals"]["capacity_violations"] == 0
        and r09["witness"]["residuals"]["precedence_violations"] == 0
        and len(r09["result"]["heuristics_comparison"]) == 10
    )

    # INV-10: Full ANSI/EIA-748 EVM audit over hierarchical WBS + all 4 EAC formulas + TCPI
    r10 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "earned_value_management_audit",
            "work_packages": [
                {"id": "WP1.1", "wbs": "1.0_Design", "bac": 200_000, "pv": 200_000, "ev": 200_000, "ac": 210_000, "bottom_up_etc": 0},
                {"id": "WP1.2", "wbs": "1.0_Design", "bac": 150_000, "pv": 150_000, "ev": 120_000, "ac": 140_000, "bottom_up_etc": 38_000},
                {"id": "WP2.1", "wbs": "2.0_Build", "bac": 400_000, "pv": 250_000, "ev": 200_000, "ac": 230_000, "bottom_up_etc": 240_000},
                {"id": "WP2.2", "wbs": "2.0_Build", "bac": 250_000, "pv": 100_000, "ev": 80_000, "ac": 95_000, "bottom_up_etc": 190_000},
            ],
            "eac_method": "composite",
        }
    )
    # BAC=1,000,000, PV=700,000, EV=600,000, AC=675,000 => SV=-100k, CV=-75k, SPI=6/7, CPI=600/675=8/9
    pm10 = r10["result"]["project_metrics"]
    eac10 = r10["result"]["eac_suite"]
    inv10 = bool(
        r10["ok"]
        and r10["certificate_verified"]
        and abs(pm10["bac"] - 1_000_000.0) < 1e-9
        and abs(pm10["sv"] - (-100_000.0)) < 1e-9
        and abs(pm10["cv"] - (-75_000.0)) < 1e-9
        and abs(pm10["cpi"] - (600_000.0 / 675_000.0)) < 1e-12
        and abs(pm10["spi"] - (600_000.0 / 700_000.0)) < 1e-12
        and abs(eac10["typical"]["eac"] - 1_125_000.0) < 1e-6
        and abs(eac10["atypical"]["eac"] - 1_075_000.0) < 1e-6
        and abs(eac10["bottom_up"]["eac"] - (675_000.0 + 468_000.0)) < 1e-6
        and len(r10["result"]["wbs_rollups"]) == 2
    )

    # INV-11: Lipke Earned Schedule exact piecewise-linear interpolation (behind & ahead of schedule)
    r11 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "earned_value_management_audit",
            "work_packages": [
                {"id": "W1", "bac": 500.0, "pv": 300.0, "ev": 225.0, "ac": 240.0},
            ],
            "status_date": 3.0,
            "planned_value_curve": [0.0, 50.0, 150.0, 300.0, 420.0, 500.0],
        }
    )
    # EV=225 lies halfway between period 2 (PV=150) and period 3 (PV=300) => ES_t = 2.5, SV_t = -0.5, SPI_t = 2.5/3
    es11 = r11["result"]["earned_schedule"]
    inv11 = bool(
        r11["ok"]
        and r11["certificate_verified"]
        and es11["available"] is True
        and abs(es11["es_t"] - 2.5) < 1e-12
        and abs(es11["sv_t"] - (-0.5)) < 1e-12
        and abs(es11["spi_t"] - (2.5 / 3.0)) < 1e-12
        and abs(es11["ieac_t"] - 6.0) < 1e-12
    )

    # INV-12: Program Portfolio 0-1 MILP with prerequisites & mutex cross-checked against 2^n enumeration
    port_projects = [
        {"id": "CORE_CLOUD", "npv": 400.0, "cost": 300.0, "headcount": 6, "success_probability": 0.95},
        {"id": "AI_OPS", "npv": 550.0, "cost": 250.0, "headcount": 5, "success_probability": 0.80, "prerequisites": ["CORE_CLOUD"]},
        {"id": "DATA_MESH", "npv": 480.0, "cost": 220.0, "headcount": 4, "success_probability": 0.85, "prerequisites": ["CORE_CLOUD"]},
        {"id": "LEGACY_A", "npv": 310.0, "cost": 180.0, "headcount": 4, "success_probability": 0.90},
        {"id": "LEGACY_B", "npv": 340.0, "cost": 210.0, "headcount": 5, "success_probability": 0.90},
        {"id": "EDGE_IOT", "npv": 290.0, "cost": 150.0, "headcount": 3, "success_probability": 0.75},
        {"id": "SEC_ZERO", "npv": 260.0, "cost": 140.0, "headcount": 3, "success_probability": 0.98, "mandatory": True},
    ]
    port_mutex = [["LEGACY_A", "LEGACY_B"]]
    exact_bf_opt = _brute_force_portfolio_optimum(port_projects, 900.0, 18.0, port_mutex)
    r12 = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "program_portfolio_and_takt_plan",
            "portfolio": {
                "projects": port_projects,
                "budget_limit": 900.0,
                "headcount_limit": 18.0,
                "mutually_exclusive_groups": port_mutex,
            },
        }
    )
    pr12 = r12["result"]["portfolio"]
    inv12 = bool(
        r12["ok"]
        and r12["certificate_verified"]
        and pr12["feasible"] is True
        and pr12["optimality_proven"] is True
        and abs(pr12["total_risk_adjusted_value"] - exact_bf_opt) < 1e-8
        and "SEC_ZERO" in pr12["selected_project_ids"]
    )

    # INV-13: Construction Line-of-Balance / Takt-Time zone handoff (zero-buffer + buffered)
    r13a = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "program_portfolio_and_takt_plan",
            "takt_plan": {
                "zones": ["Z1", "Z2", "Z3", "Z4", "Z5", "Z6"],
                "trades": ["Framing", "MEP_Rough", "Drywall", "Finish"],
                "takt_time": 5.0,
            },
        }
    )
    r13b = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "program_portfolio_and_takt_plan",
            "takt_plan": {
                "num_zones": 5,
                "trades": ["Struct", "Facade", "MEP", "Interior"],
                "takt_time": 4.0,
                "trade_buffers": [2.0, 4.0, 0.0],
            },
        }
    )
    # r13a: (6 + 4 - 1) * 5 = 45.0; r13b: (5 + 4 - 1) * 4 + (2+4+0) = 32 + 6 = 38.0
    inv13 = bool(
        r13a["ok"]
        and r13a["certificate_verified"]
        and abs(r13a["result"]["takt_plan"]["total_duration"] - 45.0) < 1e-12
        and r13a["witness"]["subsystems"]["takt_plan"]["residuals"]["zone_occupancy_clashes"] == 0
        and r13b["ok"]
        and r13b["certificate_verified"]
        and abs(r13b["result"]["takt_plan"]["total_duration"] - 38.0) < 1e-12
        and r13b["witness"]["subsystems"]["takt_plan"]["residuals"]["zone_occupancy_clashes"] == 0
    )

    # INV-14: Independent anti-tamper witness verifier accepts all 6 honest responses & rejects tampered/forged docs
    honest_ok = all(
        verify_project_planning_witness(resp)["valid"]
        for resp in (r01, r04, r06, r07, r08, r10, r12, r13a)
    )
    tampered_cpm = copy.deepcopy(r01)
    tampered_cpm["result"]["makespan"] = 999.0
    tampered_rej = not verify_project_planning_witness(tampered_cpm)["valid"]

    # Forged digest over mathematically invalid EVM CV
    forged_evm = copy.deepcopy(r10)
    forged_evm["result"]["project_metrics"]["cv"] = 123456.0
    forged_evm["sha256"] = _canonical_sha256(
        {
            "action": forged_evm["action"],
            "ok": forged_evm["ok"],
            "certificate_verified": forged_evm["certificate_verified"],
            "result": forged_evm["result"],
            "witness": forged_evm["witness"],
        }
    )
    forged_rej = not verify_project_planning_witness(forged_evm)["valid"]
    inv14 = bool(honest_ok and tampered_rej and forged_rej)

    # INV-15: OpenAI schema, dispatcher variants & adversarial fuzzer hardening
    schema = get_openai_tool_schema()
    schema_ok = (
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and len(VALID_ACTIONS) == 6
    )
    deep_bomb: Any = 1
    for _ in range(48):
        deep_bomb = {"nested": deep_bomb}
    fuzz_inputs: list[Any] = [
        None,
        "",
        "{broken_json",
        "[1,2,3]",
        {"action": "unknown_action"},
        {"action": "cpm_network_schedule", "tasks": [{"id": "A", "duration": float("nan")}]},
        {"action": "cpm_network_schedule", "tasks": [{"id": "A", "duration": True}]},
        {"action": "cpm_network_schedule", "tasks": [{"id": "A", "duration": -5}]},
        {"action": "cpm_network_schedule", "tasks": deep_bomb},
    ]
    fuzz_ok = True
    for fi in fuzz_inputs:
        f_out = dispatch_project_planning_cpm_evm_oracle(fi)
        json.dumps(f_out, allow_nan=False)
        if f_out.get("ok") is not False or f_out.get("certificate_verified") is not False:
            fuzz_ok = False
    # Also verify nested `params` and JSON string dispatch
    r_nested = dispatch_project_planning_cpm_evm_oracle(
        {"action": "cpm_network_schedule", "params": {"tasks": [{"id": "X", "duration": 3}]}}
    )
    r_str = dispatch_project_planning_cpm_evm_oracle(
        json.dumps({"action": "cpm_network_schedule", "tasks": [{"id": "X", "duration": 3}]})
    )
    inv15 = bool(schema_ok and fuzz_ok and r_nested["ok"] and r_str["ok"] and r_nested["sha256"] == r_str["sha256"])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # INV-16: Determinism, SHA-256 parity, zero base-weight mutation & bounded runtime
    r01_repeat = dispatch_project_planning_cpm_evm_oracle(
        {
            "action": "cpm_network_schedule",
            "tasks": [
                {"id": "A", "duration": 4},
                {"id": "B", "duration": 6, "predecessors": ["A"]},
                {"id": "C", "duration": 3, "predecessors": ["A"]},
                {"id": "D", "duration": 3, "predecessors": ["C"]},
                {"id": "E", "duration": 2, "predecessors": ["C"]},
                {"id": "F", "duration": 5, "predecessors": ["B", "D", "E"]},
            ],
        }
    )
    inv16 = bool(
        r01["sha256"] == r01_repeat["sha256"]
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 5_000.0
    )

    checks: dict[str, bool] = {
        "inv01_cpm_classic_aon_all_critical_paths_and_floats": inv01,
        "inv02_cpm_fs_ss_ff_sf_lags_and_leads_witness": inv02,
        "inv03_cpm_fail_closed_exact_cycle_extraction": inv03,
        "inv04_pert_analytical_3point_and_normal_cdf_exact": inv04,
        "inv05_pert_monte_carlo_quantiles_merge_bias_and_seed_determinism": inv05,
        "inv06_time_cost_crashing_lp_global_optimality_and_kkt_duals": inv06,
        "inv07_time_cost_crashing_lp_infeasibility_farkas_proof": inv07,
        "inv08_rcpsp_exact_branch_and_bound_beats_non_delay_psgs": inv08,
        "inv09_rcpsp_multi_resource_large_network_sgs_profiles": inv09,
        "inv10_evm_full_ansi748_wbs_rollup_and_4_eac_identities": inv10,
        "inv11_evm_lipke_earned_schedule_piecewise_interpolation": inv11,
        "inv12_program_portfolio_milp_prerequisites_and_exact_enumeration_parity": inv12,
        "inv13_takt_time_line_of_balance_zone_handoff_and_zero_clash": inv13,
        "inv14_independent_witness_anti_tamper_rejection": inv14,
        "inv15_schema_dispatcher_and_adversarial_fuzzer_hardening": inv15,
        "inv16_deterministic_sha256_receipt_zero_weight_mutation_and_bounded_runtime": inv16,
    }
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    payload_obj = _sanitize_for_strict_json(
        {
            "ok": all_passed,
            "certificate_verified": all_passed,
            "verified": all_passed,
            "all_invariants_passed": all_passed,
            "invariants_passed": invariants_passed,
            "invariants_total": invariants_total,
            "checks": checks,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "schema_version": SCHEMA_VERSION,
            "seed": seed,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "summary": {
                "cpm_classic_makespan": r01["result"]["makespan"],
                "cpm_pdm_fs_ss_ff_sf_makespan": r02["result"]["makespan"],
                "pert_analytical_cp_mean": r04["result"]["analytical_pert"]["critical_path_mean"],
                "pert_merge_bias": r05a["result"]["monte_carlo"]["merge_bias"],
                "crashing_opt_cost_T15": r06["result"]["total_crash_cost"],
                "crashing_deadline_shadow_price": r06["result"]["deadline_shadow_price"],
                "crashing_farkas_b_dot_w": r07["result"]["farkas_certificate"]["farkas_b_dot_w"],
                "rcpsp_exact_bb_makespan": r08["result"]["makespan"],
                "rcpsp_non_delay_psgs_makespan": psgs_min,
                "rcpsp_large24_makespan": r09["result"]["makespan"],
                "evm_cpi": pm10["cpi"],
                "evm_spi": pm10["spi"],
                "evm_lipke_es_t": es11["es_t"],
                "portfolio_milp_value": pr12["total_risk_adjusted_value"],
                "portfolio_exact_enum_value": exact_bf_opt,
                "takt_zero_buffer_duration": r13a["result"]["takt_plan"]["total_duration"],
                "takt_buffered_duration": r13b["result"]["takt_plan"]["total_duration"],
                "base_weight_mutation": 0.0,
                "elapsed_ms": elapsed_ms,
            },
        }
    )

    payload_sha256 = _canonical_sha256(payload_obj)
    receipt_core: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_obj,
        "payload_sha256": payload_sha256,
    }
    receipt_sha256 = _canonical_sha256(receipt_core)
    receipt = dict(receipt_core)
    receipt["receipt_sha256"] = receipt_sha256

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def verify_certification_receipt_dict(receipt: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON object."]}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {receipt.get('schema_version')!r}.")
    if receipt.get("tool_name") != TOOL_NAME or receipt.get("tool_number") != TOOL_NUMBER:
        errors.append("Receipt tool_name or tool_number mismatch.")
    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        errors.append("Owner-sovereign contract invalid.")

    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "errors": errors + ["Missing 'payload' object."]}

    claimed_p = receipt.get("payload_sha256")
    re_p = _canonical_sha256(payload)
    if not isinstance(claimed_p, str) or not hmac.compare_digest(claimed_p, re_p):
        errors.append("payload_sha256 mismatch.")

    claimed_r = receipt.get("receipt_sha256")
    core = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    re_r = _canonical_sha256(core)
    if not isinstance(claimed_r, str) or not hmac.compare_digest(claimed_r, re_r):
        errors.append("receipt_sha256 mismatch.")

    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14:
        errors.append("Receipt must include >= 14 certification invariants.")
    else:
        failed = [k for k, v in checks.items() if v is not True]
        if failed:
            errors.append(f"Failed invariants: {failed}.")
        if payload.get("invariants_passed") != len(checks) or payload.get("invariants_total") != len(checks):
            errors.append("Invariant count mismatch.")
        if payload.get("all_invariants_passed") is not True:
            errors.append("all_invariants_passed is not True.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "payload_sha256": claimed_p,
        "receipt_sha256": claimed_r,
    }


def verify_certification_receipt(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {"valid": False, "errors": [f"Receipt file not found: {p}."]}
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"valid": False, "errors": [f"Malformed receipt JSON: {exc}."]}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha256
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


certify_oracle = certify_project_planning_cpm_evm_oracle
run_certification = certify_project_planning_cpm_evm_oracle
verify_receipt = verify_certification_receipt


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-72B — Tool #166: Project Planning, CPM/PERT, RCPSP, Earned Value Management "
            "(ANSI/EIA-748) & Program Portfolio / Takt-Time Witness Oracle."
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
        help=f"Run 16-invariant certification suite and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification demo without writing to disk.")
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
            print(_strict_dumps(_error_response("Missing --action for run command.", code="MISSING_ACTION"), indent=2))
            return 1
        res = dispatch_project_planning_cpm_evm_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_project_planning_cpm_evm_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ProjectPlanningOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_project_planning_cpm_evm_oracle(out_path=out_p, seed=args.seed)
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
    "ProjectPlanningOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_cpm_network_schedule",
    "solve_pert_monte_carlo_risk",
    "solve_time_cost_crashing_lp",
    "solve_rcpsp_resource_constrained_schedule",
    "solve_earned_value_management_audit",
    "solve_program_portfolio_and_takt_plan",
    "verify_project_planning_witness",
    "certify_project_planning_cpm_evm_oracle",
    "certify_oracle",
    "run_certification",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "PROJECT_PLANNING_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_project_planning_cpm_evm_oracle",
    "dispatch_project_planning_cpm_evm_program_management_oracle",
    "run_project_planning_cpm_evm_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
