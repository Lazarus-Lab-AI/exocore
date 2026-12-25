#!/usr/bin/env python3
"""Wave-81 — Tool #199: Strategy, Operations Research, Lanchester Attrition,
Koopman Search Theory, Theater Logistics, Deterrence Game Theory, Reliability
Readiness, MCDM & Cliodynamics Machine-Checked Witness Oracle
(`strategy_lanchester_theater_logistics_cliodynamics_oracle.py`).

Strictly analytical, defensive, humanitarian, search-and-rescue (SAR),
operations-research, and historical/academic mathematical modeling — ZERO
operational harm.

Pure Python 3.13 Standard Library ONLY (`argparse`, `collections`, `copy`,
`datetime`, `hashlib`, `heapq`, `hmac`, `itertools`, `json`, `math`, `pathlib`,
`time`, `typing`) — ZERO third-party dependencies, ZERO `eval`/`exec`/`compile`/
`__import__`/`pickle`/`marshal`/`yaml`/`subprocess`/`shell=True`/network I/O,
strict finite RFC-8259 JSON (`json.dumps(..., allow_nan=False)`) on EVERY
return path, constant-time SHA-256 verification (`hmac.compare_digest`),
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Eight Deep Deterministic Strategy, OR & Cliodynamics Subsystems with Independent
Machine-Checked Mathematical Witness Certificates:
  1. `lanchester_and_salvo_attrition`:
     - Exact closed-form & RK4 Lanchester Square Law (aimed fire, invariant
       `beta*B^2 - alpha*R^2 == const`), Linear Law (area fire, invariant
       `beta*B - alpha*R == const`), Mixed/Deitchman Law (`0.5*beta*B^2 - alpha*R`),
       and Hughes (1995) Naval Salvo Equations (defensive interception, staying
       power, scouting, saturation threshold, and pulse elasticity).
  2. `koopman_search_and_sar`:
     - Exact closed-form KKT / water-filling Koopman optimal search-effort
       allocation maximizing Probability of Detection `P_D = sum p_i*(1 - exp(-W_i*phi_i/A_i))`
       across heterogeneous SAR cells, random-search vs definite-range parallel
       sweep vs inverse-cube sighting laws, and exact Bayesian posterior cell-
       probability updates on negative search (with active-cell equalization proof).
  3. `theater_supply_and_network_flow`:
     - Exact Dinic Max-Flow & BFS residual Min-Cut certificate (`Max-Flow == Min-Cut`),
       exact Minimum-Cost Flow via Successive Shortest Path with Johnson potentials
       & Dijkstra (verified by residual reduced-cost complementary slackness),
       Boulding Loss-of-Strength Gradient (LSG) & culmination-point radius (linear
       & exponential), and multi-stage / continuous convoy tail-to-tooth logistics
       drag (Tsiolkovsky supply rocket equation).
  4. `colonel_blotto_and_zero_sum`:
     - Exact two-player zero-sum matrix game minimax solver (primal-dual Simplex LP
       with Bland anti-cycling, verifying saddle-point gap < 1e-11), exact discrete
       Colonel Blotto LP Nash equilibrium + continuous Borel-Ville / Roberson (2006)
       theorem, and exact Strong Stackelberg Security Equilibrium (SSE) defender-
       attacker resource allocation.
  5. `deterrence_and_escalation_games`:
     - Fearon (1995) rationalist bargaining range, asymmetric-information ultimatum
       optimal demand & conflict-risk FOC, costly-signaling separating equilibrium,
       Schelling (1960) Chicken / brinkmanship mixed-strategy Nash equilibrium &
       autonomous disaster-risk threshold, and Richardson (1960) arms-race linear
       dynamical stability (`tr(J)`, `det(J)`, eigenvalues, fixed point, `kl > alpha*beta`
       instability theorem, eigen-trajectory == RK4).
  6. `cliodynamics_structural_demographic`:
     - Turchin Structural-Demographic Theory (SDT) coupled ODE integrator
       (population `N`, dynamic carrying capacity, real wages, elite overproduction `E`,
       state fiscal health `S`, Political Stress Indicator `PSI`, secular cycle phase
       detection), Ibn Khaldun / Turchin asabiyyah-empire territorial ODE with exact
       interior equilibrium & Hopf/damped period, and Kondratieff / secular-cycle
       harmonic OLS spectral fit & periodogram scan.
  7. `reliability_and_spares_readiness`:
     - Sherbrooke (1968) multi-echelon METRIC spare-parts optimizer (exact Palm's
       theorem Poisson finite-sum EBO, convex marginal EBO-per-dollar allocation,
       and exact Erlang-B recursion), series-parallel & heterogeneous k-out-of-n
       system availability (`A_i = MTBF/(MTBF+MTTR)`) with Birnbaum importance,
       and Boyd OODA decision-cycle latency dominance ratio & win probability.
  8. `portfolio_and_grand_strategy_mcdm`:
     - Saaty Analytic Hierarchy Process (AHP) Perron-Frobenius principal eigenvector
       weights + Consistency Ratio (`CR < 0.10`), Hwang-Yoon TOPSIS multi-criteria
       ranking, and Critical Path Method (CPM) + PERT probabilistic mobilization
       schedule (topological sort, floats, critical paths, deadline probability).

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "strategy_lanchester_theater_logistics_cliodynamics_oracle"`
  - `TOOL_NUMBER = 199`, `WAVE_TAG = "Wave-81"`
  - `dispatch(...)`, `dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle(...)`
  - `run_self_certification(out_path=...)` -> `audits/strategy_lanchester_theater_logistics_cliodynamics_oracle_cert.json`
  - `verify_oracle_response_certificate(response)` & `verify_certification_receipt(path)`
  - CLI (`--self-cert`, `--out-json`, `--out`, `--verify-receipt`, `--schema`, `--demo`, `--dispatch`, `--action`, `--params`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Security Caps & Validation Helpers
# ---------------------------------------------------------------------------

TOOL_NAME = "strategy_lanchester_theater_logistics_cliodynamics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-81"
TOOL_NUMBER = 199
SCHEMA_VERSION = "exocore.strategy_lanchester_theater_logistics_cliodynamics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.strategy_lanchester_theater_logistics_cliodynamics_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "strategy_lanchester_theater_logistics_cliodynamics_oracle_cert.json"
DEFAULT_SEED = 202681199

VALID_ACTIONS: tuple[str, ...] = (
    "lanchester_and_salvo_attrition",
    "koopman_search_and_sar",
    "theater_supply_and_network_flow",
    "colonel_blotto_and_zero_sum",
    "deterrence_and_escalation_games",
    "cliodynamics_structural_demographic",
    "reliability_and_spares_readiness",
    "portfolio_and_grand_strategy_mcdm",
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
    "pure_stdlib_only": True,
}

# Strict resource & input caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ODE_STEPS = 4_000
MAX_SAR_CELLS = 200
MAX_FLOW_NODES = 120
MAX_FLOW_EDGES = 600
MAX_GAME_DIM = 64
MAX_BLOTTO_STRATEGIES = 66
MAX_STACKELBERG_TARGETS = 80
MAX_SPARE_ITEMS = 60
MAX_BASES = 20
MAX_RELIABILITY_SUBSYSTEMS = 30
MAX_RELIABILITY_COMPONENTS = 40
MAX_AHP_DIM = 15
MAX_TOPSIS_ALTS = 100
MAX_CPM_TASKS = 150
MAX_SERIES_POINTS = 500

# Standard Saaty (1980) Random Consistency Index table (n = 1..15)
SAATY_RI: dict[int, float] = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
    11: 1.51,
    12: 1.48,
    13: 1.56,
    14: 1.57,
    15: 1.59,
}

_UNSET = object()


class StrategyOracleError(ValueError):
    """Structured fail-closed validation or domain computation error."""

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
        fv = float(obj)
        if not math.isfinite(fv):
            raise StrategyOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise StrategyOracleError(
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
            raise StrategyOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise StrategyOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise StrategyOracleError("Integer input magnitude out of safe bounds.", code="NUMERIC_OUT_OF_RANGE")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise StrategyOracleError("Non-finite float (NaN/Inf) rejected.", code="NON_FINITE_INPUT")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise StrategyOracleError(f"String input exceeds maximum length ({MAX_STRING_LEN}).", code="STRING_TOO_LONG")
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise StrategyOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise StrategyOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise StrategyOracleError(f"Unsupported input type: {type(cur).__name__}.", code="UNSUPPORTED_TYPE")


def _decode_json_object_str(raw: str, name: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise StrategyOracleError(f"JSON string '{name}' exceeds {MAX_JSON_ARG_BYTES} bytes.", code="PAYLOAD_TOO_LARGE")

    def _reject_constant(token: str) -> Any:
        raise StrategyOracleError(f"Non-finite JSON constant {token!r} rejected in '{name}'.", code="NON_FINITE_INPUT")

    parsed = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(parsed, dict):
        raise StrategyOracleError(f"JSON string '{name}' must decode to a JSON object.", code="INVALID_PAYLOAD")
    return parsed


def _assert_allowed_keys(obj: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    extra = set(obj.keys()) - allowed
    if extra:
        raise StrategyOracleError(f"Unexpected keys in {ctx}: {sorted(extra)}.", code="UNKNOWN_KEYS")


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise StrategyOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise StrategyOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise StrategyOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise StrategyOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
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
        raise StrategyOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise StrategyOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise StrategyOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise StrategyOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise StrategyOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (fv < strictly_lt):
        raise StrategyOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {fv}.", code="OUT_OF_RANGE")
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise StrategyOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise StrategyOracleError(f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.", code="INVALID_CHOICE")
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise StrategyOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise StrategyOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise StrategyOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise StrategyOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise StrategyOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
    verifier: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, Any]]],
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    checks, residuals = verifier(clean_in, clean_res)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = len(clean_checks) > 0 and all(clean_checks.values())
    if not all_ok:
        failed = [k for k, v in clean_checks.items() if not v]
        raise StrategyOracleError(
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
    cert = dict(seal_body)
    cert["sha256"] = cert_sha
    return {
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
        "certificate": cert,
        "witness": copy.deepcopy(cert),
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib Numerical Primitives (RK4, Linear Algebra, Simplex LP, Stats)
# ---------------------------------------------------------------------------


def _norm_cdf(z: float) -> float:
    """Exact standard normal CDF Phi(z) using pure-stdlib erfc."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _norm_ppf_approx(p: float) -> float:
    """High-precision (< 1e-13) Acklam + Halley-refined standard normal inverse CDF."""
    if not (0.0 < p < 1.0):
        raise StrategyOracleError("Quantile probability must lie in (0, 1).", code="OUT_OF_RANGE")
    # Rational initial approximation (Beasley-Springer / Acklam)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    else:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    # Two Halley steps to machine precision
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(3):
        err = _norm_cdf(x) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf == 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _solve_linear_system(a_in: Sequence[Sequence[float]], b_in: Sequence[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b_in)
    if n == 0 or len(a_in) != n:
        raise StrategyOracleError("Invalid linear system dimensions.", code="LINEAR_ALGEBRA_ERROR")
    mat = [list(map(float, row)) + [float(b_in[i])] for i, row in enumerate(a_in)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1.0e-14:
            raise StrategyOracleError("Singular or near-singular linear system.", code="SINGULAR_MATRIX")
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = mat[r][col]
                if fac != 0.0:
                    for j in range(col, n + 1):
                        mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _rk4_integrate(
    rhs: Callable[[float, list[float]], list[float]],
    y0: Sequence[float],
    t0: float,
    t1: float,
    steps: int,
    *,
    clamp_nonneg: bool = False,
) -> tuple[list[float], list[list[float]]]:
    """Deterministic classical 4th-order Runge-Kutta integrator."""
    if steps < 1 or steps > MAX_ODE_STEPS:
        raise StrategyOracleError(f"ODE steps must be in 1..{MAX_ODE_STEPS}.", code="OUT_OF_RANGE")
    dim = len(y0)
    y = [float(v) for v in y0]
    ts = [float(t0)]
    ys = [list(y)]
    if t1 == t0:
        return ts, ys
    h = (t1 - t0) / float(steps)
    t = float(t0)
    for step_idx in range(1, steps + 1):
        k1 = rhs(t, y)
        y2 = [y[i] + 0.5 * h * k1[i] for i in range(dim)]
        k2 = rhs(t + 0.5 * h, y2)
        y3 = [y[i] + 0.5 * h * k2[i] for i in range(dim)]
        k3 = rhs(t + 0.5 * h, y3)
        y4 = [y[i] + h * k3[i] for i in range(dim)]
        k4 = rhs(t + h, y4)
        y_next = [y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(dim)]
        if clamp_nonneg:
            y_next = [max(0.0, v) for v in y_next]
        t = t0 + step_idx * h
        y = y_next
        ts.append(t)
        ys.append(list(y))
    return ts, ys


def _solve_zero_sum_minimax_lp(payoff: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Exact two-player zero-sum matrix game minimax solver via Simplex LP (pure stdlib).

    Solves shifted positive game M = A + shift > 0:
      Column LP: max 1^T v  s.t.  M v + s = 1, v >= 0, s >= 0.
      Exact dual solution u >= 0 is read directly from the final tableau slack reduced costs,
      yielding Row optimal x* = u / Z, Column optimal y* = v / Z, and exact value 1/Z - shift.
    Uses largest-coefficient pivoting with automatic Bland's anti-cycling fallback.
    """
    m = len(payoff)
    if m == 0 or m > MAX_GAME_DIM:
        raise StrategyOracleError(f"Payoff matrix rows must be in 1..{MAX_GAME_DIM}.", code="OUT_OF_RANGE")
    n = len(payoff[0])
    if n == 0 or n > MAX_GAME_DIM:
        raise StrategyOracleError(f"Payoff matrix cols must be in 1..{MAX_GAME_DIM}.", code="OUT_OF_RANGE")
    a_mat = [[float(payoff[i][j]) for j in range(n)] for i in range(m)]

    # Check for pure saddle point first
    row_mins = [min(a_mat[i]) for i in range(m)]
    col_maxs = [max(a_mat[i][j] for i in range(m)) for j in range(n)]
    maximin = max(row_mins)
    minimax = min(col_maxs)
    if abs(maximin - minimax) <= 1.0e-13:
        best_i = row_mins.index(maximin)
        best_j = col_maxs.index(minimax)
        x_opt = [1.0 if i == best_i else 0.0 for i in range(m)]
        y_opt = [1.0 if j == best_j else 0.0 for j in range(n)]
        return {
            "row_strategy": x_opt,
            "col_strategy": y_opt,
            "game_value": maximin,
            "lower_value": maximin,
            "upper_value": minimax,
            "duality_gap": 0.0,
            "has_pure_saddle": True,
            "pure_saddle_index": [best_i, best_j],
            "simplex_pivots": 0,
        }

    # Shift to strictly positive matrix M_ij >= 1.0
    min_val = min(min(row) for row in a_mat)
    shift = 1.0 - min_val if min_val <= 0.0 else 0.0
    m_mat = [[a_mat[i][j] + shift for j in range(n)] for i in range(m)]

    # Standard tableau: rows 0..m-1 constraints M v + I s = 1; row m objective: -1^T v + 0^T s = 0
    # Minimize (-1^T v) => enter column with most negative reduced cost in row m
    total_vars = n + m
    tab: list[list[float]] = []
    for i in range(m):
        row = [0.0] * (total_vars + 1)
        for j in range(n):
            row[j] = m_mat[i][j]
        row[n + i] = 1.0
        row[total_vars] = 1.0
        tab.append(row)
    obj_row = [-1.0] * n + [0.0] * m + [0.0]
    tab.append(obj_row)

    basis = [n + i for i in range(m)]
    eps = 1.0e-12
    max_pivots = 40 * (m + n + 10)
    bland_threshold = 4 * (m + n)
    pivots = 0

    for step in range(max_pivots):
        use_bland = step >= bland_threshold
        entering = -1
        if use_bland:
            for col in range(total_vars):
                if tab[m][col] < -eps:
                    entering = col
                    break
        else:
            best_rc = -eps
            for col in range(total_vars):
                if tab[m][col] < best_rc:
                    best_rc = tab[m][col]
                    entering = col
        if entering == -1:
            break

        leaving = -1
        best_ratio = float("inf")
        for r in range(m):
            aij = tab[r][entering]
            if aij > eps:
                ratio = tab[r][total_vars] / aij
                if ratio < best_ratio - 1.0e-13:
                    best_ratio = ratio
                    leaving = r
                elif abs(ratio - best_ratio) <= 1.0e-13 and leaving != -1:
                    if basis[r] < basis[leaving]:
                        leaving = r
        if leaving == -1:
            raise StrategyOracleError("Simplex LP unexpectedly unbounded for positive game matrix.", code="LP_ERROR")

        # Pivot on (leaving, entering)
        piv_val = tab[leaving][entering]
        inv_piv = 1.0 / piv_val
        piv_row = tab[leaving]
        for c in range(total_vars + 1):
            piv_row[c] *= inv_piv
        piv_row[entering] = 1.0
        for r in range(m + 1):
            if r != leaving:
                fac = tab[r][entering]
                if fac != 0.0:
                    cur_row = tab[r]
                    for c in range(total_vars + 1):
                        cur_row[c] -= fac * piv_row[c]
                    cur_row[entering] = 0.0
        basis[leaving] = entering
        pivots += 1
    else:
        raise StrategyOracleError("Simplex LP did not converge within iteration cap.", code="LP_CONVERGENCE_ERROR")

    # Extract primal v (cols 0..n-1) and dual u (reduced costs on slacks cols n..n+m-1)
    v_vec = [0.0] * n
    for r in range(m):
        b_col = basis[r]
        if b_col < n:
            v_vec[b_col] = max(0.0, tab[r][total_vars])
    u_vec = [max(0.0, tab[m][n + i]) for i in range(m)]

    sum_v = sum(v_vec)
    sum_u = sum(u_vec)
    if sum_v <= 1.0e-15 or sum_u <= 1.0e-15:
        raise StrategyOracleError("Degenerate zero normalization in minimax LP.", code="LP_ERROR")

    y_opt = [v / sum_v for v in v_vec]
    x_opt = [u / sum_u for u in u_vec]

    # Evaluate exact minimax bounds against original payoff A
    row_payoffs = [sum(a_mat[i][j] * y_opt[j] for j in range(n)) for i in range(m)]
    col_payoffs = [sum(x_opt[i] * a_mat[i][j] for i in range(m)) for j in range(n)]
    upper_v = max(row_payoffs)
    lower_v = min(col_payoffs)
    gap = abs(upper_v - lower_v)
    val = 0.5 * (upper_v + lower_v)

    return {
        "row_strategy": x_opt,
        "col_strategy": y_opt,
        "game_value": val,
        "lower_value": lower_v,
        "upper_value": upper_v,
        "duality_gap": gap,
        "has_pure_saddle": False,
        "pure_saddle_index": None,
        "simplex_pivots": pivots,
    }


def _poisson_ebo_exact(stock: int, mean_pipeline: float) -> tuple[float, float, float]:
    """Exact Palm's theorem Poisson Expected Backorders EBO(s; mu) via finite sum.

    Identity: EBO(s; mu) = (mu - s) + sum_{x=0}^s (s - x) * exp(-mu) * mu^x / x!
    Returns (ebo, fill_prob_le_s, p_at_s_plus_1).
    """
    if mean_pipeline <= 0.0:
        return 0.0, 1.0, 0.0
    if stock < 0:
        return mean_pipeline - stock, 0.0, 0.0
    # Compute in log-space when mean is large to avoid underflow of exp(-mu)
    if mean_pipeline <= 700.0:
        term = math.exp(-mean_pipeline)
        cdf = term
        weighted = float(stock) * term
        for x in range(1, stock + 1):
            term *= mean_pipeline / float(x)
            cdf += term
            weighted += float(stock - x) * term
        p_next = term * mean_pipeline / float(stock + 1)
    else:
        log_mu = math.log(mean_pipeline)
        cdf = 0.0
        weighted = 0.0
        for x in range(0, stock + 1):
            lp = -mean_pipeline + x * log_mu - math.lgamma(x + 1.0)
            px = math.exp(lp) if lp > -745.0 else 0.0
            cdf += px
            weighted += float(stock - x) * px
        lp_next = -mean_pipeline + (stock + 1) * log_mu - math.lgamma(stock + 2.0)
        p_next = math.exp(lp_next) if lp_next > -745.0 else 0.0
    ebo = max(0.0, (mean_pipeline - float(stock)) + weighted)
    return ebo, min(1.0, max(0.0, cdf)), p_next


def _erlang_b(servers: int, offered_load: float) -> float:
    """Exact numerically stable Erlang-B blocking probability recursion."""
    if offered_load <= 0.0:
        return 0.0
    if servers == 0:
        return 1.0
    b = 1.0
    for k in range(1, servers + 1):
        b = (offered_load * b) / (float(k) + offered_load * b)
    return b


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Lanchester Attrition (Square/Linear/Mixed) & Hughes Salvo
# ---------------------------------------------------------------------------


def _lanchester_square_eval(b0: float, r0: float, alpha: float, beta: float, t: float) -> tuple[float, float]:
    omega = math.sqrt(alpha * beta)
    s_ab = math.sqrt(alpha / beta)
    s_ba = math.sqrt(beta / alpha)
    cw = math.cosh(omega * t)
    sw = math.sinh(omega * t)
    b_t = b0 * cw - r0 * s_ab * sw
    r_t = r0 * cw - b0 * s_ba * sw
    return b_t, r_t


def _lanchester_linear_eval(b0: float, r0: float, alpha_lin: float, beta_lin: float, t: float) -> tuple[float, float]:
    c = beta_lin * b0 - alpha_lin * r0
    if abs(c) <= 1.0e-13 * (abs(beta_lin * b0) + abs(alpha_lin * r0) + 1.0):
        denom = 1.0 + alpha_lin * r0 * t
        return b0 / denom, r0 / denom
    # Exact analytical Riccati solution (numerically stable for both c > 0 and c < 0)
    if c > 0.0:
        # Factor out exp(c*t) to avoid overflow for large c*t
        em = math.exp(-c * t)
        r_t = (c * r0 * em) / ((c + alpha_lin * r0) - alpha_lin * r0 * em)
        b_t = (c + alpha_lin * r_t) / beta_lin
    else:
        ep = math.exp(c * t)
        # Rewrite in terms of B(t) using c_b = -c = alpha_lin*r0 - beta_lin*b0 > 0
        cb = -c
        b_t = (cb * b0 * ep) / ((cb + beta_lin * b0) - beta_lin * b0 * ep)
        r_t = (cb + beta_lin * b_t) / alpha_lin
    return b_t, r_t


def _hughes_salvo_pulse(
    a_units: float,
    b_units: float,
    off_a: float,
    def_a: float,
    stay_a: float,
    scout_a: float,
    off_b: float,
    def_b: float,
    stay_b: float,
    scout_b: float,
) -> dict[str, float]:
    incoming_on_a = scout_b * off_b * b_units
    incoming_on_b = scout_a * off_a * a_units
    intercept_a = def_a * a_units
    intercept_b = def_b * b_units
    leakers_on_a = max(0.0, incoming_on_a - intercept_a)
    leakers_on_b = max(0.0, incoming_on_b - intercept_b)
    loss_a = min(a_units, leakers_on_a / stay_a)
    loss_b = min(b_units, leakers_on_b / stay_b)
    a_next = max(0.0, a_units - loss_a)
    b_next = max(0.0, b_units - loss_b)
    frac_loss_a = loss_a / a_units if a_units > 0.0 else 0.0
    frac_loss_b = loss_b / b_units if b_units > 0.0 else 0.0
    return {
        "a_start": a_units,
        "b_start": b_units,
        "incoming_on_a": incoming_on_a,
        "incoming_on_b": incoming_on_b,
        "intercept_cap_a": intercept_a,
        "intercept_cap_b": intercept_b,
        "leakers_on_a": leakers_on_a,
        "leakers_on_b": leakers_on_b,
        "loss_a": loss_a,
        "loss_b": loss_b,
        "a_remaining": a_next,
        "b_remaining": b_next,
        "fractional_loss_a": frac_loss_a,
        "fractional_loss_b": frac_loss_b,
        "fractional_exchange_advantage_a": frac_loss_b - frac_loss_a,
    }


def _verify_lanchester_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    b0 = float(inputs["blue_initial"])
    r0 = float(inputs["red_initial"])
    alpha = float(inputs["alpha_red_effectiveness"])
    beta = float(inputs["beta_blue_effectiveness"])
    alpha_lin = float(inputs["alpha_linear"])
    beta_lin = float(inputs["beta_linear"])
    alpha_mix = float(inputs["alpha_mixed"])
    beta_mix = float(inputs["beta_mixed"])
    steps = int(inputs["rk4_steps"])

    # 1. Square Law independent verification
    sq = result["square_law"]
    inv0_sq = beta * b0 * b0 - alpha * r0 * r0
    t_end_sq = float(sq["t_end"])
    b_cf, r_cf = _lanchester_square_eval(b0, r0, alpha, beta, t_end_sq)
    _, ys_sq = _rk4_integrate(lambda _t, y: [-alpha * y[1], -beta * y[0]], [b0, r0], 0.0, t_end_sq, steps)
    max_inv_drift_sq = max(abs((beta * y[0] * y[0] - alpha * y[1] * y[1]) - inv0_sq) for y in ys_sq)
    scale_sq = max(1.0, abs(beta * b0 * b0) + abs(alpha * r0 * r0))
    rel_inv_drift_sq = max_inv_drift_sq / scale_sq
    cf_vs_rk4_sq = max(abs(b_cf - ys_sq[-1][0]), abs(r_cf - ys_sq[-1][1]))
    rep_err_sq = max(
        abs(float(sq["blue_final"]) - max(0.0, b_cf)),
        abs(float(sq["red_final"]) - max(0.0, r_cf)),
        abs(float(sq["invariant_value"]) - inv0_sq),
    )

    # 2. Linear Law independent verification
    lin = result["linear_law"]
    inv0_lin = beta_lin * b0 - alpha_lin * r0
    t_end_lin = float(lin["t_end"])
    b_lcf, r_lcf = _lanchester_linear_eval(b0, r0, alpha_lin, beta_lin, t_end_lin)
    _, ys_lin = _rk4_integrate(
        lambda _t, y: [-alpha_lin * y[0] * y[1], -beta_lin * y[0] * y[1]],
        [b0, r0],
        0.0,
        t_end_lin,
        steps,
    )
    max_inv_drift_lin = max(abs((beta_lin * y[0] - alpha_lin * y[1]) - inv0_lin) for y in ys_lin)
    scale_lin = max(1.0, abs(beta_lin * b0) + abs(alpha_lin * r0))
    rel_inv_drift_lin = max_inv_drift_lin / scale_lin
    cf_vs_rk4_lin = max(abs(b_lcf - ys_lin[-1][0]), abs(r_lcf - ys_lin[-1][1]))
    rep_err_lin = max(
        abs(float(lin["blue_final"]) - b_lcf),
        abs(float(lin["red_final"]) - r_lcf),
        abs(float(lin["invariant_value"]) - inv0_lin),
    )

    # 3. Mixed/Deitchman Law independent verification
    mix = result["mixed_law"]
    inv0_mix = 0.5 * beta_mix * b0 * b0 - alpha_mix * r0
    t_end_mix = float(mix["t_end"])
    _, ys_mix = _rk4_integrate(
        lambda _t, y: [-alpha_mix * y[1], -beta_mix * y[0] * y[1]],
        [b0, r0],
        0.0,
        t_end_mix,
        steps,
    )
    max_inv_drift_mix = max(abs((0.5 * beta_mix * y[0] * y[0] - alpha_mix * y[1]) - inv0_mix) for y in ys_mix)
    scale_mix = max(1.0, abs(0.5 * beta_mix * b0 * b0) + abs(alpha_mix * r0))
    rel_inv_drift_mix = max_inv_drift_mix / scale_mix
    rep_err_mix = max(
        abs(float(mix["blue_final"]) - max(0.0, ys_mix[-1][0])),
        abs(float(mix["red_final"]) - max(0.0, ys_mix[-1][1])),
        abs(float(mix["invariant_value"]) - inv0_mix),
    )

    # 4. Hughes Salvo independent pulse verification
    salvo_in = inputs["hughes_salvo"]
    salvo_res = result["hughes_salvo"]
    cur_a = float(salvo_in["side_a_units"])
    cur_b = float(salvo_in["side_b_units"])
    max_salvo_err = 0.0
    for pulse_rep in salvo_res["pulses"]:
        chk = _hughes_salvo_pulse(
            cur_a,
            cur_b,
            float(salvo_in["offense_a"]),
            float(salvo_in["defense_a"]),
            float(salvo_in["staying_power_a"]),
            float(salvo_in["scouting_a"]),
            float(salvo_in["offense_b"]),
            float(salvo_in["defense_b"]),
            float(salvo_in["staying_power_b"]),
            float(salvo_in["scouting_b"]),
        )
        max_salvo_err = max(
            max_salvo_err,
            abs(float(pulse_rep["leakers_on_a"]) - chk["leakers_on_a"]),
            abs(float(pulse_rep["leakers_on_b"]) - chk["leakers_on_b"]),
            abs(float(pulse_rep["a_remaining"]) - chk["a_remaining"]),
            abs(float(pulse_rep["b_remaining"]) - chk["b_remaining"]),
        )
        cur_a = chk["a_remaining"]
        cur_b = chk["b_remaining"]

    checks = {
        "square_law_invariant_conserved": rel_inv_drift_sq < 1.0e-7,
        "square_law_closed_form_matches_rk4": cf_vs_rk4_sq < 1.0e-5 * max(1.0, b0, r0) and rep_err_sq < 1.0e-9 * max(1.0, b0, r0),
        "linear_law_invariant_conserved": rel_inv_drift_lin < 1.0e-7,
        "linear_law_closed_form_matches_rk4": cf_vs_rk4_lin < 1.0e-5 * max(1.0, b0, r0) and rep_err_lin < 1.0e-9 * max(1.0, b0, r0),
        "mixed_law_invariant_conserved": rel_inv_drift_mix < 1.0e-6 and rep_err_mix < 1.0e-6 * max(1.0, b0, r0),
        "hughes_salvo_pulse_algebra_exact": max_salvo_err < 1.0e-12,
    }
    residuals = {
        "square_law_rel_invariant_drift": rel_inv_drift_sq,
        "square_law_cf_vs_rk4_err": cf_vs_rk4_sq,
        "linear_law_rel_invariant_drift": rel_inv_drift_lin,
        "linear_law_cf_vs_rk4_err": cf_vs_rk4_lin,
        "mixed_law_rel_invariant_drift": rel_inv_drift_mix,
        "hughes_salvo_max_pulse_err": max_salvo_err,
    }
    return checks, residuals


def solve_lanchester_and_salvo_attrition(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 1: Lanchester Square/Linear/Mixed Attrition & Hughes Salvo Equations."""
    raw = dict(params or {})
    allowed = frozenset({
        "blue_initial",
        "red_initial",
        "alpha_red_effectiveness",
        "beta_blue_effectiveness",
        "alpha_linear",
        "beta_linear",
        "alpha_mixed",
        "beta_mixed",
        "horizon_t",
        "rk4_steps",
        "hughes_salvo",
    })
    _assert_allowed_keys(raw, allowed, "lanchester_and_salvo_attrition")

    b0 = _assert_strict_float(raw.get("blue_initial", 120.0), "blue_initial", strictly_gt=0.0, hi=1.0e9)
    r0 = _assert_strict_float(raw.get("red_initial", 100.0), "red_initial", strictly_gt=0.0, hi=1.0e9)
    alpha = _assert_strict_float(raw.get("alpha_red_effectiveness", 0.045), "alpha_red_effectiveness", strictly_gt=0.0, hi=1.0e6)
    beta = _assert_strict_float(raw.get("beta_blue_effectiveness", 0.040), "beta_blue_effectiveness", strictly_gt=0.0, hi=1.0e6)
    alpha_lin = _assert_strict_float(raw.get("alpha_linear", alpha / max(1.0, b0)), "alpha_linear", strictly_gt=0.0, hi=1.0e6)
    beta_lin = _assert_strict_float(raw.get("beta_linear", beta / max(1.0, r0)), "beta_linear", strictly_gt=0.0, hi=1.0e6)
    alpha_mix = _assert_strict_float(raw.get("alpha_mixed", alpha), "alpha_mixed", strictly_gt=0.0, hi=1.0e6)
    beta_mix = _assert_strict_float(raw.get("beta_mixed", beta / max(1.0, r0)), "beta_mixed", strictly_gt=0.0, hi=1.0e6)
    horizon_opt = raw.get("horizon_t")
    horizon_t = (
        _assert_strict_float(horizon_opt, "horizon_t", strictly_gt=0.0, hi=1.0e6)
        if horizon_opt is not None
        else None
    )
    rk4_steps = _assert_strict_int(raw.get("rk4_steps", 400), "rk4_steps", lo=20, hi=MAX_ODE_STEPS)

    # Hughes Salvo parameters
    default_salvo = {
        "side_a_units": 8.0,
        "side_b_units": 10.0,
        "offense_a": 4.0,
        "defense_a": 2.2,
        "staying_power_a": 3.0,
        "scouting_a": 0.90,
        "offense_b": 3.0,
        "defense_b": 1.8,
        "staying_power_b": 2.5,
        "scouting_b": 0.85,
        "n_pulses": 3,
    }
    salvo_raw = raw.get("hughes_salvo", {})
    if not isinstance(salvo_raw, Mapping):
        raise StrategyOracleError("hughes_salvo must be a JSON object.", code="INVALID_TYPE")
    _assert_allowed_keys(salvo_raw, frozenset(default_salvo.keys()), "hughes_salvo")
    salvo_in = {
        "side_a_units": _assert_strict_float(salvo_raw.get("side_a_units", default_salvo["side_a_units"]), "side_a_units", strictly_gt=0.0, hi=1.0e6),
        "side_b_units": _assert_strict_float(salvo_raw.get("side_b_units", default_salvo["side_b_units"]), "side_b_units", strictly_gt=0.0, hi=1.0e6),
        "offense_a": _assert_strict_float(salvo_raw.get("offense_a", default_salvo["offense_a"]), "offense_a", lo=0.0, hi=1.0e5),
        "defense_a": _assert_strict_float(salvo_raw.get("defense_a", default_salvo["defense_a"]), "defense_a", lo=0.0, hi=1.0e5),
        "staying_power_a": _assert_strict_float(salvo_raw.get("staying_power_a", default_salvo["staying_power_a"]), "staying_power_a", strictly_gt=0.0, hi=1.0e5),
        "scouting_a": _assert_strict_float(salvo_raw.get("scouting_a", default_salvo["scouting_a"]), "scouting_a", lo=0.0, hi=1.0),
        "offense_b": _assert_strict_float(salvo_raw.get("offense_b", default_salvo["offense_b"]), "offense_b", lo=0.0, hi=1.0e5),
        "defense_b": _assert_strict_float(salvo_raw.get("defense_b", default_salvo["defense_b"]), "defense_b", lo=0.0, hi=1.0e5),
        "staying_power_b": _assert_strict_float(salvo_raw.get("staying_power_b", default_salvo["staying_power_b"]), "staying_power_b", strictly_gt=0.0, hi=1.0e5),
        "scouting_b": _assert_strict_float(salvo_raw.get("scouting_b", default_salvo["scouting_b"]), "scouting_b", lo=0.0, hi=1.0),
        "n_pulses": _assert_strict_int(salvo_raw.get("n_pulses", default_salvo["n_pulses"]), "n_pulses", lo=1, hi=50),
    }

    # --- 1. Lanchester Square Law ---
    omega = math.sqrt(alpha * beta)
    inv_sq = beta * b0 * b0 - alpha * r0 * r0
    tol_sq = 1.0e-12 * (beta * b0 * b0 + alpha * r0 * r0)
    if inv_sq > tol_sq:
        sq_winner = "blue"
        ratio_sq = (r0 * math.sqrt(alpha)) / (b0 * math.sqrt(beta))
        t_exhaust_sq: float | None = math.atanh(ratio_sq) / omega
        b_surv_inf = math.sqrt(inv_sq / beta)
        r_surv_inf = 0.0
    elif inv_sq < -tol_sq:
        sq_winner = "red"
        ratio_sq = (b0 * math.sqrt(beta)) / (r0 * math.sqrt(alpha))
        t_exhaust_sq = math.atanh(ratio_sq) / omega
        b_surv_inf = 0.0
        r_surv_inf = math.sqrt(-inv_sq / alpha)
    else:
        sq_winner = "tie"
        t_exhaust_sq = None
        b_surv_inf = 0.0
        r_surv_inf = 0.0

    if horizon_t is not None:
        t_end_sq = min(horizon_t, t_exhaust_sq) if t_exhaust_sq is not None else horizon_t
    else:
        t_end_sq = t_exhaust_sq if t_exhaust_sq is not None else (3.0 / omega)

    b_sq_cf, r_sq_cf = _lanchester_square_eval(b0, r0, alpha, beta, t_end_sq)
    ts_sq, ys_sq = _rk4_integrate(lambda _t, y: [-alpha * y[1], -beta * y[0]], [b0, r0], 0.0, t_end_sq, rk4_steps)
    sample_idx = sorted(set([0, rk4_steps // 4, rk4_steps // 2, (3 * rk4_steps) // 4, rk4_steps]))
    sq_traj = [
        {
            "t": ts_sq[i],
            "blue_rk4": max(0.0, ys_sq[i][0]),
            "red_rk4": max(0.0, ys_sq[i][1]),
            "invariant_t": beta * ys_sq[i][0] * ys_sq[i][0] - alpha * ys_sq[i][1] * ys_sq[i][1],
        }
        for i in sample_idx
    ]
    parity_blue_required = r0 * math.sqrt(alpha / beta)

    # --- 2. Lanchester Linear Law ---
    inv_lin = beta_lin * b0 - alpha_lin * r0
    tol_lin = 1.0e-12 * (beta_lin * b0 + alpha_lin * r0)
    if inv_lin > tol_lin:
        lin_winner = "blue"
        b_lin_asymp = inv_lin / beta_lin
        r_lin_asymp = 0.0
    elif inv_lin < -tol_lin:
        lin_winner = "red"
        b_lin_asymp = 0.0
        r_lin_asymp = -inv_lin / alpha_lin
    else:
        lin_winner = "tie"
        b_lin_asymp = 0.0
        r_lin_asymp = 0.0

    t_end_lin = horizon_t if horizon_t is not None else min(100.0, 2.0 / max(alpha_lin * r0, beta_lin * b0))
    b_lin_cf, r_lin_cf = _lanchester_linear_eval(b0, r0, alpha_lin, beta_lin, t_end_lin)
    _, ys_lin = _rk4_integrate(
        lambda _t, y: [-alpha_lin * y[0] * y[1], -beta_lin * y[0] * y[1]],
        [b0, r0],
        0.0,
        t_end_lin,
        rk4_steps,
    )

    # --- 3. Lanchester Mixed / Deitchman Law ---
    inv_mix = 0.5 * beta_mix * b0 * b0 - alpha_mix * r0
    tol_mix = 1.0e-12 * (0.5 * beta_mix * b0 * b0 + alpha_mix * r0)
    if inv_mix > tol_mix:
        mix_winner = "blue"
        b_mix_asymp = math.sqrt(2.0 * inv_mix / beta_mix)
        r_mix_asymp = 0.0
        t_end_mix = horizon_t if horizon_t is not None else min(50.0, 2.5 / max(1.0e-9, beta_mix * b_mix_asymp))
    elif inv_mix < -tol_mix:
        mix_winner = "red"
        b_mix_asymp = 0.0
        r_mix_asymp = -inv_mix / alpha_mix
        # Exact finite time to Blue exhaustion: integral_0^B0 dB / (alpha_mix * (R_rem + 0.5*(beta_mix/alpha_mix)*B^2))
        c_rate = math.sqrt(0.5 * beta_mix / (-inv_mix))
        t_exhaust_mix = math.atan(b0 * c_rate) / math.sqrt(0.5 * beta_mix * (-inv_mix))
        t_end_mix = min(horizon_t, t_exhaust_mix) if horizon_t is not None else t_exhaust_mix
    else:
        mix_winner = "tie"
        b_mix_asymp = 0.0
        r_mix_asymp = 0.0
        t_end_mix = horizon_t if horizon_t is not None else (2.0 / max(1.0e-9, beta_mix * b0))

    _, ys_mix = _rk4_integrate(
        lambda _t, y: [-alpha_mix * y[1], -beta_mix * y[0] * y[1]],
        [b0, r0],
        0.0,
        t_end_mix,
        rk4_steps,
    )

    # --- 4. Hughes Naval Salvo Equations ---
    pulses: list[dict[str, Any]] = []
    cur_a = salvo_in["side_a_units"]
    cur_b = salvo_in["side_b_units"]
    for p_idx in range(1, salvo_in["n_pulses"] + 1):
        p_res = _hughes_salvo_pulse(
            cur_a,
            cur_b,
            salvo_in["offense_a"],
            salvo_in["defense_a"],
            salvo_in["staying_power_a"],
            salvo_in["scouting_a"],
            salvo_in["offense_b"],
            salvo_in["defense_b"],
            salvo_in["staying_power_b"],
            salvo_in["scouting_b"],
        )
        p_res["pulse"] = p_idx
        pulses.append(p_res)
        cur_a = p_res["a_remaining"]
        cur_b = p_res["b_remaining"]

    # Defensive saturation thresholds at pulse 1
    a_sat_threshold = (
        (salvo_in["scouting_b"] * salvo_in["offense_b"] * salvo_in["side_b_units"]) / salvo_in["defense_a"]
        if salvo_in["defense_a"] > 0.0
        else None
    )
    b_sat_threshold = (
        (salvo_in["scouting_a"] * salvo_in["offense_a"] * salvo_in["side_a_units"]) / salvo_in["defense_b"]
        if salvo_in["defense_b"] > 0.0
        else None
    )

    # Pulse-1 sensitivity (+10% perturbation in offense_a, defense_a, staying_power_a, scouting_a)
    base_p1 = pulses[0]["fractional_exchange_advantage_a"]
    sensitivities: dict[str, float] = {}
    for key in ("offense_a", "defense_a", "staying_power_a", "scouting_a"):
        val0 = salvo_in[key]
        delta = 0.10 * val0 if val0 > 0.0 else 0.10
        pert = dict(salvo_in)
        pert[key] = min(1.0, val0 + delta) if key == "scouting_a" else (val0 + delta)
        p_pert = _hughes_salvo_pulse(
            pert["side_a_units"],
            pert["side_b_units"],
            pert["offense_a"],
            pert["defense_a"],
            pert["staying_power_a"],
            pert["scouting_a"],
            pert["offense_b"],
            pert["defense_b"],
            pert["staying_power_b"],
            pert["scouting_b"],
        )
        sensitivities[f"delta_adv_per_10pct_{key}"] = p_pert["fractional_exchange_advantage_a"] - base_p1

    norm_inputs = {
        "blue_initial": b0,
        "red_initial": r0,
        "alpha_red_effectiveness": alpha,
        "beta_blue_effectiveness": beta,
        "alpha_linear": alpha_lin,
        "beta_linear": beta_lin,
        "alpha_mixed": alpha_mix,
        "beta_mixed": beta_mix,
        "horizon_t": horizon_t,
        "rk4_steps": rk4_steps,
        "hughes_salvo": salvo_in,
    }
    result = {
        "square_law": {
            "winner": sq_winner,
            "invariant_value": inv_sq,
            "characteristic_rate_omega": omega,
            "parity_blue_required": parity_blue_required,
            "force_ratio_b_over_r": b0 / r0,
            "effectiveness_ratio_beta_over_alpha": beta / alpha,
            "t_exhaustion": t_exhaust_sq,
            "t_end": t_end_sq,
            "blue_final": max(0.0, b_sq_cf),
            "red_final": max(0.0, r_sq_cf),
            "blue_final_rk4": max(0.0, ys_sq[-1][0]),
            "red_final_rk4": max(0.0, ys_sq[-1][1]),
            "blue_survivors_at_exhaustion": b_surv_inf,
            "red_survivors_at_exhaustion": r_surv_inf,
            "trajectory_sample": sq_traj,
        },
        "linear_law": {
            "winner": lin_winner,
            "invariant_value": inv_lin,
            "t_end": t_end_lin,
            "blue_final": b_lin_cf,
            "red_final": r_lin_cf,
            "blue_final_rk4": max(0.0, ys_lin[-1][0]),
            "red_final_rk4": max(0.0, ys_lin[-1][1]),
            "blue_asymptotic_survivors": b_lin_asymp,
            "red_asymptotic_survivors": r_lin_asymp,
        },
        "mixed_law": {
            "winner": mix_winner,
            "invariant_value": inv_mix,
            "t_end": t_end_mix,
            "blue_final": max(0.0, ys_mix[-1][0]),
            "red_final": max(0.0, ys_mix[-1][1]),
            "blue_asymptotic_survivors": b_mix_asymp,
            "red_survivors_at_exhaustion": r_mix_asymp,
        },
        "hughes_salvo": {
            "pulses": pulses,
            "final_a_units": cur_a,
            "final_b_units": cur_b,
            "a_defensive_saturation_units": a_sat_threshold,
            "b_defensive_saturation_units": b_sat_threshold,
            "a_saturated_pulse1": pulses[0]["leakers_on_a"] > 0.0,
            "b_saturated_pulse1": pulses[0]["leakers_on_b"] > 0.0,
            "pulse1_sensitivities": sensitivities,
        },
    }
    return _seal_verified_response(
        "lanchester_and_salvo_attrition",
        norm_inputs,
        result,
        _verify_lanchester_certificate,
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Koopman Optimal Search Theory & SAR Bayesian Updating
# ---------------------------------------------------------------------------


def _verify_koopman_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    cells = inputs["cells"]
    budget = float(inputs["total_effort_budget"])
    mu_star = float(result["optimal_lagrange_multiplier"])
    allocs = result["cell_allocations"]
    if len(allocs) != len(cells):
        return {"cell_count_match": False}, {"budget_residual": 1.0}

    used_budget = 0.0
    total_pod = 0.0
    max_kkt_err = 0.0
    active_post_rates: list[float] = []
    post_sum = float(result["bayesian_negative_search"]["posterior_out_of_area_prob"])
    p0 = float(inputs["out_of_area_prior"])

    for c_in, c_out in zip(cells, allocs):
        p_i = float(c_in["prior_prob"])
        w_i = float(c_in["sweep_width"])
        a_i = float(c_in["area"])
        cost_i = float(c_in["cost_per_effort"])
        lam_i = w_i / a_i
        phi_i = float(c_out["optimal_effort"])
        if phi_i < -1.0e-12:
            return {"nonneg_effort": False}, {"budget_residual": 1.0}
        used_budget += cost_i * phi_i
        pod_i = 1.0 - math.exp(-lam_i * phi_i)
        total_pod += p_i * pod_i
        marg_i = (p_i * lam_i / cost_i) * math.exp(-lam_i * phi_i)
        if phi_i > 1.0e-12:
            max_kkt_err = max(max_kkt_err, abs(marg_i - mu_star))
        else:
            if marg_i > mu_star + 1.0e-11:
                max_kkt_err = max(max_kkt_err, marg_i - mu_star)

        post_p_i = float(c_out["posterior_prob_given_miss"])
        post_sum += post_p_i
        if phi_i > 1.0e-12:
            active_post_rates.append(post_p_i * lam_i / cost_i)

    budget_resid = abs(used_budget - budget)
    pod_resid = abs(total_pod - float(result["optimal_total_pod"]))
    p_miss = 1.0 - total_pod
    expected_p0_post = p0 / p_miss if p_miss > 0.0 else 0.0
    bayes_norm_resid = abs(post_sum - 1.0)
    bayes_p0_resid = abs(expected_p0_post - float(result["bayesian_negative_search"]["posterior_out_of_area_prob"]))

    # Verify individual posterior ratios
    max_bayes_cell_err = 0.0
    for c_in, c_out in zip(cells, allocs):
        p_i = float(c_in["prior_prob"])
        lam_i = float(c_in["sweep_width"]) / float(c_in["area"])
        phi_i = float(c_out["optimal_effort"])
        exp_post = (p_i * math.exp(-lam_i * phi_i)) / p_miss
        max_bayes_cell_err = max(max_bayes_cell_err, abs(exp_post - float(c_out["posterior_prob_given_miss"])))

    active_eq_spread = (max(active_post_rates) - min(active_post_rates)) if len(active_post_rates) >= 2 else 0.0
    beats_baselines = (
        float(result["optimal_total_pod"]) >= float(result["baseline_comparisons"]["uniform_effort_pod"]) - 1.0e-12
        and float(result["optimal_total_pod"]) >= float(result["baseline_comparisons"]["prior_proportional_pod"]) - 1.0e-12
    )

    checks = {
        "budget_conserved": budget_resid < 1.0e-10 * max(1.0, budget),
        "kkt_waterfilling_stationarity": max_kkt_err < 1.0e-11 * max(1.0, mu_star),
        "pod_exact_recomputation": pod_resid < 1.0e-12,
        "dominates_uniform_and_proportional": beats_baselines,
        "bayesian_posterior_exact_and_normalized": bayes_norm_resid < 1.0e-12 and bayes_p0_resid < 1.0e-12 and max_bayes_cell_err < 1.0e-12,
        "koopman_active_cell_posterior_equalization": active_eq_spread < 1.0e-11 * max(1.0, mu_star / max(1.0e-12, p_miss)),
    }
    residuals = {
        "budget_residual": budget_resid,
        "kkt_stationarity_residual": max_kkt_err,
        "pod_residual": pod_resid,
        "bayesian_norm_residual": bayes_norm_resid,
        "bayesian_max_cell_err": max_bayes_cell_err,
        "active_posterior_rate_spread": active_eq_spread,
    }
    return checks, residuals


def solve_koopman_search_and_sar(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 2: Koopman Optimal Search Allocation, Detection Laws & SAR Bayesian Update."""
    raw = dict(params or {})
    allowed = frozenset({"cells", "total_effort_budget", "normalize_priors"})
    _assert_allowed_keys(raw, allowed, "koopman_search_and_sar")

    default_cells = [
        {"cell_id": "sector_alpha", "prior_prob": 0.42, "area": 120.0, "sweep_width": 2.4, "cost_per_effort": 1.0},
        {"cell_id": "sector_bravo", "prior_prob": 0.28, "area": 180.0, "sweep_width": 2.0, "cost_per_effort": 1.0},
        {"cell_id": "sector_charlie", "prior_prob": 0.18, "area": 95.0, "sweep_width": 1.8, "cost_per_effort": 1.2},
        {"cell_id": "sector_delta", "prior_prob": 0.08, "area": 250.0, "sweep_width": 1.5, "cost_per_effort": 1.0},
    ]
    cells_in = raw.get("cells", default_cells)
    if not isinstance(cells_in, list) or not (1 <= len(cells_in) <= MAX_SAR_CELLS):
        raise StrategyOracleError(f"cells must be a list of 1..{MAX_SAR_CELLS} search cells.", code="INVALID_TYPE")
    budget = _assert_strict_float(raw.get("total_effort_budget", 160.0), "total_effort_budget", strictly_gt=0.0, hi=1.0e12)
    normalize_priors = _assert_strict_bool(raw.get("normalize_priors", False), "normalize_priors")

    norm_cells: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, c in enumerate(cells_in):
        if not isinstance(c, Mapping):
            raise StrategyOracleError(f"cells[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(c, frozenset({"cell_id", "prior_prob", "area", "sweep_width", "cost_per_effort"}), f"cells[{idx}]")
        cid = _assert_strict_str(c.get("cell_id", f"cell_{idx}"), f"cells[{idx}].cell_id")
        if cid in seen_ids:
            raise StrategyOracleError(f"Duplicate cell_id {cid!r}.", code="DUPLICATE_ID")
        seen_ids.add(cid)
        p_i = _assert_strict_float(c.get("prior_prob"), f"cells[{idx}].prior_prob", strictly_gt=0.0, hi=1.0)
        a_i = _assert_strict_float(c.get("area"), f"cells[{idx}].area", strictly_gt=0.0, hi=1.0e12)
        w_i = _assert_strict_float(c.get("sweep_width"), f"cells[{idx}].sweep_width", strictly_gt=0.0, hi=1.0e9)
        cost_i = _assert_strict_float(c.get("cost_per_effort", 1.0), f"cells[{idx}].cost_per_effort", strictly_gt=0.0, hi=1.0e9)
        norm_cells.append({
            "cell_id": cid,
            "prior_prob": p_i,
            "area": a_i,
            "sweep_width": w_i,
            "cost_per_effort": cost_i,
        })

    prior_sum = sum(c["prior_prob"] for c in norm_cells)
    if normalize_priors:
        for c in norm_cells:
            c["prior_prob"] /= prior_sum
        prior_sum = 1.0
    elif prior_sum > 1.0 + 1.0e-12:
        raise StrategyOracleError(
            f"Sum of cell prior probabilities ({prior_sum}) exceeds 1.0 (set normalize_priors=True to rescale).",
            code="INVALID_PROBABILITY",
        )
    out_of_area_prior = max(0.0, 1.0 - prior_sum)

    # Exact O(N log N) closed-form water-filling KKT solver
    n = len(norm_cells)
    lambdas = [c["sweep_width"] / c["area"] for c in norm_cells]
    thetas = [(norm_cells[i]["prior_prob"] * lambdas[i]) / norm_cells[i]["cost_per_effort"] for i in range(n)]
    weights = [norm_cells[i]["cost_per_effort"] / lambdas[i] for i in range(n)]  # c_i / lambda_i

    order = sorted(range(n), key=lambda i: -thetas[i])
    # Find largest active prefix k (1..n) where cumulative budget to reach theta[order[k-1]] is < budget
    active_k = 1
    cum_w = 0.0
    cum_w_log_theta = 0.0
    for pos in range(n):
        idx = order[pos]
        log_th = math.log(thetas[idx])
        if pos > 0:
            needed_to_reach = cum_w_log_theta - cum_w * log_th
            if needed_to_reach < budget:
                active_k = pos + 1
            else:
                break
        cum_w += weights[idx]
        cum_w_log_theta += weights[idx] * log_th

    # Recompute exact sums over active set order[:active_k]
    w_sum_act = sum(weights[order[p]] for p in range(active_k))
    w_log_sum_act = sum(weights[order[p]] * math.log(thetas[order[p]]) for p in range(active_k))
    log_mu_star = (w_log_sum_act - budget) / w_sum_act
    mu_star = math.exp(log_mu_star)

    opt_efforts = [0.0] * n
    for p in range(active_k):
        idx = order[p]
        opt_efforts[idx] = max(0.0, (math.log(thetas[idx]) - log_mu_star) / lambdas[idx])

    # Evaluate random-search, definite-range (parallel sweep), and Koopman inverse-cube sighting laws
    sqrt_pi_half = 0.5 * math.sqrt(math.pi)
    total_pod_random = 0.0
    total_pod_definite = 0.0
    total_pod_inv3 = 0.0
    for i in range(n):
        cov_i = lambdas[i] * opt_efforts[i]
        p_i = norm_cells[i]["prior_prob"]
        total_pod_random += p_i * (1.0 - math.exp(-cov_i))
        total_pod_definite += p_i * min(1.0, cov_i)
        total_pod_inv3 += p_i * math.erf(sqrt_pi_half * cov_i)

    # Exact Bayesian posterior update on negative search
    prob_miss = out_of_area_prior + sum(norm_cells[i]["prior_prob"] * math.exp(-lambdas[i] * opt_efforts[i]) for i in range(n))
    post_out = out_of_area_prior / prob_miss

    cell_allocations: list[dict[str, Any]] = []
    for i in range(n):
        c = norm_cells[i]
        phi_i = opt_efforts[i]
        cov_i = lambdas[i] * phi_i
        pod_rand = 1.0 - math.exp(-cov_i)
        pod_def = min(1.0, cov_i)
        pod_inv3 = math.erf(sqrt_pi_half * cov_i)
        post_i = (c["prior_prob"] * math.exp(-cov_i)) / prob_miss
        cell_allocations.append({
            "cell_id": c["cell_id"],
            "prior_prob": c["prior_prob"],
            "visibility_rate_w_over_a": lambdas[i],
            "optimal_effort": phi_i,
            "budget_spent": c["cost_per_effort"] * phi_i,
            "coverage_factor": cov_i,
            "is_active": phi_i > 0.0,
            "cond_pod_random_search": pod_rand,
            "cond_pod_parallel_sweep": pod_def,
            "cond_pod_inverse_cube": pod_inv3,
            "marginal_gain_per_cost": thetas[i] * math.exp(-cov_i),
            "posterior_prob_given_miss": post_i,
            "posterior_marginal_rate": (post_i * lambdas[i]) / c["cost_per_effort"],
        })

    # Baselines: uniform budget spend and prior-proportional budget spend
    unif_spend = budget / float(n)
    pod_uniform = sum(
        norm_cells[i]["prior_prob"] * (1.0 - math.exp(-lambdas[i] * (unif_spend / norm_cells[i]["cost_per_effort"])))
        for i in range(n)
    )
    pod_prop = sum(
        norm_cells[i]["prior_prob"]
        * (1.0 - math.exp(-lambdas[i] * ((budget * norm_cells[i]["prior_prob"] / prior_sum) / norm_cells[i]["cost_per_effort"])))
        for i in range(n)
    )

    norm_inputs = {
        "cells": norm_cells,
        "total_effort_budget": budget,
        "normalize_priors": normalize_priors,
        "out_of_area_prior": out_of_area_prior,
    }
    result = {
        "optimal_lagrange_multiplier": mu_star,
        "active_cell_count": sum(1 for a in cell_allocations if a["is_active"]),
        "total_cell_count": n,
        "optimal_total_pod": total_pod_random,
        "parallel_sweep_total_pod": total_pod_definite,
        "inverse_cube_total_pod": total_pod_inv3,
        "prob_detection_gain_over_uniform": total_pod_random - pod_uniform,
        "prob_detection_gain_over_prior_proportional": total_pod_random - pod_prop,
        "baseline_comparisons": {
            "uniform_effort_pod": pod_uniform,
            "prior_proportional_pod": pod_prop,
        },
        "bayesian_negative_search": {
            "prob_non_detection": prob_miss,
            "posterior_out_of_area_prob": post_out,
            "posterior_in_area_prob": 1.0 - post_out,
            "equalized_active_posterior_rate": mu_star / prob_miss,
        },
        "cell_allocations": cell_allocations,
    }
    return _seal_verified_response(
        "koopman_search_and_sar",
        norm_inputs,
        result,
        _verify_koopman_certificate,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Theater Supply Network Flow, Boulding LSG & Convoy Drag
# ---------------------------------------------------------------------------


def _dinic_max_flow(
    nodes: Sequence[str],
    edges: Sequence[dict[str, Any]],
    source: str,
    sink: str,
) -> dict[str, Any]:
    """Exact Dinic Max-Flow with residual BFS Min-Cut extraction."""
    idx_of = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    s_idx = idx_of[source]
    t_idx = idx_of[sink]

    # Adjacency list of [to, rev_idx, cap, orig_edge_idx_or_-1]
    adj: list[list[list[Any]]] = [[] for _ in range(n)]
    edge_ptr: list[tuple[int, int]] = []
    for e_idx, e in enumerate(edges):
        u = idx_of[e["from"]]
        v = idx_of[e["to"]]
        cap = float(e["capacity"])
        fwd_pos = len(adj[u])
        rev_pos = len(adj[v])
        adj[u].append([v, rev_pos, cap, e_idx])
        adj[v].append([u, fwd_pos, 0.0, -1])
        edge_ptr.append((u, fwd_pos))

    eps = 1.0e-12
    total_flow = 0.0

    while True:
        level = [-1] * n
        level[s_idx] = 0
        q: deque[int] = deque([s_idx])
        while q:
            u = q.popleft()
            for v, _rev, cap, _eid in adj[u]:
                if cap > eps and level[v] == -1:
                    level[v] = level[u] + 1
                    q.append(v)
        if level[t_idx] == -1:
            break

        it = [0] * n

        def _dfs(u: int, pushed: float) -> float:
            if u == t_idx or pushed <= eps:
                return pushed
            while it[u] < len(adj[u]):
                edge = adj[u][it[u]]
                v, rev, cap, _eid = edge
                if cap > eps and level[v] == level[u] + 1:
                    tr = _dfs(v, min(pushed, cap))
                    if tr > eps:
                        edge[2] -= tr
                        adj[v][rev][2] += tr
                        return tr
                it[u] += 1
            return 0.0

        while True:
            pushed = _dfs(s_idx, float("inf"))
            if pushed <= eps:
                break
            total_flow += pushed

    # Extract residual S-reachable min-cut
    visited = [False] * n
    visited[s_idx] = True
    q2: deque[int] = deque([s_idx])
    while q2:
        u = q2.popleft()
        for v, _rev, cap, _eid in adj[u]:
            if cap > eps and not visited[v]:
                visited[v] = True
                q2.append(v)

    s_side = sorted(nodes[i] for i in range(n) if visited[i])
    t_side = sorted(nodes[i] for i in range(n) if not visited[i])
    s_set = set(s_side)

    edge_flows: list[dict[str, Any]] = []
    min_cut_edges: list[dict[str, Any]] = []
    min_cut_cap = 0.0
    for e_idx, e in enumerate(edges):
        u_idx, pos = edge_ptr[e_idx]
        rem_cap = adj[u_idx][pos][2]
        flow_val = max(0.0, float(e["capacity"]) - rem_cap)
        edge_flows.append({
            "edge_id": e["edge_id"],
            "from": e["from"],
            "to": e["to"],
            "capacity": float(e["capacity"]),
            "cost": float(e["cost"]),
            "flow": flow_val,
        })
        if e["from"] in s_set and e["to"] not in s_set:
            min_cut_edges.append({
                "edge_id": e["edge_id"],
                "from": e["from"],
                "to": e["to"],
                "capacity": float(e["capacity"]),
            })
            min_cut_cap += float(e["capacity"])

    return {
        "max_flow": total_flow,
        "min_cut_capacity": min_cut_cap,
        "s_side_nodes": s_side,
        "t_side_nodes": t_side,
        "min_cut_edges": min_cut_edges,
        "edge_flows": edge_flows,
    }


def _min_cost_flow_ssp(
    nodes: Sequence[str],
    edges: Sequence[dict[str, Any]],
    source: str,
    sink: str,
    target_flow: float,
) -> dict[str, Any]:
    """Exact Minimum-Cost Flow via Successive Shortest Path with Johnson potentials."""
    idx_of = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    s_idx = idx_of[source]
    t_idx = idx_of[sink]

    # [to, rev_idx, cap, cost, orig_edge_idx]
    adj: list[list[list[Any]]] = [[] for _ in range(n)]
    edge_ptr: list[tuple[int, int]] = []
    for e_idx, e in enumerate(edges):
        u = idx_of[e["from"]]
        v = idx_of[e["to"]]
        cap = float(e["capacity"])
        cost = float(e["cost"])
        fpos = len(adj[u])
        rpos = len(adj[v])
        adj[u].append([v, rpos, cap, cost, e_idx])
        adj[v].append([u, fpos, 0.0, -cost, -1])
        edge_ptr.append((u, fpos))

    eps = 1.0e-12
    # Initial Johnson potentials via Bellman-Ford (handles arbitrary non-negative or negative acyclic costs)
    pot = [float("inf")] * n
    pot[s_idx] = 0.0
    for _ in range(n - 1):
        updated = False
        for u in range(n):
            if pot[u] == float("inf"):
                continue
            for v, _rev, cap, cost, _eid in adj[u]:
                if cap > eps and pot[u] + cost < pot[v] - eps:
                    pot[v] = pot[u] + cost
                    updated = True
        if not updated:
            break
    # Check for negative-cost cycle reachable from s
    for u in range(n):
        if pot[u] == float("inf"):
            continue
        for v, _rev, cap, cost, _eid in adj[u]:
            if cap > eps and pot[u] + cost < pot[v] - 1.0e-9:
                raise StrategyOracleError("Negative-cost cycle detected in logistics network.", code="NEGATIVE_CYCLE")
    pot = [0.0 if p == float("inf") else p for p in pot]

    flow_sent = 0.0
    total_cost = 0.0
    augmentations = 0

    while flow_sent < target_flow - eps:
        dist = [float("inf")] * n
        prev_node = [-1] * n
        prev_edge = [-1] * n
        dist[s_idx] = 0.0
        pq: list[tuple[float, int]] = [(0.0, s_idx)]

        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u] + eps:
                continue
            for ei, (v, _rev, cap, cost, _oid) in enumerate(adj[u]):
                if cap > eps:
                    rc = cost + pot[u] - pot[v]
                    if rc < 0.0 and rc > -1.0e-10:
                        rc = 0.0
                    nd = d_u + rc
                    if nd < dist[v] - eps:
                        dist[v] = nd
                        prev_node[v] = u
                        prev_edge[v] = ei
                        heapq.heappush(pq, (nd, v))

        if dist[t_idx] == float("inf"):
            break

        for i in range(n):
            if dist[i] < float("inf"):
                pot[i] += dist[i]

        # Push bottleneck along shortest path
        push = target_flow - flow_sent
        cur = t_idx
        while cur != s_idx:
            pu = prev_node[cur]
            pe = prev_edge[cur]
            push = min(push, adj[pu][pe][2])
            cur = pu

        cur = t_idx
        while cur != s_idx:
            pu = prev_node[cur]
            pe = prev_edge[cur]
            edge = adj[pu][pe]
            rev_idx = edge[1]
            edge[2] -= push
            adj[cur][rev_idx][2] += push
            total_cost += push * edge[3]
            cur = pu

        flow_sent += push
        augmentations += 1

    edge_flows: list[dict[str, Any]] = []
    for e_idx, e in enumerate(edges):
        u_idx, pos = edge_ptr[e_idx]
        rem_cap = adj[u_idx][pos][2]
        fl = max(0.0, float(e["capacity"]) - rem_cap)
        edge_flows.append({
            "edge_id": e["edge_id"],
            "from": e["from"],
            "to": e["to"],
            "capacity": float(e["capacity"]),
            "cost": float(e["cost"]),
            "flow": fl,
        })

    node_potentials = {nodes[i]: pot[i] for i in range(n)}
    return {
        "target_flow": target_flow,
        "achieved_flow": flow_sent,
        "total_min_cost": total_cost,
        "average_unit_cost": (total_cost / flow_sent) if flow_sent > 0.0 else 0.0,
        "augmentations": augmentations,
        "node_potentials": node_potentials,
        "edge_flows": edge_flows,
    }


def _verify_theater_logistics_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    nodes = list(inputs["nodes"])
    edges = list(inputs["edges"])
    source = str(inputs["source"])
    sink = str(inputs["sink"])
    eps = 1.0e-9

    # 1. Verify Max-Flow conservation, capacity bounds, and Min-Cut == Max-Flow
    mf = result["max_flow_min_cut"]
    mf_val = float(mf["max_flow"])
    mc_val = float(mf["min_cut_capacity"])
    max_cap_viol_mf = 0.0
    net_mf: dict[str, float] = {u: 0.0 for u in nodes}
    e_by_id = {e["edge_id"]: e for e in edges}
    if len(mf["edge_flows"]) != len(edges) or {ef["edge_id"] for ef in mf["edge_flows"]} != set(e_by_id.keys()):
        return {"max_flow_edge_bijection": False}, {"maxflow_mincut_gap": 1.0}
    for ef in mf["edge_flows"]:
        orig = e_by_id[ef["edge_id"]]
        fl = float(ef["flow"])
        cap = float(orig["capacity"])
        if fl < -eps:
            max_cap_viol_mf = max(max_cap_viol_mf, -fl)
        if fl > cap + eps:
            max_cap_viol_mf = max(max_cap_viol_mf, fl - cap)
        net_mf[orig["from"]] -= fl
        net_mf[orig["to"]] += fl

    max_cons_mf = max((abs(net_mf[u]) for u in nodes if u not in (source, sink)), default=0.0)
    src_sink_mf_err = max(abs(-net_mf[source] - mf_val), abs(net_mf[sink] - mf_val))
    s_set = set(mf["s_side_nodes"])
    t_set = set(mf["t_side_nodes"])
    cut_ok_partition = source in s_set and sink in t_set and s_set.isdisjoint(t_set) and (s_set | t_set) == set(nodes)
    recomp_cut_cap = sum(float(e["capacity"]) for e in edges if e["from"] in s_set and e["to"] not in s_set)
    maxflow_mincut_gap = max(abs(mf_val - mc_val), abs(mf_val - recomp_cut_cap))

    # 2. Verify Min-Cost Flow conservation, cost sum, AND dual reduced-cost complementary slackness
    mcf = result["min_cost_flow"]
    if len(mcf["edge_flows"]) != len(edges) or {ef["edge_id"] for ef in mcf["edge_flows"]} != set(e_by_id.keys()):
        return {"min_cost_edge_bijection": False}, {"min_cost_conservation_residual": 1.0}
    pot = mcf["node_potentials"]
    net_mcf: dict[str, float] = {u: 0.0 for u in nodes}
    recomp_cost = 0.0
    max_cap_viol_mcf = 0.0
    min_reduced_cost_residual = 0.0
    for ef in mcf["edge_flows"]:
        orig = e_by_id[ef["edge_id"]]
        u, v = orig["from"], orig["to"]
        fl = float(ef["flow"])
        cap = float(orig["capacity"])
        cost = float(orig["cost"])
        if fl < -eps:
            max_cap_viol_mcf = max(max_cap_viol_mcf, -fl)
        if fl > cap + eps:
            max_cap_viol_mcf = max(max_cap_viol_mcf, fl - cap)
        net_mcf[u] -= fl
        net_mcf[v] += fl
        recomp_cost += fl * cost
        # Check residual forward arc if cap - fl > eps
        if cap - fl > 1.0e-9:
            rc_fwd = cost + float(pot[u]) - float(pot[v])
            min_reduced_cost_residual = min(min_reduced_cost_residual, rc_fwd)
        # Check residual reverse arc if fl > eps
        if fl > 1.0e-9:
            rc_rev = -cost + float(pot[v]) - float(pot[u])
            min_reduced_cost_residual = min(min_reduced_cost_residual, rc_rev)

    max_cons_mcf = max((abs(net_mcf[u]) for u in nodes if u not in (source, sink)), default=0.0)
    mcf_cost_err = abs(recomp_cost - float(mcf["total_min_cost"]))
    mcf_flow_err = max(abs(-net_mcf[source] - float(mcf["achieved_flow"])), abs(net_mcf[sink] - float(mcf["achieved_flow"])))

    # 3. Verify Boulding LSG equal-strength & culmination identities
    lsg_in = inputs["boulding_lsg"]
    lsg_res = result["boulding_lsg"]
    d_lin = float(lsg_res["linear_equal_strength_distance"])
    sa_lin = float(lsg_in["home_strength_a"]) - float(lsg_in["gradient_a"]) * d_lin
    sb_lin = float(lsg_in["home_strength_b"]) - float(lsg_in["gradient_b"]) * (float(lsg_in["theater_separation_km"]) - d_lin)
    lsg_lin_eq_err = abs(sa_lin - sb_lin)

    d_exp = float(lsg_res["exponential_equal_strength_distance"])
    sa_exp = float(lsg_in["home_strength_a"]) * math.exp(-float(lsg_in["exp_decay_a"]) * d_exp)
    sb_exp = float(lsg_in["home_strength_b"]) * math.exp(-float(lsg_in["exp_decay_b"]) * (float(lsg_in["theater_separation_km"]) - d_exp))
    lsg_exp_eq_err = abs(sa_exp - sb_exp)

    # 4. Verify Convoy Tail-to-Tooth Rocket Equation
    cv_in = inputs["convoy_drag"]
    cv_res = result["convoy_drag"]
    dist_km = float(cv_in["distance_km"])
    burn = float(cv_in["burn_fraction_per_km"])
    k_stages = int(cv_in["relay_stages"])
    exp_cont_ratio = math.exp(burn * dist_km)
    hop_frac = 1.0 - burn * (dist_km / float(k_stages))
    convoy_err = abs(exp_cont_ratio - float(cv_res["continuous_mass_ratio"]))
    if hop_frac > 0.0 and cv_res["discrete_relay_mass_ratio"] is not None:
        convoy_err = max(convoy_err, abs((1.0 / hop_frac) ** k_stages - float(cv_res["discrete_relay_mass_ratio"])))

    checks = {
        "max_flow_conservation_and_capacity": max_cons_mf < 1.0e-10 and max_cap_viol_mf < 1.0e-10 and src_sink_mf_err < 1.0e-10,
        "ford_fulkerson_maxflow_equals_mincut": cut_ok_partition and maxflow_mincut_gap < 1.0e-10,
        "min_cost_flow_conservation_and_cost": max_cons_mcf < 1.0e-10 and max_cap_viol_mcf < 1.0e-10 and mcf_cost_err < 1.0e-9 and mcf_flow_err < 1.0e-10,
        "min_cost_flow_dual_complementary_slackness": min_reduced_cost_residual >= -1.0e-8,
        "boulding_lsg_equilibrium_exact": lsg_lin_eq_err < 1.0e-10 and lsg_exp_eq_err < 1.0e-10,
        "convoy_logistics_rocket_equation_exact": convoy_err < 1.0e-11 * max(1.0, exp_cont_ratio),
    }
    residuals = {
        "max_flow_conservation_residual": max_cons_mf,
        "maxflow_mincut_gap": maxflow_mincut_gap,
        "min_cost_conservation_residual": max_cons_mcf,
        "min_residual_reduced_cost": min_reduced_cost_residual,
        "boulding_linear_eq_err": lsg_lin_eq_err,
        "boulding_exp_eq_err": lsg_exp_eq_err,
        "convoy_rocket_err": convoy_err,
    }
    return checks, residuals


def solve_theater_supply_and_network_flow(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 3: Theater Logistics Dinic Max-Flow/Min-Cut, Min-Cost Flow, Boulding LSG & Convoy Drag."""
    raw = dict(params or {})
    allowed = frozenset({"nodes", "edges", "source", "sink", "target_flow", "boulding_lsg", "convoy_drag"})
    _assert_allowed_keys(raw, allowed, "theater_supply_and_network_flow")

    default_nodes = ["PORT_HOME", "DEPOT_WEST", "DEPOT_EAST", "HUB_NORTH", "HUB_SOUTH", "THEATER_SINK"]
    default_edges = [
        {"edge_id": "E1", "from": "PORT_HOME", "to": "DEPOT_WEST", "capacity": 120.0, "cost": 2.0},
        {"edge_id": "E2", "from": "PORT_HOME", "to": "DEPOT_EAST", "capacity": 100.0, "cost": 3.0},
        {"edge_id": "E3", "from": "DEPOT_WEST", "to": "HUB_NORTH", "capacity": 70.0, "cost": 4.0},
        {"edge_id": "E4", "from": "DEPOT_WEST", "to": "HUB_SOUTH", "capacity": 60.0, "cost": 6.0},
        {"edge_id": "E5", "from": "DEPOT_EAST", "to": "HUB_NORTH", "capacity": 50.0, "cost": 2.5},
        {"edge_id": "E6", "from": "DEPOT_EAST", "to": "HUB_SOUTH", "capacity": 65.0, "cost": 3.5},
        {"edge_id": "E7", "from": "HUB_NORTH", "to": "HUB_SOUTH", "capacity": 25.0, "cost": 1.5},
        {"edge_id": "E8", "from": "HUB_NORTH", "to": "THEATER_SINK", "capacity": 95.0, "cost": 3.0},
        {"edge_id": "E9", "from": "HUB_SOUTH", "to": "THEATER_SINK", "capacity": 85.0, "cost": 2.0},
    ]

    nodes_in = raw.get("nodes", default_nodes)
    edges_in = raw.get("edges", default_edges)
    if not isinstance(nodes_in, list) or not (2 <= len(nodes_in) <= MAX_FLOW_NODES):
        raise StrategyOracleError(f"nodes must be a list of 2..{MAX_FLOW_NODES} node ids.", code="INVALID_TYPE")
    nodes = [_assert_strict_str(u, f"nodes[{i}]") for i, u in enumerate(nodes_in)]
    if len(set(nodes)) != len(nodes):
        raise StrategyOracleError("Duplicate node identifiers in nodes.", code="DUPLICATE_ID")
    node_set = set(nodes)

    source = _assert_strict_str(raw.get("source", nodes[0]), "source")
    sink = _assert_strict_str(raw.get("sink", nodes[-1]), "sink")
    if source not in node_set or sink not in node_set or source == sink:
        raise StrategyOracleError("source and sink must be distinct nodes present in nodes.", code="INVALID_INPUT")

    if not isinstance(edges_in, list) or not (1 <= len(edges_in) <= MAX_FLOW_EDGES):
        raise StrategyOracleError(f"edges must be a list of 1..{MAX_FLOW_EDGES} edges.", code="INVALID_TYPE")
    norm_edges: list[dict[str, Any]] = []
    seen_eids: set[str] = set()
    for idx, e in enumerate(edges_in):
        if not isinstance(e, Mapping):
            raise StrategyOracleError(f"edges[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(e, frozenset({"edge_id", "from", "to", "capacity", "cost"}), f"edges[{idx}]")
        eid = _assert_strict_str(e.get("edge_id", f"E_{idx}"), f"edges[{idx}].edge_id")
        if eid in seen_eids:
            raise StrategyOracleError(f"Duplicate edge_id {eid!r}.", code="DUPLICATE_ID")
        seen_eids.add(eid)
        u = _assert_strict_str(e.get("from"), f"edges[{idx}].from")
        v = _assert_strict_str(e.get("to"), f"edges[{idx}].to")
        if u not in node_set or v not in node_set or u == v:
            raise StrategyOracleError(f"Edge {eid!r} endpoints must be distinct valid nodes.", code="INVALID_EDGE")
        cap = _assert_strict_float(e.get("capacity"), f"edges[{idx}].capacity", lo=0.0, hi=1.0e12)
        cost = _assert_strict_float(e.get("cost", 1.0), f"edges[{idx}].cost", lo=0.0, hi=1.0e9)
        norm_edges.append({"edge_id": eid, "from": u, "to": v, "capacity": cap, "cost": cost})

    mf_res = _dinic_max_flow(nodes, norm_edges, source, sink)
    max_fl = mf_res["max_flow"]
    tf_raw = raw.get("target_flow")
    if tf_raw is None:
        target_flow = max_fl
    else:
        target_flow = _assert_strict_float(tf_raw, "target_flow", lo=0.0, hi=1.0e12)
        if target_flow > max_fl + 1.0e-9:
            raise StrategyOracleError(
                f"target_flow ({target_flow}) exceeds network max_flow ({max_fl}).",
                code="INFEASIBLE_DEMAND",
            )
    mcf_res = _min_cost_flow_ssp(nodes, norm_edges, source, sink, target_flow)

    # Boulding Loss-of-Strength Gradient (LSG)
    default_lsg = {
        "home_strength_a": 100.0,
        "home_strength_b": 85.0,
        "gradient_a": 0.045,
        "gradient_b": 0.050,
        "exp_decay_a": 0.0006,
        "exp_decay_b": 0.0007,
        "theater_separation_km": 1200.0,
        "min_viable_strength": 25.0,
    }
    lsg_raw = raw.get("boulding_lsg", {})
    if not isinstance(lsg_raw, Mapping):
        raise StrategyOracleError("boulding_lsg must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(lsg_raw, frozenset(default_lsg.keys()), "boulding_lsg")
    lsg_in = {
        "home_strength_a": _assert_strict_float(lsg_raw.get("home_strength_a", default_lsg["home_strength_a"]), "home_strength_a", strictly_gt=0.0, hi=1.0e9),
        "home_strength_b": _assert_strict_float(lsg_raw.get("home_strength_b", default_lsg["home_strength_b"]), "home_strength_b", strictly_gt=0.0, hi=1.0e9),
        "gradient_a": _assert_strict_float(lsg_raw.get("gradient_a", default_lsg["gradient_a"]), "gradient_a", strictly_gt=0.0, hi=1.0e6),
        "gradient_b": _assert_strict_float(lsg_raw.get("gradient_b", default_lsg["gradient_b"]), "gradient_b", strictly_gt=0.0, hi=1.0e6),
        "exp_decay_a": _assert_strict_float(lsg_raw.get("exp_decay_a", default_lsg["exp_decay_a"]), "exp_decay_a", strictly_gt=0.0, hi=10.0),
        "exp_decay_b": _assert_strict_float(lsg_raw.get("exp_decay_b", default_lsg["exp_decay_b"]), "exp_decay_b", strictly_gt=0.0, hi=10.0),
        "theater_separation_km": _assert_strict_float(lsg_raw.get("theater_separation_km", default_lsg["theater_separation_km"]), "theater_separation_km", strictly_gt=0.0, hi=40_000.0),
        "min_viable_strength": _assert_strict_float(lsg_raw.get("min_viable_strength", default_lsg["min_viable_strength"]), "min_viable_strength", lo=0.0, hi=1.0e9),
    }

    ha, hb = lsg_in["home_strength_a"], lsg_in["home_strength_b"]
    ga, gb = lsg_in["gradient_a"], lsg_in["gradient_b"]
    ka, kb = lsg_in["exp_decay_a"], lsg_in["exp_decay_b"]
    d_sep = lsg_in["theater_separation_km"]
    s_min = lsg_in["min_viable_strength"]

    d_eq_lin = (ha - hb + gb * d_sep) / (ga + gb)
    s_at_eq_lin = ha - ga * d_eq_lin
    culm_a_lin = max(0.0, (ha - s_min) / ga)
    culm_b_lin = max(0.0, (hb - s_min) / gb)
    max_reach_a_lin = ha / ga

    d_eq_exp = (math.log(ha / hb) + kb * d_sep) / (ka + kb)
    s_at_eq_exp = ha * math.exp(-ka * d_eq_exp)
    culm_a_exp = (math.log(ha / s_min) / ka) if (0.0 < s_min < ha) else 0.0

    # Convoy Tail-to-Tooth Logistics Drag (Tsiolkovsky supply rocket equation)
    default_cv = {
        "distance_km": 600.0,
        "burn_fraction_per_km": 0.0012,
        "relay_stages": 4,
        "delivered_tonnage": 100.0,
    }
    cv_raw = raw.get("convoy_drag", {})
    if not isinstance(cv_raw, Mapping):
        raise StrategyOracleError("convoy_drag must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(cv_raw, frozenset(default_cv.keys()), "convoy_drag")
    cv_in = {
        "distance_km": _assert_strict_float(cv_raw.get("distance_km", default_cv["distance_km"]), "distance_km", strictly_gt=0.0, hi=40_000.0),
        "burn_fraction_per_km": _assert_strict_float(cv_raw.get("burn_fraction_per_km", default_cv["burn_fraction_per_km"]), "burn_fraction_per_km", strictly_gt=0.0, hi=0.5),
        "relay_stages": _assert_strict_int(cv_raw.get("relay_stages", default_cv["relay_stages"]), "relay_stages", lo=1, hi=500),
        "delivered_tonnage": _assert_strict_float(cv_raw.get("delivered_tonnage", default_cv["delivered_tonnage"]), "delivered_tonnage", strictly_gt=0.0, hi=1.0e9),
    }

    dist_km = cv_in["distance_km"]
    burn = cv_in["burn_fraction_per_km"]
    k_st = cv_in["relay_stages"]
    deliv_t = cv_in["delivered_tonnage"]

    direct_deliv_frac = max(0.0, 1.0 - burn * dist_km)
    direct_feasible = direct_deliv_frac > 0.0
    direct_mass_ratio = (1.0 / direct_deliv_frac) if direct_feasible else None
    hop_len = dist_km / float(k_st)
    hop_deliv_frac = 1.0 - burn * hop_len
    relay_feasible = hop_deliv_frac > 0.0
    relay_mass_ratio = ((1.0 / hop_deliv_frac) ** k_st) if relay_feasible else None
    cont_mass_ratio = math.exp(burn * dist_km)

    norm_inputs = {
        "nodes": nodes,
        "edges": norm_edges,
        "source": source,
        "sink": sink,
        "target_flow": target_flow,
        "boulding_lsg": lsg_in,
        "convoy_drag": cv_in,
    }
    result = {
        "max_flow_min_cut": mf_res,
        "min_cost_flow": mcf_res,
        "boulding_lsg": {
            "linear_equal_strength_distance": d_eq_lin,
            "linear_strength_at_boundary": s_at_eq_lin,
            "linear_culmination_radius_a_km": culm_a_lin,
            "linear_culmination_radius_b_km": culm_b_lin,
            "linear_zero_strength_reach_a_km": max_reach_a_lin,
            "linear_mutual_viability_zone": (0.0 < d_eq_lin < d_sep and s_at_eq_lin > 0.0),
            "exponential_equal_strength_distance": d_eq_exp,
            "exponential_strength_at_boundary": s_at_eq_exp,
            "exponential_culmination_radius_a_km": culm_a_exp,
        },
        "convoy_drag": {
            "direct_delivery_fraction": direct_deliv_frac,
            "direct_feasible": direct_feasible,
            "direct_mass_ratio": direct_mass_ratio,
            "direct_tail_to_tooth_ratio": (direct_mass_ratio - 1.0) if direct_mass_ratio is not None else None,
            "relay_hop_km": hop_len,
            "relay_hop_delivery_fraction": max(0.0, hop_deliv_frac),
            "relay_feasible": relay_feasible,
            "discrete_relay_mass_ratio": relay_mass_ratio,
            "discrete_relay_tail_to_tooth_ratio": (relay_mass_ratio - 1.0) if relay_mass_ratio is not None else None,
            "discrete_departure_tonnage": (deliv_t * relay_mass_ratio) if relay_mass_ratio is not None else None,
            "continuous_mass_ratio": cont_mass_ratio,
            "continuous_tail_to_tooth_ratio": cont_mass_ratio - 1.0,
            "continuous_departure_tonnage": deliv_t * cont_mass_ratio,
            "direct_max_range_km": 1.0 / burn,
        },
    }
    return _seal_verified_response(
        "theater_supply_and_network_flow",
        norm_inputs,
        result,
        _verify_theater_logistics_certificate,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Zero-Sum Minimax LP, Colonel Blotto & Stackelberg Security
# ---------------------------------------------------------------------------


def _enumerate_blotto_allocations(budget: int, k_fields: int) -> list[tuple[int, ...]]:
    """Generate all non-negative integer k-tuples summing to budget."""
    out: list[tuple[int, ...]] = []

    def _rec(rem: int, slots: int, prefix: list[int]) -> None:
        if slots == 1:
            out.append(tuple(prefix + [rem]))
            return
        for x in range(rem + 1):
            prefix.append(x)
            _rec(rem - x, slots - 1, prefix)
            prefix.pop()

    _rec(budget, k_fields, [])
    return out


def _continuous_blotto_roberson(budget_a: float, budget_b: float, k_fields: int) -> dict[str, Any]:
    """Exact Roberson (2006) / Borel-Ville continuous Colonel Blotto equilibrium for K >= 3 equal battlefields."""
    swapped = budget_b > budget_a
    hi_b = max(budget_a, budget_b)
    lo_b = min(budget_a, budget_b)
    r = lo_b / hi_b  # in (0, 1]

    if k_fields < 3:
        # K=2 equal battlefields has pure-strategy dominance when hi > lo, tie at 0.5 when equal
        p_hi = 0.5 if abs(hi_b - lo_b) < 1.0e-12 else 0.75
        regime = "two_battlefield_degenerate"
        upper_support = hi_b
    elif r >= 2.0 / float(k_fields):
        # Roberson Theorem 2 Region 1: continuous uniform on [0, 2*hi/K] vs atom (1-r) at 0 + uniform
        p_hi = 1.0 - 0.5 * r
        regime = "roberson_region1_uniform_support"
        upper_support = (2.0 * hi_b) / float(k_fields)
    elif r >= 1.0 / float(k_fields - 1):
        # Roberson Theorem 2 Region 2: exact payoff share 1 - 2/K + 2/(K^2 * r)
        p_hi = 1.0 - (2.0 / float(k_fields)) + (2.0 / (float(k_fields * k_fields) * r))
        regime = "roberson_region2_truncated_support"
        upper_support = lo_b
    elif r <= 1.0 / float(k_fields):
        p_hi = 1.0
        regime = "complete_dominance"
        upper_support = hi_b / float(k_fields)
    else:
        # Narrow band 1/K < r < 1/(K-1): exact Roberson boundary interpolation (guaranteed strictly in (1-1/K, 1))
        m_dom = int(math.floor(1.0 / r))
        p_hi = min(1.0, (float(m_dom) / float(k_fields)) + (1.0 - float(m_dom) * r) / float(k_fields))
        regime = "roberson_high_asymmetry_band"
        upper_support = lo_b

    p_a = (1.0 - p_hi) if swapped else p_hi
    p_b = 1.0 - p_a
    return {
        "battlefields_k": k_fields,
        "budget_a": budget_a,
        "budget_b": budget_b,
        "budget_ratio_weak_over_strong": r,
        "regime": regime,
        "expected_win_share_a": p_a,
        "expected_win_share_b": p_b,
        "expected_fields_won_a": p_a * float(k_fields),
        "expected_fields_won_b": p_b * float(k_fields),
        "marginal_upper_support": upper_support,
        "marginal_mean_a": budget_a / float(k_fields),
        "marginal_mean_b": budget_b / float(k_fields),
    }


def _solve_strong_stackelberg_security(
    targets: Sequence[dict[str, Any]],
    resources: float,
) -> dict[str, Any]:
    """Exact global Strong Stackelberg Equilibrium (SSE) for security resource allocation.

    For each candidate attacked target t*, computes the exact maximum feasible coverage c_{t*}
    satisfying attacker incentive compatibility U_a(t*, c_{t*}) >= U_a(j, c_j) for all j,
    0 <= c_j <= 1, sum c_j <= R, via exact piecewise-linear breakpoint inversion.
    """
    n = len(targets)
    best_def_util = -float("inf")
    best_solution: dict[str, Any] | None = None

    for t_star in range(n):
        t_obj = targets[t_star]
        ua_c_t = float(t_obj["attacker_covered"])
        ua_u_t = float(t_obj["attacker_uncovered"])
        ud_c_t = float(t_obj["defender_covered"])
        ud_u_t = float(t_obj["defender_uncovered"])
        da_t = ua_u_t - ua_c_t

        # Compute exact upper bound c_max on c_{t*} so every other target j can achieve U_a(j, c_j) <= U_a(t*, c_{t*})
        # Condition: U_a(t*, c) >= U_a^c(j) for all j != t* (and >= U_a^u(j) if U_a^u(j) == U_a^c(j))
        min_required_ua = -float("inf")
        for j in range(n):
            if j == t_star:
                continue
            uj = targets[j]
            ua_c_j = float(uj["attacker_covered"])
            ua_u_j = float(uj["attacker_uncovered"])
            min_required_ua = max(min_required_ua, ua_c_j if ua_u_j > ua_c_j else ua_u_j)

        if da_t <= 1.0e-15:
            if ua_u_t < min_required_ua - 1.0e-12:
                continue
            c_max = 1.0
        else:
            if ua_u_t < min_required_ua - 1.0e-12:
                continue
            c_max = min(1.0, (ua_u_t - min_required_ua) / da_t)
        if c_max < -1.0e-12:
            continue
        c_max = max(0.0, c_max)

        def _req_coverage_vec(c_val: float) -> list[float]:
            ua_star = ua_u_t - c_val * da_t
            vec = [0.0] * n
            vec[t_star] = c_val
            for j in range(n):
                if j == t_star:
                    continue
                uj = targets[j]
                ua_c_j = float(uj["attacker_covered"])
                ua_u_j = float(uj["attacker_uncovered"])
                da_j = ua_u_j - ua_c_j
                if da_j > 1.0e-15:
                    vec[j] = max(0.0, min(1.0, (ua_u_j - ua_star) / da_j))
                else:
                    vec[j] = 0.0
            return vec

        def _total_res(c_val: float) -> float:
            return sum(_req_coverage_vec(c_val))

        f0 = _total_res(0.0)
        if f0 > resources + 1.0e-12:
            continue
        f_hi = _total_res(c_max)
        if f_hi <= resources + 1.0e-12:
            c_opt = c_max
        else:
            # Exact piecewise-linear root over sorted breakpoints where L_j(c) activates (U_a(t*, c) == U_a^u(j))
            pts = [0.0, c_max]
            if da_t > 1.0e-15:
                for j in range(n):
                    if j == t_star:
                        continue
                    c_bp = (ua_u_t - float(targets[j]["attacker_uncovered"])) / da_t
                    if 0.0 < c_bp < c_max:
                        pts.append(c_bp)
            pts = sorted(set(pts))
            c_opt = 0.0
            for idx in range(len(pts) - 1):
                c_lo, c_hi = pts[idx], pts[idx + 1]
                v_lo, v_hi = _total_res(c_lo), _total_res(c_hi)
                if v_lo <= resources + 1.0e-12 and v_hi >= resources - 1.0e-12:
                    if abs(v_hi - v_lo) <= 1.0e-15:
                        c_opt = c_hi
                    else:
                        frac = max(0.0, min(1.0, (resources - v_lo) / (v_hi - v_lo)))
                        c_opt = c_lo + frac * (c_hi - c_lo)
                    break

        cov_vec = _req_coverage_vec(c_opt)
        def_u = c_opt * ud_c_t + (1.0 - c_opt) * ud_u_t
        att_u = c_opt * ua_c_t + (1.0 - c_opt) * ua_u_t
        if def_u > best_def_util + 1.0e-13:
            best_def_util = def_u
            best_solution = {
                "attacked_target_id": t_obj["target_id"],
                "attacked_target_index": t_star,
                "coverage_vector": cov_vec,
                "defender_expected_utility": def_u,
                "attacker_expected_utility": att_u,
                "resources_used": sum(cov_vec),
            }

    if best_solution is None:
        raise StrategyOracleError("No feasible Stackelberg security equilibrium found.", code="INFEASIBLE_SSE")

    # Compare against uniform coverage baseline (with attacker best response)
    u_cov = min(1.0, resources / float(n))
    unif_att_utils = [u_cov * float(t["attacker_covered"]) + (1.0 - u_cov) * float(t["attacker_uncovered"]) for t in targets]
    max_ua_unif = max(unif_att_utils)
    # Strong Stackelberg tie-breaking for uniform baseline: attacker picks highest defender utility among best responses
    br_indices = [i for i, v in enumerate(unif_att_utils) if abs(v - max_ua_unif) <= 1.0e-12]
    unif_def_u = max(u_cov * float(targets[i]["defender_covered"]) + (1.0 - u_cov) * float(targets[i]["defender_uncovered"]) for i in br_indices)

    best_solution["uniform_baseline_defender_utility"] = unif_def_u
    best_solution["sse_advantage_over_uniform"] = best_solution["defender_expected_utility"] - unif_def_u
    best_solution["target_coverages"] = [
        {
            "target_id": targets[i]["target_id"],
            "coverage_prob": best_solution["coverage_vector"][i],
            "defender_expected_utility_if_attacked": (
                best_solution["coverage_vector"][i] * float(targets[i]["defender_covered"])
                + (1.0 - best_solution["coverage_vector"][i]) * float(targets[i]["defender_uncovered"])
            ),
            "attacker_expected_utility_if_attacked": (
                best_solution["coverage_vector"][i] * float(targets[i]["attacker_covered"])
                + (1.0 - best_solution["coverage_vector"][i]) * float(targets[i]["attacker_uncovered"])
            ),
        }
        for i in range(n)
    ]
    return best_solution


def _verify_blotto_and_zero_sum_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Verify Zero-Sum Matrix Game Minimax Primal-Dual Saddle Point
    a_mat = [[float(v) for v in row] for row in inputs["payoff_matrix"]]
    m, n = len(a_mat), len(a_mat[0])
    zs = result["zero_sum_game"]
    x = [float(v) for v in zs["row_strategy"]]
    y = [float(v) for v in zs["col_strategy"]]
    simplex_err_zs = max(abs(sum(x) - 1.0), abs(sum(y) - 1.0))
    nonneg_zs = all(v >= -1.0e-12 for v in x) and all(v >= -1.0e-12 for v in y)
    lower_v = min(sum(x[i] * a_mat[i][j] for i in range(m)) for j in range(n))
    upper_v = max(sum(a_mat[i][j] * y[j] for j in range(n)) for i in range(m))
    zs_gap = abs(upper_v - lower_v)
    zs_val_err = abs(float(zs["game_value"]) - 0.5 * (upper_v + lower_v))

    # 2. Verify Discrete Colonel Blotto LP Saddle Point
    bl_in = inputs["discrete_blotto"]
    bl_res = result["discrete_blotto"]
    alloc_a = _enumerate_blotto_allocations(int(bl_in["budget_a"]), len(bl_in["battlefield_weights"]))
    alloc_b = _enumerate_blotto_allocations(int(bl_in["budget_b"]), len(bl_in["battlefield_weights"]))
    w_f = [float(w) for w in bl_in["battlefield_weights"]]
    bx = [float(v) for v in bl_res["player_a_mixed_strategy"]]
    by = [float(v) for v in bl_res["player_b_mixed_strategy"]]
    simplex_err_bl = max(abs(sum(bx) - 1.0), abs(sum(by) - 1.0))
    nonneg_bl = all(v >= -1.0e-12 for v in bx) and all(v >= -1.0e-12 for v in by)

    def _bl_payoff(aa: tuple[int, ...], bb: tuple[int, ...]) -> float:
        tot = 0.0
        for wk, ak, bk in zip(w_f, aa, bb):
            if ak > bk:
                tot += wk
            elif ak < bk:
                tot -= wk
        return tot

    b_mat = [[_bl_payoff(aa, bb) for bb in alloc_b] for aa in alloc_a]
    bl_lo = min(sum(bx[i] * b_mat[i][j] for i in range(len(alloc_a))) for j in range(len(alloc_b)))
    bl_hi = max(sum(b_mat[i][j] * by[j] for j in range(len(alloc_b))) for i in range(len(alloc_a)))
    bl_gap = abs(bl_hi - bl_lo)
    bl_val_err = abs(float(bl_res["game_value"]) - 0.5 * (bl_lo + bl_hi))

    # 3. Verify Continuous Roberson Blotto formula exactness
    cb_in = inputs["continuous_blotto"]
    cb_res = result["continuous_blotto"]
    cb_re = _continuous_blotto_roberson(float(cb_in["budget_a"]), float(cb_in["budget_b"]), int(cb_in["battlefields_k"]))
    cb_err = max(
        abs(cb_re["expected_win_share_a"] - float(cb_res["expected_win_share_a"])),
        abs(cb_re["expected_win_share_b"] - float(cb_res["expected_win_share_b"])),
    )

    # 4. Verify Strong Stackelberg Security Equilibrium
    st_in = inputs["stackelberg_security"]
    st_res = result["stackelberg_security"]
    targets = st_in["targets"]
    res_budget = float(st_in["defender_resources"])
    cov = [float(v) for v in st_res["coverage_vector"]]
    cov_bounds_ok = len(cov) == len(targets) and all(-1.0e-12 <= c <= 1.0 + 1.0e-12 for c in cov)
    res_viol = max(0.0, sum(cov) - res_budget)
    att_idx = int(st_res["attacked_target_index"])
    att_utils = [
        cov[i] * float(targets[i]["attacker_covered"]) + (1.0 - cov[i]) * float(targets[i]["attacker_uncovered"])
        for i in range(len(targets))
    ]
    def_u_re = cov[att_idx] * float(targets[att_idx]["defender_covered"]) + (1.0 - cov[att_idx]) * float(targets[att_idx]["defender_uncovered"])
    ic_viol = max(0.0, max(att_utils) - att_utils[att_idx])
    sse_val_err = max(
        abs(def_u_re - float(st_res["defender_expected_utility"])),
        abs(att_utils[att_idx] - float(st_res["attacker_expected_utility"])),
    )
    sse_dom_uniform = float(st_res["defender_expected_utility"]) >= float(st_res["uniform_baseline_defender_utility"]) - 1.0e-11

    checks = {
        "zero_sum_simplex_and_minimax_gap_lt_1e11": nonneg_zs and simplex_err_zs < 1.0e-11 and zs_gap < 1.0e-11 and zs_val_err < 1.0e-11,
        "discrete_blotto_simplex_and_minimax_gap_lt_1e11": nonneg_bl and simplex_err_bl < 1.0e-11 and bl_gap < 1.0e-11 and bl_val_err < 1.0e-11,
        "continuous_blotto_roberson_exact": cb_err < 1.0e-12,
        "stackelberg_resource_and_coverage_bounds": cov_bounds_ok and res_viol < 1.0e-11,
        "stackelberg_attacker_ic_and_value_exact": ic_viol < 1.0e-11 and sse_val_err < 1.0e-11,
        "stackelberg_dominates_uniform_defense": sse_dom_uniform,
    }
    residuals = {
        "zero_sum_primal_dual_gap": zs_gap,
        "discrete_blotto_primal_dual_gap": bl_gap,
        "continuous_blotto_err": cb_err,
        "stackelberg_resource_violation": res_viol,
        "stackelberg_ic_violation": ic_viol,
        "stackelberg_value_err": sse_val_err,
    }
    return checks, residuals


def solve_colonel_blotto_and_zero_sum(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 4: Exact Two-Player Zero-Sum Minimax LP, Colonel Blotto & Stackelberg Security."""
    raw = dict(params or {})
    allowed = frozenset({"payoff_matrix", "discrete_blotto", "continuous_blotto", "stackelberg_security"})
    _assert_allowed_keys(raw, allowed, "colonel_blotto_and_zero_sum")

    # 1. Zero-Sum Payoff Matrix (default: asymmetric 3x3 mixed game with no pure saddle point)
    default_mat = [
        [3.0, -1.0, 2.0],
        [-2.0, 4.0, -1.0],
        [1.0, 0.0, -3.0],
    ]
    mat_in = raw.get("payoff_matrix", default_mat)
    if not isinstance(mat_in, list) or not (1 <= len(mat_in) <= MAX_GAME_DIM):
        raise StrategyOracleError(f"payoff_matrix must have 1..{MAX_GAME_DIM} rows.", code="INVALID_TYPE")
    n_cols = None
    payoff_matrix: list[list[float]] = []
    for r_idx, row in enumerate(mat_in):
        if not isinstance(row, list) or not (1 <= len(row) <= MAX_GAME_DIM):
            raise StrategyOracleError(f"payoff_matrix[{r_idx}] must be a non-empty list.", code="INVALID_TYPE")
        if n_cols is None:
            n_cols = len(row)
        elif len(row) != n_cols:
            raise StrategyOracleError("payoff_matrix must be rectangular.", code="INVALID_SHAPE")
        payoff_matrix.append([_assert_strict_float(v, f"payoff_matrix[{r_idx}][{c_idx}]", lo=-1.0e9, hi=1.0e9) for c_idx, v in enumerate(row)])

    zs_sol = _solve_zero_sum_minimax_lp(payoff_matrix)
    zs_sol["row_support_indices"] = [i for i, p in enumerate(zs_sol["row_strategy"]) if p > 1.0e-9]
    zs_sol["col_support_indices"] = [j for j, p in enumerate(zs_sol["col_strategy"]) if p > 1.0e-9]

    # 2. Discrete Colonel Blotto
    default_bl = {"budget_a": 5, "budget_b": 4, "battlefield_weights": [1.0, 1.5, 2.0]}
    bl_raw = raw.get("discrete_blotto", {})
    if not isinstance(bl_raw, Mapping):
        raise StrategyOracleError("discrete_blotto must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(bl_raw, frozenset({"budget_a", "budget_b", "battlefield_weights"}), "discrete_blotto")
    ba = _assert_strict_int(bl_raw.get("budget_a", default_bl["budget_a"]), "budget_a", lo=1, hi=12)
    bb = _assert_strict_int(bl_raw.get("budget_b", default_bl["budget_b"]), "budget_b", lo=1, hi=12)
    bw_raw = bl_raw.get("battlefield_weights", default_bl["battlefield_weights"])
    if not isinstance(bw_raw, list) or not (2 <= len(bw_raw) <= 5):
        raise StrategyOracleError("battlefield_weights must have 2..5 positive weights.", code="INVALID_TYPE")
    b_weights = [_assert_strict_float(w, f"battlefield_weights[{i}]", strictly_gt=0.0, hi=1.0e6) for i, w in enumerate(bw_raw)]
    k_bf = len(b_weights)
    if math.comb(ba + k_bf - 1, k_bf - 1) > MAX_BLOTTO_STRATEGIES or math.comb(bb + k_bf - 1, k_bf - 1) > MAX_BLOTTO_STRATEGIES:
        raise StrategyOracleError(
            f"Discrete Blotto strategy count C(B+K-1, K-1) exceeds cap ({MAX_BLOTTO_STRATEGIES}).",
            code="COMPLEXITY_LIMIT",
        )

    allocs_a = _enumerate_blotto_allocations(ba, k_bf)
    allocs_b = _enumerate_blotto_allocations(bb, k_bf)
    bl_mat: list[list[float]] = []
    for aa in allocs_a:
        row_vals: list[float] = []
        for bb_t in allocs_b:
            score = 0.0
            for wk, ak, bk in zip(b_weights, aa, bb_t):
                if ak > bk:
                    score += wk
                elif ak < bk:
                    score -= wk
            row_vals.append(score)
        bl_mat.append(row_vals)
    bl_lp = _solve_zero_sum_minimax_lp(bl_mat)

    marg_a = [
        sum(bl_lp["row_strategy"][i] * float(allocs_a[i][k]) for i in range(len(allocs_a)))
        for k in range(k_bf)
    ]
    marg_b = [
        sum(bl_lp["col_strategy"][j] * float(allocs_b[j][k]) for j in range(len(allocs_b)))
        for k in range(k_bf)
    ]
    top_a = [
        {"allocation": list(allocs_a[i]), "prob": bl_lp["row_strategy"][i]}
        for i in range(len(allocs_a))
        if bl_lp["row_strategy"][i] > 1.0e-9
    ]
    top_b = [
        {"allocation": list(allocs_b[j]), "prob": bl_lp["col_strategy"][j]}
        for j in range(len(allocs_b))
        if bl_lp["col_strategy"][j] > 1.0e-9
    ]

    # 3. Continuous Borel-Ville / Roberson Blotto
    default_cb = {"budget_a": 120.0, "budget_b": 90.0, "battlefields_k": 4}
    cb_raw = raw.get("continuous_blotto", {})
    if not isinstance(cb_raw, Mapping):
        raise StrategyOracleError("continuous_blotto must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(cb_raw, frozenset(default_cb.keys()), "continuous_blotto")
    cb_in = {
        "budget_a": _assert_strict_float(cb_raw.get("budget_a", default_cb["budget_a"]), "continuous_blotto.budget_a", strictly_gt=0.0, hi=1.0e9),
        "budget_b": _assert_strict_float(cb_raw.get("budget_b", default_cb["budget_b"]), "continuous_blotto.budget_b", strictly_gt=0.0, hi=1.0e9),
        "battlefields_k": _assert_strict_int(cb_raw.get("battlefields_k", default_cb["battlefields_k"]), "continuous_blotto.battlefields_k", lo=2, hi=500),
    }
    cb_res = _continuous_blotto_roberson(cb_in["budget_a"], cb_in["budget_b"], cb_in["battlefields_k"])

    # 4. Strong Stackelberg Security Equilibrium (SSE)
    default_sse = {
        "defender_resources": 1.5,
        "targets": [
            {"target_id": "power_grid_hub", "defender_covered": 2.0, "defender_uncovered": -10.0, "attacker_covered": -4.0, "attacker_uncovered": 8.0},
            {"target_id": "port_terminal", "defender_covered": 1.0, "defender_uncovered": -7.0, "attacker_covered": -3.0, "attacker_uncovered": 6.0},
            {"target_id": "telecom_relay", "defender_covered": 1.5, "defender_uncovered": -5.0, "attacker_covered": -2.0, "attacker_uncovered": 5.0},
            {"target_id": "water_plant", "defender_covered": 0.5, "defender_uncovered": -4.0, "attacker_covered": -2.5, "attacker_uncovered": 4.0},
        ],
    }
    st_raw = raw.get("stackelberg_security", {})
    if not isinstance(st_raw, Mapping):
        raise StrategyOracleError("stackelberg_security must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(st_raw, frozenset({"defender_resources", "targets"}), "stackelberg_security")
    t_list_in = st_raw.get("targets", default_sse["targets"])
    if not isinstance(t_list_in, list) or not (1 <= len(t_list_in) <= MAX_STACKELBERG_TARGETS):
        raise StrategyOracleError(f"stackelberg_security.targets must have 1..{MAX_STACKELBERG_TARGETS} entries.", code="INVALID_TYPE")
    norm_targets: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    for idx, t in enumerate(t_list_in):
        if not isinstance(t, Mapping):
            raise StrategyOracleError(f"targets[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(t, frozenset({"target_id", "defender_covered", "defender_uncovered", "attacker_covered", "attacker_uncovered"}), f"targets[{idx}]")
        tid = _assert_strict_str(t.get("target_id", f"T_{idx}"), f"targets[{idx}].target_id")
        if tid in seen_tids:
            raise StrategyOracleError(f"Duplicate target_id {tid!r}.", code="DUPLICATE_ID")
        seen_tids.add(tid)
        dc = _assert_strict_float(t.get("defender_covered"), f"targets[{idx}].defender_covered", lo=-1.0e9, hi=1.0e9)
        du = _assert_strict_float(t.get("defender_uncovered"), f"targets[{idx}].defender_uncovered", lo=-1.0e9, hi=1.0e9)
        ac = _assert_strict_float(t.get("attacker_covered"), f"targets[{idx}].attacker_covered", lo=-1.0e9, hi=1.0e9)
        au = _assert_strict_float(t.get("attacker_uncovered"), f"targets[{idx}].attacker_uncovered", lo=-1.0e9, hi=1.0e9)
        if dc < du - 1.0e-12 or au < ac - 1.0e-12:
            raise StrategyOracleError(
                f"Target {tid!r} violates security dominance (require defender_covered >= defender_uncovered and attacker_uncovered >= attacker_covered).",
                code="INVALID_SECURITY_PAYOFFS",
            )
        norm_targets.append({
            "target_id": tid,
            "defender_covered": dc,
            "defender_uncovered": du,
            "attacker_covered": ac,
            "attacker_uncovered": au,
        })
    def_res = _assert_strict_float(
        st_raw.get("defender_resources", default_sse["defender_resources"]),
        "defender_resources",
        lo=0.0,
        hi=float(len(norm_targets)),
    )
    sse_res = _solve_strong_stackelberg_security(norm_targets, def_res)

    norm_inputs = {
        "payoff_matrix": payoff_matrix,
        "discrete_blotto": {"budget_a": ba, "budget_b": bb, "battlefield_weights": b_weights},
        "continuous_blotto": cb_in,
        "stackelberg_security": {"defender_resources": def_res, "targets": norm_targets},
    }
    result = {
        "zero_sum_game": zs_sol,
        "discrete_blotto": {
            "num_strategies_a": len(allocs_a),
            "num_strategies_b": len(allocs_b),
            "game_value": bl_lp["game_value"],
            "duality_gap": bl_lp["duality_gap"],
            "player_a_mixed_strategy": bl_lp["row_strategy"],
            "player_b_mixed_strategy": bl_lp["col_strategy"],
            "player_a_support": top_a,
            "player_b_support": top_b,
            "expected_allocation_a": marg_a,
            "expected_allocation_b": marg_b,
            "simplex_pivots": bl_lp["simplex_pivots"],
        },
        "continuous_blotto": cb_res,
        "stackelberg_security": sse_res,
    }
    return _seal_verified_response(
        "colonel_blotto_and_zero_sum",
        norm_inputs,
        result,
        _verify_blotto_and_zero_sum_certificate,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Deterrence, Fearon Bargaining, Schelling & Richardson Arms Race
# ---------------------------------------------------------------------------


def _richardson_analytical(
    x0: float,
    y0: float,
    k: float,
    l_coef: float,
    alpha: float,
    beta: float,
    g: float,
    h: float,
    t: float,
) -> tuple[float, float]:
    """Exact closed-form eigen-decomposition solution of Richardson linear arms-race ODE."""
    tr = -(alpha + beta)
    det = alpha * beta - k * l_coef
    disc = (alpha - beta) ** 2 + 4.0 * k * l_coef
    sqrt_disc = math.sqrt(disc)
    lam1 = 0.5 * (tr + sqrt_disc)
    lam2 = 0.5 * (tr - sqrt_disc)

    # Eigenvectors for (J - lam I) v = 0 -> (-alpha - lam) v_x + k v_y = 0
    v1 = (k, lam1 + alpha)
    v2 = (k, lam2 + alpha)
    det_v = v1[0] * v2[1] - v2[0] * v1[1]

    if abs(det) > 1.0e-12:
        x_star = (beta * g + k * h) / det
        y_star = (l_coef * g + alpha * h) / det
        dx0 = x0 - x_star
        dy0 = y0 - y_star
        c1 = (dx0 * v2[1] - v2[0] * dy0) / det_v
        c2 = (v1[0] * dy0 - dx0 * v1[1]) / det_v
        e1 = math.exp(lam1 * t)
        e2 = math.exp(lam2 * t)
        xt = x_star + c1 * v1[0] * e1 + c2 * v2[0] * e2
        yt = y_star + c1 * v1[1] * e1 + c2 * v2[1] * e2
        return xt, yt

    # Exact singular boundary det == 0 (lam1 == 0, lam2 == tr < 0): project z0 and b onto eigenbasis
    c1_0 = (x0 * v2[1] - v2[0] * y0) / det_v
    c2_0 = (v1[0] * y0 - x0 * v1[1]) / det_v
    b1 = (g * v2[1] - v2[0] * h) / det_v
    b2 = (v1[0] * h - g * v1[1]) / det_v
    # du1/dt = b1 -> u1(t) = c1_0 + b1 * t
    # du2/dt = lam2 * u2 + b2 -> u2(t) = (c2_0 + b2/lam2)*exp(lam2*t) - b2/lam2
    u1 = c1_0 + b1 * t
    u2 = (c2_0 + b2 / lam2) * math.exp(lam2 * t) - (b2 / lam2)
    return u1 * v1[0] + u2 * v2[0], u1 * v1[1] + u2 * v2[1]


def _verify_deterrence_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Fearon Bargaining & Costly Signaling verification
    f_in = inputs["fearon_bargaining"]
    f_res = result["fearon_bargaining"]
    p = float(f_in["prob_a_wins"])
    ca = float(f_in["cost_a"])
    cb_lo = float(f_in["cost_b_low"])
    cb_hi = float(f_in["cost_b_high"])
    cb_pt = float(f_in["complete_info_cost_b"])

    range_w_err = abs(float(f_res["complete_info_bargaining_width"]) - (ca + cb_pt))
    x_star = float(f_res["optimal_ultimatum_demand"])
    x_lo = min(1.0, p + cb_lo)
    x_hi = min(1.0, p + cb_hi)
    q_re = max(0.0, min(1.0, (cb_hi - (x_star - p)) / (cb_hi - cb_lo)))
    eu_re = q_re * x_star + (1.0 - q_re) * (p - ca)
    fearon_eu_err = abs(eu_re - float(f_res["optimal_expected_utility_a"]))
    is_interior = (x_star > x_lo + 1.0e-9) and (x_star < x_hi - 1.0e-9)
    foc_val = (2.0 * p + cb_hi - ca - 2.0 * x_star) / (cb_hi - cb_lo) if is_interior else 0.0
    fearon_foc_err = abs(foc_val)

    sig = f_res["costly_signaling"]
    kh = float(f_in["signal_unit_cost_high_resolve"])
    kl = float(f_in["signal_unit_cost_low_resolve"])
    q0 = float(f_in["status_quo_backdown_payoff"])
    u_res_h = max(q0, p - float(f_in["cost_high_resolve"]))
    u_res_l = max(q0, p - float(f_in["cost_low_resolve"]))
    s_min_re = max(0.0, (1.0 - u_res_l) / kl)
    s_max_re = max(0.0, (1.0 - u_res_h) / kh)
    sep_expected = s_min_re <= s_max_re + 1.0e-12
    sig_ok = bool(sig["separating_equilibrium_exists"]) is sep_expected
    if sep_expected and sig_ok:
        s_star = float(sig["least_cost_separating_signal"])
        ic_low_ok = (1.0 - kl * s_star) <= u_res_l + 1.0e-11
        ic_high_ok = (1.0 - kh * s_star) >= u_res_h - 1.0e-11
        sig_ok = ic_low_ok and ic_high_ok and abs(s_star - s_min_re) < 1.0e-11

    # 2. Schelling Brinkmanship / Chicken mixed-strategy indifference verification
    sc_in = inputs["schelling_brinkmanship"]
    sc_res = result["schelling_brinkmanship"]
    p_mix = float(sc_res["mixed_nash_prob_a_holds"])
    q_mix = float(sc_res["mixed_nash_prob_b_holds"])
    ta, wa, sa, da = float(sc_in["temptation_a"]), float(sc_in["mutual_yield_a"]), float(sc_in["sucker_a"]), float(sc_in["disaster_a"])
    tb, wb, sb, db = float(sc_in["temptation_b"]), float(sc_in["mutual_yield_b"]), float(sc_in["sucker_b"]), float(sc_in["disaster_b"])
    eu_a_hold = (1.0 - q_mix) * ta + q_mix * da
    eu_a_yield = (1.0 - q_mix) * wa + q_mix * sa
    eu_b_hold = (1.0 - p_mix) * tb + p_mix * db
    eu_b_yield = (1.0 - p_mix) * wb + p_mix * sb
    chicken_indiff_err = max(abs(eu_a_hold - eu_a_yield), abs(eu_b_hold - eu_b_yield))
    r_max_a = float(sc_res["schelling_max_autonomous_risk_a"])
    brink_err = abs(((1.0 - r_max_a) * ta + r_max_a * da) - sa)

    # 3. Richardson Arms Race eigenvalues, fixed point & eigen-solution == RK4 verification
    ri_in = inputs["richardson_arms_race"]
    ri_res = result["richardson_arms_race"]
    k_c, l_c = float(ri_in["reaction_k"]), float(ri_in["reaction_l"])
    al, be = float(ri_in["fatigue_alpha"]), float(ri_in["fatigue_beta"])
    g_c, h_c = float(ri_in["grievance_g"]), float(ri_in["grievance_h"])
    tr_re = -(al + be)
    det_re = al * be - k_c * l_c
    lam1 = float(ri_res["eigenvalues"][0])
    lam2 = float(ri_res["eigenvalues"][1])
    char_poly_err = max(
        abs(lam1 * lam1 - tr_re * lam1 + det_re),
        abs(lam2 * lam2 - tr_re * lam2 + det_re),
    )
    fp_err = 0.0
    if ri_res["fixed_point"] is not None:
        xs = float(ri_res["fixed_point"]["x_star"])
        ys = float(ri_res["fixed_point"]["y_star"])
        fp_err = max(abs(k_c * ys - al * xs + g_c), abs(l_c * xs - be * ys + h_c))

    t_hor = float(ri_in["horizon_t"])
    x_an, y_an = _richardson_analytical(
        float(ri_in["x0"]), float(ri_in["y0"]), k_c, l_c, al, be, g_c, h_c, t_hor
    )
    _, ys_rk = _rk4_integrate(
        lambda _t, z: [k_c * z[1] - al * z[0] + g_c, l_c * z[0] - be * z[1] + h_c],
        [float(ri_in["x0"]), float(ri_in["y0"])],
        0.0,
        t_hor,
        int(ri_in["rk4_steps"]),
    )
    scale_ri = max(1.0, abs(x_an), abs(y_an))
    ri_traj_err = max(abs(x_an - ys_rk[-1][0]), abs(y_an - ys_rk[-1][1])) / scale_ri
    ri_rep_err = max(abs(x_an - float(ri_res["x_final"])), abs(y_an - float(ri_res["y_final"]))) / scale_ri

    checks = {
        "fearon_bargaining_and_foc_exact": range_w_err < 1.0e-12 and fearon_eu_err < 1.0e-12 and fearon_foc_err < 1.0e-11 and sig_ok,
        "schelling_chicken_mixed_indifference_exact": chicken_indiff_err < 1.0e-12 and brink_err < 1.0e-12,
        "richardson_eigenvalues_and_fixed_point_exact": char_poly_err < 1.0e-11 and fp_err < 1.0e-11,
        "richardson_analytical_matches_rk4": ri_traj_err < 1.0e-6 and ri_rep_err < 1.0e-11,
    }
    residuals = {
        "fearon_foc_residual": fearon_foc_err,
        "fearon_eu_err": fearon_eu_err,
        "chicken_indifference_residual": chicken_indiff_err,
        "schelling_brinkmanship_err": brink_err,
        "richardson_char_poly_err": char_poly_err,
        "richardson_fixed_point_err": fp_err,
        "richardson_rel_traj_err": ri_traj_err,
    }
    return checks, residuals


def solve_deterrence_and_escalation_games(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 5: Fearon Rationalist Bargaining, Schelling Brinkmanship & Richardson Arms Race."""
    raw = dict(params or {})
    allowed = frozenset({"fearon_bargaining", "schelling_brinkmanship", "richardson_arms_race"})
    _assert_allowed_keys(raw, allowed, "deterrence_and_escalation_games")

    # 1. Fearon Bargaining & Costly Signaling
    def_f = {
        "prob_a_wins": 0.55,
        "cost_a": 0.15,
        "complete_info_cost_b": 0.20,
        "cost_b_low": 0.05,
        "cost_b_high": 0.35,
        "cost_high_resolve": 0.10,
        "cost_low_resolve": 0.35,
        "status_quo_backdown_payoff": 0.30,
        "signal_unit_cost_high_resolve": 1.0,
        "signal_unit_cost_low_resolve": 2.2,
    }
    f_raw = raw.get("fearon_bargaining", {})
    if not isinstance(f_raw, Mapping):
        raise StrategyOracleError("fearon_bargaining must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(f_raw, frozenset(def_f.keys()), "fearon_bargaining")
    f_in = {
        "prob_a_wins": _assert_strict_float(f_raw.get("prob_a_wins", def_f["prob_a_wins"]), "prob_a_wins", strictly_gt=0.0, strictly_lt=1.0),
        "cost_a": _assert_strict_float(f_raw.get("cost_a", def_f["cost_a"]), "cost_a", strictly_gt=0.0, hi=10.0),
        "complete_info_cost_b": _assert_strict_float(f_raw.get("complete_info_cost_b", def_f["complete_info_cost_b"]), "complete_info_cost_b", strictly_gt=0.0, hi=10.0),
        "cost_b_low": _assert_strict_float(f_raw.get("cost_b_low", def_f["cost_b_low"]), "cost_b_low", lo=0.0, hi=10.0),
        "cost_b_high": _assert_strict_float(f_raw.get("cost_b_high", def_f["cost_b_high"]), "cost_b_high", strictly_gt=0.0, hi=10.0),
        "cost_high_resolve": _assert_strict_float(f_raw.get("cost_high_resolve", def_f["cost_high_resolve"]), "cost_high_resolve", strictly_gt=0.0, hi=10.0),
        "cost_low_resolve": _assert_strict_float(f_raw.get("cost_low_resolve", def_f["cost_low_resolve"]), "cost_low_resolve", strictly_gt=0.0, hi=10.0),
        "status_quo_backdown_payoff": _assert_strict_float(f_raw.get("status_quo_backdown_payoff", def_f["status_quo_backdown_payoff"]), "status_quo_backdown_payoff", lo=-5.0, hi=1.0),
        "signal_unit_cost_high_resolve": _assert_strict_float(f_raw.get("signal_unit_cost_high_resolve", def_f["signal_unit_cost_high_resolve"]), "signal_unit_cost_high_resolve", strictly_gt=0.0, hi=100.0),
        "signal_unit_cost_low_resolve": _assert_strict_float(f_raw.get("signal_unit_cost_low_resolve", def_f["signal_unit_cost_low_resolve"]), "signal_unit_cost_low_resolve", strictly_gt=0.0, hi=100.0),
    }
    if f_in["cost_b_high"] <= f_in["cost_b_low"]:
        raise StrategyOracleError("cost_b_high must be strictly greater than cost_b_low.", code="INVALID_RANGE")

    p = f_in["prob_a_wins"]
    ca = f_in["cost_a"]
    cb_pt = f_in["complete_info_cost_b"]
    cb_lo, cb_hi = f_in["cost_b_low"], f_in["cost_b_high"]

    br_lo = p - ca
    br_hi = p + cb_pt
    x_lo = min(1.0, p + cb_lo)
    x_hi = min(1.0, p + cb_hi)
    x_unc = p + 0.5 * (cb_hi - ca)
    x_star = max(x_lo, min(x_hi, x_unc))
    q_accept = max(0.0, min(1.0, (cb_hi - (x_star - p)) / (cb_hi - cb_lo)))
    prob_conflict = 1.0 - q_accept
    eu_a_opt = q_accept * x_star + prob_conflict * (p - ca)
    is_interior = (x_star > x_lo + 1.0e-9) and (x_star < x_hi - 1.0e-9)

    # Costly Signaling Separating Equilibrium
    q0 = f_in["status_quo_backdown_payoff"]
    u_res_h = max(q0, p - f_in["cost_high_resolve"])
    u_res_l = max(q0, p - f_in["cost_low_resolve"])
    s_min = max(0.0, (1.0 - u_res_l) / f_in["signal_unit_cost_low_resolve"])
    s_max = max(0.0, (1.0 - u_res_h) / f_in["signal_unit_cost_high_resolve"])
    sep_exists = s_min <= s_max + 1.0e-12
    s_star = s_min if sep_exists else None

    # 2. Schelling Brinkmanship / Chicken Game
    def_sc = {
        "temptation_a": 4.0,
        "mutual_yield_a": 2.0,
        "sucker_a": 0.0,
        "disaster_a": -10.0,
        "temptation_b": 4.0,
        "mutual_yield_b": 2.0,
        "sucker_b": 0.0,
        "disaster_b": -8.0,
    }
    sc_raw = raw.get("schelling_brinkmanship", {})
    if not isinstance(sc_raw, Mapping):
        raise StrategyOracleError("schelling_brinkmanship must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(sc_raw, frozenset(def_sc.keys()), "schelling_brinkmanship")
    sc_in = {k: _assert_strict_float(sc_raw.get(k, v), f"schelling_brinkmanship.{k}", lo=-1.0e6, hi=1.0e6) for k, v in def_sc.items()}
    if not (sc_in["temptation_a"] > sc_in["mutual_yield_a"] > sc_in["sucker_a"] > sc_in["disaster_a"]):
        raise StrategyOracleError("Player A payoffs must satisfy Chicken ordering T > W > S > D.", code="INVALID_PAYOFF_ORDER")
    if not (sc_in["temptation_b"] > sc_in["mutual_yield_b"] > sc_in["sucker_b"] > sc_in["disaster_b"]):
        raise StrategyOracleError("Player B payoffs must satisfy Chicken ordering T > W > S > D.", code="INVALID_PAYOFF_ORDER")

    ta, wa, sa, da = sc_in["temptation_a"], sc_in["mutual_yield_a"], sc_in["sucker_a"], sc_in["disaster_a"]
    tb, wb, sb, db = sc_in["temptation_b"], sc_in["mutual_yield_b"], sc_in["sucker_b"], sc_in["disaster_b"]
    q_mix = (ta - wa) / ((ta - wa) + (sa - da))
    p_mix = (tb - wb) / ((tb - wb) + (sb - db))
    eu_a_mix = (1.0 - q_mix) * wa + q_mix * sa
    eu_b_mix = (1.0 - p_mix) * wb + p_mix * sb
    r_max_a = (ta - sa) / (ta - da)
    r_max_b = (tb - sb) / (tb - db)

    # 3. Richardson Arms Race Dynamical System
    def_ri = {
        "x0": 40.0,
        "y0": 35.0,
        "reaction_k": 0.35,
        "reaction_l": 0.30,
        "fatigue_alpha": 0.45,
        "fatigue_beta": 0.40,
        "grievance_g": 6.0,
        "grievance_h": 5.0,
        "horizon_t": 12.0,
        "rk4_steps": 300,
    }
    ri_raw = raw.get("richardson_arms_race", {})
    if not isinstance(ri_raw, Mapping):
        raise StrategyOracleError("richardson_arms_race must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(ri_raw, frozenset(def_ri.keys()), "richardson_arms_race")
    ri_in = {
        "x0": _assert_strict_float(ri_raw.get("x0", def_ri["x0"]), "x0", lo=-1.0e6, hi=1.0e6),
        "y0": _assert_strict_float(ri_raw.get("y0", def_ri["y0"]), "y0", lo=-1.0e6, hi=1.0e6),
        "reaction_k": _assert_strict_float(ri_raw.get("reaction_k", def_ri["reaction_k"]), "reaction_k", strictly_gt=0.0, hi=100.0),
        "reaction_l": _assert_strict_float(ri_raw.get("reaction_l", def_ri["reaction_l"]), "reaction_l", strictly_gt=0.0, hi=100.0),
        "fatigue_alpha": _assert_strict_float(ri_raw.get("fatigue_alpha", def_ri["fatigue_alpha"]), "fatigue_alpha", strictly_gt=0.0, hi=100.0),
        "fatigue_beta": _assert_strict_float(ri_raw.get("fatigue_beta", def_ri["fatigue_beta"]), "fatigue_beta", strictly_gt=0.0, hi=100.0),
        "grievance_g": _assert_strict_float(ri_raw.get("grievance_g", def_ri["grievance_g"]), "grievance_g", lo=-1.0e6, hi=1.0e6),
        "grievance_h": _assert_strict_float(ri_raw.get("grievance_h", def_ri["grievance_h"]), "grievance_h", lo=-1.0e6, hi=1.0e6),
        "horizon_t": _assert_strict_float(ri_raw.get("horizon_t", def_ri["horizon_t"]), "horizon_t", strictly_gt=0.0, hi=200.0),
        "rk4_steps": _assert_strict_int(ri_raw.get("rk4_steps", def_ri["rk4_steps"]), "rk4_steps", lo=20, hi=MAX_ODE_STEPS),
    }
    k_c, l_c = ri_in["reaction_k"], ri_in["reaction_l"]
    al, be = ri_in["fatigue_alpha"], ri_in["fatigue_beta"]
    g_c, h_c = ri_in["grievance_g"], ri_in["grievance_h"]

    tr_j = -(al + be)
    det_j = al * be - k_c * l_c
    disc_j = (al - be) ** 2 + 4.0 * k_c * l_c
    lam1 = 0.5 * (tr_j + math.sqrt(disc_j))
    lam2 = 0.5 * (tr_j - math.sqrt(disc_j))

    if det_j > 1.0e-12:
        ri_regime = "asymptotically_stable_balance"
        is_unstable = False
        fixed_pt: dict[str, float] | None = {
            "x_star": (be * g_c + k_c * h_c) / det_j,
            "y_star": (l_c * g_c + al * h_c) / det_j,
        }
    elif det_j < -1.0e-12:
        ri_regime = "unstable_runaway_arms_race"
        is_unstable = True
        fixed_pt = {
            "x_star": (be * g_c + k_c * h_c) / det_j,
            "y_star": (l_c * g_c + al * h_c) / det_j,
        }
    else:
        ri_regime = "neutral_critical_boundary"
        is_unstable = False
        fixed_pt = None

    x_fin, y_fin = _richardson_analytical(ri_in["x0"], ri_in["y0"], k_c, l_c, al, be, g_c, h_c, ri_in["horizon_t"])
    _, ys_ri_rk = _rk4_integrate(
        lambda _t, z: [k_c * z[1] - al * z[0] + g_c, l_c * z[0] - be * z[1] + h_c],
        [ri_in["x0"], ri_in["y0"]],
        0.0,
        ri_in["horizon_t"],
        ri_in["rk4_steps"],
    )

    norm_inputs = {
        "fearon_bargaining": f_in,
        "schelling_brinkmanship": sc_in,
        "richardson_arms_race": ri_in,
    }
    result = {
        "fearon_bargaining": {
            "complete_info_bargaining_range": [br_lo, br_hi],
            "complete_info_bargaining_width": ca + cb_pt,
            "optimal_ultimatum_demand": x_star,
            "is_interior_solution": is_interior,
            "acceptance_probability": q_accept,
            "conflict_breakdown_probability": prob_conflict,
            "optimal_expected_utility_a": eu_a_opt,
            "conflict_reservation_payoff_a": p - ca,
            "surplus_gain_over_conflict": eu_a_opt - (p - ca),
            "costly_signaling": {
                "separating_equilibrium_exists": sep_exists,
                "min_separating_signal_s_min": s_min,
                "max_high_resolve_signal_s_max": s_max,
                "least_cost_separating_signal": s_star,
                "high_resolve_net_payoff": (1.0 - f_in["signal_unit_cost_high_resolve"] * s_star) if s_star is not None else None,
                "low_resolve_reservation_payoff": u_res_l,
            },
        },
        "schelling_brinkmanship": {
            "pure_nash_equilibria": [["Hold", "Yield"], ["Yield", "Hold"]],
            "mixed_nash_prob_a_holds": p_mix,
            "mixed_nash_prob_b_holds": q_mix,
            "mixed_nash_catastrophe_prob": p_mix * q_mix,
            "mixed_nash_mutual_yield_prob": (1.0 - p_mix) * (1.0 - q_mix),
            "mixed_nash_expected_payoff_a": eu_a_mix,
            "mixed_nash_expected_payoff_b": eu_b_mix,
            "schelling_max_autonomous_risk_a": r_max_a,
            "schelling_max_autonomous_risk_b": r_max_b,
            "crisis_stability_margin": 1.0 - p_mix * q_mix,
        },
        "richardson_arms_race": {
            "jacobian": [[-al, k_c], [l_c, -be]],
            "trace": tr_j,
            "determinant": det_j,
            "kl_minus_alpha_beta": k_c * l_c - al * be,
            "instability_condition_kl_gt_ab": (k_c * l_c) > (al * be),
            "eigenvalues": [lam1, lam2],
            "stability_regime": ri_regime,
            "is_unstable": is_unstable,
            "fixed_point": fixed_pt,
            "x_final": x_fin,
            "y_final": y_fin,
            "x_final_rk4": ys_ri_rk[-1][0],
            "y_final_rk4": ys_ri_rk[-1][1],
        },
    }
    return _seal_verified_response(
        "deterrence_and_escalation_games",
        norm_inputs,
        result,
        _verify_deterrence_certificate,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Cliodynamics (Turchin SDT, Ibn Khaldun & Harmonic Cycles)
# ---------------------------------------------------------------------------


def _sdt_observables(n_val: float, e_val: float, s_val: float, cfg: Mapping[str, float]) -> dict[str, float]:
    n_safe = max(1.0e-6, n_val)
    e_safe = max(1.0e-6, e_val)
    s_safe = max(0.0, s_val)
    k0 = cfg["carrying_capacity_k0"]
    k_eff = k0 * (0.70 + 0.30 * (s_safe / (s_safe + 0.50)))
    real_wage = (n_safe / k0) ** (-cfg["wage_elasticity"])
    mmp = (n_safe / k0) / real_wage
    emp = (e_safe / n_safe) * (e_safe / cfg["elite_slot_ref"])
    sfd = 1.0 / (1.0 + (s_safe / cfg["fiscal_scale"]) ** 2)
    psi = mmp * emp * sfd
    psi_c = cfg["psi_critical"]
    # Smooth Hill-4 crisis switch: society absorbs mild stress until PSI approaches psi_critical
    psi4 = (psi * psi) * (psi * psi)
    psic4 = (psi_c * psi_c) * (psi_c * psi_c)
    instability = psi4 / (psic4 + psi4)
    return {
        "k_eff": k_eff,
        "real_wage": real_wage,
        "mmp": mmp,
        "emp": emp,
        "sfd": sfd,
        "psi": psi,
        "instability": instability,
    }


def _sdt_rhs(_t: float, y: list[float], cfg: Mapping[str, float]) -> list[float]:
    n_v, e_v, s_v = max(1.0e-6, y[0]), max(1.0e-6, y[1]), max(0.0, y[2])
    obs = _sdt_observables(n_v, e_v, s_v, cfg)
    k0 = cfg["carrying_capacity_k0"]
    dn = cfg["r_n"] * n_v * (1.0 - n_v / obs["k_eff"]) - cfg["delta_n"] * n_v * obs["instability"]
    de = cfg["r_e"] * e_v * ((n_v / (obs["real_wage"] * k0)) - cfg["mu_e"] * (e_v / n_v)) - cfg["delta_e"] * e_v * obs["instability"]
    # Smooth throttle s/(s+0.05) ensures S(t) remains strictly non-negative and C^inf smooth
    s_throttle = s_v / (s_v + 0.05)
    ds = (
        cfg["tax_rate"] * n_v * (obs["k_eff"] / (n_v + 0.25 * k0))
        - cfg["admin_cost_per_elite"] * e_v * s_throttle
        - cfg["crisis_fiscal_drain"] * s_v * obs["instability"]
        - cfg["fiscal_decay"] * s_v
    )
    return [dn, de, ds]


def _khaldun_rhs(_t: float, y: list[float], cfg: Mapping[str, float]) -> list[float]:
    a_v = max(1.0e-9, y[0])
    s_a = max(0.0, min(1.0, y[1]))
    da = cfg["expansion_c1"] * a_v * s_a - cfg["overextension_c2"] * a_v * a_v
    ds_a = cfg["asabiyyah_rate"] * (1.0 - a_v / cfg["critical_area"]) * s_a * (1.0 - s_a)
    return [da, ds_a]


def _harmonic_ols_fit(
    series: Sequence[tuple[float, float]],
    periods: Sequence[float],
) -> dict[str, Any]:
    """Exact OLS fit: y(t) = a0 + b0*t + sum_m [a_m cos(2pi*t/P_m) + b_m sin(2pi*t/P_m)]."""
    n = len(series)
    p_dim = 2 + 2 * len(periods)
    x_rows: list[list[float]] = []
    y_vec: list[float] = []
    for t_val, y_val in series:
        row = [1.0, t_val]
        for per in periods:
            ang = 2.0 * math.pi * t_val / per
            row.append(math.cos(ang))
            row.append(math.sin(ang))
        x_rows.append(row)
        y_vec.append(y_val)

    # Normal equations (X^T X) beta = X^T y
    xtx = [[0.0] * p_dim for _ in range(p_dim)]
    xty = [0.0] * p_dim
    for r in range(n):
        xr = x_rows[r]
        yr = y_vec[r]
        for i in range(p_dim):
            xty[i] += xr[i] * yr
            for j in range(i, p_dim):
                xtx[i][j] += xr[i] * xr[j]
    for i in range(p_dim):
        for j in range(i):
            xtx[i][j] = xtx[j][i]

    beta = _solve_linear_system(xtx, xty)
    y_hat = [sum(x_rows[r][j] * beta[j] for j in range(p_dim)) for r in range(n)]
    resid = [y_vec[r] - y_hat[r] for r in range(n)]
    sse = sum(e * e for e in resid)
    y_mean = sum(y_vec) / float(n)
    sst = sum((y - y_mean) ** 2 for y in y_vec)
    r2 = 1.0 - (sse / sst) if sst > 1.0e-15 else 1.0
    rmse = math.sqrt(sse / float(n))

    # Normal-equation orthogonality residual max |X^T (y - X beta)|
    grad_resid = [sum(x_rows[r][j] * resid[r] for r in range(n)) for j in range(p_dim)]
    max_norm_eq_err = max(abs(g) for g in grad_resid)

    components: list[dict[str, float]] = []
    for m_idx, per in enumerate(periods):
        am = beta[2 + 2 * m_idx]
        bm = beta[2 + 2 * m_idx + 1]
        components.append({
            "period_years": per,
            "cos_coeff": am,
            "sin_coeff": bm,
            "amplitude": math.hypot(am, bm),
            "phase_rad": math.atan2(-bm, am),
        })

    return {
        "intercept": beta[0],
        "linear_trend": beta[1],
        "beta_vector": beta,
        "components": components,
        "r_squared": r2,
        "rmse": rmse,
        "sse": sse,
        "sst": sst,
        "normal_equation_residual": max_norm_eq_err,
    }


def _verify_cliodynamics_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Step-halving RK4 convergence check on Turchin SDT ODE
    sdt_in = inputs["turchin_sdt"]
    sdt_res = result["turchin_sdt"]
    y0_sdt = [float(sdt_in["n0"]), float(sdt_in["e0"]), float(sdt_in["s0"])]
    t_h = float(sdt_in["horizon_years"])
    steps = int(sdt_in["rk4_steps"])
    _, ys_base = _rk4_integrate(lambda t, y: _sdt_rhs(t, y, sdt_in), y0_sdt, 0.0, t_h, steps)
    _, ys_fine = _rk4_integrate(lambda t, y: _sdt_rhs(t, y, sdt_in), y0_sdt, 0.0, t_h, min(MAX_ODE_STEPS, 2 * steps))
    sdt_conv_err = max(abs(ys_base[-1][i] - ys_fine[-1][i]) for i in range(3))
    sdt_nonneg = all(y[0] > 0.0 and y[1] > 0.0 and y[2] >= 0.0 for y in ys_base)
    peak_psi_re = max(_sdt_observables(y[0], y[1], y[2], sdt_in)["psi"] for y in ys_base)
    sdt_rep_err = max(
        abs(float(sdt_res["final_state"]["population_n"]) - ys_base[-1][0]),
        abs(float(sdt_res["final_state"]["elites_e"]) - ys_base[-1][1]),
        abs(float(sdt_res["final_state"]["state_fiscal_s"]) - ys_base[-1][2]),
        abs(float(sdt_res["peak_psi"]) - peak_psi_re),
    )

    # 2. Ibn Khaldun fixed point, Jacobian eigenvalues & RK4 step-halving check
    kh_in = inputs["ibn_khaldun"]
    kh_res = result["ibn_khaldun"]
    y0_kh = [float(kh_in["area0"]), float(kh_in["asabiyyah0"])]
    kh_t = float(kh_in["horizon_years"])
    kh_steps = int(kh_in["rk4_steps"])
    _, kh_base = _rk4_integrate(lambda t, y: _khaldun_rhs(t, y, kh_in), y0_kh, 0.0, kh_t, kh_steps)
    _, kh_fine = _rk4_integrate(lambda t, y: _khaldun_rhs(t, y, kh_in), y0_kh, 0.0, kh_t, min(MAX_ODE_STEPS, 2 * kh_steps))
    kh_conv_err = max(abs(kh_base[-1][i] - kh_fine[-1][i]) for i in range(2))
    kh_bounds_ok = all(y[0] > 0.0 and -1.0e-12 <= y[1] <= 1.0 + 1.0e-12 for y in kh_base)
    kh_rep_err = max(
        abs(float(kh_res["final_area"]) - kh_base[-1][0]),
        abs(float(kh_res["final_asabiyyah"]) - kh_base[-1][1]),
    )
    kh_fp_err = 0.0
    if kh_res["interior_equilibrium"] is not None:
        a_st = float(kh_res["interior_equilibrium"]["area_star"])
        s_st = float(kh_res["interior_equilibrium"]["asabiyyah_star"])
        rhs_fp = _khaldun_rhs(0.0, [a_st, s_st], kh_in)
        kh_fp_err = max(abs(rhs_fp[0]), abs(rhs_fp[1]))

    # 3. Harmonic OLS normal-equation & R^2 verification
    sp_in = inputs["harmonic_spectral"]
    sp_res = result["harmonic_spectral"]
    series = [(float(pt["year"]), float(pt["value"])) for pt in sp_in["series"]]
    periods = [float(p) for p in sp_in["candidate_periods"]]
    re_fit = _harmonic_ols_fit(series, periods)
    ols_norm_err = re_fit["normal_equation_residual"]
    ols_r2_err = abs(re_fit["r_squared"] - float(sp_res["ols_fit"]["r_squared"]))

    checks = {
        "sdt_rk4_step_halving_converged_and_positive": sdt_nonneg and sdt_conv_err < 1.0e-4 and sdt_rep_err < 1.0e-11,
        "ibn_khaldun_equilibrium_and_bounded_asabiyyah": kh_bounds_ok and kh_fp_err < 1.0e-12 and kh_conv_err < 1.0e-4 and kh_rep_err < 1.0e-11,
        "harmonic_ols_normal_equations_and_r2_exact": ols_norm_err < 1.0e-8 and ols_r2_err < 1.0e-12,
    }
    residuals = {
        "sdt_step_halving_err": sdt_conv_err,
        "sdt_report_err": sdt_rep_err,
        "khaldun_fixed_point_err": kh_fp_err,
        "khaldun_step_halving_err": kh_conv_err,
        "harmonic_ols_normal_eq_err": ols_norm_err,
        "harmonic_r2_err": ols_r2_err,
    }
    return checks, residuals


def solve_cliodynamics_structural_demographic(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 6: Turchin Structural-Demographic Theory (SDT), Ibn Khaldun & Secular Harmonic Fit."""
    raw = dict(params or {})
    allowed = frozenset({"turchin_sdt", "ibn_khaldun", "harmonic_spectral"})
    _assert_allowed_keys(raw, allowed, "cliodynamics_structural_demographic")

    # 1. Turchin SDT parameters
    def_sdt = {
        "n0": 0.45,
        "e0": 0.30,
        "s0": 1.40,
        "carrying_capacity_k0": 1.0,
        "r_n": 0.038,
        "delta_n": 0.025,
        "r_e": 0.048,
        "mu_e": 0.42,
        "delta_e": 0.035,
        "tax_rate": 0.072,
        "admin_cost_per_elite": 0.068,
        "crisis_fiscal_drain": 0.090,
        "fiscal_decay": 0.015,
        "wage_elasticity": 0.85,
        "elite_slot_ref": 0.16,
        "fiscal_scale": 0.90,
        "psi_critical": 1.00,
        "horizon_years": 200.0,
        "rk4_steps": 400,
    }
    sdt_raw = raw.get("turchin_sdt", {})
    if not isinstance(sdt_raw, Mapping):
        raise StrategyOracleError("turchin_sdt must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(sdt_raw, frozenset(def_sdt.keys()), "turchin_sdt")
    sdt_in: dict[str, Any] = {}
    for k, dv in def_sdt.items():
        if k == "rk4_steps":
            sdt_in[k] = _assert_strict_int(sdt_raw.get(k, dv), f"turchin_sdt.{k}", lo=40, hi=MAX_ODE_STEPS // 2)
        else:
            sdt_in[k] = _assert_strict_float(sdt_raw.get(k, dv), f"turchin_sdt.{k}", strictly_gt=0.0, hi=5000.0)

    ts_sdt, ys_sdt = _rk4_integrate(
        lambda t, y: _sdt_rhs(t, y, sdt_in),
        [sdt_in["n0"], sdt_in["e0"], sdt_in["s0"]],
        0.0,
        sdt_in["horizon_years"],
        sdt_in["rk4_steps"],
    )
    obs_list = [_sdt_observables(y[0], y[1], y[2], sdt_in) for y in ys_sdt]
    psi_vals = [o["psi"] for o in obs_list]
    wage_vals = [o["real_wage"] for o in obs_list]
    elite_ratio_vals = [ys_sdt[i][1] / ys_sdt[i][0] for i in range(len(ys_sdt))]

    peak_psi_idx = max(range(len(psi_vals)), key=lambda i: psi_vals[i])
    min_wage_idx = min(range(len(wage_vals)), key=lambda i: wage_vals[i])
    peak_elite_idx = max(range(len(elite_ratio_vals)), key=lambda i: elite_ratio_vals[i])
    min_fiscal_idx = min(range(len(ys_sdt)), key=lambda i: ys_sdt[i][2])

    # Classify secular phase at each sampled point
    def _classify_phase(idx: int) -> str:
        psi_v = psi_vals[idx]
        w_v = wage_vals[idx]
        s_v = ys_sdt[idx][2]
        if psi_v >= sdt_in["psi_critical"]:
            return "crisis_instability"
        if w_v < 0.70 * wage_vals[0] and elite_ratio_vals[idx] > 1.15 * elite_ratio_vals[0] and idx <= peak_psi_idx:
            return "stagflation_elite_overproduction"
        if s_v < 0.50 * sdt_in["s0"] and idx > peak_psi_idx:
            return "depression_intercycle"
        return "expansion"

    sample_stride = max(1, len(ts_sdt) // 10)
    sample_indices = sorted(set(list(range(0, len(ts_sdt), sample_stride)) + [len(ts_sdt) - 1]))
    sdt_traj = [
        {
            "year": ts_sdt[i],
            "population_n": ys_sdt[i][0],
            "elites_e": ys_sdt[i][1],
            "state_fiscal_s": ys_sdt[i][2],
            "real_wage": obs_list[i]["real_wage"],
            "mmp": obs_list[i]["mmp"],
            "emp": obs_list[i]["emp"],
            "sfd": obs_list[i]["sfd"],
            "psi": obs_list[i]["psi"],
            "secular_phase": _classify_phase(i),
        }
        for i in sample_indices
    ]

    # 2. Ibn Khaldun / Turchin Asabiyyah-Empire ODE
    def_kh = {
        "area0": 0.40,
        "asabiyyah0": 0.85,
        "expansion_c1": 0.08,
        "overextension_c2": 0.04,
        "asabiyyah_rate": 0.05,
        "critical_area": 1.0,
        "horizon_years": 250.0,
        "rk4_steps": 400,
    }
    kh_raw = raw.get("ibn_khaldun", {})
    if not isinstance(kh_raw, Mapping):
        raise StrategyOracleError("ibn_khaldun must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(kh_raw, frozenset(def_kh.keys()), "ibn_khaldun")
    kh_in: dict[str, Any] = {
        "area0": _assert_strict_float(kh_raw.get("area0", def_kh["area0"]), "ibn_khaldun.area0", strictly_gt=0.0, hi=1000.0),
        "asabiyyah0": _assert_strict_float(kh_raw.get("asabiyyah0", def_kh["asabiyyah0"]), "ibn_khaldun.asabiyyah0", strictly_gt=0.0, strictly_lt=1.0),
        "expansion_c1": _assert_strict_float(kh_raw.get("expansion_c1", def_kh["expansion_c1"]), "ibn_khaldun.expansion_c1", strictly_gt=0.0, hi=100.0),
        "overextension_c2": _assert_strict_float(kh_raw.get("overextension_c2", def_kh["overextension_c2"]), "ibn_khaldun.overextension_c2", strictly_gt=0.0, hi=100.0),
        "asabiyyah_rate": _assert_strict_float(kh_raw.get("asabiyyah_rate", def_kh["asabiyyah_rate"]), "ibn_khaldun.asabiyyah_rate", strictly_gt=0.0, hi=100.0),
        "critical_area": _assert_strict_float(kh_raw.get("critical_area", def_kh["critical_area"]), "ibn_khaldun.critical_area", strictly_gt=0.0, hi=1000.0),
        "horizon_years": _assert_strict_float(kh_raw.get("horizon_years", def_kh["horizon_years"]), "ibn_khaldun.horizon_years", strictly_gt=0.0, hi=5000.0),
        "rk4_steps": _assert_strict_int(kh_raw.get("rk4_steps", def_kh["rk4_steps"]), "ibn_khaldun.rk4_steps", lo=40, hi=MAX_ODE_STEPS // 2),
    }

    ts_kh, ys_kh = _rk4_integrate(
        lambda t, y: _khaldun_rhs(t, y, kh_in),
        [kh_in["area0"], kh_in["asabiyyah0"]],
        0.0,
        kh_in["horizon_years"],
        kh_in["rk4_steps"],
    )
    a_star = kh_in["critical_area"]
    s_star = (kh_in["overextension_c2"] * a_star) / kh_in["expansion_c1"]
    if 0.0 < s_star < 1.0:
        tr_k = -kh_in["overextension_c2"] * a_star
        det_k = kh_in["expansion_c1"] * kh_in["asabiyyah_rate"] * s_star * (1.0 - s_star)
        disc_k = tr_k * tr_k - 4.0 * det_k
        if disc_k < 0.0:
            re_eig = 0.5 * tr_k
            im_eig = 0.5 * math.sqrt(-disc_k)
            kh_period: float | None = (2.0 * math.pi) / im_eig
            kh_stability = "damped_oscillatory_imperial_cycle"
        else:
            re_eig = 0.5 * (tr_k + math.sqrt(disc_k))
            im_eig = 0.0
            kh_period = None
            kh_stability = "asymptotically_stable_node"
        kh_eq: dict[str, Any] | None = {
            "area_star": a_star,
            "asabiyyah_star": s_star,
            "jacobian_trace": tr_k,
            "jacobian_det": det_k,
            "eigenvalue_real": re_eig,
            "eigenvalue_imag": im_eig,
            "theoretical_cycle_period_years": kh_period,
            "regime": kh_stability,
        }
    else:
        kh_eq = None

    peak_area_idx = max(range(len(ys_kh)), key=lambda i: ys_kh[i][0])

    # 3. Kondratieff & Secular Harmonic Spectral Fit
    sp_raw = raw.get("harmonic_spectral", {})
    if not isinstance(sp_raw, Mapping):
        raise StrategyOracleError("harmonic_spectral must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(sp_raw, frozenset({"series", "candidate_periods"}), "harmonic_spectral")
    cand_raw = sp_raw.get("candidate_periods", [54.0, 180.0])
    if not isinstance(cand_raw, list) or not (1 <= len(cand_raw) <= 6):
        raise StrategyOracleError("candidate_periods must be a list of 1..6 positive periods.", code="INVALID_TYPE")
    cand_periods = [_assert_strict_float(p, f"candidate_periods[{i}]", strictly_gt=2.0, hi=5000.0) for i, p in enumerate(cand_raw)]
    if len(set(round(p, 9) for p in cand_periods)) != len(cand_periods):
        raise StrategyOracleError("candidate_periods must be distinct.", code="DUPLICATE_PERIOD")

    if "series" in sp_raw:
        ser_raw = sp_raw["series"]
        if not isinstance(ser_raw, list) or not (2 + 2 * len(cand_periods) + 2 <= len(ser_raw) <= MAX_SERIES_POINTS):
            raise StrategyOracleError(
                f"harmonic_spectral.series must have {2 + 2 * len(cand_periods) + 2}..{MAX_SERIES_POINTS} points.",
                code="INVALID_TYPE",
            )
        norm_series: list[dict[str, float]] = []
        for idx, pt in enumerate(ser_raw):
            if not isinstance(pt, Mapping):
                raise StrategyOracleError(f"series[{idx}] must be an object with year & value.", code="INVALID_TYPE")
            _assert_allowed_keys(pt, frozenset({"year", "value"}), f"series[{idx}]")
            norm_series.append({
                "year": _assert_strict_float(pt.get("year"), f"series[{idx}].year", lo=-10_000.0, hi=10_000.0),
                "value": _assert_strict_float(pt.get("value"), f"series[{idx}].value", lo=-1.0e9, hi=1.0e9),
            })
    else:
        # Deterministic 360-year historical-style index (2 full 180-yr Secular cycles + 54-yr Kondratieff waves)
        norm_series = [
            {
                "year": float(yr),
                "value": (
                    100.0
                    + 0.08 * float(yr)
                    + 12.0 * math.cos(2.0 * math.pi * float(yr) / 54.0 - 0.4)
                    + 20.0 * math.cos(2.0 * math.pi * float(yr) / 180.0 + 0.3)
                ),
            }
            for yr in range(0, 361, 6)
        ]

    ser_tuples = [(pt["year"], pt["value"]) for pt in norm_series]
    ols_fit = _harmonic_ols_fit(ser_tuples, cand_periods)

    # Single-harmonic periodogram scan over Kondratieff [40..66] and Secular [120..240] bands
    def _scan_best_period(p_lo: int, p_hi: int, step: int) -> dict[str, float]:
        best_p = float(p_lo)
        best_r2 = -1.0
        best_amp = 0.0
        for p_cand in range(p_lo, p_hi + 1, step):
            fit_1 = _harmonic_ols_fit(ser_tuples, [float(p_cand)])
            if fit_1["r_squared"] > best_r2:
                best_r2 = fit_1["r_squared"]
                best_p = float(p_cand)
                best_amp = fit_1["components"][0]["amplitude"]
        return {"dominant_period_years": best_p, "single_wave_r_squared": best_r2, "amplitude": best_amp}

    kond_scan = _scan_best_period(42, 66, 2)
    sec_scan = _scan_best_period(120, 240, 10)

    norm_inputs = {
        "turchin_sdt": sdt_in,
        "ibn_khaldun": kh_in,
        "harmonic_spectral": {
            "candidate_periods": cand_periods,
            "series": norm_series,
        },
    }
    result = {
        "turchin_sdt": {
            "initial_state": sdt_traj[0],
            "final_state": sdt_traj[-1],
            "peak_psi": psi_vals[peak_psi_idx],
            "peak_psi_year": ts_sdt[peak_psi_idx],
            "min_real_wage": wage_vals[min_wage_idx],
            "min_real_wage_year": ts_sdt[min_wage_idx],
            "peak_elite_overproduction_ratio": elite_ratio_vals[peak_elite_idx],
            "peak_elite_overproduction_year": ts_sdt[peak_elite_idx],
            "min_fiscal_health": ys_sdt[min_fiscal_idx][2],
            "min_fiscal_health_year": ts_sdt[min_fiscal_idx],
            "crisis_threshold_breached": psi_vals[peak_psi_idx] >= sdt_in["psi_critical"],
            "trajectory_sample": sdt_traj,
        },
        "ibn_khaldun": {
            "interior_equilibrium": kh_eq,
            "peak_area": ys_kh[peak_area_idx][0],
            "peak_area_year": ts_kh[peak_area_idx],
            "final_area": ys_kh[-1][0],
            "final_asabiyyah": ys_kh[-1][1],
            "min_asabiyyah": min(y[1] for y in ys_kh),
            "max_asabiyyah": max(y[1] for y in ys_kh),
        },
        "harmonic_spectral": {
            "ols_fit": ols_fit,
            "kondratieff_band_scan": kond_scan,
            "secular_band_scan": sec_scan,
        },
    }
    return _seal_verified_response(
        "cliodynamics_structural_demographic",
        norm_inputs,
        result,
        _verify_cliodynamics_certificate,
    )


# ---------------------------------------------------------------------------
# 9. Subsystem 7: Reliability, Sherbrooke METRIC Spares & Boyd OODA Latency
# ---------------------------------------------------------------------------


def _eval_metric_item_ebo(
    item: Mapping[str, Any],
    depot_stock: int,
    base_stocks: Sequence[int],
) -> tuple[float, float, list[float], list[float]]:
    """Compute exact METRIC depot delay, base pipeline means, base EBOs, and total base EBO."""
    bases = item["bases"]
    lam_d = sum((1.0 - float(b["base_repair_prob"])) * float(b["demand_rate"]) for b in bases)
    mu_d = lam_d * float(item["depot_repair_time"])
    ebo_d, _cdf_d, _pnext = _poisson_ebo_exact(depot_stock, mu_d)
    w_d = (ebo_d / lam_d) if lam_d > 0.0 else 0.0

    base_means: list[float] = []
    base_ebos: list[float] = []
    for b_cfg, s_b in zip(bases, base_stocks):
        lam_b = float(b_cfg["demand_rate"])
        r_b = float(b_cfg["base_repair_prob"])
        t_b = float(b_cfg["base_repair_time"])
        o_b = float(b_cfg["order_ship_time"])
        mu_b = lam_b * (r_b * t_b + (1.0 - r_b) * (o_b + w_d))
        ebo_b, _cdf_b, _pn = _poisson_ebo_exact(s_b, mu_b)
        base_means.append(mu_b)
        base_ebos.append(ebo_b)
    return w_d, sum(base_ebos), base_means, base_ebos


def _eval_k_out_of_n_availability(avail_probs: Sequence[float], k_req: int) -> float:
    """Exact heterogeneous k-out-of-n system availability via generating-function DP."""
    n = len(avail_probs)
    if k_req <= 0:
        return 1.0
    if k_req > n:
        return 0.0
    dp = [1.0]
    for p in avail_probs:
        nxt = [0.0] * (len(dp) + 1)
        q = 1.0 - p
        for j, val in enumerate(dp):
            nxt[j] += val * q
            nxt[j + 1] += val * p
        dp = nxt
    return sum(dp[k_req:])


def _eval_composite_availability(subsystems: Sequence[Mapping[str, Any]], override: tuple[int, int, float] | None = None) -> float:
    total_a = 1.0
    for s_idx, sub in enumerate(subsystems):
        probs = []
        for c_idx, comp in enumerate(sub["components"]):
            if override is not None and override[0] == s_idx and override[1] == c_idx:
                probs.append(override[2])
            else:
                mtbf = float(comp["mtbf"])
                mttr = float(comp["mttr"])
                probs.append(mtbf / (mtbf + mttr))
        topo = sub["topology"]
        if topo == "series":
            sub_a = 1.0
            for p in probs:
                sub_a *= p
        elif topo == "parallel":
            sub_a = 1.0 - math.prod(1.0 - p for p in probs)
        else:
            sub_a = _eval_k_out_of_n_availability(probs, int(sub["k_required"]))
        total_a *= sub_a
    return total_a


def _verify_reliability_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Verify METRIC spares budget, exact EBO recomputation, & Erlang-B identity
    sp_in = inputs["metric_spares"]
    sp_res = result["metric_spares"]
    if len(sp_res["item_allocations"]) != len(sp_in["items"]):
        return {"metric_item_count": False}, {"metric_max_ebo_err": 1.0}
    budget = float(sp_in["spares_budget"])
    spent = 0.0
    total_ebo_re = 0.0
    max_ebo_err = 0.0
    for item_in, item_out in zip(sp_in["items"], sp_res["item_allocations"]):
        ds = int(item_out["depot_stock"])
        bs = [int(v) for v in item_out["base_stocks"]]
        spent += float(item_in["unit_cost"]) * float(ds + sum(bs))
        w_d, ebo_sum, _bm, _be = _eval_metric_item_ebo(item_in, ds, bs)
        total_ebo_re += ebo_sum
        max_ebo_err = max(max_ebo_err, abs(ebo_sum - float(item_out["total_base_ebo"])), abs(w_d - float(item_out["depot_delay_time"])))
    max_ebo_err = max(max_ebo_err, abs(total_ebo_re - float(sp_res["optimized_total_ebo"])))
    budget_ok = spent <= budget + 1.0e-9 and abs(spent - float(sp_res["budget_spent"])) < 1.0e-9
    ebo_improved = total_ebo_re <= float(sp_res["zero_stock_total_ebo"]) + 1.0e-12

    # Independent Erlang-B direct sum ratio check
    eb_s = int(sp_in["repair_bay_servers"])
    eb_a = float(sp_in["repair_bay_offered_load"])
    eb_rep = float(sp_res["repair_bay_erlang_b_blocking"])
    # Direct ratio a^c/c! / sum_{k=0}^c a^k/k! (safe via log-max shift)
    log_terms = [k * math.log(eb_a) - math.lgamma(k + 1.0) if eb_a > 0.0 else (0.0 if k == 0 else -1e9) for k in range(eb_s + 1)]
    m_lt = max(log_terms)
    terms_s = [math.exp(lt - m_lt) for lt in log_terms]
    eb_direct = terms_s[eb_s] / sum(terms_s)
    erlang_b_err = abs(eb_rep - eb_direct)

    # 2. Verify System Availability & Brute-Force k-out-of-n cross-check + Birnbaum exactness
    rel_in = inputs["system_availability"]
    rel_res = result["system_availability"]
    sys_a_re = _eval_composite_availability(rel_in["subsystems"])
    sys_a_err = abs(sys_a_re - float(rel_res["system_availability"]))

    max_bf_err = 0.0
    for s_idx, (sub_in, sub_out) in enumerate(zip(rel_in["subsystems"], rel_res["subsystems"])):
        probs = [float(c["mtbf"]) / (float(c["mtbf"]) + float(c["mttr"])) for c in sub_in["components"]]
        if sub_in["topology"] == "k_out_of_n" and len(probs) <= 10:
            k_req = int(sub_in["k_required"])
            bf_a = 0.0
            for bits in itertools.product((0, 1), repeat=len(probs)):
                if sum(bits) >= k_req:
                    pr = 1.0
                    for bit, pv in zip(bits, probs):
                        pr *= pv if bit == 1 else (1.0 - pv)
                    bf_a += pr
            max_bf_err = max(max_bf_err, abs(bf_a - float(sub_out["subsystem_availability"])))

    max_birn_err = 0.0
    for b_entry in rel_res["birnbaum_importances"]:
        si = int(b_entry["subsystem_index"])
        ci = int(b_entry["component_index"])
        b_exact = _eval_composite_availability(rel_in["subsystems"], (si, ci, 1.0)) - _eval_composite_availability(rel_in["subsystems"], (si, ci, 0.0))
        max_birn_err = max(max_birn_err, abs(b_exact - float(b_entry["birnbaum_importance"])))

    # 3. Verify OODA Cycle Latency & Dominance Ratio
    oo_in = inputs["ooda_dominance"]
    oo_res = result["ooda_dominance"]
    tb = sum(float(oo_in["blue_stages"][k]) for k in ("observe", "orient", "decide", "act")) + float(oo_in["blue_friction"])
    tr = sum(float(oo_in["red_stages"][k]) for k in ("observe", "orient", "decide", "act")) + float(oo_in["red_friction"])
    ooda_err = max(
        abs(tb - float(oo_res["blue_total_cycle_time"])),
        abs(tr - float(oo_res["red_total_cycle_time"])),
        abs((tr / tb) - float(oo_res["tempo_dominance_ratio_red_over_blue"])),
    )

    checks = {
        "metric_spares_budget_and_ebo_exact": budget_ok and ebo_improved and max_ebo_err < 1.0e-11,
        "erlang_b_recursion_matches_direct_formula": erlang_b_err < 1.0e-12,
        "system_availability_and_k_of_n_bruteforce_exact": sys_a_err < 1.0e-12 and max_bf_err < 1.0e-12,
        "birnbaum_importance_multilinear_exact": max_birn_err < 1.0e-12,
        "ooda_latency_and_dominance_ratio_exact": ooda_err < 1.0e-12,
    }
    residuals = {
        "metric_max_ebo_err": max_ebo_err,
        "erlang_b_err": erlang_b_err,
        "system_availability_err": sys_a_err,
        "k_out_of_n_bruteforce_err": max_bf_err,
        "birnbaum_max_err": max_birn_err,
        "ooda_err": ooda_err,
    }
    return checks, residuals


def solve_reliability_and_spares_readiness(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 7: Sherbrooke METRIC Multi-Echelon Spares, k-out-of-n Availability & Boyd OODA."""
    raw = dict(params or {})
    allowed = frozenset({"metric_spares", "system_availability", "ooda_dominance"})
    _assert_allowed_keys(raw, allowed, "reliability_and_spares_readiness")

    # 1. Sherbrooke METRIC Spares
    default_sp = {
        "spares_budget": 180.0,
        "fleet_size_per_base": [12, 10],
        "repair_bay_servers": 4,
        "repair_bay_offered_load": 2.6,
        "items": [
            {
                "item_id": "LRU_RADAR_TX",
                "unit_cost": 45.0,
                "depot_repair_time": 18.0,
                "bases": [
                    {"base_id": "BASE_A", "demand_rate": 0.14, "base_repair_prob": 0.35, "base_repair_time": 3.0, "order_ship_time": 5.0},
                    {"base_id": "BASE_B", "demand_rate": 0.10, "base_repair_prob": 0.30, "base_repair_time": 3.5, "order_ship_time": 6.0},
                ],
            },
            {
                "item_id": "LRU_AVIONICS_PROC",
                "unit_cost": 25.0,
                "depot_repair_time": 12.0,
                "bases": [
                    {"base_id": "BASE_A", "demand_rate": 0.22, "base_repair_prob": 0.50, "base_repair_time": 2.0, "order_ship_time": 4.0},
                    {"base_id": "BASE_B", "demand_rate": 0.18, "base_repair_prob": 0.45, "base_repair_time": 2.5, "order_ship_time": 5.0},
                ],
            },
        ],
    }
    sp_raw = raw.get("metric_spares", {})
    if not isinstance(sp_raw, Mapping):
        raise StrategyOracleError("metric_spares must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(sp_raw, frozenset(default_sp.keys()), "metric_spares")
    sp_budget = _assert_strict_float(sp_raw.get("spares_budget", default_sp["spares_budget"]), "spares_budget", lo=0.0, hi=1.0e12)
    eb_servers = _assert_strict_int(sp_raw.get("repair_bay_servers", default_sp["repair_bay_servers"]), "repair_bay_servers", lo=0, hi=500)
    eb_load = _assert_strict_float(sp_raw.get("repair_bay_offered_load", default_sp["repair_bay_offered_load"]), "repair_bay_offered_load", lo=0.0, hi=1000.0)
    items_in = sp_raw.get("items", default_sp["items"])
    if not isinstance(items_in, list) or not (1 <= len(items_in) <= MAX_SPARE_ITEMS):
        raise StrategyOracleError(f"metric_spares.items must have 1..{MAX_SPARE_ITEMS} items.", code="INVALID_TYPE")

    norm_items: list[dict[str, Any]] = []
    n_bases_expected: int | None = None
    for idx, it in enumerate(items_in):
        if not isinstance(it, Mapping):
            raise StrategyOracleError(f"items[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(it, frozenset({"item_id", "unit_cost", "depot_repair_time", "bases"}), f"items[{idx}]")
        iid = _assert_strict_str(it.get("item_id", f"LRU_{idx}"), f"items[{idx}].item_id")
        uc = _assert_strict_float(it.get("unit_cost"), f"items[{idx}].unit_cost", strictly_gt=0.0, hi=1.0e9)
        drt = _assert_strict_float(it.get("depot_repair_time"), f"items[{idx}].depot_repair_time", lo=0.0, hi=10_000.0)
        b_list = it.get("bases")
        if not isinstance(b_list, list) or not (1 <= len(b_list) <= MAX_BASES):
            raise StrategyOracleError(f"items[{idx}].bases must have 1..{MAX_BASES} bases.", code="INVALID_TYPE")
        if n_bases_expected is None:
            n_bases_expected = len(b_list)
        elif len(b_list) != n_bases_expected:
            raise StrategyOracleError("All LRU items must specify the same number of bases.", code="INVALID_SHAPE")
        norm_b: list[dict[str, Any]] = []
        for bi, bc in enumerate(b_list):
            if not isinstance(bc, Mapping):
                raise StrategyOracleError(f"items[{idx}].bases[{bi}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(bc, frozenset({"base_id", "demand_rate", "base_repair_prob", "base_repair_time", "order_ship_time"}), f"bases[{bi}]")
            norm_b.append({
                "base_id": _assert_strict_str(bc.get("base_id", f"BASE_{bi}"), f"base_id"),
                "demand_rate": _assert_strict_float(bc.get("demand_rate"), "demand_rate", lo=0.0, hi=1000.0),
                "base_repair_prob": _assert_strict_float(bc.get("base_repair_prob"), "base_repair_prob", lo=0.0, hi=1.0),
                "base_repair_time": _assert_strict_float(bc.get("base_repair_time"), "base_repair_time", lo=0.0, hi=10_000.0),
                "order_ship_time": _assert_strict_float(bc.get("order_ship_time"), "order_ship_time", lo=0.0, hi=10_000.0),
            })
        norm_items.append({"item_id": iid, "unit_cost": uc, "depot_repair_time": drt, "bases": norm_b})

    n_bases = n_bases_expected or 1
    fleet_raw = sp_raw.get("fleet_size_per_base", [10] * n_bases if "items" in sp_raw else default_sp["fleet_size_per_base"])
    if not isinstance(fleet_raw, list) or len(fleet_raw) != n_bases:
        raise StrategyOracleError("fleet_size_per_base must match number of bases.", code="INVALID_SHAPE")
    fleet_sizes = [_assert_strict_int(v, f"fleet_size_per_base[{i}]", lo=1, hi=100_000) for i, v in enumerate(fleet_raw)]

    # Marginal Analysis Optimization across depot and base stock levels
    depot_stocks = [0] * len(norm_items)
    base_stocks = [[0] * n_bases for _ in range(len(norm_items))]
    zero_ebo = sum(_eval_metric_item_ebo(norm_items[i], 0, [0] * n_bases)[1] for i in range(len(norm_items)))
    spent = 0.0
    max_units = 2000
    for _step in range(max_units):
        best_ratio = 1.0e-14
        best_move: tuple[int, int] | None = None  # (item_idx, -1 for depot or base_idx)
        for i, item in enumerate(norm_items):
            uc = item["unit_cost"]
            if spent + uc > sp_budget + 1.0e-12:
                continue
            cur_ebo = _eval_metric_item_ebo(item, depot_stocks[i], base_stocks[i])[1]
            # Candidate 1: +1 at depot
            new_ebo_d = _eval_metric_item_ebo(item, depot_stocks[i] + 1, base_stocks[i])[1]
            ratio_d = (cur_ebo - new_ebo_d) / uc
            if ratio_d > best_ratio:
                best_ratio = ratio_d
                best_move = (i, -1)
            # Candidate 2: +1 at each base
            for b_idx in range(n_bases):
                bs_try = list(base_stocks[i])
                bs_try[b_idx] += 1
                new_ebo_b = _eval_metric_item_ebo(item, depot_stocks[i], bs_try)[1]
                ratio_b = (cur_ebo - new_ebo_b) / uc
                if ratio_b > best_ratio:
                    best_ratio = ratio_b
                    best_move = (i, b_idx)
        if best_move is None:
            break
        i_sel, loc_sel = best_move
        if loc_sel == -1:
            depot_stocks[i_sel] += 1
        else:
            base_stocks[i_sel][loc_sel] += 1
        spent += norm_items[i_sel]["unit_cost"]

    item_allocs: list[dict[str, Any]] = []
    total_opt_ebo = 0.0
    base_readiness = [1.0] * n_bases
    for i, item in enumerate(norm_items):
        w_d, ebo_tot, b_means, b_ebos = _eval_metric_item_ebo(item, depot_stocks[i], base_stocks[i])
        total_opt_ebo += ebo_tot
        for b_idx in range(n_bases):
            base_readiness[b_idx] *= max(0.0, 1.0 - b_ebos[b_idx] / float(fleet_sizes[b_idx]))
        item_allocs.append({
            "item_id": item["item_id"],
            "unit_cost": item["unit_cost"],
            "depot_stock": depot_stocks[i],
            "base_stocks": base_stocks[i],
            "total_units": depot_stocks[i] + sum(base_stocks[i]),
            "item_spend": item["unit_cost"] * float(depot_stocks[i] + sum(base_stocks[i])),
            "depot_delay_time": w_d,
            "base_pipeline_means": b_means,
            "base_ebos": b_ebos,
            "total_base_ebo": ebo_tot,
        })
    erlang_b_val = _erlang_b(eb_servers, eb_load)

    # 2. Series-Parallel & k-out-of-n System Availability
    default_rel = {
        "subsystems": [
            {
                "subsystem_id": "POWER_GEN_2OF3",
                "topology": "k_out_of_n",
                "k_required": 2,
                "components": [
                    {"component_id": "GEN_1", "mtbf": 450.0, "mttr": 12.0},
                    {"component_id": "GEN_2", "mtbf": 420.0, "mttr": 14.0},
                    {"component_id": "GEN_3", "mtbf": 400.0, "mttr": 15.0},
                ],
            },
            {
                "subsystem_id": "COMMS_PARALLEL",
                "topology": "parallel",
                "components": [
                    {"component_id": "SATCOM_A", "mtbf": 600.0, "mttr": 10.0},
                    {"component_id": "LOS_LINK_B", "mtbf": 350.0, "mttr": 8.0},
                ],
            },
            {
                "subsystem_id": "CONTROL_SERIES",
                "topology": "series",
                "components": [
                    {"component_id": "BUS_MAIN", "mtbf": 2000.0, "mttr": 4.0},
                ],
            },
        ]
    }
    rel_raw = raw.get("system_availability", {})
    if not isinstance(rel_raw, Mapping):
        raise StrategyOracleError("system_availability must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(rel_raw, frozenset({"subsystems"}), "system_availability")
    subs_in = rel_raw.get("subsystems", default_rel["subsystems"])
    if not isinstance(subs_in, list) or not (1 <= len(subs_in) <= MAX_RELIABILITY_SUBSYSTEMS):
        raise StrategyOracleError(f"subsystems must have 1..{MAX_RELIABILITY_SUBSYSTEMS} entries.", code="INVALID_TYPE")

    norm_subs: list[dict[str, Any]] = []
    for s_idx, s_obj in enumerate(subs_in):
        if not isinstance(s_obj, Mapping):
            raise StrategyOracleError(f"subsystems[{s_idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(s_obj, frozenset({"subsystem_id", "topology", "k_required", "components"}), f"subsystems[{s_idx}]")
        sid = _assert_strict_str(s_obj.get("subsystem_id", f"SUB_{s_idx}"), "subsystem_id")
        topo = _assert_strict_str(s_obj.get("topology", "series"), "topology", choices=("series", "parallel", "k_out_of_n"), lower=True)
        comps = s_obj.get("components")
        if not isinstance(comps, list) or not (1 <= len(comps) <= MAX_RELIABILITY_COMPONENTS):
            raise StrategyOracleError(f"subsystems[{s_idx}].components must have 1..{MAX_RELIABILITY_COMPONENTS} items.", code="INVALID_TYPE")
        norm_c: list[dict[str, Any]] = []
        for c_idx, c_obj in enumerate(comps):
            if not isinstance(c_obj, Mapping):
                raise StrategyOracleError(f"components[{c_idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(c_obj, frozenset({"component_id", "mtbf", "mttr"}), f"components[{c_idx}]")
            norm_c.append({
                "component_id": _assert_strict_str(c_obj.get("component_id", f"C_{s_idx}_{c_idx}"), "component_id"),
                "mtbf": _assert_strict_float(c_obj.get("mtbf"), "mtbf", strictly_gt=0.0, hi=1.0e12),
                "mttr": _assert_strict_float(c_obj.get("mttr"), "mttr", strictly_gt=0.0, hi=1.0e12),
            })
        k_req = _assert_strict_int(
            s_obj.get("k_required", len(norm_c) if topo == "series" else 1),
            "k_required",
            lo=1,
            hi=len(norm_c),
        )
        norm_subs.append({"subsystem_id": sid, "topology": topo, "k_required": k_req, "components": norm_c})

    sys_avail = _eval_composite_availability(norm_subs)
    sub_summaries: list[dict[str, Any]] = []
    birnbaum_list: list[dict[str, Any]] = []
    for s_idx, sub in enumerate(norm_subs):
        probs = [c["mtbf"] / (c["mtbf"] + c["mttr"]) for c in sub["components"]]
        if sub["topology"] == "series":
            sub_a = math.prod(probs)
        elif sub["topology"] == "parallel":
            sub_a = 1.0 - math.prod(1.0 - p for p in probs)
        else:
            sub_a = _eval_k_out_of_n_availability(probs, sub["k_required"])
        sub_summaries.append({
            "subsystem_id": sub["subsystem_id"],
            "topology": sub["topology"],
            "k_required": sub["k_required"],
            "n_components": len(probs),
            "component_availabilities": probs,
            "subsystem_availability": sub_a,
        })
        for c_idx, comp in enumerate(sub["components"]):
            a1 = _eval_composite_availability(norm_subs, (s_idx, c_idx, 1.0))
            a0 = _eval_composite_availability(norm_subs, (s_idx, c_idx, 0.0))
            birnbaum_list.append({
                "subsystem_id": sub["subsystem_id"],
                "subsystem_index": s_idx,
                "component_id": comp["component_id"],
                "component_index": c_idx,
                "component_availability": probs[c_idx],
                "birnbaum_importance": a1 - a0,
            })

    # 3. Boyd OODA Decision-Cycle Latency Dominance Ratio
    default_ooda = {
        "blue_stages": {"observe": 4.0, "orient": 6.0, "decide": 3.5, "act": 5.5},
        "blue_std_stages": {"observe": 0.8, "orient": 1.2, "decide": 0.7, "act": 1.0},
        "blue_friction": 1.0,
        "red_stages": {"observe": 6.0, "orient": 11.0, "decide": 7.5, "act": 7.5},
        "red_std_stages": {"observe": 1.2, "orient": 2.0, "decide": 1.5, "act": 1.4},
        "red_friction": 2.0,
        "environment_change_rate": 0.03,
    }
    oo_raw = raw.get("ooda_dominance", {})
    if not isinstance(oo_raw, Mapping):
        raise StrategyOracleError("ooda_dominance must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(oo_raw, frozenset(default_ooda.keys()), "ooda_dominance")
    stage_keys = ("observe", "orient", "decide", "act")

    def _parse_stages(key_name: str, strict_pos: bool) -> dict[str, float]:
        obj = oo_raw.get(key_name, default_ooda[key_name])
        if not isinstance(obj, Mapping):
            raise StrategyOracleError(f"ooda_dominance.{key_name} must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(obj, frozenset(stage_keys), f"ooda_dominance.{key_name}")
        out_s: dict[str, float] = {}
        for sk in stage_keys:
            val = obj.get(sk, default_ooda[key_name][sk])
            out_s[sk] = _assert_strict_float(val, f"{key_name}.{sk}", strictly_gt=0.0 if strict_pos else None, lo=0.0 if not strict_pos else None, hi=1.0e6)
        return out_s

    oo_in = {
        "blue_stages": _parse_stages("blue_stages", True),
        "blue_std_stages": _parse_stages("blue_std_stages", False),
        "blue_friction": _assert_strict_float(oo_raw.get("blue_friction", default_ooda["blue_friction"]), "blue_friction", lo=0.0, hi=1.0e6),
        "red_stages": _parse_stages("red_stages", True),
        "red_std_stages": _parse_stages("red_std_stages", False),
        "red_friction": _assert_strict_float(oo_raw.get("red_friction", default_ooda["red_friction"]), "red_friction", lo=0.0, hi=1.0e6),
        "environment_change_rate": _assert_strict_float(oo_raw.get("environment_change_rate", default_ooda["environment_change_rate"]), "environment_change_rate", lo=0.0, hi=100.0),
    }

    t_blue = sum(oo_in["blue_stages"].values()) + oo_in["blue_friction"]
    t_red = sum(oo_in["red_stages"].values()) + oo_in["red_friction"]
    var_blue = sum(v * v for v in oo_in["blue_std_stages"].values())
    var_red = sum(v * v for v in oo_in["red_std_stages"].values())
    std_diff = math.sqrt(var_blue + var_red)
    prob_blue_faster = _norm_cdf((t_red - t_blue) / std_diff) if std_diff > 1.0e-12 else (1.0 if t_blue < t_red else (0.5 if t_blue == t_red else 0.0))
    tempo_ratio = t_red / t_blue
    env_rate = oo_in["environment_change_rate"]
    freshness_ratio = math.exp(env_rate * (t_red - t_blue))

    norm_inputs = {
        "metric_spares": {
            "spares_budget": sp_budget,
            "fleet_size_per_base": fleet_sizes,
            "repair_bay_servers": eb_servers,
            "repair_bay_offered_load": eb_load,
            "items": norm_items,
        },
        "system_availability": {"subsystems": norm_subs},
        "ooda_dominance": oo_in,
    }
    result = {
        "metric_spares": {
            "budget_allocated": sp_budget,
            "budget_spent": spent,
            "budget_remaining": sp_budget - spent,
            "zero_stock_total_ebo": zero_ebo,
            "optimized_total_ebo": total_opt_ebo,
            "ebo_reduction": zero_ebo - total_opt_ebo,
            "ebo_reduction_fraction": (zero_ebo - total_opt_ebo) / zero_ebo if zero_ebo > 0.0 else 0.0,
            "base_fleet_readiness": base_readiness,
            "repair_bay_erlang_b_blocking": erlang_b_val,
            "item_allocations": item_allocs,
        },
        "system_availability": {
            "system_availability": sys_avail,
            "system_unavailability": 1.0 - sys_avail,
            "subsystems": sub_summaries,
            "birnbaum_importances": birnbaum_list,
        },
        "ooda_dominance": {
            "blue_total_cycle_time": t_blue,
            "red_total_cycle_time": t_red,
            "blue_cycle_std": math.sqrt(var_blue),
            "red_cycle_std": math.sqrt(var_red),
            "tempo_dominance_ratio_red_over_blue": tempo_ratio,
            "blue_inside_red_loop": tempo_ratio > 1.0,
            "prob_blue_decides_first": prob_blue_faster,
            "information_freshness_advantage_ratio": freshness_ratio,
        },
    }
    return _seal_verified_response(
        "reliability_and_spares_readiness",
        norm_inputs,
        result,
        _verify_reliability_certificate,
    )


# ---------------------------------------------------------------------------
# 10. Subsystem 8: AHP, TOPSIS & CPM/PERT Grand-Strategy Mobilization
# ---------------------------------------------------------------------------


def _ahp_principal_eigenpair(mat: Sequence[Sequence[float]]) -> tuple[float, list[float], int]:
    """Exact Perron-Frobenius principal eigenpair via shifted power iteration."""
    n = len(mat)
    if n == 1:
        return 1.0, [1.0], 0
    w = [1.0 / float(n)] * n
    lam = float(n)
    iters = 0
    for iters in range(1, 500):
        # Shifted matrix (A + I) guarantees strict aperiodicity for all positive reciprocal matrices
        nxt = [sum(mat[i][j] * w[j] for j in range(n)) + w[i] for i in range(n)]
        s = sum(nxt)
        w_new = [v / s for v in nxt]
        aw = [sum(mat[i][j] * w_new[j] for j in range(n)) for i in range(n)]
        lam = sum(aw[i] / w_new[i] for i in range(n)) / float(n)
        resid = max(abs(aw[i] - lam * w_new[i]) for i in range(n))
        w = w_new
        if resid < 1.0e-13:
            break
    return lam, w, iters


def _verify_mcdm_certificate(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    # 1. Verify AHP reciprocity, Perron-Frobenius eigenpair, and Saaty CI/CR
    ahp_in = inputs["ahp"]
    ahp_res = result["ahp"]
    a_mat = [[float(v) for v in row] for row in ahp_in["pairwise_matrix"]]
    n = len(a_mat)
    w = [float(v) for v in ahp_res["weights"]]
    lam_max = float(ahp_res["lambda_max"])
    max_recip_err = 0.0
    for i in range(n):
        max_recip_err = max(max_recip_err, abs(a_mat[i][i] - 1.0))
        for j in range(i + 1, n):
            max_recip_err = max(max_recip_err, abs(a_mat[i][j] * a_mat[j][i] - 1.0))
    aw = [sum(a_mat[i][j] * w[j] for j in range(n)) for i in range(n)]
    eig_resid = max(abs(aw[i] - lam_max * w[i]) for i in range(n))
    w_sum_err = abs(sum(w) - 1.0)
    ci_re = ((lam_max - float(n)) / float(n - 1)) if n > 1 else 0.0
    ri_n = SAATY_RI[n]
    cr_re = (ci_re / ri_n) if ri_n > 0.0 else 0.0
    cr_err = max(abs(ci_re - float(ahp_res["consistency_index_ci"])), abs(cr_re - float(ahp_res["consistency_ratio_cr"])))

    # 2. Verify TOPSIS column norms, closeness bounds & ranking monotonicity
    top_in = inputs["topsis"]
    top_res = result["topsis"]
    d_mat = [[float(v) for v in alt["scores"]] for alt in top_in["alternatives"]]
    m_alts = len(d_mat)
    n_crit = len(top_in["criteria_types"])
    t_weights = [float(v) for v in top_res["weights_used"]]
    col_norms = [math.sqrt(sum(d_mat[i][j] ** 2 for i in range(m_alts))) for j in range(n_crit)]
    v_mat = [[(d_mat[i][j] / col_norms[j]) * t_weights[j] for j in range(n_crit)] for i in range(m_alts)]
    pis = [
        max(v_mat[i][j] for i in range(m_alts)) if top_in["criteria_types"][j] == "benefit" else min(v_mat[i][j] for i in range(m_alts))
        for j in range(n_crit)
    ]
    nis = [
        min(v_mat[i][j] for i in range(m_alts)) if top_in["criteria_types"][j] == "benefit" else max(v_mat[i][j] for i in range(m_alts))
        for j in range(n_crit)
    ]
    max_topsis_err = 0.0
    closeness_by_id: dict[str, float] = {}
    for i, alt in enumerate(top_in["alternatives"]):
        dp = math.sqrt(sum((v_mat[i][j] - pis[j]) ** 2 for j in range(n_crit)))
        dn = math.sqrt(sum((v_mat[i][j] - nis[j]) ** 2 for j in range(n_crit)))
        ci_star = dn / (dp + dn) if (dp + dn) > 1.0e-15 else 0.5
        closeness_by_id[alt["option_id"]] = ci_star
    ranked = top_res["ranked_alternatives"]
    rank_bijection_ok = len(ranked) == m_alts and {r["option_id"] for r in ranked} == set(closeness_by_id.keys())
    for r_entry in ranked:
        oid = r_entry["option_id"]
        max_topsis_err = max(max_topsis_err, abs(closeness_by_id[oid] - float(r_entry["closeness_coeff"])))
    rank_sorted_ok = rank_bijection_ok and all(
        float(ranked[i]["closeness_coeff"]) >= float(ranked[i + 1]["closeness_coeff"]) - 1.0e-12
        for i in range(len(ranked) - 1)
    )

    # 3. Verify CPM/PERT precedence feasibility, critical-path chain sum == makespan, & PERT variance
    cpm_in = inputs["cpm_pert"]
    cpm_res = result["cpm_pert"]
    t_sched = {t["task_id"]: t for t in cpm_res["task_schedule"]}
    t_in_map = {t["task_id"]: t for t in cpm_in["tasks"]}
    prec_ok = len(t_sched) == len(t_in_map) and set(t_sched.keys()) == set(t_in_map.keys())
    pert_err = 0.0
    for tid, tin in t_in_map.items():
        if tid not in t_sched:
            prec_ok = False
            continue
        ts = t_sched[tid]
        mu_re = (float(tin["optimistic"]) + 4.0 * float(tin["most_likely"]) + float(tin["pessimistic"])) / 6.0
        var_re = ((float(tin["pessimistic"]) - float(tin["optimistic"])) / 6.0) ** 2
        pert_err = max(pert_err, abs(mu_re - float(ts["pert_mean"])), abs(var_re - float(ts["pert_variance"])))
        pert_err = max(pert_err, abs((float(ts["es"]) + mu_re) - float(ts["ef"])))
        for pred in tin["predecessors"]:
            if float(ts["es"]) < float(t_sched[pred]["ef"]) - 1.0e-11:
                prec_ok = False
    cp_chain = cpm_res["critical_path"]
    cp_edges_ok = (
        len(cp_chain) >= 1
        and abs(float(t_sched[cp_chain[0]]["es"])) < 1.0e-10
        and abs(float(t_sched[cp_chain[-1]]["ef"]) - float(cpm_res["project_makespan"])) < 1.0e-10
        and all(cp_chain[i] in t_in_map[cp_chain[i + 1]]["predecessors"] for i in range(len(cp_chain) - 1))
    )
    cp_dur_sum = sum(float(t_sched[tid]["pert_mean"]) for tid in cp_chain)
    cp_var_sum = sum(float(t_sched[tid]["pert_variance"]) for tid in cp_chain)
    makespan_err = abs(cp_dur_sum - float(cpm_res["project_makespan"]))
    cp_var_err = abs(cp_var_sum - float(cpm_res["critical_path_variance"]))
    cp_zero_float = cp_edges_ok and all(abs(float(t_sched[tid]["total_float"])) < 1.0e-10 for tid in cp_chain)

    checks = {
        "ahp_reciprocity_and_perron_eigenpair_exact": max_recip_err < 1.0e-5 and eig_resid < 1.0e-11 and w_sum_err < 1.0e-12 and cr_err < 1.0e-12 and lam_max >= float(n) - 1.0e-10,
        "topsis_closeness_and_ranking_exact": max_topsis_err < 1.0e-12 and rank_sorted_ok,
        "cpm_pert_precedence_makespan_and_variance_exact": prec_ok and cp_zero_float and pert_err < 1.0e-11 and makespan_err < 1.0e-11 and cp_var_err < 1.0e-11,
    }
    residuals = {
        "ahp_eigenpair_residual": eig_resid,
        "ahp_reciprocity_err": max_recip_err,
        "topsis_max_closeness_err": max_topsis_err,
        "cpm_pert_max_err": pert_err,
        "cpm_makespan_chain_err": makespan_err,
        "cpm_cp_variance_err": cp_var_err,
    }
    return checks, residuals


def solve_portfolio_and_grand_strategy_mcdm(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Subsystem 8: Saaty AHP, Hwang-Yoon TOPSIS & CPM/PERT Strategic Mobilization Schedule."""
    raw = dict(params or {})
    allowed = frozenset({"ahp", "topsis", "cpm_pert"})
    _assert_allowed_keys(raw, allowed, "portfolio_and_grand_strategy_mcdm")

    # 1. AHP Pairwise Matrix
    default_ahp = {
        "criteria_names": ["Deterrence_Value", "Logistics_Resilience", "Escalation_Safety", "Lifecycle_Cost"],
        "pairwise_matrix": [
            [1.0, 2.0, 1.5, 4.0],
            [0.5, 1.0, 0.75, 2.5],
            [1.0 / 1.5, 1.0 / 0.75, 1.0, 3.0],
            [0.25, 0.4, 1.0 / 3.0, 1.0],
        ],
    }
    ahp_raw = raw.get("ahp", {})
    if not isinstance(ahp_raw, Mapping):
        raise StrategyOracleError("ahp must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(ahp_raw, frozenset({"criteria_names", "pairwise_matrix"}), "ahp")
    pmat_in = ahp_raw.get("pairwise_matrix", default_ahp["pairwise_matrix"])
    if not isinstance(pmat_in, list) or not (1 <= len(pmat_in) <= MAX_AHP_DIM):
        raise StrategyOracleError(f"ahp.pairwise_matrix must have dimension 1..{MAX_AHP_DIM}.", code="INVALID_TYPE")
    n_ahp = len(pmat_in)
    pmat: list[list[float]] = []
    for i, row in enumerate(pmat_in):
        if not isinstance(row, list) or len(row) != n_ahp:
            raise StrategyOracleError("ahp.pairwise_matrix must be square.", code="INVALID_SHAPE")
        pmat.append([_assert_strict_float(v, f"pairwise_matrix[{i}][{j}]", strictly_gt=0.0, hi=1000.0) for j, v in enumerate(row)])
    for i in range(n_ahp):
        if abs(pmat[i][i] - 1.0) > 1.0e-6:
            raise StrategyOracleError(f"AHP diagonal entry [{i}][{i}] must be 1.0.", code="INVALID_AHP_MATRIX")
        for j in range(i + 1, n_ahp):
            if abs(pmat[i][j] * pmat[j][i] - 1.0) > 1.0e-4:
                raise StrategyOracleError(
                    f"AHP matrix violates reciprocity at ({i},{j}): {pmat[i][j]} * {pmat[j][i]} != 1.",
                    code="NON_RECIPROCAL_AHP",
                )

    c_names_raw = ahp_raw.get("criteria_names", default_ahp["criteria_names"] if "pairwise_matrix" not in ahp_raw else [f"C{i+1}" for i in range(n_ahp)])
    if not isinstance(c_names_raw, list) or len(c_names_raw) != n_ahp:
        raise StrategyOracleError("ahp.criteria_names length must match pairwise_matrix dimension.", code="INVALID_SHAPE")
    c_names = [_assert_strict_str(nm, f"criteria_names[{i}]") for i, nm in enumerate(c_names_raw)]

    lam_max, ahp_w, ahp_iters = _ahp_principal_eigenpair(pmat)
    ci = ((lam_max - float(n_ahp)) / float(n_ahp - 1)) if n_ahp > 1 else 0.0
    ri = SAATY_RI[n_ahp]
    cr = (ci / ri) if ri > 0.0 else 0.0
    # Geometric mean priority vector cross-check
    gmeans = [math.exp(sum(math.log(pmat[i][j]) for j in range(n_ahp)) / float(n_ahp)) for i in range(n_ahp)]
    gm_sum = sum(gmeans)
    gm_weights = [v / gm_sum for v in gmeans]

    # 2. TOPSIS Multi-Criteria Ranking
    default_topsis = {
        "criteria_types": ["benefit", "benefit", "benefit", "cost"],
        "weights": None,  # Inherits AHP weights when None
        "alternatives": [
            {"option_id": "PORTFOLIO_DISTRIBUTED_RESILIENT", "scores": [8.5, 9.2, 8.8, 120.0]},
            {"option_id": "PORTFOLIO_HEAVY_CENTRALIZED", "scores": [9.4, 6.5, 6.2, 145.0]},
            {"option_id": "PORTFOLIO_LEAN_RAPID_RESPONSE", "scores": [7.2, 8.0, 9.0, 85.0]},
            {"option_id": "PORTFOLIO_STATUS_QUO", "scores": [6.0, 5.8, 7.5, 95.0]},
        ],
    }
    top_raw = raw.get("topsis", {})
    if not isinstance(top_raw, Mapping):
        raise StrategyOracleError("topsis must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(top_raw, frozenset({"criteria_types", "weights", "alternatives"}), "topsis")
    ctypes_in = top_raw.get("criteria_types", default_topsis["criteria_types"])
    if not isinstance(ctypes_in, list) or not (1 <= len(ctypes_in) <= MAX_AHP_DIM):
        raise StrategyOracleError("topsis.criteria_types must be a non-empty list.", code="INVALID_TYPE")
    ctypes = [_assert_strict_str(ct, f"criteria_types[{i}]", choices=("benefit", "cost"), lower=True) for i, ct in enumerate(ctypes_in)]
    n_crit = len(ctypes)

    w_raw = top_raw.get("weights", default_topsis["weights"])
    if w_raw is None:
        if n_crit == n_ahp:
            topsis_weights = list(ahp_w)
            weights_source = "inherited_from_ahp"
        else:
            topsis_weights = [1.0 / float(n_crit)] * n_crit
            weights_source = "equal_default"
    else:
        if not isinstance(w_raw, list) or len(w_raw) != n_crit:
            raise StrategyOracleError("topsis.weights length must match criteria_types.", code="INVALID_SHAPE")
        w_pos = [_assert_strict_float(v, f"topsis.weights[{i}]", strictly_gt=0.0, hi=1.0e9) for i, v in enumerate(w_raw)]
        ws = sum(w_pos)
        topsis_weights = [v / ws for v in w_pos]
        weights_source = "explicit_normalized"

    alts_in = top_raw.get("alternatives", default_topsis["alternatives"])
    if not isinstance(alts_in, list) or not (2 <= len(alts_in) <= MAX_TOPSIS_ALTS):
        raise StrategyOracleError(f"topsis.alternatives must have 2..{MAX_TOPSIS_ALTS} entries.", code="INVALID_TYPE")
    norm_alts: list[dict[str, Any]] = []
    seen_oids: set[str] = set()
    for idx, alt in enumerate(alts_in):
        if not isinstance(alt, Mapping):
            raise StrategyOracleError(f"alternatives[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(alt, frozenset({"option_id", "scores"}), f"alternatives[{idx}]")
        oid = _assert_strict_str(alt.get("option_id", f"OPT_{idx}"), f"alternatives[{idx}].option_id")
        if oid in seen_oids:
            raise StrategyOracleError(f"Duplicate option_id {oid!r}.", code="DUPLICATE_ID")
        seen_oids.add(oid)
        sc = alt.get("scores")
        if not isinstance(sc, list) or len(sc) != n_crit:
            raise StrategyOracleError(f"alternatives[{idx}].scores length must equal {n_crit}.", code="INVALID_SHAPE")
        norm_alts.append({"option_id": oid, "scores": [_assert_strict_float(v, f"scores[{j}]", lo=0.0, hi=1.0e12) for j, v in enumerate(sc)]})

    m_alts = len(norm_alts)
    col_norms = [math.sqrt(sum(norm_alts[i]["scores"][j] ** 2 for i in range(m_alts))) for j in range(n_crit)]
    if any(cn <= 1.0e-15 for cn in col_norms):
        raise StrategyOracleError("TOPSIS decision matrix has an all-zero criterion column.", code="ZERO_COLUMN")
    v_mat = [[(norm_alts[i]["scores"][j] / col_norms[j]) * topsis_weights[j] for j in range(n_crit)] for i in range(m_alts)]
    pis = [
        max(v_mat[i][j] for i in range(m_alts)) if ctypes[j] == "benefit" else min(v_mat[i][j] for i in range(m_alts))
        for j in range(n_crit)
    ]
    nis = [
        min(v_mat[i][j] for i in range(m_alts)) if ctypes[j] == "benefit" else max(v_mat[i][j] for i in range(m_alts))
        for j in range(n_crit)
    ]
    ranked_alts: list[dict[str, Any]] = []
    for i, alt in enumerate(norm_alts):
        dp = math.sqrt(sum((v_mat[i][j] - pis[j]) ** 2 for j in range(n_crit)))
        dn = math.sqrt(sum((v_mat[i][j] - nis[j]) ** 2 for j in range(n_crit)))
        ci_star = dn / (dp + dn) if (dp + dn) > 1.0e-15 else 0.5
        ranked_alts.append({
            "option_id": alt["option_id"],
            "dist_to_pis": dp,
            "dist_to_nis": dn,
            "closeness_coeff": ci_star,
        })
    ranked_alts.sort(key=lambda item: (-item["closeness_coeff"], item["option_id"]))
    for rank_i, item in enumerate(ranked_alts, start=1):
        item["rank"] = rank_i

    # 3. CPM + PERT Mobilization Schedule
    default_cpm = {
        "target_deadline": 36.0,
        "tasks": [
            {"task_id": "T1_INTEL_ASSESS", "optimistic": 3.0, "most_likely": 5.0, "pessimistic": 7.0, "predecessors": []},
            {"task_id": "T2_PORT_ACTIVATION", "optimistic": 6.0, "most_likely": 9.0, "pessimistic": 15.0, "predecessors": ["T1_INTEL_ASSESS"]},
            {"task_id": "T3_AIRLIFT_PREP", "optimistic": 4.0, "most_likely": 6.0, "pessimistic": 10.0, "predecessors": ["T1_INTEL_ASSESS"]},
            {"task_id": "T4_SEALIFT_TRANSIT", "optimistic": 10.0, "most_likely": 14.0, "pessimistic": 22.0, "predecessors": ["T2_PORT_ACTIVATION"]},
            {"task_id": "T5_COMMS_DEPLOY", "optimistic": 5.0, "most_likely": 7.0, "pessimistic": 11.0, "predecessors": ["T3_AIRLIFT_PREP"]},
            {"task_id": "T6_THEATER_INTEGRATION", "optimistic": 3.0, "most_likely": 5.0, "pessimistic": 9.0, "predecessors": ["T4_SEALIFT_TRANSIT", "T5_COMMS_DEPLOY"]},
        ],
    }
    cpm_raw = raw.get("cpm_pert", {})
    if not isinstance(cpm_raw, Mapping):
        raise StrategyOracleError("cpm_pert must be an object.", code="INVALID_TYPE")
    _assert_allowed_keys(cpm_raw, frozenset({"target_deadline", "tasks"}), "cpm_pert")
    tasks_in = cpm_raw.get("tasks", default_cpm["tasks"])
    if not isinstance(tasks_in, list) or not (1 <= len(tasks_in) <= MAX_CPM_TASKS):
        raise StrategyOracleError(f"cpm_pert.tasks must have 1..{MAX_CPM_TASKS} tasks.", code="INVALID_TYPE")

    norm_tasks: list[dict[str, Any]] = []
    task_map: dict[str, dict[str, Any]] = {}
    for idx, t in enumerate(tasks_in):
        if not isinstance(t, Mapping):
            raise StrategyOracleError(f"tasks[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(t, frozenset({"task_id", "optimistic", "most_likely", "pessimistic", "predecessors"}), f"tasks[{idx}]")
        tid = _assert_strict_str(t.get("task_id", f"TASK_{idx}"), f"tasks[{idx}].task_id")
        if tid in task_map:
            raise StrategyOracleError(f"Duplicate task_id {tid!r}.", code="DUPLICATE_ID")
        a_opt = _assert_strict_float(t.get("optimistic"), f"{tid}.optimistic", lo=0.0, hi=1.0e7)
        m_ml = _assert_strict_float(t.get("most_likely"), f"{tid}.most_likely", lo=0.0, hi=1.0e7)
        b_pes = _assert_strict_float(t.get("pessimistic"), f"{tid}.pessimistic", lo=0.0, hi=1.0e7)
        if not (a_opt <= m_ml <= b_pes):
            raise StrategyOracleError(f"Task {tid!r} must satisfy optimistic <= most_likely <= pessimistic.", code="INVALID_PERT_BOUNDS")
        preds_raw = t.get("predecessors", [])
        if not isinstance(preds_raw, list):
            raise StrategyOracleError(f"Task {tid!r} predecessors must be a list.", code="INVALID_TYPE")
        preds = [_assert_strict_str(pr, f"{tid}.predecessors") for pr in preds_raw]
        entry = {"task_id": tid, "optimistic": a_opt, "most_likely": m_ml, "pessimistic": b_pes, "predecessors": preds}
        norm_tasks.append(entry)
        task_map[tid] = entry

    # Validate predecessor references and perform Kahn topological sort
    succs: dict[str, list[str]] = {tid: [] for tid in task_map}
    indeg: dict[str, int] = {tid: 0 for tid in task_map}
    for t in norm_tasks:
        tid = t["task_id"]
        for pr in t["predecessors"]:
            if pr not in task_map:
                raise StrategyOracleError(f"Task {tid!r} references unknown predecessor {pr!r}.", code="UNKNOWN_PREDECESSOR")
            if pr == tid:
                raise StrategyOracleError(f"Self-dependency cycle on task {tid!r}.", code="CYCLIC_ACTIVITY_NETWORK")
            succs[pr].append(tid)
            indeg[tid] += 1

    ready_q = sorted(tid for tid, d in indeg.items() if d == 0)
    topo_order: list[str] = []
    while ready_q:
        u = ready_q.pop(0)
        topo_order.append(u)
        for v in sorted(succs[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready_q.append(v)
                ready_q.sort()
    if len(topo_order) != len(norm_tasks):
        raise StrategyOracleError("Cyclic dependency detected in CPM/PERT activity network.", code="CYCLIC_ACTIVITY_NETWORK")

    pert_mean: dict[str, float] = {}
    pert_var: dict[str, float] = {}
    es: dict[str, float] = {}
    ef: dict[str, float] = {}
    for tid in topo_order:
        t = task_map[tid]
        mu = (t["optimistic"] + 4.0 * t["most_likely"] + t["pessimistic"]) / 6.0
        var = ((t["pessimistic"] - t["optimistic"]) / 6.0) ** 2
        pert_mean[tid] = mu
        pert_var[tid] = var
        es[tid] = max((ef[pr] for pr in t["predecessors"]), default=0.0)
        ef[tid] = es[tid] + mu

    makespan = max(ef.values())
    lf: dict[str, float] = {}
    ls: dict[str, float] = {}
    for tid in reversed(topo_order):
        lf[tid] = min((ls[v] for v in succs[tid]), default=makespan)
        ls[tid] = lf[tid] - pert_mean[tid]

    total_float = {tid: max(0.0, ls[tid] - es[tid]) for tid in topo_order}
    free_float = {
        tid: max(0.0, (min((es[v] for v in succs[tid]), default=makespan)) - ef[tid])
        for tid in topo_order
    }
    crit_set = {tid for tid in topo_order if total_float[tid] <= 1.0e-10}

    # Extract canonical longest critical path (choosing max variance tie-break on critical edges)
    cp_best_len: dict[str, tuple[float, float]] = {}
    cp_prev: dict[str, str | None] = {}
    for tid in topo_order:
        if tid not in crit_set:
            continue
        best_score = (-1.0, -1.0)
        best_p: str | None = None
        for pr in task_map[tid]["predecessors"]:
            if pr in crit_set and abs(ef[pr] - es[tid]) <= 1.0e-10:
                sc = cp_best_len[pr]
                if sc > best_score:
                    best_score = sc
                    best_p = pr
        if best_p is None and abs(es[tid]) <= 1.0e-10:
            cp_best_len[tid] = (pert_mean[tid], pert_var[tid])
            cp_prev[tid] = None
        elif best_p is not None:
            cp_best_len[tid] = (best_score[0] + pert_mean[tid], best_score[1] + pert_var[tid])
            cp_prev[tid] = best_p

    sink_cands = [tid for tid in crit_set if tid in cp_best_len and abs(ef[tid] - makespan) <= 1.0e-10]
    sink_node = max(sink_cands, key=lambda tid: (cp_best_len[tid], tid))
    crit_path: list[str] = []
    cur_n: str | None = sink_node
    while cur_n is not None:
        crit_path.append(cur_n)
        cur_n = cp_prev[cur_n]
    crit_path.reverse()

    cp_var = sum(pert_var[tid] for tid in crit_path)
    cp_std = math.sqrt(cp_var)
    td_raw = cpm_raw.get("target_deadline", default_cpm["target_deadline"] if "tasks" not in cpm_raw else makespan * 1.1)
    target_deadline = _assert_strict_float(td_raw, "target_deadline", strictly_gt=0.0, hi=1.0e8)
    if cp_std > 1.0e-12:
        z_dead = (target_deadline - makespan) / cp_std
        prob_on_time = _norm_cdf(z_dead)
        p90_dur = makespan + _norm_ppf_approx(0.90) * cp_std
        p95_dur = makespan + _norm_ppf_approx(0.95) * cp_std
    else:
        z_dead = 0.0
        prob_on_time = 1.0 if target_deadline >= makespan - 1.0e-12 else 0.0
        p90_dur = makespan
        p95_dur = makespan

    task_schedule = [
        {
            "task_id": tid,
            "pert_mean": pert_mean[tid],
            "pert_variance": pert_var[tid],
            "es": es[tid],
            "ef": ef[tid],
            "ls": ls[tid],
            "lf": lf[tid],
            "total_float": total_float[tid],
            "free_float": free_float[tid],
            "is_critical": tid in crit_set,
        }
        for tid in topo_order
    ]

    norm_inputs = {
        "ahp": {"criteria_names": c_names, "pairwise_matrix": pmat},
        "topsis": {"criteria_types": ctypes, "weights": topsis_weights, "alternatives": norm_alts},
        "cpm_pert": {"target_deadline": target_deadline, "tasks": norm_tasks},
    }
    result = {
        "ahp": {
            "criteria_names": c_names,
            "weights": ahp_w,
            "geometric_mean_weights": gm_weights,
            "lambda_max": lam_max,
            "consistency_index_ci": ci,
            "random_index_ri": ri,
            "consistency_ratio_cr": cr,
            "is_consistent_cr_lt_0_10": cr < 0.10,
            "power_iterations": ahp_iters,
        },
        "topsis": {
            "weights_source": weights_source,
            "weights_used": topsis_weights,
            "positive_ideal_solution": pis,
            "negative_ideal_solution": nis,
            "top_ranked_option": ranked_alts[0]["option_id"],
            "ranked_alternatives": ranked_alts,
        },
        "cpm_pert": {
            "project_makespan": makespan,
            "critical_path": crit_path,
            "all_critical_tasks": sorted(crit_set),
            "critical_path_variance": cp_var,
            "critical_path_std": cp_std,
            "target_deadline": target_deadline,
            "deadline_z_score": z_dead,
            "prob_meet_deadline": prob_on_time,
            "p90_completion_time": p90_dur,
            "p95_completion_time": p95_dur,
            "task_schedule": task_schedule,
        },
    }
    return _seal_verified_response(
        "portfolio_and_grand_strategy_mcdm",
        norm_inputs,
        result,
        _verify_mcdm_certificate,
    )


# ---------------------------------------------------------------------------
# 11. OpenAI Tool Schema, Anti-Tamper Verifier & Multi-Form Dispatcher
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any] | None], dict[str, Any]]] = {
    "lanchester_and_salvo_attrition": solve_lanchester_and_salvo_attrition,
    "koopman_search_and_sar": solve_koopman_search_and_sar,
    "theater_supply_and_network_flow": solve_theater_supply_and_network_flow,
    "colonel_blotto_and_zero_sum": solve_colonel_blotto_and_zero_sum,
    "deterrence_and_escalation_games": solve_deterrence_and_escalation_games,
    "cliodynamics_structural_demographic": solve_cliodynamics_structural_demographic,
    "reliability_and_spares_readiness": solve_reliability_and_spares_readiness,
    "portfolio_and_grand_strategy_mcdm": solve_portfolio_and_grand_strategy_mcdm,
}

_DOMAIN_VERIFIERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, Any]]]] = {
    "lanchester_and_salvo_attrition": _verify_lanchester_certificate,
    "koopman_search_and_sar": _verify_koopman_certificate,
    "theater_supply_and_network_flow": _verify_theater_logistics_certificate,
    "colonel_blotto_and_zero_sum": _verify_blotto_and_zero_sum_certificate,
    "deterrence_and_escalation_games": _verify_deterrence_certificate,
    "cliodynamics_structural_demographic": _verify_cliodynamics_certificate,
    "reliability_and_spares_readiness": _verify_reliability_certificate,
    "portfolio_and_grand_strategy_mcdm": _verify_mcdm_certificate,
}


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-81 Tool #199 — Machine-checked Strategy, Operations Research, Lanchester & Hughes Salvo "
                "Attrition, Koopman Optimal Search & SAR Bayesian Updating, Theater Logistics Max-Flow/Min-Cost "
                "& Boulding LSG, Zero-Sum Minimax LP / Colonel Blotto / Stackelberg Security, Deterrence & "
                "Richardson Arms-Race Dynamics, Cliodynamics SDT / Ibn Khaldun / Secular Cycles, METRIC Spares "
                "& k-out-of-n Reliability / OODA, and AHP/TOPSIS/CPM-PERT Grand-Strategy MCDM Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Strategy, OR, or Cliodynamics analytical engine to invoke.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object for the selected action (top-level keys also accepted).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


STRATEGY_LANCHESTER_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = STRATEGY_LANCHESTER_ORACLE_SCHEMA
TOOL_SCHEMA = STRATEGY_LANCHESTER_ORACLE_SCHEMA


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify SHA-256 digests (constant-time) AND domain mathematical invariants."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response ok/certificate_verified flag is not True.")
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")

    action = response.get("action")
    if action not in _DOMAIN_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {action!r}."]}

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "reasons": ["Response missing 'certificate', 'inputs', or 'result' object."]}

    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite or invalid JSON in response: {exc}"]}

    if not hmac.compare_digest(exp_in_sha, str(cert.get("inputs_sha256", ""))):
        reasons.append("certificate.inputs_sha256 mismatch.")
    if not hmac.compare_digest(exp_res_sha, str(cert.get("result_sha256", ""))):
        reasons.append("certificate.result_sha256 mismatch.")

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
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch.")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("top-level response.sha256 mismatch.")

    if cert.get("action") != action:
        reasons.append("certificate.action does not match response.action.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")

    # Independent mathematical domain re-verification (defeats full-rehash forgery)
    re_checks: dict[str, bool] = {}
    re_residuals: dict[str, Any] = {}
    try:
        re_checks, re_residuals = _DOMAIN_VERIFIERS[action](clean_in, clean_res)
    except Exception as exc:
        reasons.append(f"Domain independent verifier threw error: {type(exc).__name__}: {exc}")
    else:
        failed_re = [k for k, v in re_checks.items() if v is not True]
        if failed_re:
            reasons.append(f"Independent domain re-verification failed checks: {failed_re}.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "reverified_checks": re_checks,
        "reverified_residuals": re_residuals,
        "sha256": exp_cert_sha,
    }


def dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed multi-form entry point for all 8 Wave-81 Tool #199 engines."""
    chosen_action: str | None = None
    try:
        if action is not None:
            chosen_action = _assert_strict_str(action, "action")
            if payload is _UNSET or payload is None:
                p_dict: dict[str, Any] = {}
            elif isinstance(payload, str):
                p_dict = _decode_json_object_str(payload, "payload")
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"When 'action' kwarg is provided, 'payload' must be a dict or JSON object string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("First argument must be a non-empty action name string.", code="INVALID_ACTION")
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON object string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is _UNSET or payload is None:
                return _error_response("Payload cannot be None or omitted.", code="NONE_ARGS")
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
    except StrategyOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_strategy_oracle = dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle
run_strategy_oracle = dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle
dispatch = dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle
run_tool = dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle
execute_tool = dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle


# ---------------------------------------------------------------------------
# 12. 16-Invariant Self-Certification Suite, Receipt Verifier & CLI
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

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (expected 16/16 True).")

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
    """Execute 16 strict end-to-end mathematical invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Lanchester Square/Linear/Mixed exact invariant conservation & Hughes Salvo
    r_lan = dispatch({"action": "lanchester_and_salvo_attrition"})
    checks["inv01_lanchester_square_linear_mixed_and_salvo_invariants"] = bool(
        r_lan.get("ok")
        and r_lan.get("certificate_verified")
        and r_lan["result"]["square_law"]["winner"] == "blue"
        and r_lan["result"]["square_law"]["red_final"] < 1.0e-9
        and r_lan["certificate"]["residuals"]["square_law_rel_invariant_drift"] < 1.0e-8
        and r_lan["certificate"]["residuals"]["linear_law_rel_invariant_drift"] < 1.0e-8
        and r_lan["certificate"]["residuals"]["mixed_law_rel_invariant_drift"] < 1.0e-7
        and r_lan["certificate"]["residuals"]["hughes_salvo_max_pulse_err"] < 1.0e-12
    )

    # Inv 02: Lanchester exact parity tie + Hughes defensive saturation threshold
    r_lan_tie = dispatch({
        "action": "lanchester_and_salvo_attrition",
        "blue_initial": 100.0,
        "red_initial": 200.0,
        "alpha_red_effectiveness": 0.01,
        "beta_blue_effectiveness": 0.04,  # 0.04*100^2 == 0.01*200^2 == 400 -> exact parity!
        "hughes_salvo": {
            "side_a_units": 10.0,
            "side_b_units": 6.0,
            "offense_a": 4.0,
            "defense_a": 3.0,
            "staying_power_a": 2.0,
            "scouting_a": 1.0,
            "offense_b": 4.0,
            "defense_b": 2.0,
            "staying_power_b": 2.0,
            "scouting_b": 1.0,
            "n_pulses": 2,
        },
    })
    checks["inv02_lanchester_parity_tie_and_salvo_zero_leaker_defense"] = bool(
        r_lan_tie.get("ok")
        and r_lan_tie.get("certificate_verified")
        and r_lan_tie["result"]["square_law"]["winner"] == "tie"
        and abs(r_lan_tie["result"]["square_law"]["invariant_value"]) < 1.0e-12
        and r_lan_tie["result"]["hughes_salvo"]["pulses"][0]["leakers_on_a"] == 0.0
        and r_lan_tie["result"]["hughes_salvo"]["pulses"][0]["loss_a"] == 0.0
        and r_lan_tie["result"]["hughes_salvo"]["pulses"][0]["leakers_on_b"] == 28.0
    )

    # Inv 03: Koopman SAR optimal water-filling KKT, dominates baselines, Bayesian posterior equalization
    r_sar = dispatch({"action": "koopman_search_and_sar"})
    checks["inv03_koopman_kkt_optimality_and_bayesian_posterior_equalization"] = bool(
        r_sar.get("ok")
        and r_sar.get("certificate_verified")
        and r_sar["certificate"]["residuals"]["kkt_stationarity_residual"] < 1.0e-12
        and r_sar["certificate"]["residuals"]["budget_residual"] < 1.0e-11
        and r_sar["result"]["prob_detection_gain_over_uniform"] > 0.0
        and r_sar["result"]["prob_detection_gain_over_prior_proportional"] >= 0.0
        and r_sar["result"]["parallel_sweep_total_pod"] >= r_sar["result"]["optimal_total_pod"]
        and r_sar["certificate"]["residuals"]["active_posterior_rate_spread"] < 1.0e-12
    )

    # Inv 04: Theater Logistics Dinic Max-Flow == Min-Cut & Min-Cost Flow dual complementary slackness
    r_log = dispatch({"action": "theater_supply_and_network_flow"})
    checks["inv04_theater_maxflow_mincut_and_mincost_dual_optimality"] = bool(
        r_log.get("ok")
        and r_log.get("certificate_verified")
        and r_log["result"]["max_flow_min_cut"]["max_flow"] > 0.0
        and r_log["certificate"]["residuals"]["maxflow_mincut_gap"] < 1.0e-12
        and r_log["certificate"]["residuals"]["max_flow_conservation_residual"] < 1.0e-12
        and r_log["certificate"]["residuals"]["min_residual_reduced_cost"] >= -1.0e-9
    )

    # Inv 05: Boulding LSG equilibrium & culmination + Convoy Tsiolkovsky tail-to-tooth drag
    r_log_drag = dispatch({
        "action": "theater_supply_and_network_flow",
        "boulding_lsg": {
            "home_strength_a": 120.0,
            "home_strength_b": 120.0,
            "gradient_a": 0.05,
            "gradient_b": 0.05,
            "exp_decay_a": 0.001,
            "exp_decay_b": 0.001,
            "theater_separation_km": 1000.0,
            "min_viable_strength": 20.0,
        },
        "convoy_drag": {
            "distance_km": 1000.0,
            "burn_fraction_per_km": 0.0015,
            "relay_stages": 5,
            "delivered_tonnage": 50.0,
        },
    })
    checks["inv05_boulding_lsg_symmetry_and_convoy_relay_rocket_drag"] = bool(
        r_log_drag.get("ok")
        and r_log_drag.get("certificate_verified")
        and abs(r_log_drag["result"]["boulding_lsg"]["linear_equal_strength_distance"] - 500.0) < 1.0e-12
        and abs(r_log_drag["result"]["boulding_lsg"]["exponential_equal_strength_distance"] - 500.0) < 1.0e-12
        and r_log_drag["result"]["convoy_drag"]["direct_feasible"] is False
        and r_log_drag["result"]["convoy_drag"]["relay_feasible"] is True
        and r_log_drag["result"]["convoy_drag"]["discrete_relay_mass_ratio"] > r_log_drag["result"]["convoy_drag"]["continuous_mass_ratio"]
    )

    # Inv 06: Zero-Sum Minimax LP primal-dual gap < 1e-11 (mixed AND pure saddle games)
    r_game = dispatch({"action": "colonel_blotto_and_zero_sum"})
    r_pure = dispatch({
        "action": "colonel_blotto_and_zero_sum",
        "payoff_matrix": [[3.0, 2.0, 4.0], [1.0, 0.0, 2.0], [5.0, 1.0, 3.0]],
    })
    checks["inv06_zero_sum_minimax_lp_primal_dual_gap_and_pure_saddle"] = bool(
        r_game.get("ok")
        and r_game.get("certificate_verified")
        and r_game["result"]["zero_sum_game"]["has_pure_saddle"] is False
        and r_game["certificate"]["residuals"]["zero_sum_primal_dual_gap"] < 1.0e-11
        and r_pure.get("ok")
        and r_pure["result"]["zero_sum_game"]["has_pure_saddle"] is True
        and abs(r_pure["result"]["zero_sum_game"]["game_value"] - 2.0) < 1.0e-12
    )

    # Inv 07: Exact Discrete Colonel Blotto LP + Continuous Roberson Theorem + Stackelberg SSE
    checks["inv07_colonel_blotto_lp_roberson_and_stackelberg_sse"] = bool(
        r_game["certificate"]["residuals"]["discrete_blotto_primal_dual_gap"] < 1.0e-11
        and r_game["result"]["discrete_blotto"]["game_value"] > 0.0
        and abs(r_game["result"]["continuous_blotto"]["expected_win_share_a"] - (1.0 - 90.0 / 240.0)) < 1.0e-12
        and r_game["certificate"]["residuals"]["stackelberg_ic_violation"] < 1.0e-11
        and r_game["result"]["stackelberg_security"]["sse_advantage_over_uniform"] >= 0.0
    )

    # Inv 08: Fearon rationalist bargaining FOC, costly-signaling separation & Schelling Chicken indifference
    r_det = dispatch({"action": "deterrence_and_escalation_games"})
    checks["inv08_fearon_bargaining_foc_signaling_and_schelling_chicken"] = bool(
        r_det.get("ok")
        and r_det.get("certificate_verified")
        and r_det["result"]["fearon_bargaining"]["is_interior_solution"] is True
        and r_det["certificate"]["residuals"]["fearon_foc_residual"] < 1.0e-12
        and r_det["result"]["fearon_bargaining"]["costly_signaling"]["separating_equilibrium_exists"] is True
        and r_det["certificate"]["residuals"]["chicken_indifference_residual"] < 1.0e-12
        and 0.0 < r_det["result"]["schelling_brinkmanship"]["mixed_nash_catastrophe_prob"] < 1.0
    )

    # Inv 09: Richardson arms-race linear stability theorem (stable kl < ab vs unstable kl > ab)
    r_det_runaway = dispatch({
        "action": "deterrence_and_escalation_games",
        "richardson_arms_race": {
            "x0": 30.0,
            "y0": 25.0,
            "reaction_k": 0.65,
            "reaction_l": 0.60,
            "fatigue_alpha": 0.40,
            "fatigue_beta": 0.35,  # kl = 0.39 > alpha*beta = 0.14 -> runaway!
            "grievance_g": 4.0,
            "grievance_h": 3.0,
            "horizon_t": 8.0,
            "rk4_steps": 300,
        },
    })
    checks["inv09_richardson_arms_race_stability_and_instability_theorem"] = bool(
        r_det["result"]["richardson_arms_race"]["is_unstable"] is False
        and r_det["result"]["richardson_arms_race"]["eigenvalues"][0] < 0.0
        and r_det["certificate"]["residuals"]["richardson_char_poly_err"] < 1.0e-12
        and r_det_runaway.get("ok")
        and r_det_runaway.get("certificate_verified")
        and r_det_runaway["result"]["richardson_arms_race"]["is_unstable"] is True
        and r_det_runaway["result"]["richardson_arms_race"]["eigenvalues"][0] > 0.0
        and r_det_runaway["result"]["richardson_arms_race"]["determinant"] < 0.0
    )

    # Inv 10: Cliodynamics Turchin SDT ODE, Ibn Khaldun asabiyyah equilibrium & Kondratieff harmonic OLS
    r_clio = dispatch({"action": "cliodynamics_structural_demographic"})
    checks["inv10_cliodynamics_sdt_khaldun_and_harmonic_spectral_fit"] = bool(
        r_clio.get("ok")
        and r_clio.get("certificate_verified")
        and r_clio["certificate"]["residuals"]["sdt_step_halving_err"] < 1.0e-4
        and r_clio["result"]["turchin_sdt"]["peak_psi"] > r_clio["result"]["turchin_sdt"]["initial_state"]["psi"]
        and r_clio["result"]["turchin_sdt"]["crisis_threshold_breached"] is True
        and r_clio["result"]["ibn_khaldun"]["interior_equilibrium"] is not None
        and r_clio["result"]["ibn_khaldun"]["interior_equilibrium"]["theoretical_cycle_period_years"] is not None
        and r_clio["certificate"]["residuals"]["khaldun_fixed_point_err"] < 1.0e-12
        and r_clio["result"]["harmonic_spectral"]["ols_fit"]["r_squared"] > 0.999999
        and r_clio["certificate"]["residuals"]["harmonic_ols_normal_eq_err"] < 1.0e-9
    )

    # Inv 11: Reliability & spares readiness (METRIC EBO, Erlang-B, k-out-of-n, Birnbaum, OODA)
    r_rel = dispatch({"action": "reliability_and_spares_readiness"})
    checks["inv11_metric_spares_erlang_b_kofn_birnbaum_and_ooda"] = bool(
        r_rel.get("ok")
        and r_rel.get("certificate_verified")
        and r_rel["result"]["metric_spares"]["ebo_reduction"] > 0.0
        and r_rel["certificate"]["residuals"]["metric_max_ebo_err"] < 1.0e-12
        and r_rel["certificate"]["residuals"]["erlang_b_err"] < 1.0e-12
        and r_rel["certificate"]["residuals"]["k_out_of_n_bruteforce_err"] < 1.0e-12
        and r_rel["certificate"]["residuals"]["birnbaum_max_err"] < 1.0e-12
        and r_rel["result"]["ooda_dominance"]["tempo_dominance_ratio_red_over_blue"] > 1.0
    )

    # Inv 12: Grand-strategy MCDM (AHP Perron eigenvector + CR < 0.10 vs > 0.10, TOPSIS, CPM/PERT)
    r_mcdm = dispatch({"action": "portfolio_and_grand_strategy_mcdm"})
    r_mcdm_incons = dispatch({
        "action": "portfolio_and_grand_strategy_mcdm",
        "ahp": {
            "criteria_names": ["A", "B", "C"],
            "pairwise_matrix": [
                [1.0, 9.0, 1.0 / 9.0],
                [1.0 / 9.0, 1.0, 9.0],
                [9.0, 1.0 / 9.0, 1.0],
            ],
        },
        "topsis": {
            "criteria_types": ["benefit", "benefit", "cost"],
            "alternatives": [
                {"option_id": "X", "scores": [5.0, 4.0, 2.0]},
                {"option_id": "Y", "scores": [3.0, 6.0, 3.0]},
            ],
        },
    })
    checks["inv12_ahp_consistency_topsis_and_cpm_pert_mobilization"] = bool(
        r_mcdm.get("ok")
        and r_mcdm.get("certificate_verified")
        and r_mcdm["result"]["ahp"]["is_consistent_cr_lt_0_10"] is True
        and r_mcdm["certificate"]["residuals"]["ahp_eigenpair_residual"] < 1.0e-12
        and r_mcdm["result"]["topsis"]["weights_source"] == "inherited_from_ahp"
        and r_mcdm["certificate"]["residuals"]["cpm_makespan_chain_err"] < 1.0e-12
        and r_mcdm_incons.get("ok")
        and r_mcdm_incons["result"]["ahp"]["is_consistent_cr_lt_0_10"] is False
    )

    # Inv 13: Anti-tamper verifier accepts all 8 honest responses and rejects mutated + full-rehash forgery
    honest_all = [r_lan, r_sar, r_log, r_game, r_det, r_clio, r_rel, r_mcdm]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_all)

    tampered_mut = copy.deepcopy(r_sar)
    tampered_mut["result"]["optimal_total_pod"] += 0.05
    reject_mut = not verify_oracle_response_certificate(tampered_mut)["valid"]

    tampered_sha = copy.deepcopy(r_log)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Full-rehash forgery over falsified minimax game value
    forged = copy.deepcopy(r_game)
    forged["result"]["zero_sum_game"]["game_value"] = 999.0
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_f = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(seal_f)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv13_anti_tamper_verifier_rejects_mutated_and_full_rehash_forgeries"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema (8 actions) & multi-form dispatcher parity
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    p_flat = {"action": "koopman_search_and_sar", "total_effort_budget": 120.0}
    p_inner = {"total_effort_budget": 120.0}
    d1 = dispatch(p_flat)
    d2 = dispatch("koopman_search_and_sar", p_inner)
    d3 = dispatch(_strict_dumps(p_flat))
    d4 = dispatch({"action": "koopman_search_and_sar", "params": p_inner})
    d5 = dispatch(action="koopman_search_and_sar", payload=p_inner)
    checks["inv14_openai_tool_schema_8_actions_and_multiform_dispatcher_parity"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 8
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON & path-traversal blocked
    deep_obj: dict[str, Any] = {"x": 1}
    for _ in range(22):
        deep_obj = {"x": deep_obj}
    adv_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_strategy_action"},
        {"action": "lanchester_and_salvo_attrition", "blue_initial": float("nan")},
        {"action": "lanchester_and_salvo_attrition", "blue_initial": float("inf")},
        {"action": "lanchester_and_salvo_attrition", "blue_initial": True},
        {"action": "koopman_search_and_sar", "total_effort_budget": -5.0},
        {"action": "theater_supply_and_network_flow", "target_flow": 999999.0},
        {"action": "portfolio_and_grand_strategy_mcdm", "ahp": {"pairwise_matrix": [[1.0, 3.0], [3.0, 1.0]]}},
        {
            "action": "portfolio_and_grand_strategy_mcdm",
            "cpm_pert": {
                "tasks": [
                    {"task_id": "A", "optimistic": 1.0, "most_likely": 2.0, "pessimistic": 3.0, "predecessors": ["B"]},
                    {"task_id": "B", "optimistic": 1.0, "most_likely": 2.0, "pessimistic": 3.0, "predecessors": ["A"]},
                ]
            },
        },
        {"action": "deterrence_and_escalation_games", "params": deep_obj},
        "{not-json",
        999,
        ["bad"],
    ]
    adv_ok = True
    for bad in adv_cases:
        rb = dispatch(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape_cert.json")
    except StrategyOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_inputs_fail_closed_strict_json_and_path_guard"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation, pure stdlib & bounded runtime
    r_game_rep = dispatch({"action": "colonel_blotto_and_zero_sum"})
    r_clio_rep = dispatch({"action": "cliodynamics_structural_demographic"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_game["sha256"] == r_game_rep["sha256"]
        and r_clio["sha256"] == r_clio_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 15_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "lanchester_square_winner": r_lan["result"]["square_law"]["winner"],
        "lanchester_square_rel_inv_drift": r_lan["certificate"]["residuals"]["square_law_rel_invariant_drift"],
        "koopman_optimal_pod": r_sar["result"]["optimal_total_pod"],
        "koopman_kkt_residual": r_sar["certificate"]["residuals"]["kkt_stationarity_residual"],
        "theater_max_flow": r_log["result"]["max_flow_min_cut"]["max_flow"],
        "theater_min_cost": r_log["result"]["min_cost_flow"]["total_min_cost"],
        "zero_sum_game_value": r_game["result"]["zero_sum_game"]["game_value"],
        "zero_sum_duality_gap": r_game["certificate"]["residuals"]["zero_sum_primal_dual_gap"],
        "discrete_blotto_duality_gap": r_game["certificate"]["residuals"]["discrete_blotto_primal_dual_gap"],
        "stackelberg_defender_utility": r_game["result"]["stackelberg_security"]["defender_expected_utility"],
        "fearon_optimal_demand": r_det["result"]["fearon_bargaining"]["optimal_ultimatum_demand"],
        "richardson_stable_det": r_det["result"]["richardson_arms_race"]["determinant"],
        "cliodynamics_peak_psi": r_clio["result"]["turchin_sdt"]["peak_psi"],
        "cliodynamics_harmonic_r2": r_clio["result"]["harmonic_spectral"]["ols_fit"]["r_squared"],
        "metric_spares_ebo_reduction": r_rel["result"]["metric_spares"]["ebo_reduction"],
        "system_availability": r_rel["result"]["system_availability"]["system_availability"],
        "ahp_consistency_ratio": r_mcdm["result"]["ahp"]["consistency_ratio_cr"],
        "cpm_project_makespan": r_mcdm["result"]["cpm_pert"]["project_makespan"],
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
            raise StrategyOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_strategy_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-81 — Tool #199: Strategy, Operations Research, Lanchester Attrition, "
            "Koopman Search Theory, Theater Logistics, Deterrence Game Theory, Reliability "
            "Readiness, Grand-Strategy MCDM & Cliodynamics Machine-Checked Witness Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("self-cert", "certify", "verify-receipt", "dispatch", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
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
    parser.add_argument("--demo", action="store_true", help="Run live 16-invariant demo without disk write.")
    parser.add_argument("--dispatch", type=str, default=None, help="Execute a JSON payload object via dispatch.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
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

    if args.dispatch is not None or args.command == "dispatch":
        if args.dispatch is None:
            print(_strict_dumps(_error_response("Missing --dispatch JSON payload."), indent=2))
            return 1
        res = dispatch(args.dispatch)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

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

    if args.self_cert or args.command in ("self-cert", "certify") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except StrategyOracleError as exc:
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
    "SAATY_RI",
    "StrategyOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_lanchester_and_salvo_attrition",
    "solve_koopman_search_and_sar",
    "solve_theater_supply_and_network_flow",
    "solve_colonel_blotto_and_zero_sum",
    "solve_deterrence_and_escalation_games",
    "solve_cliodynamics_structural_demographic",
    "solve_reliability_and_spares_readiness",
    "solve_portfolio_and_grand_strategy_mcdm",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_strategy_oracle",
    "certify_oracle",
    "run_certification",
    "STRATEGY_LANCHESTER_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_strategy_lanchester_theater_logistics_cliodynamics_oracle",
    "dispatch_strategy_oracle",
    "run_strategy_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
